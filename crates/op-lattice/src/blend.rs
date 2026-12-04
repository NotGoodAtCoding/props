//! Smooth spatial multi-topology blending of `Gyroid`, `OffsetDiamond`, and `ReEntrantAuxetic`
//! implicit lattice SDFs with conservative interval bounds and zero floating struts.
//!
//! All coordinates are in millimeters (`mm`, right-handed Z-up). Negative SDF values denote solid
//! struts/sheets and positive values denote open void channels.

use std::cell::RefCell;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

use fidget::context::Tree;
use nalgebra::Point3;
use op_core::{validate_aabb, IntervalField, OpError, OpResult, ScalarField};
use serde::{Deserialize, Serialize};

use crate::bridge::FidgetIntervalField;
pub use crate::stiffness::{
    invert_blended_stiffness_to_density, invert_target_stiffness_to_density,
    OrthotropicCellEstimate, OrthotropicStiffnessLookup, StiffnessTargetAxis,
    TabulatedStiffnessLookup, TargetStiffnessDensityField,
};
use crate::unit_cells::{
    calibrate_density_param, TopologyKind, UnitCellSpec, AUXETIC_Z_RATIO,
};
use crate::weights::simplex_weighted_interval;
pub use crate::weights::{
    ConstantWeights, NormalizedWeightField, SoftmaxWeightField, TopologyWeightField,
};

const AUX_W_OUT: f64 = 0.12;
const AUX_W_IN: f64 = 0.38;

/// Configuration for [`BlendedLatticeField`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlendLatticeSpec {
    /// Unit cell XY pitch (`mm`) for `[Gyroid, OffsetDiamond, ReEntrantAuxetic]`.
    pub cell_sizes_mm: [f64; 3],
    /// Minimum allowed relative density across the blended liner (`>= 0.15`).
    pub min_relative_density: f64,
    /// Maximum allowed relative density across the blended liner (`<= 0.60`).
    pub max_relative_density: f64,
    /// Minimum FFF strut/wall thickness enforced across all 3 topologies (`mm`).
    pub min_strut_thickness_mm: f64,
    /// Smooth negative transition-seam bias (`mm`) proportional to `1 - sum_i w_i^2`,
    /// bridging adjacent topology struts so transition zones have zero floating fragments.
    pub transition_reinforcement_mm: f64,
}

impl Default for BlendLatticeSpec {
    fn default() -> Self {
        Self {
            cell_sizes_mm: [24.0, 12.0, 10.0],
            min_relative_density: 0.18,
            max_relative_density: 0.55,
            min_strut_thickness_mm: UnitCellSpec::DEFAULT_MIN_STRUT_MM,
            transition_reinforcement_mm: 0.45,
        }
    }
}

impl BlendLatticeSpec {
    /// Validates cell sizes, density bounds, reinforcement bias, and minimum FFF strut thickness.
    pub fn validate(&self) -> OpResult<()> {
        if !self.min_relative_density.is_finite()
            || !self.max_relative_density.is_finite()
            || self.min_relative_density < UnitCellSpec::MIN_RELATIVE_DENSITY
            || self.max_relative_density > UnitCellSpec::MAX_RELATIVE_DENSITY
            || self.min_relative_density > self.max_relative_density
        {
            return Err(OpError::invalid_parameter(
                "relative_density_range",
                format!(
                    "density range [{}, {}] must stay inside [{}, {}]",
                    self.min_relative_density,
                    self.max_relative_density,
                    UnitCellSpec::MIN_RELATIVE_DENSITY,
                    UnitCellSpec::MAX_RELATIVE_DENSITY
                ),
            ));
        }
        if !self.transition_reinforcement_mm.is_finite() || self.transition_reinforcement_mm < 0.0
        {
            return Err(OpError::invalid_parameter(
                "transition_reinforcement_mm",
                "transition reinforcement must be finite and >= 0 mm",
            ));
        }
        for (topo, &cell_size) in TopologyKind::all().iter().zip(&self.cell_sizes_mm) {
            UnitCellSpec::with_min_strut(
                *topo,
                cell_size,
                self.min_relative_density,
                self.min_strut_thickness_mm,
            )?;
        }
        Ok(())
    }
}

/// Spatially blended multi-topology implicit lattice combining `Gyroid`, `OffsetDiamond`,
/// and `ReEntrantAuxetic` unit cells driven by a [`TopologyWeightField`] and density [`IntervalField`].
///
/// Uses precompiled `fidget` base fields (`JitShape` native, `VmShape` WASM) for TPMS topologies
/// and exact folded-octant evaluation for density-varying Re-Entrant Auxetic, with tight
/// simplex-LP interval bounds across topology transition zones.
#[derive(Debug, Clone)]
pub struct BlendedLatticeField<W, D> {
    spec: BlendLatticeSpec,
    weights: W,
    density: D,
    gyroid_base: FidgetIntervalField,
    gyroid_grad_norm: f64,
    diamond_base: FidgetIntervalField,
    diamond_grad_norm: f64,
}

impl<W: TopologyWeightField, D: IntervalField> BlendedLatticeField<W, D> {
    /// Builds and validates a spatially blended multi-topology lattice field.
    pub fn new(spec: BlendLatticeSpec, weights: W, density: D) -> OpResult<Self> {
        spec.validate()?;
        let (gyroid_tree, gyroid_grad_norm) = gyroid_base_tree(spec.cell_sizes_mm[0]);
        let (diamond_tree, diamond_grad_norm) = diamond_base_tree(spec.cell_sizes_mm[1]);
        Ok(Self {
            spec,
            weights,
            density,
            gyroid_base: FidgetIntervalField::new(gyroid_tree),
            gyroid_grad_norm,
            diamond_base: FidgetIntervalField::new(diamond_tree),
            diamond_grad_norm,
        })
    }

    pub const fn spec(&self) -> &BlendLatticeSpec {
        &self.spec
    }

    pub fn weights(&self) -> &W {
        &self.weights
    }

    pub fn density(&self) -> &D {
        &self.density
    }

    /// Evaluates the blended lattice SDF at point `p` (`mm`), validating finite inputs/outputs
    /// and rejecting out-of-range densities without silent clamping.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in BlendedLatticeField::try_eval: {p:?}"
            )));
        }
        let rho = self.density.eval(p);
        if !rho.is_finite()
            || !(UnitCellSpec::MIN_RELATIVE_DENSITY..=UnitCellSpec::MAX_RELATIVE_DENSITY)
                .contains(&rho)
        {
            return Err(OpError::invalid_parameter(
                "relative_density",
                format!("BlendedLatticeField density {rho} out of clinical range [0.15, 0.60]"),
            ));
        }
        let w = self.weights.eval_weights(p);
        if !w.iter().all(|v| v.is_finite() && *v >= -1e-12 && *v <= 1.0 + 1e-12) {
            return Err(OpError::SdfError(format!(
                "invalid topology weights {w:?} at {p:?}"
            )));
        }
        let val = self.eval_with_params(p, w, rho)?;
        if !val.is_finite() {
            return Err(OpError::SdfError(format!(
                "BlendedLatticeField produced non-finite value {val} at {p:?}"
            )));
        }
        Ok(val)
    }

    /// Evaluates conservative interval bounds over `[min, max]` with explicit validation.
    pub fn try_eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> OpResult<(f64, f64)> {
        validate_aabb(min, max)?;
        let (lo, hi) = self.eval_interval(min, max);
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(OpError::SdfError(format!(
                "BlendedLatticeField interval produced invalid bounds ({lo}, {hi})"
            )));
        }
        Ok((lo, hi))
    }

    fn eval_slice_checked(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        out.clear();
        if points.is_empty() {
            return Ok(());
        }

        let mut eval_with = |scratch: &mut BlendedSliceScratch| -> OpResult<()> {
            self.density.eval_slice_into(points, &mut scratch.rhos);
            if scratch.rhos.len() != points.len() {
                return Err(OpError::SdfError(format!(
                    "density slice length mismatch: {} vs {}",
                    scratch.rhos.len(),
                    points.len()
                )));
            }

            scratch.weights.clear();
            scratch.weights.reserve(points.len());
            let mut need_g = false;
            let mut need_d = false;

            for (i, &p) in points.iter().enumerate() {
                let rho = scratch.rhos[i];
                if !rho.is_finite()
                    || !(UnitCellSpec::MIN_RELATIVE_DENSITY..=UnitCellSpec::MAX_RELATIVE_DENSITY)
                        .contains(&rho)
                {
                    return Err(OpError::invalid_parameter(
                        "relative_density",
                        format!("batch density {rho} out of [0.15, 0.60] at sample {i}"),
                    ));
                }
                let w = self.weights.eval_weights(p);
                if w[0] > 0.0 {
                    need_g = true;
                }
                if w[1] > 0.0 {
                    need_d = true;
                }
                scratch.weights.push(w);
            }

            if need_g {
                self.gyroid_base.eval_slice_into(points, &mut scratch.g_vals);
                if scratch.g_vals.len() != points.len() {
                    return Err(OpError::SdfError("gyroid slice length mismatch".to_string()));
                }
            }
            if need_d {
                self.diamond_base.eval_slice_into(points, &mut scratch.d_vals);
                if scratch.d_vals.len() != points.len() {
                    return Err(OpError::SdfError("diamond slice length mismatch".to_string()));
                }
            }
            let aux_cell = self.spec.cell_sizes_mm[2];

            out.reserve(points.len());
            for i in 0..points.len() {
                let p = points[i];
                let rho = scratch.rhos[i];
                let w = scratch.weights[i];
                let f_g = if w[0] > 0.0 {
                    let t_g = calibrate_density_param(TopologyKind::Gyroid, rho)?;
                    scratch.g_vals[i] - t_g / self.gyroid_grad_norm
                } else {
                    0.0
                };
                let f_d = if w[1] > 0.0 {
                    let t_d = calibrate_density_param(TopologyKind::OffsetDiamond, rho)?;
                    scratch.d_vals[i] + t_d / self.diamond_grad_norm
                } else {
                    0.0
                };
                let f_a = if w[2] > 0.0 {
                    let r_a =
                        calibrate_density_param(TopologyKind::ReEntrantAuxetic, rho)? * aux_cell;
                    eval_auxetic_at_radius(p, aux_cell, r_a)
                } else {
                    0.0
                };

                let val = combine_sdf_values(
                    w,
                    [f_g, f_d, f_a],
                    self.spec.transition_reinforcement_mm,
                );
                if !val.is_finite() {
                    return Err(OpError::SdfError(format!(
                        "non-finite blended SDF at batch index {i}"
                    )));
                }
                out.push(val);
            }
            Ok(())
        };

        BLENDED_SLICE_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                eval_with(&mut scratch)
            } else {
                let mut fallback = BlendedSliceScratch::default();
                eval_with(&mut fallback)
            }
        })
    }

    /// Evaluates a batch of points using `fidget` SIMD slice evaluation for TPMS bases.
    pub fn eval_batch(&self, points: &[Point3<f64>]) -> OpResult<Vec<f64>> {
        let mut out = Vec::with_capacity(points.len());
        self.eval_slice_checked(points, &mut out)?;
        Ok(out)
    }

    fn eval_with_params(&self, p: Point3<f64>, w: [f64; 3], rho: f64) -> OpResult<f64> {
        let t_g = calibrate_density_param(TopologyKind::Gyroid, rho)?;
        let t_d = calibrate_density_param(TopologyKind::OffsetDiamond, rho)?;
        let aux_cell = self.spec.cell_sizes_mm[2];
        let r_a = calibrate_density_param(TopologyKind::ReEntrantAuxetic, rho)? * aux_cell;

        let f_g = if w[0] > 0.0 {
            self.gyroid_base.eval(p) - t_g / self.gyroid_grad_norm
        } else {
            0.0
        };
        let f_d = if w[1] > 0.0 {
            self.diamond_base.eval(p) + t_d / self.diamond_grad_norm
        } else {
            0.0
        };
        let f_a = if w[2] > 0.0 {
            eval_auxetic_at_radius(p, aux_cell, r_a)
        } else {
            0.0
        };

        Ok(combine_sdf_values(
            w,
            [f_g, f_d, f_a],
            self.spec.transition_reinforcement_mm,
        ))
    }
}

#[derive(Default)]
struct BlendedSliceScratch {
    rhos: Vec<f64>,
    weights: Vec<[f64; 3]>,
    g_vals: Vec<f64>,
    d_vals: Vec<f64>,
}

thread_local! {
    static BLENDED_SLICE_SCRATCH: RefCell<BlendedSliceScratch> =
        RefCell::new(BlendedSliceScratch::default());
}

impl<W: TopologyWeightField, D: IntervalField> ScalarField for BlendedLatticeField<W, D> {
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        let rho = self.density.eval(p);
        if !rho.is_finite()
            || !(UnitCellSpec::MIN_RELATIVE_DENSITY..=UnitCellSpec::MAX_RELATIVE_DENSITY)
                .contains(&rho)
        {
            return f64::NAN;
        }
        let w = self.weights.eval_weights(p);
        if !w.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        self.eval_with_params(p, w, rho).unwrap_or(f64::NAN)
    }

    fn eval_slice_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) {
        if self.eval_slice_checked(points, out).is_err() {
            out.clear();
            out.reserve(points.len());
            for &p in points {
                out.push(self.eval(p));
            }
        }
    }
}

impl<W: TopologyWeightField, D: IntervalField> IntervalField for BlendedLatticeField<W, D> {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if !min.coords.iter().all(|v| v.is_finite())
            || !max.coords.iter().all(|v| v.is_finite())
            || min.x > max.x
            || min.y > max.y
            || min.z > max.z
        {
            return (f64::NAN, f64::NAN);
        }
        let (rho_lo_raw, rho_hi_raw) = self.density.eval_interval(min, max);
        if !rho_lo_raw.is_finite()
            || !rho_hi_raw.is_finite()
            || rho_lo_raw > rho_hi_raw
            || rho_hi_raw < UnitCellSpec::MIN_RELATIVE_DENSITY
            || rho_lo_raw > UnitCellSpec::MAX_RELATIVE_DENSITY
        {
            return (f64::NAN, f64::NAN);
        }
        // Intersect with valid calibration domain [0.15, 0.60] when coarse-box RBF bounds overshoot.
        let rho_lo = rho_lo_raw.max(UnitCellSpec::MIN_RELATIVE_DENSITY);
        let rho_hi = rho_hi_raw.min(UnitCellSpec::MAX_RELATIVE_DENSITY);

        let w_ivs = self.weights.eval_weights_interval(min, max);
        if !w_ivs
            .iter()
            .all(|(lo, hi)| lo.is_finite() && hi.is_finite() && *lo <= *hi)
        {
            return (f64::NAN, f64::NAN);
        }

        let Ok(t_g_lo) = calibrate_density_param(TopologyKind::Gyroid, rho_lo) else {
            return (f64::NAN, f64::NAN);
        };
        let Ok(t_g_hi) = calibrate_density_param(TopologyKind::Gyroid, rho_hi) else {
            return (f64::NAN, f64::NAN);
        };
        let Ok(t_d_hi) = calibrate_density_param(TopologyKind::OffsetDiamond, rho_lo) else {
            return (f64::NAN, f64::NAN);
        };
        let Ok(t_d_lo) = calibrate_density_param(TopologyKind::OffsetDiamond, rho_hi) else {
            return (f64::NAN, f64::NAN);
        };
        let aux_cell = self.spec.cell_sizes_mm[2];
        let Ok(p_a_lo) = calibrate_density_param(TopologyKind::ReEntrantAuxetic, rho_lo) else {
            return (f64::NAN, f64::NAN);
        };
        let Ok(p_a_hi) = calibrate_density_param(TopologyKind::ReEntrantAuxetic, rho_hi) else {
            return (f64::NAN, f64::NAN);
        };

        let mut f_ivs = [(0.0, 0.0); 3];
        if w_ivs[0].1 > 0.0 {
            let (gb_lo, gb_hi) = self.gyroid_base.eval_interval(min, max);
            f_ivs[0] = (
                gb_lo - t_g_hi / self.gyroid_grad_norm,
                gb_hi - t_g_lo / self.gyroid_grad_norm,
            );
        }
        if w_ivs[1].1 > 0.0 {
            let (db_lo, db_hi) = self.diamond_base.eval_interval(min, max);
            f_ivs[1] = (
                db_lo + t_d_lo / self.diamond_grad_norm,
                db_hi + t_d_hi / self.diamond_grad_norm,
            );
        }
        if w_ivs[2].1 > 0.0 {
            f_ivs[2] = eval_auxetic_interval_with_radius_range(
                min,
                max,
                aux_cell,
                p_a_lo * aux_cell,
                p_a_hi * aux_cell,
            );
        }

        if !f_ivs
            .iter()
            .all(|(lo, hi)| lo.is_finite() && hi.is_finite())
        {
            return (f64::NAN, f64::NAN);
        }

        let (mut lo, mut hi) = simplex_weighted_interval(w_ivs, f_ivs);
        if self.spec.transition_reinforcement_mm > 0.0 {
            let s2_lo = (w_ivs[0].0 * w_ivs[0].0 + w_ivs[1].0 * w_ivs[1].0 + w_ivs[2].0 * w_ivs[2].0)
                .clamp(0.0, 1.0);
            let s2_hi = (w_ivs[0].1 * w_ivs[0].1 + w_ivs[1].1 * w_ivs[1].1 + w_ivs[2].1 * w_ivs[2].1)
                .clamp(0.0, 1.0);
            lo -= self.spec.transition_reinforcement_mm * (1.0 - s2_lo);
            hi -= self.spec.transition_reinforcement_mm * (1.0 - s2_hi);
        }
        (lo, hi)
    }
}

#[inline]
fn combine_sdf_values(w: [f64; 3], f: [f64; 3], reinforcement_mm: f64) -> f64 {
    let linear = w[0] * f[0] + w[1] * f[1] + w[2] * f[2];
    if reinforcement_mm > 0.0 {
        let sum_sq = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
        linear - reinforcement_mm * (1.0 - sum_sq).max(0.0)
    } else {
        linear
    }
}

fn gyroid_base_tree(cell_size_mm: f64) -> (Tree, f64) {
    let k = 2.0 * PI / cell_size_mm;
    let grad_norm = 1.35 * k;
    let (x, y, z) = Tree::axes();
    let kx = x * k;
    let ky = y * k;
    let kz = z * k;
    let g = kx.sin() * ky.cos() + ky.sin() * kz.cos() + kz.sin() * kx.cos();
    (g.abs() / grad_norm, grad_norm)
}

fn diamond_base_tree(cell_size_mm: f64) -> (Tree, f64) {
    let k = 2.0 * PI / cell_size_mm;
    let grad_norm = 1.732 * k;
    let (x, y, z) = Tree::axes();
    let kx = x * k;
    let ky = y * k;
    let kz = z * k;
    let sx = kx.sin();
    let cx = kx.cos();
    let sy = ky.sin();
    let cy = ky.cos();
    let sz = kz.sin();
    let cz = kz.cos();
    let d = sx.clone() * sy.clone() * sz.clone()
        + sx * cy.clone() * cz.clone()
        + cx.clone() * sy * cz
        + cx * cy * sz;
    (-d / grad_norm, grad_norm)
}

/// Evaluates the FFF-tuned Re-Entrant Auxetic SDF at `p` for explicit strut radius `r_mm`.
pub(crate) fn eval_auxetic_at_radius(p: Point3<f64>, cell_size_mm: f64, r_mm: f64) -> f64 {
    let a = cell_size_mm;
    let h = AUXETIC_Z_RATIO * a;
    let ha = 0.5 * a;
    let u = (p.x.rem_euclid(a) - ha).abs();
    let v = (p.y.rem_euclid(a) - ha).abs();
    let w = (p.z.rem_euclid(h) - 0.5 * h).abs();

    let w_out = AUX_W_OUT * h;
    let w_in = AUX_W_IN * h;

    let r_xy_center = (u - ha).hypot(v - ha);
    let r_xy_side_x = u.hypot(v - ha);
    let r_xy_side_y = (u - ha).hypot(v);

    let w_tip_in = w_in + r_mm;
    let cone_in = (r_xy_center - (w_tip_in - w)) * FRAC_1_SQRT_2;
    let cyl_center = r_xy_center - r_mm;

    let arm_x = capsule_sdf_pt([u, v, w], [ha, ha, w_in], [0.0, ha, w_out], r_mm);
    let arm_y = capsule_sdf_pt([u, v, w], [ha, ha, w_in], [ha, 0.0, w_out], r_mm);

    let w_tip_out = w_out - r_mm;
    let cone_out_x = (r_xy_side_x - (w - w_tip_out)) * FRAC_1_SQRT_2;
    let cone_out_y = (r_xy_side_y - (w - w_tip_out)) * FRAC_1_SQRT_2;
    let side_post_x = (r_xy_side_x - r_mm).max(cone_out_x);
    let side_post_y = (r_xy_side_y - r_mm).max(cone_out_y);

    let center_cluster = cyl_center
        .min(arm_x.max(cone_out_x))
        .min(arm_y.max(cone_out_y))
        .max(cone_in);

    center_cluster.min(side_post_x).min(side_post_y)
}

#[inline]
fn capsule_sdf_pt(p: [f64; 3], a: [f64; 3], b: [f64; 3], radius: f64) -> f64 {
    let pax = p[0] - a[0];
    let pay = p[1] - a[1];
    let paz = p[2] - a[2];
    let bax = b[0] - a[0];
    let bay = b[1] - a[1];
    let ba_z = b[2] - a[2];
    let ba2 = bax * bax + bay * bay + ba_z * ba_z;
    let dot = pax * bax + pay * bay + paz * ba_z;
    let h = (dot / ba2).clamp(0.0, 1.0);
    let dx = pax - h * bax;
    let dy = pay - h * bay;
    let dz = paz - h * ba_z;
    (dx * dx + dy * dy + dz * dz).sqrt() - radius
}

/// Exact interval image of `[x0, x1]` under the periodic triangle-wave fold `|(x mod period) - period/2|`.
#[inline]
fn triangle_fold_interval(x0: f64, x1: f64, period: f64) -> (f64, f64) {
    let half = 0.5 * period;
    if x1 - x0 >= period {
        return (0.0, half);
    }
    let shift = (x0 / period).floor() * period;
    let a = x0 - shift;
    let b = x1 - shift;
    let val_a = (a.rem_euclid(period) - half).abs();
    let val_b = (b.rem_euclid(period) - half).abs();
    let mut lo = val_a.min(val_b);
    let mut hi = val_a.max(val_b);

    // Local minima (0.0) occur at 0.5 * period and 1.5 * period.
    if (a <= half && half <= b) || (a <= 1.5 * period && 1.5 * period <= b) {
        lo = 0.0;
    }
    // Local maxima (0.5 * period) occur at 0.0, 1.0 * period, 2.0 * period.
    if (a <= 0.0 && 0.0 <= b) || (a <= period && period <= b) || (a <= 2.0 * period && 2.0 * period <= b) {
        hi = half;
    }
    (lo, hi)
}

#[derive(Clone, Copy)]
struct Iv(f64, f64);

impl Iv {
    #[inline]
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1)
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.1, self.1 - o.0)
    }
    #[inline]
    fn sub_const(self, c: f64) -> Self {
        Self(self.0 - c, self.1 - c)
    }
    #[inline]
    fn scale(self, c: f64) -> Self {
        if c >= 0.0 {
            Self(self.0 * c, self.1 * c)
        } else {
            Self(self.1 * c, self.0 * c)
        }
    }
    #[inline]
    fn sq_diff(self, c: f64) -> Self {
        let a = self.0 - c;
        let b = self.1 - c;
        let hi = (a * a).max(b * b);
        let lo = if self.0 <= c && c <= self.1 {
            0.0
        } else {
            (a * a).min(b * b)
        };
        Self(lo, hi)
    }
    #[inline]
    fn sqrt(self) -> Self {
        Self(self.0.max(0.0).sqrt(), self.1.max(0.0).sqrt())
    }
    #[inline]
    fn min(self, o: Self) -> Self {
        Self(self.0.min(o.0), self.1.min(o.1))
    }
    #[inline]
    fn max(self, o: Self) -> Self {
        Self(self.0.max(o.0), self.1.max(o.1))
    }
    #[inline]
    fn clamp01(self) -> Self {
        Self(self.0.clamp(0.0, 1.0), self.1.clamp(0.0, 1.0))
    }
}

/// Conservative interval bounds for `eval_auxetic_at_radius(p, cell_size_mm, r)` over
/// `p in [min, max]` and `r in [r_lo_mm, r_hi_mm]`.
pub(crate) fn eval_auxetic_interval_with_radius_range(
    min: Point3<f64>,
    max: Point3<f64>,
    cell_size_mm: f64,
    r_lo_mm: f64,
    r_hi_mm: f64,
) -> (f64, f64) {
    let a = cell_size_mm;
    let h = AUXETIC_Z_RATIO * a;
    let ha = 0.5 * a;
    let (u0, u1) = triangle_fold_interval(min.x, max.x, a);
    let (v0, v1) = triangle_fold_interval(min.y, max.y, a);
    let (w0, w1) = triangle_fold_interval(min.z, max.z, h);

    let u = Iv(u0, u1);
    let v = Iv(v0, v1);
    let w = Iv(w0, w1);
    let r = Iv(r_lo_mm.min(r_hi_mm), r_lo_mm.max(r_hi_mm));

    let w_out = AUX_W_OUT * h;
    let w_in = AUX_W_IN * h;

    let r_xy_center = u.sq_diff(ha).add(v.sq_diff(ha)).sqrt();
    let r_xy_side_x = u.sq_diff(0.0).add(v.sq_diff(ha)).sqrt();
    let r_xy_side_y = u.sq_diff(ha).add(v.sq_diff(0.0)).sqrt();

    let w_tip_in = r.add(Iv(w_in, w_in));
    let cone_in = r_xy_center.sub(w_tip_in.sub(w)).scale(FRAC_1_SQRT_2);
    let cyl_center = r_xy_center.sub(r);

    let arm_x = capsule_sdf_iv(u, v, w, [ha, ha, w_in], [0.0, ha, w_out], r);
    let arm_y = capsule_sdf_iv(u, v, w, [ha, ha, w_in], [ha, 0.0, w_out], r);

    let w_tip_out = Iv(w_out, w_out).sub(r);
    let cone_out_x = r_xy_side_x.sub(w.sub(w_tip_out)).scale(FRAC_1_SQRT_2);
    let cone_out_y = r_xy_side_y.sub(w.sub(w_tip_out)).scale(FRAC_1_SQRT_2);

    let side_post_x = r_xy_side_x.sub(r).max(cone_out_x);
    let side_post_y = r_xy_side_y.sub(r).max(cone_out_y);

    let center_cluster = cyl_center
        .min(arm_x.max(cone_out_x))
        .min(arm_y.max(cone_out_y))
        .max(cone_in);

    let out = center_cluster.min(side_post_x).min(side_post_y);
    // Small epsilon covers floating-point rounding difference vs point eval.
    let eps = 1e-9 * (1.0 + out.0.abs().max(out.1.abs()));
    (out.0 - eps, out.1 + eps)
}

fn capsule_sdf_iv(u: Iv, v: Iv, w: Iv, a: [f64; 3], b: [f64; 3], r: Iv) -> Iv {
    let pa_x = u.sub_const(a[0]);
    let pa_y = v.sub_const(a[1]);
    let pa_z = w.sub_const(a[2]);
    let ba_x = b[0] - a[0];
    let ba_y = b[1] - a[1];
    let ba_z = b[2] - a[2];
    let ba2 = ba_x * ba_x + ba_y * ba_y + ba_z * ba_z;

    let dot = pa_x
        .scale(ba_x)
        .add(pa_y.scale(ba_y))
        .add(pa_z.scale(ba_z));
    let h = dot.scale(1.0 / ba2).clamp01();
    let dx = pa_x.sub(h.scale(ba_x));
    let dy = pa_y.sub(h.scale(ba_y));
    let dz = pa_z.sub(h.scale(ba_z));

    let dx2 = dx.sq_diff(0.0);
    let dy2 = dy.sq_diff(0.0);
    let dz2 = dz.sq_diff(0.0);
    dx2.add(dy2).add(dz2).sqrt().sub(r)
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use op_core::{ConstantField, DeterministicRng, LandmarkRbfField, LandmarkRbfTerm, LinerSocketInterface, RbfKernel};
    use op_rectify::{build_coupled_liner_socket_sdfs, generate_transtibial_limb};

    use super::*;
    use crate::bridge::{LatticeBridge, ShellRegion, UniformShellRegion};
    use crate::heuristic_field::{ClinicalHeuristicField, ClinicalLandmarks};
    use crate::stiffness::eval_blended_modulus;
    use crate::unit_cells::{build_unit_cell_tree, eval_tree_points};

    #[test]
    fn blend_auxetic_parity_and_pure_topology_match() {
        let mut rng = DeterministicRng::new(0xB1E4_D002);
        let mut pts = Vec::new();
        for _ in 0..64 {
            pts.push(Point3::new(
                rng.range_f64(-20.0, 30.0),
                rng.range_f64(-20.0, 30.0),
                rng.range_f64(-40.0, 40.0),
            ));
        }

        let spec = BlendLatticeSpec::default();
        for (idx, topo) in TopologyKind::all().iter().enumerate() {
            let cell_size = spec.cell_sizes_mm[idx];
            let rho = 0.32;
            let unit_spec = UnitCellSpec::new(*topo, cell_size, rho).unwrap();
            let tree = build_unit_cell_tree(&unit_spec).unwrap();
            let expected = eval_tree_points(&tree, &pts).unwrap();

            let blended = BlendedLatticeField::new(
                spec,
                ConstantWeights::pure(*topo),
                ConstantField::new(rho).unwrap(),
            )
            .unwrap();
            let batch_vals = blended.eval_batch(&pts).unwrap();

            for (i, (&p, &exp)) in pts.iter().zip(&expected).enumerate() {
                let single = blended.try_eval(p).unwrap();
                assert!(
                    (single - exp as f64).abs() < 1e-4,
                    "{topo:?} pure blend mismatch at {i}: {single} vs {exp}"
                );
                assert!(
                    (batch_vals[i] - single).abs() < 1e-6,
                    "{topo:?} batch vs single mismatch at {i}: {} vs {single}",
                    batch_vals[i]
                );
            }
        }

        // Verify Auxetic interval soundness across varying radius bounds.
        for _ in 0..48 {
            let x0 = rng.range_f64(-15.0, 20.0);
            let y0 = rng.range_f64(-15.0, 20.0);
            let z0 = rng.range_f64(-30.0, 30.0);
            let bmin = Point3::new(x0, y0, z0);
            let bmax = Point3::new(
                x0 + rng.range_f64(0.5, 8.0),
                y0 + rng.range_f64(0.5, 8.0),
                z0 + rng.range_f64(0.5, 8.0),
            );
            let rho_lo = rng.range_f64(0.18, 0.32);
            let rho_hi = rng.range_f64(rho_lo, 0.55);
            let r_lo = calibrate_density_param(TopologyKind::ReEntrantAuxetic, rho_lo).unwrap() * 10.0;
            let r_hi = calibrate_density_param(TopologyKind::ReEntrantAuxetic, rho_hi).unwrap() * 10.0;
            let (iv_lo, iv_hi) = eval_auxetic_interval_with_radius_range(bmin, bmax, 10.0, r_lo, r_hi);
            assert!(iv_lo <= iv_hi);

            for _ in 0..16 {
                let p = Point3::new(
                    rng.range_f64(bmin.x, bmax.x),
                    rng.range_f64(bmin.y, bmax.y),
                    rng.range_f64(bmin.z, bmax.z),
                );
                let rho = rng.range_f64(rho_lo, rho_hi);
                let r = calibrate_density_param(TopologyKind::ReEntrantAuxetic, rho).unwrap() * 10.0;
                let v = eval_auxetic_at_radius(p, 10.0, r);
                assert!(
                    v >= iv_lo - 1e-9 && v <= iv_hi + 1e-9,
                    "Auxetic interval [{iv_lo}, {iv_hi}] failed to bound {v}"
                );
            }
        }
    }

    #[test]
    fn blend_zero_floating_struts_in_multi_topology_transition() {
        // Construct a 3-zone spatial blend across [0, 24] x [0, 24] x [0, 36] mm:
        // Gyroid around z=6, OffsetDiamond around z=18, ReEntrantAuxetic around z=30.
        let s_g = LandmarkRbfField::new(
            0.05,
            RbfKernel::CompactWendlandC2,
            vec![LandmarkRbfTerm::new(Point3::new(12.0, 12.0, 6.0), 18.0, 1.5).unwrap()],
        )
        .unwrap();
        let s_d = LandmarkRbfField::new(
            0.05,
            RbfKernel::CompactWendlandC2,
            vec![LandmarkRbfTerm::new(Point3::new(12.0, 12.0, 18.0), 18.0, 1.5).unwrap()],
        )
        .unwrap();
        let s_a = LandmarkRbfField::new(
            0.05,
            RbfKernel::CompactWendlandC2,
            vec![LandmarkRbfTerm::new(Point3::new(12.0, 12.0, 30.0), 18.0, 1.5).unwrap()],
        )
        .unwrap();
        let weights = NormalizedWeightField::new(s_g, s_d, s_a, 0.02).unwrap();
        let density = ConstantField::new(0.35).unwrap();
        let spec = BlendLatticeSpec::default();
        let blended = BlendedLatticeField::new(spec, weights, density).unwrap();

        let (nx, ny, nz) = (40usize, 40usize, 60usize);
        let step = 0.6;
        let mut pts = Vec::with_capacity(nx * ny * nz);
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    pts.push(Point3::new(
                        (ix as f64 + 0.5) * step,
                        (iy as f64 + 0.5) * step,
                        (iz as f64 + 0.5) * step,
                    ));
                }
            }
        }
        let vals = blended.eval_batch(&pts).unwrap();
        let solid: Vec<bool> = vals.iter().map(|&v| v <= 0.0).collect();

        let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
        let mut visited = vec![false; solid.len()];
        let mut comp_sizes = Vec::new();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let s = idx(x, y, z);
                    if !solid[s] || visited[s] {
                        continue;
                    }
                    let mut touches_boundary = false;
                    let mut count = 0usize;
                    let mut q = VecDeque::new();
                    visited[s] = true;
                    q.push_back((x, y, z));
                    while let Some((cx, cy, cz)) = q.pop_front() {
                        count += 1;
                        if cx == 0
                            || cx + 1 == nx
                            || cy == 0
                            || cy + 1 == ny
                            || cz == 0
                            || cz + 1 == nz
                        {
                            touches_boundary = true;
                        }
                        let nbrs = [
                            (cx.wrapping_sub(1), cy, cz, cx > 0),
                            (cx + 1, cy, cz, cx + 1 < nx),
                            (cx, cy.wrapping_sub(1), cz, cy > 0),
                            (cx, cy + 1, cz, cy + 1 < ny),
                            (cx, cy, cz.wrapping_sub(1), cz > 0),
                            (cx, cy, cz + 1, cz + 1 < nz),
                        ];
                        for (nx_i, ny_i, nz_i, ok) in nbrs {
                            if !ok {
                                continue;
                            }
                            let ni = idx(nx_i, ny_i, nz_i);
                            if solid[ni] && !visited[ni] {
                                visited[ni] = true;
                                q.push_back((nx_i, ny_i, nz_i));
                            }
                        }
                    }
                    comp_sizes.push((count, touches_boundary));
                }
            }
        }

        // Every solid component must connect to the domain boundary (zero interior floating
        // islands), and >99% of all solid voxels must belong to the single percolating network.
        let interior_floating: Vec<usize> = comp_sizes
            .iter()
            .filter(|&&(_sz, boundary)| !boundary)
            .map(|&(sz, _)| sz)
            .collect();
        assert!(
            interior_floating.is_empty(),
            "detected floating interior strut fragments in transition zone: {interior_floating:?} (all comps={comp_sizes:?})"
        );
        let total_solid: usize = comp_sizes.iter().map(|&(sz, _)| sz).sum();
        let max_comp = comp_sizes.iter().map(|&(sz, _)| sz).max().unwrap_or(0);
        assert!(
            max_comp * 100 >= total_solid * 99,
            "largest solid component {max_comp}/{total_solid} < 99% of solid volume (comps={comp_sizes:?})"
        );
    }

    #[test]
    fn blend_clinical_heuristic_and_synthetic_tt_limb_soundness() {
        let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 24, 32, 42)
            .expect("synthetic TT limb");
        let landmarks = ClinicalLandmarks::from_map(&tt.landmark_coords).expect("TT landmarks");
        let heuristic =
            ClinicalHeuristicField::from_landmarks(landmarks.clone()).expect("heuristic field");

        // Verify clinical zone assignments:
        // 1. Bony prominences -> low-density Gyroid
        assert_eq!(
            heuristic.dominant_topology(landmarks.tibial_crest),
            TopologyKind::Gyroid
        );
        assert_eq!(
            heuristic.dominant_topology(landmarks.fibular_head),
            TopologyKind::Gyroid
        );
        assert!(
            heuristic.eval_density(landmarks.tibial_crest)
                < heuristic.config().base_relative_density
        );
        assert!(
            heuristic.eval_density(landmarks.fibular_head)
                < heuristic.config().base_relative_density
        );

        // 2. Load-transfer zone -> dense Offset Diamond
        assert_eq!(
            heuristic.dominant_topology(landmarks.patellar_tendon_bar),
            TopologyKind::OffsetDiamond
        );
        assert!(
            heuristic.eval_density(landmarks.patellar_tendon_bar)
                > heuristic.config().base_relative_density
        );

        // 3. Volume-swing zone -> Re-Entrant Auxetic
        assert_eq!(
            heuristic.dominant_topology(landmarks.calf_belly),
            TopologyKind::ReEntrantAuxetic
        );

        // Zero NaN values across every TT limb vertex and shifted shell points.
        for v in &tt.mesh.vertices {
            let p = v.to_point3();
            let press = heuristic.eval(p);
            let dens = heuristic.eval_density(p);
            let w = heuristic.eval_weights(p);
            assert!(press.is_finite() && (0.0..=1.0).contains(&press));
            assert!(dens.is_finite() && (0.15..=0.60).contains(&dens));
            assert!(w.iter().all(|x| x.is_finite() && *x >= 0.0 && *x <= 1.0));
            assert!((w[0] + w[1] + w[2] - 1.0).abs() < 1e-12);
        }

        // Full end-to-end interval soundness on coupled synthetic TT limb SDFs + blended lattice.
        let iface = LinerSocketInterface::default();
        let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 6.0, &iface).expect("coupled SDFs");
        let limb_grid = coupled.sample_limb_grid(8.0, 8.0).expect("limb SdfGrid");
        let liner_outer_grid = coupled
            .sample_socket_inner_grid(8.0, 8.0)
            .expect("socket inner SdfGrid");

        let shell_from_grid = ShellRegion::new(limb_grid.clone(), liner_outer_grid);
        let uniform_shell = UniformShellRegion::new(limb_grid, 6.0).unwrap();
        let blended = heuristic.build_blended_lattice().expect("blended lattice");
        let bridge = LatticeBridge::with_z_range(uniform_shell, blended.clone(), -150.0, 15.0)
            .expect("TT bridge");

        let (bmin, bmax) = coupled.limb_sdf.bounds();
        let mut rng = DeterministicRng::new(0xB1E4_D003);
        for _ in 0..80 {
            let x0 = rng.range_f64(bmin.x - 4.0, bmax.x - 2.0);
            let y0 = rng.range_f64(bmin.y - 4.0, bmax.y - 2.0);
            let z0 = rng.range_f64(-150.0, 15.0);
            let box_min = Point3::new(x0, y0, z0);
            let box_max = Point3::new(
                x0 + rng.range_f64(0.5, 10.0),
                y0 + rng.range_f64(0.5, 10.0),
                z0 + rng.range_f64(0.5, 10.0),
            );

            for field in [
                &heuristic as &dyn IntervalField,
                heuristic.density_field() as &dyn IntervalField,
                &blended as &dyn IntervalField,
                &shell_from_grid as &dyn IntervalField,
                &bridge as &dyn IntervalField,
            ] {
                let (lo, hi) = field.eval_interval(box_min, box_max);
                assert!(
                    lo.is_finite() && hi.is_finite() && lo <= hi,
                    "invalid interval ({lo}, {hi})"
                );
                for _ in 0..12 {
                    let p = Point3::new(
                        rng.range_f64(box_min.x, box_max.x),
                        rng.range_f64(box_min.y, box_max.y),
                        rng.range_f64(box_min.z, box_max.z),
                    );
                    let val = field.eval(p);
                    assert!(val.is_finite(), "NaN/Inf eval at {p:?}");
                    assert!(
                        val >= lo - 1e-9 && val <= hi + 1e-9,
                        "interval [{lo}, {hi}] failed to bound {val} at {p:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn blend_target_stiffness_inversion_and_interval_soundness() {
        let densities = [0.15, 0.25, 0.35, 0.45, 0.60];
        let build_curve = |scale_axial: f64, scale_radial: f64, nu: f64| -> Vec<(f64, OrthotropicCellEstimate)> {
            densities
                .iter()
                .map(|&rho| {
                    (
                        rho,
                        OrthotropicCellEstimate {
                            e_axial_mpa: scale_axial * rho * rho,
                            e_radial_mpa: scale_radial * rho * rho,
                            nu_axial_radial: nu,
                            buckling_onset_strain: (0.08 + 0.45 * rho).min(0.35),
                        },
                    )
                })
                .collect()
        };

        let lookup = TabulatedStiffnessLookup::new([
            build_curve(11.0, 11.0, 0.32),
            build_curve(16.0, 15.5, 0.30),
            build_curve(13.5, 9.0, -0.22),
        ])
        .unwrap();

        // 1. Exact pure-topology round-trip inversion.
        for topo in TopologyKind::all() {
            for &rho_true in &[0.18, 0.27, 0.41, 0.56] {
                let props = lookup.lookup_orthotropic(topo, rho_true).unwrap();
                let rho_inv = invert_target_stiffness_to_density(
                    &lookup,
                    topo,
                    props.e_axial_mpa,
                    StiffnessTargetAxis::Axial,
                )
                .unwrap();
                assert!(
                    (rho_inv - rho_true).abs() < 1e-9,
                    "{topo:?} inversion error: {rho_inv} vs {rho_true}"
                );
            }
        }

        // 2. Out-of-bounds target modulus must return typed OpError without silent clamping.
        assert!(matches!(
            invert_target_stiffness_to_density(
                &lookup,
                TopologyKind::Gyroid,
                0.01,
                StiffnessTargetAxis::Axial
            ),
            Err(OpError::InvalidParameter { .. })
        ));
        assert!(matches!(
            invert_target_stiffness_to_density(
                &lookup,
                TopologyKind::OffsetDiamond,
                99.0,
                StiffnessTargetAxis::Axial
            ),
            Err(OpError::InvalidParameter { .. })
        ));

        // 3. Spatial TargetStiffnessDensityField + BlendedLatticeField interval soundness.
        let s_g = LandmarkRbfField::new(
            0.1,
            RbfKernel::CompactWendlandC2,
            vec![LandmarkRbfTerm::new(Point3::new(0.0, 20.0, 0.0), 35.0, 1.4).unwrap()],
        )
        .unwrap();
        let s_d = LandmarkRbfField::new(
            0.1,
            RbfKernel::CompactWendlandC2,
            vec![LandmarkRbfTerm::new(Point3::new(0.0, 0.0, 20.0), 35.0, 1.4).unwrap()],
        )
        .unwrap();
        let s_a = LandmarkRbfField::new(
            0.1,
            RbfKernel::CompactWendlandC2,
            vec![LandmarkRbfTerm::new(Point3::new(0.0, -20.0, -20.0), 35.0, 1.4).unwrap()],
        )
        .unwrap();
        let weights = NormalizedWeightField::new(s_g, s_d, s_a, 0.05).unwrap();
        let target_e = LandmarkRbfField::new(
            1.4,
            RbfKernel::CompactWendlandC2,
            vec![LandmarkRbfTerm::new(Point3::new(0.0, 0.0, 20.0), 30.0, 1.2).unwrap()],
        )
        .unwrap();

        let density_field = TargetStiffnessDensityField::new(
            weights.clone(),
            target_e.clone(),
            lookup.clone(),
            StiffnessTargetAxis::Axial,
        )
        .unwrap();
        let blended =
            BlendedLatticeField::new(BlendLatticeSpec::default(), weights.clone(), density_field.clone())
                .unwrap();

        let mut rng = DeterministicRng::new(0x571F_F001);
        for _ in 0..48 {
            let x0 = rng.range_f64(-25.0, 20.0);
            let y0 = rng.range_f64(-25.0, 20.0);
            let z0 = rng.range_f64(-25.0, 20.0);
            let bmin = Point3::new(x0, y0, z0);
            let bmax = Point3::new(
                x0 + rng.range_f64(0.5, 8.0),
                y0 + rng.range_f64(0.5, 8.0),
                z0 + rng.range_f64(0.5, 8.0),
            );
            let (d_lo, d_hi) = density_field.try_eval_interval(bmin, bmax).unwrap();
            let (f_lo, f_hi) = blended.try_eval_interval(bmin, bmax).unwrap();
            assert!(d_lo <= d_hi && f_lo <= f_hi);

            for _ in 0..8 {
                let p = Point3::new(
                    rng.range_f64(bmin.x, bmax.x),
                    rng.range_f64(bmin.y, bmax.y),
                    rng.range_f64(bmin.z, bmax.z),
                );
                let rho = density_field.try_eval(p).unwrap();
                assert!(
                    rho >= d_lo - 1e-9 && rho <= d_hi + 1e-9,
                    "density {rho} outside interval [{d_lo}, {d_hi}]"
                );
                let w = weights.eval_weights(p);
                let e_check = eval_blended_modulus(&lookup, w, rho, StiffnessTargetAxis::Axial).unwrap();
                assert!(
                    (e_check - target_e.eval(p)).abs() < 1e-6,
                    "blended modulus {e_check} != target {}",
                    target_e.eval(p)
                );

                let sdf = blended.try_eval(p).unwrap();
                assert!(
                    sdf >= f_lo - 1e-9 && sdf <= f_hi + 1e-9,
                    "blended sdf {sdf} outside interval [{f_lo}, {f_hi}]"
                );
            }
        }
    }
}
