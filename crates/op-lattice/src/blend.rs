//! Smooth spatial multi-topology blending of `Gyroid`, `OffsetDiamond`, and `ReEntrantAuxetic`
//! implicit lattice SDFs with conservative interval bounds and zero floating struts.
//!
//! All coordinates are in millimeters (`mm`, right-handed Z-up). Negative SDF values denote solid
//! struts/sheets and positive values denote open void channels.

use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::sync::Arc;

use fidget::context::Tree;
use nalgebra::Point3;
use op_core::{validate_aabb, IntervalField, OpError, OpResult, ScalarField};
use serde::{Deserialize, Serialize};

use crate::bridge::FidgetIntervalField;
use crate::unit_cells::{
    calibrate_density_param, TopologyKind, UnitCellSpec, AUXETIC_Z_RATIO,
};

const AUX_W_OUT: f64 = 0.12;
const AUX_W_IN: f64 = 0.38;

/// Spatial field providing normalized blending weights `[w_gyroid, w_diamond, w_auxetic]`
/// satisfying `w_i in [0, 1]` and `w_0 + w_1 + w_2 == 1.0`, along with conservative interval bounds.
pub trait TopologyWeightField: Send + Sync {
    /// Evaluates `[w_gyroid, w_diamond, w_auxetic]` at point `p` (`mm`).
    fn eval_weights(&self, p: Point3<f64>) -> [f64; 3];

    /// Evaluates conservative per-topology weight bounds `[(lo_0, hi_0), (lo_1, hi_1), (lo_2, hi_2)]`
    /// over the AABB `[min, max]`, each contained in `[0.0, 1.0]`.
    fn eval_weights_interval(&self, min: Point3<f64>, max: Point3<f64>) -> [(f64, f64); 3];
}

impl<T: TopologyWeightField + ?Sized> TopologyWeightField for Arc<T> {
    #[inline]
    fn eval_weights(&self, p: Point3<f64>) -> [f64; 3] {
        (**self).eval_weights(p)
    }

    #[inline]
    fn eval_weights_interval(&self, min: Point3<f64>, max: Point3<f64>) -> [(f64, f64); 3] {
        (**self).eval_weights_interval(min, max)
    }
}

impl<T: TopologyWeightField + ?Sized> TopologyWeightField for Box<T> {
    #[inline]
    fn eval_weights(&self, p: Point3<f64>) -> [f64; 3] {
        (**self).eval_weights(p)
    }

    #[inline]
    fn eval_weights_interval(&self, min: Point3<f64>, max: Point3<f64>) -> [(f64, f64); 3] {
        (**self).eval_weights_interval(min, max)
    }
}

/// Spatially constant normalized topology weights `[w_gyroid, w_diamond, w_auxetic]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConstantWeights {
    weights: [f64; 3],
}

impl ConstantWeights {
    /// Validates and normalizes non-negative weights `[gyroid, diamond, auxetic]`.
    pub fn new(raw: [f64; 3]) -> OpResult<Self> {
        for (i, w) in raw.iter().enumerate() {
            if !w.is_finite() || *w < 0.0 {
                return Err(OpError::invalid_parameter(
                    "weights",
                    format!("topology weight {i} must be finite and >= 0, got {w}"),
                ));
            }
        }
        let sum = raw[0] + raw[1] + raw[2];
        if sum <= 0.0 {
            return Err(OpError::invalid_parameter(
                "weights",
                "sum of topology weights must be > 0",
            ));
        }
        Ok(Self {
            weights: [raw[0] / sum, raw[1] / sum, raw[2] / sum],
        })
    }

    /// Returns pure weights selecting a single topology.
    pub fn pure(topology: TopologyKind) -> Self {
        match topology {
            TopologyKind::Gyroid => Self {
                weights: [1.0, 0.0, 0.0],
            },
            TopologyKind::OffsetDiamond => Self {
                weights: [0.0, 1.0, 0.0],
            },
            TopologyKind::ReEntrantAuxetic => Self {
                weights: [0.0, 0.0, 1.0],
            },
        }
    }

    pub const fn weights(&self) -> [f64; 3] {
        self.weights
    }
}

impl TopologyWeightField for ConstantWeights {
    #[inline]
    fn eval_weights(&self, _p: Point3<f64>) -> [f64; 3] {
        self.weights
    }

    #[inline]
    fn eval_weights_interval(&self, _min: Point3<f64>, _max: Point3<f64>) -> [(f64, f64); 3] {
        [
            (self.weights[0], self.weights[0]),
            (self.weights[1], self.weights[1]),
            (self.weights[2], self.weights[2]),
        ]
    }
}

/// Normalizes three non-negative spatial score [`IntervalField`]s `[g, d, a]` into weights
/// `w_i(x) = u_i(x) / sum_j u_j(x)` (`u_i = max(raw_i, 0) + floor`), preserving exact
/// conservative interval bounds.
#[derive(Debug, Clone)]
pub struct NormalizedWeightField<G, D, A> {
    gyroid: G,
    diamond: D,
    auxetic: A,
    floor: f64,
}

impl<G: IntervalField, D: IntervalField, A: IntervalField> NormalizedWeightField<G, D, A> {
    /// Creates a normalized weight field with non-negative `floor` added to each raw score.
    ///
    /// Using a small positive `floor` (e.g. `1e-4`) guarantees smooth `C^0/C^2` normalization
    /// without division by zero even when all raw scores approach zero.
    pub fn new(gyroid: G, diamond: D, auxetic: A, floor: f64) -> OpResult<Self> {
        if !floor.is_finite() || floor < 0.0 {
            return Err(OpError::invalid_parameter(
                "floor",
                "weight normalization floor must be finite and >= 0",
            ));
        }
        Ok(Self {
            gyroid,
            diamond,
            auxetic,
            floor,
        })
    }

    /// Evaluates normalized weights with explicit finite and positive-sum checks.
    pub fn try_eval_weights(&self, p: Point3<f64>) -> OpResult<[f64; 3]> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in NormalizedWeightField: {p:?}"
            )));
        }
        let raw = [
            self.gyroid.eval(p),
            self.diamond.eval(p),
            self.auxetic.eval(p),
        ];
        if !raw.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite raw topology weight at {p:?}: {raw:?}"
            )));
        }
        let u = [
            raw[0].max(0.0) + self.floor,
            raw[1].max(0.0) + self.floor,
            raw[2].max(0.0) + self.floor,
        ];
        let sum = u[0] + u[1] + u[2];
        if sum <= 0.0 {
            return Err(OpError::SdfError(format!(
                "all topology weights collapsed to zero at {p:?}"
            )));
        }
        Ok([u[0] / sum, u[1] / sum, u[2] / sum])
    }
}

impl<G: IntervalField, D: IntervalField, A: IntervalField> TopologyWeightField
    for NormalizedWeightField<G, D, A>
{
    fn eval_weights(&self, p: Point3<f64>) -> [f64; 3] {
        let u0 = self.gyroid.eval(p).max(0.0) + self.floor;
        let u1 = self.diamond.eval(p).max(0.0) + self.floor;
        let u2 = self.auxetic.eval(p).max(0.0) + self.floor;
        let sum = u0 + u1 + u2;
        if !sum.is_finite() || sum <= 0.0 {
            return [f64::NAN, f64::NAN, f64::NAN];
        }
        [u0 / sum, u1 / sum, u2 / sum]
    }

    fn eval_weights_interval(&self, min: Point3<f64>, max: Point3<f64>) -> [(f64, f64); 3] {
        let (g_lo, g_hi) = self.gyroid.eval_interval(min, max);
        let (d_lo, d_hi) = self.diamond.eval_interval(min, max);
        let (a_lo, a_hi) = self.auxetic.eval_interval(min, max);

        let u_lo = [
            g_lo.max(0.0) + self.floor,
            d_lo.max(0.0) + self.floor,
            a_lo.max(0.0) + self.floor,
        ];
        let u_hi = [
            g_hi.max(0.0) + self.floor,
            d_hi.max(0.0) + self.floor,
            a_hi.max(0.0) + self.floor,
        ];
        if !u_lo.iter().chain(&u_hi).all(|v| v.is_finite()) {
            return [(f64::NAN, f64::NAN); 3];
        }

        let mut bounds = [(0.0, 1.0); 3];
        for i in 0..3 {
            let other_lo: f64 = (0..3).filter(|&j| j != i).map(|j| u_lo[j]).sum();
            let other_hi: f64 = (0..3).filter(|&j| j != i).map(|j| u_hi[j]).sum();

            let lo = if u_lo[i] == 0.0 {
                0.0
            } else {
                (u_lo[i] / (u_lo[i] + other_hi)).clamp(0.0, 1.0)
            };
            let hi = if u_hi[i] == 0.0 {
                0.0
            } else if other_lo == 0.0 {
                1.0
            } else {
                (u_hi[i] / (u_hi[i] + other_lo)).clamp(0.0, 1.0)
            };
            bounds[i] = (lo.min(hi), lo.max(hi));
        }
        bounds
    }
}

/// Smooth `C^infty` softmax normalization of three unconstrained score [`IntervalField`]s:
/// `w_i(p) = exp(s_i(p) / tau) / sum_j exp(s_j(p) / tau)`.
#[derive(Debug, Clone)]
pub struct SoftmaxWeightField<G, D, A> {
    gyroid: G,
    diamond: D,
    auxetic: A,
    temperature: f64,
}

impl<G: IntervalField, D: IntervalField, A: IntervalField> SoftmaxWeightField<G, D, A> {
    /// Creates a softmax weight field with `temperature > 0.0`.
    pub fn new(gyroid: G, diamond: D, auxetic: A, temperature: f64) -> OpResult<Self> {
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(OpError::invalid_parameter(
                "temperature",
                "softmax temperature must be finite and > 0",
            ));
        }
        Ok(Self {
            gyroid,
            diamond,
            auxetic,
            temperature,
        })
    }
}

impl<G: IntervalField, D: IntervalField, A: IntervalField> TopologyWeightField
    for SoftmaxWeightField<G, D, A>
{
    fn eval_weights(&self, p: Point3<f64>) -> [f64; 3] {
        let s = [
            self.gyroid.eval(p) / self.temperature,
            self.diamond.eval(p) / self.temperature,
            self.auxetic.eval(p) / self.temperature,
        ];
        if !s.iter().all(|v| v.is_finite()) {
            return [f64::NAN, f64::NAN, f64::NAN];
        }
        let m = s[0].max(s[1]).max(s[2]);
        let e = [(s[0] - m).exp(), (s[1] - m).exp(), (s[2] - m).exp()];
        let sum = e[0] + e[1] + e[2];
        [e[0] / sum, e[1] / sum, e[2] / sum]
    }

    fn eval_weights_interval(&self, min: Point3<f64>, max: Point3<f64>) -> [(f64, f64); 3] {
        let ivs = [
            self.gyroid.eval_interval(min, max),
            self.diamond.eval_interval(min, max),
            self.auxetic.eval_interval(min, max),
        ];
        if !ivs.iter().all(|(lo, hi)| lo.is_finite() && hi.is_finite()) {
            return [(f64::NAN, f64::NAN); 3];
        }
        let inv_t = 1.0 / self.temperature;
        let mut out = [(0.0, 1.0); 3];
        for i in 0..3 {
            let mut denom_hi = 1.0;
            let mut denom_lo = 1.0;
            for (j, &(sj_lo, sj_hi)) in ivs.iter().enumerate() {
                if j == i {
                    continue;
                }
                denom_hi += ((sj_hi - ivs[i].0) * inv_t).exp();
                denom_lo += ((sj_lo - ivs[i].1) * inv_t).exp();
            }
            let lo = (1.0 / denom_hi).clamp(0.0, 1.0);
            let hi = (1.0 / denom_lo).clamp(0.0, 1.0);
            out[i] = (lo.min(hi), lo.max(hi));
        }
        out
    }
}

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

    /// Evaluates a batch of points using `fidget` SIMD slice evaluation for TPMS bases.
    pub fn eval_batch(&self, points: &[Point3<f64>]) -> OpResult<Vec<f64>> {
        if points.is_empty() {
            return Ok(Vec::new());
        }
        let mut rhos = Vec::with_capacity(points.len());
        let mut weights = Vec::with_capacity(points.len());
        let mut need_g = false;
        let mut need_d = false;

        for (i, &p) in points.iter().enumerate() {
            let rho = self.density.eval(p);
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
            rhos.push(rho);
            weights.push(w);
        }

        let g_vals = if need_g {
            self.gyroid_base.eval_batch(points)?
        } else {
            Vec::new()
        };
        let d_vals = if need_d {
            self.diamond_base.eval_batch(points)?
        } else {
            Vec::new()
        };
        let aux_cell = self.spec.cell_sizes_mm[2];

        let mut out = Vec::with_capacity(points.len());
        for i in 0..points.len() {
            let p = points[i];
            let rho = rhos[i];
            let w = weights[i];
            let f_g = if w[0] > 0.0 {
                let t_g = calibrate_density_param(TopologyKind::Gyroid, rho)?;
                g_vals[i] - t_g / self.gyroid_grad_norm
            } else {
                0.0
            };
            let f_d = if w[1] > 0.0 {
                let t_d = calibrate_density_param(TopologyKind::OffsetDiamond, rho)?;
                d_vals[i] + t_d / self.diamond_grad_norm
            } else {
                0.0
            };
            let f_a = if w[2] > 0.0 {
                let r_a = calibrate_density_param(TopologyKind::ReEntrantAuxetic, rho)? * aux_cell;
                eval_auxetic_at_radius(p, aux_cell, r_a)
            } else {
                0.0
            };

            let val = combine_sdf_values(w, [f_g, f_d, f_a], self.spec.transition_reinforcement_mm);
            if !val.is_finite() {
                return Err(OpError::SdfError(format!(
                    "non-finite blended SDF at batch index {i}"
                )));
            }
            out.push(val);
        }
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

/// Exact tight linear-programming bounds for `sum_i w_i * f_i` subject to
/// `w_i in [w_lo, w_hi]`, `sum_i w_i = 1`, and `f_i in [f_lo, f_hi]`.
fn simplex_weighted_interval(w_ivs: [(f64, f64); 3], f_ivs: [(f64, f64); 3]) -> (f64, f64) {
    let w_lo = [
        w_ivs[0].0.clamp(0.0, 1.0),
        w_ivs[1].0.clamp(0.0, 1.0),
        w_ivs[2].0.clamp(0.0, 1.0),
    ];
    let w_hi = [
        w_ivs[0].1.clamp(w_lo[0], 1.0),
        w_ivs[1].1.clamp(w_lo[1], 1.0),
        w_ivs[2].1.clamp(w_lo[2], 1.0),
    ];
    let sum_lo = w_lo[0] + w_lo[1] + w_lo[2];
    let sum_hi = w_hi[0] + w_hi[1] + w_hi[2];

    // Guard against tiny floating-point overshoot breaking simplex feasibility.
    if sum_lo <= 1.0 + 1e-12 && sum_hi >= 1.0 - 1e-12 {
        let mut order_asc = [0usize, 1, 2];
        order_asc.sort_by(|&a, &b| f_ivs[a].0.total_cmp(&f_ivs[b].0));
        let mut rem = (1.0 - sum_lo).max(0.0);
        let mut lo = 0.0;
        for &idx in &order_asc {
            let add = rem.min((w_hi[idx] - w_lo[idx]).max(0.0));
            lo += (w_lo[idx] + add) * f_ivs[idx].0;
            rem -= add;
        }

        let mut order_desc = [0usize, 1, 2];
        order_desc.sort_by(|&a, &b| f_ivs[b].1.total_cmp(&f_ivs[a].1));
        let mut rem_hi = (1.0 - sum_lo).max(0.0);
        let mut hi = 0.0;
        for &idx in &order_desc {
            let add = rem_hi.min((w_hi[idx] - w_lo[idx]).max(0.0));
            hi += (w_lo[idx] + add) * f_ivs[idx].1;
            rem_hi -= add;
        }
        return (lo.min(hi), lo.max(hi));
    }

    // Conservative product fallback if weight bounds were slightly inconsistent.
    let mut lo = 0.0;
    let mut hi = 0.0;
    for i in 0..3 {
        let min_term = if f_ivs[i].0 >= 0.0 {
            w_lo[i] * f_ivs[i].0
        } else {
            w_hi[i] * f_ivs[i].0
        };
        let max_term = if f_ivs[i].1 >= 0.0 {
            w_hi[i] * f_ivs[i].1
        } else {
            w_lo[i] * f_ivs[i].1
        };
        lo += min_term;
        hi += max_term;
    }
    (lo, hi)
}

/// Directional modulus selector for target-stiffness-to-density inversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StiffnessTargetAxis {
    /// Axial `+Z` effective modulus (`E_axial`, aligned with tibial pylon/build axis).
    Axial,
    /// Transverse/radial XY effective modulus (`E_radial`).
    Radial,
    /// Isotropic-equivalent Voigt average `(E_axial + 2 * E_radial) / 3`.
    Mean,
}

/// Homogenized orthotropic unit-cell mechanical properties returned by an [`OrthotropicStiffnessLookup`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrthotropicCellEstimate {
    /// Effective axial (`+Z`) Young's modulus (`MPa`).
    pub e_axial_mpa: f64,
    /// Effective radial/transverse (`X/Y`) Young's modulus (`MPa`).
    pub e_radial_mpa: f64,
    /// Effective axial-to-radial Poisson's ratio (`nu_zx` / `nu_zy`).
    pub nu_axial_radial: f64,
    /// Compressive buckling onset engineering strain in `(0.0, 1.0]`.
    pub buckling_onset_strain: f64,
}

impl OrthotropicCellEstimate {
    /// Validates that all orthotropic mechanical properties are finite and physically admissible.
    pub fn validate(&self) -> OpResult<()> {
        if !self.e_axial_mpa.is_finite() || self.e_axial_mpa <= 0.0 {
            return Err(OpError::invalid_parameter(
                "e_axial_mpa",
                format!("axial modulus must be finite and > 0 MPa, got {}", self.e_axial_mpa),
            ));
        }
        if !self.e_radial_mpa.is_finite() || self.e_radial_mpa <= 0.0 {
            return Err(OpError::invalid_parameter(
                "e_radial_mpa",
                format!("radial modulus must be finite and > 0 MPa, got {}", self.e_radial_mpa),
            ));
        }
        if !self.nu_axial_radial.is_finite() || !(-1.0..=0.55).contains(&self.nu_axial_radial) {
            return Err(OpError::invalid_parameter(
                "nu_axial_radial",
                format!(
                    "axial-radial Poisson ratio must be finite and in [-1.0, 0.55], got {}",
                    self.nu_axial_radial
                ),
            ));
        }
        if !self.buckling_onset_strain.is_finite()
            || self.buckling_onset_strain <= 0.0
            || self.buckling_onset_strain > 1.0
        {
            return Err(OpError::invalid_parameter(
                "buckling_onset_strain",
                format!(
                    "buckling onset strain must be finite and in (0.0, 1.0], got {}",
                    self.buckling_onset_strain
                ),
            ));
        }
        Ok(())
    }

    /// Selects the modulus (`MPa`) corresponding to `axis`.
    #[inline]
    pub const fn modulus(&self, axis: StiffnessTargetAxis) -> f64 {
        match axis {
            StiffnessTargetAxis::Axial => self.e_axial_mpa,
            StiffnessTargetAxis::Radial => self.e_radial_mpa,
            StiffnessTargetAxis::Mean => (self.e_axial_mpa + 2.0 * self.e_radial_mpa) / 3.0,
        }
    }
}

/// Abstract orthotropic RVE lookup provider (implemented by `op_rve` on native and adaptable on WASM).
pub trait OrthotropicStiffnessLookup: Send + Sync {
    /// Queries homogenized orthotropic properties for `(topology, relative_density)`.
    fn lookup_orthotropic(
        &self,
        topology: TopologyKind,
        relative_density: f64,
    ) -> OpResult<OrthotropicCellEstimate>;

    /// Returns the valid `[min_density, max_density]` range supported for `topology`.
    fn density_bounds(&self, _topology: TopologyKind) -> (f64, f64) {
        (
            UnitCellSpec::MIN_RELATIVE_DENSITY,
            UnitCellSpec::MAX_RELATIVE_DENSITY,
        )
    }
}

impl<T: OrthotropicStiffnessLookup + ?Sized> OrthotropicStiffnessLookup for Arc<T> {
    #[inline]
    fn lookup_orthotropic(
        &self,
        topology: TopologyKind,
        relative_density: f64,
    ) -> OpResult<OrthotropicCellEstimate> {
        (**self).lookup_orthotropic(topology, relative_density)
    }

    #[inline]
    fn density_bounds(&self, topology: TopologyKind) -> (f64, f64) {
        (**self).density_bounds(topology)
    }
}

impl<T: OrthotropicStiffnessLookup + ?Sized> OrthotropicStiffnessLookup for Box<T> {
    #[inline]
    fn lookup_orthotropic(
        &self,
        topology: TopologyKind,
        relative_density: f64,
    ) -> OpResult<OrthotropicCellEstimate> {
        (**self).lookup_orthotropic(topology, relative_density)
    }

    #[inline]
    fn density_bounds(&self, topology: TopologyKind) -> (f64, f64) {
        (**self).density_bounds(topology)
    }
}

/// Piecewise-linear orthotropic stiffness lookup built from sorted `(relative_density, props)`
/// curves for `[Gyroid, OffsetDiamond, ReEntrantAuxetic]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TabulatedStiffnessLookup {
    curves: [Vec<(f64, OrthotropicCellEstimate)>; 3],
}

impl TabulatedStiffnessLookup {
    /// Builds and validates a piecewise-linear lookup from 3 topology curves.
    pub fn new(curves: [Vec<(f64, OrthotropicCellEstimate)>; 3]) -> OpResult<Self> {
        for (idx, curve) in curves.iter().enumerate() {
            if curve.len() < 2 {
                return Err(OpError::invalid_parameter(
                    "curves",
                    format!("topology curve {idx} must have at least 2 density points"),
                ));
            }
            let mut prev_rho = f64::NEG_INFINITY;
            let mut prev_axial = 0.0_f64;
            let mut prev_radial = 0.0_f64;
            for (k, &(rho, props)) in curve.iter().enumerate() {
                if !rho.is_finite()
                    || !(UnitCellSpec::MIN_RELATIVE_DENSITY..=UnitCellSpec::MAX_RELATIVE_DENSITY)
                        .contains(&rho)
                {
                    return Err(OpError::invalid_parameter(
                        "relative_density",
                        format!("curve {idx} knot {k} density {rho} out of [0.15, 0.60]"),
                    ));
                }
                if rho <= prev_rho {
                    return Err(OpError::invalid_parameter(
                        "relative_density",
                        format!("curve {idx} densities must be strictly increasing"),
                    ));
                }
                props.validate()?;
                if k > 0 && (props.e_axial_mpa < prev_axial || props.e_radial_mpa < prev_radial) {
                    return Err(OpError::invalid_parameter(
                        "curves",
                        format!("curve {idx} stiffness must be monotonically non-decreasing at knot {k}"),
                    ));
                }
                prev_rho = rho;
                prev_axial = props.e_axial_mpa;
                prev_radial = props.e_radial_mpa;
            }
        }
        Ok(Self { curves })
    }

    const fn topology_idx(topology: TopologyKind) -> usize {
        match topology {
            TopologyKind::Gyroid => 0,
            TopologyKind::OffsetDiamond => 1,
            TopologyKind::ReEntrantAuxetic => 2,
        }
    }
}

impl OrthotropicStiffnessLookup for TabulatedStiffnessLookup {
    fn lookup_orthotropic(
        &self,
        topology: TopologyKind,
        relative_density: f64,
    ) -> OpResult<OrthotropicCellEstimate> {
        let curve = &self.curves[Self::topology_idx(topology)];
        let min_rho = curve[0].0;
        let max_rho = curve[curve.len() - 1].0;
        if !relative_density.is_finite() || relative_density < min_rho || relative_density > max_rho
        {
            return Err(OpError::invalid_parameter(
                "relative_density",
                format!(
                    "relative density {relative_density} outside tabulated bounds [{min_rho}, {max_rho}]"
                ),
            ));
        }

        for pair in curve.windows(2) {
            let (r0, p0) = pair[0];
            let (r1, p1) = pair[1];
            if relative_density <= r1 {
                let t = ((relative_density - r0) / (r1 - r0)).clamp(0.0, 1.0);
                return Ok(OrthotropicCellEstimate {
                    e_axial_mpa: p0.e_axial_mpa + t * (p1.e_axial_mpa - p0.e_axial_mpa),
                    e_radial_mpa: p0.e_radial_mpa + t * (p1.e_radial_mpa - p0.e_radial_mpa),
                    nu_axial_radial: p0.nu_axial_radial
                        + t * (p1.nu_axial_radial - p0.nu_axial_radial),
                    buckling_onset_strain: p0.buckling_onset_strain
                        + t * (p1.buckling_onset_strain - p0.buckling_onset_strain),
                });
            }
        }
        Ok(curve[curve.len() - 1].1)
    }

    fn density_bounds(&self, topology: TopologyKind) -> (f64, f64) {
        let curve = &self.curves[Self::topology_idx(topology)];
        (curve[0].0, curve[curve.len() - 1].0)
    }
}

/// Inverts a pure-topology target modulus `target_modulus_mpa` (`MPa`) into relative density `rho`
/// by deterministic bisection over the lookup table's valid density domain.
pub fn invert_target_stiffness_to_density(
    lookup: &dyn OrthotropicStiffnessLookup,
    topology: TopologyKind,
    target_modulus_mpa: f64,
    axis: StiffnessTargetAxis,
) -> OpResult<f64> {
    let w = ConstantWeights::pure(topology).weights();
    invert_blended_stiffness_to_density(lookup, w, target_modulus_mpa, axis)
}

/// Inverts a Voigt-blended target modulus `sum_i w_i * E_i(rho) == target_modulus_mpa` (`MPa`)
/// into relative density `rho` via deterministic bisection over the shared density domain.
pub fn invert_blended_stiffness_to_density(
    lookup: &dyn OrthotropicStiffnessLookup,
    weights: [f64; 3],
    target_modulus_mpa: f64,
    axis: StiffnessTargetAxis,
) -> OpResult<f64> {
    if !target_modulus_mpa.is_finite() || target_modulus_mpa <= 0.0 {
        return Err(OpError::invalid_parameter(
            "target_modulus_mpa",
            format!("target modulus must be finite and > 0 MPa, got {target_modulus_mpa}"),
        ));
    }
    let mut sum_w = 0.0;
    for (i, &wi) in weights.iter().enumerate() {
        if !wi.is_finite() || wi < -1e-12 {
            return Err(OpError::invalid_parameter(
                "weights",
                format!("topology weight {i} must be finite and >= 0, got {wi}"),
            ));
        }
        sum_w += wi.max(0.0);
    }
    if (sum_w - 1.0).abs() > 1e-6 {
        return Err(OpError::invalid_parameter(
            "weights",
            format!("topology weights must sum to 1.0, got {sum_w}"),
        ));
    }

    let (mut rho_lo, mut rho_hi) = shared_density_bounds(lookup)?;
    let e_lo = eval_blended_modulus(lookup, weights, rho_lo, axis)?;
    let e_hi = eval_blended_modulus(lookup, weights, rho_hi, axis)?;

    if target_modulus_mpa < e_lo - 1e-9 || target_modulus_mpa > e_hi + 1e-9 {
        return Err(OpError::invalid_parameter(
            "target_modulus_mpa",
            format!(
                "target modulus {target_modulus_mpa:.4} MPa outside achievable range [{e_lo:.4}, {e_hi:.4}] MPa for weights {weights:?}"
            ),
        ));
    }
    if target_modulus_mpa <= e_lo {
        return Ok(rho_lo);
    }
    if target_modulus_mpa >= e_hi {
        return Ok(rho_hi);
    }

    for _ in 0..48 {
        let mid = 0.5 * (rho_lo + rho_hi);
        let e_mid = eval_blended_modulus(lookup, weights, mid, axis)?;
        if e_mid < target_modulus_mpa {
            rho_lo = mid;
        } else {
            rho_hi = mid;
        }
    }
    Ok(0.5 * (rho_lo + rho_hi))
}

fn shared_density_bounds(lookup: &dyn OrthotropicStiffnessLookup) -> OpResult<(f64, f64)> {
    let mut rho_lo = UnitCellSpec::MIN_RELATIVE_DENSITY;
    let mut rho_hi = UnitCellSpec::MAX_RELATIVE_DENSITY;
    for topo in TopologyKind::all() {
        let (lo, hi) = lookup.density_bounds(topo);
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            return Err(OpError::invalid_parameter(
                "density_bounds",
                format!("invalid density bounds ({lo}, {hi}) for {topo:?}"),
            ));
        }
        rho_lo = rho_lo.max(lo);
        rho_hi = rho_hi.min(hi);
    }
    if rho_lo >= rho_hi {
        return Err(OpError::invalid_parameter(
            "density_bounds",
            "topologies do not share a valid density interval",
        ));
    }
    Ok((rho_lo, rho_hi))
}

fn eval_blended_modulus(
    lookup: &dyn OrthotropicStiffnessLookup,
    weights: [f64; 3],
    rho: f64,
    axis: StiffnessTargetAxis,
) -> OpResult<f64> {
    let topos = TopologyKind::all();
    let mut sum = 0.0;
    for (i, &wi) in weights.iter().enumerate() {
        if wi > 0.0 {
            let props = lookup.lookup_orthotropic(topos[i], rho)?;
            sum += wi * props.modulus(axis);
        }
    }
    Ok(sum)
}

/// Spatial relative-density [`IntervalField`] obtained by inverting a target modulus field
/// `E_target(x)` (`MPa`) against an [`OrthotropicStiffnessLookup`] (such as `op-rve`'s
/// pre-baked TPU table) and a [`TopologyWeightField`].
#[derive(Debug, Clone)]
pub struct TargetStiffnessDensityField<W, E, L> {
    weights: W,
    target_modulus_mpa: E,
    lookup: L,
    axis: StiffnessTargetAxis,
    rho_min: f64,
    rho_max: f64,
}

impl<W: TopologyWeightField, E: IntervalField, L: OrthotropicStiffnessLookup>
    TargetStiffnessDensityField<W, E, L>
{
    /// Creates a stiffness-driven density field with validated lookup bounds.
    pub fn new(
        weights: W,
        target_modulus_mpa: E,
        lookup: L,
        axis: StiffnessTargetAxis,
    ) -> OpResult<Self> {
        let (rho_min, rho_max) = shared_density_bounds(&lookup)?;
        // Validate lookup endpoints upfront across all 3 topologies.
        for topo in TopologyKind::all() {
            lookup.lookup_orthotropic(topo, rho_min)?.validate()?;
            lookup.lookup_orthotropic(topo, rho_max)?.validate()?;
        }
        Ok(Self {
            weights,
            target_modulus_mpa,
            lookup,
            axis,
            rho_min,
            rho_max,
        })
    }

    pub const fn axis(&self) -> StiffnessTargetAxis {
        self.axis
    }

    pub const fn density_range(&self) -> (f64, f64) {
        (self.rho_min, self.rho_max)
    }

    /// Evaluates the inverted relative density at point `p` (`mm`), returning a typed `OpError`
    /// if the target stiffness falls outside the lookup table's achievable modulus envelope.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in TargetStiffnessDensityField: {p:?}"
            )));
        }
        let w = self.weights.eval_weights(p);
        let target_e = self.target_modulus_mpa.eval(p);
        invert_blended_stiffness_to_density(&self.lookup, w, target_e, self.axis)
    }

    /// Evaluates conservative `[rho_lo, rho_hi]` bounds over AABB `[min, max]` with explicit validation.
    pub fn try_eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> OpResult<(f64, f64)> {
        validate_aabb(min, max)?;
        let (lo, hi) = self.eval_interval(min, max);
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(OpError::SdfError(format!(
                "TargetStiffnessDensityField interval produced invalid bounds ({lo}, {hi})"
            )));
        }
        Ok((lo, hi))
    }

    fn modulus_bounds_at_rho(&self, w_ivs: [(f64, f64); 3], rho: f64) -> Option<(f64, f64)> {
        let topos = TopologyKind::all();
        let mut e_ivs = [(0.0, 0.0); 3];
        for i in 0..3 {
            if w_ivs[i].1 > 0.0 {
                let m = self.lookup.lookup_orthotropic(topos[i], rho).ok()?.modulus(self.axis);
                e_ivs[i] = (m, m);
            }
        }
        Some(simplex_weighted_interval(w_ivs, e_ivs))
    }
}

impl<W: TopologyWeightField, E: IntervalField, L: OrthotropicStiffnessLookup> ScalarField
    for TargetStiffnessDensityField<W, E, L>
{
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.try_eval(p).unwrap_or(f64::NAN)
    }
}

impl<W: TopologyWeightField, E: IntervalField, L: OrthotropicStiffnessLookup> IntervalField
    for TargetStiffnessDensityField<W, E, L>
{
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if !min.coords.iter().all(|v| v.is_finite())
            || !max.coords.iter().all(|v| v.is_finite())
            || min.x > max.x
            || min.y > max.y
            || min.z > max.z
        {
            return (f64::NAN, f64::NAN);
        }
        let (e_lo, e_hi) = self.target_modulus_mpa.eval_interval(min, max);
        if !e_lo.is_finite() || !e_hi.is_finite() || e_lo > e_hi || e_hi <= 0.0 {
            return (f64::NAN, f64::NAN);
        }
        let w_ivs = self.weights.eval_weights_interval(min, max);
        if !w_ivs
            .iter()
            .all(|(lo, hi)| lo.is_finite() && hi.is_finite() && *lo <= *hi)
        {
            return (f64::NAN, f64::NAN);
        }

        let Some((f_min_at_lo, f_max_at_lo)) = self.modulus_bounds_at_rho(w_ivs, self.rho_min) else {
            return (f64::NAN, f64::NAN);
        };
        let Some((f_min_at_hi, f_max_at_hi)) = self.modulus_bounds_at_rho(w_ivs, self.rho_max) else {
            return (f64::NAN, f64::NAN);
        };
        if e_hi < f_min_at_lo - 1e-9 || e_lo > f_max_at_hi + 1e-9 {
            return (f64::NAN, f64::NAN);
        }

        // Solve f_max(rho_lo) = e_lo for the minimum possible density in the box.
        let rho_lo = if e_lo <= f_max_at_lo {
            self.rho_min
        } else if e_lo >= f_max_at_hi {
            self.rho_max
        } else {
            let mut a = self.rho_min;
            let mut b = self.rho_max;
            for _ in 0..40 {
                let mid = 0.5 * (a + b);
                let Some((_, f_max_mid)) = self.modulus_bounds_at_rho(w_ivs, mid) else {
                    return (f64::NAN, f64::NAN);
                };
                if f_max_mid < e_lo {
                    a = mid;
                } else {
                    b = mid;
                }
            }
            a
        };

        // Solve f_min(rho_hi) = e_hi for the maximum possible density in the box.
        let rho_hi = if e_hi >= f_min_at_hi {
            self.rho_max
        } else if e_hi <= f_min_at_lo {
            self.rho_min
        } else {
            let mut a = self.rho_min;
            let mut b = self.rho_max;
            for _ in 0..40 {
                let mid = 0.5 * (a + b);
                let Some((f_min_mid, _)) = self.modulus_bounds_at_rho(w_ivs, mid) else {
                    return (f64::NAN, f64::NAN);
                };
                if f_min_mid <= e_hi {
                    a = mid;
                } else {
                    b = mid;
                }
            }
            b
        };

        let eps = 1e-11;
        (
            (rho_lo - eps).clamp(self.rho_min, self.rho_max),
            (rho_hi + eps).clamp(self.rho_min, self.rho_max),
        )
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
    let baz = b[2] - a[2];
    let ba2 = bax * bax + bay * bay + baz * baz;
    let dot = pax * bax + pay * bay + paz * baz;
    let h = (dot / ba2).clamp(0.0, 1.0);
    let dx = pax - h * bax;
    let dy = pay - h * bay;
    let dz = paz - h * baz;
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
    use crate::unit_cells::{build_unit_cell_tree, eval_tree_points};

    #[test]
    fn blend_weight_normalization_and_interval_soundness() {
        let f_g = LandmarkRbfField::new(
            0.2,
            RbfKernel::CompactWendlandC2,
            vec![LandmarkRbfTerm::new(Point3::new(0.0, 40.0, -50.0), 30.0, 1.4).unwrap()],
        )
        .unwrap();
        let f_d = LandmarkRbfField::new(
            0.25,
            RbfKernel::CompactWendlandC2,
            vec![LandmarkRbfTerm::new(Point3::new(0.0, 45.0, 0.0), 28.0, 1.8).unwrap()],
        )
        .unwrap();
        let f_a = LandmarkRbfField::new(
            0.15,
            RbfKernel::CompactWendlandC2,
            vec![LandmarkRbfTerm::new(Point3::new(0.0, -45.0, -60.0), 38.0, 1.6).unwrap()],
        )
        .unwrap();

        let norm = NormalizedWeightField::new(f_g.clone(), f_d.clone(), f_a.clone(), 0.02).unwrap();
        let soft = SoftmaxWeightField::new(f_g, f_d, f_a, 0.5).unwrap();

        let mut rng = DeterministicRng::new(0xB1E4_D001);
        for _ in 0..60 {
            let x0 = rng.range_f64(-60.0, 60.0);
            let y0 = rng.range_f64(-60.0, 60.0);
            let z0 = rng.range_f64(-150.0, 30.0);
            let bmin = Point3::new(x0, y0, z0);
            let bmax = Point3::new(
                x0 + rng.range_f64(1.0, 18.0),
                y0 + rng.range_f64(1.0, 18.0),
                z0 + rng.range_f64(1.0, 18.0),
            );

            for wf in [&norm as &dyn TopologyWeightField, &soft as &dyn TopologyWeightField] {
                let w_ivs = wf.eval_weights_interval(bmin, bmax);
                for (lo, hi) in w_ivs {
                    assert!(lo.is_finite() && hi.is_finite());
                    assert!(lo >= -1e-12 && hi <= 1.0 + 1e-12 && lo <= hi);
                }
                for _ in 0..16 {
                    let p = Point3::new(
                        rng.range_f64(bmin.x, bmax.x),
                        rng.range_f64(bmin.y, bmax.y),
                        rng.range_f64(bmin.z, bmax.z),
                    );
                    let w = wf.eval_weights(p);
                    let sum = w[0] + w[1] + w[2];
                    assert!((sum - 1.0).abs() < 1e-12, "weights did not sum to 1: {w:?}");
                    for i in 0..3 {
                        assert!(w[i] >= 0.0 && w[i] <= 1.0);
                        assert!(
                            w[i] >= w_ivs[i].0 - 1e-12 && w[i] <= w_ivs[i].1 + 1e-12,
                            "weight {i} value {} outside interval {:?}",
                            w[i],
                            w_ivs[i]
                        );
                    }
                }
            }
        }

        // Invalid parameters must return typed OpError.
        assert!(ConstantWeights::new([-0.1, 0.5, 0.6]).is_err());
        assert!(ConstantWeights::new([0.0, 0.0, 0.0]).is_err());
        assert!(NormalizedWeightField::new(
            ConstantField::new(0.0).unwrap(),
            ConstantField::new(0.0).unwrap(),
            ConstantField::new(0.0).unwrap(),
            -0.01
        )
        .is_err());
        assert!(SoftmaxWeightField::new(
            ConstantField::new(0.0).unwrap(),
            ConstantField::new(0.0).unwrap(),
            ConstantField::new(0.0).unwrap(),
            0.0
        )
        .is_err());
    }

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
