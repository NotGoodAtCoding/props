//! Orthotropic stiffness lookup traits, target-modulus-to-density inversion, and spatial
//! density fields driven by RVE lookup tables.

use std::sync::Arc;

use nalgebra::Point3;
use op_core::{validate_aabb, IntervalField, OpError, OpResult, ScalarField};
use serde::{Deserialize, Serialize};

use crate::unit_cells::{TopologyKind, UnitCellSpec};
use crate::weights::{simplex_weighted_interval, ConstantWeights, TopologyWeightField};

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
                        format!(
                            "curve {idx} stiffness must be monotonically non-decreasing at knot {k}"
                        ),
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

pub(crate) fn eval_blended_modulus(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stiffness_inversion_pure_round_trip_and_bounds() {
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
    }
}
