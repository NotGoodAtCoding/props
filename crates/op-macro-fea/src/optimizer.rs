//! Field-driven multi-topology prosthetic liner optimizer (`op-macro-fea`).
//!
//! Maps biomechanical FEA contact pressure `P(x)` (`MPa`) and diurnal volume-sensitivity `V(x)`
//! (`mm/MPa`) onto `op-lattice` multi-topology blending weights (`Gyroid` for bony relief,
//! `OffsetDiamond` for load transfer, `ReEntrantAuxetic` for volume-swing zones) and spatially
//! graded relative densities `rho(x)` inverted via `op-rve`'s pre-baked orthotropic TPU table.

use std::sync::Arc;
use std::time::Instant;

use nalgebra::Point3;
use op_core::{
    validate_aabb, DensityOverrideTerm, IntervalField, OpError, OpResult, ScalarField,
};
use op_fem_core::NeoHookeanMaterial;
use op_lattice::{
    invert_blended_stiffness_to_density, invert_target_stiffness_to_density, BlendLatticeSpec,
    BlendedLatticeField, OrthotropicStiffnessLookup, StiffnessTargetAxis, TopologyKind,
    TopologyWeightField, UnitCellSpec,
};
use op_rve::{query_tpu_rve, RveFilamentLookup, RveTopology, TpuFilament};
use serde::{Deserialize, Serialize};

use crate::extruded_mesh::ExtrudedLinerMesh;
use crate::load_cases::{
    solve_stance_load_case, solve_uniform_clinical_load_cases, solve_volume_swing_load_case,
    ClinicalLoadCaseKind, ClinicalLoadCasesConfig, ClinicalLoadCasesResult, NodalSurfaceScalarField,
    SingleLoadCaseResult,
};
use crate::winkler_limb::WinklerFoundation;

/// Configuration for field-driven multi-topology liner optimization using `op-rve`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizerConfig {
    /// Target compliant TPU filament profile in `op-rve`'s pre-baked lookup table.
    pub filament: TpuFilament,
    /// Orthotropic modulus axis inverted via `op-rve` (`Mean` matches isotropic Voigt modulus).
    pub stiffness_axis: StiffnessTargetAxis,
    /// Minimum allowable lattice relative density (`>= 0.15`).
    pub min_relative_density: f64,
    /// Maximum allowable lattice relative density (`<= 0.60`).
    pub max_relative_density: f64,
    /// Nominal reference density in `[min_relative_density, max_relative_density]`.
    pub base_relative_density: f64,
    /// Bony prominence relief intensity in `[0.0, 1.0]` (drives low-density `Gyroid`).
    pub bony_relief_softness: f64,
    /// Volume-swing accommodation in `[0.0, 1.0]` (drives `ReEntrantAuxetic` over high `V(x)`).
    pub volume_swing_accommodation: f64,
    /// Load-transfer stiffening intensity in `[0.0, 1.0]` (drives high-density `OffsetDiamond`).
    pub load_transfer_stiffening: f64,
    /// Fraction of peak pressure (`(0.05, 1.0]`) at which bony relief reaches saturation.
    pub pressure_relief_knee_fraction: f64,
    /// Fraction of peak `V(x)` (`(0.05, 1.0]`) at which volume-swing response reaches saturation.
    pub volume_swing_knee_fraction: f64,
    /// Shaping exponent (`> 0`) applied to normalized pressure `p_norm`.
    pub pressure_exponent: f64,
    /// Shaping exponent (`> 0`) applied to normalized volume-sensitivity `v_norm`.
    pub volume_exponent: f64,
    /// Weight (`0.0..=1.0`) blending `+5%` volume-gain pressure into bony relief demand so lateral
    /// prominences like the fibular head are also offloaded across diurnal swelling.
    pub volume_gain_pressure_weight: f64,
    /// Positive smoothing floor (`> 0`) preventing zero-weight singularities.
    pub weight_floor: f64,
    /// Multi-topology blending parameters (`cell_sizes_mm`, `min_strut_thickness_mm`, etc.).
    pub blend_spec: BlendLatticeSpec,
    /// Maximum closed-loop FEA verification / sensitivity-update iterations (`>= 1`).
    pub max_iterations: usize,
    /// Minimum required peak contact pressure reduction fraction (`0.20` = `20%`).
    pub min_required_pressure_reduction: f64,
    /// Whether to also solve `-5%` and `+5%` volume-swing verification on the final design.
    pub verify_volume_swing: bool,
    /// Optional clinician-pinned localized relative density overrides (e.g., `-0.15` over pain pins).
    #[serde(default)]
    pub density_overrides: Vec<DensityOverrideTerm>,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self {
            filament: TpuFilament::Tpu85A,
            stiffness_axis: StiffnessTargetAxis::Mean,
            min_relative_density: 0.18,
            max_relative_density: 0.55,
            base_relative_density: 0.35,
            bony_relief_softness: 0.90,
            volume_swing_accommodation: 0.75,
            load_transfer_stiffening: 0.85,
            pressure_relief_knee_fraction: 0.55,
            volume_swing_knee_fraction: 0.75,
            pressure_exponent: 1.50,
            volume_exponent: 1.0,
            volume_gain_pressure_weight: 0.70,
            weight_floor: 0.02,
            blend_spec: BlendLatticeSpec {
                min_relative_density: 0.18,
                max_relative_density: 0.55,
                ..BlendLatticeSpec::default()
            },
            max_iterations: 2,
            min_required_pressure_reduction: 0.20,
            verify_volume_swing: false,
            density_overrides: Vec::new(),
        }
    }
}

impl OptimizerConfig {
    /// Validates all optimization bounds, gains, exponents, and blend parameters without silent clamping.
    pub fn validate(&self) -> OpResult<()> {
        if !self.min_relative_density.is_finite()
            || !self.base_relative_density.is_finite()
            || !self.max_relative_density.is_finite()
            || self.min_relative_density < UnitCellSpec::MIN_RELATIVE_DENSITY
            || self.max_relative_density > UnitCellSpec::MAX_RELATIVE_DENSITY
            || self.min_relative_density > self.base_relative_density
            || self.base_relative_density > self.max_relative_density
            || self.max_relative_density <= self.min_relative_density
        {
            return Err(OpError::invalid_parameter(
                "relative_density",
                "requires 0.15 <= min_relative_density <= base_relative_density <= max_relative_density <= 0.60 with min < max",
            ));
        }
        for (name, val) in [
            ("bony_relief_softness", self.bony_relief_softness),
            (
                "volume_swing_accommodation",
                self.volume_swing_accommodation,
            ),
            ("load_transfer_stiffening", self.load_transfer_stiffening),
            (
                "volume_gain_pressure_weight",
                self.volume_gain_pressure_weight,
            ),
        ] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(OpError::invalid_parameter(
                    name,
                    format!("{name} must be finite and in [0.0, 1.0] (got {val})"),
                ));
            }
        }
        for (name, val) in [
            (
                "pressure_relief_knee_fraction",
                self.pressure_relief_knee_fraction,
            ),
            ("volume_swing_knee_fraction", self.volume_swing_knee_fraction),
        ] {
            if !val.is_finite() || !(0.05..=1.0).contains(&val) {
                return Err(OpError::invalid_parameter(
                    name,
                    format!("{name} must be finite and in [0.05, 1.0] (got {val})"),
                ));
            }
        }
        for (name, val) in [
            ("pressure_exponent", self.pressure_exponent),
            ("volume_exponent", self.volume_exponent),
        ] {
            if !val.is_finite() || val <= 0.0 || val > 8.0 {
                return Err(OpError::invalid_parameter(
                    name,
                    format!("{name} must be finite and in (0.0, 8.0] (got {val})"),
                ));
            }
        }
        if !self.weight_floor.is_finite() || self.weight_floor <= 0.0 {
            return Err(OpError::invalid_parameter(
                "weight_floor",
                "weight_floor must be finite and > 0",
            ));
        }
        if self.max_iterations == 0 {
            return Err(OpError::invalid_parameter(
                "max_iterations",
                "max_iterations must be >= 1",
            ));
        }
        if !self.min_required_pressure_reduction.is_finite()
            || !(0.0..0.95).contains(&self.min_required_pressure_reduction)
        {
            return Err(OpError::invalid_parameter(
                "min_required_pressure_reduction",
                "min_required_pressure_reduction must be finite and in [0.0, 0.95)",
            ));
        }
        self.blend_spec.validate()?;
        for (i, term) in self.density_overrides.iter().enumerate() {
            term.validate().map_err(|err| {
                OpError::invalid_parameter(
                    "density_overrides",
                    format!("invalid density_overrides[{i}]: {err}"),
                )
            })?;
        }
        Ok(())
    }
}

/// Shared normalized `[p_norm, v_norm]` signal evaluator with exact monotone AABB interval bounds.
#[derive(Debug, Clone)]
struct NormalizedFeaSignals {
    pressure_field: Arc<NodalSurfaceScalarField>,
    volume_sensitivity_field: Arc<NodalSurfaceScalarField>,
    p_scale_mpa: f64,
    v_scale_mm_per_mpa: Option<f64>,
}

impl NormalizedFeaSignals {
    fn new(
        pressure_field: Arc<NodalSurfaceScalarField>,
        volume_sensitivity_field: Arc<NodalSurfaceScalarField>,
        cfg: &OptimizerConfig,
    ) -> OpResult<Self> {
        let mut pos_p: Vec<f64> = pressure_field
            .values()
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v > 1e-9)
            .collect();
        if pos_p.is_empty() {
            return Err(OpError::InvalidGeometry(
                "contact_pressure_field has zero peak pressure; cannot run field-driven optimization"
                    .to_string(),
            ));
        }
        pos_p.sort_by(|a, b| a.total_cmp(b));
        // Use the 92nd percentile of active contact pressures as reference so isolated distal
        // boundary spikes do not suppress relief over the tibial crest and fibular head.
        let p_q92_idx = ((pos_p.len() - 1) * 92) / 100;
        let p_ref = pos_p[p_q92_idx].max(pos_p[pos_p.len() - 1] * 0.25);
        let (_, v_max) = volume_sensitivity_field.value_bounds();
        if !v_max.is_finite() {
            return Err(OpError::InvalidGeometry(
                "volume_sensitivity_field contains non-finite bounds".to_string(),
            ));
        }
        let p_scale_mpa = (p_ref * cfg.pressure_relief_knee_fraction).max(1e-9);
        let v_scale_mm_per_mpa = if v_max > 1e-12 {
            Some((v_max * cfg.volume_swing_knee_fraction).max(1e-9))
        } else {
            None
        };
        Ok(Self {
            pressure_field,
            volume_sensitivity_field,
            p_scale_mpa,
            v_scale_mm_per_mpa,
        })
    }

    #[inline]
    fn eval_norm(&self, p: Point3<f64>) -> OpResult<(f64, f64)> {
        let pv = self.pressure_field.try_eval(p)?;
        let vv = self.volume_sensitivity_field.try_eval(p)?;
        let pn = (pv / self.p_scale_mpa).clamp(0.0, 1.0);
        let vn = self
            .v_scale_mm_per_mpa
            .map_or(0.0, |s| (vv / s).clamp(0.0, 1.0));
        Ok((pn, vn))
    }

    #[inline]
    fn eval_norm_interval(
        &self,
        min: Point3<f64>,
        max: Point3<f64>,
    ) -> Option<((f64, f64), (f64, f64))> {
        let (p_lo, p_hi) = self.pressure_field.eval_interval(min, max);
        let (v_lo, v_hi) = self.volume_sensitivity_field.eval_interval(min, max);
        if !p_lo.is_finite() || !p_hi.is_finite() || !v_lo.is_finite() || !v_hi.is_finite() {
            return None;
        }
        let pn_lo = (p_lo / self.p_scale_mpa).clamp(0.0, 1.0);
        let pn_hi = (p_hi / self.p_scale_mpa).clamp(0.0, 1.0);
        let (vn_lo, vn_hi) = match self.v_scale_mm_per_mpa {
            Some(s) => (
                (v_lo / s).clamp(0.0, 1.0),
                (v_hi / s).clamp(0.0, 1.0),
            ),
            None => (0.0, 0.0),
        };
        Some(((pn_lo.min(pn_hi), pn_lo.max(pn_hi)), (vn_lo.min(vn_hi), vn_lo.max(vn_hi))))
    }
}

/// Spatial `[w_gyroid, w_diamond, w_auxetic]` topology weight field derived from FEA `P(x)` & `V(x)`.
///
/// Implements [`op_lattice::TopologyWeightField`] with exact conservative interval bounds so it
/// plugs directly into [`op_lattice::BlendedLatticeField`] and the interval-pruned octree mesher.
#[derive(Debug, Clone)]
pub struct OptimizedTopologyWeights {
    signals: NormalizedFeaSignals,
    gyroid_gain: f64,
    diamond_gain: f64,
    auxetic_gain: f64,
    pressure_exponent: f64,
    volume_exponent: f64,
    floor: f64,
}

impl OptimizedTopologyWeights {
    fn from_signals(signals: NormalizedFeaSignals, cfg: &OptimizerConfig) -> Self {
        Self {
            signals,
            gyroid_gain: 0.20 + 2.40 * cfg.bony_relief_softness,
            diamond_gain: 0.25 + 1.80 * cfg.load_transfer_stiffening,
            auxetic_gain: 0.15 + 2.40 * cfg.volume_swing_accommodation,
            pressure_exponent: cfg.pressure_exponent,
            volume_exponent: cfg.volume_exponent,
            floor: cfg.weight_floor,
        }
    }

    #[inline]
    fn raw_scores(&self, pn: f64, vn: f64) -> [f64; 3] {
        let g = self.floor
            + self.gyroid_gain * pn.powf(self.pressure_exponent) * (1.0 - 0.5 * vn);
        let d = self.floor + self.diamond_gain * (1.0 - pn) * (1.0 - vn);
        let a = self.floor
            + self.auxetic_gain * vn.powf(self.volume_exponent) * (1.0 - 0.5 * pn);
        [g, d, a]
    }

    /// Evaluates normalized topology weights `[w_gyroid, w_diamond, w_auxetic]` with finite validation.
    pub fn try_eval_weights(&self, p: Point3<f64>) -> OpResult<[f64; 3]> {
        let (pn, vn) = self.signals.eval_norm(p)?;
        let u = self.raw_scores(pn, vn);
        let sum = u[0] + u[1] + u[2];
        if !sum.is_finite() || sum <= 0.0 {
            return Err(OpError::SdfError(format!(
                "degenerate topology weights at {p:?}: {u:?}"
            )));
        }
        Ok([u[0] / sum, u[1] / sum, u[2] / sum])
    }

    /// Returns the dominant [`TopologyKind`] at point `p` (`mm`).
    pub fn dominant_topology(&self, p: Point3<f64>) -> OpResult<TopologyKind> {
        let w = self.try_eval_weights(p)?;
        if w[0] >= w[1] && w[0] >= w[2] {
            Ok(TopologyKind::Gyroid)
        } else if w[1] >= w[2] {
            Ok(TopologyKind::OffsetDiamond)
        } else {
            Ok(TopologyKind::ReEntrantAuxetic)
        }
    }
}

impl TopologyWeightField for OptimizedTopologyWeights {
    #[inline]
    fn eval_weights(&self, p: Point3<f64>) -> [f64; 3] {
        self.try_eval_weights(p)
            .unwrap_or([f64::NAN, f64::NAN, f64::NAN])
    }

    fn eval_weights_interval(&self, min: Point3<f64>, max: Point3<f64>) -> [(f64, f64); 3] {
        let Some(((pn_lo, pn_hi), (vn_lo, vn_hi))) = self.signals.eval_norm_interval(min, max)
        else {
            return [(f64::NAN, f64::NAN); 3];
        };

        // Each raw score is monotone in pn and vn separately, so extrema occur at corners:
        // - Gyroid: increasing in pn, decreasing in vn -> (pn_lo, vn_hi) .. (pn_hi, vn_lo)
        // - Diamond: decreasing in pn, decreasing in vn -> (pn_hi, vn_hi) .. (pn_lo, vn_lo)
        // - Auxetic: decreasing in pn, increasing in vn -> (pn_hi, vn_lo) .. (pn_lo, vn_hi)
        let u_lo = [
            self.raw_scores(pn_lo, vn_hi)[0],
            self.raw_scores(pn_hi, vn_hi)[1],
            self.raw_scores(pn_hi, vn_lo)[2],
        ];
        let u_hi = [
            self.raw_scores(pn_hi, vn_lo)[0],
            self.raw_scores(pn_lo, vn_lo)[1],
            self.raw_scores(pn_lo, vn_hi)[2],
        ];

        let mut bounds = [(0.0, 1.0); 3];
        for i in 0..3 {
            let other_lo: f64 = (0..3).filter(|&j| j != i).map(|j| u_lo[j]).sum();
            let other_hi: f64 = (0..3).filter(|&j| j != i).map(|j| u_hi[j]).sum();
            let lo = (u_lo[i] / (u_lo[i] + other_hi)).clamp(0.0, 1.0);
            let hi = (u_hi[i] / (u_hi[i] + other_lo)).clamp(0.0, 1.0);
            bounds[i] = (lo.min(hi), lo.max(hi));
        }
        bounds
    }
}

/// Spatial relative density field `rho(x)` (`[min_relative_density, max_relative_density]`)
/// inverted from `(P(x), V(x))` target stiffness via `op-rve`'s pre-baked orthotropic TPU table.
#[derive(Debug, Clone)]
pub struct OptimizedDensityField {
    signals: NormalizedFeaSignals,
    weights: OptimizedTopologyWeights,
    lookup: RveFilamentLookup<'static>,
    stiffness_axis: StiffnessTargetAxis,
    bony_relief_softness: f64,
    volume_swing_accommodation: f64,
    pressure_exponent: f64,
    volume_exponent: f64,
    e_min_per_topo: [f64; 3],
    e_max_per_topo: [f64; 3],
    density_overrides: Vec<DensityOverrideTerm>,
}

impl OptimizedDensityField {
    fn new(
        signals: NormalizedFeaSignals,
        weights: OptimizedTopologyWeights,
        cfg: &OptimizerConfig,
    ) -> OpResult<Self> {
        let lookup = RveFilamentLookup::embedded(cfg.filament)?
            .with_density_bounds(cfg.min_relative_density, cfg.max_relative_density)?;
        let mut e_min_per_topo = [0.0; 3];
        let mut e_max_per_topo = [0.0; 3];
        for (i, topo) in TopologyKind::all().iter().enumerate() {
            e_min_per_topo[i] = lookup
                .lookup_orthotropic(*topo, cfg.min_relative_density)?
                .modulus(cfg.stiffness_axis);
            e_max_per_topo[i] = lookup
                .lookup_orthotropic(*topo, cfg.max_relative_density)?
                .modulus(cfg.stiffness_axis);
        }

        Ok(Self {
            signals,
            weights,
            lookup,
            stiffness_axis: cfg.stiffness_axis,
            bony_relief_softness: cfg.bony_relief_softness,
            volume_swing_accommodation: cfg.volume_swing_accommodation,
            pressure_exponent: cfg.pressure_exponent,
            volume_exponent: cfg.volume_exponent,
            e_min_per_topo,
            e_max_per_topo,
            density_overrides: cfg.density_overrides.clone(),
        })
    }

    /// Returns the clinician-pinned density override terms active on this field.
    pub fn density_overrides(&self) -> &[DensityOverrideTerm] {
        &self.density_overrides
    }

    /// Replaces the density override terms after validating each term.
    pub fn with_density_overrides(mut self, overrides: Vec<DensityOverrideTerm>) -> OpResult<Self> {
        for (i, term) in overrides.iter().enumerate() {
            term.validate().map_err(|err| {
                OpError::invalid_parameter(
                    "density_overrides",
                    format!("invalid density_overrides[{i}]: {err}"),
                )
            })?;
        }
        self.density_overrides = overrides;
        Ok(self)
    }

    #[inline]
    fn eval_density_override(&self, p: Point3<f64>) -> OpResult<f64> {
        if self.density_overrides.is_empty() {
            return Ok(0.0);
        }
        let mut delta = 0.0_f64;
        for term in &self.density_overrides {
            let d = term.eval(p);
            if !d.is_finite() {
                return Err(OpError::SdfError(format!(
                    "non-finite density override contribution at {p:?}"
                )));
            }
            delta += d;
        }
        Ok(delta)
    }

    #[inline]
    fn stiffness_demand_alpha(&self, pn: f64, vn: f64) -> f64 {
        let relief_gain = (0.40 + 0.60 * self.bony_relief_softness).min(1.0);
        let relief = (relief_gain * pn.powf(self.pressure_exponent)).clamp(0.0, 1.0);
        let swing =
            (0.65 * self.volume_swing_accommodation * vn.powf(self.volume_exponent)).clamp(0.0, 1.0);
        ((1.0 - relief) * (1.0 - swing)).clamp(0.0, 1.0)
    }

    /// Evaluates the inverted target relative density `rho(x)` and target modulus (`MPa`) at `p`
    /// using precomputed topology blend weights `w`.
    pub fn eval_density_and_target_modulus_with_weights(
        &self,
        p: Point3<f64>,
        w: [f64; 3],
    ) -> OpResult<(f64, f64)> {
        let (pn, vn) = self.signals.eval_norm(p)?;
        let alpha = self.stiffness_demand_alpha(pn, vn);
        let e_min: f64 = (0..3).map(|i| w[i] * self.e_min_per_topo[i]).sum();
        let e_max: f64 = (0..3).map(|i| w[i] * self.e_max_per_topo[i]).sum();
        let e_target_base = e_min + alpha * (e_max - e_min);
        let rho_base = invert_blended_stiffness_to_density(
            &self.lookup,
            w,
            e_target_base,
            self.stiffness_axis,
        )?;
        let delta = self.eval_density_override(p)?;
        if delta == 0.0 {
            return Ok((rho_base, e_target_base));
        }
        let (bound_min, bound_max) = self.lookup.density_bounds(TopologyKind::Gyroid);
        let rho = (rho_base + delta).clamp(bound_min, bound_max);
        let topos = TopologyKind::all();
        let mut e_target = 0.0_f64;
        for (i, &topo) in topos.iter().enumerate() {
            if w[i] > 0.0 {
                e_target += w[i]
                    * self
                        .lookup
                        .lookup_orthotropic(topo, rho)?
                        .modulus(self.stiffness_axis);
            }
        }
        Ok((rho, e_target))
    }

    /// Evaluates the inverted target relative density `rho(x)` and target modulus (`MPa`) at `p`.
    pub fn eval_density_and_target_modulus(&self, p: Point3<f64>) -> OpResult<(f64, f64)> {
        let w = self.weights.try_eval_weights(p)?;
        self.eval_density_and_target_modulus_with_weights(p, w)
    }

    /// Evaluates the inverted target relative density `rho(x)` at `p` (`mm`) using precomputed
    /// topology blend weights `w`.
    pub fn try_eval_with_weights(&self, p: Point3<f64>, w: [f64; 3]) -> OpResult<f64> {
        Ok(self.eval_density_and_target_modulus_with_weights(p, w)?.0)
    }

    /// Evaluates the inverted target relative density `rho(x)` at `p` (`mm`).
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        Ok(self.eval_density_and_target_modulus(p)?.0)
    }
}

impl ScalarField for OptimizedDensityField {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.try_eval(p).unwrap_or(f64::NAN)
    }
}

impl IntervalField for OptimizedDensityField {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        let Some(((pn_lo, pn_hi), (vn_lo, vn_hi))) = self.signals.eval_norm_interval(min, max)
        else {
            return (f64::NAN, f64::NAN);
        };
        let w_ivs = self.weights.eval_weights_interval(min, max);
        if !w_ivs
            .iter()
            .all(|(lo, hi)| lo.is_finite() && hi.is_finite() && *lo <= *hi)
        {
            return (f64::NAN, f64::NAN);
        }

        // alpha(pn, vn) is monotonically decreasing in both pn and vn.
        let alpha_lo = self.stiffness_demand_alpha(pn_hi, vn_hi);
        let alpha_hi = self.stiffness_demand_alpha(pn_lo, vn_lo);

        // Since each curve E_i(rho) is strictly increasing, the blended inverse rho*(w, alpha)
        // always lies inside [min_{i: w_hi_i > 0} rho_i(alpha_lo), max_{i: w_hi_i > 0} rho_i(alpha_hi)].
        let topos = TopologyKind::all();
        let (bound_min, bound_max) = self.lookup.density_bounds(TopologyKind::Gyroid);
        let mut rho_lo = bound_max;
        let mut rho_hi = bound_min;
        let mut any_active = false;

        for (i, &topo) in topos.iter().enumerate() {
            if w_ivs[i].1 > 0.0 {
                any_active = true;
                let e_target_lo = self.e_min_per_topo[i]
                    + alpha_lo * (self.e_max_per_topo[i] - self.e_min_per_topo[i]);
                let e_target_hi = self.e_min_per_topo[i]
                    + alpha_hi * (self.e_max_per_topo[i] - self.e_min_per_topo[i]);
                let Ok(r_lo) = invert_target_stiffness_to_density(
                    &self.lookup,
                    topo,
                    e_target_lo,
                    self.stiffness_axis,
                ) else {
                    return (f64::NAN, f64::NAN);
                };
                let Ok(r_hi) = invert_target_stiffness_to_density(
                    &self.lookup,
                    topo,
                    e_target_hi,
                    self.stiffness_axis,
                ) else {
                    return (f64::NAN, f64::NAN);
                };
                rho_lo = rho_lo.min(r_lo);
                rho_hi = rho_hi.max(r_hi);
            }
        }

        if !any_active {
            return (f64::NAN, f64::NAN);
        }

        let mut delta_lo = 0.0_f64;
        let mut delta_hi = 0.0_f64;
        for term in &self.density_overrides {
            let (t_lo, t_hi) = term.eval_interval(min, max);
            if !t_lo.is_finite() || !t_hi.is_finite() || t_lo > t_hi {
                return (f64::NAN, f64::NAN);
            }
            delta_lo += t_lo;
            delta_hi += t_hi;
        }

        let eps = 1e-9;
        (
            (rho_lo + delta_lo - eps).clamp(bound_min, bound_max),
            (rho_hi + delta_hi + eps).clamp(bound_min, bound_max),
        )
    }
}

/// Complete field-driven multi-topology optimization output bridging `op-macro-fea` to `op-lattice`.
#[derive(Debug, Clone)]
pub struct OptimizedLinerPlan {
    /// Deterministic seed recorded for reproducibility.
    pub seed: u64,
    /// Validated optimizer configuration.
    pub config: OptimizerConfig,
    /// Baseline uniform-liner three-case FEA results (`Stance`, `-5%`, `+5%`).
    pub baseline_load_cases: ClinicalLoadCasesResult,
    /// Post-optimization stance equilibrium verifying peak pressure reduction.
    pub optimized_stance: SingleLoadCaseResult,
    /// Optional post-optimization `-5%` shrinkage verification.
    pub optimized_volume_loss: Option<SingleLoadCaseResult>,
    /// Optional post-optimization `+5%` swelling verification.
    pub optimized_volume_gain: Option<SingleLoadCaseResult>,
    /// Effective driving pressure field used to synthesize the final design (`MPa`).
    pub driving_pressure_field: NodalSurfaceScalarField,
    /// Spatial topology weights `[Gyroid, OffsetDiamond, ReEntrantAuxetic]`.
    pub weights_field: OptimizedTopologyWeights,
    /// Spatial relative density field inverted from `op-rve` orthotropic curves.
    pub density_field: OptimizedDensityField,
    /// Per-element effective [`NeoHookeanMaterial`]s mapped via `op-rve` for `liner.fem_mesh`.
    pub element_materials: Vec<NeoHookeanMaterial>,
    /// Baseline uniform-liner peak stance contact pressure (`MPa`).
    pub baseline_peak_pressure_mpa: f64,
    /// Optimized multi-topology peak stance contact pressure (`MPa`).
    pub optimized_peak_pressure_mpa: f64,
    /// Fractional peak pressure reduction `(baseline - optimized) / baseline`.
    pub peak_pressure_reduction_fraction: f64,
    /// Number of closed-loop FEA verification iterations executed.
    pub iterations_executed: usize,
    /// Total optimization wall-clock duration (`s`), excluding pre-solved baseline if provided.
    pub optimize_time_secs: f64,
}

impl OptimizedLinerPlan {
    /// Returns the post-optimization stance contact pressure field `P_opt(x)` (`MPa`).
    pub fn pressure_field(&self) -> &NodalSurfaceScalarField {
        &self.optimized_stance.pressure_field
    }

    /// Returns the baseline uniform-liner stance contact pressure field `P_0(x)` (`MPa`).
    pub fn baseline_pressure_field(&self) -> &NodalSurfaceScalarField {
        self.baseline_load_cases.pressure_field()
    }

    /// Returns the diurnal radial volume-sensitivity field `V(x)` (`mm/MPa`).
    pub fn volume_sensitivity_field(&self) -> &NodalSurfaceScalarField {
        self.baseline_load_cases.volume_sensitivity_field()
    }

    /// Returns the spatial topology weights field `[Gyroid, OffsetDiamond, ReEntrantAuxetic]`.
    pub fn weights_field(&self) -> &OptimizedTopologyWeights {
        &self.weights_field
    }

    /// Returns the spatial relative density field `rho(x)` (`0.15..=0.60`).
    pub fn density_field(&self) -> &OptimizedDensityField {
        &self.density_field
    }

    /// Returns the active clinician-pinned density overrides applied to this plan.
    pub fn density_overrides(&self) -> &[DensityOverrideTerm] {
        self.density_field.density_overrides()
    }

    /// Compares `(baseline_peak_mpa, optimized_peak_mpa, reduction_fraction)` near `point`.
    pub fn landmark_pressure_comparison(
        &self,
        point: Point3<f64>,
        radius_mm: f64,
    ) -> OpResult<(f64, f64, f64)> {
        let base_peak = self
            .baseline_load_cases
            .stance
            .peak_pressure_near(point, radius_mm)?;
        let opt_peak = self.optimized_stance.peak_pressure_near(point, radius_mm)?;
        if base_peak <= 1e-12 {
            return Err(OpError::InvalidGeometry(format!(
                "baseline peak pressure near {point:?} is zero ({base_peak:.6} MPa)"
            )));
        }
        let reduction = (base_peak - opt_peak) / base_peak;
        Ok((base_peak, opt_peak, reduction))
    }

    /// Constructs a ready-to-mesh [`BlendedLatticeField`] driven by the FEA-optimized weights
    /// and `op-rve`-inverted relative densities.
    pub fn build_blended_lattice(
        &self,
    ) -> OpResult<BlendedLatticeField<Arc<dyn TopologyWeightField>, Arc<dyn IntervalField>>> {
        let mut spec = self.config.blend_spec;
        spec.min_relative_density = self.config.min_relative_density;
        spec.max_relative_density = self.config.max_relative_density;
        let weights: Arc<dyn TopologyWeightField> = Arc::new(self.weights_field.clone());
        let density: Arc<dyn IntervalField> = Arc::new(self.density_field.clone());
        BlendedLatticeField::new(spec, weights, density)
    }
}

/// Builds `(OptimizedTopologyWeights, OptimizedDensityField)` directly from `P(x)` and `V(x)`.
pub fn build_optimized_fields_from_pv(
    pressure_field: Arc<NodalSurfaceScalarField>,
    volume_sensitivity_field: Arc<NodalSurfaceScalarField>,
    cfg: &OptimizerConfig,
) -> OpResult<(OptimizedTopologyWeights, OptimizedDensityField)> {
    cfg.validate()?;
    let signals = NormalizedFeaSignals::new(pressure_field, volume_sensitivity_field, cfg)?;
    let weights = OptimizedTopologyWeights::from_signals(signals.clone(), cfg);
    let density = OptimizedDensityField::new(signals, weights.clone(), cfg)?;
    Ok((weights, density))
}

/// Evaluates per-element Voigt-blended [`NeoHookeanMaterial`]s for `liner` from `weights` and `density`
/// using `op-rve`'s pre-baked orthotropic TPU lookup table.
pub fn build_optimized_element_materials(
    liner: &ExtrudedLinerMesh,
    weights: &OptimizedTopologyWeights,
    density: &OptimizedDensityField,
    cfg: &OptimizerConfig,
) -> OpResult<Vec<NeoHookeanMaterial>> {
    liner.fem_mesh.validate()?;
    cfg.validate()?;

    let topos = RveTopology::all();
    let mut materials = Vec::with_capacity(liner.fem_mesh.num_elements());
    for elem_idx in 0..liner.fem_mesh.num_elements() {
        let c = liner.element_centroid(elem_idx)?;
        let w = weights.try_eval_weights(c)?;
        let rho = density.try_eval_with_weights(c, w)?;

        let mut e_eff = 0.0_f64;
        let mut nu_eff = 0.0_f64;
        for (i, &wi) in w.iter().enumerate() {
            if wi > 0.0 {
                let props = query_tpu_rve(topos[i], rho, cfg.filament)?;
                let mod_i = match cfg.stiffness_axis {
                    StiffnessTargetAxis::Axial => props.e_axial,
                    StiffnessTargetAxis::Radial => props.e_radial,
                    StiffnessTargetAxis::Mean => props.mean_modulus_mpa(),
                };
                e_eff += wi * mod_i;
                nu_eff += wi * props.nu_axial_radial;
            }
        }
        materials.push(NeoHookeanMaterial::new(e_eff, nu_eff)?);
    }
    Ok(materials)
}

/// Runs the full baseline uniform-liner FEA (`Stance`, `-5%`, `+5%`) and then executes
/// [`optimize_liner_from_load_cases`].
pub fn run_field_driven_optimization(
    liner: &ExtrudedLinerMesh,
    baseline_material: NeoHookeanMaterial,
    winkler_base: &WinklerFoundation,
    socket_inner_sdf: Arc<dyn ScalarField>,
    load_cases_cfg: &ClinicalLoadCasesConfig,
    optimizer_cfg: &OptimizerConfig,
    seed: u64,
) -> OpResult<OptimizedLinerPlan> {
    optimizer_cfg.validate()?;
    let baseline = solve_uniform_clinical_load_cases(
        liner,
        baseline_material,
        winkler_base,
        Arc::clone(&socket_inner_sdf),
        load_cases_cfg,
        seed,
    )?;
    optimize_liner_from_load_cases(
        liner,
        winkler_base,
        socket_inner_sdf,
        baseline,
        load_cases_cfg,
        optimizer_cfg,
        seed,
    )
}

/// Maps pre-solved `baseline` `P(x)` and `V(x)` fields to `op-lattice` topology/density weights
/// via `op-rve`, verifies stance contact pressure reduction, and performs closed-loop refinement
/// if needed up to `optimizer_cfg.max_iterations`.
pub fn optimize_liner_from_load_cases(
    liner: &ExtrudedLinerMesh,
    winkler_base: &WinklerFoundation,
    socket_inner_sdf: Arc<dyn ScalarField>,
    baseline: ClinicalLoadCasesResult,
    load_cases_cfg: &ClinicalLoadCasesConfig,
    optimizer_cfg: &OptimizerConfig,
    seed: u64,
) -> OpResult<OptimizedLinerPlan> {
    liner.fem_mesh.validate()?;
    load_cases_cfg.validate()?;
    optimizer_cfg.validate()?;

    let t0 = Instant::now();
    let baseline_peak = baseline.stance.peak_inner_pressure_mpa;
    if !baseline_peak.is_finite() || baseline_peak <= 1e-12 {
        return Err(OpError::InvalidGeometry(
            "baseline stance peak pressure is zero; cannot optimize unloaded liner".to_string(),
        ));
    }

    let v_field = Arc::new(baseline.volume_sensitivity_field.clone());
    let mut driving_p = if optimizer_cfg.volume_gain_pressure_weight > 0.0 {
        let p_stance_max = baseline.contact_pressure_field.value_bounds().1.max(1e-9);
        let p_gain_max = baseline.volume_gain.pressure_field.value_bounds().1.max(1e-9);
        let scale = p_stance_max / p_gain_max;
        let pts = baseline.contact_pressure_field.points().to_vec();
        let vals: Vec<f64> = baseline
            .contact_pressure_field
            .values()
            .iter()
            .zip(baseline.volume_gain.pressure_field.values())
            .map(|(&ps, &pg)| ps.max(optimizer_cfg.volume_gain_pressure_weight * scale * pg))
            .collect();
        NodalSurfaceScalarField::new(pts, vals, load_cases_cfg.interpolation_radius_mm)?
    } else {
        baseline.contact_pressure_field.clone()
    };

    let mut best_candidate: Option<(
        SingleLoadCaseResult,
        NodalSurfaceScalarField,
        OptimizedTopologyWeights,
        OptimizedDensityField,
        Vec<NeoHookeanMaterial>,
        f64,
    )> = None;
    let mut iters_run = 0usize;

    let mut active_cfg = optimizer_cfg.clone();
    for iter in 0..optimizer_cfg.max_iterations {
        iters_run = iter + 1;
        let (weights_field, density_field) = build_optimized_fields_from_pv(
            Arc::new(driving_p.clone()),
            Arc::clone(&v_field),
            &active_cfg,
        )?;
        let element_materials =
            build_optimized_element_materials(liner, &weights_field, &density_field, &active_cfg)?;

        let opt_stance = solve_stance_load_case(
            liner,
            &element_materials,
            winkler_base,
            Arc::clone(&socket_inner_sdf),
            &load_cases_cfg.stance,
            &load_cases_cfg.contact,
            load_cases_cfg.interpolation_radius_mm,
        )?;

        let reduction = (baseline_peak - opt_stance.peak_inner_pressure_mpa) / baseline_peak;
        let keep_new = best_candidate
            .as_ref()
            .is_none_or(|(_, _, _, _, _, prev_red)| reduction > *prev_red);
        if keep_new {
            best_candidate = Some((
                opt_stance.clone(),
                driving_p.clone(),
                weights_field,
                density_field,
                element_materials,
                reduction,
            ));
        }

        if reduction >= optimizer_cfg.min_required_pressure_reduction {
            break;
        }

        if iter + 1 < optimizer_cfg.max_iterations {
            // Closed-loop sensitivity update: amplify zones that remain elevated and escalate
            // relief gain toward full compliance when needed.
            let pts = driving_p.points().to_vec();
            let prev_vals = driving_p.values();
            let curr_vals = &opt_stance.solution.inner_pressures_mpa;
            let blended_vals: Vec<f64> = prev_vals
                .iter()
                .zip(curr_vals)
                .map(|(&p_prev, &p_curr)| p_prev.max(1.5 * p_curr))
                .collect();
            driving_p = NodalSurfaceScalarField::new(
                pts,
                blended_vals,
                load_cases_cfg.interpolation_radius_mm,
            )?;
            active_cfg.bony_relief_softness = (active_cfg.bony_relief_softness + 0.15).min(1.0);
            active_cfg.pressure_relief_knee_fraction =
                (active_cfg.pressure_relief_knee_fraction * 0.85).max(0.25);
        }
    }

    let (
        optimized_stance,
        driving_pressure_field,
        weights_field,
        density_field,
        element_materials,
        peak_pressure_reduction_fraction,
    ) = best_candidate.expect("max_iterations >= 1 guarantees at least one iteration");

    let optimized_peak_pressure_mpa = optimized_stance.peak_inner_pressure_mpa;
    if peak_pressure_reduction_fraction < optimizer_cfg.min_required_pressure_reduction {
        return Err(OpError::solver_did_not_converge(
            "field_driven_optimizer",
            iters_run,
            peak_pressure_reduction_fraction,
            format!(
                "peak stance pressure reduction {:.1}% ({baseline_peak:.4} -> {optimized_peak_pressure_mpa:.4} MPa) fell below required {:.1}%",
                peak_pressure_reduction_fraction * 100.0,
                optimizer_cfg.min_required_pressure_reduction * 100.0
            ),
        ));
    }

    let (optimized_volume_loss, optimized_volume_gain) = if optimizer_cfg.verify_volume_swing {
        let loss = solve_volume_swing_load_case(
            liner,
            &element_materials,
            winkler_base,
            Arc::clone(&socket_inner_sdf),
            ClinicalLoadCaseKind::VolumeLossMinus5Pct,
            load_cases_cfg.volume_swing.shrinkage_fraction,
            load_cases_cfg.volume_swing.tension_ratio,
            load_cases_cfg.stance.pivot_z_mm,
            &load_cases_cfg.contact,
            load_cases_cfg.interpolation_radius_mm,
        )?;
        let gain = solve_volume_swing_load_case(
            liner,
            &element_materials,
            winkler_base,
            socket_inner_sdf,
            ClinicalLoadCaseKind::VolumeGainPlus5Pct,
            load_cases_cfg.volume_swing.swelling_fraction,
            load_cases_cfg.volume_swing.tension_ratio,
            load_cases_cfg.stance.pivot_z_mm,
            &load_cases_cfg.contact,
            load_cases_cfg.interpolation_radius_mm,
        )?;
        (Some(loss), Some(gain))
    } else {
        (None, None)
    };

    Ok(OptimizedLinerPlan {
        seed,
        config: optimizer_cfg.clone(),
        baseline_load_cases: baseline,
        optimized_stance,
        optimized_volume_loss,
        optimized_volume_gain,
        driving_pressure_field,
        weights_field,
        density_field,
        element_materials,
        baseline_peak_pressure_mpa: baseline_peak,
        optimized_peak_pressure_mpa,
        peak_pressure_reduction_fraction,
        iterations_executed: iters_run,
        optimize_time_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Backwards-compatible alias for [`solve_uniform_clinical_load_cases`].
pub use crate::load_cases::solve_uniform_clinical_load_cases as solve_baseline_uniform_cases;

#[cfg(test)]
mod tests {
    use op_core::LinerSocketInterface;
    use op_lattice::ClinicalLandmarks;
    use op_rectify::{build_coupled_liner_socket_sdfs, generate_transtibial_limb};

    use super::*;
    use crate::contact::rve_cell_to_neo_hookean;
    use crate::extrude_coupled_liner;
    use crate::extruded_mesh::RadialExtrusionConfig;
    use crate::winkler_limb::WinklerConfig;

    #[test]
    fn optimizer_config_validation_rejects_invalid_inputs_without_silent_fallback() {
        let mut cfg = OptimizerConfig::default();
        cfg.min_relative_density = 0.56;
        cfg.max_relative_density = 0.55;
        assert!(matches!(cfg.validate(), Err(OpError::InvalidParameter { .. })));

        cfg = OptimizerConfig::default();
        cfg.bony_relief_softness = 1.25;
        assert!(matches!(cfg.validate(), Err(OpError::InvalidParameter { .. })));

        cfg = OptimizerConfig::default();
        cfg.max_iterations = 0;
        assert!(matches!(cfg.validate(), Err(OpError::InvalidParameter { .. })));

        cfg = OptimizerConfig::default();
        cfg.min_required_pressure_reduction = 0.98;
        assert!(matches!(cfg.validate(), Err(OpError::InvalidParameter { .. })));
    }

    #[test]
    fn optimizer_field_interval_bounds_are_conservative_and_topology_assignments_match_clinical_zones() {
        let seed: u64 = 42;
        let tt = generate_transtibial_limb(160.0, 50.0, 32.0, 30.0, false, false, 12, 18, seed)
            .expect("synthetic TT limb");
        let landmarks = ClinicalLandmarks::from_map(&tt.landmark_coords).unwrap();

        let p_pts = vec![
            landmarks.tibial_crest,
            landmarks.fibular_head,
            landmarks.patellar_tendon_bar,
            landmarks.calf_belly,
        ];
        let p_vals = vec![1.0, 0.80, 0.12, 0.03];
        let v_vals = vec![0.3, 0.4, 0.5, 8.0];

        let p_field = Arc::new(NodalSurfaceScalarField::new(p_pts.clone(), p_vals, 28.0).unwrap());
        let v_field = Arc::new(NodalSurfaceScalarField::new(p_pts, v_vals, 28.0).unwrap());
        let cfg = OptimizerConfig::default();

        let (weights, density) = build_optimized_fields_from_pv(p_field, v_field, &cfg).unwrap();

        // Gyroid dominates bony relief, OffsetDiamond dominates load transfer, Auxetic dominates calf belly.
        assert_eq!(
            weights.dominant_topology(landmarks.tibial_crest).unwrap(),
            TopologyKind::Gyroid
        );
        assert_eq!(
            weights
                .dominant_topology(landmarks.patellar_tendon_bar)
                .unwrap(),
            TopologyKind::OffsetDiamond
        );
        assert_eq!(
            weights.dominant_topology(landmarks.calf_belly).unwrap(),
            TopologyKind::ReEntrantAuxetic
        );

        // Density is softest over bony crest and stiffest at load-transfer bar.
        let rho_crest = density.try_eval(landmarks.tibial_crest).unwrap();
        let rho_bar = density.try_eval(landmarks.patellar_tendon_bar).unwrap();
        let rho_calf = density.try_eval(landmarks.calf_belly).unwrap();
        assert!(
            rho_crest < rho_calf && rho_calf < rho_bar,
            "expected rho_crest ({rho_crest:.3}) < rho_calf ({rho_calf:.3}) < rho_bar ({rho_bar:.3})"
        );

        // Interval bounds contain point evaluations across representative AABBs.
        let (bmin, bmax) = tt.mesh.bounds();
        let min_p = Point3::new(bmin.x, bmin.y, bmin.z);
        let max_p = Point3::new(bmax.x, bmax.y, bmax.z);
        let (d_lo, d_hi) = density.eval_interval(min_p, max_p);
        let w_ivs = weights.eval_weights_interval(min_p, max_p);

        for probe in [
            landmarks.tibial_crest,
            landmarks.fibular_head,
            landmarks.patellar_tendon_bar,
            landmarks.calf_belly,
        ] {
            let d = density.eval(probe);
            assert!(
                d >= d_lo - 1e-9 && d <= d_hi + 1e-9,
                "density {d} outside global interval [{d_lo}, {d_hi}]"
            );
            let w = weights.eval_weights(probe);
            for k in 0..3 {
                assert!(
                    w[k] >= w_ivs[k].0 - 1e-9 && w[k] <= w_ivs[k].1 + 1e-9,
                    "weight[{k}]={} outside [{}, {}]",
                    w[k],
                    w_ivs[k].0,
                    w_ivs[k].1
                );
            }
        }
    }

    #[test]
    fn optimizer_reduces_bony_prominence_peak_pressure_by_at_least_20_percent_on_tt_limb() {
        let seed: u64 = 42;
        let tt = generate_transtibial_limb(160.0, 50.0, 32.0, 30.0, false, false, 12, 18, seed)
            .expect("synthetic TT limb");
        let landmarks = ClinicalLandmarks::from_map(&tt.landmark_coords).unwrap();
        let iface = LinerSocketInterface::default();
        let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 5.0, &iface).unwrap();

        let liner = extrude_coupled_liner(
            &coupled,
            &RadialExtrusionConfig {
                num_layers: 2,
                proximal_trim_z_mm: Some(5.0),
                ..Default::default()
            },
        )
        .unwrap();
        let winkler_base =
            WinklerFoundation::from_landmarks(&liner, &landmarks, &WinklerConfig::default())
                .unwrap();

        // Baseline: uniform-stiffness solid Shore 85A TPU liner (E = 12.0 MPa, nu = 0.48).
        let solid_tpu_85a = NeoHookeanMaterial::new(
            TpuFilament::Tpu85A.base_youngs_modulus_mpa(),
            TpuFilament::Tpu85A.base_poissons_ratio(),
        )
        .unwrap();

        let mut load_cfg = ClinicalLoadCasesConfig::default();
        load_cfg.stance.calibration_iterations = 6;
        let mut opt_cfg = OptimizerConfig::default();
        opt_cfg.verify_volume_swing = true;

        let plan = run_field_driven_optimization(
            &liner,
            solid_tpu_85a,
            &winkler_base,
            Arc::new(coupled.socket_inner_sdf.clone()),
            &load_cfg,
            &opt_cfg,
            seed,
        )
        .expect("field-driven optimization converges cleanly");

        // Verify positive Jacobians, SPD tangent, and < 0.05 mm socket penetration after optimization.
        for case in [
            Some(&plan.optimized_stance),
            plan.optimized_volume_loss.as_ref(),
            plan.optimized_volume_gain.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            assert!(case.solution.min_jacobian > 0.0);
            assert!(!case.solution.has_negative_pivot && case.solution.min_tangent_pivot > 0.0);
            assert!(case.solution.max_penetration_mm < 0.05);
        }

        let (crest_base, crest_opt, crest_red) = plan
            .landmark_pressure_comparison(landmarks.tibial_crest, 35.0)
            .unwrap();

        println!(
            "[TASK-019 optimizer vs solid TPU 85A] peak: {:.4} -> {:.4} MPa ({:.1}% red) | crest: {:.4} -> {:.4} ({:.1}%) | opt_time={:.2}s | iters={}",
            plan.baseline_peak_pressure_mpa,
            plan.optimized_peak_pressure_mpa,
            plan.peak_pressure_reduction_fraction * 100.0,
            crest_base,
            crest_opt,
            crest_red * 100.0,
            plan.optimize_time_secs,
            plan.iterations_executed
        );

        assert!(
            plan.peak_pressure_reduction_fraction >= 0.20,
            "expected >= 20% overall peak stance pressure reduction, got {:.1}%",
            plan.peak_pressure_reduction_fraction * 100.0
        );
        assert!(
            crest_red >= 0.20,
            "expected >= 20% tibial crest peak stance pressure reduction, got {:.1}%",
            crest_red * 100.0
        );

        // Verify +5% volume-gain bony prominence pressure reduction over BOTH tibial crest & fibular head.
        let opt_gain = plan.optimized_volume_gain.as_ref().unwrap();
        let gain_crest_base = plan
            .baseline_load_cases
            .volume_gain
            .pressure_field
            .eval(landmarks.tibial_crest);
        let gain_crest_opt = opt_gain.pressure_field.eval(landmarks.tibial_crest);
        let gain_crest_red = (gain_crest_base - gain_crest_opt) / gain_crest_base;
        let gain_fib_base = plan
            .baseline_load_cases
            .volume_gain
            .pressure_field
            .eval(landmarks.fibular_head);
        let gain_fib_opt = opt_gain.pressure_field.eval(landmarks.fibular_head);
        let gain_fib_red = (gain_fib_base - gain_fib_opt) / gain_fib_base;
        println!(
            "[TASK-019 +5% gain] crest: {gain_crest_base:.4} -> {gain_crest_opt:.4} ({:.1}%) | fibular: {gain_fib_base:.4} -> {gain_fib_opt:.4} ({:.1}%)",
            gain_crest_red * 100.0,
            gain_fib_red * 100.0
        );
        assert!(
            gain_crest_red >= 0.20 && gain_fib_red >= 0.20,
            "expected >= 20% +5% gain bony relief (crest={:.1}%, fib={:.1}%)",
            gain_crest_red * 100.0,
            gain_fib_red * 100.0
        );

        // Also compare against a uniform 35%-density Gyroid lattice liner under identical stance loads.
        let uniform_35 =
            rve_cell_to_neo_hookean(RveTopology::Gyroid, 0.35, TpuFilament::Tpu85A).unwrap();
        let uniform_stance = solve_stance_load_case(
            &liner,
            &vec![uniform_35; liner.fem_mesh.num_elements()],
            &winkler_base,
            Arc::new(coupled.socket_inner_sdf.clone()),
            &load_cfg.stance,
            &load_cfg.contact,
            load_cfg.interpolation_radius_mm,
        )
        .unwrap();
        let uniform_crest = uniform_stance
            .peak_pressure_near(landmarks.tibial_crest, 35.0)
            .unwrap();
        let red_crest_vs_uniform_35 = (uniform_crest - crest_opt) / uniform_crest;
        println!(
            "[TASK-019 optimizer vs uniform 35% Gyroid] peak: {:.4} -> {:.4} MPa | crest: {:.4} -> {:.4} ({:.1}% red)",
            uniform_stance.peak_inner_pressure_mpa,
            plan.optimized_peak_pressure_mpa,
            uniform_crest,
            crest_opt,
            red_crest_vs_uniform_35 * 100.0,
        );
        assert!(
            plan.optimized_peak_pressure_mpa < uniform_stance.peak_inner_pressure_mpa
                && red_crest_vs_uniform_35 >= 0.15,
            "expected lower peak pressure and >= 15% crest reduction vs uniform 35% Gyroid (got {:.1}%)",
            red_crest_vs_uniform_35 * 100.0
        );

        // Verify the optimized fields plug cleanly into op_lattice::BlendedLatticeField.
        let blended = plan.build_blended_lattice().unwrap();
        let probe = Point3::new(
            landmarks.tibial_crest.x,
            landmarks.tibial_crest.y,
            landmarks.tibial_crest.z,
        );
        assert!(blended.try_eval(probe).unwrap().is_finite());
        let (b_lo, b_hi) = blended
            .try_eval_interval(
                probe - nalgebra::Vector3::new(3.0, 3.0, 3.0),
                probe + nalgebra::Vector3::new(3.0, 3.0, 3.0),
            )
            .unwrap();
        assert!(b_lo <= blended.eval(probe) + 1e-9 && blended.eval(probe) <= b_hi + 1e-9);
        assert!(plan.density_overrides().is_empty());

        // Verify clinical DensityOverrideTerm propagates end-to-end through optimize_liner_from_load_cases.
        let mut pin_cfg = OptimizerConfig::default();
        pin_cfg.max_iterations = 1;
        pin_cfg.verify_volume_swing = false;
        pin_cfg.density_overrides = vec![DensityOverrideTerm::new(
            Some(op_core::ClinicalId::from_seed(0xBEEF)),
            landmarks.patellar_tendon_bar,
            18.0,
            -0.15,
            op_core::RbfKernel::Gaussian,
        )
        .unwrap()];
        let pin_plan = optimize_liner_from_load_cases(
            &liner,
            &winkler_base,
            Arc::new(coupled.socket_inner_sdf.clone()),
            plan.baseline_load_cases.clone(),
            &load_cfg,
            &pin_cfg,
            seed,
        )
        .expect("optimize_liner_from_load_cases with density_overrides should converge");
        assert_eq!(pin_plan.density_overrides().len(), 1);
        let rho_plain_pt = plan
            .density_field()
            .try_eval(landmarks.patellar_tendon_bar)
            .unwrap();
        let rho_pin_pt = pin_plan
            .density_field()
            .try_eval(landmarks.patellar_tendon_bar)
            .unwrap();
        let expected_pin = (rho_plain_pt - 0.15).max(pin_cfg.min_relative_density);
        assert!(
            rho_pin_pt < rho_plain_pt && (rho_pin_pt - expected_pin).abs() < 1e-6,
            "expected pin density override to soften patellar_tendon_bar to {expected_pin:.3} (plain={rho_plain_pt:.3}, pin={rho_pin_pt:.3})"
        );
    }

    #[test]
    fn optimizer_density_overrides_soften_pin_zone_and_preserve_interval_soundness() {
        use op_core::{ClinicalId, DeterministicRng, RbfKernel};

        let seed: u64 = 105;
        let tt = generate_transtibial_limb(160.0, 50.0, 32.0, 30.0, false, false, 12, 18, seed)
            .expect("synthetic TT limb");
        let landmarks = ClinicalLandmarks::from_map(&tt.landmark_coords).unwrap();

        let p_pts = vec![
            landmarks.tibial_crest,
            landmarks.fibular_head,
            landmarks.patellar_tendon_bar,
            landmarks.calf_belly,
        ];
        let p_vals = vec![1.0, 0.80, 0.12, 0.03];
        let v_vals = vec![0.3, 0.4, 0.5, 8.0];

        let p_field = Arc::new(NodalSurfaceScalarField::new(p_pts.clone(), p_vals, 28.0).unwrap());
        let v_field = Arc::new(NodalSurfaceScalarField::new(p_pts, v_vals, 28.0).unwrap());

        let base_cfg = OptimizerConfig::default();
        let (_, base_density) =
            build_optimized_fields_from_pv(Arc::clone(&p_field), Arc::clone(&v_field), &base_cfg)
                .unwrap();

        let ann_id = ClinicalId::from_seed(0xA110_7A7E);
        let pin_center = landmarks.patellar_tendon_bar;
        let mut override_cfg = base_cfg.clone();
        override_cfg.density_overrides = vec![DensityOverrideTerm::new(
            Some(ann_id),
            pin_center,
            18.0,
            -0.15,
            RbfKernel::Gaussian,
        )
        .unwrap()];

        let (_, pin_density) =
            build_optimized_fields_from_pv(p_field, v_field, &override_cfg).unwrap();
        assert_eq!(pin_density.density_overrides().len(), 1);

        let rho_base_pin = base_density.try_eval(pin_center).unwrap();
        let rho_soft_pin = pin_density.try_eval(pin_center).unwrap();
        assert!(
            (rho_base_pin - rho_soft_pin - 0.15).abs() < 1e-6,
            "expected -0.15 local density delta at pin center (base={rho_base_pin}, soft={rho_soft_pin})"
        );

        let far_pt = landmarks.calf_belly;
        let rho_base_far = base_density.try_eval(far_pt).unwrap();
        let rho_soft_far = pin_density.try_eval(far_pt).unwrap();
        assert!(
            (rho_base_far - rho_soft_far).abs() < 1e-3,
            "distant point density should remain nearly unchanged (base={rho_base_far}, soft={rho_soft_far})"
        );

        // Verify interval soundness across 120 deterministic boxes around the limb.
        let (bmin, bmax) = tt.mesh.bounds();
        let mut rng = DeterministicRng::new(seed ^ 0x55AA);
        for _ in 0..120 {
            let cx = rng.range_f64(bmin.x, bmax.x);
            let cy = rng.range_f64(bmin.y, bmax.y);
            let cz = rng.range_f64(bmin.z, bmax.z);
            let hx = rng.range_f64(1.0, 12.0);
            let hy = rng.range_f64(1.0, 12.0);
            let hz = rng.range_f64(1.0, 12.0);
            let min_p = Point3::new(cx - hx, cy - hy, cz - hz);
            let max_p = Point3::new(cx + hx, cy + hy, cz + hz);
            let (lo, hi) = pin_density.eval_interval(min_p, max_p);
            assert!(lo.is_finite() && hi.is_finite() && lo <= hi);

            for s in 0..8 {
                let sx = if (s & 1) == 0 { min_p.x } else { max_p.x };
                let sy = if (s & 2) == 0 { min_p.y } else { max_p.y };
                let sz = if (s & 4) == 0 { min_p.z } else { max_p.z };
                let v = pin_density.eval(Point3::new(sx, sy, sz));
                assert!(
                    v >= lo - 1e-9 && v <= hi + 1e-9,
                    "point density {v} outside interval [{lo}, {hi}]"
                );
            }
        }

        // Invalid override term in OptimizerConfig must fail loudly without silent clamping.
        let mut bad_cfg = override_cfg;
        bad_cfg.density_overrides.push(DensityOverrideTerm {
            annotation_id: None,
            center_mm: pin_center,
            radius_mm: -5.0,
            density_delta: -0.15,
            kernel: RbfKernel::Gaussian,
        });
        assert!(matches!(
            bad_cfg.validate(),
            Err(OpError::InvalidParameter { .. })
        ));
    }
}
