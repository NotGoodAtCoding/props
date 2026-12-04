//! Multi-posture comfort brim density gradient, topology shift, and self-supporting
//! `<= 42 deg` outward proximal edge flare (`I2-009`).
//!
//! All coordinates are strictly in millimeters (`mm`, right-handed Z-up with `+Z` proximal).
//! Sign convention: `< 0` inside solid, `0` on surface, `> 0` outside/void.

use nalgebra::Point3;
use op_core::{
    math3d, validate_aabb, IntervalField, OpError, OpResult, RetentionBrimSpec, ScalarField,
};
use op_rectify::{BrimDistanceField, BrimTargetTopology, ComfortBrimSpec};

use crate::blend::{BlendLatticeSpec, BlendedLatticeField};
use crate::mesher::BatchIntervalField;
use crate::unit_cells::UnitCellSpec;
use crate::weights::TopologyWeightField;

/// Maximum outward comfort brim flare ramp angle relative to vertical `+Z` (`deg`).
pub const MAX_BRIM_FLARE_ANGLE_DEG: f64 = 42.0;

/// Design ramp slope ceiling (`deg`) leaving margin for underlying proximal limb draft so
/// meshed comfort brim overhangs stay strictly `<= 42 deg` (and well below the `45 deg` FFF limit).
pub const SAFE_BRIM_RAMP_ANGLE_DEG: f64 = 40.0;

/// Maximum derivative `max_{t in [0, 1]} d/dt smoothstep5(t) = 15 / 8` at `t = 0.5`.
pub const SMOOTHSTEP5_MAX_SLOPE: f64 = 1.875;

/// Minimum axial margin (`mm`) keeping the mechanical retention snap-lip below the
/// flexible proximal comfort brim edge (`brim_z_mm <= z_trim_min - 8.0 mm`).
pub const MIN_RETENTION_BRIM_OFFSET_MM: f64 = 8.0;

/// Exact 1-Lipschitz monotonically non-decreasing rounded-corner intersection `max(a, b)`
/// filleted with radius `r >= 0`.
#[inline]
pub(crate) fn round_corner(a: f64, b: f64, r: f64) -> f64 {
    if r <= 0.0 {
        return a.max(b);
    }
    let ax = (a + r).max(0.0);
    let bx = (b + r).max(0.0);
    ax.hypot(bx) + (a + r).max(b + r).min(0.0) - r
}

/// C^2-continuous quintic `smoothstep5` density modulation field over the proximal comfort brim band.
///
/// Smoothly tapers `base_density(p)` down toward `brim.spec().min_density` (`0.15..=0.35`,
/// typically `0.15..=0.20`) over `brim.spec().transition_band_mm` (`20..=30 mm`) using:
/// `rho(p) = (1 - w_brim(p)) * rho_base(p) + w_brim(p) * min(rho_base(p), min_density)`.
#[derive(Debug, Clone)]
pub struct ComfortBrimDensityField<D> {
    base_density: D,
    brim: BrimDistanceField,
}

impl<D> ComfortBrimDensityField<D> {
    /// Builds and validates a [`ComfortBrimDensityField`].
    pub fn new(base_density: D, brim: BrimDistanceField) -> OpResult<Self> {
        brim.trimline().validate()?;
        brim.spec().validate()?;
        let min_d = brim.spec().min_density;
        if !(UnitCellSpec::MIN_RELATIVE_DENSITY..=UnitCellSpec::MAX_RELATIVE_DENSITY)
            .contains(&min_d)
        {
            return Err(OpError::invalid_parameter(
                "min_density",
                format!(
                    "comfort brim min_density ({min_d}) must be inside [{}, {}]",
                    UnitCellSpec::MIN_RELATIVE_DENSITY,
                    UnitCellSpec::MAX_RELATIVE_DENSITY
                ),
            ));
        }
        Ok(Self { base_density, brim })
    }

    /// Returns the underlying base density field.
    pub fn base_density(&self) -> &D {
        &self.base_density
    }

    /// Returns the proximal [`BrimDistanceField`].
    pub const fn brim(&self) -> &BrimDistanceField {
        &self.brim
    }

    /// Analytical upper bound on axial density gradient `|d rho / dz|` (`1/mm`) across the
    /// transition band for a base density bounded above by `max_base_density`.
    #[inline]
    pub fn max_smoothstep_axial_gradient_bound(&self, max_base_density: f64) -> f64 {
        let delta = (max_base_density - self.brim.spec().min_density).max(0.0);
        delta * SMOOTHSTEP5_MAX_SLOPE / self.brim.spec().transition_band_mm
    }
}

impl<D: ScalarField> ComfortBrimDensityField<D> {
    /// Evaluates the comfort-brim density at `p` (`mm`) with explicit finite validation.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in ComfortBrimDensityField::try_eval: {p:?}"
            )));
        }
        let val = self.eval(p);
        if !val.is_finite() {
            return Err(OpError::SdfError(format!(
                "ComfortBrimDensityField produced non-finite density {val} at {p:?}"
            )));
        }
        Ok(val)
    }
}

impl<D: ScalarField> ScalarField for ComfortBrimDensityField<D> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        let rho_base = self.base_density.eval(p);
        let w = self.brim.brim_weight(p);
        if !rho_base.is_finite() || !w.is_finite() {
            return f64::NAN;
        }
        let target = rho_base.min(self.brim.spec().min_density);
        (1.0 - w) * rho_base + w * target
    }
}

impl<D: IntervalField> IntervalField for ComfortBrimDensityField<D> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        let (rho_lo, rho_hi) = self.base_density.eval_interval(min, max);
        let (w_lo, w_hi) = self.brim.brim_weight_interval(min, max);
        if !rho_lo.is_finite()
            || !rho_hi.is_finite()
            || !w_lo.is_finite()
            || !w_hi.is_finite()
            || rho_lo > rho_hi
            || w_lo > w_hi
        {
            return (f64::NAN, f64::NAN);
        }
        let m = self.brim.spec().min_density;
        // (1 - w) * r + w * min(r, m) is non-decreasing in r and non-increasing in w.
        let out_lo = (1.0 - w_hi) * rho_lo + w_hi * rho_lo.min(m);
        let out_hi = (1.0 - w_lo) * rho_hi + w_lo * rho_hi.min(m);
        (out_lo.min(out_hi), out_lo.max(out_hi))
    }
}

/// Smoothly shifts multi-topology weights `[w_gyroid, w_diamond, w_auxetic]` toward the
/// compliant comfort brim target (`ReEntrantAuxetic` or `Gyroid`) over the proximal transition
/// band, boosted inside tagged high-flexion sectors (`PosteriorPopliteal`, `AnteriorMedialGroin`).
#[derive(Debug, Clone)]
pub struct ComfortBrimTopologyWeights<W> {
    base_weights: W,
    brim: BrimDistanceField,
}

impl<W> ComfortBrimTopologyWeights<W> {
    /// Builds and validates a [`ComfortBrimTopologyWeights`] wrapper.
    pub fn new(base_weights: W, brim: BrimDistanceField) -> OpResult<Self> {
        brim.trimline().validate()?;
        brim.spec().validate()?;
        Ok(Self { base_weights, brim })
    }

    /// Returns the underlying base [`TopologyWeightField`].
    pub fn base_weights(&self) -> &W {
        &self.base_weights
    }

    /// Returns the proximal [`BrimDistanceField`].
    pub const fn brim(&self) -> &BrimDistanceField {
        &self.brim
    }

    /// Returns the pure target topology weights `[w_gyroid, w_diamond, w_auxetic]` for
    /// `brim.spec().target_topology`.
    #[inline]
    pub const fn target_weights(&self) -> [f64; 3] {
        match self.brim.spec().target_topology {
            BrimTargetTopology::Gyroid => [1.0, 0.0, 0.0],
            BrimTargetTopology::ReEntrantAuxetic => [0.0, 0.0, 1.0],
        }
    }

    #[inline]
    const fn target_index(&self) -> usize {
        match self.brim.spec().target_topology {
            BrimTargetTopology::Gyroid => 0,
            BrimTargetTopology::ReEntrantAuxetic => 2,
        }
    }
}

impl<W: TopologyWeightField> ComfortBrimTopologyWeights<W> {
    /// Evaluates normalized comfort-brim weights at `p` (`mm`) with finite validation.
    pub fn try_eval_weights(&self, p: Point3<f64>) -> OpResult<[f64; 3]> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in ComfortBrimTopologyWeights::try_eval_weights: {p:?}"
            )));
        }
        let w = self.eval_weights(p);
        if !w.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "ComfortBrimTopologyWeights produced non-finite weights {w:?} at {p:?}"
            )));
        }
        Ok(w)
    }
}

impl<W: TopologyWeightField> TopologyWeightField for ComfortBrimTopologyWeights<W> {
    #[inline]
    fn eval_weights(&self, p: Point3<f64>) -> [f64; 3] {
        let base = self.base_weights.eval_weights(p);
        let alpha = self.brim.boosted_brim_weight(p);
        if !base.iter().all(|v| v.is_finite()) || !alpha.is_finite() {
            return [f64::NAN, f64::NAN, f64::NAN];
        }
        let target = self.target_weights();
        let one_minus_a = 1.0 - alpha;
        [
            one_minus_a * base[0] + alpha * target[0],
            one_minus_a * base[1] + alpha * target[1],
            one_minus_a * base[2] + alpha * target[2],
        ]
    }

    #[inline]
    fn eval_weights_interval(&self, min: Point3<f64>, max: Point3<f64>) -> [(f64, f64); 3] {
        if validate_aabb(min, max).is_err() {
            return [(f64::NAN, f64::NAN); 3];
        }
        let w_ivs = self.base_weights.eval_weights_interval(min, max);
        let (a_lo, a_hi) = self.brim.boosted_brim_weight_interval(min, max);
        if !w_ivs
            .iter()
            .all(|(lo, hi)| lo.is_finite() && hi.is_finite() && *lo <= *hi)
            || !a_lo.is_finite()
            || !a_hi.is_finite()
            || a_lo > a_hi
        {
            return [(f64::NAN, f64::NAN); 3];
        }

        let target_idx = self.target_index();
        let mut out = [(0.0, 1.0); 3];
        for i in 0..3 {
            let (w_lo, w_hi) = (w_ivs[i].0.clamp(0.0, 1.0), w_ivs[i].1.clamp(0.0, 1.0));
            let (lo, hi) = if i == target_idx {
                // (1 - alpha) * w + alpha is non-decreasing in both w and alpha.
                (
                    (1.0 - a_lo) * w_lo + a_lo,
                    (1.0 - a_hi) * w_hi + a_hi,
                )
            } else {
                // (1 - alpha) * w is non-decreasing in w and non-increasing in alpha.
                ((1.0 - a_hi) * w_lo, (1.0 - a_lo) * w_hi)
            };
            let c_lo = lo.clamp(0.0, 1.0);
            let c_hi = hi.clamp(0.0, 1.0);
            out[i] = (c_lo.min(c_hi), c_lo.max(c_hi));
        }
        out
    }
}

/// Convenience builder creating a [`BlendedLatticeField`] wrapped with
/// [`ComfortBrimTopologyWeights`] and [`ComfortBrimDensityField`].
pub fn build_comfort_brim_lattice<W: TopologyWeightField, D: IntervalField>(
    mut spec: BlendLatticeSpec,
    base_weights: W,
    base_density: D,
    brim: BrimDistanceField,
) -> OpResult<BlendedLatticeField<ComfortBrimTopologyWeights<W>, ComfortBrimDensityField<D>>> {
    spec.min_relative_density = spec.min_relative_density.min(brim.spec().min_density);
    let weights = ComfortBrimTopologyWeights::new(base_weights, brim.clone())?;
    let density = ComfortBrimDensityField::new(base_density, brim)?;
    BlendedLatticeField::new(spec, weights, density)
}

/// Self-supporting `<= 42 deg` outward-flared proximal comfort brim shell SDF with a smooth
/// `1.5..=3.0 mm` rounded proximal edge and conservative [`IntervalField`] bounds.
///
/// Sign convention: `< 0` inside solid envelope, `0` on surface, `> 0` outside.
#[derive(Debug, Clone)]
pub struct ComfortBrimEnvelope<S> {
    limb_sdf: S,
    brim: BrimDistanceField,
    liner_thickness_mm: f64,
    edge_radius_mm: f64,
    flare_floor_z_mm: Option<f64>,
    flare_ramp_height_mm: f64,
}

impl<S> ComfortBrimEnvelope<S> {
    /// Minimum axial ramp height (`mm`) ensuring `|d(delta_out)/dz| <= tan(SAFE_BRIM_RAMP_ANGLE_DEG)`
    /// when a retention-brim lower Z floor is active.
    pub fn min_ramp_height_for_spec(spec: &ComfortBrimSpec) -> f64 {
        let slope_budget = SAFE_BRIM_RAMP_ANGLE_DEG
            .to_radians()
            .tan()
            .min(MAX_BRIM_FLARE_ANGLE_DEG.to_radians().tan());
        let band_slope = spec.flare_mm * SMOOTHSTEP5_MAX_SLOPE / spec.transition_band_mm;
        let rem_slope = (slope_budget - band_slope).max(0.15);
        spec.flare_mm * SMOOTHSTEP5_MAX_SLOPE / rem_slope
    }

    /// Computes the maximum `brim_z_mm` (`mm`) for a [`RetentionBrimSpec`] that keeps the
    /// retention lip at least `8.0 mm` below `z_trim_min` and leaves sufficient room above the
    /// retention lip for a `<= 42 deg` outward comfort flare ramp.
    pub fn recommended_max_retention_brim_z_mm(
        brim: &BrimDistanceField,
        retention_spec: &RetentionBrimSpec,
    ) -> OpResult<f64> {
        brim.trimline().validate()?;
        brim.spec().validate()?;
        retention_spec.validate()?;
        let half_flat = (0.5 * retention_spec.lip_height_mm - retention_spec.lip_protrusion_mm).max(0.0);
        let half_span = half_flat + retention_spec.lip_protrusion_mm + retention_spec.fillet_radius_mm;
        let min_ramp = Self::min_ramp_height_for_spec(brim.spec());
        let z_min = brim.trimline().global_min_z_mm;
        Ok((z_min - MIN_RETENTION_BRIM_OFFSET_MM).min(z_min - half_span - min_ramp))
    }

    /// Constructs a [`ComfortBrimEnvelope`] whose outward flare transitions smoothly over the
    /// full `brim.spec().transition_band_mm` (`20..=30 mm`).
    pub fn new(
        limb_sdf: S,
        brim: BrimDistanceField,
        liner_thickness_mm: f64,
    ) -> OpResult<Self> {
        Self::build(limb_sdf, brim, liner_thickness_mm, None)
    }

    /// Constructs a [`ComfortBrimEnvelope`] whose outward flare begins strictly above
    /// `retention_brim_top_z_mm` (top edge of [`crate::mating::RetentionBrimField`]), ensuring
    /// the comfort flare never interferes with the rigid socket retention undercut while keeping
    /// flare ramp angles strictly `<= 42 deg`.
    pub fn with_retention_brim_clearance(
        limb_sdf: S,
        brim: BrimDistanceField,
        liner_thickness_mm: f64,
        retention_brim_top_z_mm: f64,
    ) -> OpResult<Self> {
        if !retention_brim_top_z_mm.is_finite() {
            return Err(OpError::invalid_parameter(
                "retention_brim_top_z_mm",
                "retention_brim_top_z_mm must be finite",
            ));
        }
        Self::build(
            limb_sdf,
            brim,
            liner_thickness_mm,
            Some(retention_brim_top_z_mm),
        )
    }

    fn build(
        limb_sdf: S,
        brim: BrimDistanceField,
        liner_thickness_mm: f64,
        flare_floor_z_mm: Option<f64>,
    ) -> OpResult<Self> {
        brim.trimline().validate()?;
        brim.spec().validate()?;
        if !liner_thickness_mm.is_finite() || liner_thickness_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "liner_thickness_mm",
                "liner_thickness_mm must be finite and > 0 mm",
            ));
        }
        let min_ramp_h = Self::min_ramp_height_for_spec(brim.spec());
        let flare_ramp_height_mm = match flare_floor_z_mm {
            Some(z_floor) => {
                let avail = brim.trimline().global_min_z_mm - z_floor;
                if avail < min_ramp_h - 1e-9 {
                    return Err(OpError::invalid_parameter(
                        "retention_brim_top_z_mm",
                        format!(
                            "retention brim top ({z_floor:.2} mm) leaves {avail:.2} mm below trimline min ({:.2} mm), below {min_ramp_h:.2} mm required for <= {MAX_BRIM_FLARE_ANGLE_DEG} deg flare",
                            brim.trimline().global_min_z_mm
                        ),
                    ));
                }
                avail
            }
            None => brim.spec().transition_band_mm,
        };

        let edge_radius_mm = brim
            .spec()
            .flare_mm
            .min(0.45 * (liner_thickness_mm + brim.spec().flare_mm));

        Ok(Self {
            limb_sdf,
            brim,
            liner_thickness_mm,
            edge_radius_mm,
            flare_floor_z_mm,
            flare_ramp_height_mm,
        })
    }

    /// Returns the underlying limb SDF.
    pub fn limb_sdf(&self) -> &S {
        &self.limb_sdf
    }

    /// Returns the proximal [`BrimDistanceField`].
    pub const fn brim(&self) -> &BrimDistanceField {
        &self.brim
    }

    /// Returns nominal liner wall thickness (`mm`).
    pub const fn liner_thickness_mm(&self) -> f64 {
        self.liner_thickness_mm
    }

    /// Returns the rounded proximal rim edge radius (`mm`, `1.5..=3.0 mm` for standard liners).
    pub const fn edge_radius_mm(&self) -> f64 {
        self.edge_radius_mm
    }

    /// Returns the optional lower Z floor (`mm`) above which the outward flare ramp activates.
    pub const fn flare_floor_z_mm(&self) -> Option<f64> {
        self.flare_floor_z_mm
    }

    /// Returns the analytical upper bound on the outward flare ramp angle from vertical `+Z` (`deg`).
    pub fn max_flare_slope_deg(&self) -> f64 {
        let flare = self.brim.spec().flare_mm;
        let band = self.brim.spec().transition_band_mm;
        let band_slope = flare * SMOOTHSTEP5_MAX_SLOPE / band;
        let total_slope = match self.flare_floor_z_mm {
            Some(_) => band_slope + flare * SMOOTHSTEP5_MAX_SLOPE / self.flare_ramp_height_mm,
            None => band_slope,
        };
        total_slope.atan().to_degrees()
    }

    #[inline]
    pub(crate) fn delta_out_with_s(&self, z: f64, s: f64) -> f64 {
        let band = self.brim.spec().transition_band_mm;
        let w_band = 1.0 - math3d::smoothstep5((s / band).clamp(0.0, 1.0));
        let w_above = match self.flare_floor_z_mm {
            Some(z_floor) => {
                math3d::smoothstep5(((z - z_floor) / self.flare_ramp_height_mm).clamp(0.0, 1.0))
            }
            None => 1.0,
        };
        self.brim.spec().flare_mm * w_band * w_above
    }

    #[inline]
    pub(crate) fn delta_out_interval_with_s(
        &self,
        z_min: f64,
        z_max: f64,
        s_lo: f64,
        s_hi: f64,
    ) -> (f64, f64) {
        let band = self.brim.spec().transition_band_mm;
        let wb_lo = 1.0 - math3d::smoothstep5((s_hi / band).clamp(0.0, 1.0));
        let wb_hi = 1.0 - math3d::smoothstep5((s_lo / band).clamp(0.0, 1.0));
        let (wa_lo, wa_hi) = match self.flare_floor_z_mm {
            Some(z_floor) => (
                math3d::smoothstep5(
                    ((z_min - z_floor) / self.flare_ramp_height_mm).clamp(0.0, 1.0),
                ),
                math3d::smoothstep5(
                    ((z_max - z_floor) / self.flare_ramp_height_mm).clamp(0.0, 1.0),
                ),
            ),
            None => (1.0, 1.0),
        };
        let flare = self.brim.spec().flare_mm;
        (flare * wb_lo * wa_lo, flare * wb_hi * wa_hi)
    }

    /// Evaluates the outward radial flare excursion (`mm`, in `[0.0, flare_mm]`) at `p`.
    #[inline]
    pub fn delta_out_at_p(&self, p: Point3<f64>) -> f64 {
        let s = self.brim.eval(p);
        if !s.is_finite() {
            return f64::NAN;
        }
        self.delta_out_with_s(p.z, s)
    }

    /// Evaluates conservative `(min, max)` bounds for [`Self::delta_out_at_p`] over `[min, max]`.
    #[inline]
    pub fn delta_out_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (s_lo, s_hi) = self.brim.eval_interval(min, max);
        if !s_lo.is_finite() || !s_hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        self.delta_out_interval_with_s(min.z, max.z, s_lo, s_hi)
    }

    /// Evaluates the flared outer boundary SDF `limb_d - (liner_thickness_mm + delta_out(p))`.
    #[inline]
    pub fn eval_outer_with_d(&self, p: Point3<f64>, limb_d: f64) -> f64 {
        let d_out = self.delta_out_at_p(p);
        if !d_out.is_finite() {
            return f64::NAN;
        }
        limb_d - (self.liner_thickness_mm + d_out)
    }

    /// Evaluates conservative bounds for [`Self::eval_outer_with_d`] over `[min, max]`.
    #[inline]
    pub fn eval_outer_interval_with_d(
        &self,
        min: Point3<f64>,
        max: Point3<f64>,
        d_lo: f64,
        d_hi: f64,
    ) -> (f64, f64) {
        let (do_lo, do_hi) = self.delta_out_interval(min, max);
        if !do_lo.is_finite() || !do_hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        (
            d_lo - (self.liner_thickness_mm + do_hi),
            d_hi - (self.liner_thickness_mm + do_lo),
        )
    }

    /// Evaluates the full inner + flared outer + rounded proximal top envelope given `limb_d`
    /// and a precomputed outer boundary `outer_sdf`.
    #[inline]
    pub fn eval_with_outer_and_d(&self, p: Point3<f64>, limb_d: f64, outer_sdf: f64) -> f64 {
        let s = self.brim.eval(p);
        if !s.is_finite() {
            return f64::NAN;
        }
        let b_top = -s;
        let f_in = round_corner(-limb_d, b_top, self.edge_radius_mm);
        let f_out = round_corner(outer_sdf, b_top, self.edge_radius_mm);
        f_in.max(f_out)
    }

    /// Evaluates conservative bounds for [`Self::eval_with_outer_and_d`] over `[min, max]`.
    #[inline]
    pub fn eval_interval_with_outer_and_d(
        &self,
        min: Point3<f64>,
        max: Point3<f64>,
        d_lo: f64,
        d_hi: f64,
        outer_lo: f64,
        outer_hi: f64,
    ) -> (f64, f64) {
        let (s_lo, s_hi) = self.brim.eval_interval(min, max);
        if !s_lo.is_finite() || !s_hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let b_top_lo = -s_hi;
        let b_top_hi = -s_lo;
        let f_in_lo = round_corner(-d_hi, b_top_lo, self.edge_radius_mm);
        let f_in_hi = round_corner(-d_lo, b_top_hi, self.edge_radius_mm);
        let f_out_lo = round_corner(outer_lo, b_top_lo, self.edge_radius_mm);
        let f_out_hi = round_corner(outer_hi, b_top_hi, self.edge_radius_mm);
        (f_in_lo.max(f_out_lo), f_in_hi.max(f_out_hi))
    }

    /// Evaluates the comfort brim shell envelope using precomputed `limb_d = limb_sdf.eval(p)`.
    #[inline]
    pub fn eval_with_d(&self, p: Point3<f64>, limb_d: f64) -> f64 {
        let outer = self.eval_outer_with_d(p, limb_d);
        if !outer.is_finite() {
            return f64::NAN;
        }
        self.eval_with_outer_and_d(p, limb_d, outer)
    }

    /// Evaluates conservative envelope bounds using precomputed `(d_lo, d_hi)` of `limb_sdf`.
    #[inline]
    pub fn eval_interval_with_d(
        &self,
        min: Point3<f64>,
        max: Point3<f64>,
        d_lo: f64,
        d_hi: f64,
    ) -> (f64, f64) {
        let (outer_lo, outer_hi) = self.eval_outer_interval_with_d(min, max, d_lo, d_hi);
        if !outer_lo.is_finite() || !outer_hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        self.eval_interval_with_outer_and_d(min, max, d_lo, d_hi, outer_lo, outer_hi)
    }
}

impl<S: ScalarField> ComfortBrimEnvelope<S> {
    /// Evaluates the comfort brim envelope at `p` (`mm`) with explicit finite validation.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in ComfortBrimEnvelope::try_eval: {p:?}"
            )));
        }
        let v = self.eval(p);
        if !v.is_finite() {
            return Err(OpError::SdfError(format!(
                "ComfortBrimEnvelope produced non-finite value {v} at {p:?}"
            )));
        }
        Ok(v)
    }
}

impl<S: ScalarField> ScalarField for ComfortBrimEnvelope<S> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        let d = self.limb_sdf.eval(p);
        if !d.is_finite() {
            return f64::NAN;
        }
        self.eval_with_d(p, d)
    }
}

impl<S: IntervalField> IntervalField for ComfortBrimEnvelope<S> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        let (d_lo, d_hi) = self.limb_sdf.eval_interval(min, max);
        if !d_lo.is_finite() || !d_hi.is_finite() || d_lo > d_hi {
            return (f64::NAN, f64::NAN);
        }
        self.eval_interval_with_d(min, max, d_lo, d_hi)
    }
}

impl<S: IntervalField> BatchIntervalField for ComfortBrimEnvelope<S> {}
