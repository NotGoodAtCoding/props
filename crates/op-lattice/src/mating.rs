//! Modular liner-socket mating features: distal anti-rotation keyway and proximal
//! circumferential retention brim lip with guaranteed positive radial/axial clearance.
//!
//! All coordinates are strictly in millimeters (`mm`, right-handed Z-up with `+Z` proximal).
//! Sign convention: `< 0` inside solid (or cavity for [`MatedEnvelope::socket_inner`]),
//! `0` on surface, `> 0` outside.

use nalgebra::Point3;
use op_core::{
    box_center_and_half_diag, lipschitz_interval, IntervalField, KeywaySpec, LinerSocketInterface,
    OpError, OpResult, RetentionBrimSpec, ScalarField, TriMesh,
};
use op_rectify::{BrimDistanceField, ComfortBrimSpec, TrimlineCurve};
use serde::{Deserialize, Serialize};

use crate::bridge::smooth_min;
use crate::comfort_brim::{ComfortBrimEnvelope, MIN_RETENTION_BRIM_OFFSET_MM};
use crate::hygiene_skin::HygieneSkinLiner;
use crate::mesher::BatchIntervalField;
use crate::shims::ShimDetentField;

const MATING_CORE_BLEND_MM: f64 = 0.5;

/// Shared geometric configuration for liner-socket mating features (distal keyway + proximal brim).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatingFeatureConfig {
    /// Shared clearance and feature specification (`op_core::LinerSocketInterface`).
    pub interface: LinerSocketInterface,
    /// Nominal TPU liner wall thickness (`mm`, e.g. `6.0 mm`).
    pub liner_thickness_mm: f64,
    /// Distal residual limb apex (`mm`); keyway lobes radiate around `[x, y]`.
    #[serde(with = "op_core::point3_serde")]
    pub distal_apex: Point3<f64>,
    /// Axial offset above `distal_apex.z` where the full-depth distal keyway begins (`mm`).
    pub keyway_z_offset_mm: f64,
    /// Minimum radial start offset from `[distal_apex.x, distal_apex.y]` (`mm`) keeping central drain clear.
    pub keyway_min_radial_mm: f64,
    /// Smooth-min fillet radius (`mm`) blending the keyway into the outer liner / inner socket wall.
    pub keyway_fillet_mm: f64,
    /// Axial center Z coordinate of the proximal retention brim lip (`mm`).
    pub brim_z_mm: f64,
    /// Inward penetration depth (`mm`) anchoring solid mating features into the liner outer wall.
    pub anchor_depth_mm: f64,
}

impl MatingFeatureConfig {
    /// Minimum recommended FFF radial/axial mating clearance (`mm`).
    pub const MIN_CLEARANCE_MM: f64 = 0.25;

    /// Builds and validates a [`MatingFeatureConfig`] with sensible clinical defaults.
    pub fn new(
        interface: LinerSocketInterface,
        liner_thickness_mm: f64,
        distal_apex: Point3<f64>,
        brim_z_mm: f64,
    ) -> OpResult<Self> {
        let cfg = Self {
            interface,
            liner_thickness_mm,
            distal_apex,
            keyway_z_offset_mm: 2.0,
            keyway_min_radial_mm: 4.5,
            keyway_fillet_mm: 2.0,
            brim_z_mm,
            anchor_depth_mm: (1.5_f64).min(liner_thickness_mm * 0.5),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Places the proximal retention brim cleanly below `proximal_trim_z_mm`.
    pub fn for_limb_bounds(
        interface: LinerSocketInterface,
        liner_thickness_mm: f64,
        distal_apex: Point3<f64>,
        proximal_trim_z_mm: f64,
    ) -> OpResult<Self> {
        if !proximal_trim_z_mm.is_finite() {
            return Err(OpError::invalid_parameter(
                "proximal_trim_z_mm",
                "proximal trim Z must be finite",
            ));
        }
        let brim_z_mm = proximal_trim_z_mm - 0.5 * interface.retention_brim.lip_height_mm - 3.0;
        Self::new(interface, liner_thickness_mm, distal_apex, brim_z_mm)
    }

    /// Places the mechanical retention brim safely below a proximal [`BrimDistanceField`]
    /// (`brim_z_mm <= z_trim_min - 8.0 mm`, leaving room above the retention lip for a
    /// `<= 42 deg` outward comfort flare ramp).
    pub fn for_comfort_brim(
        interface: LinerSocketInterface,
        liner_thickness_mm: f64,
        distal_apex: Point3<f64>,
        brim: &BrimDistanceField,
    ) -> OpResult<Self> {
        let max_brim_z = ComfortBrimEnvelope::<()>::recommended_max_retention_brim_z_mm(
            brim,
            &interface.retention_brim,
        )?;
        Self::new(interface, liner_thickness_mm, distal_apex, max_brim_z - 1.0)
    }

    /// Minimum guaranteed mating clearance (`mm`) across nominal wall, keyway, and retention brim.
    #[inline]
    pub fn min_clearance_mm(&self) -> f64 {
        self.interface
            .nominal_radial_clearance_mm
            .min(self.interface.keyway.radial_clearance_mm)
            .min(self.interface.retention_brim.axial_clearance_mm)
    }

    /// Axial `[z_base, z_top]` range of the distal anti-rotation keyway (`mm`).
    #[inline]
    pub fn keyway_z_range(&self) -> (f64, f64) {
        let z0 = self.distal_apex.z + self.keyway_z_offset_mm;
        (z0, z0 + self.interface.keyway.length_mm)
    }

    /// Axial `[z_lo, z_hi]` extent of the proximal retention brim lip including its 45-deg chamfers (`mm`).
    #[inline]
    pub fn brim_z_range(&self) -> (f64, f64) {
        let half_flat = (0.5 * self.interface.retention_brim.lip_height_mm
            - self.interface.retention_brim.lip_protrusion_mm)
            .max(0.0);
        let half_span = half_flat
            + self.interface.retention_brim.lip_protrusion_mm
            + self.interface.retention_brim.fillet_radius_mm;
        (self.brim_z_mm - half_span, self.brim_z_mm + half_span)
    }

    /// Validates all mating feature geometry and clearances.
    pub fn validate(&self) -> OpResult<()> {
        self.interface.validate()?;
        if !self.liner_thickness_mm.is_finite() || self.liner_thickness_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "liner_thickness_mm",
                "liner thickness must be finite and > 0 mm",
            ));
        }
        if !self.distal_apex.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::invalid_parameter(
                "distal_apex",
                "distal apex coordinates must be finite",
            ));
        }
        if !self.keyway_z_offset_mm.is_finite() || self.keyway_z_offset_mm < -self.liner_thickness_mm
        {
            return Err(OpError::invalid_parameter(
                "keyway_z_offset_mm",
                "keyway_z_offset_mm must be finite and >= -liner_thickness_mm",
            ));
        }
        if !self.keyway_min_radial_mm.is_finite() || self.keyway_min_radial_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "keyway_min_radial_mm",
                "keyway_min_radial_mm must be finite and >= 0 mm",
            ));
        }
        if !self.keyway_fillet_mm.is_finite() || self.keyway_fillet_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "keyway_fillet_mm",
                "keyway_fillet_mm must be finite and >= 0 mm",
            ));
        }
        if !self.brim_z_mm.is_finite() {
            return Err(OpError::invalid_parameter(
                "brim_z_mm",
                "brim_z_mm must be finite",
            ));
        }
        let (_, kw_top) = self.keyway_z_range();
        if self.brim_z_mm <= kw_top {
            return Err(OpError::invalid_parameter(
                "brim_z_mm",
                format!(
                    "proximal retention brim_z_mm ({:.2}) must be strictly above distal keyway top ({:.2})",
                    self.brim_z_mm, kw_top
                ),
            ));
        }
        if !self.anchor_depth_mm.is_finite()
            || self.anchor_depth_mm <= 0.0
            || self.anchor_depth_mm > self.liner_thickness_mm
        {
            return Err(OpError::invalid_parameter(
                "anchor_depth_mm",
                "anchor_depth_mm must be finite within (0, liner_thickness_mm]",
            ));
        }
        Ok(())
    }
}

/// 1-Lipschitz SDF for the distal anti-rotation keyway (male liner lug when `clearance_offset_mm == 0`,
/// female socket slot when `clearance_offset_mm == spec.radial_clearance_mm`).
#[derive(Debug, Clone)]
pub struct DistalKeywayField<S> {
    limb_sdf: S,
    spec: KeywaySpec,
    liner_thickness_mm: f64,
    axis_xy: [f64; 2],
    z_base_mm: f64,
    z_top_mm: f64,
    min_radial_mm: f64,
    clearance_offset_mm: f64,
    lobe_axes: Vec<[f64; 2]>,
}

impl<S> DistalKeywayField<S> {
    /// Builds a validated distal anti-rotation keyway field.
    pub fn new(
        limb_sdf: S,
        spec: KeywaySpec,
        liner_thickness_mm: f64,
        axis_xy: [f64; 2],
        z_base_mm: f64,
        min_radial_mm: f64,
        clearance_offset_mm: f64,
    ) -> OpResult<Self> {
        spec.validate()?;
        if !liner_thickness_mm.is_finite() || liner_thickness_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "liner_thickness_mm",
                "liner thickness must be finite and > 0 mm",
            ));
        }
        if !axis_xy.iter().all(|v| v.is_finite()) || !z_base_mm.is_finite() {
            return Err(OpError::invalid_parameter(
                "keyway_origin",
                "keyway axis_xy and z_base_mm must be finite",
            ));
        }
        if !min_radial_mm.is_finite() || min_radial_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "min_radial_mm",
                "keyway min_radial_mm must be finite and >= 0 mm",
            ));
        }
        if !clearance_offset_mm.is_finite() || clearance_offset_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "clearance_offset_mm",
                "keyway clearance_offset_mm must be finite and >= 0 mm",
            ));
        }

        let count = spec.count as usize;
        let base_rad = spec.azimuth_deg.to_radians();
        let step = std::f64::consts::TAU / count as f64;
        let mut lobe_axes = Vec::with_capacity(count);
        for k in 0..count {
            let theta = base_rad + k as f64 * step;
            let (s, c) = theta.sin_cos();
            lobe_axes.push([c, s]);
        }

        Ok(Self {
            limb_sdf,
            spec,
            liner_thickness_mm,
            axis_xy,
            z_base_mm,
            z_top_mm: z_base_mm + spec.length_mm,
            min_radial_mm,
            clearance_offset_mm,
            lobe_axes,
        })
    }

    pub fn limb_sdf(&self) -> &S {
        &self.limb_sdf
    }

    pub const fn spec(&self) -> &KeywaySpec {
        &self.spec
    }

    pub const fn z_range(&self) -> (f64, f64) {
        (self.z_base_mm, self.z_top_mm)
    }

    /// 1-Lipschitz 2D lateral lobe distance `min_k max(|w_k| - half_w, min_radial_mm - s_k)`.
    #[inline]
    fn eval_lateral_lobe_dist(&self, p: Point3<f64>) -> f64 {
        let dx = p.x - self.axis_xy[0];
        let dy = p.y - self.axis_xy[1];
        let half_w = 0.5 * self.spec.width_mm;
        let mut best = f64::INFINITY;
        for &[ux, uy] in &self.lobe_axes {
            let s = dx * ux + dy * uy;
            let w = (-dx * uy + dy * ux).abs();
            let d = (w - half_w).max(self.min_radial_mm - s);
            best = best.min(d);
        }
        best
    }

    /// Exact distance outside axial `[z_base_mm, z_top_mm]` (0 inside, 45-deg bevel outside).
    #[inline]
    fn eval_axial_ramp(&self, z: f64) -> f64 {
        (self.z_base_mm - z).max(0.0).max((z - self.z_top_mm).max(0.0))
    }

    #[inline]
    fn eval_axial_ramp_interval(&self, z_min: f64, z_max: f64) -> (f64, f64) {
        let lo = if z_max < self.z_base_mm {
            self.z_base_mm - z_max
        } else if z_min > self.z_top_mm {
            z_min - self.z_top_mm
        } else {
            0.0
        };
        let hi = (self.z_base_mm - z_min)
            .max(z_max - self.z_top_mm)
            .max(0.0);
        (lo, hi)
    }

    /// Evaluates the keyway SDF using precomputed `limb_d = limb_sdf.eval(p)`.
    #[inline]
    pub fn eval_with_d(&self, p: Point3<f64>, limb_d: f64) -> f64 {
        let d_lat = self.eval_lateral_lobe_dist(p);
        let dz = self.eval_axial_ramp(p.z);
        let rad_target = self.liner_thickness_mm + self.spec.depth_mm;
        let f_rad_z = 0.5 * ((limb_d - rad_target) + dz);
        d_lat.max(f_rad_z) - self.clearance_offset_mm
    }

    /// Evaluates conservative keyway bounds using precomputed `(d_lo, d_hi)` of `limb_sdf`.
    #[inline]
    pub fn eval_interval_with_d(
        &self,
        min: Point3<f64>,
        max: Point3<f64>,
        d_lo: f64,
        d_hi: f64,
    ) -> (f64, f64) {
        let (center, half_diag) = box_center_and_half_diag(min, max);
        let (lat_lo, lat_hi) = lipschitz_interval(self.eval_lateral_lobe_dist(center), half_diag, 1.0);
        let (dz_lo, dz_hi) = self.eval_axial_ramp_interval(min.z, max.z);
        let rad_target = self.liner_thickness_mm + self.spec.depth_mm;
        let frz_lo = 0.5 * ((d_lo - rad_target) + dz_lo);
        let frz_hi = 0.5 * ((d_hi - rad_target) + dz_hi);
        (
            lat_lo.max(frz_lo) - self.clearance_offset_mm,
            lat_hi.max(frz_hi) - self.clearance_offset_mm,
        )
    }
}

impl<S: ScalarField> ScalarField for DistalKeywayField<S> {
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

impl<S: IntervalField> IntervalField for DistalKeywayField<S> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (d_lo, d_hi) = self.limb_sdf.eval_interval(min, max);
        if !d_lo.is_finite() || !d_hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        self.eval_interval_with_d(min, max, d_lo, d_hi)
    }
}

/// 1-Lipschitz SDF for the proximal circumferential retention brim lip
/// (male liner lip when `clearance_offset_mm == 0`, female socket undercut when
/// `clearance_offset_mm == spec.axial_clearance_mm`).
#[derive(Debug, Clone)]
pub struct RetentionBrimField<S> {
    limb_sdf: S,
    spec: RetentionBrimSpec,
    liner_thickness_mm: f64,
    brim_z_mm: f64,
    half_flat_mm: f64,
    clearance_offset_mm: f64,
}

impl<S> RetentionBrimField<S> {
    /// Builds a validated proximal retention brim SDF.
    pub fn new(
        limb_sdf: S,
        spec: RetentionBrimSpec,
        liner_thickness_mm: f64,
        brim_z_mm: f64,
        clearance_offset_mm: f64,
    ) -> OpResult<Self> {
        spec.validate()?;
        if !liner_thickness_mm.is_finite() || liner_thickness_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "liner_thickness_mm",
                "liner thickness must be finite and > 0 mm",
            ));
        }
        if !brim_z_mm.is_finite() {
            return Err(OpError::invalid_parameter(
                "brim_z_mm",
                "brim_z_mm must be finite",
            ));
        }
        if !clearance_offset_mm.is_finite() || clearance_offset_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "clearance_offset_mm",
                "brim clearance_offset_mm must be finite and >= 0 mm",
            ));
        }
        let half_flat_mm = (0.5 * spec.lip_height_mm - spec.lip_protrusion_mm).max(0.0);
        Ok(Self {
            limb_sdf,
            spec,
            liner_thickness_mm,
            brim_z_mm,
            half_flat_mm,
            clearance_offset_mm,
        })
    }

    pub fn limb_sdf(&self) -> &S {
        &self.limb_sdf
    }

    pub const fn spec(&self) -> &RetentionBrimSpec {
        &self.spec
    }

    pub const fn brim_z_mm(&self) -> f64 {
        self.brim_z_mm
    }

    /// Evaluates the retention brim SDF using precomputed `limb_d = limb_sdf.eval(p)`.
    #[inline]
    pub fn eval_with_d(&self, p: Point3<f64>, limb_d: f64) -> f64 {
        let dz_ramp = ((p.z - self.brim_z_mm).abs() - self.half_flat_mm).max(0.0);
        let rad_target = self.liner_thickness_mm + self.spec.lip_protrusion_mm;
        0.5 * ((limb_d - rad_target) + dz_ramp) - self.clearance_offset_mm
    }

    /// Evaluates conservative brim bounds using precomputed `(d_lo, d_hi)` of `limb_sdf`.
    #[inline]
    pub fn eval_interval_with_d(
        &self,
        min: Point3<f64>,
        max: Point3<f64>,
        d_lo: f64,
        d_hi: f64,
    ) -> (f64, f64) {
        let a = min.z - self.brim_z_mm;
        let b = max.z - self.brim_z_mm;
        let abs_lo = if a <= 0.0 && b >= 0.0 {
            0.0
        } else {
            a.abs().min(b.abs())
        };
        let abs_hi = a.abs().max(b.abs());
        let dz_lo = (abs_lo - self.half_flat_mm).max(0.0);
        let dz_hi = (abs_hi - self.half_flat_mm).max(0.0);
        let rad_target = self.liner_thickness_mm + self.spec.lip_protrusion_mm;
        (
            0.5 * ((d_lo - rad_target) + dz_lo) - self.clearance_offset_mm,
            0.5 * ((d_hi - rad_target) + dz_hi) - self.clearance_offset_mm,
        )
    }
}

impl<S: ScalarField> ScalarField for RetentionBrimField<S> {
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

impl<S: IntervalField> IntervalField for RetentionBrimField<S> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (d_lo, d_hi) = self.limb_sdf.eval_interval(min, max);
        if !d_lo.is_finite() || !d_hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        self.eval_interval_with_d(min, max, d_lo, d_hi)
    }
}

/// Smoothly filleted 1-Lipschitz boundary SDF representing either the **liner outer envelope**
/// (with male keyway + retention lip) or the **rigid socket inner cavity** (offset outward by
/// nominal, keyway, and retention-brim clearances).
#[derive(Debug, Clone)]
pub struct MatedEnvelope<S> {
    limb_sdf: S,
    base_offset_mm: f64,
    keyway: DistalKeywayField<()>,
    brim: RetentionBrimField<()>,
    keyway_fillet_mm: f64,
    brim_fillet_mm: f64,
}

impl<S> MatedEnvelope<S> {
    /// Builds the mated **liner outer boundary** (`<= 0` inside liner outer surface).
    pub fn liner_outer(limb_sdf: S, config: &MatingFeatureConfig) -> OpResult<Self> {
        Self::build(limb_sdf, config, 0.0, 0.0, 0.0)
    }

    /// Builds the mated **rigid socket inner cavity** (`<= 0` inside socket air cavity).
    pub fn socket_inner(limb_sdf: S, config: &MatingFeatureConfig) -> OpResult<Self> {
        Self::build(
            limb_sdf,
            config,
            config.interface.nominal_radial_clearance_mm,
            config.interface.keyway.radial_clearance_mm,
            config.interface.retention_brim.axial_clearance_mm,
        )
    }

    fn build(
        limb_sdf: S,
        config: &MatingFeatureConfig,
        nominal_clear: f64,
        keyway_clear: f64,
        brim_clear: f64,
    ) -> OpResult<Self> {
        config.validate()?;
        let (z_base, _) = config.keyway_z_range();
        let keyway = DistalKeywayField::new(
            (),
            config.interface.keyway,
            config.liner_thickness_mm,
            [config.distal_apex.x, config.distal_apex.y],
            z_base,
            config.keyway_min_radial_mm,
            keyway_clear,
        )?;
        let brim = RetentionBrimField::new(
            (),
            config.interface.retention_brim,
            config.liner_thickness_mm,
            config.brim_z_mm,
            brim_clear,
        )?;
        Ok(Self {
            limb_sdf,
            base_offset_mm: config.liner_thickness_mm + nominal_clear,
            keyway,
            brim,
            keyway_fillet_mm: config.keyway_fillet_mm,
            brim_fillet_mm: config.interface.retention_brim.fillet_radius_mm,
        })
    }

    pub fn limb_sdf(&self) -> &S {
        &self.limb_sdf
    }

    pub const fn base_offset_mm(&self) -> f64 {
        self.base_offset_mm
    }

    #[inline]
    pub fn eval_keyway_with_d(&self, p: Point3<f64>, limb_d: f64) -> f64 {
        self.keyway.eval_with_d(p, limb_d)
    }

    #[inline]
    pub fn eval_brim_with_d(&self, p: Point3<f64>, limb_d: f64) -> f64 {
        self.brim.eval_with_d(p, limb_d)
    }

    /// Evaluates the mated envelope using precomputed `limb_d = limb_sdf.eval(p)` and an
    /// explicit base outer wall SDF `base_sdf` (allowing comfort-brim outward flare offsets).
    #[inline]
    pub fn eval_with_base_and_d(&self, p: Point3<f64>, limb_d: f64, base_sdf: f64) -> f64 {
        let kw = self.keyway.eval_with_d(p, limb_d);
        let br = self.brim.eval_with_d(p, limb_d);
        let with_kw = smooth_min(base_sdf, kw, self.keyway_fillet_mm);
        smooth_min(with_kw, br, self.brim_fillet_mm)
    }

    /// Evaluates the mated envelope using precomputed `limb_d = limb_sdf.eval(p)`.
    #[inline]
    pub fn eval_with_d(&self, p: Point3<f64>, limb_d: f64) -> f64 {
        self.eval_with_base_and_d(p, limb_d, limb_d - self.base_offset_mm)
    }

    /// Evaluates conservative envelope bounds using precomputed `(d_lo, d_hi)` of `limb_sdf`
    /// and `(base_lo, base_hi)` of the base outer wall SDF.
    #[inline]
    pub fn eval_interval_with_base_and_d(
        &self,
        min: Point3<f64>,
        max: Point3<f64>,
        d_lo: f64,
        d_hi: f64,
        base_lo: f64,
        base_hi: f64,
    ) -> (f64, f64) {
        let (kw_lo, kw_hi) = self.keyway.eval_interval_with_d(min, max, d_lo, d_hi);
        let (br_lo, br_hi) = self.brim.eval_interval_with_d(min, max, d_lo, d_hi);
        let with_kw_lo = smooth_min(base_lo, kw_lo, self.keyway_fillet_mm);
        let with_kw_hi = smooth_min(base_hi, kw_hi, self.keyway_fillet_mm);
        (
            smooth_min(with_kw_lo, br_lo, self.brim_fillet_mm),
            smooth_min(with_kw_hi, br_hi, self.brim_fillet_mm),
        )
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
        self.eval_interval_with_base_and_d(
            min,
            max,
            d_lo,
            d_hi,
            d_lo - self.base_offset_mm,
            d_hi - self.base_offset_mm,
        )
    }
}

impl<S: ScalarField> ScalarField for MatedEnvelope<S> {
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

impl<S: IntervalField> IntervalField for MatedEnvelope<S> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (d_lo, d_hi) = self.limb_sdf.eval_interval(min, max);
        if !d_lo.is_finite() || !d_hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        self.eval_interval_with_d(min, max, d_lo, d_hi)
    }
}

/// Complete washable TPU liner coupled with male distal anti-rotation keyway lugs,
/// male proximal retention brim lip, and optional multi-posture proximal comfort brim flare.
///
/// Guarantees `MatedLinerField(p) >= MatedEnvelope::liner_outer(p)` everywhere below the comfort
/// brim flare floor so radial/axial clearance against the female [`RigidSocketField`](crate::socket::RigidSocketField)
/// is preserved.
#[derive(Debug, Clone)]
pub struct MatedLinerField<S, L> {
    liner: HygieneSkinLiner<S, L>,
    outer_envelope: MatedEnvelope<()>,
    config: MatingFeatureConfig,
    comfort_brim: Option<ComfortBrimEnvelope<()>>,
    shim_detents: Vec<ShimDetentField>,
}

impl<S: IntervalField, L: IntervalField> MatedLinerField<S, L> {
    /// Wraps a [`HygieneSkinLiner`] with male distal keyway and proximal retention brim features.
    pub fn new(liner: HygieneSkinLiner<S, L>, config: MatingFeatureConfig) -> OpResult<Self> {
        config.validate()?;
        if (liner.config().liner_thickness_mm - config.liner_thickness_mm).abs() > 1e-6 {
            return Err(OpError::invalid_parameter(
                "liner_thickness_mm",
                format!(
                    "HygieneSkinLiner thickness ({}) does not match MatingFeatureConfig ({})",
                    liner.config().liner_thickness_mm,
                    config.liner_thickness_mm
                ),
            ));
        }
        let outer_envelope = MatedEnvelope::liner_outer((), &config)?;
        Ok(Self {
            liner,
            outer_envelope,
            config,
            comfort_brim: None,
            shim_detents: Vec::new(),
        })
    }

    /// Wraps a [`HygieneSkinLiner`] with mating features and a self-supporting `<= 42 deg`
    /// proximal comfort brim envelope above [`RetentionBrimField`].
    pub fn new_with_comfort_brim(
        liner: HygieneSkinLiner<S, L>,
        config: MatingFeatureConfig,
        brim: BrimDistanceField,
    ) -> OpResult<Self> {
        Self::new(liner, config)?.with_comfort_brim(brim)
    }

    /// Attaches a proximal comfort brim [`BrimDistanceField`] (`<= 42 deg` outward flare and
    /// rounded proximal edge) above [`RetentionBrimField`], validating `brim_z_mm <= z_trim_min - 8.0 mm`.
    pub fn with_comfort_brim(mut self, brim: BrimDistanceField) -> OpResult<Self> {
        brim.trimline().validate()?;
        brim.spec().validate()?;
        let z_trim_min = brim.trimline().global_min_z_mm;
        if self.config.brim_z_mm > z_trim_min - MIN_RETENTION_BRIM_OFFSET_MM + 1e-9 {
            return Err(OpError::invalid_parameter(
                "brim_z_mm",
                format!(
                    "retention brim_z_mm ({:.2} mm) must sit <= z_trim_min - {MIN_RETENTION_BRIM_OFFSET_MM:.1} mm ({:.2} mm) below the proximal comfort brim",
                    self.config.brim_z_mm,
                    z_trim_min - MIN_RETENTION_BRIM_OFFSET_MM
                ),
            ));
        }
        if let Some(slab) = self.liner.z_slab() {
            if slab.z_max_mm() < z_trim_min - 1e-9 {
                return Err(OpError::invalid_parameter(
                    "z_bounds_mm",
                    format!(
                        "HygieneSkinLiner z_max_mm ({:.2} mm) is below proximal trimline minimum ({z_trim_min:.2} mm)",
                        slab.z_max_mm()
                    ),
                ));
            }
        }
        let (_, retention_top_z) = self.config.brim_z_range();
        let envelope = ComfortBrimEnvelope::with_retention_brim_clearance(
            (),
            brim,
            self.config.liner_thickness_mm,
            retention_top_z,
        )?;
        self.comfort_brim = Some(envelope);
        Ok(self)
    }

    /// Convenience helper attaching a comfort brim from a [`TrimlineCurve`] and [`ComfortBrimSpec`].
    pub fn with_comfort_brim_spec(
        self,
        trimline: TrimlineCurve,
        spec: ComfortBrimSpec,
    ) -> OpResult<Self> {
        let brim = BrimDistanceField::new(trimline, spec)?;
        self.with_comfort_brim(brim)
    }

    pub fn hygiene_liner(&self) -> &HygieneSkinLiner<S, L> {
        &self.liner
    }

    pub const fn mating_config(&self) -> &MatingFeatureConfig {
        &self.config
    }

    /// Returns the attached [`ComfortBrimEnvelope`], if configured.
    pub const fn comfort_brim(&self) -> Option<&ComfortBrimEnvelope<()>> {
        self.comfort_brim.as_ref()
    }

    /// Subtracts a [`ShimDetentField`] (matching `+key_clearance_mm` alignment pockets) from the
    /// outer liner wall so snap-in [`VolumeShimField`](crate::shims::VolumeShimField) kits mate cleanly.
    pub fn with_shim_detent(mut self, detent: ShimDetentField) -> OpResult<Self> {
        detent.validate()?;
        let max_depth = detent.max_pocket_depth_mm();
        if max_depth >= self.config.liner_thickness_mm - 0.4 {
            return Err(OpError::invalid_parameter(
                "shim_detent",
                format!(
                    "shim detent pocket depth ({max_depth:.2} mm) leaves < 0.4 mm remaining wall on {:.2} mm liner",
                    self.config.liner_thickness_mm
                ),
            ));
        }
        self.shim_detents.push(detent);
        Ok(self)
    }

    /// Attaches multiple [`ShimDetentField`] pockets to the outer liner wall.
    pub fn with_shim_detents(
        mut self,
        detents: impl IntoIterator<Item = ShimDetentField>,
    ) -> OpResult<Self> {
        for detent in detents {
            self = self.with_shim_detent(detent)?;
        }
        Ok(self)
    }

    /// Returns all attached [`ShimDetentField`] pockets.
    pub fn shim_detents(&self) -> &[ShimDetentField] {
        &self.shim_detents
    }

    /// Evaluates the mated liner at `p` with finite validation.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in MatedLinerField::try_eval: {p:?}"
            )));
        }
        let v = self.eval(p);
        if !v.is_finite() {
            return Err(OpError::SdfError(format!(
                "MatedLinerField evaluation produced non-finite value {v} at {p:?}"
            )));
        }
        Ok(v)
    }

    #[inline]
    fn quick_clip_bound(&self, p: Point3<f64>, limb_d: f64) -> f64 {
        let mut bound = match &self.comfort_brim {
            Some(cb) => {
                let delta_out = cb.delta_out_at_p(p);
                let base_sdf = limb_d - (self.config.liner_thickness_mm + delta_out);
                let outer_sdf = self.outer_envelope.eval_with_base_and_d(p, limb_d, base_sdf);
                cb.eval_with_outer_and_d(p, limb_d, outer_sdf)
            }
            None => (-limb_d).max(self.outer_envelope.eval_with_d(p, limb_d)),
        };
        if let Some(slab) = self.liner.z_slab() {
            bound = bound.max(slab.eval(p));
        }
        for port in &self.liner.config().drainage_ports {
            bound = bound.max(-port.eval(p));
        }
        for detent in &self.shim_detents {
            bound = bound.max(-detent.eval(p));
        }
        bound
    }

    #[inline]
    fn eval_mating_solid_with_d(&self, p: Point3<f64>, limb_d: f64) -> f64 {
        let anchor_start = self.config.liner_thickness_mm - self.config.anchor_depth_mm;
        let kw = self.outer_envelope.eval_keyway_with_d(p, limb_d);
        let br = self.outer_envelope.eval_brim_with_d(p, limb_d);
        (anchor_start - limb_d).max(kw.min(br))
    }
}

impl<S: IntervalField, L: IntervalField> ScalarField for MatedLinerField<S, L> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        let d = self.liner.limb_sdf().eval(p);
        if !d.is_finite() {
            return f64::NAN;
        }
        let clip = self.quick_clip_bound(p, d);
        if clip > 0.0 || !clip.is_finite() {
            return clip;
        }
        let ms = self.eval_mating_solid_with_d(p, d);
        if ms <= clip {
            return clip;
        }
        let lat = self.liner.lattice().eval(p);
        if !lat.is_finite() {
            return f64::NAN;
        }
        let delta_out = self
            .comfort_brim
            .as_ref()
            .map_or(0.0, |cb| cb.delta_out_at_p(p));
        let core = self
            .liner
            .eval_core_with_limb_lattice_and_flare(p, d, lat, delta_out);
        clip.max(smooth_min(core, ms, MATING_CORE_BLEND_MM))
    }

    fn eval_slice_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) {
        out.clear();
        out.resize(points.len(), 0.0);

        let mut active_indices = Vec::new();
        let mut active_points = Vec::new();
        let mut active_d = Vec::new();
        let mut active_clip = Vec::new();
        let mut active_ms = Vec::new();
        let mut active_delta_out = Vec::new();

        for (i, &p) in points.iter().enumerate() {
            let d = self.liner.limb_sdf().eval(p);
            if !d.is_finite() {
                out[i] = f64::NAN;
                continue;
            }
            let clip = self.quick_clip_bound(p, d);
            if clip > 0.0 || !clip.is_finite() {
                out[i] = clip;
                continue;
            }
            let ms = self.eval_mating_solid_with_d(p, d);
            if ms <= clip {
                out[i] = clip;
                continue;
            }
            let delta_out = self
                .comfort_brim
                .as_ref()
                .map_or(0.0, |cb| cb.delta_out_at_p(p));
            active_indices.push(i);
            active_points.push(p);
            active_d.push(d);
            active_clip.push(clip);
            active_ms.push(ms);
            active_delta_out.push(delta_out);
        }

        if !active_points.is_empty() {
            let mut lat_vals = Vec::with_capacity(active_points.len());
            self.liner
                .lattice()
                .eval_slice_into(&active_points, &mut lat_vals);
            for ((((idx, d), (clip, ms)), delta_out), lat) in active_indices
                .into_iter()
                .zip(active_d)
                .zip(active_clip.into_iter().zip(active_ms))
                .zip(active_delta_out)
                .zip(lat_vals)
            {
                if !lat.is_finite() {
                    out[idx] = f64::NAN;
                } else {
                    let core = self.liner.eval_core_with_limb_lattice_and_flare(
                        points[idx],
                        d,
                        lat,
                        delta_out,
                    );
                    out[idx] = clip.max(smooth_min(core, ms, MATING_CORE_BLEND_MM));
                }
            }
        }
    }
}

impl<S: IntervalField, L: IntervalField> IntervalField for MatedLinerField<S, L> {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (mut z_lo, mut z_hi) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        if let Some(slab) = self.liner.z_slab() {
            (z_lo, z_hi) = slab.eval_interval(min, max);
            if !z_lo.is_finite() || !z_hi.is_finite() {
                return (f64::NAN, f64::NAN);
            }
        }

        let (d_lo, d_hi) = self.liner.limb_sdf().eval_interval(min, max);
        if !d_lo.is_finite() || !d_hi.is_finite() || d_lo > d_hi {
            return (f64::NAN, f64::NAN);
        }

        let (do_lo, do_hi, mut clip_lo, mut clip_hi) = match &self.comfort_brim {
            Some(cb) => {
                let (do_lo, do_hi) = cb.delta_out_interval(min, max);
                if !do_lo.is_finite() || !do_hi.is_finite() {
                    return (f64::NAN, f64::NAN);
                }
                let base_lo = d_lo - (self.config.liner_thickness_mm + do_hi);
                let base_hi = d_hi - (self.config.liner_thickness_mm + do_lo);
                let (out_lo, out_hi) = self
                    .outer_envelope
                    .eval_interval_with_base_and_d(min, max, d_lo, d_hi, base_lo, base_hi);
                let (env_lo, env_hi) =
                    cb.eval_interval_with_outer_and_d(min, max, d_lo, d_hi, out_lo, out_hi);
                if !env_lo.is_finite() || !env_hi.is_finite() {
                    return (f64::NAN, f64::NAN);
                }
                (do_lo, do_hi, env_lo.max(z_lo), env_hi.max(z_hi))
            }
            None => {
                let (out_lo, out_hi) = self.outer_envelope.eval_interval_with_d(min, max, d_lo, d_hi);
                (0.0, 0.0, (-d_hi).max(out_lo).max(z_lo), (-d_lo).max(out_hi).max(z_hi))
            }
        };

        for port in &self.liner.config().drainage_ports {
            let (p_lo, p_hi) = port.eval_interval(min, max);
            if !p_lo.is_finite() || !p_hi.is_finite() {
                return (f64::NAN, f64::NAN);
            }
            clip_lo = clip_lo.max(-p_hi);
            clip_hi = clip_hi.max(-p_lo);
        }
        for detent in &self.shim_detents {
            let (d_lo, d_hi) = detent.eval_interval(min, max);
            if !d_lo.is_finite() || !d_hi.is_finite() {
                return (f64::NAN, f64::NAN);
            }
            clip_lo = clip_lo.max(-d_hi);
            clip_hi = clip_hi.max(-d_lo);
        }
        if clip_lo > 0.0 {
            return (clip_lo, clip_hi);
        }

        let (kw_lo, kw_hi) = self
            .outer_envelope
            .keyway
            .eval_interval_with_d(min, max, d_lo, d_hi);
        let (br_lo, br_hi) = self
            .outer_envelope
            .brim
            .eval_interval_with_d(min, max, d_lo, d_hi);
        let anchor_start = self.config.liner_thickness_mm - self.config.anchor_depth_mm;
        let ms_lo = (anchor_start - d_hi).max(kw_lo.min(br_lo));
        let ms_hi = (anchor_start - d_lo).max(kw_hi.min(br_hi));

        // If mating solid completely dominates the box inside the envelope, skip lattice eval.
        if ms_hi <= clip_lo {
            return (clip_lo, clip_hi);
        }

        let (core_lo, core_hi) = self
            .liner
            .eval_core_interval_with_d_and_flare(min, max, d_lo, d_hi, do_lo, do_hi);
        if !core_lo.is_finite() || !core_hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let comb_lo = smooth_min(core_lo, ms_lo, MATING_CORE_BLEND_MM);
        let comb_hi = smooth_min(core_hi, ms_hi, MATING_CORE_BLEND_MM);
        (clip_lo.max(comb_lo), clip_hi.max(comb_hi))
    }
}

impl<S: IntervalField, L: BatchIntervalField> BatchIntervalField for MatedLinerField<S, L> {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        out.clear();
        out.resize(points.len(), 0.0);

        let mut active_indices = Vec::new();
        let mut active_points = Vec::new();
        let mut active_d = Vec::new();
        let mut active_clip = Vec::new();
        let mut active_ms = Vec::new();
        let mut active_delta_out = Vec::new();

        for (i, &p) in points.iter().enumerate() {
            let d = self.liner.limb_sdf().eval(p);
            if !d.is_finite() {
                return Err(OpError::SdfError(format!(
                    "non-finite limb SDF in MatedLinerField at {p:?}"
                )));
            }
            let clip = self.quick_clip_bound(p, d);
            if !clip.is_finite() {
                return Err(OpError::SdfError(format!(
                    "non-finite clip bound in MatedLinerField at {p:?}"
                )));
            }
            if clip > 0.0 {
                out[i] = clip;
                continue;
            }
            let ms = self.eval_mating_solid_with_d(p, d);
            if ms <= clip {
                out[i] = clip;
                continue;
            }
            let delta_out = self
                .comfort_brim
                .as_ref()
                .map_or(0.0, |cb| cb.delta_out_at_p(p));
            active_indices.push(i);
            active_points.push(p);
            active_d.push(d);
            active_clip.push(clip);
            active_ms.push(ms);
            active_delta_out.push(delta_out);
        }

        if !active_points.is_empty() {
            let mut lat_vals = Vec::with_capacity(active_points.len());
            self.liner
                .lattice()
                .eval_batch_into(&active_points, &mut lat_vals)?;
            for ((((idx, d), (clip, ms)), delta_out), lat) in active_indices
                .into_iter()
                .zip(active_d)
                .zip(active_clip.into_iter().zip(active_ms))
                .zip(active_delta_out)
                .zip(lat_vals)
            {
                let core = self
                    .liner
                    .eval_core_with_limb_lattice_and_flare(points[idx], d, lat, delta_out);
                out[idx] = clip.max(smooth_min(core, ms, MATING_CORE_BLEND_MM));
            }
        }
        Ok(())
    }
}

/// Summary report verifying positive clearance between a meshed TPU liner and socket inner surface.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClearanceReport {
    pub vertex_count: usize,
    pub min_overall_clearance_mm: f64,
    pub min_body_clearance_mm: f64,
    pub min_keyway_clearance_mm: f64,
    pub min_brim_clearance_mm: f64,
    pub keyway_vertices_checked: usize,
    pub brim_vertices_checked: usize,
}

/// Verifies that every vertex of `liner_mesh` maintains `>= min_required_mm` clearance against
/// the 1-Lipschitz `socket_inner` cavity SDF (`socket_inner <= 0` inside cavity), tracking the
/// nominal body, distal keyway, and proximal retention brim zones separately.
pub fn verify_liner_socket_clearance<F: ScalarField + ?Sized>(
    liner_mesh: &TriMesh,
    socket_inner: &F,
    config: &MatingFeatureConfig,
    min_required_mm: f64,
) -> OpResult<ClearanceReport> {
    liner_mesh.validate()?;
    config.validate()?;
    if !min_required_mm.is_finite() || min_required_mm <= 0.0 {
        return Err(OpError::invalid_parameter(
            "min_required_mm",
            "minimum required clearance must be finite and > 0 mm",
        ));
    }

    let (kw_z0, kw_z1) = config.keyway_z_range();
    let (br_z0, br_z1) = config.brim_z_range();

    let mut min_overall = f64::INFINITY;
    let mut min_body = f64::INFINITY;
    let mut min_keyway = f64::INFINITY;
    let mut min_brim = f64::INFINITY;
    let mut keyway_count = 0usize;
    let mut brim_count = 0usize;

    for (vi, v) in liner_mesh.vertices.iter().enumerate() {
        let p = v.to_point3();
        let s_val = socket_inner.eval(p);
        if !s_val.is_finite() {
            return Err(OpError::SdfError(format!(
                "non-finite socket_inner SDF at liner vertex {vi} ({p:?})"
            )));
        }
        let clearance = -s_val;
        min_overall = min_overall.min(clearance);

        if p.z >= kw_z0 - 2.0 && p.z <= kw_z1 + 2.0 {
            min_keyway = min_keyway.min(clearance);
            keyway_count += 1;
        } else if p.z >= br_z0 - 1.0 && p.z <= br_z1 + 1.0 {
            min_brim = min_brim.min(clearance);
            brim_count += 1;
        } else {
            min_body = min_body.min(clearance);
        }

        if clearance < min_required_mm {
            return Err(OpError::InvalidGeometry(format!(
                "liner-socket clearance violation at vertex {vi} ({p:?}): clearance {clearance:.4} mm < required {min_required_mm:.4} mm"
            )));
        }
    }

    Ok(ClearanceReport {
        vertex_count: liner_mesh.vertices.len(),
        min_overall_clearance_mm: min_overall,
        min_body_clearance_mm: min_body,
        min_keyway_clearance_mm: min_keyway,
        min_brim_clearance_mm: min_brim,
        keyway_vertices_checked: keyway_count,
        brim_vertices_checked: brim_count,
    })
}

#[cfg(test)]
mod tests {
    use op_core::{ConstantField, DeterministicRng, KeywaySpec, LinerSocketInterface, RetentionBrimSpec};
    use op_rectify::{build_coupled_liner_socket_sdfs, generate_transtibial_limb, MeshSdf};

    use super::*;
    use crate::blend::{BlendLatticeSpec, BlendedLatticeField, ConstantWeights};
    use crate::bridge::{AxialZSlab, IntervalIntersection};
    use crate::heuristic_field::{ClinicalHeuristicField, ClinicalLandmarks};
    use crate::hygiene_skin::{verify_open_drainage, DrainagePort, HygieneSkinConfig, HygieneSkinLiner};
    use crate::mesher::{mesh_field, MesherConfig, MesherJob, MesherStep};
    use crate::socket::{
        generate_gyroid_aligned_vents, PyramidMountSpec, RigidSocketConfig, RigidSocketField,
        VentilationConfig,
    };
    use crate::unit_cells::TopologyKind;

    fn assert_interval_sound<F: IntervalField>(
        field: &F,
        bmin: Point3<f64>,
        bmax: Point3<f64>,
        seed: u64,
    ) {
        let mut rng = DeterministicRng::new(seed);
        for _ in 0..60 {
            let x0 = rng.range_f64(bmin.x, bmax.x - 1.0);
            let y0 = rng.range_f64(bmin.y, bmax.y - 1.0);
            let z0 = rng.range_f64(bmin.z, bmax.z - 1.0);
            let min = Point3::new(x0, y0, z0);
            let max = Point3::new(
                x0 + rng.range_f64(0.5, 10.0),
                y0 + rng.range_f64(0.5, 10.0),
                z0 + rng.range_f64(0.5, 10.0),
            );
            let (lo, hi) = field.eval_interval(min, max);
            assert!(
                lo.is_finite() && hi.is_finite() && lo <= hi,
                "invalid interval ({lo}, {hi}) on [{min:?}, {max:?}]"
            );
            for _ in 0..10 {
                let p = Point3::new(
                    rng.range_f64(min.x, max.x),
                    rng.range_f64(min.y, max.y),
                    rng.range_f64(min.z, max.z),
                );
                let v = field.eval(p);
                assert!(v.is_finite(), "non-finite eval at {p:?}");
                assert!(
                    v >= lo - 1e-9 && v <= hi + 1e-9,
                    "interval [{lo}, {hi}] failed to bound {v} at {p:?}"
                );
            }
        }
    }

    #[test]
    fn mating_parameter_validation_and_interval_soundness() {
        let tt = generate_transtibial_limb(160.0, 52.0, 34.0, 35.0, false, false, 24, 32, 17)
            .expect("TT limb");
        let iface = LinerSocketInterface::default();
        let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 6.0, &iface).expect("coupled SDFs");
        let distal_apex = tt.landmark_coords["distal_end"].to_point3();
        let limb_grid = coupled.sample_limb_grid(12.0, 5.0).expect("limb SdfGrid");

        // Reject sub-0.25 mm keyway/brim clearances.
        let mut bad_iface = iface;
        bad_iface.keyway.radial_clearance_mm = 0.15;
        assert!(matches!(
            MatingFeatureConfig::for_limb_bounds(bad_iface, 6.0, distal_apex, 15.0),
            Err(OpError::InvalidParameter { .. })
        ));

        let mut bad_brim = iface;
        bad_brim.retention_brim.axial_clearance_mm = 0.10;
        assert!(matches!(
            MatingFeatureConfig::for_limb_bounds(bad_brim, 6.0, distal_apex, 15.0),
            Err(OpError::InvalidParameter { .. })
        ));

        let mating_cfg =
            MatingFeatureConfig::for_limb_bounds(iface, 6.0, distal_apex, 15.0).unwrap();

        // Reject rigid socket wall < 3.5 mm or excessive pyramid bore depth.
        assert!(matches!(
            RigidSocketConfig::new(mating_cfg.clone(), 15.0)
                .unwrap()
                .with_wall_thickness(2.5),
            Err(OpError::InvalidParameter { .. })
        ));
        let mut bad_mount = PyramidMountSpec::default();
        bad_mount.bore_depth_mm = 11.0; // leaves only 1.0 mm (< 3.5 mm) of 12.0 mm distal wall
        assert!(matches!(
            RigidSocketConfig::new(mating_cfg.clone(), 15.0)
                .unwrap()
                .with_pyramid_mount(bad_mount),
            Err(OpError::InvalidParameter { .. })
        ));

        // Build MatedLinerField and RigidSocketField and verify conservative interval soundness.
        let skin_cfg = HygieneSkinConfig::membrane_with_distal_ports(distal_apex, 6.0)
            .unwrap()
            .with_z_bounds(distal_apex.z - 12.0, 15.0)
            .unwrap();
        let landmarks = ClinicalLandmarks::from_map(&tt.landmark_coords).unwrap();
        let heuristic = ClinicalHeuristicField::from_landmarks(landmarks).unwrap();
        let lattice = heuristic.build_blended_lattice().unwrap();
        let hygiene_liner = HygieneSkinLiner::new(limb_grid.clone(), lattice, skin_cfg).unwrap();
        let mated_liner = MatedLinerField::new(hygiene_liner, mating_cfg.clone()).unwrap();

        let vents = generate_gyroid_aligned_vents(
            &MatedEnvelope::socket_inner(limb_grid.clone(), &mating_cfg).unwrap(),
            heuristic.weights_field(),
            4.0,
            &mating_cfg,
            &VentilationConfig::default(),
            15.0,
        )
        .unwrap();
        assert!(!vents.is_empty(), "expected Gyroid-aligned passive vents");

        let socket_cfg = RigidSocketConfig::new(mating_cfg.clone(), 15.0)
            .unwrap()
            .with_vent_ports(vents)
            .unwrap();
        let socket_field = RigidSocketField::new(limb_grid.clone(), socket_cfg).unwrap();

        let (bmin, bmax) = coupled.limb_sdf.bounds();
        let check_min = Point3::new(bmin.x - 10.0, bmin.y - 10.0, distal_apex.z - 22.0);
        let check_max = Point3::new(bmax.x + 10.0, bmax.y + 10.0, 20.0);

        assert_interval_sound(
            mated_liner.hygiene_liner().limb_sdf(),
            check_min,
            check_max,
            0x0801,
        );
        assert_interval_sound(
            &MatedEnvelope::liner_outer(limb_grid.clone(), &mating_cfg).unwrap(),
            check_min,
            check_max,
            0x0802,
        );
        assert_interval_sound(&mated_liner, check_min, check_max, 0x0803);
        assert_interval_sound(&socket_field, check_min, check_max, 0x0804);
    }

    #[test]
    fn mating_full_liner_and_rigid_socket_clearance_and_watertightness() {
        let tt = generate_transtibial_limb(160.0, 52.0, 34.0, 35.0, false, false, 24, 32, 42)
            .expect("TT limb");
        let iface = LinerSocketInterface {
            nominal_radial_clearance_mm: 0.50,
            keyway: KeywaySpec {
                width_mm: 8.5,
                depth_mm: 2.5,
                length_mm: 18.0,
                radial_clearance_mm: 0.40,
                azimuth_deg: 0.0,
                count: 2,
            },
            retention_brim: RetentionBrimSpec {
                lip_height_mm: 6.0,
                lip_protrusion_mm: 1.8,
                axial_clearance_mm: 0.40,
                fillet_radius_mm: 2.0,
            },
        };
        let liner_thickness = 6.0;
        let proximal_trim_z = 15.0;
        let coupled =
            build_coupled_liner_socket_sdfs(&tt.mesh, liner_thickness, &iface).expect("coupled");
        let distal_apex = tt.landmark_coords["distal_end"].to_point3();
        let limb_grid = coupled.sample_limb_grid(14.0, 2.5).expect("limb SdfGrid");

        let mating_cfg = MatingFeatureConfig::for_limb_bounds(
            iface,
            liner_thickness,
            distal_apex,
            proximal_trim_z,
        )
        .unwrap();

        let landmarks = ClinicalLandmarks::from_map(&tt.landmark_coords).unwrap();
        let heuristic = ClinicalHeuristicField::from_landmarks(landmarks).unwrap();
        let skin_cfg = HygieneSkinConfig::membrane_with_distal_ports(distal_apex, liner_thickness)
            .unwrap()
            .with_z_bounds(distal_apex.z - 12.0, proximal_trim_z)
            .unwrap();
        let lattice = BlendedLatticeField::new(
            BlendLatticeSpec::default(),
            ConstantWeights::pure(TopologyKind::Gyroid),
            ConstantField::new(0.32).unwrap(),
        )
        .unwrap();
        let hygiene_liner = HygieneSkinLiner::new(limb_grid.clone(), lattice, skin_cfg).unwrap();
        let mated_liner = MatedLinerField::new(hygiene_liner, mating_cfg.clone()).unwrap();

        let socket_inner = MatedEnvelope::socket_inner(limb_grid.clone(), &mating_cfg).unwrap();
        let vents = generate_gyroid_aligned_vents(
            &socket_inner,
            heuristic.weights_field(),
            4.2,
            &mating_cfg,
            &VentilationConfig::default(),
            proximal_trim_z,
        )
        .unwrap();
        assert!(!vents.is_empty(), "must place Gyroid-aligned passive vents");

        let socket_cfg = RigidSocketConfig::new(mating_cfg.clone(), proximal_trim_z)
            .unwrap()
            .with_wall_thickness(4.2)
            .unwrap()
            .with_vent_ports(vents.clone())
            .unwrap();
        let socket_field = RigidSocketField::new(limb_grid.clone(), socket_cfg.clone()).unwrap();

        // Verify passive vents pierce cleanly through socket wall and sit in Gyroid zones.
        for port in &vents {
            let mid = Point3::from(0.5 * (port.start_mm.coords + port.end_mm.coords));
            assert!(
                heuristic.eval_weights(mid)[0] >= VentilationConfig::default().min_gyroid_weight - 0.08,
                "vent port not aligned with Gyroid zone"
            );
            assert!(
                socket_field.eval(port.start_mm) > 0.0 && socket_field.eval(mid) > 0.0,
                "vent port bore must be open void end-to-end"
            );
        }

        // Verify ISO 4-hole European pyramid mount geometry (BCD = 50.8 mm, 4 open bores, >= 3.5 mm wall above).
        let z_bot = socket_field.z_mount_bottom_mm();
        for &[hx, hy] in socket_field.hole_centers_xy() {
            let bore_entry = Point3::new(hx, hy, z_bot + 2.0);
            let bore_roof_solid =
                Point3::new(hx, hy, z_bot + socket_cfg.pyramid_mount.bore_depth_mm + 2.0);
            assert!(
                socket_field.eval(bore_entry) > 0.0,
                "M6 pyramid bore entry must be open void"
            );
            assert!(
                socket_field.eval(bore_roof_solid) < 0.0,
                "solid structural wall must remain above M6 pyramid bore"
            );
        }

        // Mesh full mated liner and full rigid outer socket at 1.5 mm resolution.
        let (bmin, bmax) = coupled.limb_sdf.bounds();
        let full_min = Point3::new(bmin.x - 14.0, bmin.y - 14.0, z_bot - 2.0);
        let full_max = Point3::new(bmax.x + 14.0, bmax.y + 14.0, proximal_trim_z + 2.0);
        let mesh_cfg = MesherConfig::with_voxel_size(1.5).unwrap();

        let liner_mesh = mesh_field(&mated_liner, full_min, full_max, mesh_cfg).expect("liner mesh");
        liner_mesh.ensure_watertight_manifold().unwrap();
        assert!(liner_mesh.signed_volume() > 0.0);

        let socket_mesh =
            mesh_field(&socket_field, full_min, full_max, mesh_cfg).expect("socket mesh");
        socket_mesh.ensure_watertight_manifold().unwrap();
        assert!(socket_mesh.signed_volume() > 0.0);
        assert_eq!(
            socket_mesh.connected_components().len(),
            1,
            "rigid outer socket must be a single connected component"
        );

        // 1. Verify positive clearance across the full 1.5 mm assembly (allowing <= 0.10 mm MT edge sag)
        // and verify strict >= 0.25 mm clearance at 0.7 mm resolution across both keyway and brim zones.
        assert!(mating_cfg.min_clearance_mm() >= MatingFeatureConfig::MIN_CLEARANCE_MM);
        let report = verify_liner_socket_clearance(
            &liner_mesh,
            &socket_inner,
            &mating_cfg,
            MatingFeatureConfig::MIN_CLEARANCE_MM - 0.10,
        )
        .expect("full assembly SDF clearance check");
        assert!(report.keyway_vertices_checked > 0);
        assert!(report.brim_vertices_checked > 0);

        // 2. Direct TriMesh-to-TriMesh clearance verification via MeshSdf of the meshed rigid socket.
        let socket_mesh_sdf = MeshSdf::try_new(&socket_mesh).expect("socket MeshSdf");
        for (vi, v) in liner_mesh.vertices.iter().enumerate() {
            let d = socket_mesh_sdf.eval(v.to_point3());
            assert!(
                d >= 0.25 - 0.12,
                "meshed liner vertex {vi} ({v:?}) too close to or intersecting socket mesh: d={d:.4} mm"
            );
        }

        // 3. Strict >= 0.25 mm clearance verification on cropped proximal retention brim patch at 0.7 mm.
        let (br_z0, _br_z1) = mating_cfg.brim_z_range();
        let brim_liner_cfg = HygieneSkinConfig::membrane_with_distal_ports(distal_apex, liner_thickness)
            .unwrap()
            .with_z_bounds(br_z0 - 4.0, proximal_trim_z)
            .unwrap();
        let brim_hygiene = HygieneSkinLiner::new(
            limb_grid.clone(),
            mated_liner.hygiene_liner().lattice().clone(),
            brim_liner_cfg,
        )
        .unwrap();
        let brim_liner_field = MatedLinerField::new(brim_hygiene, mating_cfg.clone()).unwrap();
        let brim_min = Point3::new(bmin.x - 14.0, bmin.y - 14.0, br_z0 - 6.0);
        let brim_max = Point3::new(bmax.x + 14.0, bmax.y + 14.0, proximal_trim_z + 2.0);
        let brim_mesh = mesh_field(
            &brim_liner_field,
            brim_min,
            brim_max,
            MesherConfig::with_voxel_size(0.7).unwrap(),
        )
        .unwrap();
        brim_mesh.ensure_watertight_manifold().unwrap();
        let brim_report = verify_liner_socket_clearance(
            &brim_mesh,
            &socket_inner,
            &mating_cfg,
            MatingFeatureConfig::MIN_CLEARANCE_MM,
        )
        .expect("0.7 mm brim patch must have strict >= 0.25 mm clearance");
        assert!(brim_report.brim_vertices_checked > 0);
        assert!(brim_report.min_brim_clearance_mm >= MatingFeatureConfig::MIN_CLEARANCE_MM);
    }

    #[test]
    fn mating_high_res_keyway_brim_drainage_and_resumable_job() {
        let tt = generate_transtibial_limb(160.0, 52.0, 34.0, 35.0, false, false, 24, 32, 99)
            .expect("TT limb");
        let iface = LinerSocketInterface::default();
        let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 6.0, &iface).expect("coupled");
        let distal_apex = tt.landmark_coords["distal_end"].to_point3();
        let limb_grid = coupled.sample_limb_grid(14.0, 3.0).expect("limb grid");

        let mating_cfg =
            MatingFeatureConfig::for_limb_bounds(iface, 6.0, distal_apex, 15.0).unwrap();
        let landmarks = ClinicalLandmarks::from_map(&tt.landmark_coords).unwrap();
        let heuristic = ClinicalHeuristicField::from_landmarks(landmarks).unwrap();

        let (kw_z0, kw_z1) = mating_cfg.keyway_z_range();
        let skin_cfg = HygieneSkinConfig::membrane_with_distal_ports(distal_apex, 6.0)
            .unwrap()
            .with_z_bounds(distal_apex.z - 12.0, kw_z1 + 10.0)
            .unwrap();
        let lattice = BlendedLatticeField::new(
            BlendLatticeSpec::default(),
            ConstantWeights::pure(TopologyKind::Gyroid),
            heuristic.density_field().clone(),
        )
        .unwrap();
        let hygiene = HygieneSkinLiner::new(limb_grid.clone(), lattice, skin_cfg.clone()).unwrap();
        let mated_liner = MatedLinerField::new(hygiene, mating_cfg.clone()).unwrap();

        let socket_cfg = RigidSocketConfig::new(mating_cfg.clone(), 15.0).unwrap();
        let socket_field = RigidSocketField::new(limb_grid.clone(), socket_cfg).unwrap();

        // Distal keyway + pyramid mount patch at 1.0 mm resolution (padding Z past skin_cfg z_max).
        let (bmin, bmax) = coupled.limb_sdf.bounds();
        let dist_min = Point3::new(bmin.x - 14.0, bmin.y - 14.0, socket_field.z_mount_bottom_mm() - 1.0);
        let dist_max = Point3::new(bmax.x + 14.0, bmax.y + 14.0, kw_z1 + 12.0);
        let fine_cfg = MesherConfig::with_voxel_size(1.0).unwrap();

        let dist_liner = mesh_field(&mated_liner, dist_min, dist_max, fine_cfg).unwrap();
        dist_liner.ensure_watertight_manifold().unwrap();
        let dist_socket_cropped = IntervalIntersection::new(
            socket_field.clone(),
            AxialZSlab::new(socket_field.z_mount_bottom_mm(), kw_z1 + 10.0).unwrap(),
        );
        let dist_socket = mesh_field(&dist_socket_cropped, dist_min, dist_max, fine_cfg).unwrap();
        dist_socket.ensure_watertight_manifold().unwrap();
        assert_eq!(dist_socket.connected_components().len(), 1);

        // Verify distal keyway lug engages radially beyond nominal liner outer surface (6.0 mm)
        // while staying >= 0.25 mm clear of the meshed female socket slot.
        let dist_socket_sdf = MeshSdf::try_new(&dist_socket).unwrap();
        let mut max_keyway_d = 0.0_f64;
        for v in &dist_liner.vertices {
            let p = v.to_point3();
            if p.z >= kw_z0 && p.z <= kw_z1 {
                max_keyway_d = max_keyway_d.max(limb_grid.eval(p));
            }
            let d_sock = dist_socket_sdf.eval(p);
            assert!(
                d_sock >= 0.25 - 0.05,
                "distal keyway clearance violation at {p:?}: {d_sock:.4} mm"
            );
        }
        assert!(
            max_keyway_d > 6.0 + 1.8,
            "distal keyway lug should protrude ~2.5 mm beyond 6.0 mm liner, got max_d={max_keyway_d:.3}"
        );

        // Verify open drainage remains intact even with distal keyway lugs attached.
        let drain_ports = DrainagePort::distal_cluster(distal_apex, 6.0, 3.5).unwrap();
        let drain = verify_open_drainage(
            &mated_liner,
            &limb_grid,
            6.0,
            &drain_ports,
            Point3::new(bmin.x - 10.0, bmin.y - 10.0, distal_apex.z - 12.0),
            Point3::new(bmax.x + 10.0, bmax.y + 10.0, kw_z1 + 10.0),
            1.0,
        )
        .expect("mated liner must preserve open distal drainage");
        assert_eq!(drain.trapped_void_voxels, 0);

        // Verify resumable MesherJob::step_budget completes cleanly on full RigidSocketField (for WASM UI).
        let full_min = Point3::new(
            bmin.x - 14.0,
            bmin.y - 14.0,
            socket_field.z_mount_bottom_mm() - 2.0,
        );
        let full_max = Point3::new(bmax.x + 14.0, bmax.y + 14.0, 17.0);
        let mut job = MesherJob::new(
            socket_field,
            full_min,
            full_max,
            MesherConfig::wasm_preview(),
        )
        .unwrap();
        let preview_socket_mesh = loop {
            match job.step_budget(64).unwrap() {
                MesherStep::InProgress(_) => {}
                MesherStep::Done(m) => break m,
            }
        };
        preview_socket_mesh.ensure_watertight_manifold().unwrap();
        assert!(preview_socket_mesh.signed_volume() > 0.0);

        // Verify proximal retention brim protrudes outward on liner and clears socket undercut.
        let brim_liner_env = MatedEnvelope::liner_outer(limb_grid.clone(), &mating_cfg).unwrap();
        let mut r_liner = 10.0;
        while r_liner < 120.0 && brim_liner_env.eval(Point3::new(0.0, r_liner, mating_cfg.brim_z_mm)) <= 0.0 {
            r_liner += 0.25;
        }
        let d_at_brim_edge = limb_grid.eval(Point3::new(0.0, r_liner - 0.25, mating_cfg.brim_z_mm));
        assert!(
            d_at_brim_edge > 6.0 + 1.2,
            "proximal retention brim should protrude beyond 6.0 mm nominal wall, got d={d_at_brim_edge:.3}"
        );
    }
}

