//! Upper-limb splint trimlines, dorsal/palmar borders, and self-supporting Gothic-arch
//! (`<= 45 deg` roof tangent) thumb aperture envelopes with conservative interval bounds.
//!
//! Sign convention: `<= 0` inside the retained splint envelope, `0` on the trimline/aperture
//! boundary, `> 0` outside the retained splint or inside the thumb aperture cutout.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI};

use nalgebra::{Point3, Vector2};
use op_core::{band_interval, validate_aabb, IntervalField, OpError, OpResult, ScalarField, Vec3};
use op_lattice::{smooth_max, AxialZSlab, BatchIntervalField};
use serde::{Deserialize, Serialize};

use crate::forearm::{ForearmSide, SyntheticForearmCase};

/// Maximum permitted Gothic-arch thumb roof overhang angle from vertical `+Z` (`deg`).
pub const MAX_THUMB_ROOF_OVERHANG_DEG: f64 = 45.0;

/// Default Gothic-arch thumb roof overhang angle from vertical `+Z` (`deg`).
pub const DEFAULT_THUMB_ROOF_OVERHANG_DEG: f64 = 38.0;

/// Default 3D rim fillet radius around the thumb aperture (`mm`).
pub const DEFAULT_THUMB_RIM_FILLET_MM: f64 = 3.0;

/// Geometric configuration for an upper-limb wrist/forearm splint trimline and thumb cutout.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SplintTrimConfig {
    /// Distal palmar trimline Z coordinate (`mm`, flat build-plate base).
    pub z_distal_mm: f64,
    /// Proximal forearm trimline Z coordinate (`mm`, must be `> z_distal_mm`).
    pub z_proximal_mm: f64,
    /// Forearm centerline `(cx, cy)` in the XY plane (`mm`).
    pub centerline_xy: [f64; 2],
    /// Center azimuth of the longitudinal dorsal/ulnar donning opening (`deg`, around `+Z`).
    pub opening_center_azimuth_deg: f64,
    /// Half-angle of the longitudinal opening (`deg`, in `(0, 175)`).
    pub opening_half_angle_deg: f64,
    /// Smooth corner fillet radius where dorsal/palmar borders meet `z_proximal_mm` (`mm`).
    pub proximal_border_fillet_mm: f64,
    /// 3D center of the thumb aperture cutout (`mm`).
    pub thumb_center_mm: [f64; 3],
    /// Radial outward azimuth of the thumb aperture tunnel (`deg`, around `+Z`).
    pub thumb_azimuth_deg: f64,
    /// Horizontal half-width of the Gothic-arch thumb aperture (`mm`).
    pub thumb_half_width_mm: f64,
    /// Lower U-arch depth below `thumb_center_mm[2]` (`mm`).
    pub thumb_lower_depth_mm: f64,
    /// Upper Gothic-arch roof overhang angle from vertical `+Z` (`deg`, in `[10, 45]`).
    pub thumb_roof_overhang_deg: f64,
    /// 3D rim fillet radius around the thumb aperture (`mm`, default `3.0`).
    pub thumb_rim_fillet_mm: f64,
    /// 2D transition fillet radius between vertical aperture sides and Gothic roof (`mm`).
    pub thumb_arch_fillet_mm: f64,
}

impl SplintTrimConfig {
    /// Derives a clinically contoured [`SplintTrimConfig`] directly from a [`SyntheticForearmCase`].
    pub fn from_forearm_case(case: &SyntheticForearmCase) -> OpResult<Self> {
        let (bmin, bmax) = case.mesh.bounds_points()?;
        Self::from_landmarks(bmin, bmax, &case.landmark_coords, case.side)
    }

    /// Derives a [`SplintTrimConfig`] from forearm mesh bounds, anatomical landmarks, and laterality.
    pub fn from_landmarks(
        bmin: Point3<f64>,
        bmax: Point3<f64>,
        landmarks: &BTreeMap<String, Vec3>,
        side: ForearmSide,
    ) -> OpResult<Self> {
        validate_aabb(bmin, bmax)?;
        let span_z = bmax.z - bmin.z;
        if span_z < 60.0 {
            return Err(OpError::invalid_parameter(
                "forearm_bounds",
                format!("forearm Z span must be >= 60 mm, got {span_z:.2} mm"),
            ));
        }

        let palmar_z = landmarks
            .get("palmar_crease")
            .map(|v| v.z)
            .unwrap_or(bmin.z + 0.27 * span_z);
        let prox_z = landmarks
            .get("proximal_forearm")
            .map(|v| v.z)
            .unwrap_or(bmax.z - 0.14 * span_z);
        let thumb_cmc_z = landmarks
            .get("thumb_cmc")
            .map(|v| v.z)
            .unwrap_or(palmar_z + 0.35 * (prox_z - palmar_z));
        let thumb_web_z = landmarks
            .get("thumb_webspace")
            .map(|v| v.z)
            .unwrap_or(palmar_z + 0.14 * (prox_z - palmar_z));

        let z_distal_mm = (palmar_z - 6.0).max(bmin.z + 18.0);
        let z_proximal_mm = (prox_z - 5.0).min(bmax.z - 12.0);
        if z_proximal_mm <= z_distal_mm + 40.0 {
            return Err(OpError::invalid_parameter(
                "splint_z_bounds",
                format!(
                    "derived splint Z span [{z_distal_mm:.2}, {z_proximal_mm:.2}] is too short"
                ),
            ));
        }

        let cx = 0.5 * (bmin.x + bmax.x);
        let cy = 0.5 * (bmin.y + bmax.y);

        // Dorsal-ulnar opening and radial-palmar thumb exit mirrored cleanly by laterality.
        let (opening_center_azimuth_deg, thumb_azimuth_deg): (f64, f64) = match side {
            ForearmSide::Left => (-115.0, 22.0),
            ForearmSide::Right => (-65.0, 158.0),
        };
        let thumb_rad = thumb_azimuth_deg.to_radians();
        let z_thumb = 0.5 * (thumb_cmc_z + thumb_web_z);

        let cfg = Self {
            z_distal_mm,
            z_proximal_mm,
            centerline_xy: [cx, cy],
            opening_center_azimuth_deg,
            opening_half_angle_deg: 35.0,
            proximal_border_fillet_mm: 8.0,
            thumb_center_mm: [
                cx + 6.0 * thumb_rad.cos(),
                cy + 6.0 * thumb_rad.sin(),
                z_thumb,
            ],
            thumb_azimuth_deg,
            thumb_half_width_mm: 13.5,
            thumb_lower_depth_mm: 13.5,
            thumb_roof_overhang_deg: DEFAULT_THUMB_ROOF_OVERHANG_DEG,
            thumb_rim_fillet_mm: DEFAULT_THUMB_RIM_FILLET_MM,
            thumb_arch_fillet_mm: 2.0,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all trimline and Gothic-arch thumb aperture parameters.
    pub fn validate(&self) -> OpResult<()> {
        for (name, val) in [
            ("splint.z_distal_mm", self.z_distal_mm),
            ("splint.z_proximal_mm", self.z_proximal_mm),
            ("splint.centerline_xy[0]", self.centerline_xy[0]),
            ("splint.centerline_xy[1]", self.centerline_xy[1]),
            (
                "splint.opening_center_azimuth_deg",
                self.opening_center_azimuth_deg,
            ),
            ("splint.opening_half_angle_deg", self.opening_half_angle_deg),
            (
                "splint.proximal_border_fillet_mm",
                self.proximal_border_fillet_mm,
            ),
            ("splint.thumb_center_mm[0]", self.thumb_center_mm[0]),
            ("splint.thumb_center_mm[1]", self.thumb_center_mm[1]),
            ("splint.thumb_center_mm[2]", self.thumb_center_mm[2]),
            ("splint.thumb_azimuth_deg", self.thumb_azimuth_deg),
            ("splint.thumb_half_width_mm", self.thumb_half_width_mm),
            ("splint.thumb_lower_depth_mm", self.thumb_lower_depth_mm),
            (
                "splint.thumb_roof_overhang_deg",
                self.thumb_roof_overhang_deg,
            ),
            ("splint.thumb_rim_fillet_mm", self.thumb_rim_fillet_mm),
            ("splint.thumb_arch_fillet_mm", self.thumb_arch_fillet_mm),
        ] {
            if !val.is_finite() {
                return Err(OpError::invalid_parameter(name, "must be finite"));
            }
        }

        let _ = AxialZSlab::new(self.z_distal_mm, self.z_proximal_mm)?;

        if !(0.0..175.0).contains(&self.opening_half_angle_deg)
            || self.opening_half_angle_deg <= 0.0
        {
            return Err(OpError::invalid_parameter(
                "splint.opening_half_angle_deg",
                format!(
                    "opening_half_angle_deg must be in (0, 175) deg, got {}",
                    self.opening_half_angle_deg
                ),
            ));
        }
        if self.proximal_border_fillet_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "splint.proximal_border_fillet_mm",
                "proximal_border_fillet_mm must be >= 0 mm",
            ));
        }
        if self.thumb_half_width_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "splint.thumb_half_width_mm",
                "thumb_half_width_mm must be > 0 mm",
            ));
        }
        if self.thumb_lower_depth_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "splint.thumb_lower_depth_mm",
                "thumb_lower_depth_mm must be > 0 mm",
            ));
        }
        if !(10.0..=MAX_THUMB_ROOF_OVERHANG_DEG).contains(&self.thumb_roof_overhang_deg) {
            return Err(OpError::invalid_parameter(
                "splint.thumb_roof_overhang_deg",
                format!(
                    "thumb_roof_overhang_deg must be in [10.0, {MAX_THUMB_ROOF_OVERHANG_DEG}] deg for zero-support FFF, got {}",
                    self.thumb_roof_overhang_deg
                ),
            ));
        }
        if self.thumb_rim_fillet_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "splint.thumb_rim_fillet_mm",
                "thumb_rim_fillet_mm must be >= 0 mm",
            ));
        }
        if self.thumb_arch_fillet_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "splint.thumb_arch_fillet_mm",
                "thumb_arch_fillet_mm must be >= 0 mm",
            ));
        }

        let thumb_bot_z = self.thumb_center_mm[2] - self.thumb_lower_depth_mm;
        let thumb_top_z = self.thumb_apex_z_mm();
        if thumb_bot_z <= self.z_distal_mm || thumb_top_z >= self.z_proximal_mm {
            return Err(OpError::invalid_parameter(
                "splint.thumb_center_mm",
                format!(
                    "thumb aperture Z span [{thumb_bot_z:.2}, {thumb_top_z:.2}] must lie strictly inside splint Z span [{:.2}, {:.2}]",
                    self.z_distal_mm, self.z_proximal_mm
                ),
            ));
        }

        Ok(())
    }

    /// Returns the Z coordinate (`mm`) of the pointed Gothic-arch apex of the thumb aperture.
    #[inline]
    pub fn thumb_apex_z_mm(&self) -> f64 {
        let theta = self.thumb_roof_overhang_deg.to_radians();
        self.thumb_center_mm[2] + self.thumb_half_width_mm / theta.tan()
    }
}

#[inline]
fn eval_acute_cone_sdf(u: f64, v_abs: f64, half_angle_rad: f64) -> f64 {
    let ca = half_angle_rad.cos();
    let sa = half_angle_rad.sin();
    let s_along = u * ca + v_abs * sa;
    if s_along >= 0.0 {
        u * sa - v_abs * ca
    } else {
        -u.hypot(v_abs)
    }
}

#[inline]
fn smooth_max_interval(a_lo: f64, a_hi: f64, b_lo: f64, b_hi: f64, k_mm: f64) -> (f64, f64) {
    let lo = smooth_max(a_lo, b_lo, k_mm);
    let hi = smooth_max(a_hi, b_hi, k_mm);
    let eps = 1e-12 * (1.0 + lo.abs().max(hi.abs()));
    (lo - eps, hi + eps)
}

#[inline]
fn affine_xy_interval(
    min: Point3<f64>,
    max: Point3<f64>,
    ax: f64,
    ay: f64,
    cx: f64,
    cy: f64,
) -> (f64, f64) {
    let dx0 = min.x - cx;
    let dx1 = max.x - cx;
    let dy0 = min.y - cy;
    let dy1 = max.y - cy;
    let tx0 = ax * dx0;
    let tx1 = ax * dx1;
    let ty0 = ay * dy0;
    let ty1 = ay * dy1;
    (tx0.min(tx1) + ty0.min(ty1), tx0.max(tx1) + ty0.max(ty1))
}

/// Implicit splint trimline & Gothic-arch thumb cutout envelope (`<= 0` inside retained splint)
/// with exact conservative [`IntervalField`] bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplintTrimEnvelope {
    config: SplintTrimConfig,
    open_dir: Vector2<f64>,
    open_half_rad: f64,
    thumb_normal: Vector2<f64>,
    thumb_tangent: Vector2<f64>,
    roof_cos: f64,
    roof_sin: f64,
    lower_z_scale: f64,
}

impl SplintTrimEnvelope {
    /// Builds and validates a [`SplintTrimEnvelope`] from `config`.
    pub fn new(config: SplintTrimConfig) -> OpResult<Self> {
        config.validate()?;
        let open_rad = config.opening_center_azimuth_deg.to_radians();
        let open_dir = Vector2::new(open_rad.cos(), open_rad.sin());
        let open_half_rad = config.opening_half_angle_deg.to_radians();

        let thumb_rad = config.thumb_azimuth_deg.to_radians();
        let thumb_normal = Vector2::new(thumb_rad.cos(), thumb_rad.sin());
        let thumb_tangent = Vector2::new(-thumb_rad.sin(), thumb_rad.cos());

        let roof_rad = config.thumb_roof_overhang_deg.to_radians();
        let lower_z_scale = config.thumb_half_width_mm / config.thumb_lower_depth_mm;

        Ok(Self {
            config,
            open_dir,
            open_half_rad,
            thumb_normal,
            thumb_tangent,
            roof_cos: roof_rad.cos(),
            roof_sin: roof_rad.sin(),
            lower_z_scale,
        })
    }

    /// Returns the underlying [`SplintTrimConfig`].
    pub const fn config(&self) -> &SplintTrimConfig {
        &self.config
    }

    /// Evaluates the 1-Lipschitz dorsal/palmar longitudinal opening SDF (`<= 0` retained, `> 0` open channel).
    #[inline]
    pub fn eval_opening_sector(&self, x: f64, y: f64) -> f64 {
        let dx = x - self.config.centerline_xy[0];
        let dy = y - self.config.centerline_xy[1];
        let u = self.open_dir.x * dx + self.open_dir.y * dy;
        let v_abs = (-self.open_dir.y * dx + self.open_dir.x * dy).abs();
        if (self.open_half_rad - FRAC_PI_2).abs() <= 1e-12 {
            u
        } else if self.open_half_rad < FRAC_PI_2 {
            eval_acute_cone_sdf(u, v_abs, self.open_half_rad)
        } else {
            let retained_half = PI - self.open_half_rad;
            -eval_acute_cone_sdf(-u, v_abs, retained_half)
        }
    }

    /// Conservative interval bounds for [`Self::eval_opening_sector`] over `[min, max]`.
    #[inline]
    pub fn eval_opening_sector_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let cx = 0.5 * (min.x + max.x);
        let cy = 0.5 * (min.y + max.y);
        let half_diag_xy = 0.5 * (max.x - min.x).hypot(max.y - min.y);
        let center_val = self.eval_opening_sector(cx, cy);
        let eps = 1e-12 * (1.0 + center_val.abs() + half_diag_xy);
        (
            center_val - half_diag_xy - eps,
            center_val + half_diag_xy + eps,
        )
    }

    /// Evaluates the main body trimline (`<= 0` inside axial span & retained dorsal/palmar borders).
    #[inline]
    pub fn eval_body_trim(&self, p: Point3<f64>) -> f64 {
        let d_open = self.eval_opening_sector(p.x, p.y);
        let d_prox = p.z - self.config.z_proximal_mm;
        let d_prox_open = smooth_max(d_prox, d_open, self.config.proximal_border_fillet_mm);
        let d_distal = self.config.z_distal_mm - p.z;
        d_distal.max(d_prox_open)
    }

    /// Conservative interval bounds for [`Self::eval_body_trim`] over `[min, max]`.
    #[inline]
    pub fn eval_body_trim_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (open_lo, open_hi) = self.eval_opening_sector_interval(min, max);
        let prox_lo = min.z - self.config.z_proximal_mm;
        let prox_hi = max.z - self.config.z_proximal_mm;
        let (po_lo, po_hi) = smooth_max_interval(
            prox_lo,
            prox_hi,
            open_lo,
            open_hi,
            self.config.proximal_border_fillet_mm,
        );

        let dist_lo = self.config.z_distal_mm - max.z;
        let dist_hi = self.config.z_distal_mm - min.z;
        (dist_lo.max(po_lo), dist_hi.max(po_hi))
    }

    /// Evaluates the Gothic-arch thumb aperture cutout SDF (`<= 0` inside thumb cutout void, `> 0` outside).
    #[inline]
    pub fn eval_thumb_cutout(&self, p: Point3<f64>) -> f64 {
        let dx = p.x - self.config.thumb_center_mm[0];
        let dy = p.y - self.config.thumb_center_mm[1];
        let dz = p.z - self.config.thumb_center_mm[2];

        let s_abs = (self.thumb_tangent.x * dx + self.thumb_tangent.y * dy).abs();
        let d_side = self.thumb_normal.x * dx + self.thumb_normal.y * dy;

        let half_w = self.config.thumb_half_width_mm;
        let neg_dz = (-dz).max(0.0);
        let d_u = s_abs.hypot(neg_dz * self.lower_z_scale) - half_w;
        let d_roof = (s_abs - half_w) * self.roof_cos + dz * self.roof_sin;
        let d_gothic = smooth_max(d_u, d_roof, self.config.thumb_arch_fillet_mm);

        d_gothic.max(-d_side)
    }

    /// Conservative interval bounds for [`Self::eval_thumb_cutout`] over `[min, max]`.
    #[inline]
    pub fn eval_thumb_cutout_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let tx = self.config.thumb_center_mm[0];
        let ty = self.config.thumb_center_mm[1];
        let tz = self.config.thumb_center_mm[2];

        let (s_lo, s_hi) = affine_xy_interval(
            min,
            max,
            self.thumb_tangent.x,
            self.thumb_tangent.y,
            tx,
            ty,
        );
        let (abs_s_lo, abs_s_hi) = band_interval(s_lo, s_hi, 0.0, 0.0);
        let (side_lo, side_hi) =
            affine_xy_interval(min, max, self.thumb_normal.x, self.thumb_normal.y, tx, ty);

        let dz_lo = min.z - tz;
        let dz_hi = max.z - tz;
        let neg_lo = (-dz_hi).max(0.0);
        let neg_hi = (-dz_lo).max(0.0);

        let half_w = self.config.thumb_half_width_mm;
        let u_lo = abs_s_lo.hypot(neg_lo * self.lower_z_scale) - half_w;
        let u_hi = abs_s_hi.hypot(neg_hi * self.lower_z_scale) - half_w;

        let r_lo = (abs_s_lo - half_w) * self.roof_cos + dz_lo * self.roof_sin;
        let r_hi = (abs_s_hi - half_w) * self.roof_cos + dz_hi * self.roof_sin;

        let (g_lo, g_hi) = smooth_max_interval(
            u_lo,
            u_hi,
            r_lo,
            r_hi,
            self.config.thumb_arch_fillet_mm,
        );

        (g_lo.max(-side_hi), g_hi.max(-side_lo))
    }

    /// Returns positive inward distance (`mm`) from the nearest trimline or thumb aperture border.
    #[inline]
    pub fn eval_trim_distance_inward(&self, p: Point3<f64>) -> f64 {
        -self.eval(p)
    }

    /// Evaluates the envelope at `p` with finite-coordinate and finite-result validation.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in SplintTrimEnvelope::try_eval: {p:?}"
            )));
        }
        let v = self.eval(p);
        if !v.is_finite() {
            return Err(OpError::SdfError(format!(
                "SplintTrimEnvelope evaluation produced non-finite value {v} at {p:?}"
            )));
        }
        Ok(v)
    }

    /// Evaluates conservative interval bounds over `[min, max]` with AABB validation.
    pub fn try_eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> OpResult<(f64, f64)> {
        validate_aabb(min, max)?;
        let (lo, hi) = self.eval_interval(min, max);
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(OpError::SdfError(format!(
                "SplintTrimEnvelope interval produced invalid bounds ({lo}, {hi})"
            )));
        }
        Ok((lo, hi))
    }
}

impl ScalarField for SplintTrimEnvelope {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        self.eval_body_trim(p).max(-self.eval_thumb_cutout(p))
    }
}

impl IntervalField for SplintTrimEnvelope {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        let (body_lo, body_hi) = self.eval_body_trim_interval(min, max);
        let (thumb_lo, thumb_hi) = self.eval_thumb_cutout_interval(min, max);
        (body_lo.max(-thumb_hi), body_hi.max(-thumb_lo))
    }
}

impl BatchIntervalField for SplintTrimEnvelope {}
