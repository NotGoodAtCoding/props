//! Parametric Velcro strap pass-through slots (`25.0 mm x 3.5 mm`, `<= 45 deg` peaked caps,
//! and self-supporting reinforced bosses) auto-placed along dorsal and ulnar splint borders.
//!
//! Sign convention:
//! - Cutout SDF (`eval_cutout`): `<= 0` inside the open pass-through void, `> 0` outside.
//! - Boss SDF (`eval_boss`): `<= 0` inside the reinforced outer collar solid, `> 0` outside.

use nalgebra::Point3;
use op_core::{band_interval, validate_aabb, IntervalField, OpError, OpResult, ScalarField, Vec3};
use serde::{Deserialize, Serialize};

use crate::trimline::{SplintTrimConfig, SplintTrimEnvelope};

/// Default axial length (`+Z` height) of a Velcro strap pass-through slot (`mm`).
pub const DEFAULT_STRAP_SLOT_LENGTH_MM: f64 = 25.0;

/// Default circumferential width of a Velcro strap pass-through slot (`mm`).
pub const DEFAULT_STRAP_SLOT_WIDTH_MM: f64 = 3.5;

/// Default peaked-cap overhang angle from vertical `+Z` (`deg`, strictly `<= 45 deg`).
pub const DEFAULT_STRAP_PEAK_OVERHANG_DEG: f64 = 42.0;

/// Default outward thickness of the reinforced boss collar beyond the outer shell wall (`mm`).
pub const DEFAULT_STRAP_BOSS_PROTRUSION_MM: f64 = 2.0;

/// Default circumferential collar margin around each side of the slot (`mm`).
pub const DEFAULT_STRAP_BOSS_MARGIN_TAN_MM: f64 = 3.5;

/// Default axial collar margin above and below the slot (`mm`).
pub const DEFAULT_STRAP_BOSS_MARGIN_Z_MM: f64 = 4.0;

/// Default inward arc offset (`mm`) from the longitudinal dorsal/ulnar opening edge.
pub const DEFAULT_STRAP_BORDER_OFFSET_MM: f64 = 11.5;

/// Default radial half-extent (`mm`) of the through-wall slot cutter.
const DEFAULT_RADIAL_THROUGH_HALF_MM: f64 = 10.0;

/// Underside ramp slope `dz / dr` (`1.15 -> atan(1/1.15) ≈ 41.0 deg <= 45 deg`) for boss bottom.
const BOSS_UNDERSIDE_SLOPE: f64 = 1.15;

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

/// Parametric Velcro strap pass-through slot with self-supporting `<= 45 deg` peaked caps
/// and a conformal outer reinforced boss collar.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VelcroStrapSlot {
    /// Anchor center at the shell mid-wall (`mm`).
    pub center_mm: [f64; 3],
    /// Outward radial azimuth in the XY plane around `+Z` (`deg`).
    pub azimuth_deg: f64,
    /// Axial slot height along `+Z` (`mm`, default `25.0`).
    pub axial_length_mm: f64,
    /// Circumferential slot width (`mm`, default `3.5`).
    pub slot_width_mm: f64,
    /// Peaked-cap overhang angle from vertical `+Z` (`deg`, in `[15.0, 45.0]`, default `42.0`).
    pub peak_overhang_deg: f64,
    /// Outward boss reinforcement thickness beyond the outer shell wall (`mm`, default `2.0`).
    pub boss_protrusion_mm: f64,
    /// Circumferential boss margin on each side of the slot (`mm`, default `3.5`).
    pub boss_margin_tan_mm: f64,
    /// Axial boss margin above and below the slot (`mm`, default `4.0`).
    pub boss_margin_z_mm: f64,
}

impl VelcroStrapSlot {
    /// Creates and validates a standard `25.0 mm x 3.5 mm` Velcro strap slot with reinforced boss.
    pub fn new(center_mm: [f64; 3], azimuth_deg: f64) -> OpResult<Self> {
        let slot = Self {
            center_mm,
            azimuth_deg,
            axial_length_mm: DEFAULT_STRAP_SLOT_LENGTH_MM,
            slot_width_mm: DEFAULT_STRAP_SLOT_WIDTH_MM,
            peak_overhang_deg: DEFAULT_STRAP_PEAK_OVERHANG_DEG,
            boss_protrusion_mm: DEFAULT_STRAP_BOSS_PROTRUSION_MM,
            boss_margin_tan_mm: DEFAULT_STRAP_BOSS_MARGIN_TAN_MM,
            boss_margin_z_mm: DEFAULT_STRAP_BOSS_MARGIN_Z_MM,
        };
        slot.validate()?;
        Ok(slot)
    }

    /// Validates all geometric dimensions and FFF overhang bounds.
    pub fn validate(&self) -> OpResult<()> {
        for (name, val) in [
            ("strap_slot.center_mm[0]", self.center_mm[0]),
            ("strap_slot.center_mm[1]", self.center_mm[1]),
            ("strap_slot.center_mm[2]", self.center_mm[2]),
            ("strap_slot.azimuth_deg", self.azimuth_deg),
            ("strap_slot.axial_length_mm", self.axial_length_mm),
            ("strap_slot.slot_width_mm", self.slot_width_mm),
            ("strap_slot.peak_overhang_deg", self.peak_overhang_deg),
            ("strap_slot.boss_protrusion_mm", self.boss_protrusion_mm),
            ("strap_slot.boss_margin_tan_mm", self.boss_margin_tan_mm),
            ("strap_slot.boss_margin_z_mm", self.boss_margin_z_mm),
        ] {
            if !val.is_finite() {
                return Err(OpError::invalid_parameter(name, "must be finite"));
            }
        }
        if self.slot_width_mm < 1.5 || self.slot_width_mm > 20.0 {
            return Err(OpError::invalid_parameter(
                "strap_slot.slot_width_mm",
                format!(
                    "slot_width_mm must be within [1.5, 20.0] mm, got {}",
                    self.slot_width_mm
                ),
            ));
        }
        let min_peak_height = self.slot_width_mm / self.peak_overhang_deg.to_radians().tan();
        if self.axial_length_mm < min_peak_height + 2.0 {
            return Err(OpError::invalid_parameter(
                "strap_slot.axial_length_mm",
                format!(
                    "axial_length_mm ({:.2}) must exceed peaked-cap span ({:.2} mm) + 2 mm",
                    self.axial_length_mm, min_peak_height
                ),
            ));
        }
        if !(15.0..=45.0).contains(&self.peak_overhang_deg) {
            return Err(OpError::invalid_parameter(
                "strap_slot.peak_overhang_deg",
                format!(
                    "peak_overhang_deg must be within [15.0, 45.0] deg, got {}",
                    self.peak_overhang_deg
                ),
            ));
        }
        if !(0.0..=6.0).contains(&self.boss_protrusion_mm) {
            return Err(OpError::invalid_parameter(
                "strap_slot.boss_protrusion_mm",
                format!(
                    "boss_protrusion_mm must be within [0.0, 6.0] mm, got {}",
                    self.boss_protrusion_mm
                ),
            ));
        }
        if self.boss_margin_tan_mm < 1.2 || self.boss_margin_z_mm < 1.2 {
            return Err(OpError::invalid_parameter(
                "strap_slot.boss_margin",
                "boss_margin_tan_mm and boss_margin_z_mm must both be >= 1.2 mm",
            ));
        }
        Ok(())
    }

    /// Outward horizontal unit vector in the XY plane (`mm`).
    #[inline]
    pub fn radial_dir(&self) -> Vec3 {
        let rad = self.azimuth_deg.to_radians();
        Vec3::new(rad.cos(), rad.sin(), 0.0)
    }

    /// Circumferential horizontal unit vector in the XY plane (`mm`).
    #[inline]
    pub fn tangent_dir(&self) -> Vec3 {
        let rad = self.azimuth_deg.to_radians();
        Vec3::new(-rad.sin(), rad.cos(), 0.0)
    }

    /// Evaluates the through-wall slot cutout SDF (`<= 0` inside open slot, `> 0` outside).
    #[inline]
    pub fn eval_cutout(&self, p: Point3<f64>) -> f64 {
        let rad = self.azimuth_deg.to_radians();
        let (sa_az, ca_az) = rad.sin_cos();
        let dx = p.x - self.center_mm[0];
        let dy = p.y - self.center_mm[1];
        let dz = p.z - self.center_mm[2];

        let u_rad = ca_az * dx + sa_az * dy;
        let u_tan_abs = (-sa_az * dx + ca_az * dy).abs();

        let hw = 0.5 * self.slot_width_mm;
        let hh = 0.5 * self.axial_length_mm;
        let peak = self.peak_overhang_deg.to_radians();
        let (sp, cp) = peak.sin_cos();

        let d_side = u_tan_abs - hw;
        let d_top = u_tan_abs * cp + (dz - hh) * sp;
        let d_bot = u_tan_abs * cp + (-dz - hh) * sp;
        let d_rad = u_rad.abs() - DEFAULT_RADIAL_THROUGH_HALF_MM;

        d_side.max(d_top).max(d_bot).max(d_rad)
    }

    /// Conservative interval bounds for [`Self::eval_cutout`] over `[min, max]`.
    #[inline]
    pub fn eval_cutout_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let rad = self.azimuth_deg.to_radians();
        let (sa_az, ca_az) = rad.sin_cos();
        let cx = self.center_mm[0];
        let cy = self.center_mm[1];
        let cz = self.center_mm[2];

        let (rad_lo, rad_hi) = affine_xy_interval(min, max, ca_az, sa_az, cx, cy);
        let (tan_lo, tan_hi) = affine_xy_interval(min, max, -sa_az, ca_az, cx, cy);
        let (abs_tan_lo, abs_tan_hi) = band_interval(tan_lo, tan_hi, 0.0, 0.0);
        let z_lo = min.z - cz;
        let z_hi = max.z - cz;

        let hw = 0.5 * self.slot_width_mm;
        let hh = 0.5 * self.axial_length_mm;
        let peak = self.peak_overhang_deg.to_radians();
        let (sp, cp) = peak.sin_cos();

        let side_lo = abs_tan_lo - hw;
        let side_hi = abs_tan_hi - hw;

        let top_lo = abs_tan_lo * cp + (z_lo - hh) * sp;
        let top_hi = abs_tan_hi * cp + (z_hi - hh) * sp;

        let bot_lo = abs_tan_lo * cp + (-z_hi - hh) * sp;
        let bot_hi = abs_tan_hi * cp + (-z_lo - hh) * sp;

        let (r_lo, r_hi) = band_interval(rad_lo, rad_hi, 0.0, DEFAULT_RADIAL_THROUGH_HALF_MM);

        (
            side_lo.max(top_lo).max(bot_lo).max(r_lo),
            side_hi.max(top_hi).max(bot_hi).max(r_hi),
        )
    }

    /// Evaluates the reinforced outer boss collar SDF (`<= 0` inside boss solid) relative to
    /// the shell's nominal outer wall distance `outer_wall_d` and current `limb_d`.
    #[inline]
    pub fn eval_boss(&self, p: Point3<f64>, outer_wall_d: f64, limb_d: f64) -> f64 {
        if self.boss_protrusion_mm <= 0.0 {
            return f64::INFINITY;
        }
        let rad = self.azimuth_deg.to_radians();
        let (sa_az, ca_az) = rad.sin_cos();
        let dx = p.x - self.center_mm[0];
        let dy = p.y - self.center_mm[1];
        let dz = p.z - self.center_mm[2];

        let u_rad = ca_az * dx + sa_az * dy;
        let u_tan_abs = (-sa_az * dx + ca_az * dy).abs();

        let boss_hw = 0.5 * self.slot_width_mm + self.boss_margin_tan_mm;
        let boss_hh = 0.5 * self.axial_length_mm + self.boss_margin_z_mm;

        let d_over = (limb_d - outer_wall_d).max(0.0);
        let d_outer = (limb_d - outer_wall_d) - self.boss_protrusion_mm;
        let d_tan = (u_tan_abs - boss_hw) + 0.5 * d_over;
        let d_bot = (-dz - boss_hh) + BOSS_UNDERSIDE_SLOPE * d_over;
        let d_top = (dz - boss_hh) + 0.5 * d_over;
        // Restrict boss to the local half-space near the slot anchor so it never leaks to the far wall.
        let d_local_rad = -u_rad - DEFAULT_RADIAL_THROUGH_HALF_MM;

        d_outer.max(d_tan).max(d_bot).max(d_top).max(d_local_rad)
    }

    /// Conservative interval bounds for [`Self::eval_boss`] over `[min, max]` given `limb_d in [d_lo, d_hi]`.
    #[inline]
    pub fn eval_boss_interval(
        &self,
        min: Point3<f64>,
        max: Point3<f64>,
        outer_wall_d: f64,
        d_lo: f64,
        d_hi: f64,
    ) -> (f64, f64) {
        if self.boss_protrusion_mm <= 0.0 {
            return (f64::INFINITY, f64::INFINITY);
        }
        let rad = self.azimuth_deg.to_radians();
        let (sa_az, ca_az) = rad.sin_cos();
        let cx = self.center_mm[0];
        let cy = self.center_mm[1];
        let cz = self.center_mm[2];

        let (rad_lo, rad_hi) = affine_xy_interval(min, max, ca_az, sa_az, cx, cy);
        let (tan_lo, tan_hi) = affine_xy_interval(min, max, -sa_az, ca_az, cx, cy);
        let (abs_tan_lo, abs_tan_hi) = band_interval(tan_lo, tan_hi, 0.0, 0.0);
        let z_lo = min.z - cz;
        let z_hi = max.z - cz;

        let boss_hw = 0.5 * self.slot_width_mm + self.boss_margin_tan_mm;
        let boss_hh = 0.5 * self.axial_length_mm + self.boss_margin_z_mm;

        let over_raw_lo = d_lo - outer_wall_d;
        let over_raw_hi = d_hi - outer_wall_d;
        let over_pos_lo = over_raw_lo.max(0.0);
        let over_pos_hi = over_raw_hi.max(0.0);

        let outer_lo = over_raw_lo - self.boss_protrusion_mm;
        let outer_hi = over_raw_hi - self.boss_protrusion_mm;

        let tan_b_lo = (abs_tan_lo - boss_hw) + 0.5 * over_pos_lo;
        let tan_b_hi = (abs_tan_hi - boss_hw) + 0.5 * over_pos_hi;

        let bot_lo = (-z_hi - boss_hh) + BOSS_UNDERSIDE_SLOPE * over_pos_lo;
        let bot_hi = (-z_lo - boss_hh) + BOSS_UNDERSIDE_SLOPE * over_pos_hi;

        let top_lo = (z_lo - boss_hh) + 0.5 * over_pos_lo;
        let top_hi = (z_hi - boss_hh) + 0.5 * over_pos_hi;

        let lrad_lo = -rad_hi - DEFAULT_RADIAL_THROUGH_HALF_MM;
        let lrad_hi = -rad_lo - DEFAULT_RADIAL_THROUGH_HALF_MM;

        (
            outer_lo
                .max(tan_b_lo)
                .max(bot_lo)
                .max(top_lo)
                .max(lrad_lo),
            outer_hi
                .max(tan_b_hi)
                .max(bot_hi)
                .max(top_hi)
                .max(lrad_hi),
        )
    }
}

impl ScalarField for VelcroStrapSlot {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        self.eval_cutout(p)
    }
}

impl IntervalField for VelcroStrapSlot {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        self.eval_cutout_interval(min, max)
    }
}

/// Finds the outermost `limb_sdf(p) == 0` radius along horizontal azimuth `azimuth_rad` at height `z`.
pub(crate) fn find_limb_surface_radius<F: ScalarField + ?Sized>(
    limb_sdf: &F,
    centerline_xy: [f64; 2],
    azimuth_rad: f64,
    z: f64,
) -> OpResult<f64> {
    let (sa, ca) = azimuth_rad.sin_cos();
    let eval_r = |r: f64| -> f64 {
        limb_sdf.eval(Point3::new(
            centerline_xy[0] + r * ca,
            centerline_xy[1] + r * sa,
            z,
        ))
    };

    let mut last_inside_r = None;
    let mut first_outside_after = None;
    let mut r = 0.0;
    while r <= 140.0 {
        let v = eval_r(r);
        if !v.is_finite() {
            return Err(OpError::SdfError(format!(
                "non-finite limb SDF while locating strap slot surface at r={r:.2}, z={z:.2}"
            )));
        }
        if v <= 0.0 {
            last_inside_r = Some(r);
            first_outside_after = None;
        } else if last_inside_r.is_some() && first_outside_after.is_none() {
            first_outside_after = Some(r);
        }
        r += 2.0;
    }

    let (mut lo, mut hi) = match (last_inside_r, first_outside_after) {
        (Some(in_r), Some(out_r)) => (in_r, out_r),
        _ => {
            return Err(OpError::InvalidGeometry(format!(
                "unable to locate limb surface crossing at azimuth={:.1} deg, z={z:.2} mm",
                azimuth_rad.to_degrees()
            )));
        }
    };

    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if eval_r(mid) <= 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Automatically places `2 * slot_pairs` standard `25.0 mm x 3.5 mm` Velcro strap slots along
/// both longitudinal dorsal and ulnar borders of `trim`, anchored flush on `limb_sdf`.
pub fn auto_place_dorsal_ulnar_strap_slots<F: ScalarField + ?Sized>(
    limb_sdf: &F,
    trim: &SplintTrimConfig,
    wall_thickness_mm: f64,
    inner_clearance_mm: f64,
    slot_pairs: usize,
) -> OpResult<Vec<VelcroStrapSlot>> {
    trim.validate()?;
    if !wall_thickness_mm.is_finite() || wall_thickness_mm <= 0.0 {
        return Err(OpError::invalid_parameter(
            "wall_thickness_mm",
            "wall_thickness_mm must be finite and > 0 mm",
        ));
    }
    if !inner_clearance_mm.is_finite() || inner_clearance_mm < 0.0 {
        return Err(OpError::invalid_parameter(
            "inner_clearance_mm",
            "inner_clearance_mm must be finite and >= 0 mm",
        ));
    }
    if slot_pairs == 0 || slot_pairs > 4 {
        return Err(OpError::invalid_parameter(
            "slot_pairs",
            format!("slot_pairs must be in 1..=4, got {slot_pairs}"),
        ));
    }

    let env = SplintTrimEnvelope::new(*trim)?;
    let span_z = trim.z_proximal_mm - trim.z_distal_mm;
    let margin_z = 0.5 * DEFAULT_STRAP_SLOT_LENGTH_MM + 12.0;
    if span_z < 2.0 * margin_z + 10.0 {
        return Err(OpError::invalid_parameter(
            "splint_z_bounds",
            format!("splint Z span ({span_z:.2} mm) is too short for automatic strap slots"),
        ));
    }

    let z_stations: Vec<f64> = if slot_pairs == 1 {
        vec![0.5 * (trim.z_distal_mm + trim.z_proximal_mm)]
    } else {
        let z_lo = trim.z_distal_mm + margin_z + 0.06 * span_z;
        let z_hi = trim.z_proximal_mm - margin_z - 0.04 * span_z;
        (0..slot_pairs)
            .map(|i| {
                let t = i as f64 / (slot_pairs - 1) as f64;
                z_lo + t * (z_hi - z_lo)
            })
            .collect()
    };

    let border_angles_deg = [
        trim.opening_center_azimuth_deg - trim.opening_half_angle_deg,
        trim.opening_center_azimuth_deg + trim.opening_half_angle_deg,
    ];
    let border_signs = [-1.0_f64, 1.0_f64];

    let mut slots = Vec::with_capacity(slot_pairs * 2);
    for &z in &z_stations {
        for (&border_deg, &dir_sign) in border_angles_deg.iter().zip(&border_signs) {
            let border_rad = border_deg.to_radians();
            let r_probe = find_limb_surface_radius(limb_sdf, trim.centerline_xy, border_rad, z)?;
            let r_mid = (r_probe + inner_clearance_mm + 0.5 * wall_thickness_mm).max(16.0);

            // Offset inward from the opening edge by `DEFAULT_STRAP_BORDER_OFFSET_MM` along the shell arc.
            let angular_offset_deg =
                (DEFAULT_STRAP_BORDER_OFFSET_MM / r_mid).to_degrees().clamp(6.0, 35.0);
            let slot_deg = border_deg + dir_sign * angular_offset_deg;
            let slot_rad = slot_deg.to_radians();

            let r_surf = find_limb_surface_radius(limb_sdf, trim.centerline_xy, slot_rad, z)?;
            let r_anchor = r_surf + inner_clearance_mm + 0.5 * wall_thickness_mm;
            let center_mm = [
                trim.centerline_xy[0] + r_anchor * slot_rad.cos(),
                trim.centerline_xy[1] + r_anchor * slot_rad.sin(),
                z,
            ];

            let pt = Point3::from(center_mm);
            // Skip placing a slot if an extreme custom opening puts a border right over the thumb aperture.
            if env.eval_thumb_cutout(pt) <= 8.0 {
                continue;
            }
            // Also verify the slot center lies well inside the retained body trimline.
            if env.eval_body_trim(pt) > -DEFAULT_STRAP_BORDER_OFFSET_MM * 0.5 {
                continue;
            }
            let normalized_deg = ((slot_deg + 180.0).rem_euclid(360.0)) - 180.0;
            slots.push(VelcroStrapSlot::new(center_mm, normalized_deg)?);
        }
    }

    if slots.is_empty() {
        return Err(OpError::InvalidGeometry(
            "failed to place any valid dorsal/ulnar Velcro strap slots inside trimline".to_string(),
        ));
    }

    Ok(slots)
}
