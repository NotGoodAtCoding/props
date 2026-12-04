//! Posterior-leaf Ankle-Foot Orthosis (AFO) implicit trim envelope, compliant TPU lattice liner,
//! and coupled rigid outer AFO shell fields.
//!
//! Coordinates are strictly in millimeters (`mm`, right-handed Z-up with `+Z` proximal,
//! `+Y` anterior toward toes, `-Y` posterior toward heel/calf).
//! Sign convention: `< 0` inside solid, `0` on surface, `> 0` outside/void.

use nalgebra::Point3;
use op_core::{band_interval, math3d, validate_aabb, IntervalField, OpError, OpResult, ScalarField};
use serde::{Deserialize, Serialize};

use crate::bridge::{smooth_max, smooth_min, AxialZSlab};
use crate::mesher::BatchIntervalField;

/// Geometric trimline specification for posterior-leaf AFO liners and outer shells.
///
/// Retains the full plantar footplate (`z <= footplate_z_mm`) smoothly filleted into a
/// posterior-channel calf cuff (`y <= calf_y_cut(z)`) opening anteriorly above the ankle.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AfoTrimConfig {
    /// Lower Z clipping bound below the plantar sole (`mm`).
    pub z_min_mm: f64,
    /// Upper proximal calf trimline Z coordinate (`mm`, below proximal scan dome).
    pub z_max_mm: f64,
    /// Anterior Y cutoff along the proximal calf channel (`mm`, default `12.0`).
    pub calf_anterior_y_mm: f64,
    /// Anterior Y cutoff around the ankle/malleoli (`mm`, must be `>= calf_anterior_y_mm`).
    pub ankle_anterior_y_mm: f64,
    /// Lower Z transition coordinate for the ankle-to-calf anterior flare (`mm`).
    pub ankle_z_lo_mm: f64,
    /// Upper Z transition coordinate for the ankle-to-calf anterior flare (`mm`).
    pub ankle_z_hi_mm: f64,
    /// Upper dorsal cutoff of the plantar footplate (`mm`, e.g. `bmin.z + 24.0`).
    pub footplate_z_mm: f64,
    /// Anterior Y reach limit beyond the toes (`mm`).
    pub footplate_max_y_mm: f64,
    /// Smooth-min fillet radius blending calf trimline into footplate (`mm`).
    pub trim_fillet_mm: f64,
}

impl AfoTrimConfig {
    /// Builds a validated posterior-leaf [`AfoTrimConfig`] from rectified foot-ankle bounds.
    pub fn from_foot_bounds(
        bmin: Point3<f64>,
        bmax: Point3<f64>,
        liner_thickness_mm: f64,
        z_max_mm: f64,
    ) -> OpResult<Self> {
        validate_aabb(bmin, bmax)?;
        if !liner_thickness_mm.is_finite() || liner_thickness_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "liner_thickness_mm",
                "liner_thickness_mm must be finite and > 0 mm",
            ));
        }
        let z_min_mm = bmin.z - liner_thickness_mm - 4.0;
        let ankle_z_lo_mm = bmin.z + 38.0;
        let ankle_z_hi_mm = (bmin.z + 75.0).min(z_max_mm - 4.0).max(ankle_z_lo_mm + 5.0);
        let cfg = Self {
            z_min_mm,
            z_max_mm,
            calf_anterior_y_mm: 12.0,
            ankle_anterior_y_mm: 35.0,
            ankle_z_lo_mm,
            ankle_z_hi_mm,
            footplate_z_mm: bmin.z + 24.0,
            footplate_max_y_mm: bmax.y + liner_thickness_mm + 4.0,
            trim_fillet_mm: 12.0,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all trimline coordinates and monotonic transition ordering.
    pub fn validate(&self) -> OpResult<()> {
        for (name, val) in [
            ("afo.z_min_mm", self.z_min_mm),
            ("afo.z_max_mm", self.z_max_mm),
            ("afo.calf_anterior_y_mm", self.calf_anterior_y_mm),
            ("afo.ankle_anterior_y_mm", self.ankle_anterior_y_mm),
            ("afo.ankle_z_lo_mm", self.ankle_z_lo_mm),
            ("afo.ankle_z_hi_mm", self.ankle_z_hi_mm),
            ("afo.footplate_z_mm", self.footplate_z_mm),
            ("afo.footplate_max_y_mm", self.footplate_max_y_mm),
            ("afo.trim_fillet_mm", self.trim_fillet_mm),
        ] {
            if !val.is_finite() {
                return Err(OpError::invalid_parameter(name, "must be finite"));
            }
        }
        let _ = AxialZSlab::new(self.z_min_mm, self.z_max_mm)?;
        if self.ankle_anterior_y_mm < self.calf_anterior_y_mm {
            return Err(OpError::invalid_parameter(
                "afo.ankle_anterior_y_mm",
                "ankle_anterior_y_mm must be >= calf_anterior_y_mm for monotone transition",
            ));
        }
        if self.ankle_z_hi_mm <= self.ankle_z_lo_mm {
            return Err(OpError::invalid_parameter(
                "afo.ankle_z_hi_mm",
                "ankle_z_hi_mm must be > ankle_z_lo_mm",
            ));
        }
        if self.footplate_z_mm <= self.z_min_mm {
            return Err(OpError::invalid_parameter(
                "afo.footplate_z_mm",
                "footplate_z_mm must be > z_min_mm",
            ));
        }
        if self.trim_fillet_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "afo.trim_fillet_mm",
                "trim_fillet_mm must be >= 0 mm",
            ));
        }
        Ok(())
    }

    /// Returns an expanded trim configuration suitable for the outer rigid AFO shell.
    pub fn expanded_for_shell(&self, extra_clearance_and_wall_mm: f64) -> OpResult<Self> {
        if !extra_clearance_and_wall_mm.is_finite() || extra_clearance_and_wall_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "extra_clearance_and_wall_mm",
                "expansion margin must be finite and >= 0 mm",
            ));
        }
        let expanded = Self {
            z_min_mm: self.z_min_mm - extra_clearance_and_wall_mm,
            footplate_max_y_mm: self.footplate_max_y_mm + extra_clearance_and_wall_mm,
            ..*self
        };
        expanded.validate()?;
        Ok(expanded)
    }
}

/// Implicit solid envelope (`<= 0` inside retained AFO trimline) with exact conservative intervals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AfoTrimEnvelope {
    config: AfoTrimConfig,
    z_slab: AxialZSlab,
    inv_ankle_dz: f64,
}

impl AfoTrimEnvelope {
    /// Builds and validates a posterior-leaf [`AfoTrimEnvelope`].
    pub fn new(config: AfoTrimConfig) -> OpResult<Self> {
        config.validate()?;
        let z_slab = AxialZSlab::new(config.z_min_mm, config.z_max_mm)?;
        let inv_ankle_dz = 1.0 / (config.ankle_z_hi_mm - config.ankle_z_lo_mm);
        Ok(Self {
            config,
            z_slab,
            inv_ankle_dz,
        })
    }

    pub const fn config(&self) -> &AfoTrimConfig {
        &self.config
    }

    #[inline]
    fn calf_y_cut(&self, z: f64) -> f64 {
        let t = ((z - self.config.ankle_z_lo_mm) * self.inv_ankle_dz).clamp(0.0, 1.0);
        let s = math3d::smoothstep5(t);
        self.config.ankle_anterior_y_mm * (1.0 - s) + self.config.calf_anterior_y_mm * s
    }
}

impl ScalarField for AfoTrimEnvelope {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        let d_calf = p.y - self.calf_y_cut(p.z);
        let d_foot = (p.z - self.config.footplate_z_mm).max(p.y - self.config.footplate_max_y_mm);
        let trim = smooth_min(d_calf, d_foot, self.config.trim_fillet_mm);
        trim.max(self.z_slab.eval(p))
    }
}

impl IntervalField for AfoTrimEnvelope {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        // calf_y_cut(z) is monotonically non-increasing in z.
        let calf_lo = min.y - self.calf_y_cut(min.z);
        let calf_hi = max.y - self.calf_y_cut(max.z);

        let foot_lo =
            (min.z - self.config.footplate_z_mm).max(min.y - self.config.footplate_max_y_mm);
        let foot_hi =
            (max.z - self.config.footplate_z_mm).max(max.y - self.config.footplate_max_y_mm);

        let trim_lo = smooth_min(calf_lo, foot_lo, self.config.trim_fillet_mm);
        let trim_hi = smooth_min(calf_hi, foot_hi, self.config.trim_fillet_mm);

        let (z_lo, z_hi) = self.z_slab.eval_interval(min, max);
        (trim_lo.max(z_lo), trim_hi.max(z_hi))
    }
}

impl BatchIntervalField for AfoTrimEnvelope {}

/// Exact 1-Lipschitz distance to orthogonal vertical planes `x = k*pitch` or `y = k*pitch`,
/// offset by `-half_width_mm` (`<= 0` inside vertical ribs/flutes; `0 deg` FFF overhang).
#[inline]
fn eval_vertical_xy_grid(p: Point3<f64>, pitch_mm: f64, half_width_mm: f64) -> f64 {
    let dx = (p.x - pitch_mm * (p.x / pitch_mm).round()).abs() - half_width_mm;
    let dy = (p.y - pitch_mm * (p.y / pitch_mm).round()).abs() - half_width_mm;
    dx.min(dy)
}

#[inline]
fn eval_vertical_xy_grid_interval(
    min: Point3<f64>,
    max: Point3<f64>,
    pitch_mm: f64,
    half_width_mm: f64,
) -> (f64, f64) {
    let cx = 0.5 * (min.x + max.x);
    let cy = 0.5 * (min.y + max.y);
    let half_diag_xy = 0.5 * (max.x - min.x).hypot(max.y - min.y);
    let val = eval_vertical_xy_grid(Point3::new(cx, cy, 0.0), pitch_mm, half_width_mm);
    (val - half_diag_xy, val + half_diag_xy)
}

#[inline]
fn eval_sagittal_channels(
    p: Point3<f64>,
    center_x_mm: f64,
    half_span_x_mm: f64,
    pitch_mm: f64,
    half_width_mm: f64,
) -> f64 {
    let rx = p.x - center_x_mm;
    let periodic = (rx - pitch_mm * (rx / pitch_mm).round()).abs() - half_width_mm;
    periodic.max(rx.abs() - half_span_x_mm)
}

#[inline]
fn eval_sagittal_channels_interval(
    min: Point3<f64>,
    max: Point3<f64>,
    center_x_mm: f64,
    half_span_x_mm: f64,
    pitch_mm: f64,
    half_width_mm: f64,
) -> (f64, f64) {
    let cx = 0.5 * (min.x + max.x);
    let hx = 0.5 * (max.x - min.x);
    let val = eval_sagittal_channels(
        Point3::new(cx, 0.0, 0.0),
        center_x_mm,
        half_span_x_mm,
        pitch_mm,
        half_width_mm,
    );
    (val - hx, val + hx)
}

/// Configuration for [`AfoLinerField`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AfoLinerConfig {
    /// Compliant liner radial wall thickness (`mm`).
    pub liner_thickness_mm: f64,
    /// Inner comfort membrane thickness against skin (`mm`, `0.0` or `>= 0.4 mm`).
    pub inner_skin_mm: f64,
    /// Outer sealing membrane thickness (`mm`, `0.0` for open-channel mode or `>= 0.4 mm`).
    pub outer_skin_mm: f64,
    /// Smooth-min fillet radius blending lattice struts into comfort skins (`mm`).
    pub skin_fillet_mm: f64,
    /// Optional solid perimeter comfort binding width along `trim = 0` (`mm`, `0.0` default for open drainage).
    pub trim_border_mm: f64,
    /// Pitch of internal vertical flush flutes carved through the outer core (`mm`, `0.0` if disabled).
    pub flush_flute_pitch_mm: f64,
    /// Half-width of internal vertical flush flutes (`mm`, `0.0` to disable).
    pub flush_flute_half_width_mm: f64,
    /// X-axis symmetry center for bounded outer sagittal wash channels (`mm`).
    pub outer_wash_channel_center_x_mm: f64,
    /// Half-span along X around `outer_wash_channel_center_x_mm` within which wash channels are carved (`mm`).
    pub outer_wash_channel_half_span_x_mm: f64,
    /// Pitch of outer sagittal open wash channels along X (`mm`, `0.0` if disabled).
    pub outer_wash_channel_pitch_mm: f64,
    /// Half-width of outer sagittal open wash channels along X (`mm`, `0.0` to keep outer skin solid).
    pub outer_wash_channel_half_width_mm: f64,
    /// Posterior-leaf trimline configuration.
    pub trim: AfoTrimConfig,
}

impl AfoLinerConfig {
    /// Builds a validated [`AfoLinerConfig`] with FFF-printable skins cleanly within `liner_thickness_mm`.
    pub fn new(
        liner_thickness_mm: f64,
        inner_skin_mm: f64,
        outer_skin_mm: f64,
        skin_fillet_mm: f64,
        trim: AfoTrimConfig,
    ) -> OpResult<Self> {
        let cfg = Self {
            liner_thickness_mm,
            inner_skin_mm,
            outer_skin_mm,
            skin_fillet_mm,
            trim_border_mm: 0.0,
            flush_flute_pitch_mm: 0.0,
            flush_flute_half_width_mm: 0.0,
            outer_wash_channel_center_x_mm: 0.0,
            outer_wash_channel_half_span_x_mm: 0.0,
            outer_wash_channel_pitch_mm: 0.0,
            outer_wash_channel_half_width_mm: 0.0,
            trim,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Sets the solid TPU trimline border width (`mm`) and re-validates.
    pub fn with_trim_border(mut self, trim_border_mm: f64) -> OpResult<Self> {
        self.trim_border_mm = trim_border_mm;
        self.validate()?;
        Ok(self)
    }

    /// Enables internal orthogonal vertical flush flutes (`0 deg` overhang) and re-validates.
    pub fn with_internal_flush_flutes(
        mut self,
        pitch_mm: f64,
        half_width_mm: f64,
    ) -> OpResult<Self> {
        self.flush_flute_pitch_mm = pitch_mm;
        self.flush_flute_half_width_mm = half_width_mm;
        self.validate()?;
        Ok(self)
    }

    /// Enables bounded outer sagittal open wash channels (`0 deg` overhang) and re-validates.
    pub fn with_outer_sagittal_wash_channels(
        mut self,
        center_x_mm: f64,
        half_span_x_mm: f64,
        pitch_mm: f64,
        half_width_mm: f64,
    ) -> OpResult<Self> {
        self.outer_wash_channel_center_x_mm = center_x_mm;
        self.outer_wash_channel_half_span_x_mm = half_span_x_mm;
        self.outer_wash_channel_pitch_mm = pitch_mm;
        self.outer_wash_channel_half_width_mm = half_width_mm;
        self.validate()?;
        Ok(self)
    }

    /// Validates skin thicknesses, core clearance, perimeter border, flush flutes, wash channels, and trim bounds.
    pub fn validate(&self) -> OpResult<()> {
        if !self.liner_thickness_mm.is_finite() || self.liner_thickness_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "liner_thickness_mm",
                "AFO liner_thickness_mm must be finite and > 0 mm",
            ));
        }
        for (name, val) in [
            ("inner_skin_mm", self.inner_skin_mm),
            ("outer_skin_mm", self.outer_skin_mm),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(OpError::invalid_parameter(
                    name,
                    "skin thickness must be finite and >= 0 mm",
                ));
            }
            if val > 0.0 && val < 0.4 {
                return Err(OpError::invalid_parameter(
                    name,
                    format!("enabled skin thickness must be >= 0.4 mm, got {val}"),
                ));
            }
        }
        if self.inner_skin_mm + self.outer_skin_mm >= self.liner_thickness_mm - 0.5 {
            return Err(OpError::invalid_parameter(
                "skin_thickness",
                format!(
                    "inner_skin_mm ({}) + outer_skin_mm ({}) leaves < 0.5 mm lattice core inside liner_thickness_mm ({})",
                    self.inner_skin_mm, self.outer_skin_mm, self.liner_thickness_mm
                ),
            ));
        }
        if !self.skin_fillet_mm.is_finite() || self.skin_fillet_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "skin_fillet_mm",
                "skin_fillet_mm must be finite and >= 0 mm",
            ));
        }
        if !self.trim_border_mm.is_finite() || self.trim_border_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "trim_border_mm",
                "trim_border_mm must be finite and >= 0 mm",
            ));
        }
        if !self.flush_flute_pitch_mm.is_finite()
            || !self.flush_flute_half_width_mm.is_finite()
            || self.flush_flute_pitch_mm < 0.0
            || self.flush_flute_half_width_mm < 0.0
        {
            return Err(OpError::invalid_parameter(
                "flush_flute",
                "flush_flute_pitch_mm and flush_flute_half_width_mm must be finite and >= 0 mm",
            ));
        }
        if self.flush_flute_half_width_mm > 0.0 {
            if self.flush_flute_pitch_mm < 4.0 {
                return Err(OpError::invalid_parameter(
                    "flush_flute_pitch_mm",
                    "flush_flute_pitch_mm must be >= 4.0 mm when flush flutes are enabled",
                ));
            }
            if self.flush_flute_half_width_mm >= 0.35 * self.flush_flute_pitch_mm {
                return Err(OpError::invalid_parameter(
                    "flush_flute_half_width_mm",
                    format!(
                        "flush_flute_half_width_mm ({:.2}) must be < 0.35 * flush_flute_pitch_mm ({:.2})",
                        self.flush_flute_half_width_mm,
                        0.35 * self.flush_flute_pitch_mm
                    ),
                ));
            }
        }
        if !self.outer_wash_channel_center_x_mm.is_finite()
            || !self.outer_wash_channel_half_span_x_mm.is_finite()
            || !self.outer_wash_channel_pitch_mm.is_finite()
            || !self.outer_wash_channel_half_width_mm.is_finite()
            || self.outer_wash_channel_half_span_x_mm < 0.0
            || self.outer_wash_channel_pitch_mm < 0.0
            || self.outer_wash_channel_half_width_mm < 0.0
        {
            return Err(OpError::invalid_parameter(
                "outer_wash_channel",
                "outer_wash_channel parameters must be finite and non-negative spans/pitches/widths",
            ));
        }
        if self.outer_wash_channel_half_width_mm > 0.0 {
            if self.outer_wash_channel_pitch_mm < 4.0 {
                return Err(OpError::invalid_parameter(
                    "outer_wash_channel_pitch_mm",
                    "outer_wash_channel_pitch_mm must be >= 4.0 mm when wash channels are enabled",
                ));
            }
            if self.outer_wash_channel_half_width_mm >= 0.35 * self.outer_wash_channel_pitch_mm {
                return Err(OpError::invalid_parameter(
                    "outer_wash_channel_half_width_mm",
                    format!(
                        "outer_wash_channel_half_width_mm ({:.2}) must be < 0.35 * outer_wash_channel_pitch_mm ({:.2})",
                        self.outer_wash_channel_half_width_mm,
                        0.35 * self.outer_wash_channel_pitch_mm
                    ),
                ));
            }
            if self.outer_wash_channel_half_span_x_mm < self.outer_wash_channel_half_width_mm {
                return Err(OpError::invalid_parameter(
                    "outer_wash_channel_half_span_x_mm",
                    "outer_wash_channel_half_span_x_mm must be >= outer_wash_channel_half_width_mm when wash channels are enabled",
                ));
            }
        }
        self.trim.validate()
    }
}

/// Posterior-leaf TPU lattice AFO liner wrapped outward around a rectified neutral foot-ankle scan.
///
/// Supports both closed-skin washable drainage (`flush_flute_half_width_mm > 0`) and
/// open-cell bounded sagittal wash channels (`outer_wash_channel_half_width_mm > 0`).
#[derive(Debug, Clone)]
pub struct AfoLinerField<S, L> {
    limb_sdf: S,
    lattice: L,
    config: AfoLinerConfig,
    trim: AfoTrimEnvelope,
}

impl<S: IntervalField, L: IntervalField> AfoLinerField<S, L> {
    /// Constructs and validates an [`AfoLinerField`].
    pub fn new(limb_sdf: S, lattice: L, config: AfoLinerConfig) -> OpResult<Self> {
        config.validate()?;
        let trim = AfoTrimEnvelope::new(config.trim)?;
        Ok(Self {
            limb_sdf,
            lattice,
            config,
            trim,
        })
    }

    pub fn limb_sdf(&self) -> &S {
        &self.limb_sdf
    }

    pub fn lattice(&self) -> &L {
        &self.lattice
    }

    pub const fn config(&self) -> &AfoLinerConfig {
        &self.config
    }

    pub const fn trim(&self) -> &AfoTrimEnvelope {
        &self.trim
    }

    #[inline]
    fn eval_core(&self, p: Point3<f64>, limb_d: f64, trim_val: f64, lattice_val: f64) -> f64 {
        let t = self.config.liner_thickness_mm;
        let k = self.config.skin_fillet_mm;
        let mut core = lattice_val;
        if self.config.inner_skin_mm > 0.0 {
            core = smooth_min(core, limb_d - self.config.inner_skin_mm, k);
        }
        if self.config.outer_skin_mm > 0.0 {
            let outer_hs = (t - self.config.outer_skin_mm) - limb_d;
            core = smooth_min(core, outer_hs, k);
        }
        if self.config.trim_border_mm > 0.0 {
            let border_sdf = -trim_val - self.config.trim_border_mm;
            core = smooth_min(core, border_sdf, 0.75_f64.min(k));
        }
        if self.config.flush_flute_half_width_mm > 0.0 && self.config.outer_skin_mm > 0.0 {
            let d_lo = (self.config.inner_skin_mm + 0.10).min(t - self.config.outer_skin_mm - 0.5);
            let d_hi = t - self.config.outer_skin_mm;
            if d_hi > d_lo {
                let d_mid = 0.5 * (d_lo + d_hi);
                let d_half = 0.5 * (d_hi - d_lo);
                let radial_band = (limb_d - d_mid).abs() - d_half;
                let grid_sdf = eval_vertical_xy_grid(
                    p,
                    self.config.flush_flute_pitch_mm,
                    self.config.flush_flute_half_width_mm,
                );
                let flute_sdf = grid_sdf.max(radial_band);
                core = smooth_max(core, -flute_sdf, 0.30);
            }
        }
        if self.config.outer_wash_channel_half_width_mm > 0.0 {
            let d_lo = (self.config.inner_skin_mm + 0.10).min(t - self.config.outer_skin_mm - 0.5);
            let ch_grid = eval_sagittal_channels(
                p,
                self.config.outer_wash_channel_center_x_mm,
                self.config.outer_wash_channel_half_span_x_mm,
                self.config.outer_wash_channel_pitch_mm,
                self.config.outer_wash_channel_half_width_mm,
            );
            let ch_sdf = ch_grid.max(d_lo - limb_d);
            core = smooth_max(core, -ch_sdf, 0.30);
        }
        core
    }
}

impl<S: IntervalField, L: IntervalField> ScalarField for AfoLinerField<S, L> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        let d = self.limb_sdf.eval(p);
        if !d.is_finite() {
            return f64::NAN;
        }
        let trim_val = self.trim.eval(p);
        let shell = (-d).max(d - self.config.liner_thickness_mm);
        let env = shell.max(trim_val);
        if !env.is_finite() || env > 0.0 {
            return env;
        }
        let lat = self.lattice.eval(p);
        if !lat.is_finite() {
            return f64::NAN;
        }
        env.max(self.eval_core(p, d, trim_val, lat))
    }

    fn eval_slice_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) {
        out.clear();
        out.resize(points.len(), 0.0);

        let mut active_indices = Vec::new();
        let mut active_points = Vec::new();
        let mut active_d = Vec::new();
        let mut active_trim = Vec::new();
        let mut active_env = Vec::new();

        for (i, &p) in points.iter().enumerate() {
            let d = self.limb_sdf.eval(p);
            if !d.is_finite() {
                out[i] = f64::NAN;
                continue;
            }
            let trim_val = self.trim.eval(p);
            let shell = (-d).max(d - self.config.liner_thickness_mm);
            let env = shell.max(trim_val);
            if !env.is_finite() || env > 0.0 {
                out[i] = env;
                continue;
            }
            active_indices.push(i);
            active_points.push(p);
            active_d.push(d);
            active_trim.push(trim_val);
            active_env.push(env);
        }

        if !active_points.is_empty() {
            let mut lat_vals = Vec::with_capacity(active_points.len());
            self.lattice.eval_slice_into(&active_points, &mut lat_vals);
            for (((idx, d), (trim_val, env)), lat) in active_indices
                .into_iter()
                .zip(active_d)
                .zip(active_trim.into_iter().zip(active_env))
                .zip(lat_vals)
            {
                if !lat.is_finite() {
                    out[idx] = f64::NAN;
                } else {
                    out[idx] = env.max(self.eval_core(points[idx], d, trim_val, lat));
                }
            }
        }
    }
}

impl<S: IntervalField, L: IntervalField> IntervalField for AfoLinerField<S, L> {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        let (t_lo, t_hi) = self.trim.eval_interval(min, max);
        if !t_lo.is_finite() || !t_hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }

        let (d_lo, d_hi) = self.limb_sdf.eval_interval(min, max);
        if !d_lo.is_finite() || !d_hi.is_finite() || d_lo > d_hi {
            return (f64::NAN, f64::NAN);
        }

        let t = self.config.liner_thickness_mm;
        let half_t = 0.5 * t;
        let (s_lo, s_hi) = band_interval(d_lo, d_hi, half_t, half_t);
        let env_lo = s_lo.max(t_lo);
        let env_hi = s_hi.max(t_hi);
        if env_lo > 0.0 {
            return (env_lo, env_hi);
        }

        let (mut c_lo, mut c_hi) = self.lattice.eval_interval(min, max);
        if !c_lo.is_finite() || !c_hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let k = self.config.skin_fillet_mm;
        if self.config.inner_skin_mm > 0.0 {
            c_lo = smooth_min(c_lo, d_lo - self.config.inner_skin_mm, k);
            c_hi = smooth_min(c_hi, d_hi - self.config.inner_skin_mm, k);
        }
        if self.config.outer_skin_mm > 0.0 {
            let out_lo = (t - self.config.outer_skin_mm) - d_hi;
            let out_hi = (t - self.config.outer_skin_mm) - d_lo;
            c_lo = smooth_min(c_lo, out_lo, k);
            c_hi = smooth_min(c_hi, out_hi, k);
        }
        if self.config.trim_border_mm > 0.0 {
            let b_lo = -t_hi - self.config.trim_border_mm;
            let b_hi = -t_lo - self.config.trim_border_mm;
            let bk = 0.75_f64.min(k);
            c_lo = smooth_min(c_lo, b_lo, bk);
            c_hi = smooth_min(c_hi, b_hi, bk);
        }
        if self.config.flush_flute_half_width_mm > 0.0 && self.config.outer_skin_mm > 0.0 {
            let d_lo_band =
                (self.config.inner_skin_mm + 0.10).min(t - self.config.outer_skin_mm - 0.5);
            let d_hi_band = t - self.config.outer_skin_mm;
            if d_hi_band > d_lo_band {
                let d_mid = 0.5 * (d_lo_band + d_hi_band);
                let d_half = 0.5 * (d_hi_band - d_lo_band);
                let (rb_lo, rb_hi) = band_interval(d_lo, d_hi, d_mid, d_half);
                let (g_lo, g_hi) = eval_vertical_xy_grid_interval(
                    min,
                    max,
                    self.config.flush_flute_pitch_mm,
                    self.config.flush_flute_half_width_mm,
                );
                let flute_lo = g_lo.max(rb_lo);
                let flute_hi = g_hi.max(rb_hi);
                c_lo = smooth_max(c_lo, -flute_hi, 0.30);
                c_hi = smooth_max(c_hi, -flute_lo, 0.30);
            }
        }
        if self.config.outer_wash_channel_half_width_mm > 0.0 {
            let d_lo_band =
                (self.config.inner_skin_mm + 0.10).min(t - self.config.outer_skin_mm - 0.5);
            let (g_lo, g_hi) = eval_sagittal_channels_interval(
                min,
                max,
                self.config.outer_wash_channel_center_x_mm,
                self.config.outer_wash_channel_half_span_x_mm,
                self.config.outer_wash_channel_pitch_mm,
                self.config.outer_wash_channel_half_width_mm,
            );
            let ch_lo = g_lo.max(d_lo_band - d_hi);
            let ch_hi = g_hi.max(d_lo_band - d_lo);
            c_lo = smooth_max(c_lo, -ch_hi, 0.30);
            c_hi = smooth_max(c_hi, -ch_lo, 0.30);
        }
        (env_lo.max(c_lo), env_hi.max(c_hi))
    }
}

impl<S: IntervalField, L: BatchIntervalField> BatchIntervalField for AfoLinerField<S, L> {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        out.clear();
        out.resize(points.len(), 0.0);

        let mut active_indices = Vec::new();
        let mut active_points = Vec::new();
        let mut active_d = Vec::new();
        let mut active_trim = Vec::new();
        let mut active_env = Vec::new();

        for (i, &p) in points.iter().enumerate() {
            let d = self.limb_sdf.eval(p);
            if !d.is_finite() {
                return Err(OpError::SdfError(format!(
                    "non-finite limb SDF in AfoLinerField at {p:?}"
                )));
            }
            let trim_val = self.trim.eval(p);
            let shell = (-d).max(d - self.config.liner_thickness_mm);
            let env = shell.max(trim_val);
            if !env.is_finite() {
                return Err(OpError::SdfError(format!(
                    "non-finite trim SDF in AfoLinerField at {p:?}"
                )));
            }
            if env > 0.0 {
                out[i] = env;
            } else {
                active_indices.push(i);
                active_points.push(p);
                active_d.push(d);
                active_trim.push(trim_val);
                active_env.push(env);
            }
        }

        if !active_points.is_empty() {
            let mut lat_vals = Vec::with_capacity(active_points.len());
            self.lattice.eval_batch_into(&active_points, &mut lat_vals)?;
            for (((idx, d), (trim_val, env)), lat) in active_indices
                .into_iter()
                .zip(active_d)
                .zip(active_trim.into_iter().zip(active_env))
                .zip(lat_vals)
            {
                out[idx] = env.max(self.eval_core(points[idx], d, trim_val, lat));
            }
        }
        Ok(())
    }
}

/// Configuration for [`AfoRigidShellField`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AfoRigidShellConfig {
    /// Inner liner wall thickness (`mm`).
    pub liner_thickness_mm: f64,
    /// Radial/plantar mating clearance between TPU liner outer face and rigid AFO shell (`mm`).
    pub nominal_radial_clearance_mm: f64,
    /// Structural rigid outer AFO shell wall thickness (`mm`, `>= 3.5 mm`).
    pub wall_thickness_mm: f64,
    /// Expanded posterior-leaf trimline configuration for the rigid AFO shell.
    pub trim: AfoTrimConfig,
}

impl AfoRigidShellConfig {
    /// Builds and validates a coupled rigid AFO outer shell configuration.
    pub fn new(
        liner_thickness_mm: f64,
        nominal_radial_clearance_mm: f64,
        wall_thickness_mm: f64,
        base_trim: &AfoTrimConfig,
    ) -> OpResult<Self> {
        let trim = base_trim.expanded_for_shell(nominal_radial_clearance_mm + wall_thickness_mm + 2.0)?;
        let cfg = Self {
            liner_thickness_mm,
            nominal_radial_clearance_mm,
            wall_thickness_mm,
            trim,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates clearances, wall thickness, and trim bounds.
    pub fn validate(&self) -> OpResult<()> {
        if !self.liner_thickness_mm.is_finite() || self.liner_thickness_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "liner_thickness_mm",
                "liner_thickness_mm must be finite and > 0 mm",
            ));
        }
        if !self.nominal_radial_clearance_mm.is_finite() || self.nominal_radial_clearance_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "nominal_radial_clearance_mm",
                "nominal_radial_clearance_mm must be finite and > 0 mm",
            ));
        }
        if !self.wall_thickness_mm.is_finite() || !(3.5..=8.0).contains(&self.wall_thickness_mm) {
            return Err(OpError::invalid_parameter(
                "wall_thickness_mm",
                "AFO rigid outer shell wall_thickness_mm must be within [3.5, 8.0] mm",
            ));
        }
        self.trim.validate()
    }
}

/// Coupled rigid posterior-leaf AFO outer shell (no prosthetic pyramid pylon mount).
#[derive(Debug, Clone)]
pub struct AfoRigidShellField<S> {
    limb_sdf: S,
    config: AfoRigidShellConfig,
    trim: AfoTrimEnvelope,
    socket_inner_offset_mm: f64,
}

impl<S: IntervalField> AfoRigidShellField<S> {
    /// Constructs and validates an [`AfoRigidShellField`].
    pub fn new(limb_sdf: S, config: AfoRigidShellConfig) -> OpResult<Self> {
        config.validate()?;
        let trim = AfoTrimEnvelope::new(config.trim)?;
        let socket_inner_offset_mm =
            config.liner_thickness_mm + config.nominal_radial_clearance_mm;
        Ok(Self {
            limb_sdf,
            config,
            trim,
            socket_inner_offset_mm,
        })
    }

    pub const fn config(&self) -> &AfoRigidShellConfig {
        &self.config
    }

    pub const fn trim(&self) -> &AfoTrimEnvelope {
        &self.trim
    }
}

impl<S: IntervalField> ScalarField for AfoRigidShellField<S> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        let d = self.limb_sdf.eval(p);
        if !d.is_finite() {
            return f64::NAN;
        }
        let s_in = d - self.socket_inner_offset_mm;
        let shell = (-s_in).max(s_in - self.config.wall_thickness_mm);
        shell.max(self.trim.eval(p))
    }
}

impl<S: IntervalField> IntervalField for AfoRigidShellField<S> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        let (t_lo, t_hi) = self.trim.eval_interval(min, max);
        if !t_lo.is_finite() || !t_hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }

        let (d_lo, d_hi) = self.limb_sdf.eval_interval(min, max);
        if !d_lo.is_finite() || !d_hi.is_finite() || d_lo > d_hi {
            return (f64::NAN, f64::NAN);
        }

        let r0 = self.socket_inner_offset_mm;
        let r1 = r0 + self.config.wall_thickness_mm;
        let mid = 0.5 * (r0 + r1);
        let half_w = 0.5 * self.config.wall_thickness_mm;

        let (s_lo, s_hi) = band_interval(d_lo, d_hi, mid, half_w);
        (s_lo.max(t_lo), s_hi.max(t_hi))
    }
}

impl<S: IntervalField> BatchIntervalField for AfoRigidShellField<S> {}

#[cfg(test)]
mod tests {
    use op_core::{ConstantField, DeterministicRng};
    use op_rectify::{generate_foot_ankle_mesh, MeshSdf};

    use super::*;
    use crate::blend::{BlendLatticeSpec, BlendedLatticeField, ConstantWeights};
    use crate::unit_cells::TopologyKind;

    fn assert_interval_sound<F: IntervalField>(
        field: &F,
        bmin: Point3<f64>,
        bmax: Point3<f64>,
        seed: u64,
    ) {
        let mut rng = DeterministicRng::new(seed);
        for _ in 0..80 {
            let x0 = rng.range_f64(bmin.x, bmax.x - 2.0);
            let y0 = rng.range_f64(bmin.y, bmax.y - 2.0);
            let z0 = rng.range_f64(bmin.z, bmax.z - 2.0);
            let x1 = (x0 + rng.range_f64(0.5, 18.0)).min(bmax.x);
            let y1 = (y0 + rng.range_f64(0.5, 18.0)).min(bmax.y);
            let z1 = (z0 + rng.range_f64(0.5, 18.0)).min(bmax.z);
            let lo_pt = Point3::new(x0, y0, z0);
            let hi_pt = Point3::new(x1, y1, z1);
            let (lo, hi) = field.eval_interval(lo_pt, hi_pt);
            assert!(lo.is_finite() && hi.is_finite() && lo <= hi + 1e-12);

            for _ in 0..8 {
                let px = rng.range_f64(x0, x1);
                let py = rng.range_f64(y0, y1);
                let pz = rng.range_f64(z0, z1);
                let val = field.eval(Point3::new(px, py, pz));
                assert!(val.is_finite());
                assert!(
                    lo <= val + 1e-9 && val <= hi + 1e-9,
                    "interval [{lo}, {hi}] failed to enclose eval={val} at ({px}, {py}, {pz})"
                );
            }
        }
    }

    #[test]
    fn afo_trim_envelope_and_fields_have_sound_conservative_intervals() {
        let case = generate_foot_ankle_mesh(0.0, 0.0, 220.0, 220.0, 24, 24, 7).unwrap();
        let limb_sdf = std::sync::Arc::new(MeshSdf::try_new(&case.mesh).unwrap());
        let (bmin, bmax) = limb_sdf.bounds();
        let trim_cfg = AfoTrimConfig::from_foot_bounds(bmin, bmax, 6.0, bmax.z - 22.0).unwrap();
        let trim_env = AfoTrimEnvelope::new(trim_cfg).unwrap();

        let region_min = Point3::new(bmin.x - 12.0, bmin.y - 12.0, trim_cfg.z_min_mm - 2.0);
        let region_max = Point3::new(bmax.x + 12.0, bmax.y + 12.0, trim_cfg.z_max_mm + 2.0);
        assert_interval_sound(&trim_env, region_min, region_max, 101);

        let lattice = BlendedLatticeField::new(
            BlendLatticeSpec::default(),
            ConstantWeights::pure(TopologyKind::Gyroid),
            ConstantField::new(0.35).unwrap(),
        )
        .unwrap();
        let liner_cfg = AfoLinerConfig::new(6.0, 1.2, 1.2, 1.15, trim_cfg)
            .unwrap()
            .with_internal_flush_flutes(12.0, 1.0)
            .unwrap();
        let liner =
            AfoLinerField::new(std::sync::Arc::clone(&limb_sdf), lattice.clone(), liner_cfg)
                .unwrap();
        assert_interval_sound(&liner, region_min, region_max, 202);

        let center_x = 0.5 * (bmin.x + bmax.x);
        let half_span = 0.6 * 0.5 * (bmax.x - bmin.x);
        let open_cfg = AfoLinerConfig::new(6.0, 1.2, 1.2, 1.15, trim_cfg)
            .unwrap()
            .with_internal_flush_flutes(12.0, 1.0)
            .unwrap()
            .with_outer_sagittal_wash_channels(center_x, half_span, 10.0, 1.5)
            .unwrap();
        let open_liner =
            AfoLinerField::new(std::sync::Arc::clone(&limb_sdf), lattice, open_cfg).unwrap();
        assert_interval_sound(&open_liner, region_min, region_max, 252);

        let shell_cfg = AfoRigidShellConfig::new(6.0, 0.4, 4.0, &trim_cfg).unwrap();
        let shell = AfoRigidShellField::new(limb_sdf, shell_cfg).unwrap();
        assert_interval_sound(&shell, region_min, region_max, 303);
    }
}
