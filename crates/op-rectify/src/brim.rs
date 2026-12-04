//! Proximal trimline curves, high-flexion sector tagging, and [`BrimDistanceField`]
//! for Multi-Posture Comfort Brims (`I2-008`).
//!
//! Coordinate convention: right-handed Z-up (`+Z` proximal along limb axis, `+X` lateral,
//! `-X` medial, `+Y` anterior, `-Y` posterior), strictly in millimeters (`mm`).

use std::collections::BTreeSet;
use std::f64::consts::{PI, TAU};

use nalgebra::{DMatrix, DVector, Point3};
use op_core::{
    math3d, validate_aabb, IntervalField, OpError, OpResult, ScalarField, TriMesh, Vec3,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::recipe::{parse_xyz, OpRecipe};
use crate::shell::evaluate_trimline_z;

/// Number of Fourier harmonics used for smooth periodic [`TrimlineCurve`] representation.
pub const TRIMLINE_HARMONICS: usize = 3;

/// Number of uniform azimuthal samples used to project trimline contours onto [`TrimlineCurve`].
const TRIMLINE_FIT_SAMPLES: usize = 64;

/// Number of uniform samples used to bound global trimline Z extrema.
const TRIMLINE_EXTREMA_SAMPLES: usize = 128;

/// Minimum allowed comfort brim axial transition band (`mm`).
pub const MIN_TRANSITION_BAND_MM: f64 = 20.0;
/// Maximum allowed comfort brim axial transition band (`mm`).
pub const MAX_TRANSITION_BAND_MM: f64 = 30.0;

/// Minimum allowed comfort brim relative lattice density (FFF printability floor).
pub const MIN_BRIM_DENSITY: f64 = 0.15;
/// Maximum allowed comfort brim relative lattice density.
pub const MAX_BRIM_DENSITY: f64 = 0.35;

/// Minimum allowed outward proximal flare excursion (`mm`).
pub const MIN_FLARE_MM: f64 = 1.5;
/// Maximum allowed outward proximal flare excursion (`mm`).
pub const MAX_FLARE_MM: f64 = 3.0;

/// Target compliant unit-cell family for the proximal comfort brim transition zone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum BrimTargetTopology {
    /// Compliant `<= 45 deg` re-entrant auxetic lattice for high-flexion comfort zones.
    #[default]
    ReEntrantAuxetic,
    /// Low-density compliant Gyroid TPMS sheet network.
    Gyroid,
}

/// Anatomical high-flexion sector tag around the proximal trimline circumference.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum FlexionSectorTag {
    /// Posterior popliteal crease for transtibial (TT) liners (`-Y`, azimuth `-90 deg`, half-width `45 deg`).
    PosteriorPopliteal,
    /// Anterior-medial groin / Scarpa-ischial zone for transfemoral (TF) liners (`(-X, +Y)`, azimuth `+135 deg`, half-width `50 deg`).
    AnteriorMedialGroin,
    /// Custom azimuthal flexion sector.
    Custom {
        /// Sector center azimuth around `+Z` (`deg`, `0` = `+X` lateral, `+90` = `+Y` anterior, `-90` = `-Y` posterior, `180` = `-X` medial).
        center_azimuth_deg: f64,
        /// Angular half-width (`deg`, in `(0, 180]`) over which weight tapers to `0`.
        half_width_deg: f64,
        /// Peak sector weight in `[0.0, 1.0]`.
        weight: f64,
    },
}

impl FlexionSectorTag {
    /// Returns `(center_azimuth_rad, half_width_rad, peak_weight)` after validation.
    pub fn resolved_params(self) -> OpResult<(f64, f64, f64)> {
        self.validate()?;
        Ok(self.resolved_params_unchecked())
    }

    #[inline]
    fn resolved_params_unchecked(self) -> (f64, f64, f64) {
        match self {
            Self::PosteriorPopliteal => (-90.0_f64.to_radians(), 45.0_f64.to_radians(), 1.0),
            Self::AnteriorMedialGroin => (135.0_f64.to_radians(), 50.0_f64.to_radians(), 1.0),
            Self::Custom {
                center_azimuth_deg,
                half_width_deg,
                weight,
            } => (
                center_azimuth_deg.to_radians(),
                half_width_deg.to_radians(),
                weight,
            ),
        }
    }

    /// Validates custom sector parameters.
    pub fn validate(self) -> OpResult<()> {
        if let Self::Custom {
            center_azimuth_deg,
            half_width_deg,
            weight,
        } = self
        {
            if !center_azimuth_deg.is_finite() {
                return Err(OpError::invalid_parameter(
                    "flexion_sector.center_azimuth_deg",
                    "center_azimuth_deg must be finite",
                ));
            }
            if !half_width_deg.is_finite() || half_width_deg <= 0.0 || half_width_deg > 180.0 {
                return Err(OpError::invalid_parameter(
                    "flexion_sector.half_width_deg",
                    format!(
                        "half_width_deg must be finite and in (0, 180], got {half_width_deg}"
                    ),
                ));
            }
            if !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
                return Err(OpError::invalid_parameter(
                    "flexion_sector.weight",
                    format!("sector weight must be finite and in [0.0, 1.0], got {weight}"),
                ));
            }
        }
        Ok(())
    }

    /// Evaluates the C^2-smooth sector weight in `[0.0, 1.0]` at azimuth `theta_rad`.
    #[inline]
    pub fn eval_theta(self, theta_rad: f64) -> f64 {
        let (center_rad, half_width_rad, peak) = self.resolved_params_unchecked();
        let delta = wrap_to_pi(theta_rad - center_rad).abs();
        self.eval_angular_distance(delta, half_width_rad, peak)
    }

    #[inline]
    fn eval_angular_distance(self, delta_rad: f64, half_width_rad: f64, peak: f64) -> f64 {
        let u = (delta_rad / half_width_rad).clamp(0.0, 1.0);
        peak * (1.0 - math3d::smoothstep5(u))
    }

    #[inline]
    fn eval_interval_angles(self, angular_bounds: Option<(f64, f64)>) -> (f64, f64) {
        let (center_rad, half_width_rad, peak) = self.resolved_params_unchecked();
        let (delta_min, delta_max) = match angular_bounds {
            None => (0.0, PI),
            Some((theta_lo, theta_hi)) => {
                let a_lo = theta_lo - center_rad;
                let a_hi = theta_hi - center_rad;
                let d_lo = wrap_to_pi(a_lo).abs();
                let d_hi = wrap_to_pi(a_hi).abs();
                let (has_min_pi, has_max_zero) = cos_extrema_flags(a_lo, a_hi);
                let d_min = if has_max_zero { 0.0 } else { d_lo.min(d_hi) };
                let d_max = if has_min_pi { PI } else { d_lo.max(d_hi) };
                (d_min, d_max)
            }
        };
        // Monotonically non-increasing in angular distance delta >= 0.
        let w_lo = self.eval_angular_distance(delta_max, half_width_rad, peak);
        let w_hi = self.eval_angular_distance(delta_min, half_width_rad, peak);
        (w_lo, w_hi)
    }
}

/// Validated specification for a multi-posture proximal comfort brim (`I2-008` / `I2-009`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ComfortBrimSpec {
    /// Axial transition band downward from the trimline (`mm`, in `[20.0, 30.0]`).
    #[serde(default = "default_transition_band_mm")]
    pub transition_band_mm: f64,
    /// Minimum relative lattice density at the proximal edge (`[0.15, 0.35]`).
    #[serde(default = "default_min_density")]
    pub min_density: f64,
    /// Outward proximal edge flare radial excursion (`mm`, in `[1.5, 3.0]`).
    #[serde(default = "default_flare_mm")]
    pub flare_mm: f64,
    /// Target compliant unit-cell topology in the comfort brim band.
    #[serde(default)]
    pub target_topology: BrimTargetTopology,
    /// Tagged anatomical high-flexion sectors receiving boosted compliance/topology shift.
    #[serde(default = "default_tt_flexion_sectors")]
    pub flexion_sectors: Vec<FlexionSectorTag>,
    /// Extra compliance/topology shift boost in tagged high-flexion sectors (`[0.0, 1.0]`).
    #[serde(default = "default_sector_boost")]
    pub sector_boost: f64,
}

const fn default_transition_band_mm() -> f64 {
    25.0
}

const fn default_min_density() -> f64 {
    0.18
}

const fn default_flare_mm() -> f64 {
    2.0
}

fn default_tt_flexion_sectors() -> Vec<FlexionSectorTag> {
    vec![FlexionSectorTag::PosteriorPopliteal]
}

const fn default_sector_boost() -> f64 {
    0.35
}

impl Default for ComfortBrimSpec {
    fn default() -> Self {
        Self::transtibial()
    }
}

impl ComfortBrimSpec {
    /// Default comfort brim configuration for transtibial (TT) liners (posterior popliteal sector).
    pub fn transtibial() -> Self {
        Self {
            transition_band_mm: default_transition_band_mm(),
            min_density: default_min_density(),
            flare_mm: default_flare_mm(),
            target_topology: BrimTargetTopology::ReEntrantAuxetic,
            flexion_sectors: default_tt_flexion_sectors(),
            sector_boost: default_sector_boost(),
        }
    }

    /// Default comfort brim configuration for transfemoral (TF) liners (anterior-medial groin sector).
    pub fn transfemoral() -> Self {
        Self {
            transition_band_mm: default_transition_band_mm(),
            min_density: default_min_density(),
            flare_mm: default_flare_mm(),
            target_topology: BrimTargetTopology::ReEntrantAuxetic,
            flexion_sectors: vec![FlexionSectorTag::AnteriorMedialGroin],
            sector_boost: default_sector_boost(),
        }
    }

    /// Returns a validated default [`ComfortBrimSpec`] for `"tt"`/`"transtibial_socket"` or
    /// `"tf"`/`"transfemoral_socket"`.
    pub fn for_device(device_type: &str) -> OpResult<Self> {
        match device_type {
            "tt" | "transtibial" | "transtibial_socket" => Ok(Self::transtibial()),
            "tf" | "transfemoral" | "transfemoral_socket" => Ok(Self::transfemoral()),
            other => Err(OpError::invalid_parameter(
                "device_type",
                format!(
                    "comfort brim requires transtibial or transfemoral socket device_type, got {other:?}"
                ),
            )),
        }
    }

    /// Constructs and validates a [`ComfortBrimSpec`].
    pub fn new(
        transition_band_mm: f64,
        min_density: f64,
        flare_mm: f64,
        target_topology: BrimTargetTopology,
        flexion_sectors: Vec<FlexionSectorTag>,
        sector_boost: f64,
    ) -> OpResult<Self> {
        let spec = Self {
            transition_band_mm,
            min_density,
            flare_mm,
            target_topology,
            flexion_sectors,
            sector_boost,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Validates all comfort brim parameters without silent clamping.
    pub fn validate(&self) -> OpResult<()> {
        if !self.transition_band_mm.is_finite()
            || !(MIN_TRANSITION_BAND_MM..=MAX_TRANSITION_BAND_MM).contains(&self.transition_band_mm)
        {
            return Err(OpError::invalid_parameter(
                "transition_band_mm",
                format!(
                    "transition_band_mm must be finite and in [{MIN_TRANSITION_BAND_MM}, {MAX_TRANSITION_BAND_MM}] mm, got {}",
                    self.transition_band_mm
                ),
            ));
        }
        if !self.min_density.is_finite()
            || !(MIN_BRIM_DENSITY..=MAX_BRIM_DENSITY).contains(&self.min_density)
        {
            return Err(OpError::invalid_parameter(
                "min_density",
                format!(
                    "min_density must be finite and in [{MIN_BRIM_DENSITY}, {MAX_BRIM_DENSITY}], got {}",
                    self.min_density
                ),
            ));
        }
        if !self.flare_mm.is_finite() || !(MIN_FLARE_MM..=MAX_FLARE_MM).contains(&self.flare_mm) {
            return Err(OpError::invalid_parameter(
                "flare_mm",
                format!(
                    "flare_mm must be finite and in [{MIN_FLARE_MM}, {MAX_FLARE_MM}] mm, got {}",
                    self.flare_mm
                ),
            ));
        }
        if !self.sector_boost.is_finite() || !(0.0..=1.0).contains(&self.sector_boost) {
            return Err(OpError::invalid_parameter(
                "sector_boost",
                format!(
                    "sector_boost must be finite and in [0.0, 1.0], got {}",
                    self.sector_boost
                ),
            ));
        }
        for tag in &self.flexion_sectors {
            tag.validate()?;
        }
        Ok(())
    }

    /// Evaluates the combined flexion-sector weight in `[0.0, 1.0]` at `(x, y)` around `center_xy`.
    #[inline]
    pub fn eval_flexion_weight_xy(&self, x: f64, y: f64, center_xy: [f64; 2]) -> f64 {
        if self.flexion_sectors.is_empty() {
            return 0.0;
        }
        let dx = x - center_xy[0];
        let dy = y - center_xy[1];
        let theta = if dx.hypot(dy) < 1e-12 {
            0.0
        } else {
            dy.atan2(dx)
        };
        let mut complement = 1.0;
        for &tag in &self.flexion_sectors {
            let w = tag.eval_theta(theta).clamp(0.0, 1.0);
            complement *= 1.0 - w;
        }
        (1.0 - complement).clamp(0.0, 1.0)
    }

    /// Evaluates exact conservative `(min, max)` bounds of the combined flexion-sector weight over an XY box.
    #[inline]
    pub fn eval_flexion_weight_interval_xy(
        &self,
        x_lo: f64,
        x_hi: f64,
        y_lo: f64,
        y_hi: f64,
        center_xy: [f64; 2],
    ) -> (f64, f64) {
        if self.flexion_sectors.is_empty() {
            return (0.0, 0.0);
        }
        let angular_bounds = aabb_angular_bounds(x_lo, x_hi, y_lo, y_hi, center_xy);
        let mut comp_at_max = 1.0;
        let mut comp_at_min = 1.0;
        for &tag in &self.flexion_sectors {
            let (w_lo, w_hi) = tag.eval_interval_angles(angular_bounds);
            comp_at_min *= 1.0 - w_lo.clamp(0.0, 1.0);
            comp_at_max *= 1.0 - w_hi.clamp(0.0, 1.0);
        }
        let min_w = (1.0 - comp_at_min).clamp(0.0, 1.0);
        let max_w = (1.0 - comp_at_max).clamp(0.0, 1.0);
        (min_w.min(max_w), min_w.max(max_w))
    }
}

/// Smooth `C^infinity` periodic azimuthal trimline curve `z_trim(theta)` represented as a
/// low-order trigonometric polynomial around `center_xy`:
///
/// `z_trim(theta) = a0 + sum_{k=1..=3} (a_k * cos(k * theta) + b_k * sin(k * theta))`.
///
/// Evaluated algebraically from normalized `(x - cx)/r, (y - cy)/r` with branch-cut-free
/// conservative interval bounds over any 3D AABB (including boxes containing `(cx, cy)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct TrimlineCurve {
    /// Limb shaft reference center `[cx, cy]` (`mm`).
    pub center_xy: [f64; 2],
    /// Mean azimuthal trimline height `a0` (`mm`).
    pub a0: f64,
    /// Fourier cosine/sine coefficients `[(a_k, b_k); 3]` for harmonics `k = 1, 2, 3` (`mm`).
    pub harmonics: [[f64; 2]; TRIMLINE_HARMONICS],
    /// Conservative global minimum `z_trim(theta)` across all `theta` (`mm`).
    pub global_min_z_mm: f64,
    /// Conservative global maximum `z_trim(theta)` across all `theta` (`mm`).
    pub global_max_z_mm: f64,
    /// Analytical upper bound on `max_theta |dz_trim / dtheta|` (`mm/rad`).
    pub max_angular_slope_mm_per_rad: f64,
}

impl TrimlineCurve {
    /// Constructs a constant-height horizontal trimline `z_trim(theta) = z_mm`.
    pub fn constant(z_mm: f64, center_xy: (f64, f64)) -> OpResult<Self> {
        Self::from_harmonics(center_xy, z_mm, [[0.0, 0.0]; TRIMLINE_HARMONICS])
    }

    /// Constructs a [`TrimlineCurve`] directly from Fourier coefficients `a0` and `[(a_k, b_k); 3]`.
    pub fn from_harmonics(
        center_xy: (f64, f64),
        a0: f64,
        harmonics: [[f64; 2]; TRIMLINE_HARMONICS],
    ) -> OpResult<Self> {
        if !center_xy.0.is_finite() || !center_xy.1.is_finite() {
            return Err(OpError::invalid_parameter(
                "center_xy",
                "trimline center_xy must be finite",
            ));
        }
        if !a0.is_finite() {
            return Err(OpError::invalid_parameter(
                "a0",
                "trimline mean height a0 must be finite",
            ));
        }
        for (idx, [ak, bk]) in harmonics.iter().enumerate() {
            if !ak.is_finite() || !bk.is_finite() {
                return Err(OpError::invalid_parameter(
                    "harmonics",
                    format!("harmonic {} coefficients must be finite", idx + 1),
                ));
            }
        }

        let mut amp_sum = 0.0;
        let mut slope_bound = 0.0;
        let mut second_deriv_bound = 0.0;
        for (i, &[ak, bk]) in harmonics.iter().enumerate() {
            let k = (i + 1) as f64;
            let amp = ak.hypot(bk);
            amp_sum += amp;
            slope_bound += k * amp;
            second_deriv_bound += k * k * amp;
        }

        let env_lo = a0 - amp_sum;
        let env_hi = a0 + amp_sum;
        let mut sample_min = f64::INFINITY;
        let mut sample_max = f64::NEG_INFINITY;
        for j in 0..TRIMLINE_EXTREMA_SAMPLES {
            let theta = TAU * (j as f64) / (TRIMLINE_EXTREMA_SAMPLES as f64);
            let mut z = a0;
            for (i, &[ak, bk]) in harmonics.iter().enumerate() {
                let k = (i + 1) as f64;
                let ang = k * theta;
                z += ak * ang.cos() + bk * ang.sin();
            }
            sample_min = sample_min.min(z);
            sample_max = sample_max.max(z);
        }

        let h = TAU / (TRIMLINE_EXTREMA_SAMPLES as f64);
        let taylor_err = 0.5 * second_deriv_bound * (0.5 * h) * (0.5 * h);
        let pad = 1e-11;
        let global_min_z_mm = (sample_min - taylor_err).max(env_lo) - pad;
        let global_max_z_mm = (sample_max + taylor_err).min(env_hi) + pad;

        Ok(Self {
            center_xy: [center_xy.0, center_xy.1],
            a0,
            harmonics,
            global_min_z_mm,
            global_max_z_mm,
            max_angular_slope_mm_per_rad: slope_bound,
        })
    }

    /// Constructs a smooth periodic [`TrimlineCurve`] from cardinal quadrant heights (`mm`).
    pub fn from_quadrants(
        center_xy: (f64, f64),
        anterior_z_mm: f64,
        posterior_z_mm: f64,
        medial_z_mm: f64,
        lateral_z_mm: f64,
    ) -> OpResult<Self> {
        for (name, v) in [
            ("anterior_z_mm", anterior_z_mm),
            ("posterior_z_mm", posterior_z_mm),
            ("medial_z_mm", medial_z_mm),
            ("lateral_z_mm", lateral_z_mm),
        ] {
            if !v.is_finite() {
                return Err(OpError::invalid_parameter(
                    name,
                    "trimline quadrant Z must be finite",
                ));
            }
        }
        let val = serde_json::json!({
            "anterior_z_mm": anterior_z_mm,
            "posterior_z_mm": posterior_z_mm,
            "medial_z_mm": medial_z_mm,
            "lateral_z_mm": lateral_z_mm,
            "points": [],
        });
        Self::from_trimline_value(&val, center_xy, anterior_z_mm)
    }

    /// Constructs a smooth periodic [`TrimlineCurve`] from at least 3 custom 3D control points.
    pub fn from_control_points(points: &[Point3<f64>], center_xy: (f64, f64)) -> OpResult<Self> {
        if !center_xy.0.is_finite() || !center_xy.1.is_finite() {
            return Err(OpError::invalid_parameter(
                "center_xy",
                "trimline center_xy must be finite",
            ));
        }
        if points.len() < 3 {
            return Err(OpError::invalid_parameter(
                "points",
                format!(
                    "trimline control points require at least 3 points, got {}",
                    points.len()
                ),
            ));
        }
        let mut knots: Vec<(f64, f64)> = Vec::with_capacity(points.len());
        for (idx, p) in points.iter().enumerate() {
            if !p.coords.iter().all(|v| v.is_finite()) {
                return Err(OpError::invalid_parameter(
                    "points",
                    format!("control point {idx} contains non-finite coordinates"),
                ));
            }
            let dx = p.x - center_xy.0;
            let dy = p.y - center_xy.1;
            if dx.hypot(dy) < 1e-3 {
                return Err(OpError::invalid_parameter(
                    "points",
                    format!("control point {idx} lies too close to trimline center_xy"),
                ));
            }
            knots.push((dy.atan2(dx), p.z));
        }
        Self::fit_periodic_knots(center_xy, knots)
    }

    /// Derives a [`TrimlineCurve`] from an [`OpRecipe`]'s `shell["trimline"]` or
    /// `shell["proximal_trim_z_mm"]`.
    pub fn from_recipe(recipe: &OpRecipe, center_xy: (f64, f64)) -> OpResult<Self> {
        recipe.validate()?;
        if !center_xy.0.is_finite() || !center_xy.1.is_finite() {
            return Err(OpError::invalid_parameter(
                "center_xy",
                "trimline center_xy must be finite",
            ));
        }
        let proximal_z = match recipe.shell.get("proximal_trim_z_mm") {
            Some(v) => Some(v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| {
                OpError::InvalidRecipe(
                    "shell['proximal_trim_z_mm'] must be a finite number".to_string(),
                )
            })?),
            None => None,
        };

        if let Some(tl) = recipe.shell.get("trimline") {
            let default_z = proximal_z.unwrap_or(38.0);
            Self::from_trimline_value(tl, center_xy, default_z)
        } else if let Some(z_mm) = proximal_z {
            Self::constant(z_mm, center_xy)
        } else {
            Err(OpError::InvalidRecipe(
                "recipe shell missing both 'trimline' and 'proximal_trim_z_mm'".to_string(),
            ))
        }
    }

    /// Derives a [`TrimlineCurve`] from an [`OpRecipe`] using the limb shaft XY center of `mesh`.
    pub fn from_recipe_and_mesh(recipe: &OpRecipe, mesh: &TriMesh) -> OpResult<Self> {
        let center_xy = estimate_trimline_center_xy(mesh)?;
        Self::from_recipe(recipe, center_xy)
    }

    /// Parses a JSON `shell["trimline"]` object into a smooth periodic [`TrimlineCurve`].
    pub fn from_trimline_value(
        trimline: &Value,
        center_xy: (f64, f64),
        default_z_mm: f64,
    ) -> OpResult<Self> {
        if !center_xy.0.is_finite() || !center_xy.1.is_finite() {
            return Err(OpError::invalid_parameter(
                "center_xy",
                "trimline center_xy must be finite",
            ));
        }
        if !default_z_mm.is_finite() {
            return Err(OpError::invalid_parameter(
                "default_z_mm",
                "default_z_mm must be finite",
            ));
        }
        let Some(obj) = trimline.as_object() else {
            return Err(OpError::InvalidRecipe(
                "shell['trimline'] must be a JSON object".to_string(),
            ));
        };

        if let Some(pts_val) = obj.get("points") {
            let Some(arr) = pts_val.as_array() else {
                return Err(OpError::InvalidRecipe(
                    "trimline['points'] must be an array".to_string(),
                ));
            };
            if !arr.is_empty() {
                let mut pts = Vec::with_capacity(arr.len());
                for (idx, item) in arr.iter().enumerate() {
                    let Some(v) = parse_xyz(Some(item)) else {
                        return Err(OpError::InvalidRecipe(format!(
                            "trimline['points'][{idx}] is not a finite [x, y, z] coordinate"
                        )));
                    };
                    pts.push(Point3::new(v.x, v.y, v.z));
                }
                return Self::from_control_points(&pts, center_xy);
            }
        }

        let mut has_quadrant = false;
        for key in [
            "anterior_z_mm",
            "posterior_z_mm",
            "medial_z_mm",
            "lateral_z_mm",
        ] {
            if let Some(v) = obj.get(key) {
                if v.as_f64().filter(|x| x.is_finite()).is_none() {
                    return Err(OpError::InvalidRecipe(format!(
                        "trimline['{key}'] must be a finite number"
                    )));
                }
                has_quadrant = true;
            }
        }
        if !has_quadrant {
            if let Some(preset) = obj.get("preset").and_then(Value::as_str) {
                if !preset.is_empty()
                    && !matches!(
                        preset,
                        "ptb" | "ptb_sc" | "ptb_scsp" | "tf_ischial" | "flat"
                    )
                {
                    return Err(OpError::InvalidRecipe(format!(
                        "unknown trimline preset {preset:?}"
                    )));
                }
            }
        }

        let mut samples = [0.0; TRIMLINE_FIT_SAMPLES];
        for (j, slot) in samples.iter_mut().enumerate() {
            let theta = TAU * (j as f64) / (TRIMLINE_FIT_SAMPLES as f64);
            *slot = evaluate_trimline_z(theta, trimline, center_xy, default_z_mm);
            if !slot.is_finite() {
                return Err(OpError::InvalidRecipe(
                    "trimline evaluation produced non-finite Z".to_string(),
                ));
            }
        }
        Self::from_uniform_samples(center_xy, &samples)
    }

    fn fit_periodic_knots(center_xy: (f64, f64), mut knots: Vec<(f64, f64)>) -> OpResult<Self> {
        knots.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut dedup: Vec<(f64, f64)> = Vec::with_capacity(knots.len());
        for (ang, zv) in knots {
            if let Some(last) = dedup.last_mut() {
                if (ang - last.0).abs() < 1e-3 {
                    last.0 = 0.5 * (last.0 + ang);
                    last.1 = 0.5 * (last.1 + zv);
                    continue;
                }
            }
            dedup.push((ang, zv));
        }
        if dedup.len() < 3 {
            return Err(OpError::invalid_parameter(
                "points",
                "trimline requires at least 3 distinct azimuthal control points",
            ));
        }

        // Solve for H = 3 Fourier coefficients using smoothness-weighted minimum-norm SVD
        // (penalizing higher harmonics by k^2 so sparse control points interpolate smoothly).
        let n_pts = dedup.len();
        let n_cols = 1 + 2 * TRIMLINE_HARMONICS;
        let z_mean = dedup.iter().map(|&(_, z)| z).sum::<f64>() / (n_pts as f64);
        let inv_scale = [1.0, 1.0, 1.0, 0.25, 0.25, 1.0 / 9.0, 1.0 / 9.0];

        let mut m = DMatrix::<f64>::zeros(n_pts, n_cols);
        let mut rhs = DVector::<f64>::zeros(n_pts);
        for (row, &(theta, z)) in dedup.iter().enumerate() {
            rhs[row] = z - z_mean;
            m[(row, 0)] = inv_scale[0];
            for k in 1..=TRIMLINE_HARMONICS {
                let kf = k as f64;
                m[(row, 2 * k - 1)] = (kf * theta).cos() * inv_scale[2 * k - 1];
                m[(row, 2 * k)] = (kf * theta).sin() * inv_scale[2 * k];
            }
        }

        let svd = m.svd(true, true);
        let u = svd.solve(&rhs, 1e-4).map_err(|err| {
            OpError::invalid_parameter("points", format!("failed to fit trimline harmonics: {err}"))
        })?;
        let a0 = z_mean + u[0] * inv_scale[0];
        let mut harmonics = [[0.0; 2]; TRIMLINE_HARMONICS];
        for k in 1..=TRIMLINE_HARMONICS {
            harmonics[k - 1][0] = u[2 * k - 1] * inv_scale[2 * k - 1];
            harmonics[k - 1][1] = u[2 * k] * inv_scale[2 * k];
        }
        Self::from_harmonics(center_xy, a0, harmonics)
    }

    fn from_uniform_samples(
        center_xy: (f64, f64),
        samples: &[f64; TRIMLINE_FIT_SAMPLES],
    ) -> OpResult<Self> {
        let n = TRIMLINE_FIT_SAMPLES as f64;
        let a0 = samples.iter().sum::<f64>() / n;
        let mut harmonics = [[0.0; 2]; TRIMLINE_HARMONICS];
        for (i, coeff) in harmonics.iter_mut().enumerate() {
            let k = (i + 1) as f64;
            let mut sum_cos = 0.0;
            let mut sum_sin = 0.0;
            for (j, &z) in samples.iter().enumerate() {
                let theta = TAU * (j as f64) / n;
                sum_cos += z * (k * theta).cos();
                sum_sin += z * (k * theta).sin();
            }
            coeff[0] = (2.0 / n) * sum_cos;
            coeff[1] = (2.0 / n) * sum_sin;
        }
        Self::from_harmonics(center_xy, a0, harmonics)
    }

    /// Validates internal curve invariants.
    pub fn validate(&self) -> OpResult<()> {
        if !self.center_xy[0].is_finite()
            || !self.center_xy[1].is_finite()
            || !self.a0.is_finite()
            || !self.global_min_z_mm.is_finite()
            || !self.global_max_z_mm.is_finite()
            || !self.max_angular_slope_mm_per_rad.is_finite()
        {
            return Err(OpError::invalid_parameter(
                "trimline_curve",
                "TrimlineCurve parameters must be finite",
            ));
        }
        for [ak, bk] in &self.harmonics {
            if !ak.is_finite() || !bk.is_finite() {
                return Err(OpError::invalid_parameter(
                    "trimline_curve.harmonics",
                    "TrimlineCurve harmonic coefficients must be finite",
                ));
            }
        }
        if self.global_min_z_mm > self.global_max_z_mm {
            return Err(OpError::invalid_parameter(
                "trimline_curve",
                "TrimlineCurve global_min_z_mm must be <= global_max_z_mm",
            ));
        }
        Ok(())
    }

    /// Returns the trimline reference XY center `[cx, cy]` (`mm`).
    #[inline]
    pub const fn center_xy(&self) -> [f64; 2] {
        self.center_xy
    }

    /// Evaluates `z_trim(theta_rad)` (`mm`) for an explicit azimuth `theta_rad` (`rad`).
    #[inline]
    pub fn eval_theta(&self, theta_rad: f64) -> f64 {
        let mut z = self.a0;
        for (i, &[ak, bk]) in self.harmonics.iter().enumerate() {
            let k = (i + 1) as f64;
            let ang = k * theta_rad;
            z += ak * ang.cos() + bk * ang.sin();
        }
        z
    }

    /// Evaluates `z_trim(theta(x, y))` (`mm`) algebraically from normalized `(x - cx)/r, (y - cy)/r`.
    #[inline]
    pub fn eval_xy(&self, x: f64, y: f64) -> f64 {
        let dx = x - self.center_xy[0];
        let dy = y - self.center_xy[1];
        let r = dx.hypot(dy);
        let (u, v) = if r < 1e-12 {
            (1.0, 0.0)
        } else {
            (dx / r, dy / r)
        };
        let mut ck = 1.0;
        let mut sk = 0.0;
        let mut z = self.a0;
        for &[ak, bk] in &self.harmonics {
            let next_c = ck * u - sk * v;
            let next_s = sk * u + ck * v;
            ck = next_c;
            sk = next_s;
            z += ak * ck + bk * sk;
        }
        z
    }

    /// Evaluates conservative `(z_min, z_max)` bounds for `z_trim` over an XY rectangle.
    #[inline]
    pub fn eval_xy_interval(&self, x_lo: f64, x_hi: f64, y_lo: f64, y_hi: f64) -> (f64, f64) {
        let Some((theta_lo, theta_hi)) =
            aabb_angular_bounds(x_lo, x_hi, y_lo, y_hi, self.center_xy)
        else {
            return (self.global_min_z_mm, self.global_max_z_mm);
        };

        let mut lo = self.a0;
        let mut hi = self.a0;
        for (i, &[ak, bk]) in self.harmonics.iter().enumerate() {
            let amp = ak.hypot(bk);
            if amp == 0.0 {
                continue;
            }
            let k = (i + 1) as f64;
            let phi = bk.atan2(ak);
            let alpha_lo = k * theta_lo - phi;
            let alpha_hi = k * theta_hi - phi;
            let (c_min, c_max) = cos_interval(alpha_lo, alpha_hi);
            lo += amp * c_min;
            hi += amp * c_max;
        }

        let eps = 1e-11;
        let clamped_lo = (lo - eps).max(self.global_min_z_mm);
        let clamped_hi = (hi + eps).min(self.global_max_z_mm);
        if clamped_lo <= clamped_hi {
            (clamped_lo, clamped_hi)
        } else {
            (self.global_min_z_mm, self.global_max_z_mm)
        }
    }

    /// Returns a conservative Lipschitz constant `K = 1 + max|dz/dtheta| / r_min_mm` for
    /// `d_brim(p) = z_trim(theta(p)) - p.z` over the liner annulus `r >= r_min_mm > 0`.
    pub fn lipschitz_k_for_min_radius(&self, r_min_mm: f64) -> OpResult<f64> {
        if !r_min_mm.is_finite() || r_min_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "r_min_mm",
                "r_min_mm must be finite and > 0",
            ));
        }
        Ok(1.0 + self.max_angular_slope_mm_per_rad / r_min_mm)
    }
}

/// Estimates the shaft XY center `[cx, cy]` (`mm`) of a residual limb mesh (25%–75% axial band).
pub fn estimate_trimline_center_xy(mesh: &TriMesh) -> OpResult<(f64, f64)> {
    mesh.validate()?;
    if mesh.vertices.is_empty() {
        return Err(OpError::InvalidGeometry(
            "cannot estimate trimline center on empty mesh".to_string(),
        ));
    }
    let (bmin, bmax) = mesh.bounds();
    let span = (bmax.z - bmin.z).max(1e-6);
    let z_lo = bmin.z + 0.25 * span;
    let z_hi = bmin.z + 0.75 * span;
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut cnt = 0usize;
    for &v in &mesh.vertices {
        if v.z >= z_lo && v.z <= z_hi {
            sx += v.x;
            sy += v.y;
            cnt += 1;
        }
    }
    if cnt >= 12 {
        Ok((sx / cnt as f64, sy / cnt as f64))
    } else {
        let c = mesh.centroid();
        Ok((c.x, c.y))
    }
}

/// Signed distance field downward from a proximal [`TrimlineCurve`]:
///
/// `d_brim(p) = z_trim(theta(p)) - p.z` (`mm`).
///
/// Sign convention:
/// - `d_brim(p) == 0`: on the proximal trimline.
/// - `d_brim(p) > 0`: axially below the trimline (inside the retained socket/liner).
/// - `d_brim(p) < 0`: above the trimline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct BrimDistanceField {
    trimline: TrimlineCurve,
    spec: ComfortBrimSpec,
}

impl BrimDistanceField {
    /// Constructs and validates a [`BrimDistanceField`].
    pub fn new(trimline: TrimlineCurve, spec: ComfortBrimSpec) -> OpResult<Self> {
        trimline.validate()?;
        spec.validate()?;
        Ok(Self { trimline, spec })
    }

    /// Constructs a [`BrimDistanceField`] from an [`OpRecipe`], explicit shaft `center_xy`, and [`ComfortBrimSpec`].
    pub fn from_recipe(
        recipe: &OpRecipe,
        center_xy: (f64, f64),
        spec: ComfortBrimSpec,
    ) -> OpResult<Self> {
        let trimline = TrimlineCurve::from_recipe(recipe, center_xy)?;
        Self::new(trimline, spec)
    }

    /// Constructs a [`BrimDistanceField`] from an [`OpRecipe`] and limb `mesh` (inferring shaft XY center
    /// and default device [`ComfortBrimSpec`] if omitted).
    pub fn from_recipe_and_mesh(
        recipe: &OpRecipe,
        mesh: &TriMesh,
        spec: Option<ComfortBrimSpec>,
    ) -> OpResult<Self> {
        let trimline = TrimlineCurve::from_recipe_and_mesh(recipe, mesh)?;
        let resolved_spec = match spec {
            Some(s) => s,
            None => ComfortBrimSpec::for_device(&recipe.device_type)?,
        };
        Self::new(trimline, resolved_spec)
    }

    /// Returns the underlying [`TrimlineCurve`].
    #[inline]
    pub const fn trimline(&self) -> &TrimlineCurve {
        &self.trimline
    }

    /// Returns the [`ComfortBrimSpec`].
    #[inline]
    pub const fn spec(&self) -> &ComfortBrimSpec {
        &self.spec
    }

    /// Evaluates the C^2-smooth quintic comfort brim transition weight `w_brim(p) in [0.0, 1.0]`:
    /// `1.0` at/above the trimline (`d_brim <= 0`), smoothly tapering to `0.0` at `d_brim >= transition_band_mm`.
    #[inline]
    pub fn brim_weight(&self, p: Point3<f64>) -> f64 {
        let d = self.eval(p);
        if !d.is_finite() {
            return f64::NAN;
        }
        let t = (d / self.spec.transition_band_mm).clamp(0.0, 1.0);
        1.0 - math3d::smoothstep5(t)
    }

    /// Evaluates conservative `(min, max)` bounds for [`Self::brim_weight`] over `[min, max]`.
    #[inline]
    pub fn brim_weight_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (d_lo, d_hi) = self.eval_interval(min, max);
        if !d_lo.is_finite() || !d_hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let band = self.spec.transition_band_mm;
        let w_lo = 1.0 - math3d::smoothstep5((d_hi / band).clamp(0.0, 1.0));
        let w_hi = 1.0 - math3d::smoothstep5((d_lo / band).clamp(0.0, 1.0));
        (w_lo.min(w_hi), w_lo.max(w_hi))
    }

    /// Evaluates the tagged high-flexion sector weight in `[0.0, 1.0]` at `p`.
    #[inline]
    pub fn flexion_sector_weight(&self, p: Point3<f64>) -> f64 {
        if !p.x.is_finite() || !p.y.is_finite() {
            return f64::NAN;
        }
        self.spec
            .eval_flexion_weight_xy(p.x, p.y, self.trimline.center_xy)
    }

    /// Evaluates conservative `(min, max)` bounds for [`Self::flexion_sector_weight`] over `[min, max]`.
    #[inline]
    pub fn flexion_sector_weight_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        self.spec.eval_flexion_weight_interval_xy(
            min.x,
            max.x,
            min.y,
            max.y,
            self.trimline.center_xy,
        )
    }

    /// Evaluates the sector-boosted brim compliance weight in `[0.0, 1.0]`:
    /// `(w_brim(p) * ((1.0 - sector_boost) + sector_boost * flexion_sector_weight(p)))`
    /// or `w_brim(p) * (1.0 + sector_boost * flexion_sector_weight(p))` clamped to `[0, 1]`.
    ///
    /// Specifically evaluates `(w_brim(p) * (1.0 + sector_boost * flexion_sector_weight(p))).clamp(0.0, 1.0)`,
    /// so tagged high-flexion sectors reach full transition compliance earlier along the band.
    #[inline]
    pub fn boosted_brim_weight(&self, p: Point3<f64>) -> f64 {
        let w = self.brim_weight(p);
        let f = self.flexion_sector_weight(p);
        if !w.is_finite() || !f.is_finite() {
            return f64::NAN;
        }
        (w * (1.0 + self.spec.sector_boost * f)).clamp(0.0, 1.0)
    }

    /// Evaluates conservative `(min, max)` bounds for [`Self::boosted_brim_weight`] over `[min, max]`.
    #[inline]
    pub fn boosted_brim_weight_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (w_lo, w_hi) = self.brim_weight_interval(min, max);
        let (f_lo, f_hi) = self.flexion_sector_weight_interval(min, max);
        if !w_lo.is_finite() || !f_lo.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let lo = (w_lo * (1.0 + self.spec.sector_boost * f_lo)).clamp(0.0, 1.0);
        let hi = (w_hi * (1.0 + self.spec.sector_boost * f_hi)).clamp(0.0, 1.0);
        (lo.min(hi), lo.max(hi))
    }

    /// Returns an [`IntervalField`] view evaluating [`Self::brim_weight`].
    pub fn weight_field(&self) -> BrimWeightField {
        BrimWeightField {
            brim: self.clone(),
        }
    }

    /// Returns an [`IntervalField`] view evaluating [`Self::flexion_sector_weight`].
    pub fn flexion_sector_field(&self) -> FlexionSectorField {
        FlexionSectorField {
            brim: self.clone(),
        }
    }

    /// Computes multi-source Dijkstra geodesic distances from the trimline contour on `mesh`
    /// using [`TriMesh::geodesic_distances`].
    ///
    /// Seed vertices are selected deterministically from edges straddling `d_brim == 0`, or from
    /// open proximal boundary loops when the mesh is already trimmed at/below the trimline.
    /// Fails with [`OpError::InvalidGeometry`] if the trimline does not intersect a closed mesh.
    pub fn mesh_geodesic_distances(&self, mesh: &TriMesh) -> OpResult<MeshBrimDistances> {
        mesh.validate()?;
        if mesh.vertices.is_empty() || mesh.faces.is_empty() {
            return Err(OpError::InvalidGeometry(
                "cannot compute brim geodesic distances on empty mesh".to_string(),
            ));
        }

        let axial_distances_mm: Vec<f64> = mesh
            .vertices
            .iter()
            .map(|&v| self.eval(Point3::new(v.x, v.y, v.z)))
            .collect();

        let mut seed_set = BTreeSet::new();
        for &[a, b, c] in &mesh.faces {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let du = axial_distances_mm[u];
                let dv = axial_distances_mm[v];
                if du == 0.0 {
                    seed_set.insert(u);
                }
                if dv == 0.0 {
                    seed_set.insert(v);
                }
                if (du < 0.0 && dv > 0.0) || (du > 0.0 && dv < 0.0) {
                    if du.abs() <= dv.abs() {
                        seed_set.insert(u);
                    } else {
                        seed_set.insert(v);
                    }
                }
            }
        }

        if seed_set.is_empty() {
            let loops = mesh.boundary_loops();
            if !loops.is_empty() {
                let mut boundary_verts = BTreeSet::new();
                for lp in loops {
                    for idx in lp {
                        boundary_verts.insert(idx);
                    }
                }
                if let Some(min_abs) = boundary_verts
                    .iter()
                    .map(|&idx| axial_distances_mm[idx].abs())
                    .reduce(f64::min)
                {
                    // Include the proximal boundary loop vertices closest to the trimline contour.
                    let tol = min_abs + 5.0;
                    for &idx in &boundary_verts {
                        if axial_distances_mm[idx].abs() <= tol {
                            seed_set.insert(idx);
                        }
                    }
                }
            }
        }

        if seed_set.is_empty() {
            return Err(OpError::InvalidGeometry(
                "trimline curve does not intersect mesh and mesh has no proximal boundary loop"
                    .to_string(),
            ));
        }

        let seed_vertices: Vec<usize> = seed_set.into_iter().collect();
        let geodesic_distances_mm = mesh.geodesic_distances(&seed_vertices);

        let band = self.spec.transition_band_mm;
        let mut signed_geodesic_distances_mm = Vec::with_capacity(mesh.vertices.len());
        let mut brim_weights = Vec::with_capacity(mesh.vertices.len());
        let mut flexion_sector_weights = Vec::with_capacity(mesh.vertices.len());

        for (i, &v) in mesh.vertices.iter().enumerate() {
            let g = geodesic_distances_mm[i];
            let signed_g = if !g.is_finite() {
                axial_distances_mm[i]
            } else if axial_distances_mm[i] < 0.0 {
                -g
            } else {
                g
            };
            signed_geodesic_distances_mm.push(signed_g);
            let t = (signed_g / band).clamp(0.0, 1.0);
            brim_weights.push(1.0 - math3d::smoothstep5(t));
            flexion_sector_weights.push(self.flexion_sector_weight(Point3::new(v.x, v.y, v.z)));
        }

        Ok(MeshBrimDistances {
            seed_vertices,
            geodesic_distances_mm,
            signed_geodesic_distances_mm,
            axial_distances_mm,
            brim_weights,
            flexion_sector_weights,
        })
    }
}

impl ScalarField for BrimDistanceField {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        self.trimline.eval_xy(p.x, p.y) - p.z
    }
}

impl IntervalField for BrimDistanceField {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        let (z_lo, z_hi) = self.trimline.eval_xy_interval(min.x, max.x, min.y, max.y);
        let d_lo = z_lo - max.z;
        let d_hi = z_hi - min.z;
        (d_lo.min(d_hi), d_lo.max(d_hi))
    }
}

/// [`IntervalField`] wrapper evaluating the quintic smoothstep comfort brim weight `w_brim(p) in [0, 1]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrimWeightField {
    brim: BrimDistanceField,
}

impl BrimWeightField {
    /// Returns the underlying [`BrimDistanceField`].
    #[inline]
    pub const fn brim(&self) -> &BrimDistanceField {
        &self.brim
    }
}

impl ScalarField for BrimWeightField {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.brim.brim_weight(p)
    }
}

impl IntervalField for BrimWeightField {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        self.brim.brim_weight_interval(min, max)
    }
}

/// [`IntervalField`] wrapper evaluating the tagged high-flexion sector weight `in [0, 1]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlexionSectorField {
    brim: BrimDistanceField,
}

impl FlexionSectorField {
    /// Returns the underlying [`BrimDistanceField`].
    #[inline]
    pub const fn brim(&self) -> &BrimDistanceField {
        &self.brim
    }
}

impl ScalarField for FlexionSectorField {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.brim.flexion_sector_weight(p)
    }
}

impl IntervalField for FlexionSectorField {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        self.brim.flexion_sector_weight_interval(min, max)
    }
}

/// Per-vertex geodesic and axial trimline distance outputs on a [`TriMesh`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct MeshBrimDistances {
    /// Deterministically ordered seed vertex indices along the proximal trimline contour.
    pub seed_vertices: Vec<usize>,
    /// Unsigned Dijkstra geodesic edge distances from `seed_vertices` (`mm`).
    pub geodesic_distances_mm: Vec<f64>,
    /// Signed geodesic distance (`>= 0` below trimline, `< 0` above trimline) (`mm`).
    pub signed_geodesic_distances_mm: Vec<f64>,
    /// Axial trimline distance `d_brim(v) = z_trim(theta(v)) - v.z` (`mm`).
    pub axial_distances_mm: Vec<f64>,
    /// Smoothstep5 comfort brim weight `w_brim in [0, 1]` derived from `signed_geodesic_distances_mm`.
    pub brim_weights: Vec<f64>,
    /// Combined high-flexion sector weight in `[0, 1]` per vertex.
    pub flexion_sector_weights: Vec<f64>,
}

/// Convenience helper converting a slice of `Vec3` into `Point3<f64>` control points.
pub fn vec3_slice_to_points(pts: &[Vec3]) -> Vec<Point3<f64>> {
    pts.iter().map(|v| v.to_point3()).collect()
}

#[inline]
fn wrap_to_pi(angle_rad: f64) -> f64 {
    angle_rad.sin().atan2(angle_rad.cos())
}

/// Returns `(has_min_pi, has_max_zero)` for `cos(alpha)` over `[alpha_lo, alpha_hi]`.
#[inline]
fn cos_extrema_flags(alpha_lo: f64, alpha_hi: f64) -> (bool, bool) {
    if alpha_hi - alpha_lo >= TAU {
        return (true, true);
    }
    let eps = 1e-12;
    let has_max_zero = ((alpha_lo - eps) / TAU).ceil() <= ((alpha_hi + eps) / TAU).floor();
    let has_min_pi =
        ((alpha_lo - PI - eps) / TAU).ceil() <= ((alpha_hi - PI + eps) / TAU).floor();
    (has_min_pi, has_max_zero)
}

#[inline]
fn cos_interval(alpha_lo: f64, alpha_hi: f64) -> (f64, f64) {
    let (has_min_pi, has_max_zero) = cos_extrema_flags(alpha_lo, alpha_hi);
    let c_lo = alpha_lo.cos();
    let c_hi = alpha_hi.cos();
    let min_val = if has_min_pi { -1.0 } else { c_lo.min(c_hi) };
    let max_val = if has_max_zero { 1.0 } else { c_lo.max(c_hi) };
    (min_val, max_val)
}

/// Computes a contiguous angular interval `[theta_lo, theta_hi]` (`theta_hi - theta_lo < PI`)
/// for an XY box relative to `center_xy`, or `None` if `(cx, cy)` lies inside or on the box.
#[inline]
fn aabb_angular_bounds(
    x_lo: f64,
    x_hi: f64,
    y_lo: f64,
    y_hi: f64,
    center_xy: [f64; 2],
) -> Option<(f64, f64)> {
    let dx_lo = x_lo - center_xy[0];
    let dx_hi = x_hi - center_xy[0];
    let dy_lo = y_lo - center_xy[1];
    let dy_hi = y_hi - center_xy[1];

    if dx_lo <= 0.0 && dx_hi >= 0.0 && dy_lo <= 0.0 && dy_hi >= 0.0 {
        return None;
    }

    // Closest point in the rectangle to the origin.
    let cx_near = 0.0_f64.clamp(dx_lo, dx_hi);
    let cy_near = 0.0_f64.clamp(dy_lo, dy_hi);
    if cx_near.hypot(cy_near) < 1e-9 {
        return None;
    }

    let dx_mid = 0.5 * (dx_lo + dx_hi);
    let dy_mid = 0.5 * (dy_lo + dy_hi);
    let ref_angle = dy_mid.atan2(dx_mid);

    let corners = [
        (dx_lo, dy_lo),
        (dx_hi, dy_lo),
        (dx_lo, dy_hi),
        (dx_hi, dy_hi),
    ];
    let mut min_diff = f64::INFINITY;
    let mut max_diff = f64::NEG_INFINITY;
    for (dx, dy) in corners {
        let diff = wrap_to_pi(dy.atan2(dx) - ref_angle);
        min_diff = min_diff.min(diff);
        max_diff = max_diff.max(diff);
    }

    let eps = 1e-12;
    let theta_lo = ref_angle + min_diff - eps;
    let theta_hi = ref_angle + max_diff + eps;
    if theta_hi - theta_lo >= PI {
        return None;
    }
    Some((theta_lo, theta_hi))
}
