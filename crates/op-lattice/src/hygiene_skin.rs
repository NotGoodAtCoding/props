//! Washable hygiene skin membranes, explicit distal/bottom drainage ports, open-channel mode,
//! and blind-cavity connectivity verification for O&P compliant TPU liners.
//!
//! All coordinates are in millimeters (`mm`, right-handed Z-up with `+Z` proximal).
//! Sign convention: `< 0` inside solid, `0` on surface, `> 0` outside/void.

use std::cell::RefCell;
use std::collections::VecDeque;

use nalgebra::{Point3, Vector3};
use op_core::{
    band_interval, point3_serde, validate_aabb, CapsuleSdf, IntervalField, OpError, OpResult,
    ScalarField,
};
use serde::{Deserialize, Serialize};

use crate::bridge::{smooth_max, smooth_min, AxialZSlab};

/// Explicit cylindrical/capsule drainage port punched through liner skins and distal cup
/// so sweat and soap flush cleanly with zero blind trapped pockets.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DrainagePort {
    /// Inner start point (`mm`, typically inside the distal limb cavity or inner lattice).
    #[serde(with = "point3_serde")]
    pub start_mm: Point3<f64>,
    /// Outer exit point (`mm`, strictly outside the liner outer envelope / below distal apex).
    #[serde(with = "point3_serde")]
    pub end_mm: Point3<f64>,
    /// Cylindrical bore radius (`mm`, must be `> 0`).
    pub radius_mm: f64,
}

impl DrainagePort {
    /// Minimum hydraulic drainage port radius (`mm`) satisfying `>= 2.0 mm` flushable pore diameter.
    pub const MIN_HYDRAULIC_RADIUS_MM: f64 = 1.0;
    /// Minimum recommended FFF drainage port radius (`mm`) for reliable flushing and printability.
    pub const MIN_RECOMMENDED_RADIUS_MM: f64 = 1.5;

    /// Creates and validates a finite drainage port channel.
    pub fn new(start_mm: Point3<f64>, end_mm: Point3<f64>, radius_mm: f64) -> OpResult<Self> {
        let port = Self {
            start_mm,
            end_mm,
            radius_mm,
        };
        port.validate()?;
        Ok(port)
    }

    /// Validates finite coordinates, positive bore radius, and non-degenerate axis length.
    pub fn validate(&self) -> OpResult<()> {
        if !self.start_mm.coords.iter().all(|v| v.is_finite())
            || !self.end_mm.coords.iter().all(|v| v.is_finite())
        {
            return Err(OpError::invalid_parameter(
                "drainage_port",
                "drainage port endpoints must have finite coordinates",
            ));
        }
        if !self.radius_mm.is_finite() || self.radius_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "drainage_port.radius_mm",
                "drainage port radius must be finite and > 0 mm",
            ));
        }
        if (self.end_mm - self.start_mm).norm() <= 1e-6 {
            return Err(OpError::invalid_parameter(
                "drainage_port",
                "drainage port start_mm and end_mm must be distinct",
            ));
        }
        Ok(())
    }

    /// Deterministically builds a distal drainage cluster around `distal_apex`:
    /// 1 central vertical `-Z` bottom port plus 4 diagonal `<= 45 deg` distal-radial ports.
    pub fn distal_cluster(
        distal_apex: Point3<f64>,
        liner_thickness_mm: f64,
        radius_mm: f64,
    ) -> OpResult<Vec<Self>> {
        if !distal_apex.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::invalid_parameter(
                "distal_apex",
                "distal apex coordinates must be finite",
            ));
        }
        if !liner_thickness_mm.is_finite() || liner_thickness_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "liner_thickness_mm",
                "liner thickness must be finite and > 0 mm",
            ));
        }
        if !radius_mm.is_finite() || radius_mm < Self::MIN_RECOMMENDED_RADIUS_MM {
            return Err(OpError::invalid_parameter(
                "radius_mm",
                format!(
                    "distal drainage port radius must be >= {} mm",
                    Self::MIN_RECOMMENDED_RADIUS_MM
                ),
            ));
        }

        let mut ports = Vec::with_capacity(5);
        // Central bottom `-Z` drain through the distal apex.
        ports.push(Self::new(
            Point3::new(
                distal_apex.x,
                distal_apex.y,
                distal_apex.z + liner_thickness_mm + 8.0,
            ),
            Point3::new(
                distal_apex.x,
                distal_apex.y,
                distal_apex.z - liner_thickness_mm - 10.0,
            ),
            radius_mm,
        )?);

        // Four 45-degree downward-sloping radial ports around the distal bowl (clear of A/P/M/L axes).
        let r_in = 4.0;
        let r_out = liner_thickness_mm + 20.0;
        let z_in = distal_apex.z + liner_thickness_mm + 12.0;
        let z_out = distal_apex.z - (liner_thickness_mm + 4.0);
        for i in 0..4 {
            let theta = (i as f64 + 0.5) * std::f64::consts::FRAC_PI_2;
            let (s, c) = theta.sin_cos();
            ports.push(Self::new(
                Point3::new(distal_apex.x + r_in * c, distal_apex.y + r_in * s, z_in),
                Point3::new(distal_apex.x + r_out * c, distal_apex.y + r_out * s, z_out),
                (radius_mm * 0.85).max(Self::MIN_RECOMMENDED_RADIUS_MM),
            )?);
        }
        Ok(ports)
    }

    #[inline]
    fn capsule_sdf(&self) -> CapsuleSdf {
        CapsuleSdf {
            start_mm: self.start_mm,
            end_mm: self.end_mm,
            radius_mm: self.radius_mm,
        }
    }
}

impl ScalarField for DrainagePort {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.capsule_sdf().eval(p)
    }
}

impl IntervalField for DrainagePort {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        self.capsule_sdf().eval_interval(min, max)
    }
}

/// Hygiene membrane architecture mode for washable O&P liners.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HygieneSkinMode {
    /// Thin inner and outer membranes (`0.8-1.2 mm` typical) enclosing the lattice core,
    /// coupled with explicit distal/bottom drainage ports.
    MembraneWithDrainage,
    /// Open-channel washable mode: omits the outer sealing membrane (`effective_outer_skin_mm = 0`)
    /// so lattice channels stay radially open while retaining optional inner comfort skin and
    /// distal drainage ports.
    OpenChannel,
}

/// Configuration for [`HygieneSkinLiner`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HygieneSkinConfig {
    /// Hygiene membrane architecture mode.
    pub mode: HygieneSkinMode,
    /// Nominal total liner wall thickness (`mm`, e.g. `6.0 mm`).
    pub liner_thickness_mm: f64,
    /// Inner skin thickness against residual limb (`mm`, typically `0.8-1.2 mm`, or `0.0` to disable).
    pub inner_skin_mm: f64,
    /// Outer skin thickness (`mm`, typically `0.8-1.2 mm` in `MembraneWithDrainage`, ignored in `OpenChannel`).
    pub outer_skin_mm: f64,
    /// Smooth-min fillet radius (`mm`) blending lattice struts into inner/outer skins (`0.0` for crisp CSG).
    pub skin_fillet_mm: f64,
    /// Optional axial Z-clip `[z_min_mm, z_max_mm]` (`mm`).
    pub z_bounds_mm: Option<(f64, f64)>,
    /// Explicit distal/bottom drainage ports punched through the liner shell.
    pub drainage_ports: Vec<DrainagePort>,
    /// Number of vertical/meridional internal flush flutes (`0` to disable) carved inside the
    /// core/outer-skin interface to interconnect closed TPMS cells down to the distal ports.
    pub flush_flute_count: usize,
    /// Half-width radius (`mm`) of each internal flush flute (`> 0` when `flush_flute_count > 0`).
    pub flush_flute_radius_mm: f64,
    /// XY axis center (`mm`) for radial meridional flush flutes (typically `[distal_apex.x, distal_apex.y]`).
    pub flush_axis_xy: [f64; 2],
}

impl HygieneSkinConfig {
    /// Minimum physical membrane thickness when enabled (`mm`).
    pub const MIN_SKIN_THICKNESS_MM: f64 = 0.4;
    /// Default clinical membrane thickness (`mm`, within `0.8-1.2 mm`).
    pub const DEFAULT_SKIN_THICKNESS_MM: f64 = 1.0;
    /// Minimum hydraulic pore / flush-channel diameter (`mm`) enforced on hygiene presets.
    pub const MIN_HYDRAULIC_PORE_DIAMETER_MM: f64 = 2.0;
    /// Minimum internal flush-flute half-width radius (`mm`, yielding `>= 2.0 mm` channel width).
    pub const MIN_FLUSH_FLUTE_RADIUS_MM: f64 = 1.0;
    /// Default internal flush-flute half-width radius (`mm`, `2.3 mm` width with margin for `0.5 mm` voxelization).
    pub const DEFAULT_FLUSH_FLUTE_RADIUS_MM: f64 = 1.15;

    /// Builds a `MembraneWithDrainage` configuration (`1.0 mm` inner/outer skins) with a
    /// deterministic distal drainage port cluster around `distal_apex` and internal flush flutes.
    pub fn membrane_with_distal_ports(
        distal_apex: Point3<f64>,
        liner_thickness_mm: f64,
    ) -> OpResult<Self> {
        let ports = DrainagePort::distal_cluster(distal_apex, liner_thickness_mm, 3.5)?;
        let cfg = Self {
            mode: HygieneSkinMode::MembraneWithDrainage,
            liner_thickness_mm,
            inner_skin_mm: Self::DEFAULT_SKIN_THICKNESS_MM,
            outer_skin_mm: Self::DEFAULT_SKIN_THICKNESS_MM,
            skin_fillet_mm: 1.15,
            z_bounds_mm: None,
            drainage_ports: ports,
            flush_flute_count: 36,
            flush_flute_radius_mm: Self::DEFAULT_FLUSH_FLUTE_RADIUS_MM,
            flush_axis_xy: [distal_apex.x, distal_apex.y],
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Builds an `OpenChannel` configuration (`1.0 mm` inner comfort skin, open outer lattice
    /// channels) with a deterministic distal drainage port cluster around `distal_apex`.
    pub fn open_channel_with_distal_ports(
        distal_apex: Point3<f64>,
        liner_thickness_mm: f64,
    ) -> OpResult<Self> {
        let ports = DrainagePort::distal_cluster(distal_apex, liner_thickness_mm, 3.5)?;
        let cfg = Self {
            mode: HygieneSkinMode::OpenChannel,
            liner_thickness_mm,
            inner_skin_mm: Self::DEFAULT_SKIN_THICKNESS_MM,
            outer_skin_mm: 0.0,
            skin_fillet_mm: 1.15,
            z_bounds_mm: None,
            drainage_ports: ports,
            flush_flute_count: 0,
            flush_flute_radius_mm: Self::DEFAULT_FLUSH_FLUTE_RADIUS_MM,
            flush_axis_xy: [distal_apex.x, distal_apex.y],
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Builds an `OpenChannel` configuration (`1.0 mm` inner comfort skin, open outer lattice channels).
    pub fn open_channel(liner_thickness_mm: f64) -> OpResult<Self> {
        let cfg = Self {
            mode: HygieneSkinMode::OpenChannel,
            liner_thickness_mm,
            inner_skin_mm: Self::DEFAULT_SKIN_THICKNESS_MM,
            outer_skin_mm: 0.0,
            skin_fillet_mm: 1.15,
            z_bounds_mm: None,
            drainage_ports: Vec::new(),
            flush_flute_count: 0,
            flush_flute_radius_mm: Self::DEFAULT_FLUSH_FLUTE_RADIUS_MM,
            flush_axis_xy: [0.0, 0.0],
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Sets axial Z-clip bounds `[z_min_mm, z_max_mm]`.
    pub fn with_z_bounds(mut self, z_min_mm: f64, z_max_mm: f64) -> OpResult<Self> {
        let _ = AxialZSlab::new(z_min_mm, z_max_mm)?;
        self.z_bounds_mm = Some((z_min_mm, z_max_mm));
        self.validate()?;
        Ok(self)
    }

    /// Updates inner/outer skin thicknesses (`mm`, `0.0` or `>= 0.4 mm`).
    pub fn with_skin_thicknesses(mut self, inner_mm: f64, outer_mm: f64) -> OpResult<Self> {
        self.inner_skin_mm = inner_mm;
        self.outer_skin_mm = outer_mm;
        self.validate()?;
        Ok(self)
    }

    /// Adds explicit drainage ports and validates the updated configuration.
    pub fn with_drainage_ports(mut self, ports: Vec<DrainagePort>) -> OpResult<Self> {
        self.drainage_ports = ports;
        self.validate()?;
        Ok(self)
    }

    /// Effective outer skin thickness (`0.0` in [`HygieneSkinMode::OpenChannel`]).
    #[inline]
    pub const fn effective_outer_skin_mm(&self) -> f64 {
        match self.mode {
            HygieneSkinMode::MembraneWithDrainage => self.outer_skin_mm,
            HygieneSkinMode::OpenChannel => 0.0,
        }
    }

    /// Validates skin thicknesses, core clearance, axial bounds, and drainage port rules.
    pub fn validate(&self) -> OpResult<()> {
        if !self.liner_thickness_mm.is_finite() || self.liner_thickness_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "liner_thickness_mm",
                "liner thickness must be finite and > 0 mm",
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
            if val > 0.0 && val < Self::MIN_SKIN_THICKNESS_MM {
                return Err(OpError::invalid_parameter(
                    name,
                    format!(
                        "enabled skin thickness must be >= {} mm for FFF printability, got {val}",
                        Self::MIN_SKIN_THICKNESS_MM
                    ),
                ));
            }
        }
        if !self.skin_fillet_mm.is_finite() || self.skin_fillet_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "skin_fillet_mm",
                "skin fillet radius must be finite and >= 0 mm",
            ));
        }

        let eff_outer = self.effective_outer_skin_mm();
        if self.inner_skin_mm + eff_outer >= self.liner_thickness_mm - 0.5 {
            return Err(OpError::invalid_parameter(
                "skin_thickness",
                format!(
                    "inner_skin_mm ({}) + effective outer_skin_mm ({}) leaves < 0.5 mm lattice core inside liner_thickness_mm ({})",
                    self.inner_skin_mm, eff_outer, self.liner_thickness_mm
                ),
            ));
        }

        if let Some((z0, z1)) = self.z_bounds_mm {
            let _ = AxialZSlab::new(z0, z1)?;
        }

        for (idx, port) in self.drainage_ports.iter().enumerate() {
            port.validate()?;
            if 2.0 * port.radius_mm + 1e-9 < Self::MIN_HYDRAULIC_PORE_DIAMETER_MM {
                return Err(OpError::DrainageViolation(format!(
                    "drainage_ports[{idx}] diameter {:.2} mm is < {:.2} mm minimum hydraulic pore clearance",
                    2.0 * port.radius_mm,
                    Self::MIN_HYDRAULIC_PORE_DIAMETER_MM
                )));
            }
        }
        if !self.flush_flute_radius_mm.is_finite() || self.flush_flute_radius_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "flush_flute_radius_mm",
                "flush flute radius must be finite and > 0 mm",
            ));
        }
        if self.flush_flute_count > 0
            && 2.0 * self.flush_flute_radius_mm + 1e-9 < Self::MIN_HYDRAULIC_PORE_DIAMETER_MM
        {
            return Err(OpError::DrainageViolation(format!(
                "flush_flute_radius_mm {:.2} mm (channel width {:.2} mm) is < {:.2} mm minimum hydraulic pore clearance",
                self.flush_flute_radius_mm,
                2.0 * self.flush_flute_radius_mm,
                Self::MIN_HYDRAULIC_PORE_DIAMETER_MM
            )));
        }
        if !self.flush_axis_xy.iter().all(|v| v.is_finite()) {
            return Err(OpError::invalid_parameter(
                "flush_axis_xy",
                "flush axis XY coordinates must be finite",
            ));
        }

        if self.mode == HygieneSkinMode::MembraneWithDrainage
            && eff_outer > 0.0
            && self.drainage_ports.is_empty()
        {
            return Err(OpError::DrainageViolation(
                "MembraneWithDrainage with an outer membrane requires at least one distal drainage port to prevent trapped pockets".to_string(),
            ));
        }

        Ok(())
    }
}

/// Minimum XY radius (`mm`) from `center_xy` at which secondary (`2x`) flush flutes engage.
const SECONDARY_FLUTE_MIN_RADIUS_MM: f64 = 28.0;
/// Minimum XY radius (`mm`) from `center_xy` at which tertiary (`4x`) flush flutes engage,
/// keeping circumferential flute spacing `~4-8 mm` across large proximal cross-sections without
/// crowding the distal bowl.
const TERTIARY_FLUTE_MIN_RADIUS_MM: f64 = 44.0;

/// Exact 2D Euclidean distance from `(p.x, p.y)` to the nearest of `n_rays` radial rays
/// emanating from `center_xy` at angles `m * 2*PI / n_rays`.
///
/// Globally continuous and 1-Lipschitz (`K = 1.0`) everywhere in `R^3`.
#[inline]
fn distance_to_radial_rays(p: Point3<f64>, center_xy: [f64; 2], n_rays: usize) -> f64 {
    let dx = p.x - center_xy[0];
    let dy = p.y - center_xy[1];
    let r = dx.hypot(dy);
    if r <= 1e-12 || n_rays == 0 {
        return r;
    }
    let sector = std::f64::consts::TAU / n_rays as f64;
    let phi = dy.atan2(dx).rem_euclid(std::f64::consts::TAU);
    let m = (phi / sector).round();
    let delta = (phi - m * sector).abs();
    if delta <= std::f64::consts::FRAC_PI_2 {
        r * delta.sin()
    } else {
        r
    }
}

/// Multi-tier radial flush-flute SDF (`1-Lipschitz`): primary `n_rays / 2` rays extend into the
/// distal bowl, `n_rays` engage for `r >= SECONDARY_FLUTE_MIN_RADIUS_MM`, and `2 * n_rays` engage
/// on wide proximal regions (`r >= TERTIARY_FLUTE_MIN_RADIUS_MM`).
#[inline]
fn tiered_radial_flute_sdf(
    p: Point3<f64>,
    center_xy: [f64; 2],
    n_rays: usize,
    radius_mm: f64,
) -> f64 {
    if n_rays >= 12 && n_rays % 2 == 0 {
        let d_primary = distance_to_radial_rays(p, center_xy, n_rays / 2) - radius_mm;
        let dx = p.x - center_xy[0];
        let dy = p.y - center_xy[1];
        let r = dx.hypot(dy);
        let d_secondary = (distance_to_radial_rays(p, center_xy, n_rays) - radius_mm)
            .max(SECONDARY_FLUTE_MIN_RADIUS_MM - r);
        let d_tertiary = (distance_to_radial_rays(p, center_xy, n_rays * 2) - radius_mm)
            .max(TERTIARY_FLUTE_MIN_RADIUS_MM - r);
        d_primary.min(d_secondary).min(d_tertiary)
    } else {
        distance_to_radial_rays(p, center_xy, n_rays) - radius_mm
    }
}

#[inline]
fn radial_flute_interval(
    min: Point3<f64>,
    max: Point3<f64>,
    center_xy: [f64; 2],
    n_rays: usize,
    radius_mm: f64,
) -> (f64, f64) {
    let (center, half_diag) = op_core::box_center_and_half_diag(min, max);
    let val = tiered_radial_flute_sdf(center, center_xy, n_rays, radius_mm);
    op_core::lipschitz_interval(val, half_diag, 1.0)
}

/// Complete washable O&P liner SDF combining `limb_sdf` (shell `[0, liner_thickness_mm]`),
/// an implicit lattice core `L`, configurable inner/outer hygiene skins, optional axial Z-slab,
/// and subtracted distal/bottom drainage ports.
#[derive(Debug, Clone)]
pub struct HygieneSkinLiner<S, L> {
    limb_sdf: S,
    lattice: L,
    config: HygieneSkinConfig,
    z_slab: Option<AxialZSlab>,
}

impl<S, L> HygieneSkinLiner<S, L> {
    pub fn limb_sdf(&self) -> &S {
        &self.limb_sdf
    }

    pub fn lattice(&self) -> &L {
        &self.lattice
    }

    pub fn config(&self) -> &HygieneSkinConfig {
        &self.config
    }

    pub fn z_slab(&self) -> Option<AxialZSlab> {
        self.z_slab
    }

    /// Evaluates the hygiene skin + lattice + flush-flute core using precomputed `limb_d` and `lattice_val`.
    #[inline]
    pub(crate) fn eval_core_with_limb_and_lattice(
        &self,
        p: Point3<f64>,
        limb_d: f64,
        lattice_val: f64,
    ) -> f64 {
        self.eval_core_with_limb_lattice_and_flare(p, limb_d, lattice_val, 0.0)
    }

    /// Evaluates the hygiene skin + lattice + flush-flute core with an outer flare excursion
    /// `flare_offset_mm >= 0`, keeping outer membrane thickness constant across the comfort brim.
    #[inline]
    pub(crate) fn eval_core_with_limb_lattice_and_flare(
        &self,
        p: Point3<f64>,
        limb_d: f64,
        lattice_val: f64,
        flare_offset_mm: f64,
    ) -> f64 {
        let t = self.config.liner_thickness_mm;
        let outer_t = t + flare_offset_mm;
        let k = self.config.skin_fillet_mm;

        let mut core = lattice_val;
        if self.config.inner_skin_mm > 0.0 {
            let inner_hs = limb_d - self.config.inner_skin_mm;
            core = smooth_min(core, inner_hs, k);
        }
        let eff_outer = self.config.effective_outer_skin_mm();
        if eff_outer > 0.0 {
            let outer_hs = (outer_t - eff_outer) - limb_d;
            core = smooth_min(core, outer_hs, k);
        }
        if self.config.flush_flute_count > 0 && eff_outer > 0.0 {
            let d_lo = (self.config.inner_skin_mm + 0.8).min(t - eff_outer - 0.5);
            let d_hi = outer_t - eff_outer;
            if d_hi > d_lo {
                let radial_band = (d_lo - limb_d).max(limb_d - d_hi);
                let ray_sdf = tiered_radial_flute_sdf(
                    p,
                    self.config.flush_axis_xy,
                    self.config.flush_flute_count,
                    self.config.flush_flute_radius_mm,
                );
                // Smooth-subtract internal flush flutes after skin union so razor tips do not detach.
                let flute_sdf = ray_sdf.max(radial_band);
                core = smooth_max(core, -flute_sdf, 0.30);
            }
        }
        core
    }

    /// Evaluates the shell/skin/port envelope using a precomputed `limb_d = limb_sdf.eval(p)`
    /// and optional lattice value, enabling fast short-circuiting in batch evaluation.
    #[inline]
    pub(crate) fn combine_with_limb_and_lattice(
        &self,
        p: Point3<f64>,
        limb_d: f64,
        lattice_val: f64,
    ) -> f64 {
        let t = self.config.liner_thickness_mm;
        let shell = (-limb_d).max(limb_d - t);
        let core = self.eval_core_with_limb_and_lattice(p, limb_d, lattice_val);

        let mut val = shell.max(core);
        if let Some(slab) = self.z_slab {
            val = val.max(slab.eval(p));
        }
        for port in &self.config.drainage_ports {
            val = val.max(-port.eval(p));
        }
        val
    }

    /// Evaluates the fast envelope lower bound (shell, axial slab, and port cuts) before
    /// querying the lattice: returns `Some(val)` when `val > 0.0` is already known outside solid.
    #[inline]
    pub(crate) fn quick_outside_bound(&self, p: Point3<f64>, limb_d: f64) -> Option<f64> {
        let t = self.config.liner_thickness_mm;
        let mut bound = (-limb_d).max(limb_d - t);
        if let Some(slab) = self.z_slab {
            bound = bound.max(slab.eval(p));
        }
        for port in &self.config.drainage_ports {
            bound = bound.max(-port.eval(p));
        }
        if bound > 0.0 {
            Some(bound)
        } else {
            None
        }
    }
}

impl<S: IntervalField, L: IntervalField> HygieneSkinLiner<S, L> {
    /// Builds and validates a [`HygieneSkinLiner`].
    pub fn new(limb_sdf: S, lattice: L, config: HygieneSkinConfig) -> OpResult<Self> {
        config.validate()?;
        let z_slab = match config.z_bounds_mm {
            Some((z0, z1)) => Some(AxialZSlab::new(z0, z1)?),
            None => None,
        };
        Ok(Self {
            limb_sdf,
            lattice,
            config,
            z_slab,
        })
    }

    /// Evaluates conservative `(c_lo, c_hi)` bounds for the hygiene skin + lattice + flush-flute core.
    pub(crate) fn eval_core_interval_with_d(
        &self,
        min: Point3<f64>,
        max: Point3<f64>,
        d_lo: f64,
        d_hi: f64,
    ) -> (f64, f64) {
        self.eval_core_interval_with_d_and_flare(min, max, d_lo, d_hi, 0.0, 0.0)
    }

    /// Evaluates conservative `(c_lo, c_hi)` bounds for the hygiene skin + lattice + flush-flute core
    /// under an outer comfort-brim flare interval `[flare_lo_mm, flare_hi_mm]`.
    pub(crate) fn eval_core_interval_with_d_and_flare(
        &self,
        min: Point3<f64>,
        max: Point3<f64>,
        d_lo: f64,
        d_hi: f64,
        flare_lo_mm: f64,
        flare_hi_mm: f64,
    ) -> (f64, f64) {
        let t = self.config.liner_thickness_mm;
        let (mut c_lo, mut c_hi) = self.lattice.eval_interval(min, max);
        if !c_lo.is_finite() || !c_hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }

        let eff_outer = self.config.effective_outer_skin_mm();
        let k = self.config.skin_fillet_mm;
        if self.config.inner_skin_mm > 0.0 {
            let in_lo = d_lo - self.config.inner_skin_mm;
            let in_hi = d_hi - self.config.inner_skin_mm;
            c_lo = smooth_min(c_lo, in_lo, k);
            c_hi = smooth_min(c_hi, in_hi, k);
        }
        if eff_outer > 0.0 {
            let out_lo = (t + flare_lo_mm - eff_outer) - d_hi;
            let out_hi = (t + flare_hi_mm - eff_outer) - d_lo;
            c_lo = smooth_min(c_lo, out_lo, k);
            c_hi = smooth_min(c_hi, out_hi, k);
        }
        if self.config.flush_flute_count > 0 && eff_outer > 0.0 {
            let d_lo_band = (self.config.inner_skin_mm + 0.8).min(t - eff_outer - 0.5);
            let d_hi_lo = t + flare_lo_mm - eff_outer;
            let d_hi_hi = t + flare_hi_mm - eff_outer;
            if d_hi_hi > d_lo_band {
                let rb_lo = (d_lo_band - d_hi).max(d_lo - d_hi_hi);
                let rb_hi = (d_lo_band - d_lo).max(d_hi - d_hi_lo);
                let (ray_lo, ray_hi) = radial_flute_interval(
                    min,
                    max,
                    self.config.flush_axis_xy,
                    self.config.flush_flute_count,
                    self.config.flush_flute_radius_mm,
                );
                let flute_lo = ray_lo.max(rb_lo);
                let flute_hi = ray_hi.max(rb_hi);
                c_lo = smooth_max(c_lo, -flute_hi, 0.30);
                c_hi = smooth_max(c_hi, -flute_lo, 0.30);
            }
        }
        (c_lo, c_hi)
    }

    /// Evaluates at point `p` with finite validation.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in HygieneSkinLiner::try_eval: {p:?}"
            )));
        }
        let v = self.eval(p);
        if !v.is_finite() {
            return Err(OpError::SdfError(format!(
                "HygieneSkinLiner evaluation produced non-finite value {v} at {p:?}"
            )));
        }
        Ok(v)
    }
}

#[derive(Default)]
struct HygieneSliceScratch {
    limb_ds: Vec<f64>,
    active_indices: Vec<usize>,
    active_points: Vec<Point3<f64>>,
    active_limb_d: Vec<f64>,
    lat_vals: Vec<f64>,
}

thread_local! {
    static HYGIENE_SLICE_SCRATCH: RefCell<HygieneSliceScratch> =
        RefCell::new(HygieneSliceScratch::default());
}

impl<S: ScalarField, L: ScalarField> ScalarField for HygieneSkinLiner<S, L> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        let d = self.limb_sdf.eval(p);
        if !d.is_finite() {
            return f64::NAN;
        }
        if let Some(outside) = self.quick_outside_bound(p, d) {
            return outside;
        }
        let lat = self.lattice.eval(p);
        if !lat.is_finite() {
            return f64::NAN;
        }
        self.combine_with_limb_and_lattice(p, d, lat)
    }

    fn eval_slice_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) {
        out.clear();
        out.resize(points.len(), 0.0);
        if points.is_empty() {
            return;
        }

        let mut eval_with = |scratch: &mut HygieneSliceScratch| {
            self.limb_sdf.eval_slice_into(points, &mut scratch.limb_ds);
            scratch.active_indices.clear();
            scratch.active_points.clear();
            scratch.active_limb_d.clear();

            for (i, &p) in points.iter().enumerate() {
                let d = scratch.limb_ds[i];
                if !d.is_finite() {
                    out[i] = f64::NAN;
                } else if let Some(outside) = self.quick_outside_bound(p, d) {
                    out[i] = outside;
                } else {
                    scratch.active_indices.push(i);
                    scratch.active_points.push(p);
                    scratch.active_limb_d.push(d);
                }
            }

            if !scratch.active_points.is_empty() {
                self.lattice
                    .eval_slice_into(&scratch.active_points, &mut scratch.lat_vals);
                for i in 0..scratch.active_indices.len() {
                    let idx = scratch.active_indices[i];
                    let d = scratch.active_limb_d[i];
                    let lat = scratch.lat_vals[i];
                    if !lat.is_finite() {
                        out[idx] = f64::NAN;
                    } else {
                        out[idx] = self.combine_with_limb_and_lattice(points[idx], d, lat);
                    }
                }
            }
        };

        HYGIENE_SLICE_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                eval_with(&mut scratch);
            } else {
                let mut fallback = HygieneSliceScratch::default();
                eval_with(&mut fallback);
            }
        });
    }
}

impl<S: IntervalField, L: IntervalField> IntervalField for HygieneSkinLiner<S, L> {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (mut z_lo, mut z_hi) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        if let Some(slab) = self.z_slab {
            (z_lo, z_hi) = slab.eval_interval(min, max);
            if !z_lo.is_finite() || !z_hi.is_finite() {
                return (f64::NAN, f64::NAN);
            }
            if z_lo > 0.0 {
                return (z_lo, z_hi);
            }
        }

        let (d_lo, d_hi) = self.limb_sdf.eval_interval(min, max);
        if !d_lo.is_finite() || !d_hi.is_finite() || d_lo > d_hi {
            return (f64::NAN, f64::NAN);
        }

        let t = self.config.liner_thickness_mm;
        let half_t = 0.5 * t;
        let (s_lo, s_hi) = band_interval(d_lo, d_hi, half_t, half_t);

        let mut env_lo = s_lo.max(z_lo);
        let mut env_hi = s_hi.max(z_hi);
        if env_lo > 0.0 {
            return (env_lo, env_hi);
        }

        for port in &self.config.drainage_ports {
            let (p_lo, p_hi) = port.eval_interval(min, max);
            if !p_lo.is_finite() || !p_hi.is_finite() {
                return (f64::NAN, f64::NAN);
            }
            env_lo = env_lo.max(-p_hi);
            env_hi = env_hi.max(-p_lo);
            if env_lo > 0.0 {
                return (env_lo, env_hi);
            }
        }

        let (c_lo, c_hi) = self.eval_core_interval_with_d(min, max, d_lo, d_hi);
        if !c_lo.is_finite() || !c_hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        (env_lo.max(c_lo), env_hi.max(c_hi))
    }
}

/// Summary report from [`verify_open_drainage`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrainageReport {
    /// Void voxels inside the liner wall envelope (`0 <= limb_sdf <= liner_thickness_mm`).
    pub interior_void_voxels: usize,
    /// Interior void voxels reachable from the exterior void through open channels/ports.
    pub drained_void_voxels: usize,
    /// Interior void voxels isolated in blind trapped pockets.
    pub trapped_void_voxels: usize,
    /// Number of disconnected blind trapped cavity components (`0` for washability pass).
    pub trapped_component_count: usize,
    /// Number of explicit drainage ports forming a continuous void path from interior to exterior.
    pub open_port_paths: usize,
    /// Total number of configured drainage ports.
    pub total_ports: usize,
    /// Sampling resolution (`mm`) used for connectivity analysis.
    pub voxel_size_mm: f64,
}

/// Verifies that a washable liner SDF has open drainage connectivity from interior lattice void
/// channels to the exterior (through distal drainage ports / open channels) with zero blind trapped pockets.
pub fn verify_open_drainage<F: ScalarField + ?Sized, S: ScalarField + ?Sized>(
    liner_field: &F,
    limb_sdf: &S,
    liner_thickness_mm: f64,
    drainage_ports: &[DrainagePort],
    bounds_min: Point3<f64>,
    bounds_max: Point3<f64>,
    voxel_size_mm: f64,
) -> OpResult<DrainageReport> {
    validate_aabb(bounds_min, bounds_max)?;
    if !liner_thickness_mm.is_finite() || liner_thickness_mm <= 0.0 {
        return Err(OpError::invalid_parameter(
            "liner_thickness_mm",
            "liner thickness must be finite and > 0 mm",
        ));
    }
    if !voxel_size_mm.is_finite() || voxel_size_mm <= 0.0 {
        return Err(OpError::invalid_parameter(
            "voxel_size_mm",
            "drainage voxel_size_mm must be finite and > 0 mm",
        ));
    }

    let pad = 2.0 * voxel_size_mm;
    let g_min = bounds_min - Vector3::new(pad, pad, pad);
    let g_max = bounds_max + Vector3::new(pad, pad, pad);
    let nx = ((g_max.x - g_min.x) / voxel_size_mm).ceil().max(4.0) as usize;
    let ny = ((g_max.y - g_min.y) / voxel_size_mm).ceil().max(4.0) as usize;
    let nz = ((g_max.z - g_min.z) / voxel_size_mm).ceil().max(4.0) as usize;

    let total = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or_else(|| OpError::invalid_parameter("voxel_size_mm", "drainage grid overflow"))?;
    if total > 4_000_000 {
        return Err(OpError::invalid_parameter(
            "voxel_size_mm",
            format!("drainage grid size {total} exceeds 4M voxel limit"),
        ));
    }

    let mut void_mask = vec![false; total];
    let mut interior_void = vec![false; total];
    let mut exterior_seed = vec![false; total];
    let idx = |ix: usize, iy: usize, iz: usize| (iz * ny + iy) * nx + ix;

    let mut interior_void_voxels = 0usize;
    for iz in 0..nz {
        let z = g_min.z + (iz as f64 + 0.5) * voxel_size_mm;
        for iy in 0..ny {
            let y = g_min.y + (iy as f64 + 0.5) * voxel_size_mm;
            for ix in 0..nx {
                let x = g_min.x + (ix as f64 + 0.5) * voxel_size_mm;
                let p = Point3::new(x, y, z);
                let val = liner_field.eval(p);
                let d = limb_sdf.eval(p);
                if !val.is_finite() || !d.is_finite() {
                    return Err(OpError::SdfError(format!(
                        "non-finite SDF during drainage verification at {p:?}"
                    )));
                }
                let k = idx(ix, iy, iz);
                if val > 0.0 {
                    void_mask[k] = true;
                    if d >= 0.0 && d <= liner_thickness_mm {
                        interior_void[k] = true;
                        interior_void_voxels += 1;
                    }
                    let on_grid_boundary =
                        ix == 0 || ix + 1 == nx || iy == 0 || iy + 1 == ny || iz == 0 || iz + 1 == nz;
                    if d > liner_thickness_mm + 0.25 * voxel_size_mm || on_grid_boundary {
                        exterior_seed[k] = true;
                    }
                }
            }
        }
    }

    let mut drained = vec![false; total];
    let mut queue = VecDeque::new();
    for (k, &is_ext) in exterior_seed.iter().enumerate() {
        if is_ext && void_mask[k] {
            drained[k] = true;
            queue.push_back(k);
        }
    }

    while let Some(cur) = queue.pop_front() {
        let iz = cur / (nx * ny);
        let rem = cur % (nx * ny);
        let iy = rem / nx;
        let ix = rem % nx;

        // 26-connectivity (Jordan dual of 6-connected solid walls) for void drainage flow.
        for dz in -1isize..=1 {
            let nz_i = iz as isize + dz;
            if nz_i < 0 || nz_i >= nz as isize {
                continue;
            }
            for dy in -1isize..=1 {
                let ny_i = iy as isize + dy;
                if ny_i < 0 || ny_i >= ny as isize {
                    continue;
                }
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let nx_i = ix as isize + dx;
                    if nx_i < 0 || nx_i >= nx as isize {
                        continue;
                    }
                    let nk = idx(nx_i as usize, ny_i as usize, nz_i as usize);
                    if void_mask[nk] && !drained[nk] {
                        drained[nk] = true;
                        queue.push_back(nk);
                    }
                }
            }
        }
    }

    let mut drained_void_voxels = 0usize;
    let mut trapped_void_voxels = 0usize;
    for k in 0..total {
        if interior_void[k] {
            if drained[k] {
                drained_void_voxels += 1;
            } else {
                trapped_void_voxels += 1;
            }
        }
    }

    // Count disconnected blind trapped cavity components inside the liner wall.
    let mut visited_trap = vec![false; total];
    let mut trapped_component_count = 0usize;
    let mut max_trap_comp = 0usize;
    let mut sample_trap = None;
    for start in 0..total {
        if !interior_void[start] || drained[start] || visited_trap[start] {
            continue;
        }
        trapped_component_count += 1;
        let mut comp_sz = 0usize;
        visited_trap[start] = true;
        queue.push_back(start);
        while let Some(cur) = queue.pop_front() {
            comp_sz += 1;
            let iz = cur / (nx * ny);
            let rem = cur % (nx * ny);
            let iy = rem / nx;
            let ix = rem % nx;
            if sample_trap.is_none() {
                let p = Point3::new(
                    g_min.x + (ix as f64 + 0.5) * voxel_size_mm,
                    g_min.y + (iy as f64 + 0.5) * voxel_size_mm,
                    g_min.z + (iz as f64 + 0.5) * voxel_size_mm,
                );
                sample_trap = Some((p, limb_sdf.eval(p), liner_field.eval(p)));
            }
            let nbrs = [
                (ix.wrapping_sub(1), iy, iz, ix > 0),
                (ix + 1, iy, iz, ix + 1 < nx),
                (ix, iy.wrapping_sub(1), iz, iy > 0),
                (ix, iy + 1, iz, iy + 1 < ny),
                (ix, iy, iz.wrapping_sub(1), iz > 0),
                (ix, iy, iz + 1, iz + 1 < nz),
            ];
            for (nx_i, ny_i, nz_i, ok) in nbrs {
                if !ok {
                    continue;
                }
                let nk = idx(nx_i, ny_i, nz_i);
                if interior_void[nk] && !drained[nk] && !visited_trap[nk] {
                    visited_trap[nk] = true;
                    queue.push_back(nk);
                }
            }
        }
        max_trap_comp = max_trap_comp.max(comp_sz);
    }

    // Verify each explicit drainage port remains open end-to-end along its axis.
    let mut open_port_paths = 0usize;
    for port in drainage_ports {
        let len = (port.end_mm - port.start_mm).norm();
        let steps = (len / (0.5 * voxel_size_mm)).ceil().max(4.0) as usize;
        let mut all_open = true;
        for s in 0..=steps {
            let u = s as f64 / steps as f64;
            let p = port.start_mm + (port.end_mm - port.start_mm) * u;
            if liner_field.eval(p) <= 0.0 {
                all_open = false;
                break;
            }
        }
        if all_open {
            open_port_paths += 1;
        }
    }

    if !drainage_ports.is_empty() && open_port_paths < drainage_ports.len() {
        return Err(OpError::DrainageViolation(format!(
            "only {open_port_paths}/{} drainage ports are open end-to-end",
            drainage_ports.len()
        )));
    }
    if trapped_void_voxels > 0 {
        return Err(OpError::DrainageViolation(format!(
            "detected {trapped_void_voxels} trapped void voxels in {trapped_component_count} blind cavity component(s) (max_comp={max_trap_comp}, sample={sample_trap:?})"
        )));
    }
    if interior_void_voxels > 0 && drained_void_voxels == 0 {
        return Err(OpError::DrainageViolation(
            "no interior lattice void voxels connect to exterior drainage".to_string(),
        ));
    }

    Ok(DrainageReport {
        interior_void_voxels,
        drained_void_voxels,
        trapped_void_voxels,
        trapped_component_count,
        open_port_paths,
        total_ports: drainage_ports.len(),
        voxel_size_mm,
    })
}

#[cfg(test)]
mod tests {
    use op_core::{ConstantField, DeterministicRng, LinerSocketInterface};
    use op_rectify::{build_coupled_liner_socket_sdfs, generate_transtibial_limb};

    use super::*;
    use crate::blend::{BlendLatticeSpec, BlendedLatticeField, ConstantWeights};
    use crate::unit_cells::TopologyKind;

    #[test]
    fn hygiene_skin_validation_and_interval_soundness() {
        let tt = generate_transtibial_limb(160.0, 52.0, 34.0, 35.0, false, false, 24, 32, 7)
            .expect("TT limb");
        let iface = LinerSocketInterface::default();
        let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 6.0, &iface).expect("coupled");
        let distal_apex = tt.landmark_coords["distal_end"].to_point3();

        // Sealed membrane with zero drainage ports must emit DrainageViolation.
        let no_ports = HygieneSkinConfig {
            mode: HygieneSkinMode::MembraneWithDrainage,
            liner_thickness_mm: 6.0,
            inner_skin_mm: 1.0,
            outer_skin_mm: 1.0,
            skin_fillet_mm: 0.3,
            z_bounds_mm: None,
            drainage_ports: Vec::new(),
            flush_flute_count: 36,
            flush_flute_radius_mm: 1.1,
            flush_axis_xy: [distal_apex.x, distal_apex.y],
        };
        assert!(matches!(
            no_ports.validate(),
            Err(OpError::DrainageViolation(_))
        ));

        // Excessive skin thickness must fail cleanly.
        let mut too_thick = HygieneSkinConfig::open_channel(6.0).unwrap();
        too_thick.inner_skin_mm = 5.8;
        assert!(matches!(
            too_thick.validate(),
            Err(OpError::InvalidParameter { .. })
        ));

        let cfg = HygieneSkinConfig::membrane_with_distal_ports(distal_apex, 6.0)
            .unwrap()
            .with_z_bounds(-175.0, 15.0)
            .unwrap();
        let lattice = BlendedLatticeField::new(
            BlendLatticeSpec::default(),
            ConstantWeights::pure(TopologyKind::Gyroid),
            ConstantField::new(0.32).unwrap(),
        )
        .unwrap();
        let liner = HygieneSkinLiner::new(coupled.limb_sdf.clone(), lattice, cfg).unwrap();

        let (bmin, bmax) = coupled.limb_sdf.bounds();
        let mut rng = DeterministicRng::new(0x5A1A_6E01);
        for _ in 0..60 {
            let x0 = rng.range_f64(bmin.x - 8.0, bmax.x);
            let y0 = rng.range_f64(bmin.y - 8.0, bmax.y);
            let z0 = rng.range_f64(bmin.z - 8.0, 20.0);
            let min = Point3::new(x0, y0, z0);
            let max = Point3::new(
                x0 + rng.range_f64(0.5, 10.0),
                y0 + rng.range_f64(0.5, 10.0),
                z0 + rng.range_f64(0.5, 10.0),
            );
            let (lo, hi) = liner.eval_interval(min, max);
            assert!(lo.is_finite() && hi.is_finite() && lo <= hi);
            for _ in 0..12 {
                let p = Point3::new(
                    rng.range_f64(min.x, max.x),
                    rng.range_f64(min.y, max.y),
                    rng.range_f64(min.z, max.z),
                );
                let v = liner.try_eval(p).unwrap();
                assert!(
                    v >= lo - 1e-9 && v <= hi + 1e-9,
                    "hygiene interval [{lo}, {hi}] failed to bound {v} at {p:?}"
                );
            }
        }
    }

    struct TrappedPocketTestField;
    impl ScalarField for TrappedPocketTestField {
        fn eval(&self, p: Point3<f64>) -> f64 {
            // Hollow thick spherical shell: solid in [6, 12], trapped interior void in [0, 6).
            let r = p.coords.norm();
            (6.0 - r).max(r - 12.0)
        }
    }

    struct BallDistField;
    impl ScalarField for BallDistField {
        fn eval(&self, p: Point3<f64>) -> f64 {
            p.coords.norm() - 4.0
        }
    }

    #[test]
    fn hygiene_skin_detects_trapped_blind_cavity() {
        let bmin = Point3::new(-14.0, -14.0, -14.0);
        let bmax = Point3::new(14.0, 14.0, 14.0);
        let err = verify_open_drainage(
            &TrappedPocketTestField,
            &BallDistField,
            8.0,
            &[],
            bmin,
            bmax,
            1.5,
        )
        .expect_err("sealed hollow shell must fail drainage check");
        assert!(matches!(err, OpError::DrainageViolation(_)), "got {err:?}");
    }

    #[test]
    fn open_channel_with_distal_ports_and_pore_clearance_validation() {
        let apex = Point3::new(0.0, 0.0, -160.0);
        let open_cfg = HygieneSkinConfig::open_channel_with_distal_ports(apex, 6.0)
            .expect("open_channel_with_distal_ports must succeed");
        assert_eq!(open_cfg.mode, HygieneSkinMode::OpenChannel);
        assert_eq!(open_cfg.effective_outer_skin_mm(), 0.0);
        assert_eq!(open_cfg.drainage_ports.len(), 5);
        for port in &open_cfg.drainage_ports {
            assert!(
                2.0 * port.radius_mm >= HygieneSkinConfig::MIN_HYDRAULIC_PORE_DIAMETER_MM,
                "auto-placed port diameter {} < 2.0 mm",
                2.0 * port.radius_mm
            );
        }

        let mem_cfg = HygieneSkinConfig::membrane_with_distal_ports(apex, 6.0)
            .expect("membrane_with_distal_ports must succeed");
        assert_eq!(mem_cfg.drainage_ports.len(), 5);
        assert!(
            2.0 * mem_cfg.flush_flute_radius_mm >= HygieneSkinConfig::MIN_HYDRAULIC_PORE_DIAMETER_MM
        );

        // Under-sized drainage port (< 2.0 mm diameter) must fail with DrainageViolation.
        let narrow_port = DrainagePort::new(
            Point3::new(0.0, 0.0, -150.0),
            Point3::new(0.0, 0.0, -172.0),
            0.75,
        )
        .unwrap();
        let err_port = open_cfg
            .clone()
            .with_drainage_ports(vec![narrow_port])
            .expect_err("< 2.0 mm port diameter must fail validation");
        assert!(matches!(err_port, OpError::DrainageViolation(_)));

        // Under-sized flush flute (< 2.0 mm channel width) must fail with DrainageViolation.
        let mut narrow_flute = mem_cfg;
        narrow_flute.flush_flute_radius_mm = 0.75;
        let err_flute = narrow_flute
            .validate()
            .expect_err("< 2.0 mm flush flute width must fail validation");
        assert!(matches!(err_flute, OpError::DrainageViolation(_)));
    }
}
