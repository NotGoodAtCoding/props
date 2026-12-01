//! Rigid outer socket synthesis from `socket_inner_sdf` + structural wall (`3.5-5.0 mm`)
//! + smooth-min filleted ISO 4-hole European pyramid adapter mount + optional Gyroid-aligned
//! passive ventilation ports.
//!
//! All coordinates are strictly in millimeters (`mm`, right-handed Z-up with `+Z` proximal).
//! Sign convention: `< 0` inside solid, `0` on surface, `> 0` outside/void.

use std::cmp::Ordering;

use nalgebra::{Point3, Vector3};
use op_core::{
    eval_lipschitz_interval, validate_aabb, IntervalField, OpError, OpResult, ScalarField,
};
use serde::{Deserialize, Serialize};

use crate::blend::TopologyWeightField;
use crate::bridge::{smooth_min, AxialZSlab};
use crate::mating::{MatedEnvelope, MatingFeatureConfig};
use crate::mesher::{BatchIntervalField, ScalarBatchAdapter};

mod point3_serde {
    use nalgebra::Point3;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(p: &Point3<f64>, serializer: S) -> Result<S::Ok, S::Error> {
        [p.x, p.y, p.z].serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Point3<f64>, D::Error> {
        let [x, y, z] = <[f64; 3]>::deserialize(deserializer)?;
        Ok(Point3::new(x, y, z))
    }
}

/// ISO-standard 4-hole European pyramid adapter mount specification at the distal socket end.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PyramidMountSpec {
    /// Bolt circle diameter (`50.8 mm` standard European 4-hole pyramid pattern).
    pub bcd_mm: f64,
    /// M6 mounting bore radius (`mm`, `3.3 mm` standard M6 clearance/insert bore).
    pub hole_radius_mm: f64,
    /// Blind bolt bore depth upward from distal mounting face (`mm`).
    pub bore_depth_mm: f64,
    /// Outer cylindrical mount boss radius (`mm`, default `36.0 mm`).
    pub boss_radius_mm: f64,
    /// Additional distal wall standoff below the socket outer dome (`mm`, gives ISO 10328 distal thickness).
    pub distal_standoff_mm: f64,
    /// Smooth-min fillet radius (`mm`) blending the pyramid mount boss into the socket outer dome.
    pub fillet_radius_mm: f64,
    /// Azimuth angle of the first M6 hole (`45.0 deg` places 4 holes on diagonals clear of A/P/M/L axes).
    pub azimuth_offset_deg: f64,
}

impl Default for PyramidMountSpec {
    fn default() -> Self {
        Self {
            bcd_mm: 50.8,
            hole_radius_mm: 3.3,
            bore_depth_mm: 8.5,
            boss_radius_mm: 36.0,
            distal_standoff_mm: 8.0,
            fillet_radius_mm: 6.0,
            azimuth_offset_deg: 45.0,
        }
    }
}

impl PyramidMountSpec {
    /// Standard European 4-hole pyramid bolt circle diameter (`mm`).
    pub const EUROPEAN_BCD_MM: f64 = 50.8;

    /// Validates pyramid mount dimensions and minimum solid ligament above M6 bores.
    pub fn validate(&self, socket_wall_thickness_mm: f64) -> OpResult<()> {
        for (name, val) in [
            ("pyramid_mount.bcd_mm", self.bcd_mm),
            ("pyramid_mount.hole_radius_mm", self.hole_radius_mm),
            ("pyramid_mount.bore_depth_mm", self.bore_depth_mm),
            ("pyramid_mount.boss_radius_mm", self.boss_radius_mm),
            ("pyramid_mount.distal_standoff_mm", self.distal_standoff_mm),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(OpError::invalid_parameter(
                    name,
                    "must be finite and > 0 mm",
                ));
            }
        }
        if !self.fillet_radius_mm.is_finite() || self.fillet_radius_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "pyramid_mount.fillet_radius_mm",
                "fillet radius must be finite and >= 0 mm",
            ));
        }
        if !self.azimuth_offset_deg.is_finite() {
            return Err(OpError::invalid_parameter(
                "pyramid_mount.azimuth_offset_deg",
                "azimuth offset must be finite",
            ));
        }
        if self.bcd_mm < 20.0 {
            return Err(OpError::invalid_parameter(
                "pyramid_mount.bcd_mm",
                "bolt circle diameter must be >= 20.0 mm",
            ));
        }
        if !(2.0..=6.0).contains(&self.hole_radius_mm) {
            return Err(OpError::invalid_parameter(
                "pyramid_mount.hole_radius_mm",
                "M6 mounting bore radius must be within [2.0, 6.0] mm",
            ));
        }
        let min_boss_r = 0.5 * self.bcd_mm + self.hole_radius_mm + 3.5;
        if self.boss_radius_mm < min_boss_r {
            return Err(OpError::invalid_parameter(
                "pyramid_mount.boss_radius_mm",
                format!(
                    "boss radius ({:.2} mm) must be >= {min_boss_r:.2} mm to preserve >= 3.5 mm radial wall around holes",
                    self.boss_radius_mm
                ),
            ));
        }
        if self.distal_standoff_mm < 4.0 {
            return Err(OpError::invalid_parameter(
                "pyramid_mount.distal_standoff_mm",
                "distal standoff must be >= 4.0 mm",
            ));
        }
        let total_distal_wall = socket_wall_thickness_mm + self.distal_standoff_mm;
        if self.bore_depth_mm < 4.0 || self.bore_depth_mm > total_distal_wall - 3.5 {
            return Err(OpError::invalid_parameter(
                "pyramid_mount.bore_depth_mm",
                format!(
                    "bore_depth_mm ({:.2}) must be within [4.0, {:.2}] mm so >= 3.5 mm solid distal wall remains above bores",
                    self.bore_depth_mm,
                    total_distal_wall - 3.5
                ),
            ));
        }
        Ok(())
    }

    /// Returns the `[x, y]` centers of the 4 mounting bores relative to `center_xy`.
    pub fn hole_centers_xy(&self, center_xy: [f64; 2]) -> [[f64; 2]; 4] {
        let r_bc = 0.5 * self.bcd_mm;
        let base_rad = self.azimuth_offset_deg.to_radians();
        let mut out = [[0.0; 2]; 4];
        for (q, slot) in out.iter_mut().enumerate() {
            let theta = base_rad + q as f64 * std::f64::consts::FRAC_PI_2;
            let (s, c) = theta.sin_cos();
            *slot = [center_xy[0] + r_bc * c, center_xy[1] + r_bc * s];
        }
        out
    }
}

/// Radial passive ventilation port carved cleanly through the rigid socket wall.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VentPort {
    /// Inner endpoint inside the liner-socket clearance gap (`mm`).
    #[serde(with = "point3_serde")]
    pub start_mm: Point3<f64>,
    /// Outer endpoint strictly outside the rigid socket exterior (`mm`).
    #[serde(with = "point3_serde")]
    pub end_mm: Point3<f64>,
    /// Cylindrical bore radius (`mm`).
    pub radius_mm: f64,
}

impl VentPort {
    /// Creates and validates a radial passive ventilation port.
    pub fn new(start_mm: Point3<f64>, end_mm: Point3<f64>, radius_mm: f64) -> OpResult<Self> {
        let port = Self {
            start_mm,
            end_mm,
            radius_mm,
        };
        port.validate()?;
        Ok(port)
    }

    /// Validates endpoints, positive radius, and non-degenerate bore length.
    pub fn validate(&self) -> OpResult<()> {
        if !self.start_mm.coords.iter().all(|v| v.is_finite())
            || !self.end_mm.coords.iter().all(|v| v.is_finite())
        {
            return Err(OpError::invalid_parameter(
                "vent_port",
                "vent port endpoints must have finite coordinates",
            ));
        }
        if !self.radius_mm.is_finite() || self.radius_mm < 1.0 {
            return Err(OpError::invalid_parameter(
                "vent_port.radius_mm",
                "vent port radius must be finite and >= 1.0 mm",
            ));
        }
        if (self.end_mm - self.start_mm).norm() <= 1e-6 {
            return Err(OpError::invalid_parameter(
                "vent_port",
                "vent port start_mm and end_mm must be distinct",
            ));
        }
        Ok(())
    }

    #[inline]
    fn eval_distance_to_segment(&self, p: Point3<f64>) -> f64 {
        let ab = self.end_mm - self.start_mm;
        let ap = p - self.start_mm;
        let ab2 = ab.norm_squared();
        let t = if ab2 > 0.0 {
            (ap.dot(&ab) / ab2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let closest = self.start_mm + ab * t;
        (p - closest).norm()
    }
}

impl ScalarField for VentPort {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        self.eval_distance_to_segment(p) - self.radius_mm
    }
}

impl IntervalField for VentPort {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        eval_lipschitz_interval(self, min, max, 1.0)
    }
}

/// Configuration for deterministic placement of optional passive ventilation ports over Gyroid zones.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VentilationConfig {
    /// Cylindrical vent bore radius (`mm`, default `2.5 mm`).
    pub port_radius_mm: f64,
    /// Minimum normalized Gyroid topology weight `w_gyroid in [0, 1]` required to place a vent.
    pub min_gyroid_weight: f64,
    /// Minimum center-to-center spacing between adjacent vent ports (`mm`).
    pub min_port_spacing_mm: f64,
    /// Maximum number of passive vents to place.
    pub max_ports: usize,
    /// Axial search step (`mm`).
    pub axial_step_mm: f64,
    /// Circumferential angular sample count per axial ring.
    pub angular_steps: usize,
}

impl Default for VentilationConfig {
    fn default() -> Self {
        Self {
            port_radius_mm: 2.5,
            min_gyroid_weight: 0.40,
            min_port_spacing_mm: 16.0,
            max_ports: 10,
            axial_step_mm: 12.0,
            angular_steps: 24,
        }
    }
}

impl VentilationConfig {
    /// Validates passive ventilation sampling parameters.
    pub fn validate(&self) -> OpResult<()> {
        if !self.port_radius_mm.is_finite() || !(1.2..=6.0).contains(&self.port_radius_mm) {
            return Err(OpError::invalid_parameter(
                "vent.port_radius_mm",
                "vent port radius must be finite and within [1.2, 6.0] mm",
            ));
        }
        if !self.min_gyroid_weight.is_finite() || !(0.0..=1.0).contains(&self.min_gyroid_weight) {
            return Err(OpError::invalid_parameter(
                "vent.min_gyroid_weight",
                "min_gyroid_weight must be finite and within [0.0, 1.0]",
            ));
        }
        if !self.min_port_spacing_mm.is_finite()
            || self.min_port_spacing_mm < 2.5 * self.port_radius_mm
        {
            return Err(OpError::invalid_parameter(
                "vent.min_port_spacing_mm",
                "min_port_spacing_mm must be finite and >= 2.5 * port_radius_mm",
            ));
        }
        if !self.axial_step_mm.is_finite() || self.axial_step_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "vent.axial_step_mm",
                "axial_step_mm must be finite and > 0 mm",
            ));
        }
        if self.angular_steps < 6 {
            return Err(OpError::invalid_parameter(
                "vent.angular_steps",
                "angular_steps must be >= 6",
            ));
        }
        Ok(())
    }
}

/// Deterministically places optional passive ventilation ports along outward socket normals
/// in Gyroid-dominant zones (`w_gyroid >= vent_cfg.min_gyroid_weight`), clear of the distal
/// keyway and proximal retention brim.
pub fn generate_gyroid_aligned_vents<S: ScalarField + ?Sized, W: TopologyWeightField + ?Sized>(
    socket_inner: &S,
    weights: &W,
    wall_thickness_mm: f64,
    mating: &MatingFeatureConfig,
    vent_cfg: &VentilationConfig,
    proximal_trim_z_mm: f64,
) -> OpResult<Vec<VentPort>> {
    if !wall_thickness_mm.is_finite() || wall_thickness_mm <= 0.0 {
        return Err(OpError::invalid_parameter(
            "wall_thickness_mm",
            "socket wall thickness must be finite and > 0 mm",
        ));
    }
    if !proximal_trim_z_mm.is_finite() {
        return Err(OpError::invalid_parameter(
            "proximal_trim_z_mm",
            "proximal trim Z must be finite",
        ));
    }
    mating.validate()?;
    vent_cfg.validate()?;
    if vent_cfg.max_ports == 0 {
        return Ok(Vec::new());
    }

    let (_, kw_top) = mating.keyway_z_range();
    let (brim_lo, _) = mating.brim_z_range();
    let z_lo = kw_top + 10.0 + vent_cfg.port_radius_mm;
    let z_hi = brim_lo.min(proximal_trim_z_mm) - 6.0 - vent_cfg.port_radius_mm;
    if z_lo >= z_hi {
        return Ok(Vec::new());
    }

    let cx = mating.distal_apex.x;
    let cy = mating.distal_apex.y;

    #[derive(Clone, Copy)]
    struct Candidate {
        gyroid_w: f64,
        z: f64,
        theta: f64,
        surf: Point3<f64>,
        normal: Vector3<f64>,
    }

    let mut candidates = Vec::new();
    let n_z = (((z_hi - z_lo) / vent_cfg.axial_step_mm).floor() as usize) + 1;
    for iz in 0..n_z {
        let z = if n_z == 1 {
            0.5 * (z_lo + z_hi)
        } else {
            z_lo + (z_hi - z_lo) * (iz as f64 / (n_z - 1) as f64)
        };
        for ia in 0..vent_cfg.angular_steps {
            let theta = std::f64::consts::TAU * (ia as f64) / (vent_cfg.angular_steps as f64);
            let (st, ct) = theta.sin_cos();

            // Ray-march radially outward to locate the socket_inner == 0 wall.
            let mut prev_r = 5.0;
            let prev_v = socket_inner.eval(Point3::new(cx + prev_r * ct, cy + prev_r * st, z));
            if !prev_v.is_finite() || prev_v > 0.0 {
                continue;
            }

            let mut bracket = None;
            let mut r = prev_r + 2.0;
            while r <= 200.0 {
                let v = socket_inner.eval(Point3::new(cx + r * ct, cy + r * st, z));
                if !v.is_finite() {
                    break;
                }
                if v >= 0.0 {
                    bracket = Some((prev_r, r));
                    break;
                }
                prev_r = r;
                r += 2.0;
            }
            let Some((mut r0, mut r1)) = bracket else {
                continue;
            };
            for _ in 0..8 {
                let rm = 0.5 * (r0 + r1);
                let vm = socket_inner.eval(Point3::new(cx + rm * ct, cy + rm * st, z));
                if vm <= 0.0 {
                    r0 = rm;
                } else {
                    r1 = rm;
                }
            }
            let r_surf = 0.5 * (r0 + r1);
            let surf = Point3::new(cx + r_surf * ct, cy + r_surf * st, z);

            let w = weights.eval_weights(surf);
            let gyroid_w = w[0];
            if !gyroid_w.is_finite() || gyroid_w < vent_cfg.min_gyroid_weight {
                continue;
            }

            // Outward unit normal via central finite difference of socket_inner.
            let eps = 0.5;
            let gx = socket_inner.eval(Point3::new(surf.x + eps, surf.y, surf.z))
                - socket_inner.eval(Point3::new(surf.x - eps, surf.y, surf.z));
            let gy = socket_inner.eval(Point3::new(surf.x, surf.y + eps, surf.z))
                - socket_inner.eval(Point3::new(surf.x, surf.y - eps, surf.z));
            let gz = socket_inner.eval(Point3::new(surf.x, surf.y, surf.z + eps))
                - socket_inner.eval(Point3::new(surf.x, surf.y, surf.z - eps));
            let grad = Vector3::new(gx, gy, gz);
            let norm = grad.norm();
            let normal = if norm > 1e-9 && norm.is_finite() {
                grad / norm
            } else {
                Vector3::new(ct, st, 0.0)
            };

            candidates.push(Candidate {
                gyroid_w,
                z,
                theta,
                surf,
                normal,
            });
        }
    }

    candidates.sort_by(|a, b| {
        b.gyroid_w
            .partial_cmp(&a.gyroid_w)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.z.partial_cmp(&b.z).unwrap_or(Ordering::Equal))
            .then_with(|| a.theta.partial_cmp(&b.theta).unwrap_or(Ordering::Equal))
    });

    let mut chosen_centers: Vec<Point3<f64>> = Vec::new();
    let mut ports = Vec::new();
    for cand in candidates {
        if ports.len() >= vent_cfg.max_ports {
            break;
        }
        if chosen_centers
            .iter()
            .any(|&c| (c - cand.surf).norm() < vent_cfg.min_port_spacing_mm)
        {
            continue;
        }
        let start = cand.surf - cand.normal * 2.5;
        let end = cand.surf + cand.normal * (wall_thickness_mm + 3.0);
        ports.push(VentPort::new(start, end, vent_cfg.port_radius_mm)?);
        chosen_centers.push(cand.surf);
    }

    Ok(ports)
}

/// Configuration for [`RigidSocketField`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RigidSocketConfig {
    /// Structural rigid socket wall thickness (`3.5-5.0 mm` nominal, default `4.0 mm`).
    pub wall_thickness_mm: f64,
    /// Proximal flat cuff trimline height along `+Z` (`mm`).
    pub proximal_trim_z_mm: f64,
    /// Shared mating interface configuration (female keyway slot + female retention undercut).
    pub mating: MatingFeatureConfig,
    /// Distal ISO 4-hole European pyramid mount specification.
    pub pyramid_mount: PyramidMountSpec,
    /// Optional passive ventilation ports carved through the socket wall.
    pub vent_ports: Vec<VentPort>,
}

impl RigidSocketConfig {
    /// Minimum clinical rigid socket structural wall thickness (`mm`).
    pub const MIN_WALL_THICKNESS_MM: f64 = 3.5;
    /// Default clinical rigid socket structural wall thickness (`mm`).
    pub const DEFAULT_WALL_THICKNESS_MM: f64 = 4.0;

    /// Builds a validated [`RigidSocketConfig`] with `4.0 mm` wall and default ISO pyramid mount.
    pub fn new(mating: MatingFeatureConfig, proximal_trim_z_mm: f64) -> OpResult<Self> {
        let cfg = Self {
            wall_thickness_mm: Self::DEFAULT_WALL_THICKNESS_MM,
            proximal_trim_z_mm,
            mating,
            pyramid_mount: PyramidMountSpec::default(),
            vent_ports: Vec::new(),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Updates wall thickness (`3.5-8.0 mm`) and re-validates.
    pub fn with_wall_thickness(mut self, wall_thickness_mm: f64) -> OpResult<Self> {
        self.wall_thickness_mm = wall_thickness_mm;
        self.validate()?;
        Ok(self)
    }

    /// Updates pyramid mount specification and re-validates.
    pub fn with_pyramid_mount(mut self, pyramid_mount: PyramidMountSpec) -> OpResult<Self> {
        self.pyramid_mount = pyramid_mount;
        self.validate()?;
        Ok(self)
    }

    /// Attaches passive ventilation ports and re-validates.
    pub fn with_vent_ports(mut self, vent_ports: Vec<VentPort>) -> OpResult<Self> {
        self.vent_ports = vent_ports;
        self.validate()?;
        Ok(self)
    }

    /// Bottom Z coordinate of the flat distal pyramid mounting face (`mm`).
    #[inline]
    pub fn z_mount_bottom_mm(&self) -> f64 {
        let total_offset = self.mating.liner_thickness_mm
            + self.mating.interface.nominal_radial_clearance_mm;
        self.mating.distal_apex.z
            - total_offset
            - self.wall_thickness_mm
            - self.pyramid_mount.distal_standoff_mm
    }

    /// Total solid distal wall thickness under the liner apex (`mm`).
    #[inline]
    pub fn total_distal_wall_mm(&self) -> f64 {
        self.wall_thickness_mm + self.pyramid_mount.distal_standoff_mm
    }

    /// Validates structural wall thickness, trimline, mating clearances, pyramid mount, and vents.
    pub fn validate(&self) -> OpResult<()> {
        self.mating.validate()?;
        if !self.wall_thickness_mm.is_finite()
            || !(Self::MIN_WALL_THICKNESS_MM..=8.0).contains(&self.wall_thickness_mm)
        {
            return Err(OpError::invalid_parameter(
                "wall_thickness_mm",
                format!(
                    "rigid socket structural wall must be finite and within [{}, 8.0] mm",
                    Self::MIN_WALL_THICKNESS_MM
                ),
            ));
        }
        if !self.proximal_trim_z_mm.is_finite() {
            return Err(OpError::invalid_parameter(
                "proximal_trim_z_mm",
                "proximal_trim_z_mm must be finite",
            ));
        }
        let (_, brim_hi) = self.mating.brim_z_range();
        if self.proximal_trim_z_mm <= self.mating.brim_z_mm + 1.0 {
            return Err(OpError::invalid_parameter(
                "proximal_trim_z_mm",
                format!(
                    "proximal_trim_z_mm ({:.2}) must sit above retention brim center ({:.2}; brim top={:.2})",
                    self.proximal_trim_z_mm, self.mating.brim_z_mm, brim_hi
                ),
            ));
        }
        self.pyramid_mount.validate(self.wall_thickness_mm)?;
        for port in &self.vent_ports {
            port.validate()?;
        }
        Ok(())
    }
}

/// Exact AABB distance bounds for `sqrt((x - cx)^2 + (y - cy)^2) - radius` in the XY plane.
#[inline]
fn xy_circle_interval(
    min: Point3<f64>,
    max: Point3<f64>,
    cx: f64,
    cy: f64,
    radius_mm: f64,
) -> (f64, f64) {
    let dx_lo = if min.x <= cx && cx <= max.x {
        0.0
    } else {
        (min.x - cx).abs().min((max.x - cx).abs())
    };
    let dy_lo = if min.y <= cy && cy <= max.y {
        0.0
    } else {
        (min.y - cy).abs().min((max.y - cy).abs())
    };
    let dx_hi = (min.x - cx).abs().max((max.x - cx).abs());
    let dy_hi = (min.y - cy).abs().max((max.y - cy).abs());
    (
        dx_lo.hypot(dy_lo) - radius_mm,
        dx_hi.hypot(dy_hi) - radius_mm,
    )
}

/// Synthesizes the complete watertight rigid outer prosthetic socket SDF:
/// - `socket_inner_mated` (nominal clearance + female distal keyway slot + female retention undercut)
/// - Structural outer wall (`3.5-5.0 mm`)
/// - Smooth-min filleted ISO 4-hole European pyramid mount (`50.8 mm` BCD, 4 M6 bores with 45-deg roof)
/// - Optional Gyroid-aligned passive ventilation ports.
#[derive(Debug, Clone)]
pub struct RigidSocketField<S> {
    socket_inner: MatedEnvelope<S>,
    config: RigidSocketConfig,
    z_slab: AxialZSlab,
    z_mount_bot: f64,
    boss_z_slab: AxialZSlab,
    hole_centers_xy: [[f64; 2]; 4],
}

impl<S: IntervalField> RigidSocketField<S> {
    /// Constructs and validates a [`RigidSocketField`] from `limb_sdf` and [`RigidSocketConfig`].
    pub fn new(limb_sdf: S, config: RigidSocketConfig) -> OpResult<Self> {
        config.validate()?;
        let socket_inner = MatedEnvelope::socket_inner(limb_sdf, &config.mating)?;
        let z_mount_bot = config.z_mount_bottom_mm();
        let total_offset = config.mating.liner_thickness_mm
            + config.mating.interface.nominal_radial_clearance_mm;
        let z_mount_top = config.mating.distal_apex.z - total_offset + 6.0;
        let z_slab = AxialZSlab::new(z_mount_bot, config.proximal_trim_z_mm)?;
        let boss_z_slab = AxialZSlab::new(z_mount_bot, z_mount_top)?;
        let hole_centers_xy = config
            .pyramid_mount
            .hole_centers_xy([config.mating.distal_apex.x, config.mating.distal_apex.y]);

        Ok(Self {
            socket_inner,
            config,
            z_slab,
            z_mount_bot,
            boss_z_slab,
            hole_centers_xy,
        })
    }

    pub fn socket_inner(&self) -> &MatedEnvelope<S> {
        &self.socket_inner
    }

    pub const fn config(&self) -> &RigidSocketConfig {
        &self.config
    }

    pub const fn z_mount_bottom_mm(&self) -> f64 {
        self.z_mount_bot
    }

    pub const fn hole_centers_xy(&self) -> &[[f64; 2]; 4] {
        &self.hole_centers_xy
    }

    /// Evaluates at `p` with finite validation.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in RigidSocketField::try_eval: {p:?}"
            )));
        }
        let v = self.eval(p);
        if !v.is_finite() {
            return Err(OpError::SdfError(format!(
                "RigidSocketField evaluation produced non-finite value {v} at {p:?}"
            )));
        }
        Ok(v)
    }

    #[inline]
    fn eval_boss_cylinder(&self, p: Point3<f64>) -> f64 {
        let cx = self.config.mating.distal_apex.x;
        let cy = self.config.mating.distal_apex.y;
        let r_d = (p.x - cx).hypot(p.y - cy) - self.config.pyramid_mount.boss_radius_mm;
        r_d.max(self.boss_z_slab.eval(p))
    }

    #[inline]
    fn eval_boss_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let cx = self.config.mating.distal_apex.x;
        let cy = self.config.mating.distal_apex.y;
        let (r_lo, r_hi) =
            xy_circle_interval(min, max, cx, cy, self.config.pyramid_mount.boss_radius_mm);
        let (bz_lo, bz_hi) = self.boss_z_slab.eval_interval(min, max);
        (r_lo.max(bz_lo), r_hi.max(bz_hi))
    }

    /// 1-Lipschitz union of the 4 M6 pyramid mounting bores (vertical cylinder + 45-deg self-supporting tip).
    #[inline]
    fn eval_m6_bores(&self, p: Point3<f64>) -> f64 {
        let r_hole = self.config.pyramid_mount.hole_radius_mm;
        let z_top = self.z_mount_bot + self.config.pyramid_mount.bore_depth_mm;
        let z_cone_base = z_top - r_hole;
        let z_floor = self.z_mount_bot - 1.0;

        let mut min_r = f64::INFINITY;
        for &[hx, hy] in &self.hole_centers_xy {
            min_r = min_r.min((p.x - hx).hypot(p.y - hy) - r_hole);
        }
        let dz_top = (p.z - z_cone_base).max(0.0);
        let top_cap = 0.5 * (min_r + dz_top);
        min_r.max(z_floor - p.z).max(top_cap)
    }

    #[inline]
    fn eval_m6_bores_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let r_hole = self.config.pyramid_mount.hole_radius_mm;
        let z_top = self.z_mount_bot + self.config.pyramid_mount.bore_depth_mm;
        let z_cone_base = z_top - r_hole;
        let z_floor = self.z_mount_bot - 1.0;

        let mut min_r_lo = f64::INFINITY;
        let mut min_r_hi = f64::INFINITY;
        for &[hx, hy] in &self.hole_centers_xy {
            let (rl, rh) = xy_circle_interval(min, max, hx, hy, r_hole);
            min_r_lo = min_r_lo.min(rl);
            min_r_hi = min_r_hi.min(rh);
        }
        let zf_lo = z_floor - max.z;
        let zf_hi = z_floor - min.z;
        let dz_lo = (min.z - z_cone_base).max(0.0);
        let dz_hi = (max.z - z_cone_base).max(0.0);
        let top_lo = 0.5 * (min_r_lo + dz_lo);
        let top_hi = 0.5 * (min_r_hi + dz_hi);
        (
            min_r_lo.max(zf_lo).max(top_lo),
            min_r_hi.max(zf_hi).max(top_hi),
        )
    }
}

impl<S: IntervalField> ScalarField for RigidSocketField<S> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        let z_clip = self.z_slab.eval(p);
        if !z_clip.is_finite() {
            return f64::NAN;
        }
        let s_in = self.socket_inner.eval(p);
        if !s_in.is_finite() {
            return f64::NAN;
        }
        let body_out = s_in - self.config.wall_thickness_mm;
        let boss = self.eval_boss_cylinder(p);
        let outer = smooth_min(body_out, boss, self.config.pyramid_mount.fillet_radius_mm);

        let mut val = (-s_in).max(outer).max(z_clip);
        if val > 0.0 {
            return val;
        }
        let bores = self.eval_m6_bores(p);
        val = val.max(-bores);
        if val > 0.0 {
            return val;
        }
        for port in &self.config.vent_ports {
            val = val.max(-port.eval(p));
        }
        val
    }
}

impl<S: IntervalField> IntervalField for RigidSocketField<S> {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        let (z_lo, z_hi) = self.z_slab.eval_interval(min, max);
        let (in_lo, in_hi) = self.socket_inner.eval_interval(min, max);
        if !in_lo.is_finite() || !in_hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }

        let body_lo = in_lo - self.config.wall_thickness_mm;
        let body_hi = in_hi - self.config.wall_thickness_mm;
        let (boss_lo, boss_hi) = self.eval_boss_interval(min, max);
        let k = self.config.pyramid_mount.fillet_radius_mm;
        let out_lo = smooth_min(body_lo, boss_lo, k);
        let out_hi = smooth_min(body_hi, boss_hi, k);

        let mut lo = (-in_hi).max(out_lo).max(z_lo);
        let mut hi = (-in_lo).max(out_hi).max(z_hi);
        if lo > 0.0 {
            return (lo, hi);
        }

        let (bore_lo, bore_hi) = self.eval_m6_bores_interval(min, max);
        lo = lo.max(-bore_hi);
        hi = hi.max(-bore_lo);
        if lo > 0.0 {
            return (lo, hi);
        }

        for port in &self.config.vent_ports {
            let (p_lo, p_hi) = port.eval_interval(min, max);
            if !p_lo.is_finite() || !p_hi.is_finite() {
                return (f64::NAN, f64::NAN);
            }
            lo = lo.max(-p_hi);
            hi = hi.max(-p_lo);
            if lo > 0.0 {
                return (lo, hi);
            }
        }
        (lo, hi)
    }
}

impl<S: IntervalField> BatchIntervalField for RigidSocketField<S> {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        ScalarBatchAdapter(self).eval_batch_into(points, out)
    }
}
