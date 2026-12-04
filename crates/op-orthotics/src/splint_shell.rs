//! Open-lattice upper-limb splint shell synthesis (`Gyroid` TPMS and FFF-tuned `DiamondVoronoi`),
//! solid `6.0 mm` perimeter/aperture/slot rims, `op-mfg` FFF DFM verification (`max_overhang_deg = 45.0`),
//! and slicer-ready `.3mf` export.
//!
//! Sign convention: `< 0` inside solid splint wall, `0` on surface, `> 0` outside/pore void.

use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::sync::Arc;

use nalgebra::Point3;
use op_core::{
    band_interval, box_center_and_half_diag, lipschitz_interval, validate_aabb, IntervalField,
    OpError, OpResult, ScalarField, TriMesh, Vec3,
};
use op_lattice::{mesh_field, smooth_max, smooth_min, BatchIntervalField, MesherConfig};
use op_mfg::{
    export_part_3mf_bytes, fit_drainage_voxel_mm, validate_fff_part, DfmReport, FffDfmConfig,
    PigmentPolicy, PrintProfileMetadata, SlicerTarget, DEFAULT_SKIN_SAFE_BIOCOMPATIBILITY_STANDARD,
};
use op_rectify::{MeshSdf, SdfGrid};
use serde::{Deserialize, Serialize};

use crate::forearm::{ForearmSide, SyntheticForearmCase};
use crate::strap_slots::{auto_place_dorsal_ulnar_strap_slots, VelcroStrapSlot};
use crate::trimline::{SplintTrimConfig, SplintTrimEnvelope};

/// Default solid rim width around trimlines, thumb aperture, and strap slots (`mm`).
pub const DEFAULT_SPLINT_RIM_WIDTH_MM: f64 = 6.0;

/// Default structural splint wall thickness (`mm`, within `[3.0, 4.0]`).
pub const DEFAULT_SPLINT_WALL_THICKNESS_MM: f64 = 3.5;

/// Default inner skin clearance between forearm scan and inner splint wall (`mm`).
pub const DEFAULT_SPLINT_INNER_CLEARANCE_MM: f64 = 0.4;

/// Default open-lattice cell pitch (`mm`).
pub const DEFAULT_SPLINT_CELL_SIZE_MM: f64 = 14.0;

/// Default splint synthesis voxel resolution for native FFF export (`mm`).
pub const DEFAULT_SPLINT_NATIVE_VOXEL_MM: f64 = 0.65;

/// Underside ramp slope `dz / dr` (`1.15 -> atan(1/1.15) ≈ 41.0 deg <= 45 deg`) for the proximal rim.
const PROXIMAL_RIM_RAMP_SLOPE: f64 = 1.15;

/// Smooth fillet radius (`mm`) blending lattice struts into the `6.0 mm` solid perimeter rim.
const RIM_BLEND_FILLET_MM: f64 = 1.0;

/// Smooth intersection radius (`mm`) rounding sharp `env` x `core` wedges above voxel scale.
const SHELL_LATTICE_FILLET_MM: f64 = 0.70;

/// Supported FFF polymers for open-lattice upper-limb splints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum SplintMaterial {
    /// Rigid structural PETG (`0.4 mm` nozzle, undyed skin-safe default).
    #[default]
    Petg,
    /// Semi-rigid skin-safe TPU 95A (`0.4 mm` nozzle, undyed ISO 10993 profile).
    Tpu95A,
}

impl SplintMaterial {
    /// Canonical slicer filament tag (`"PETG"` or `"TPU 95A"`).
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Petg => "PETG",
            Self::Tpu95A => "TPU 95A",
        }
    }

    /// Recommended extruder nozzle diameter (`mm`).
    pub const fn recommended_nozzle_mm(self) -> f64 {
        0.4
    }

    /// Default filament pigment policy (`UndyedNatural` for prolonged skin contact).
    pub const fn default_pigment_policy(self) -> PigmentPolicy {
        PigmentPolicy::UndyedNatural
    }

    /// Default biocompatibility standard metadata tag (`ISO 10993-5 / ISO 10993-10`).
    pub const fn biocompatibility_standard(self) -> &'static str {
        DEFAULT_SKIN_SAFE_BIOCOMPATIBILITY_STANDARD
    }

    /// Builds a validated slicer [`PrintProfileMetadata`] for zero-support vertical splint printing.
    pub fn to_print_profile(self, nozzle_mm: f64, layer_height_mm: f64) -> OpResult<PrintProfileMetadata> {
        let mut profile = PrintProfileMetadata {
            part_name: "patient_upper_limb_splint".to_string(),
            material_tag: self.tag().to_string(),
            nozzle_mm,
            perimeters: 3,
            infill_pct: 100,
            seam_position: op_mfg::SeamPosition::Aligned,
            layer_height_mm,
            support_enabled: false,
            pigment_policy: self.default_pigment_policy(),
            biocompatibility_standard: Some(self.biocompatibility_standard().to_string()),
        };
        profile.validate()?;
        // Ensure zero-support vertical build metadata stays consistent.
        profile.support_enabled = false;
        Ok(profile)
    }
}

/// Supported open-lattice perforation topologies for upper-limb splints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum SplintPattern {
    /// FFF-tuned Z-elongated single-network Gyroid TPMS (`<= 45 deg` overhang).
    Gyroid,
    /// FFF-tuned cellular Worley/Voronoi lattice with `<= 45 deg` diamond upper cell apices.
    #[default]
    DiamondVoronoi,
}

/// Validated configuration for [`OpenLatticeSplintField`] synthesis and FFF DFM verification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SplintShellConfig {
    /// Structural shell thickness (`mm`, in `[3.0, 4.0]`, default `3.5`).
    pub wall_thickness_mm: f64,
    /// Skin-side radial clearance outside the limb scan (`mm`, in `[0.0, 2.0]`, default `0.4`).
    pub inner_clearance_mm: f64,
    /// Solid perimeter rim width around trimlines, thumb hole, and strap slots (`mm`, default `6.0`).
    pub rim_width_mm: f64,
    /// Target splint filament profile (`Petg` or `Tpu95A`).
    pub material: SplintMaterial,
    /// Open-cell perforation pattern (`Gyroid` or `DiamondVoronoi`).
    pub pattern: SplintPattern,
    /// Nominal perforation cell spacing (`mm`, in `[6.0, 40.0]`, default `14.0`).
    pub cell_size_mm: f64,
    /// Target solid area/volume fraction in the perforated zone (`[0.25, 0.65]`, default `0.44`).
    pub relative_density: f64,
    /// Minimum Voronoi strut / ligament width (`mm`, `>= 1.2`).
    pub min_strut_mm: f64,
    /// Maximum allowed overhang angle (`deg`, in `[15.0, 45.0]`, default `42.0`).
    pub max_overhang_deg: f64,
    /// Axial Z-stretch factor for FFF-tuned Gyroid TPMS (`[1.0, 3.0]`, default `2.0`).
    pub z_stretch: f64,
    /// Reference outer circumference radius (`mm`) used for periodic Voronoi wrapping.
    pub reference_radius_mm: f64,
    /// Trimline and Gothic-arch thumb aperture configuration.
    pub trim: SplintTrimConfig,
    /// Integrated dorsal/ulnar Velcro strap pass-through slots with reinforced bosses.
    pub strap_slots: Vec<VelcroStrapSlot>,
    /// Explicit deterministic seed for cellular pattern generation.
    pub seed: u64,
}

impl SplintShellConfig {
    /// Builds a validated [`SplintShellConfig`] with auto-placed dorsal/ulnar strap slots from a
    /// [`SyntheticForearmCase`] and `limb_sdf`.
    pub fn from_forearm_case<F: ScalarField + ?Sized>(
        case: &SyntheticForearmCase,
        limb_sdf: &F,
        material: SplintMaterial,
        pattern: SplintPattern,
        seed: u64,
    ) -> OpResult<Self> {
        let trim = SplintTrimConfig::from_forearm_case(case)?;
        let (bmin, bmax) = case.mesh.bounds_points()?;
        let r_max = compute_max_xy_radius(bmin, bmax, trim.centerline_xy);
        Self::from_trim_and_sdf(trim, limb_sdf, r_max, material, pattern, seed)
    }

    /// Builds a validated [`SplintShellConfig`] from a [`SplintTrimConfig`] and `limb_sdf`.
    pub fn from_trim_and_sdf<F: ScalarField + ?Sized>(
        trim: SplintTrimConfig,
        limb_sdf: &F,
        max_limb_radius_mm: f64,
        material: SplintMaterial,
        pattern: SplintPattern,
        seed: u64,
    ) -> OpResult<Self> {
        trim.validate()?;
        let wall_thickness_mm = DEFAULT_SPLINT_WALL_THICKNESS_MM;
        let inner_clearance_mm = DEFAULT_SPLINT_INNER_CLEARANCE_MM;
        let strap_slots = auto_place_dorsal_ulnar_strap_slots(
            limb_sdf,
            &trim,
            wall_thickness_mm,
            inner_clearance_mm,
            2,
        )?;
        let reference_radius_mm = (max_limb_radius_mm + inner_clearance_mm + wall_thickness_mm).max(24.0);
        let cfg = Self {
            wall_thickness_mm,
            inner_clearance_mm,
            rim_width_mm: DEFAULT_SPLINT_RIM_WIDTH_MM,
            material,
            pattern,
            cell_size_mm: DEFAULT_SPLINT_CELL_SIZE_MM,
            relative_density: match pattern {
                SplintPattern::Gyroid => 0.48,
                SplintPattern::DiamondVoronoi => 0.42,
            },
            min_strut_mm: 2.4,
            max_overhang_deg: 42.0,
            z_stretch: 2.0,
            reference_radius_mm,
            trim,
            strap_slots,
            seed,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all splint shell thickness, rim, lattice, overhang, and strap slot constraints.
    pub fn validate(&self) -> OpResult<()> {
        for (name, val) in [
            ("splint_shell.wall_thickness_mm", self.wall_thickness_mm),
            ("splint_shell.inner_clearance_mm", self.inner_clearance_mm),
            ("splint_shell.rim_width_mm", self.rim_width_mm),
            ("splint_shell.cell_size_mm", self.cell_size_mm),
            ("splint_shell.relative_density", self.relative_density),
            ("splint_shell.min_strut_mm", self.min_strut_mm),
            ("splint_shell.max_overhang_deg", self.max_overhang_deg),
            ("splint_shell.z_stretch", self.z_stretch),
            ("splint_shell.reference_radius_mm", self.reference_radius_mm),
        ] {
            if !val.is_finite() {
                return Err(OpError::invalid_parameter(name, "must be finite"));
            }
        }
        if !(3.0..=4.0).contains(&self.wall_thickness_mm) {
            return Err(OpError::invalid_parameter(
                "splint_shell.wall_thickness_mm",
                format!(
                    "wall_thickness_mm must be within [3.0, 4.0] mm, got {}",
                    self.wall_thickness_mm
                ),
            ));
        }
        if !(0.0..=2.0).contains(&self.inner_clearance_mm) {
            return Err(OpError::invalid_parameter(
                "splint_shell.inner_clearance_mm",
                format!(
                    "inner_clearance_mm must be within [0.0, 2.0] mm, got {}",
                    self.inner_clearance_mm
                ),
            ));
        }
        if !(2.0..=15.0).contains(&self.rim_width_mm) {
            return Err(OpError::invalid_parameter(
                "splint_shell.rim_width_mm",
                format!(
                    "rim_width_mm must be within [2.0, 15.0] mm, got {}",
                    self.rim_width_mm
                ),
            ));
        }
        if !(6.0..=40.0).contains(&self.cell_size_mm) {
            return Err(OpError::invalid_parameter(
                "splint_shell.cell_size_mm",
                format!(
                    "cell_size_mm must be within [6.0, 40.0] mm, got {}",
                    self.cell_size_mm
                ),
            ));
        }
        if !(0.25..=0.65).contains(&self.relative_density) {
            return Err(OpError::invalid_parameter(
                "splint_shell.relative_density",
                format!(
                    "relative_density must be within [0.25, 0.65], got {}",
                    self.relative_density
                ),
            ));
        }
        if self.min_strut_mm < 2.0 * self.material.recommended_nozzle_mm() {
            return Err(OpError::dfm_violation(
                "splint_min_strut",
                format!(
                    "min_strut_mm ({:.2}) < 2 * nozzle_mm ({:.2})",
                    self.min_strut_mm,
                    2.0 * self.material.recommended_nozzle_mm()
                ),
            ));
        }
        if !(15.0..=45.0).contains(&self.max_overhang_deg) {
            return Err(OpError::invalid_parameter(
                "splint_shell.max_overhang_deg",
                format!(
                    "max_overhang_deg must be within [15.0, 45.0] deg, got {}",
                    self.max_overhang_deg
                ),
            ));
        }
        if !(1.0..=3.0).contains(&self.z_stretch) {
            return Err(OpError::invalid_parameter(
                "splint_shell.z_stretch",
                format!("z_stretch must be within [1.0, 3.0], got {}", self.z_stretch),
            ));
        }
        if self.reference_radius_mm < 18.0 {
            return Err(OpError::invalid_parameter(
                "splint_shell.reference_radius_mm",
                format!(
                    "reference_radius_mm must be >= 18.0 mm, got {}",
                    self.reference_radius_mm
                ),
            ));
        }
        self.trim.validate()?;
        for slot in &self.strap_slots {
            slot.validate()?;
        }
        Ok(())
    }

    /// Maximum outward margin (`mm`) needed outside the forearm scan bounds for meshing.
    pub fn mesh_radial_margin_mm(&self) -> f64 {
        let max_boss = self
            .strap_slots
            .iter()
            .map(|s| s.boss_protrusion_mm)
            .fold(0.0_f64, f64::max);
        self.inner_clearance_mm + self.wall_thickness_mm + max_boss + 3.0
    }
}

#[inline]
fn compute_max_xy_radius(bmin: Point3<f64>, bmax: Point3<f64>, center_xy: [f64; 2]) -> f64 {
    let dx = (bmin.x - center_xy[0]).abs().max((bmax.x - center_xy[0]).abs());
    let dy = (bmin.y - center_xy[1]).abs().max((bmax.y - center_xy[1]).abs());
    dx.hypot(dy)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_cell_unit_pair(seed: u64, it: usize, iz: i64) -> (f64, f64) {
    let h1 = splitmix64(
        seed ^ (it as u64).wrapping_mul(0xd6e8_feb8_6659_fd93)
            ^ (iz as u64).wrapping_mul(0xa076_1d64_78bd_642f),
    );
    let h2 = splitmix64(h1 ^ 0xe703_7ed1_a0b4_28db);
    let u = ((h1 >> 11) as f64) / ((1u64 << 53) as f64);
    let v = ((h2 >> 11) as f64) / ((1u64 << 53) as f64);
    (u, v)
}

#[inline]
fn wrap_period(dx: f64, period: f64) -> f64 {
    dx - period * (dx / period).round()
}

/// FFF-tuned cellular Worley/Voronoi SDF mapped seamlessly around the limb centerline `(cx, cy)`
/// with `<= 45 deg` diamond upper/lower cell apices and exact conservative [`IntervalField`] bounds.
///
/// Sign convention: `< 0` inside solid Voronoi struts, `0` on pore boundaries, `> 0` inside pores.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiamondVoronoiField {
    centerline_xy: [f64; 2],
    reference_radius_mm: f64,
    n_theta: usize,
    period_s_mm: f64,
    s_cell_mm: f64,
    z_pitch_mm: f64,
    strut_width_mm: f64,
    k_slope: f64,
    norm_diam: f64,
    r_cap_mm: f64,
    max_overhang_deg: f64,
    global_lo: f64,
    global_hi: f64,
    seed: u64,
}

impl DiamondVoronoiField {
    /// Builds and validates a [`DiamondVoronoiField`].
    pub fn new(
        centerline_xy: [f64; 2],
        reference_radius_mm: f64,
        cell_size_mm: f64,
        relative_density: f64,
        strut_width_mm: f64,
        max_overhang_deg: f64,
        seed: u64,
    ) -> OpResult<Self> {
        if !centerline_xy[0].is_finite() || !centerline_xy[1].is_finite() {
            return Err(OpError::invalid_parameter(
                "diamond_voronoi.centerline_xy",
                "centerline_xy must be finite",
            ));
        }
        if !reference_radius_mm.is_finite() || reference_radius_mm < 18.0 {
            return Err(OpError::invalid_parameter(
                "diamond_voronoi.reference_radius_mm",
                "reference_radius_mm must be finite and >= 18.0 mm",
            ));
        }
        if !cell_size_mm.is_finite() || !(6.0..=40.0).contains(&cell_size_mm) {
            return Err(OpError::invalid_parameter(
                "diamond_voronoi.cell_size_mm",
                "cell_size_mm must be finite and within [6.0, 40.0] mm",
            ));
        }
        if !relative_density.is_finite() || !(0.25..=0.65).contains(&relative_density) {
            return Err(OpError::invalid_parameter(
                "diamond_voronoi.relative_density",
                "relative_density must be finite and within [0.25, 0.65]",
            ));
        }
        if !strut_width_mm.is_finite() || strut_width_mm < 0.8 {
            return Err(OpError::invalid_parameter(
                "diamond_voronoi.strut_width_mm",
                "strut_width_mm must be finite and >= 0.8 mm",
            ));
        }
        if !max_overhang_deg.is_finite() || !(15.0..=45.0).contains(&max_overhang_deg) {
            return Err(OpError::invalid_parameter(
                "diamond_voronoi.max_overhang_deg",
                "max_overhang_deg must be finite and within [15.0, 45.0] deg",
            ));
        }

        let period_s_mm = TAU * reference_radius_mm;
        let n_theta = (period_s_mm / cell_size_mm).round().max(8.0) as usize;
        let s_cell_mm = period_s_mm / (n_theta as f64);
        let z_pitch_mm = 1.85 * s_cell_mm;

        // Slightly steeper diamond slope than max_overhang_deg gives margin for local shell curvature.
        let eff_angle_rad = (max_overhang_deg * 0.90).to_radians();
        let k_slope = eff_angle_rad.tan();
        let norm_diam = 1.0 / 1.0_f64.hypot(k_slope);

        let r_cap_frac = (0.56 - 0.35 * (relative_density - 0.35)).clamp(0.32, 0.60);
        let r_cap_mm = r_cap_frac * s_cell_mm;

        let max_cell_diag = (1.25 * s_cell_mm).hypot(0.65 * z_pitch_mm);
        let vor_lo = 0.5 * (strut_width_mm + max_cell_diag);
        let diam_lo = (1.25 * s_cell_mm + k_slope * 0.65 * z_pitch_mm - r_cap_mm) * norm_diam;
        let global_lo = -vor_lo.max(diam_lo) - 1e-9;
        let global_hi = r_cap_mm * norm_diam + 1e-9;

        Ok(Self {
            centerline_xy,
            reference_radius_mm,
            n_theta,
            period_s_mm,
            s_cell_mm,
            z_pitch_mm,
            strut_width_mm,
            k_slope,
            norm_diam,
            r_cap_mm,
            max_overhang_deg,
            global_lo,
            global_hi,
            seed,
        })
    }

    pub const fn cell_size_mm(&self) -> f64 {
        self.s_cell_mm
    }

    pub const fn strut_width_mm(&self) -> f64 {
        self.strut_width_mm
    }

    pub const fn max_overhang_deg(&self) -> f64 {
        self.max_overhang_deg
    }

    /// Evaluates the field at unwrapped arc-length `s` and height `z` (`< 0` solid, `> 0` pore).
    #[inline]
    pub fn eval_sz(&self, s: f64, z: f64) -> f64 {
        let s_wrapped = s.rem_euclid(self.period_s_mm);
        let it_base = (s_wrapped / self.s_cell_mm).floor() as isize;
        let iz_base = (z / self.z_pitch_mm).floor() as i64;
        let n_t = self.n_theta as isize;

        let mut dists = [0.0_f64; 15];
        let mut diam = [0.0_f64; 15];
        let mut count = 0usize;

        for dz_cell in -1..=1 {
            let iz = iz_base + dz_cell;
            let stagger = if iz.rem_euclid(2) != 0 { 0.5 } else { 0.0 };
            for dt_cell in -2..=2 {
                let it_mod = (it_base + dt_cell).rem_euclid(n_t) as usize;
                let (u, v) = hash_cell_unit_pair(self.seed, it_mod, iz);

                let s_seed = ((it_mod as f64) + 0.5 + stagger + (u - 0.5) * 0.44) * self.s_cell_mm;
                let z_seed = ((iz as f64) + 0.5 + (v - 0.5) * 0.18) * self.z_pitch_mm;

                let ds = wrap_period(s_wrapped - s_seed, self.period_s_mm);
                let dz = z - z_seed;
                dists[count] = ds.hypot(dz);
                diam[count] = (ds.abs() + self.k_slope * dz.abs() - self.r_cap_mm) * self.norm_diam;
                count += 1;
            }
        }

        let mut min_pore = f64::INFINITY;
        for i in 0..count {
            let d_i = dists[i];
            let mut d_other = f64::INFINITY;
            for (j, &dj) in dists[..count].iter().enumerate() {
                if j != i && dj < d_other {
                    d_other = dj;
                }
            }
            let vor_i = 0.5 * (self.strut_width_mm - (d_other - d_i));
            let pore_i = vor_i.max(diam[i]);
            if pore_i < min_pore {
                min_pore = pore_i;
            }
        }

        -min_pore
    }

    /// Evaluates the field at `p` with finite-coordinate and finite-result validation.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in DiamondVoronoiField::try_eval: {p:?}"
            )));
        }
        let v = self.eval(p);
        if !v.is_finite() {
            return Err(OpError::SdfError(format!(
                "DiamondVoronoiField evaluation produced non-finite value {v} at {p:?}"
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
                "DiamondVoronoiField interval produced invalid bounds ({lo}, {hi})"
            )));
        }
        Ok((lo, hi))
    }
}

impl ScalarField for DiamondVoronoiField {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        let dx = p.x - self.centerline_xy[0];
        let dy = p.y - self.centerline_xy[1];
        let theta = dy.atan2(dx);
        let s = self.reference_radius_mm * theta;
        self.eval_sz(s, p.z)
    }
}

impl IntervalField for DiamondVoronoiField {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        let dx_lo = min.x - self.centerline_xy[0];
        let dx_hi = max.x - self.centerline_xy[0];
        let dy_lo = min.y - self.centerline_xy[1];
        let dy_hi = max.y - self.centerline_xy[1];

        let near_x = if dx_lo <= 0.0 && 0.0 <= dx_hi {
            0.0
        } else {
            dx_lo.abs().min(dx_hi.abs())
        };
        let near_y = if dy_lo <= 0.0 && 0.0 <= dy_hi {
            0.0
        } else {
            dy_lo.abs().min(dy_hi.abs())
        };
        let r_min = near_x.hypot(near_y);
        if r_min < 1.0 {
            return (self.global_lo, self.global_hi);
        }

        let (center, half_diag) = box_center_and_half_diag(min, max);
        let c_val = self.eval(center);
        let lip_k = (self.reference_radius_mm / r_min).max(1.0);
        let (lo, hi) = lipschitz_interval(c_val, half_diag, lip_k);
        (
            lo.max(self.global_lo) - 1e-9,
            hi.min(self.global_hi) + 1e-9,
        )
    }
}

impl BatchIntervalField for DiamondVoronoiField {}

/// FFF-tuned shell-conformal Z-elongated Gyroid TPMS field (`< 0` solid sheet, `> 0` open pores)
/// mapped seamlessly around the limb centerline `(cx, cy)` with exact conservative [`IntervalField`] bounds.
///
/// Evaluates the Schoen Gyroid slice `|0.7071 * (sin(S) + cos(Z)) + sin(Z) * cos(S)| <= t`
/// so solid sheets stay 100% connected across thin curved splint shells with zero floating islands.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZStretchedGyroidField {
    centerline_xy: [f64; 2],
    reference_radius_mm: f64,
    n_theta: usize,
    k_s: f64,
    k_z: f64,
    grad_norm: f64,
    threshold: f64,
    lipschitz_sz: f64,
    global_lo: f64,
    global_hi: f64,
}

impl ZStretchedGyroidField {
    /// Builds and validates a shell-conformal Z-elongated Gyroid TPMS field.
    pub fn new(
        centerline_xy: [f64; 2],
        reference_radius_mm: f64,
        cell_size_mm: f64,
        z_stretch: f64,
        relative_density: f64,
    ) -> OpResult<Self> {
        if !centerline_xy[0].is_finite() || !centerline_xy[1].is_finite() {
            return Err(OpError::invalid_parameter(
                "gyroid.centerline_xy",
                "centerline_xy must be finite",
            ));
        }
        if !reference_radius_mm.is_finite() || reference_radius_mm < 18.0 {
            return Err(OpError::invalid_parameter(
                "gyroid.reference_radius_mm",
                "reference_radius_mm must be finite and >= 18.0 mm",
            ));
        }
        if !cell_size_mm.is_finite() || !(6.0..=40.0).contains(&cell_size_mm) {
            return Err(OpError::invalid_parameter(
                "gyroid.cell_size_mm",
                "cell_size_mm must be finite and within [6.0, 40.0] mm",
            ));
        }
        if !z_stretch.is_finite() || !(1.0..=3.0).contains(&z_stretch) {
            return Err(OpError::invalid_parameter(
                "gyroid.z_stretch",
                "z_stretch must be finite and within [1.0, 3.0]",
            ));
        }
        if !relative_density.is_finite() || !(0.25..=0.65).contains(&relative_density) {
            return Err(OpError::invalid_parameter(
                "gyroid.relative_density",
                "relative_density must be finite and within [0.25, 0.65]",
            ));
        }

        // Sheet gyroid |g| <= t has two pore/sheet crossings per full 2*pi period;
        // keeping threshold < 0.50 avoids saddle-pinch islands at g = ±0.50.
        let wavelength_s_mm = 2.0 * cell_size_mm;
        let period_s_mm = TAU * reference_radius_mm;
        let n_theta = (period_s_mm / wavelength_s_mm).round().max(6.0) as usize;
        let k_s = (n_theta as f64) / reference_radius_mm;
        let k_z = k_s / z_stretch;
        let grad_norm = 1.15 * k_s;
        let rho_t = ((relative_density - 0.25) / 0.40).clamp(0.0, 1.0);
        let threshold = 0.28 + 0.18 * rho_t;

        // |dg/dS| <= (sqrt(2)/2 + 1) * k_s? Tighter: |(sqrt(2)/2) cos S - sin Z sin S| <= sqrt(0.5 + 1) = sqrt(1.5)
        let lipschitz_sz = (1.5 * k_s * k_s + 1.5 * k_z * k_z).sqrt() / grad_norm;
        let global_lo = -threshold / grad_norm - 1e-9;
        let global_hi = (1.5 - threshold) / grad_norm + 1e-9;

        Ok(Self {
            centerline_xy,
            reference_radius_mm,
            n_theta,
            k_s,
            k_z,
            grad_norm,
            threshold,
            lipschitz_sz,
            global_lo,
            global_hi,
        })
    }
}

impl ScalarField for ZStretchedGyroidField {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        let dx = p.x - self.centerline_xy[0];
        let dy = p.y - self.centerline_xy[1];
        let theta = dy.atan2(dx);
        let s_phase = (self.n_theta as f64) * theta;
        let z_phase = self.k_z * p.z;
        let (ss, cs) = s_phase.sin_cos();
        let (sz, cz) = z_phase.sin_cos();
        let g = std::f64::consts::FRAC_1_SQRT_2 * (ss + cz) + sz * cs;
        (g.abs() - self.threshold) / self.grad_norm
    }
}

impl IntervalField for ZStretchedGyroidField {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        let dx_lo = min.x - self.centerline_xy[0];
        let dx_hi = max.x - self.centerline_xy[0];
        let dy_lo = min.y - self.centerline_xy[1];
        let dy_hi = max.y - self.centerline_xy[1];

        let near_x = if dx_lo <= 0.0 && 0.0 <= dx_hi {
            0.0
        } else {
            dx_lo.abs().min(dx_hi.abs())
        };
        let near_y = if dy_lo <= 0.0 && 0.0 <= dy_hi {
            0.0
        } else {
            dy_lo.abs().min(dy_hi.abs())
        };
        let r_min = near_x.hypot(near_y);
        if r_min < 1.0 {
            return (self.global_lo, self.global_hi);
        }

        let (center, half_diag) = box_center_and_half_diag(min, max);
        let c_val = self.eval(center);
        let coord_lip = (self.reference_radius_mm / r_min).max(1.0);
        let (lo, hi) = lipschitz_interval(c_val, half_diag, self.lipschitz_sz * coord_lip);
        (
            lo.max(self.global_lo) - 1e-9,
            hi.min(self.global_hi) + 1e-9,
        )
    }
}

impl BatchIntervalField for ZStretchedGyroidField {}

#[derive(Debug, Clone, Copy, PartialEq)]
enum SplintLatticeCore {
    Gyroid(ZStretchedGyroidField),
    DiamondVoronoi(DiamondVoronoiField),
}

impl SplintLatticeCore {
    #[inline]
    fn global_hi(&self) -> f64 {
        match self {
            Self::Gyroid(g) => g.global_hi,
            Self::DiamondVoronoi(v) => v.global_hi,
        }
    }
}

impl ScalarField for SplintLatticeCore {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        match self {
            Self::Gyroid(g) => g.eval(p),
            Self::DiamondVoronoi(v) => v.eval(p),
        }
    }
}

impl IntervalField for SplintLatticeCore {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        match self {
            Self::Gyroid(g) => g.eval_interval(min, max),
            Self::DiamondVoronoi(v) => v.eval_interval(min, max),
        }
    }
}

impl BatchIntervalField for SplintLatticeCore {}

/// Complete open-lattice upper-limb splint implicit field (`<= 0` inside solid splint)
/// preserving a `6.0 mm` solid rim around trimlines, Gothic-arch thumb aperture, and Velcro strap slots.
///
/// Implements [`ScalarField`], [`IntervalField`], and [`BatchIntervalField`] for direct use with
/// [`op_lattice::MesherJob`] and [`op_lattice::mesh_field`].
#[derive(Debug, Clone)]
pub struct OpenLatticeSplintField<S> {
    limb_sdf: S,
    config: SplintShellConfig,
    trim: SplintTrimEnvelope,
    lattice: SplintLatticeCore,
    mid_wall_d: f64,
    half_wall_t: f64,
    outer_wall_d: f64,
}

impl<S: IntervalField> OpenLatticeSplintField<S> {
    /// Constructs and validates an [`OpenLatticeSplintField`] wrapping `limb_sdf`.
    pub fn new(limb_sdf: S, config: SplintShellConfig) -> OpResult<Self> {
        config.validate()?;
        let trim = SplintTrimEnvelope::new(config.trim)?;
        let lattice = match config.pattern {
            SplintPattern::Gyroid => SplintLatticeCore::Gyroid(ZStretchedGyroidField::new(
                config.trim.centerline_xy,
                config.reference_radius_mm,
                config.cell_size_mm,
                config.z_stretch,
                config.relative_density,
            )?),
            SplintPattern::DiamondVoronoi => SplintLatticeCore::DiamondVoronoi(
                DiamondVoronoiField::new(
                    config.trim.centerline_xy,
                    config.reference_radius_mm,
                    config.cell_size_mm,
                    config.relative_density,
                    config.min_strut_mm,
                    config.max_overhang_deg,
                    config.seed,
                )?,
            ),
        };

        let half_wall_t = 0.5 * config.wall_thickness_mm;
        let mid_wall_d = config.inner_clearance_mm + half_wall_t;
        let outer_wall_d = config.inner_clearance_mm + config.wall_thickness_mm;

        Ok(Self {
            limb_sdf,
            config,
            trim,
            lattice,
            mid_wall_d,
            half_wall_t,
            outer_wall_d,
        })
    }

    pub fn limb_sdf(&self) -> &S {
        &self.limb_sdf
    }

    pub const fn config(&self) -> &SplintShellConfig {
        &self.config
    }

    pub const fn trim(&self) -> &SplintTrimEnvelope {
        &self.trim
    }

    #[inline]
    fn eval_slot_cutouts(&self, p: Point3<f64>) -> f64 {
        let mut min_cut = f64::INFINITY;
        for slot in &self.config.strap_slots {
            let c = slot.eval_cutout(p);
            if c < min_cut {
                min_cut = c;
            }
        }
        min_cut
    }

    #[inline]
    fn eval_slot_cutouts_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if self.config.strap_slots.is_empty() {
            return (f64::INFINITY, f64::INFINITY);
        }
        let mut lo = f64::INFINITY;
        let mut hi = f64::INFINITY;
        for slot in &self.config.strap_slots {
            let (s_lo, s_hi) = slot.eval_cutout_interval(min, max);
            lo = lo.min(s_lo);
            hi = hi.min(s_hi);
        }
        (lo, hi)
    }

    #[inline]
    fn eval_envelope(&self, p: Point3<f64>, limb_d: f64, slot_cut_min: f64) -> f64 {
        let shell = (limb_d - self.mid_wall_d).abs() - self.half_wall_t;
        let solid_body = if self.config.strap_slots.is_empty() {
            shell
        } else {
            let mut boss_min = f64::INFINITY;
            for slot in &self.config.strap_slots {
                let b = slot.eval_boss(p, self.outer_wall_d, limb_d);
                if b < boss_min {
                    boss_min = b;
                }
            }
            shell.min(boss_min.max(self.config.inner_clearance_mm - limb_d))
        };

        let trim_val = self.trim.eval(p);
        let env = solid_body.max(trim_val);
        if self.config.strap_slots.is_empty() {
            env
        } else {
            env.max(-slot_cut_min)
        }
    }

    #[inline]
    fn eval_rim_mask(&self, p: Point3<f64>, limb_d: f64, slot_cut_min: f64) -> f64 {
        let rim_w = self.config.rim_width_mm;
        let cfg = &self.config.trim;

        let rim_distal = p.z - (cfg.z_distal_mm + rim_w);

        let d_open = self.trim.eval_opening_sector(p.x, p.y);
        let d_prox_ramp = (p.z - cfg.z_proximal_mm)
            + rim_w
            + PROXIMAL_RIM_RAMP_SLOPE * (self.outer_wall_d - limb_d).max(0.0);
        let rim_prox_open = -smooth_max(
            d_prox_ramp,
            d_open + rim_w,
            cfg.proximal_border_fillet_mm,
        );

        let rim_thumb = self.trim.eval_thumb_cutout(p) - rim_w;
        let mut rim = rim_distal.min(rim_prox_open).min(rim_thumb);
        if !self.config.strap_slots.is_empty() {
            rim = rim.min(slot_cut_min - rim_w);
        }
        rim
    }

    #[inline]
    fn eval_rim_mask_interval(
        &self,
        min: Point3<f64>,
        max: Point3<f64>,
        d_lo: f64,
        d_hi: f64,
        slot_cut_lo: f64,
        slot_cut_hi: f64,
    ) -> (f64, f64) {
        let rim_w = self.config.rim_width_mm;
        let cfg = &self.config.trim;

        let dist_lo = min.z - (cfg.z_distal_mm + rim_w);
        let dist_hi = max.z - (cfg.z_distal_mm + rim_w);

        let rem_lo = (self.outer_wall_d - d_hi).max(0.0);
        let rem_hi = (self.outer_wall_d - d_lo).max(0.0);
        let pr_lo = (min.z - cfg.z_proximal_mm) + rim_w + PROXIMAL_RIM_RAMP_SLOPE * rem_lo;
        let pr_hi = (max.z - cfg.z_proximal_mm) + rim_w + PROXIMAL_RIM_RAMP_SLOPE * rem_hi;

        let (open_lo, open_hi) = self.trim.eval_opening_sector_interval(min, max);
        let po_lo = smooth_max(pr_lo, open_lo + rim_w, cfg.proximal_border_fillet_mm);
        let po_hi = smooth_max(pr_hi, open_hi + rim_w, cfg.proximal_border_fillet_mm);
        let eps = 1e-12 * (1.0 + po_lo.abs().max(po_hi.abs()));
        let prox_open_lo = -(po_hi + eps);
        let prox_open_hi = -(po_lo - eps);

        let (t_lo, t_hi) = self.trim.eval_thumb_cutout_interval(min, max);
        let thumb_rim_lo = t_lo - rim_w;
        let thumb_rim_hi = t_hi - rim_w;

        let mut rim_lo = dist_lo.min(prox_open_lo).min(thumb_rim_lo);
        let mut rim_hi = dist_hi.min(prox_open_hi).min(thumb_rim_hi);
        if !self.config.strap_slots.is_empty() {
            rim_lo = rim_lo.min(slot_cut_lo - rim_w);
            rim_hi = rim_hi.min(slot_cut_hi - rim_w);
        }
        (rim_lo, rim_hi)
    }

    /// Evaluates the splint field at `p` with finite-coordinate and finite-result validation.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in OpenLatticeSplintField::try_eval: {p:?}"
            )));
        }
        let v = self.eval(p);
        if !v.is_finite() {
            return Err(OpError::SdfError(format!(
                "OpenLatticeSplintField evaluation produced non-finite value {v} at {p:?}"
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
                "OpenLatticeSplintField interval produced invalid bounds ({lo}, {hi})"
            )));
        }
        Ok((lo, hi))
    }
}

impl<S: IntervalField> ScalarField for OpenLatticeSplintField<S> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        let d = self.limb_sdf.eval(p);
        if !d.is_finite() {
            return f64::NAN;
        }
        let slot_cut_min = self.eval_slot_cutouts(p);
        let env = self.eval_envelope(p, d, slot_cut_min);
        if !env.is_finite() {
            return f64::NAN;
        }
        // When env - lattice_global_hi >= k, smooth_max(env, core, k) == env identically.
        if env >= self.lattice.global_hi() + SHELL_LATTICE_FILLET_MM {
            return env;
        }
        let rim = self.eval_rim_mask(p, d, slot_cut_min);
        if rim <= env - SHELL_LATTICE_FILLET_MM {
            return env;
        }
        let lat = self.lattice.eval(p);
        if !lat.is_finite() {
            return f64::NAN;
        }
        let core = smooth_min(lat, rim, RIM_BLEND_FILLET_MM);
        smooth_max(env, core, SHELL_LATTICE_FILLET_MM)
    }
}

impl<S: IntervalField> IntervalField for OpenLatticeSplintField<S> {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        let (d_lo, d_hi) = self.limb_sdf.eval_interval(min, max);
        if !d_lo.is_finite() || !d_hi.is_finite() || d_lo > d_hi {
            return (f64::NAN, f64::NAN);
        }

        let (shell_lo, shell_hi) = band_interval(d_lo, d_hi, self.mid_wall_d, self.half_wall_t);
        let (slot_cut_lo, slot_cut_hi) = self.eval_slot_cutouts_interval(min, max);

        let (sb_lo, sb_hi) = if self.config.strap_slots.is_empty() {
            (shell_lo, shell_hi)
        } else {
            let mut b_lo = f64::INFINITY;
            let mut b_hi = f64::INFINITY;
            for slot in &self.config.strap_slots {
                let (lo, hi) = slot.eval_boss_interval(min, max, self.outer_wall_d, d_lo, d_hi);
                b_lo = b_lo.min(lo);
                b_hi = b_hi.min(hi);
            }
            let inner_clamp_lo = self.config.inner_clearance_mm - d_hi;
            let inner_clamp_hi = self.config.inner_clearance_mm - d_lo;
            (
                shell_lo.min(b_lo.max(inner_clamp_lo)),
                shell_hi.min(b_hi.max(inner_clamp_hi)),
            )
        };

        let (trim_lo, trim_hi) = self.trim.eval_interval(min, max);
        if !trim_lo.is_finite() || !trim_hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }

        let mut env_lo = sb_lo.max(trim_lo);
        let mut env_hi = sb_hi.max(trim_hi);
        if !self.config.strap_slots.is_empty() {
            env_lo = env_lo.max(-slot_cut_hi);
            env_hi = env_hi.max(-slot_cut_lo);
        }

        // Since smooth_max(env, core, k) >= env always, env_lo > 0 guarantees EmptyOutside.
        if env_lo > 0.0 {
            let hi = smooth_max(
                env_hi,
                self.lattice.global_hi(),
                SHELL_LATTICE_FILLET_MM,
            );
            return (env_lo, hi + 1e-9);
        }

        let (rim_lo, rim_hi) =
            self.eval_rim_mask_interval(min, max, d_lo, d_hi, slot_cut_lo, slot_cut_hi);
        if rim_hi <= env_lo - SHELL_LATTICE_FILLET_MM {
            return (env_lo, env_hi);
        }

        let (lat_lo, lat_hi) = self.lattice.eval_interval(min, max);
        if !lat_lo.is_finite() || !lat_hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let core_lo = smooth_min(lat_lo, rim_lo, RIM_BLEND_FILLET_MM);
        let core_hi = smooth_min(lat_hi, rim_hi, RIM_BLEND_FILLET_MM);
        let out_lo = smooth_max(env_lo, core_lo, SHELL_LATTICE_FILLET_MM);
        let out_hi = smooth_max(env_hi, core_hi, SHELL_LATTICE_FILLET_MM);
        let eps = 1e-11 * (1.0 + out_lo.abs().max(out_hi.abs()));
        (out_lo - eps, out_hi + eps)
    }
}

impl<S: IntervalField> BatchIntervalField for OpenLatticeSplintField<S> {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        out.clear();
        out.resize(points.len(), 0.0);

        for (i, &p) in points.iter().enumerate() {
            let v = self.eval(p);
            if !v.is_finite() {
                return Err(OpError::SdfError(format!(
                    "non-finite SDF sample in OpenLatticeSplintField at {p:?}"
                )));
            }
            out[i] = v;
        }
        Ok(())
    }
}

/// Complete result from end-to-end upper-limb splint synthesis and optional DFM verification.
#[derive(Debug, Clone)]
pub struct SplintBuildOutput {
    pub mesh: TriMesh,
    pub config: SplintShellConfig,
    pub dfm_report: Option<DfmReport>,
    pub elapsed_ms: f64,
}

/// Returns the canonical zero-support vertical FFF [`FffDfmConfig`] for an upper-limb splint.
pub fn splint_dfm_config(mesh: &TriMesh, material: SplintMaterial) -> FffDfmConfig {
    let mut cfg = FffDfmConfig::for_generic(material.recommended_nozzle_mm());
    cfg.max_overhang_deg = 45.0;
    cfg.max_overhang_fraction = 0.08;
    cfg.max_thin_area_fraction = 0.025;
    cfg.bed_contact_tol_mm = 0.8;
    cfg.check_open_drainage = true;
    cfg.drainage_voxel_mm = fit_drainage_voxel_mm(mesh, 0.85);
    cfg
}

/// Synthesizes, meshes, and optionally DFM-validates an open-lattice splint directly from a
/// [`SyntheticForearmCase`] in `< 20 s` native release.
pub fn build_splint_from_forearm_case(
    case: &SyntheticForearmCase,
    material: SplintMaterial,
    pattern: SplintPattern,
    voxel_size_mm: f64,
    run_dfm: bool,
    seed: u64,
) -> OpResult<SplintBuildOutput> {
    build_splint_from_mesh(
        &case.mesh,
        &case.landmark_coords,
        case.side,
        material,
        pattern,
        voxel_size_mm,
        run_dfm,
        seed,
    )
}

/// Synthesizes, meshes, and optionally DFM-validates an open-lattice splint from any watertight
/// forearm-wrist-hand [`TriMesh`] and landmark coordinate map.
#[allow(clippy::too_many_arguments)]
pub fn build_splint_from_mesh(
    forearm_mesh: &TriMesh,
    landmarks: &BTreeMap<String, Vec3>,
    side: ForearmSide,
    material: SplintMaterial,
    pattern: SplintPattern,
    voxel_size_mm: f64,
    run_dfm: bool,
    seed: u64,
) -> OpResult<SplintBuildOutput> {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = std::time::Instant::now();

    let mesh_sdf = MeshSdf::try_new(forearm_mesh)?;
    let (bmin, bmax) = mesh_sdf.bounds();
    let trim = SplintTrimConfig::from_landmarks(bmin, bmax, landmarks, side)?;

    // Sample a fast 1.25 mm trilinear SdfGrid covering the splint Z span + outward wall/boss margin.
    let pad_xy = DEFAULT_SPLINT_INNER_CLEARANCE_MM + DEFAULT_SPLINT_WALL_THICKNESS_MM + 8.0;
    let grid_min = Point3::new(
        bmin.x - pad_xy,
        bmin.y - pad_xy,
        (trim.z_distal_mm - 4.0).max(bmin.z - 2.0),
    );
    let grid_max = Point3::new(
        bmax.x + pad_xy,
        bmax.y + pad_xy,
        (trim.z_proximal_mm + 4.0).min(bmax.z + 2.0),
    );
    let limb_grid = Arc::new(SdfGrid::from_field(&mesh_sdf, grid_min, grid_max, 1.25)?);

    let r_max = compute_max_xy_radius(bmin, bmax, trim.centerline_xy);
    let cfg = SplintShellConfig::from_trim_and_sdf(
        trim,
        limb_grid.as_ref(),
        r_max,
        material,
        pattern,
        seed,
    )?;

    let margin = cfg.mesh_radial_margin_mm();
    let mesh_min = Point3::new(bmin.x - margin, bmin.y - margin, cfg.trim.z_distal_mm - 1.5);
    let mesh_max = Point3::new(
        bmax.x + margin,
        bmax.y + margin,
        cfg.trim.z_proximal_mm + 1.5,
    );

    #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
    let mut output = build_splint_with_config(
        limb_grid,
        mesh_min,
        mesh_max,
        &cfg,
        voxel_size_mm,
        run_dfm,
    )?;

    #[cfg(not(target_arch = "wasm32"))]
    {
        output.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    }
    Ok(output)
}

/// Meshes and optionally DFM-validates an [`OpenLatticeSplintField`] for an arbitrary `limb_sdf`
/// and validated [`SplintShellConfig`].
pub fn build_splint_with_config<S: IntervalField + Clone + 'static>(
    limb_sdf: S,
    bounds_min: Point3<f64>,
    bounds_max: Point3<f64>,
    cfg: &SplintShellConfig,
    voxel_size_mm: f64,
    run_dfm: bool,
) -> OpResult<SplintBuildOutput> {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = std::time::Instant::now();

    let field = OpenLatticeSplintField::new(limb_sdf, cfg.clone())?;
    let mesher_cfg = MesherConfig::with_voxel_size(voxel_size_mm)?;
    let mesh = mesh_field(&field, bounds_min, bounds_max, mesher_cfg)?;
    mesh.ensure_watertight_manifold()?;

    let dfm_report = if run_dfm {
        let dfm_cfg = splint_dfm_config(&mesh, cfg.material);
        Some(validate_fff_part(&mesh, &dfm_cfg)?)
    } else {
        None
    };

    #[cfg(not(target_arch = "wasm32"))]
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    #[cfg(target_arch = "wasm32")]
    let elapsed_ms = 0.0;

    Ok(SplintBuildOutput {
        mesh,
        config: cfg.clone(),
        dfm_report,
        elapsed_ms,
    })
}

/// Seats a splint mesh flat onto the FFF build plate (`z_min == 0.0`) and exports slicer-ready `.3mf` bytes
/// with undyed skin-safe ISO 10993 metadata and `support_enabled = false`.
pub fn export_splint_3mf_bytes(
    mesh: &TriMesh,
    cfg: &SplintShellConfig,
    target: SlicerTarget,
) -> OpResult<Vec<u8>> {
    mesh.validate()?;
    cfg.validate()?;
    let (bmin, _) = mesh.bounds();
    let seated = mesh.transformed(|v| Vec3::new(v.x, v.y, v.z - bmin.z));
    let nozzle_mm = cfg.material.recommended_nozzle_mm();
    let layer_height_mm = (nozzle_mm * 0.5).clamp(0.16, 0.28);
    let profile = cfg.material.to_print_profile(nozzle_mm, layer_height_mm)?;
    export_part_3mf_bytes(&seated, None, target, &profile)
}
