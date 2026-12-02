//! Clinical load cases for macroscopic prosthetic liner FEA (`op-macro-fea`).
//!
//! Solves three deterministic biomechanical load cases on an [`ExtrudedLinerMesh`] coupled to a
//! [`WinklerFoundation`] soft-tissue limb model and unilateral rigid `socket_inner_sdf` contact:
//!
//! 1. **Stance / Heel-Strike (`StanceHeelStrike`)**: combined axial compressive load (`N`) and
//!    sagittal anterior-posterior (AP) bending moment (`N*mm`), calibrated against the limb-liner
//!    equilibrium resultant.
//! 2. **`-5%` Radial Limb Shrinkage (`VolumeLossMinus5Pct`)**: diurnal limb volume reduction
//!    with unilateral compression-only soft-tissue unloading (`tension_ratio`).
//! 3. **`+5%` Radial Limb Swelling (`VolumeGainPlus5Pct`)**: diurnal limb volume expansion
//!    pressing the compliant liner against the rigid outer socket wall.
//!
//! Outputs smooth 3D spatial fields implementing [`op_core::ScalarField`] and
//! [`op_core::IntervalField`]:
//! - Contact pressure `P(x)` (`MPa`) from stance loading, and
//! - Radial volume-sensitivity `V(x)` (`mm/MPa`) measuring radial tissue/gap excursion compliance
//!   across the `-5%..+5%` volume swing (plus `dP / d(eps_r)` pressure-volume sensitivity).

use std::sync::Arc;
use std::time::Instant;

use nalgebra::{Matrix3, Point3, Vector3};
use op_core::{validate_aabb, IntervalField, OpError, OpResult, RbfKernel, ScalarField};
use op_fem_core::{NeoHookeanMaterial, PreparedNeoHookeanMesh, SparseLdlt};
use serde::{Deserialize, Serialize};

use crate::contact::{
    build_contact_smooth_sdf, solve_liner_contact_with_prepared_mesh, ContactConfig,
    LinerContactSolution, SmoothSdfField,
};
use crate::extruded_mesh::ExtrudedLinerMesh;
use crate::winkler_limb::{WinklerFoundation, WinklerSupportMode};

/// Clinical load case archetype.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ClinicalLoadCaseKind {
    /// Heel-strike / single-limb stance combining axial load and AP bending moment.
    StanceHeelStrike,
    /// Diurnal radial limb volume loss (default `-5%`).
    VolumeLossMinus5Pct,
    /// Diurnal radial limb volume gain (default `+5%`).
    VolumeGainPlus5Pct,
}

impl ClinicalLoadCaseKind {
    /// Human-readable load case identifier.
    pub const fn label(self) -> &'static str {
        match self {
            Self::StanceHeelStrike => "stance_heel_strike",
            Self::VolumeLossMinus5Pct => "volume_loss_minus_5pct",
            Self::VolumeGainPlus5Pct => "volume_gain_plus_5pct",
        }
    }
}

/// Configuration for the Stance / Heel-Strike clinical load case.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StanceLoadConfig {
    /// Target axial compressive load transferred along `-Z` (`N`, `>= 0`).
    pub axial_load_n: f64,
    /// Target heel-strike anterior-posterior shear force along `+Y` (`N`; positive presses
    /// the anterior tibial crest and patellar tendon bar into the anterior socket wall).
    pub ap_shear_n: f64,
    /// Target sagittal AP bending moment around `+X` about the inner centroid (`N*mm`;
    /// positive presses distal-anterior and proximal-posterior).
    pub ap_bending_moment_n_mm: f64,
    /// Optional sagittal bending pivot Z coordinate (`mm`). Defaults to inner-surface centroid Z.
    pub pivot_z_mm: Option<f64>,
    /// Maximum outer calibration refinements after the initial compliance-estimated FEA solve.
    pub calibration_iterations: usize,
    /// Relative resultant force/moment calibration tolerance (`0 < tol <= 1.0`).
    pub load_tolerance_rel: f64,
    /// Unilateral soft-tissue tension ratio during stance (`0.0..=1.0`).
    pub tension_ratio: f64,
}

impl Default for StanceLoadConfig {
    fn default() -> Self {
        Self {
            axial_load_n: 800.0,
            ap_shear_n: 240.0,
            ap_bending_moment_n_mm: 25_000.0,
            pivot_z_mm: None,
            calibration_iterations: 2,
            load_tolerance_rel: 0.10,
            tension_ratio: 0.08,
        }
    }
}

impl StanceLoadConfig {
    /// Validates stance loading parameters without silent clamping.
    pub fn validate(&self) -> OpResult<()> {
        if !self.axial_load_n.is_finite() || self.axial_load_n < 0.0 {
            return Err(OpError::invalid_parameter(
                "axial_load_n",
                format!("axial_load_n must be finite and >= 0 N (got {})", self.axial_load_n),
            ));
        }
        if !self.ap_shear_n.is_finite() {
            return Err(OpError::invalid_parameter(
                "ap_shear_n",
                "ap_shear_n must be finite",
            ));
        }
        if !self.ap_bending_moment_n_mm.is_finite() {
            return Err(OpError::invalid_parameter(
                "ap_bending_moment_n_mm",
                "ap_bending_moment_n_mm must be finite",
            ));
        }
        if let Some(pz) = self.pivot_z_mm {
            if !pz.is_finite() {
                return Err(OpError::invalid_parameter(
                    "pivot_z_mm",
                    "pivot_z_mm must be finite",
                ));
            }
        }
        if !self.load_tolerance_rel.is_finite()
            || self.load_tolerance_rel <= 0.0
            || self.load_tolerance_rel > 1.0
        {
            return Err(OpError::invalid_parameter(
                "load_tolerance_rel",
                "load_tolerance_rel must be finite and in (0.0, 1.0]",
            ));
        }
        if !self.tension_ratio.is_finite() || !(0.0..=1.0).contains(&self.tension_ratio) {
            return Err(OpError::invalid_parameter(
                "tension_ratio",
                "stance tension_ratio must be finite and in [0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

/// Configuration for the `-5%` / `+5%` diurnal radial limb volume-swing load cases.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VolumeSwingConfig {
    /// Fractional radial shrinkage (`< 0.0`, default `-0.05` for `-5%`).
    pub shrinkage_fraction: f64,
    /// Fractional radial swelling (`> 0.0`, default `+0.05` for `+5%`).
    pub swelling_fraction: f64,
    /// Unilateral soft-tissue tension ratio under shrinkage unloading (`0.0..=1.0`).
    pub tension_ratio: f64,
    /// Regularization pressure floor (`MPa > 0`) in radial volume-sensitivity `mm/MPa`.
    pub pressure_regularization_mpa: f64,
}

impl Default for VolumeSwingConfig {
    fn default() -> Self {
        Self {
            shrinkage_fraction: -0.05,
            swelling_fraction: 0.05,
            tension_ratio: 0.10,
            pressure_regularization_mpa: 0.15,
        }
    }
}

impl VolumeSwingConfig {
    /// Validates radial volume-swing parameters without silent clamping.
    pub fn validate(&self) -> OpResult<()> {
        if !self.shrinkage_fraction.is_finite()
            || self.shrinkage_fraction >= 0.0
            || self.shrinkage_fraction <= -0.5
        {
            return Err(OpError::invalid_parameter(
                "shrinkage_fraction",
                format!(
                    "shrinkage_fraction must be finite and in (-0.5, 0.0) (got {})",
                    self.shrinkage_fraction
                ),
            ));
        }
        if !self.swelling_fraction.is_finite()
            || self.swelling_fraction <= 0.0
            || self.swelling_fraction >= 0.5
        {
            return Err(OpError::invalid_parameter(
                "swelling_fraction",
                format!(
                    "swelling_fraction must be finite and in (0.0, 0.5) (got {})",
                    self.swelling_fraction
                ),
            ));
        }
        if !self.tension_ratio.is_finite() || !(0.0..=1.0).contains(&self.tension_ratio) {
            return Err(OpError::invalid_parameter(
                "tension_ratio",
                "volume swing tension_ratio must be finite and in [0.0, 1.0]",
            ));
        }
        if !self.pressure_regularization_mpa.is_finite()
            || self.pressure_regularization_mpa <= 0.0
        {
            return Err(OpError::invalid_parameter(
                "pressure_regularization_mpa",
                "pressure_regularization_mpa must be finite and > 0 MPa",
            ));
        }
        Ok(())
    }
}

/// Top-level configuration for all three clinical FEA load cases and field interpolation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClinicalLoadCasesConfig {
    /// Stance / Heel-Strike load parameters.
    pub stance: StanceLoadConfig,
    /// `-5%` / `+5%` volume-swing load parameters.
    pub volume_swing: VolumeSwingConfig,
    /// Rigid socket unilateral contact & Newton-Raphson solver configuration.
    pub contact: ContactConfig,
    /// Compact Wendland C2 spatial interpolation support radius (`mm > 0`) for `P(x)` and `V(x)`.
    pub interpolation_radius_mm: f64,
}

impl Default for ClinicalLoadCasesConfig {
    fn default() -> Self {
        Self {
            stance: StanceLoadConfig::default(),
            volume_swing: VolumeSwingConfig::default(),
            contact: ContactConfig::default(),
            interpolation_radius_mm: 24.0,
        }
    }
}

impl ClinicalLoadCasesConfig {
    /// Validates all nested configurations.
    pub fn validate(&self) -> OpResult<()> {
        self.stance.validate()?;
        self.volume_swing.validate()?;
        self.contact.validate()?;
        if !self.interpolation_radius_mm.is_finite() || self.interpolation_radius_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "interpolation_radius_mm",
                "interpolation_radius_mm must be finite and > 0 mm",
            ));
        }
        Ok(())
    }
}

/// Smooth, deterministic 3D [`ScalarField`] and [`IntervalField`] interpolated from nodal FEA results.
///
/// Uses a spatial bucket grid with `C^2` compact Wendland weights inside `radius_mm` and an
/// inverse-distance-squared fallback outside the local support so evaluation is strictly finite
/// and continuous everywhere in `R^3`.
#[derive(Debug, Clone, PartialEq)]
pub struct NodalSurfaceScalarField {
    points: Vec<Point3<f64>>,
    values: Vec<f64>,
    radius_mm: f64,
    min_val: f64,
    max_val: f64,
    grid_origin: Point3<f64>,
    grid_dims: [usize; 3],
    cell_size_mm: f64,
    buckets: Vec<Vec<usize>>,
}

impl NodalSurfaceScalarField {
    /// Builds and validates a spatial interpolant from 3D surface positions and nodal scalars.
    pub fn new(
        points: Vec<Point3<f64>>,
        values: Vec<f64>,
        radius_mm: f64,
    ) -> OpResult<Self> {
        if points.is_empty() || points.len() != values.len() {
            return Err(OpError::invalid_parameter(
                "points",
                format!(
                    "NodalSurfaceScalarField requires non-empty equal-length points ({}) and values ({})",
                    points.len(),
                    values.len()
                ),
            ));
        }
        if !radius_mm.is_finite() || radius_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "radius_mm",
                "interpolation radius_mm must be finite and > 0 mm",
            ));
        }

        let mut bmin = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut bmax = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        let mut min_val = f64::INFINITY;
        let mut max_val = f64::NEG_INFINITY;

        for (i, (p, &v)) in points.iter().zip(&values).enumerate() {
            if !p.coords.iter().all(|c| c.is_finite()) {
                return Err(OpError::invalid_parameter(
                    "points",
                    format!("non-finite point at index {i}"),
                ));
            }
            if !v.is_finite() {
                return Err(OpError::invalid_parameter(
                    "values",
                    format!("non-finite scalar value at index {i}"),
                ));
            }
            bmin.x = bmin.x.min(p.x);
            bmin.y = bmin.y.min(p.y);
            bmin.z = bmin.z.min(p.z);
            bmax.x = bmax.x.max(p.x);
            bmax.y = bmax.y.max(p.y);
            bmax.z = bmax.z.max(p.z);
            min_val = min_val.min(v);
            max_val = max_val.max(v);
        }

        let span_max = (bmax.x - bmin.x).max(bmax.y - bmin.y).max(bmax.z - bmin.z);
        // Guarantee cell_size_mm >= radius_mm and <= 64 cells across the entire padded AABB
        // so 3x3x3 neighbor lookups never miss in-support nodes.
        let cell_size_mm = radius_mm.max(4.0).max(span_max / 60.0);
        let pad = cell_size_mm;
        let grid_origin = Point3::new(bmin.x - pad, bmin.y - pad, bmin.z - pad);
        let grid_max = Point3::new(bmax.x + pad, bmax.y + pad, bmax.z + pad);
        validate_aabb(grid_origin, grid_max)?;

        let nx = (((grid_max.x - grid_origin.x) / cell_size_mm).ceil() as usize + 1).clamp(1, 64);
        let ny = (((grid_max.y - grid_origin.y) / cell_size_mm).ceil() as usize + 1).clamp(1, 64);
        let nz = (((grid_max.z - grid_origin.z) / cell_size_mm).ceil() as usize + 1).clamp(1, 64);

        let mut buckets = vec![Vec::new(); nx * ny * nz];
        for (idx, p) in points.iter().enumerate() {
            let ix = (((p.x - grid_origin.x) / cell_size_mm).floor() as isize)
                .clamp(0, nx as isize - 1) as usize;
            let iy = (((p.y - grid_origin.y) / cell_size_mm).floor() as isize)
                .clamp(0, ny as isize - 1) as usize;
            let iz = (((p.z - grid_origin.z) / cell_size_mm).floor() as isize)
                .clamp(0, nz as isize - 1) as usize;
            buckets[(iz * ny + iy) * nx + ix].push(idx);
        }

        Ok(Self {
            points,
            values,
            radius_mm,
            min_val,
            max_val,
            grid_origin,
            grid_dims: [nx, ny, nz],
            cell_size_mm,
            buckets,
        })
    }

    /// Returns the raw nodal sample positions (`mm`).
    pub fn points(&self) -> &[Point3<f64>] {
        &self.points
    }

    /// Returns the raw nodal scalar values.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Returns the global `[min, max]` range of the nodal samples.
    pub const fn value_bounds(&self) -> (f64, f64) {
        (self.min_val, self.max_val)
    }

    /// Evaluates with explicit finite-input verification.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|c| c.is_finite()) {
            return Err(OpError::invalid_parameter(
                "point",
                format!("non-finite query point in NodalSurfaceScalarField: {p:?}"),
            ));
        }
        Ok(self.eval_unchecked(p))
    }

    fn eval_unchecked(&self, p: Point3<f64>) -> f64 {
        let [nx, ny, nz] = self.grid_dims;
        let fx = ((p.x - self.grid_origin.x) / self.cell_size_mm).floor() as isize;
        let fy = ((p.y - self.grid_origin.y) / self.cell_size_mm).floor() as isize;
        let fz = ((p.z - self.grid_origin.z) / self.cell_size_mm).floor() as isize;

        let mut w_sum = 0.0_f64;
        let mut vw_sum = 0.0_f64;
        let kernel = RbfKernel::CompactWendlandC2;

        if fx >= -1
            && fx <= nx as isize
            && fy >= -1
            && fy <= ny as isize
            && fz >= -1
            && fz <= nz as isize
        {
            let ix0 = (fx - 1).max(0) as usize;
            let ix1 = ((fx + 1).min(nx as isize - 1)).max(0) as usize;
            let iy0 = (fy - 1).max(0) as usize;
            let iy1 = ((fy + 1).min(ny as isize - 1)).max(0) as usize;
            let iz0 = (fz - 1).max(0) as usize;
            let iz1 = ((fz + 1).min(nz as isize - 1)).max(0) as usize;

            for iz in iz0..=iz1 {
                for iy in iy0..=iy1 {
                    let row = (iz * ny + iy) * nx;
                    for ix in ix0..=ix1 {
                        for &idx in &self.buckets[row + ix] {
                            let d = (p - self.points[idx]).norm();
                            if d < 1e-9 {
                                return self.values[idx];
                            }
                            if d < self.radius_mm {
                                let w = kernel.eval_distance(d, self.radius_mm);
                                if w > 0.0 {
                                    w_sum += w;
                                    vw_sum += w * self.values[idx];
                                }
                            }
                        }
                    }
                }
            }
        }

        if w_sum > 1e-14 {
            return (vw_sum / w_sum).clamp(self.min_val, self.max_val);
        }

        // Smooth inverse-distance-squared fallback outside compact support.
        let mut idw_w = 0.0_f64;
        let mut idw_vw = 0.0_f64;
        for (pt, &val) in self.points.iter().zip(&self.values) {
            let d2 = (p - *pt).norm_squared();
            if d2 < 1e-12 {
                return val;
            }
            let w = 1.0 / (d2 + 1.0);
            idw_w += w;
            idw_vw += w * val;
        }
        (idw_vw / idw_w).clamp(self.min_val, self.max_val)
    }
}

impl ScalarField for NodalSurfaceScalarField {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|c| c.is_finite()) {
            return f64::NAN;
        }
        self.eval_unchecked(p)
    }
}

#[inline]
fn point_to_aabb_min_max_dist(c: Point3<f64>, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
    let mut min_d2 = 0.0_f64;
    let mut max_d2 = 0.0_f64;
    for axis in 0..3 {
        let ca = c[axis];
        let lo = min[axis].min(max[axis]);
        let hi = min[axis].max(max[axis]);
        if ca < lo {
            let d = lo - ca;
            min_d2 += d * d;
        } else if ca > hi {
            let d = ca - hi;
            min_d2 += d * d;
        }
        let far = (ca - lo).abs().max((ca - hi).abs());
        max_d2 += far * far;
    }
    (min_d2.sqrt(), max_d2.sqrt())
}

impl IntervalField for NodalSurfaceScalarField {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if !min.coords.iter().all(|c| c.is_finite()) || !max.coords.iter().all(|c| c.is_finite()) {
            return (f64::NAN, f64::NAN);
        }
        // If at least one node covers the entire query AABB with strictly positive Wendland weight,
        // the global IDW fallback cannot activate inside [min, max], so we return tight local bounds.
        let mut guaranteed_covered = false;
        let mut local_lo = f64::INFINITY;
        let mut local_hi = f64::NEG_INFINITY;
        let cover_threshold = 0.95 * self.radius_mm;

        for (pt, &val) in self.points.iter().zip(&self.values) {
            let (d_min, d_max) = point_to_aabb_min_max_dist(*pt, min, max);
            if d_max < cover_threshold {
                guaranteed_covered = true;
            }
            if d_min < self.radius_mm {
                local_lo = local_lo.min(val);
                local_hi = local_hi.max(val);
            }
        }

        if guaranteed_covered && local_lo <= local_hi {
            (local_lo, local_hi)
        } else {
            (self.min_val, self.max_val)
        }
    }
}

/// Converged equilibrium and biomechanical summary for a single clinical load case.
#[derive(Debug, Clone, PartialEq)]
pub struct SingleLoadCaseResult {
    /// Load case archetype.
    pub kind: ClinicalLoadCaseKind,
    /// Full converged hyperelastic + Winkler + rigid-socket contact solution.
    pub solution: LinerContactSolution,
    /// Resultant axial compressive load across the inner interface (`N`, `+` = downward `-Z`).
    pub axial_force_n: f64,
    /// Resultant sagittal AP bending moment around `+X` about the inner centroid (`N*mm`).
    pub ap_bending_moment_n_mm: f64,
    /// Resultant AP shear force along `+Y` (`N`).
    pub ap_shear_force_n: f64,
    /// Peak inner interface compressive pressure (`MPa`).
    pub peak_inner_pressure_mpa: f64,
    /// Area-weighted mean inner interface compressive pressure (`MPa`).
    pub mean_inner_pressure_mpa: f64,
    /// Prescribed normal limb radial displacement per inner node (`mm`).
    pub prescribed_limb_radial_disp_mm: Vec<f64>,
    /// Inner normal gap/compression relative to limb surface `d_n = u_n - u_target_n` (`mm`).
    pub inner_normal_excursion_mm: Vec<f64>,
    /// Smooth 3D interpolant of inner interface pressure (`MPa`).
    pub pressure_field: NodalSurfaceScalarField,
    /// Wall-clock solve duration (`s`).
    pub solve_time_secs: f64,
}

/// Complete three-case clinical FEA output (`Stance`, `-5%` Loss, `+5%` Gain) emitting
/// contact pressure `P(x)` and radial volume-sensitivity `V(x)` as [`ScalarField`]s.
#[derive(Debug, Clone, PartialEq)]
pub struct ClinicalLoadCasesResult {
    /// Deterministic seed recorded for reproducibility.
    pub seed: u64,
    /// Load Case 1: Stance / Heel-Strike (`axial_load_n` + `ap_bending_moment_n_mm`).
    pub stance: SingleLoadCaseResult,
    /// Load Case 2: `-5%` radial limb shrinkage.
    pub volume_loss: SingleLoadCaseResult,
    /// Load Case 3: `+5%` radial limb swelling.
    pub volume_gain: SingleLoadCaseResult,
    /// Primary stance contact pressure field `P(x)` (`MPa`).
    pub contact_pressure_field: NodalSurfaceScalarField,
    /// Radial volume-sensitivity `V(x)` (`mm/MPa`), measuring soft-tissue/gap excursion
    /// compliance across the `-5%..+5%` volume swing.
    pub volume_sensitivity_field: NodalSurfaceScalarField,
    /// Pressure sensitivity to radial strain `dP / d(eps_r)` (`MPa`) across `-5%..+5%`.
    pub pressure_volume_sensitivity_field: NodalSurfaceScalarField,
    /// Total wall-clock solve time across all 3 load cases (`s`).
    pub total_solve_time_secs: f64,
}

impl ClinicalLoadCasesResult {
    /// Returns contact pressure `P(x)` (`MPa`) implementing [`op_core::ScalarField`].
    pub fn pressure_field(&self) -> &NodalSurfaceScalarField {
        &self.contact_pressure_field
    }

    /// Returns radial volume-sensitivity `V(x)` (`mm/MPa`) implementing [`op_core::ScalarField`].
    pub fn volume_sensitivity_field(&self) -> &NodalSurfaceScalarField {
        &self.volume_sensitivity_field
    }

    /// Returns pressure sensitivity `dP / d(eps_r)` (`MPa`) across `-5%..+5%`.
    pub fn pressure_volume_sensitivity_field(&self) -> &NodalSurfaceScalarField {
        &self.pressure_volume_sensitivity_field
    }

    /// Returns the peak stance inner pressure (`MPa`) among inner nodes within `radius_mm` of `point`.
    pub fn peak_stance_pressure_near(&self, point: Point3<f64>, radius_mm: f64) -> OpResult<f64> {
        if !point.coords.iter().all(|c| c.is_finite()) {
            return Err(OpError::invalid_parameter(
                "point",
                "query point must be finite",
            ));
        }
        if !radius_mm.is_finite() || radius_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "radius_mm",
                "radius_mm must be finite and > 0",
            ));
        }
        let mut peak = 0.0_f64;
        let mut found = false;
        for (pt, &p_val) in self
            .contact_pressure_field
            .points()
            .iter()
            .zip(self.contact_pressure_field.values())
        {
            if (*pt - point).norm() <= radius_mm {
                peak = peak.max(p_val);
                found = true;
            }
        }
        if !found {
            return Err(OpError::InvalidGeometry(format!(
                "no inner liner nodes found within {radius_mm} mm of {point:?}"
            )));
        }
        Ok(peak)
    }
}

/// Solves all three clinical load cases (`Stance`, `-5%` Volume Loss, `+5%` Volume Gain) for a
/// single uniform [`NeoHookeanMaterial`].
pub fn solve_uniform_clinical_load_cases(
    liner: &ExtrudedLinerMesh,
    material: NeoHookeanMaterial,
    winkler_base: &WinklerFoundation,
    socket_inner_sdf: Arc<dyn ScalarField>,
    config: &ClinicalLoadCasesConfig,
    seed: u64,
) -> OpResult<ClinicalLoadCasesResult> {
    let materials = vec![material; liner.fem_mesh.num_elements()];
    solve_clinical_load_cases(
        liner,
        &materials,
        winkler_base,
        socket_inner_sdf,
        config,
        seed,
    )
}

/// Solves all three clinical load cases (`Stance`, `-5%` Volume Loss, `+5%` Volume Gain) and emits
/// smooth 3D `P(x)` and `V(x)` [`ScalarField`]s.
pub fn solve_clinical_load_cases(
    liner: &ExtrudedLinerMesh,
    materials: &[NeoHookeanMaterial],
    winkler_base: &WinklerFoundation,
    socket_inner_sdf: Arc<dyn ScalarField>,
    config: &ClinicalLoadCasesConfig,
    seed: u64,
) -> OpResult<ClinicalLoadCasesResult> {
    validate_load_case_inputs(liner, materials, winkler_base)?;
    config.validate()?;

    let t_total = Instant::now();
    let smooth_sdf = build_contact_smooth_sdf(
        liner,
        Arc::clone(&socket_inner_sdf),
        &config.contact,
    )?;
    let prepared = Arc::new(PreparedNeoHookeanMesh::new(
        &liner.fem_mesh,
        config.contact.formulation,
    )?);

    let (stance, volume_loss, volume_gain) = std::thread::scope(|scope| {
        let loss_handle = scope.spawn(|| {
            solve_volume_swing_load_case_with_smooth_sdf(
                liner,
                materials,
                winkler_base,
                Arc::clone(&socket_inner_sdf),
                Arc::clone(&smooth_sdf),
                Arc::clone(&prepared),
                ClinicalLoadCaseKind::VolumeLossMinus5Pct,
                config.volume_swing.shrinkage_fraction,
                config.volume_swing.tension_ratio,
                config.stance.pivot_z_mm,
                &config.contact,
                config.interpolation_radius_mm,
            )
        });

        let gain_handle = scope.spawn(|| {
            solve_volume_swing_load_case_with_smooth_sdf(
                liner,
                materials,
                winkler_base,
                Arc::clone(&socket_inner_sdf),
                Arc::clone(&smooth_sdf),
                Arc::clone(&prepared),
                ClinicalLoadCaseKind::VolumeGainPlus5Pct,
                config.volume_swing.swelling_fraction,
                config.volume_swing.tension_ratio,
                config.stance.pivot_z_mm,
                &config.contact,
                config.interpolation_radius_mm,
            )
        });

        let stance_res = solve_stance_load_case_with_smooth_sdf(
            liner,
            materials,
            winkler_base,
            Arc::clone(&socket_inner_sdf),
            Arc::clone(&smooth_sdf),
            Arc::clone(&prepared),
            &config.stance,
            &config.contact,
            config.interpolation_radius_mm,
        );

        let loss_res = loss_handle.join().unwrap_or_else(|_| {
            Err(OpError::solver_did_not_converge(
                "clinical_load_cases",
                0,
                f64::NAN,
                "volume-loss load case worker panicked",
            ))
        });
        let gain_res = gain_handle.join().unwrap_or_else(|_| {
            Err(OpError::solver_did_not_converge(
                "clinical_load_cases",
                0,
                f64::NAN,
                "volume-gain load case worker panicked",
            ))
        });

        (stance_res, loss_res, gain_res)
    });
    let stance = stance?;
    let volume_loss = volume_loss?;
    let volume_gain = volume_gain?;

    let contact_pressure_field = stance.pressure_field.clone();

    let inner_pts: Vec<Point3<f64>> = liner
        .inner_nodes
        .iter()
        .map(|&nid| liner.fem_mesh.nodes[nid])
        .collect();

    let strain_span = config.volume_swing.swelling_fraction - config.volume_swing.shrinkage_fraction;
    let p_reg = config.volume_swing.pressure_regularization_mpa;

    let mut vol_sens_vals = Vec::with_capacity(inner_pts.len());
    let mut press_sens_vals = Vec::with_capacity(inner_pts.len());
    for i in 0..inner_pts.len() {
        let p_gain = volume_gain.solution.inner_pressures_mpa[i];
        let p_loss = volume_loss.solution.inner_pressures_mpa[i];
        let p_swing = (p_gain - p_loss).max(0.0);

        // Positive radial gap/tissue excursion change from -5% (detached/unloaded) to +5% (compressed).
        let d_loss = volume_loss.inner_normal_excursion_mm[i];
        let d_gain = volume_gain.inner_normal_excursion_mm[i];
        let gap_excursion = (d_loss - d_gain).max(0.0);

        vol_sens_vals.push(gap_excursion / (p_swing + p_reg));
        press_sens_vals.push(p_swing / strain_span);
    }

    let volume_sensitivity_field =
        NodalSurfaceScalarField::new(inner_pts.clone(), vol_sens_vals, config.interpolation_radius_mm)?;
    let pressure_volume_sensitivity_field =
        NodalSurfaceScalarField::new(inner_pts, press_sens_vals, config.interpolation_radius_mm)?;

    Ok(ClinicalLoadCasesResult {
        seed,
        stance,
        volume_loss,
        volume_gain,
        contact_pressure_field,
        volume_sensitivity_field,
        pressure_volume_sensitivity_field,
        total_solve_time_secs: t_total.elapsed().as_secs_f64(),
    })
}

/// Solves Load Case 1: Stance / Heel-Strike (`axial_load_n` + `ap_bending_moment_n_mm`).
pub fn solve_stance_load_case(
    liner: &ExtrudedLinerMesh,
    materials: &[NeoHookeanMaterial],
    winkler_base: &WinklerFoundation,
    socket_inner_sdf: Arc<dyn ScalarField>,
    stance_cfg: &StanceLoadConfig,
    contact_cfg: &ContactConfig,
    interpolation_radius_mm: f64,
) -> OpResult<SingleLoadCaseResult> {
    let smooth_sdf = build_contact_smooth_sdf(liner, Arc::clone(&socket_inner_sdf), contact_cfg)?;
    let prepared = Arc::new(PreparedNeoHookeanMesh::new(
        &liner.fem_mesh,
        contact_cfg.formulation,
    )?);
    solve_stance_load_case_with_smooth_sdf(
        liner,
        materials,
        winkler_base,
        socket_inner_sdf,
        smooth_sdf,
        prepared,
        stance_cfg,
        contact_cfg,
        interpolation_radius_mm,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_stance_load_case_with_smooth_sdf(
    liner: &ExtrudedLinerMesh,
    materials: &[NeoHookeanMaterial],
    winkler_base: &WinklerFoundation,
    socket_inner_sdf: Arc<dyn ScalarField>,
    smooth_sdf: Arc<dyn SmoothSdfField>,
    prepared: Arc<PreparedNeoHookeanMesh>,
    stance_cfg: &StanceLoadConfig,
    contact_cfg: &ContactConfig,
    interpolation_radius_mm: f64,
) -> OpResult<SingleLoadCaseResult> {
    validate_load_case_inputs(liner, materials, winkler_base)?;
    stance_cfg.validate()?;
    contact_cfg.validate()?;

    let t0 = Instant::now();
    let pivot = compute_inner_centroid(liner, stance_cfg.pivot_z_mm);
    let basis = build_stance_kinematic_basis(liner, pivot);
    let target = Vector3::new(
        stance_cfg.ap_shear_n,
        stance_cfg.axial_load_n,
        stance_cfg.ap_bending_moment_n_mm,
    );

    let mean_e = materials.iter().map(|m| m.youngs_modulus_mpa).sum::<f64>()
        / (materials.len() as f64);
    let k_liner_series = (mean_e / liner.thickness_mm).max(0.05);

    let mut q = solve_stance_compliance_estimate(
        winkler_base,
        &basis,
        target,
        k_liner_series,
        stance_cfg.tension_ratio,
    )?;

    let forces = vec![0.0_f64; liner.fem_mesh.num_dofs()];
    let mut best_sol: Option<(LinerContactSolution, Vec<f64>, Vector3<f64>, f64)> = None;
    let mut ldlt_cache: Option<SparseLdlt> = None;

    let max_evals = 1 + stance_cfg.calibration_iterations;
    for iter in 0..max_evals {
        let mut winkler = winkler_base.clone();
        winkler.support_mode = WinklerSupportMode::CompressionOnly {
            tension_ratio: stance_cfg.tension_ratio,
        };
        let mut prescribed = Vec::with_capacity(winkler.springs.len());
        for (s, b) in winkler.springs.iter_mut().zip(&basis) {
            let u_n = b.dot(&q);
            s.prescribed_limb_radial_disp_mm = u_n;
            prescribed.push(u_n);
        }

        let init_u = best_sol.as_ref().map(|(s, _, _, _)| s.displacements.as_slice());
        let sol = solve_liner_contact_with_prepared_mesh(
            liner,
            Arc::clone(&prepared),
            &mut ldlt_cache,
            materials,
            &winkler,
            Arc::clone(&socket_inner_sdf),
            Arc::clone(&smooth_sdf),
            &forces,
            &[],
            init_u,
            contact_cfg,
        )?;

        let resultant = compute_resultant_from_pressures(&winkler, &basis, &sol.inner_pressures_mpa);
        let err_vec = target - resultant;
        let shear_rel_err = if stance_cfg.ap_shear_n.abs() > 1e-6 {
            err_vec.x.abs() / stance_cfg.ap_shear_n.abs()
        } else {
            err_vec.x.abs()
        };
        let axial_rel_err = if stance_cfg.axial_load_n > 1e-6 {
            err_vec.y.abs() / stance_cfg.axial_load_n
        } else {
            err_vec.y.abs()
        };
        let moment_rel_err = if stance_cfg.ap_bending_moment_n_mm.abs() > 1e-3 {
            err_vec.z.abs() / stance_cfg.ap_bending_moment_n_mm.abs()
        } else {
            err_vec.z.abs()
        };
        let max_rel_err = shear_rel_err.max(axial_rel_err).max(moment_rel_err);

        let keep_new = best_sol
            .as_ref()
            .is_none_or(|(_, _, _, prev_err)| max_rel_err < *prev_err);
        if keep_new {
            best_sol = Some((sol, prescribed, resultant, max_rel_err));
        }

        if max_rel_err <= stance_cfg.load_tolerance_rel {
            break;
        }
        if iter + 1 < max_evals {
            let mut adj_err = err_vec;
            for axis in 0..3 {
                if target[axis].abs() > 1e-6 && resultant[axis].abs() > 1e-6 {
                    let ratio = (resultant[axis] / target[axis]).clamp(0.35, 1.5);
                    adj_err[axis] /= ratio;
                }
            }
            let dq = solve_active_compliance_step(
                winkler_base,
                &basis,
                &q,
                adj_err,
                k_liner_series,
                stance_cfg.tension_ratio,
            )?;
            q += dq;
        }
    }

    let (sol, prescribed, resultant, best_err) = best_sol.expect("at least one stance solve ran");
    if stance_cfg.calibration_iterations > 0 && best_err > stance_cfg.load_tolerance_rel {
        return Err(OpError::solver_did_not_converge(
            "stance_load_calibration",
            max_evals,
            best_err,
            format!(
                "stance resultant ({:.1} N shear, {:.1} N axial, {:.1} N*mm moment) did not converge within {:.2}% tolerance (best rel err {:.2}%)",
                resultant.x,
                resultant.y,
                resultant.z,
                stance_cfg.load_tolerance_rel * 100.0,
                best_err * 100.0
            ),
        ));
    }
    let mut winkler_final = winkler_base.clone();
    winkler_final.support_mode = WinklerSupportMode::CompressionOnly {
        tension_ratio: stance_cfg.tension_ratio,
    };
    for (s, &u_n) in winkler_final.springs.iter_mut().zip(&prescribed) {
        s.prescribed_limb_radial_disp_mm = u_n;
    }

    build_single_load_case_result(
        ClinicalLoadCaseKind::StanceHeelStrike,
        liner,
        &winkler_final,
        sol,
        prescribed,
        resultant,
        interpolation_radius_mm,
        t0.elapsed().as_secs_f64(),
    )
}

/// Solves a radial volume-swing load case (`-5%` shrinkage or `+5%` swelling).
#[allow(clippy::too_many_arguments)]
pub fn solve_volume_swing_load_case(
    liner: &ExtrudedLinerMesh,
    materials: &[NeoHookeanMaterial],
    winkler_base: &WinklerFoundation,
    socket_inner_sdf: Arc<dyn ScalarField>,
    kind: ClinicalLoadCaseKind,
    radial_strain_fraction: f64,
    tension_ratio: f64,
    pivot_z_mm: Option<f64>,
    contact_cfg: &ContactConfig,
    interpolation_radius_mm: f64,
) -> OpResult<SingleLoadCaseResult> {
    let smooth_sdf = build_contact_smooth_sdf(liner, Arc::clone(&socket_inner_sdf), contact_cfg)?;
    let prepared = Arc::new(PreparedNeoHookeanMesh::new(
        &liner.fem_mesh,
        contact_cfg.formulation,
    )?);
    solve_volume_swing_load_case_with_smooth_sdf(
        liner,
        materials,
        winkler_base,
        socket_inner_sdf,
        smooth_sdf,
        prepared,
        kind,
        radial_strain_fraction,
        tension_ratio,
        pivot_z_mm,
        contact_cfg,
        interpolation_radius_mm,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_volume_swing_load_case_with_smooth_sdf(
    liner: &ExtrudedLinerMesh,
    materials: &[NeoHookeanMaterial],
    winkler_base: &WinklerFoundation,
    socket_inner_sdf: Arc<dyn ScalarField>,
    smooth_sdf: Arc<dyn SmoothSdfField>,
    prepared: Arc<PreparedNeoHookeanMesh>,
    kind: ClinicalLoadCaseKind,
    radial_strain_fraction: f64,
    tension_ratio: f64,
    pivot_z_mm: Option<f64>,
    contact_cfg: &ContactConfig,
    interpolation_radius_mm: f64,
) -> OpResult<SingleLoadCaseResult> {
    validate_load_case_inputs(liner, materials, winkler_base)?;
    if !radial_strain_fraction.is_finite() || radial_strain_fraction.abs() >= 0.5 {
        return Err(OpError::invalid_parameter(
            "radial_strain_fraction",
            format!("radial_strain_fraction must be finite and in (-0.5, 0.5) (got {radial_strain_fraction})"),
        ));
    }
    if !tension_ratio.is_finite() || !(0.0..=1.0).contains(&tension_ratio) {
        return Err(OpError::invalid_parameter(
            "tension_ratio",
            "tension_ratio must be finite and in [0.0, 1.0]",
        ));
    }
    contact_cfg.validate()?;

    let t0 = Instant::now();
    let pivot = compute_inner_centroid(liner, pivot_z_mm);
    let basis = build_stance_kinematic_basis(liner, pivot);
    let slice_centers = compute_slice_centerline(liner);

    let mut winkler = winkler_base.clone();
    winkler.support_mode = WinklerSupportMode::CompressionOnly { tension_ratio };

    let mut prescribed = Vec::with_capacity(winkler.springs.len());
    for (idx, s) in winkler.springs.iter_mut().enumerate() {
        let p = liner.fem_mesh.nodes[s.node];
        let c = slice_centers[idx];
        let r_local = (p.x - c.x).hypot(p.y - c.y).max(12.0);
        let delta_r = radial_strain_fraction * r_local;
        s.prescribed_limb_radial_disp_mm = delta_r;
        prescribed.push(delta_r);
    }

    let forces = vec![0.0_f64; liner.fem_mesh.num_dofs()];
    let mut ldlt_cache: Option<SparseLdlt> = None;
    let sol = solve_liner_contact_with_prepared_mesh(
        liner,
        prepared,
        &mut ldlt_cache,
        materials,
        &winkler,
        socket_inner_sdf,
        smooth_sdf,
        &forces,
        &[],
        None,
        contact_cfg,
    )?;
    let resultant = compute_resultant_from_pressures(&winkler, &basis, &sol.inner_pressures_mpa);

    build_single_load_case_result(
        kind,
        liner,
        &winkler,
        sol,
        prescribed,
        resultant,
        interpolation_radius_mm,
        t0.elapsed().as_secs_f64(),
    )
}

fn validate_load_case_inputs(
    liner: &ExtrudedLinerMesh,
    materials: &[NeoHookeanMaterial],
    winkler: &WinklerFoundation,
) -> OpResult<()> {
    liner.fem_mesh.validate()?;
    if materials.len() != liner.fem_mesh.num_elements() {
        return Err(OpError::invalid_parameter(
            "materials",
            format!(
                "expected {} element materials, got {}",
                liner.fem_mesh.num_elements(),
                materials.len()
            ),
        ));
    }
    if winkler.springs.len() != liner.inner_nodes.len() {
        return Err(OpError::invalid_parameter(
            "winkler_base",
            format!(
                "WinklerFoundation spring count ({}) must match ExtrudedLinerMesh inner_nodes ({})",
                winkler.springs.len(),
                liner.inner_nodes.len()
            ),
        ));
    }
    winkler.support_mode.validate()?;
    Ok(())
}

fn compute_inner_centroid(liner: &ExtrudedLinerMesh, pivot_z_override: Option<f64>) -> Point3<f64> {
    let mut sum_w = 0.0_f64;
    let mut acc = Vector3::zeros();
    for (&nid, &area) in liner.inner_nodes.iter().zip(&liner.inner_nodal_areas) {
        acc += liner.fem_mesh.nodes[nid].coords * area;
        sum_w += area;
    }
    let mut c = Point3::from(acc / sum_w.max(1e-12));
    if let Some(pz) = pivot_z_override {
        c.z = pz;
    }
    c
}

/// Computes local `(cx, cy)` centerline per inner node by area-weighted Gaussian smoothing along Z.
fn compute_slice_centerline(liner: &ExtrudedLinerMesh) -> Vec<Point3<f64>> {
    let pts: Vec<Point3<f64>> = liner
        .inner_nodes
        .iter()
        .map(|&nid| liner.fem_mesh.nodes[nid])
        .collect();
    let band_mm = 18.0_f64;
    let mut centers = Vec::with_capacity(pts.len());
    for &pi in &pts {
        let mut w_sum = 0.0_f64;
        let mut xy_acc = Vector3::zeros();
        for (&pj, &area) in pts.iter().zip(&liner.inner_nodal_areas) {
            let dz = (pj.z - pi.z) / band_mm;
            let w = area * (-0.5 * dz * dz).exp();
            w_sum += w;
            xy_acc += Vector3::new(pj.x, pj.y, pj.z) * w;
        }
        let mean = xy_acc / w_sum.max(1e-12);
        centers.push(Point3::new(mean.x, mean.y, pi.z));
    }
    centers
}

/// Kinematic sensitivity vector `b_i = [n_y, -n_z, -(z - z0) * n_y + (y - y0) * n_z]`
/// mapping generalized limb motion `q = [delta_y, delta_z_down, theta_x]` to normal intrusion `b_i^T q`.
fn build_stance_kinematic_basis(liner: &ExtrudedLinerMesh, pivot: Point3<f64>) -> Vec<Vector3<f64>> {
    liner
        .inner_nodes
        .iter()
        .zip(&liner.inner_normals)
        .map(|(&nid, n)| {
            let p = liner.fem_mesh.nodes[nid];
            Vector3::new(
                n.y,
                -n.z,
                -(p.z - pivot.z) * n.y + (p.y - pivot.y) * n.z,
            )
        })
        .collect()
}

fn solve_stance_compliance_estimate(
    winkler: &WinklerFoundation,
    basis: &[Vector3<f64>],
    target: Vector3<f64>,
    k_liner_series: f64,
    tension_ratio: f64,
) -> OpResult<Vector3<f64>> {
    if target.norm() <= 1e-12 {
        return Ok(Vector3::zeros());
    }

    // Active-set fixed-point solve on the 3x3 generalized compliance matrix (~5 iterations).
    let mut q = solve_active_compliance_step(
        winkler,
        basis,
        &Vector3::zeros(),
        target,
        k_liner_series,
        tension_ratio,
    )?;

    for _ in 0..5 {
        let mut k_mat = Matrix3::zeros();
        for (s, b) in winkler.springs.iter().zip(basis) {
            let u_n = b.dot(&q);
            let scale = if u_n >= 0.0 { 1.0 } else { tension_ratio };
            let k_eff = (s.k_normal_mpa_per_mm * k_liner_series)
                / (s.k_normal_mpa_per_mm + k_liner_series)
                * scale;
            k_mat += (b * b.transpose()) * (s.area_mm2 * k_eff);
        }
        q = solve_3x3_compliance(&k_mat, target)?;
    }
    Ok(q)
}

fn solve_active_compliance_step(
    winkler: &WinklerFoundation,
    basis: &[Vector3<f64>],
    q_curr: &Vector3<f64>,
    rhs: Vector3<f64>,
    k_liner_series: f64,
    tension_ratio: f64,
) -> OpResult<Vector3<f64>> {
    let mut k_mat = Matrix3::zeros();
    let use_all = q_curr.norm_squared() <= 1e-18;
    for (s, b) in winkler.springs.iter().zip(basis) {
        let scale = if use_all || b.dot(q_curr) >= 0.0 {
            1.0
        } else {
            tension_ratio.max(0.05)
        };
        let k_eff = (s.k_normal_mpa_per_mm * k_liner_series)
            / (s.k_normal_mpa_per_mm + k_liner_series)
            * scale;
        k_mat += (b * b.transpose()) * (s.area_mm2 * k_eff);
    }
    solve_3x3_compliance(&k_mat, rhs)
}

fn solve_3x3_compliance(k_mat: &Matrix3<f64>, rhs: Vector3<f64>) -> OpResult<Vector3<f64>> {
    let det = k_mat.determinant();
    if !det.is_finite() || det.abs() <= 1e-12 {
        return Err(OpError::InvalidGeometry(
            "singular 3-DOF stance compliance matrix (surface cannot support axial/AP stance load)"
                .to_string(),
        ));
    }
    let inv = k_mat.try_inverse().ok_or_else(|| {
        OpError::InvalidGeometry(
            "failed to invert 3-DOF stance compliance matrix".to_string(),
        )
    })?;
    let q = inv * rhs;
    if !q.iter().all(|v| v.is_finite()) {
        return Err(OpError::InvalidGeometry(
            "non-finite kinematic estimate from stance compliance matrix".to_string(),
        ));
    }
    Ok(q)
}

fn compute_resultant_from_pressures(
    winkler: &WinklerFoundation,
    basis: &[Vector3<f64>],
    pressures: &[f64],
) -> Vector3<f64> {
    let mut res = Vector3::zeros();
    for ((s, b), &p) in winkler.springs.iter().zip(basis).zip(pressures) {
        res += *b * (s.area_mm2 * p);
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn build_single_load_case_result(
    kind: ClinicalLoadCaseKind,
    liner: &ExtrudedLinerMesh,
    winkler: &WinklerFoundation,
    solution: LinerContactSolution,
    prescribed_limb_radial_disp_mm: Vec<f64>,
    resultant: Vector3<f64>,
    interpolation_radius_mm: f64,
    solve_time_secs: f64,
) -> OpResult<SingleLoadCaseResult> {
    let mut total_area = 0.0_f64;
    let mut p_area_sum = 0.0_f64;
    let mut peak_p = 0.0_f64;
    let mut points = Vec::with_capacity(liner.inner_nodes.len());
    let mut excursions = Vec::with_capacity(liner.inner_nodes.len());

    for (idx, s) in winkler.springs.iter().enumerate() {
        let base = 3 * s.node;
        let u = Vector3::new(
            solution.displacements[base],
            solution.displacements[base + 1],
            solution.displacements[base + 2],
        );
        let d_n = u.dot(&s.normal) - prescribed_limb_radial_disp_mm[idx];
        excursions.push(d_n);

        let p_val = solution.inner_pressures_mpa[idx];
        peak_p = peak_p.max(p_val);
        p_area_sum += p_val * s.area_mm2;
        total_area += s.area_mm2;
        points.push(liner.fem_mesh.nodes[s.node]);
    }

    let mean_p = p_area_sum / total_area.max(1e-12);
    let pressure_field = NodalSurfaceScalarField::new(
        points,
        solution.inner_pressures_mpa.clone(),
        interpolation_radius_mm,
    )?;

    Ok(SingleLoadCaseResult {
        kind,
        solution,
        axial_force_n: resultant.y,
        ap_bending_moment_n_mm: resultant.z,
        ap_shear_force_n: resultant.x,
        peak_inner_pressure_mpa: peak_p,
        mean_inner_pressure_mpa: mean_p,
        prescribed_limb_radial_disp_mm,
        inner_normal_excursion_mm: excursions,
        pressure_field,
        solve_time_secs,
    })
}

#[cfg(test)]
mod tests {
    use op_core::LinerSocketInterface;
    use op_lattice::ClinicalLandmarks;
    use op_rectify::{build_coupled_liner_socket_sdfs, generate_transtibial_limb};
    use op_rve::{RveTopology, TpuFilament};

    use super::*;
    use crate::contact::rve_cell_to_neo_hookean;
    use crate::extruded_mesh::{extrude_coupled_liner, RadialExtrusionConfig};
    use crate::winkler_limb::WinklerConfig;

    #[test]
    fn load_cases_validation_rejects_invalid_inputs_without_silent_fallback() {
        let mut cfg = ClinicalLoadCasesConfig::default();
        cfg.stance.axial_load_n = -10.0;
        assert!(matches!(cfg.validate(), Err(OpError::InvalidParameter { .. })));

        cfg = ClinicalLoadCasesConfig::default();
        cfg.volume_swing.shrinkage_fraction = 0.05;
        assert!(matches!(cfg.validate(), Err(OpError::InvalidParameter { .. })));

        cfg = ClinicalLoadCasesConfig::default();
        cfg.volume_swing.swelling_fraction = -0.05;
        assert!(matches!(cfg.validate(), Err(OpError::InvalidParameter { .. })));

        cfg = ClinicalLoadCasesConfig::default();
        cfg.interpolation_radius_mm = 0.0;
        assert!(matches!(cfg.validate(), Err(OpError::InvalidParameter { .. })));

        assert!(matches!(
            NodalSurfaceScalarField::new(vec![], vec![], 10.0),
            Err(OpError::InvalidParameter { .. })
        ));
    }

    #[test]
    fn load_cases_nodal_surface_scalar_field_interpolates_and_bounds_soundly() {
        let pts = vec![
            Point3::new(0.0, 40.0, -75.0),
            Point3::new(40.0, 0.0, -24.0),
            Point3::new(0.0, -40.0, -65.0),
        ];
        let vals = vec![1.2, 0.8, 0.1];
        let field = NodalSurfaceScalarField::new(pts.clone(), vals.clone(), 30.0).unwrap();

        for (p, v) in pts.iter().zip(&vals) {
            assert!((field.eval(*p) - v).abs() < 1e-9);
        }

        // Far outside compact support still returns finite bounded values via IDW fallback.
        let far = Point3::new(200.0, -150.0, 120.0);
        let far_val = field.eval(far);
        assert!(far_val.is_finite());
        let (lo, hi) = field.eval_interval(
            Point3::new(-100.0, -100.0, -100.0),
            Point3::new(100.0, 100.0, 100.0),
        );
        assert!(lo <= 0.1 + 1e-12 && hi >= 1.2 - 1e-12);
        assert!(lo <= field.eval(Point3::new(10.0, 10.0, -50.0)) && field.eval(Point3::new(10.0, 10.0, -50.0)) <= hi);

        // Tight local interval check near node 0 (away from node 2 with value 0.1).
        let (local_lo, local_hi) = field.eval_interval(
            Point3::new(-2.0, 38.0, -77.0),
            Point3::new(2.0, 42.0, -73.0),
        );
        assert!(local_lo >= 0.7 && local_hi <= 1.2 + 1e-12);
        let q_local = Point3::new(1.0, 39.0, -74.0);
        let v_local = field.eval(q_local);
        assert!(local_lo <= v_local && v_local <= local_hi);

        // Large-span grid with small support radius still matches exact Wendland without bucket miss.
        let wide_pts = vec![
            Point3::new(0.0, 0.0, -300.0),
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 0.0, 300.0),
        ];
        let wide_vals = vec![0.2, 0.5, 0.9];
        let wide_field = NodalSurfaceScalarField::new(wide_pts, wide_vals, 3.0).unwrap();
        assert!((wide_field.eval(Point3::new(0.0, 0.0, 299.0)) - 0.9).abs() < 1e-6);
    }

    #[test]
    fn load_cases_stance_and_volume_swing_tt_limb_benchmark() {
        let seed: u64 = 42;
        let tt = generate_transtibial_limb(160.0, 50.0, 32.0, 30.0, false, false, 12, 18, seed)
            .expect("synthetic TT limb generation succeeds");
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

        let mat = rve_cell_to_neo_hookean(RveTopology::Gyroid, 0.35, TpuFilament::Tpu85A).unwrap();
        let winkler_base =
            WinklerFoundation::from_landmarks(&liner, &landmarks, &WinklerConfig::default())
                .unwrap();

        let cfg = ClinicalLoadCasesConfig::default();
        let res = solve_uniform_clinical_load_cases(
            &liner,
            mat,
            &winkler_base,
            Arc::new(coupled.socket_inner_sdf.clone()),
            &cfg,
            seed,
        )
        .expect("all 3 clinical load cases must converge cleanly");

        // 1. Performance budget: full 3-load-case solve on synthetic TT limb < 15 s.
        println!(
            "[TASK-018 benchmark] total={:.3}s (stance={:.3}s, -5%={:.3}s, +5%={:.3}s)",
            res.total_solve_time_secs,
            res.stance.solve_time_secs,
            res.volume_loss.solve_time_secs,
            res.volume_gain.solve_time_secs,
        );
        assert!(
            res.total_solve_time_secs < 15.0,
            "clinical load cases exceeded 15 s budget: {:.3} s",
            res.total_solve_time_secs
        );

        // 2. Clean FEM & unilateral contact convergence for all 3 cases.
        for case in [&res.stance, &res.volume_loss, &res.volume_gain] {
            assert!(
                case.solution.min_jacobian > 0.0,
                "{}: min_jacobian={} <= 0",
                case.kind.label(),
                case.solution.min_jacobian
            );
            assert!(
                !case.solution.has_negative_pivot && case.solution.min_tangent_pivot > 0.0,
                "{}: tangent not SPD (min_pivot={})",
                case.kind.label(),
                case.solution.min_tangent_pivot
            );
            assert!(
                case.solution.max_penetration_mm < 0.05,
                "{}: penetration {:.5} mm >= 0.05 mm",
                case.kind.label(),
                case.solution.max_penetration_mm
            );
        }

        // 3. Stance load resultant calibration matches target shear, axial load, and AP bending moment.
        let shear_err = (res.stance.ap_shear_force_n - cfg.stance.ap_shear_n).abs()
            / cfg.stance.ap_shear_n.abs();
        let axial_err = (res.stance.axial_force_n - cfg.stance.axial_load_n).abs()
            / cfg.stance.axial_load_n;
        let moment_err = (res.stance.ap_bending_moment_n_mm - cfg.stance.ap_bending_moment_n_mm)
            .abs()
            / cfg.stance.ap_bending_moment_n_mm;
        assert!(
            shear_err <= cfg.stance.load_tolerance_rel,
            "stance AP shear {:.1} N vs target {:.1} N (err={:.3})",
            res.stance.ap_shear_force_n,
            cfg.stance.ap_shear_n,
            shear_err
        );
        assert!(
            axial_err <= cfg.stance.load_tolerance_rel,
            "stance axial force {:.1} N vs target {:.1} N (err={:.3})",
            res.stance.axial_force_n,
            cfg.stance.axial_load_n,
            axial_err
        );
        assert!(
            moment_err <= cfg.stance.load_tolerance_rel,
            "stance AP moment {:.1} N*mm vs target {:.1} N*mm (err={:.3})",
            res.stance.ap_bending_moment_n_mm,
            cfg.stance.ap_bending_moment_n_mm,
            moment_err
        );

        // 4. Stance peak pressure P(x) concentrates over bony landmarks vs soft calf belly.
        let p_field: &dyn ScalarField = res.pressure_field();
        let p_crest_peak = res.peak_stance_pressure_near(landmarks.tibial_crest, 26.0).unwrap();
        let p_fib_peak = res.peak_stance_pressure_near(landmarks.fibular_head, 26.0).unwrap();
        let p_calf = p_field.eval(landmarks.calf_belly);
        let p_crest_field = p_field.eval(landmarks.tibial_crest);
        println!(
            "[TASK-018 pressures MPa] crest_peak={p_crest_peak:.4}, crest_field={p_crest_field:.4}, fib_peak={p_fib_peak:.4}, calf={p_calf:.4}"
        );
        assert!(
            p_crest_peak > 3.0 * p_calf && p_crest_field > 2.5 * p_calf,
            "expected tibial crest stance pressure (peak={p_crest_peak:.4}, field={p_crest_field:.4} MPa) >> calf belly ({p_calf:.4} MPa)"
        );
        assert!(
            p_fib_peak > 2.0 * p_calf,
            "expected fibular head stance pressure (peak={p_fib_peak:.4} MPa) >> calf belly ({p_calf:.4} MPa)"
        );

        // 5. Volume-swing physics: -5% shrinkage unloads strongly vs +5% swelling.
        assert!(
            res.volume_loss.mean_inner_pressure_mpa < 0.25 * res.volume_gain.mean_inner_pressure_mpa,
            "expected -5% loss mean pressure ({:.4}) << +5% gain ({:.4})",
            res.volume_loss.mean_inner_pressure_mpa,
            res.volume_gain.mean_inner_pressure_mpa
        );
        assert!(
            res.volume_gain.solution.active_contact_nodes
                > res.volume_loss.solution.active_contact_nodes,
            "expected more socket contact at +5% gain ({}) than -5% loss ({})",
            res.volume_gain.solution.active_contact_nodes,
            res.volume_loss.solution.active_contact_nodes
        );

        // 6. Radial volume-sensitivity V(x) highlights compliant calf belly vs rigid tibial crest,
        //    while dP/d(eps) highlights pressure-sensitive bony zones.
        let v_field: &dyn ScalarField = res.volume_sensitivity_field();
        let v_calf = v_field.eval(landmarks.calf_belly);
        let v_crest = v_field.eval(landmarks.tibial_crest);
        let dp_field: &dyn ScalarField = res.pressure_volume_sensitivity_field();
        let dp_crest = dp_field.eval(landmarks.tibial_crest);
        let dp_calf = dp_field.eval(landmarks.calf_belly);
        println!(
            "[TASK-018 V(x) mm/MPa] calf={v_calf:.4}, crest={v_crest:.4} | [dP/deps MPa] crest={dp_crest:.4}, calf={dp_calf:.4}"
        );
        assert!(
            v_calf > 2.0 * v_crest && v_crest >= 0.0,
            "expected V(calf_belly)={v_calf:.4} mm/MPa > 2x V(tibial_crest)={v_crest:.4} mm/MPa"
        );
        assert!(
            dp_crest > 2.0 * dp_calf,
            "expected dP/deps(tibial_crest)={dp_crest:.4} MPa > 2x dP/deps(calf_belly)={dp_calf:.4} MPa"
        );

        // 7. Determinism check with identical seed & inputs.
        let loss2 = solve_volume_swing_load_case(
            &liner,
            &vec![mat; liner.fem_mesh.num_elements()],
            &winkler_base,
            Arc::new(coupled.socket_inner_sdf.clone()),
            ClinicalLoadCaseKind::VolumeLossMinus5Pct,
            cfg.volume_swing.shrinkage_fraction,
            cfg.volume_swing.tension_ratio,
            cfg.stance.pivot_z_mm,
            &cfg.contact,
            cfg.interpolation_radius_mm,
        )
        .unwrap();
        assert_eq!(
            res.volume_loss.solution.inner_pressures_mpa,
            loss2.solution.inner_pressures_mpa
        );
    }
}
