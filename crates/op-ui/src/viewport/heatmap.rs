//! Clinical heatmap scalar evaluation, 3D lookup caching, and mesh vertex/scalar packing.

use std::collections::BTreeMap;
use std::sync::Arc;

use egui::Color32;
use nalgebra::Point3;
use op_core::{DensityOverrideTerm, OpError, OpResult, ScalarField, TriMesh, Vec3};
use op_lattice::ClinicalHeuristicField;
use op_rectify::{collect_density_overrides, CoupledSdfs, SdfGrid};
use parry3d::query::PointQueryWithLocation;
use parry3d::shape::TriMesh as ParryTriMesh;

use crate::state::ClinicianState;
use super::pipeline::{MeshRenderData, MeshVertex};

/// Maximum signed atrophy/swelling magnitude (`±5.0 mm`) mapped to `[0.0, 1.0]` in [`HeatmapMode::AtrophyDiff`].
pub const ATROPHY_DIFF_RANGE_MM: f64 = 5.0;

/// Five clinical scalar heatmaps supported by the WebGL2-compatible shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeatmapMode {
    HeuristicPressure,
    LatticeDensity,
    AirflowPorosity,
    SocketLinerClearance,
    AtrophyDiff,
}

impl HeatmapMode {
    /// All 5 clinical heatmap modes in toolbar display order.
    pub const fn all() -> [Self; 5] {
        [
            Self::HeuristicPressure,
            Self::LatticeDensity,
            Self::AirflowPorosity,
            Self::SocketLinerClearance,
            Self::AtrophyDiff,
        ]
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::HeuristicPressure => "Contact / Heuristic Pressure",
            Self::LatticeDensity => "Lattice Density",
            Self::AirflowPorosity => "Airflow Porosity",
            Self::SocketLinerClearance => "Socket / Liner Clearance",
            Self::AtrophyDiff => "Follow-Up Atrophy Diff (mm)",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::HeuristicPressure => "Pressure",
            Self::LatticeDensity => "Density",
            Self::AirflowPorosity => "Porosity",
            Self::SocketLinerClearance => "Clearance",
            Self::AtrophyDiff => "Atrophy Diff",
        }
    }

    pub const fn index(self) -> u32 {
        match self {
            Self::HeuristicPressure => 0,
            Self::LatticeDensity => 1,
            Self::AirflowPorosity => 2,
            Self::SocketLinerClearance => 3,
            Self::AtrophyDiff => 4,
        }
    }

    pub const fn legend_endpoints(self) -> (&'static str, &'static str) {
        match self {
            Self::HeuristicPressure => ("Low Relief", "High Bony Peak"),
            Self::LatticeDensity => ("Soft (0.18)", "Stiff (0.55)"),
            Self::AirflowPorosity => ("Dense", "Open Breathable"),
            Self::SocketLinerClearance => ("Tight (0 mm)", "Open (>1.2 mm)"),
            Self::AtrophyDiff => ("-5 mm (Atrophy)", "+5 mm (Swell)"),
        }
    }

    pub const fn legend_stops(self) -> [Color32; 4] {
        match self {
            Self::HeuristicPressure => [
                Color32::from_rgb(41, 92, 184),
                Color32::from_rgb(36, 184, 173),
                Color32::from_rgb(245, 191, 46),
                Color32::from_rgb(224, 46, 41),
            ],
            Self::LatticeDensity => [
                Color32::from_rgb(61, 33, 115),
                Color32::from_rgb(33, 133, 143),
                Color32::from_rgb(71, 194, 107),
                Color32::from_rgb(247, 222, 61),
            ],
            Self::AirflowPorosity => [
                Color32::from_rgb(46, 56, 77),
                Color32::from_rgb(38, 122, 199),
                Color32::from_rgb(46, 199, 199),
                Color32::from_rgb(173, 245, 199),
            ],
            Self::SocketLinerClearance => [
                Color32::from_rgb(230, 61, 46),
                Color32::from_rgb(51, 204, 122),
                Color32::from_rgb(46, 148, 224),
                Color32::from_rgb(36, 61, 158),
            ],
            Self::AtrophyDiff => [
                Color32::from_rgb(26, 92, 219),
                Color32::from_rgb(172, 194, 238),
                Color32::from_rgb(238, 179, 179),
                Color32::from_rgb(224, 46, 46),
            ],
        }
    }
}

pub(crate) const LARGE_MESH_GRID_THRESHOLD: usize = 20_000;
const SCALAR_GRID_PITCH_MM: f64 = 3.0;
const CLEARANCE_GRID_PITCH_MM: f64 = 2.0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PartFingerprint {
    tag: u8,
    verts: usize,
    faces: usize,
    sample_hash: u64,
}

impl PartFingerprint {
    pub(crate) fn empty() -> Self {
        Self {
            tag: 0,
            verts: 0,
            faces: 0,
            sample_hash: 0,
        }
    }

    pub(crate) fn from_mesh(tag: u8, mesh: Option<&TriMesh>) -> Self {
        match mesh {
            Some(m) => Self {
                tag,
                verts: m.vertices.len(),
                faces: m.faces.len(),
                sample_hash: mesh_sample_hash(m),
            },
            None => Self::empty(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ScalarSyncKey {
    heatmap_mode: HeatmapMode,
    has_coupled_sdfs: bool,
    coupled_sdf_ptr: usize,
    coupled_mesh_hash: u64,
    liner_thickness_bits: u64,
    fea_revision: u64,
    has_fea_plan: bool,
    landmarks_hash: u64,
    bony_relief_bits: u64,
    volume_swing_bits: u64,
    density_overrides_hash: u64,
    atrophy_diff_revision: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ClearanceGridKey {
    pub(crate) limb_sdf_ptr: usize,
    pub(crate) limb_mesh_hash: u64,
    pub(crate) liner_thickness_bits: u64,
    pub(crate) total_offset_bits: u64,
}

/// Lightweight 3D trilinear scalar lookup table (WASM-safe, no exterior distance extrapolation).
#[derive(Debug, Clone)]
pub(crate) struct ScalarGrid3D {
    origin: Point3<f64>,
    max_point: Point3<f64>,
    pitch_mm: f64,
    dims: [usize; 3],
    values: Vec<f32>,
}

impl ScalarGrid3D {
    fn sample(
        min: Point3<f64>,
        max: Point3<f64>,
        preferred_pitch_mm: f64,
        eval_fn: impl Fn(Point3<f64>) -> f64,
    ) -> Self {
        let lo = Point3::new(
            min.x.min(max.x) - 1.0,
            min.y.min(max.y) - 1.0,
            min.z.min(max.z) - 1.0,
        );
        let hi = Point3::new(
            min.x.max(max.x) + 1.0,
            min.y.max(max.y) + 1.0,
            min.z.max(max.z) + 1.0,
        );
        let span = [
            (hi.x - lo.x).max(1.0),
            (hi.y - lo.y).max(1.0),
            (hi.z - lo.z).max(1.0),
        ];

        let mut pitch = preferred_pitch_mm.max(1.0);
        loop {
            let nx = ((span[0] / pitch).ceil() as usize + 1).max(2);
            let ny = ((span[1] / pitch).ceil() as usize + 1).max(2);
            let nz = ((span[2] / pitch).ceil() as usize + 1).max(2);
            if nx.saturating_mul(ny).saturating_mul(nz) <= 262_144 {
                let dims = [nx, ny, nz];
                let max_point = Point3::new(
                    lo.x + (nx - 1) as f64 * pitch,
                    lo.y + (ny - 1) as f64 * pitch,
                    lo.z + (nz - 1) as f64 * pitch,
                );
                let mut values = Vec::with_capacity(nx * ny * nz);
                for iz in 0..nz {
                    let z = lo.z + iz as f64 * pitch;
                    for iy in 0..ny {
                        let y = lo.y + iy as f64 * pitch;
                        for ix in 0..nx {
                            let x = lo.x + ix as f64 * pitch;
                            let v = eval_fn(Point3::new(x, y, z));
                            values.push(if v.is_finite() { v as f32 } else { 0.0 });
                        }
                    }
                }
                return Self {
                    origin: lo,
                    max_point,
                    pitch_mm: pitch,
                    dims,
                    values,
                };
            }
            pitch *= 1.25;
        }
    }

    #[inline]
    pub(crate) fn eval(&self, p: Point3<f64>) -> f32 {
        let px = p.x.clamp(self.origin.x, self.max_point.x);
        let py = p.y.clamp(self.origin.y, self.max_point.y);
        let pz = p.z.clamp(self.origin.z, self.max_point.z);

        let fx = ((px - self.origin.x) / self.pitch_mm).clamp(0.0, (self.dims[0] - 1) as f64);
        let fy = ((py - self.origin.y) / self.pitch_mm).clamp(0.0, (self.dims[1] - 1) as f64);
        let fz = ((pz - self.origin.z) / self.pitch_mm).clamp(0.0, (self.dims[2] - 1) as f64);

        let ix = (fx.floor() as usize).min(self.dims[0] - 2);
        let iy = (fy.floor() as usize).min(self.dims[1] - 2);
        let iz = (fz.floor() as usize).min(self.dims[2] - 2);

        let tx = (fx - ix as f64) as f32;
        let ty = (fy - iy as f64) as f32;
        let tz = (fz - iz as f64) as f32;

        let [nx, ny, _] = self.dims;
        let stride_z = nx * ny;
        let base = iz * stride_z + iy * nx + ix;

        let c000 = self.values[base];
        let c100 = self.values[base + 1];
        let c010 = self.values[base + nx];
        let c110 = self.values[base + nx + 1];
        let c001 = self.values[base + stride_z];
        let c101 = self.values[base + stride_z + 1];
        let c011 = self.values[base + stride_z + nx];
        let c111 = self.values[base + stride_z + nx + 1];

        let c00 = c000 + tx * (c100 - c000);
        let c10 = c010 + tx * (c110 - c010);
        let c01 = c001 + tx * (c101 - c001);
        let c11 = c011 + tx * (c111 - c011);

        let c0 = c00 + ty * (c10 - c00);
        let c1 = c01 + ty * (c11 - c01);
        (c0 + tz * (c1 - c0)).clamp(0.0, 1.0)
    }
}

fn landmarks_hash(landmarks: &BTreeMap<String, Vec3>) -> u64 {
    let mut h = (landmarks.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for (k, v) in landmarks {
        for b in k.as_bytes() {
            h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ (*b as u64);
        }
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb) ^ v.x.to_bits();
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb) ^ v.y.to_bits();
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb) ^ v.z.to_bits();
    }
    h
}

pub(crate) fn mesh_sample_hash(mesh: &TriMesh) -> u64 {
    let mut h = (mesh.vertices.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= (mesh.faces.len() as u64).rotate_left(17);
    let n = mesh.vertices.len();
    for idx in [0, n / 2, n.saturating_sub(1)] {
        if let Some(v) = mesh.vertices.get(idx) {
            h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ v.x.to_bits();
            h = h.wrapping_mul(0x94d0_49bb_1331_11eb) ^ v.y.to_bits();
            h = h.wrapping_mul(0xd6e8_feb8_6659_fd93) ^ v.z.to_bits();
        }
    }
    h
}

pub(crate) fn select_primary_mesh(state: &ClinicianState) -> (u8, Option<&TriMesh>) {
    if let Some(ref liner) = state.liner_mesh {
        (3, Some(liner))
    } else if let Some(ref rect) = state.rectification {
        (2, Some(&rect.rectified_mesh))
    } else if let Some(ref canonical) = state.canonical_mesh {
        (1, Some(canonical))
    } else {
        (0, None)
    }
}

fn density_overrides_hash(state: &ClinicianState) -> u64 {
    let Ok(overrides) = collect_density_overrides(&state.annotations) else {
        return state.annotations_revision ^ 0xdead_beef;
    };
    let mut h = (overrides.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for t in &overrides {
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ t.center_mm.x.to_bits();
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb) ^ t.center_mm.y.to_bits();
        h = h.wrapping_mul(0xd6e8_feb8_6659_fd93) ^ t.center_mm.z.to_bits();
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ t.radius_mm.to_bits();
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb) ^ t.density_delta.to_bits();
    }
    h
}

#[inline]
fn eval_override_delta(overrides: &[DensityOverrideTerm], p: Point3<f64>) -> f64 {
    let mut delta = 0.0;
    for t in overrides {
        let d = t.eval(p);
        if d.is_finite() {
            delta += d;
        }
    }
    delta
}

pub(crate) fn compute_scalar_sync_key(state: &ClinicianState, mode: HeatmapMode) -> ScalarSyncKey {
    #[cfg(not(target_arch = "wasm32"))]
    let has_fea_plan = state.fea_plan.is_some();
    #[cfg(target_arch = "wasm32")]
    let has_fea_plan = false;

    let (coupled_sdf_ptr, coupled_mesh_hash) = state
        .coupled_sdfs
        .as_ref()
        .map(|c| {
            (
                Arc::as_ptr(&c.limb_sdf) as usize,
                mesh_sample_hash(c.limb_sdf.mesh()),
            )
        })
        .unwrap_or((0, 0));

    let uses_heuristic = !matches!(
        mode,
        HeatmapMode::SocketLinerClearance | HeatmapMode::AtrophyDiff
    ) && !has_fea_plan;
    let uses_density_overrides =
        matches!(mode, HeatmapMode::LatticeDensity | HeatmapMode::AirflowPorosity);
    let uses_atrophy_diff = mode == HeatmapMode::AtrophyDiff;

    ScalarSyncKey {
        heatmap_mode: mode,
        has_coupled_sdfs: state.coupled_sdfs.is_some(),
        coupled_sdf_ptr,
        coupled_mesh_hash,
        liner_thickness_bits: state.params.liner_thickness_mm.to_bits(),
        fea_revision: state.fea_revision,
        has_fea_plan,
        landmarks_hash: if uses_heuristic {
            landmarks_hash(&state.landmarks)
        } else {
            0
        },
        bony_relief_bits: if uses_heuristic {
            state.params.bony_relief_softness.to_bits()
        } else {
            0
        },
        volume_swing_bits: if uses_heuristic {
            state.params.volume_swing_accommodation.to_bits()
        } else {
            0
        },
        density_overrides_hash: if uses_density_overrides {
            density_overrides_hash(state)
        } else {
            0
        },
        atrophy_diff_revision: if uses_atrophy_diff {
            state.atrophy_diff_revision
        } else {
            0
        },
    }
}

/// Maps signed longitudinal deviation (`mm`) into normalized `[0.0, 1.0]` with `0.0 mm -> 0.5`.
#[inline]
pub fn normalize_atrophy_dev_mm(dev_mm: f64) -> OpResult<f32> {
    if !dev_mm.is_finite() {
        return Err(OpError::InvalidGeometry(
            "Non-finite longitudinal surface deviation".to_string(),
        ));
    }
    Ok(((dev_mm / ATROPHY_DIFF_RANGE_MM) * 0.5 + 0.5).clamp(0.0, 1.0) as f32)
}

fn build_atrophy_bvh_sampler<'a>(
    baseline: &'a TriMesh,
    devs: &'a [f64],
) -> OpResult<impl Fn(Point3<f64>) -> f64 + 'a> {
    let parry_verts: Vec<Point3<f32>> = baseline
        .vertices
        .iter()
        .map(|v| Point3::new(v.x as f32, v.y as f32, v.z as f32))
        .collect();
    let parry_faces: Vec<[u32; 3]> = baseline
        .faces
        .iter()
        .map(|&[a, b, c]| [a as u32, b as u32, c as u32])
        .collect();
    let parry_mesh = ParryTriMesh::new(parry_verts, parry_faces)
        .map_err(|err| OpError::SdfError(format!("parry3d atrophy sampler failed: {err}")))?;

    Ok(move |p: Point3<f64>| -> f64 {
        let q = Point3::new(p.x as f32, p.y as f32, p.z as f32);
        let (_, loc) = parry_mesh.project_local_point_and_get_location(&q, false);
        let face_idx = loc.0 as usize;
        let Some(&[ia, ib, ic]) = baseline.faces.get(face_idx) else {
            return 0.0;
        };
        let mut best_idx = ia;
        let mut best_d2 = (p - baseline.vertices[ia].to_point3()).norm_squared();
        for &cand in &[ib, ic] {
            let d2 = (p - baseline.vertices[cand].to_point3()).norm_squared();
            if d2 < best_d2 {
                best_d2 = d2;
                best_idx = cand;
            }
        }
        devs.get(best_idx).copied().unwrap_or(0.0)
    })
}

pub(crate) fn build_clearance_grid(coupled: &CoupledSdfs) -> OpResult<Arc<SdfGrid>> {
    let (bmin, bmax) = coupled.limb_sdf.bounds();
    let pad = coupled.total_offset_mm + 16.0;
    let gmin = Point3::new(bmin.x - pad, bmin.y - pad, bmin.z - pad);
    let gmax = Point3::new(bmax.x + pad, bmax.y + pad, bmax.z + pad);
    let span_max = (gmax.x - gmin.x)
        .max(gmax.y - gmin.y)
        .max(gmax.z - gmin.z)
        .max(10.0);
    let pitch = CLEARANCE_GRID_PITCH_MM.max(span_max / 110.0);
    Ok(Arc::new(SdfGrid::from_field(
        &*coupled.limb_sdf,
        gmin,
        gmax,
        pitch,
    )?))
}

pub(crate) fn build_scalar_grid_for_bounds(
    bmin: Point3<f64>,
    bmax: Point3<f64>,
    state: &ClinicianState,
    mode: HeatmapMode,
) -> OpResult<Option<ScalarGrid3D>> {
    match mode {
        HeatmapMode::HeuristicPressure
        | HeatmapMode::LatticeDensity
        | HeatmapMode::AirflowPorosity => {
            let overrides = collect_density_overrides(&state.annotations)?;

            #[cfg(not(target_arch = "wasm32"))]
            if let Some(ref plan) = state.fea_plan {
                let min_d = plan.config.min_relative_density;
                let max_d = plan.config.max_relative_density;
                let span_d = (max_d - min_d).max(1e-6);
                let p_norm_ref = plan.baseline_peak_pressure_mpa.max(1e-6);
                let p_field = plan.pressure_field();
                let d_field = plan.density_field();
                let extra_overrides: Vec<DensityOverrideTerm> = if plan.density_overrides()
                    == overrides.as_slice()
                {
                    Vec::new()
                } else {
                    overrides
                        .iter()
                        .filter(|t| !plan.density_overrides().contains(t))
                        .copied()
                        .collect()
                };
                let grid = ScalarGrid3D::sample(bmin, bmax, SCALAR_GRID_PITCH_MM, |p| match mode {
                    HeatmapMode::HeuristicPressure => {
                        (p_field.eval(p) / p_norm_ref).clamp(0.0, 1.0)
                    }
                    HeatmapMode::LatticeDensity => {
                        let d = (d_field.eval(p) + eval_override_delta(&extra_overrides, p))
                            .clamp(min_d, max_d);
                        ((d - min_d) / span_d).clamp(0.0, 1.0)
                    }
                    HeatmapMode::AirflowPorosity => {
                        let d = (d_field.eval(p) + eval_override_delta(&extra_overrides, p))
                            .clamp(min_d, max_d);
                        let norm_d = ((d - min_d) / span_d).clamp(0.0, 1.0);
                        1.0 - norm_d
                    }
                    HeatmapMode::SocketLinerClearance | HeatmapMode::AtrophyDiff => unreachable!(),
                });
                return Ok(Some(grid));
            }

            let (landmarks, _) = state.resolve_clinical_landmarks()?;
            let cfg = state.params.to_heuristic_config()?;
            let heuristic = ClinicalHeuristicField::new(landmarks, cfg.clone())?;
            let min_d = cfg.min_relative_density;
            let max_d = cfg.max_relative_density;
            let span_d = (max_d - min_d).max(1e-6);
            let grid = ScalarGrid3D::sample(bmin, bmax, SCALAR_GRID_PITCH_MM, |p| match mode {
                HeatmapMode::HeuristicPressure => heuristic.eval_pressure(p).clamp(0.0, 1.0),
                HeatmapMode::LatticeDensity => {
                    let d = (heuristic.eval_density(p) + eval_override_delta(&overrides, p))
                        .clamp(min_d, max_d);
                    ((d - min_d) / span_d).clamp(0.0, 1.0)
                }
                HeatmapMode::AirflowPorosity => {
                    let d = (heuristic.eval_density(p) + eval_override_delta(&overrides, p))
                        .clamp(min_d, max_d);
                    let norm_d = ((d - min_d) / span_d).clamp(0.0, 1.0);
                    1.0 - norm_d
                }
                HeatmapMode::SocketLinerClearance | HeatmapMode::AtrophyDiff => unreachable!(),
            });
            Ok(Some(grid))
        }
        HeatmapMode::AtrophyDiff => {
            let (Some(ref baseline), Some(ref diff)) =
                (&state.canonical_mesh, &state.longitudinal_diff)
            else {
                return Ok(None);
            };
            if diff.per_vertex_dev_mm.len() != baseline.vertices.len() {
                return Ok(None);
            }
            let sampler = build_atrophy_bvh_sampler(baseline, &diff.per_vertex_dev_mm)?;
            let grid = ScalarGrid3D::sample(bmin, bmax, SCALAR_GRID_PITCH_MM, |p| {
                let dev = sampler(p);
                f64::from(normalize_atrophy_dev_mm(dev).unwrap_or(0.5))
            });
            Ok(Some(grid))
        }
        HeatmapMode::SocketLinerClearance => Ok(None),
    }
}

pub(crate) fn compute_vertex_scalars_with_caches(
    mesh: &TriMesh,
    state: &ClinicianState,
    part_id: f32,
    mode: HeatmapMode,
    scalar_grid: Option<&ScalarGrid3D>,
    clearance_grid: Option<&SdfGrid>,
) -> OpResult<Vec<f32>> {
    if mode == HeatmapMode::AtrophyDiff {
        if let Some(ref diff) = state.longitudinal_diff {
            if part_id < 0.5 && diff.per_vertex_dev_mm.len() == mesh.vertices.len() {
                return diff
                    .per_vertex_dev_mm
                    .iter()
                    .copied()
                    .map(normalize_atrophy_dev_mm)
                    .collect();
            }
        }
        if let Some(grid) = scalar_grid {
            return Ok(mesh
                .vertices
                .iter()
                .map(|v| grid.eval(Point3::new(v.x, v.y, v.z)))
                .collect());
        }
    }

    if let (
        HeatmapMode::HeuristicPressure
        | HeatmapMode::LatticeDensity
        | HeatmapMode::AirflowPorosity,
        Some(grid),
    ) = (mode, scalar_grid)
    {
        return Ok(mesh
            .vertices
            .iter()
            .map(|v| grid.eval(Point3::new(v.x, v.y, v.z)))
            .collect());
    }

    if mode == HeatmapMode::SocketLinerClearance {
        if let (Some(ref coupled), Some(grid)) = (&state.coupled_sdfs, clearance_grid) {
            let nominal = coupled.interface.nominal_radial_clearance_mm.max(0.1);
            let norm_scale = 3.0 * nominal;
            return Ok(mesh
                .vertices
                .iter()
                .map(|v| {
                    let d_limb = grid.eval(Point3::new(v.x, v.y, v.z));
                    let gap_mm = if part_id < 0.5 {
                        -(d_limb - coupled.total_offset_mm)
                    } else {
                        d_limb - coupled.liner_thickness_mm
                    };
                    (gap_mm / norm_scale).clamp(0.0, 1.0) as f32
                })
                .collect());
        }
    }

    compute_vertex_scalars(mesh, state, part_id, mode)
}

/// Evaluates per-vertex normalized `[0.0, 1.0]` heatmap scalars for `mesh` under `mode`.
pub fn compute_vertex_scalars(
    mesh: &TriMesh,
    state: &ClinicianState,
    part_id: f32,
    mode: HeatmapMode,
) -> OpResult<Vec<f32>> {
    mesh.validate()?;

    if mode == HeatmapMode::AtrophyDiff {
        if let Some(ref diff) = state.longitudinal_diff {
            if part_id < 0.5 && diff.per_vertex_dev_mm.len() == mesh.vertices.len() {
                return diff
                    .per_vertex_dev_mm
                    .iter()
                    .copied()
                    .map(normalize_atrophy_dev_mm)
                    .collect();
            }
        } else {
            return Ok(vec![0.5; mesh.vertices.len()]);
        }
    }

    if mesh.vertices.len() > LARGE_MESH_GRID_THRESHOLD {
        match mode {
            HeatmapMode::HeuristicPressure
            | HeatmapMode::LatticeDensity
            | HeatmapMode::AirflowPorosity
            | HeatmapMode::AtrophyDiff => {
                let (bmin, bmax) = mesh.bounds_points()?;
                if let Some(grid) = build_scalar_grid_for_bounds(bmin, bmax, state, mode)? {
                    return Ok(mesh
                        .vertices
                        .iter()
                        .map(|v| grid.eval(Point3::new(v.x, v.y, v.z)))
                        .collect());
                }
            }
            HeatmapMode::SocketLinerClearance => {
                if let Some(ref coupled) = state.coupled_sdfs {
                    let grid = build_clearance_grid(coupled)?;
                    let nominal = coupled.interface.nominal_radial_clearance_mm.max(0.1);
                    let norm_scale = 3.0 * nominal;
                    return Ok(mesh
                        .vertices
                        .iter()
                        .map(|v| {
                            let d_limb = grid.eval(Point3::new(v.x, v.y, v.z));
                            let gap_mm = if part_id < 0.5 {
                                -(d_limb - coupled.total_offset_mm)
                            } else {
                                d_limb - coupled.liner_thickness_mm
                            };
                            (gap_mm / norm_scale).clamp(0.0, 1.0) as f32
                        })
                        .collect());
                }
            }
        }
    }

    match mode {
        HeatmapMode::HeuristicPressure
        | HeatmapMode::LatticeDensity
        | HeatmapMode::AirflowPorosity => {
            let overrides = collect_density_overrides(&state.annotations)?;

            #[cfg(not(target_arch = "wasm32"))]
            if let Some(ref plan) = state.fea_plan {
                let min_d = plan.config.min_relative_density;
                let max_d = plan.config.max_relative_density;
                let span_d = (max_d - min_d).max(1e-6);
                let p_norm_ref = plan.baseline_peak_pressure_mpa.max(1e-6);
                let p_field = plan.pressure_field();
                let d_field = plan.density_field();
                let extra_overrides: Vec<DensityOverrideTerm> = if plan.density_overrides()
                    == overrides.as_slice()
                {
                    Vec::new()
                } else {
                    overrides
                        .iter()
                        .filter(|t| !plan.density_overrides().contains(t))
                        .copied()
                        .collect()
                };
                let scalars = mesh
                    .vertices
                    .iter()
                    .map(|v| {
                        let p = Point3::new(v.x, v.y, v.z);
                        match mode {
                            HeatmapMode::HeuristicPressure => {
                                (p_field.eval(p) / p_norm_ref).clamp(0.0, 1.0) as f32
                            }
                            HeatmapMode::LatticeDensity => {
                                let d = (d_field.eval(p)
                                    + eval_override_delta(&extra_overrides, p))
                                .clamp(min_d, max_d);
                                ((d - min_d) / span_d).clamp(0.0, 1.0) as f32
                            }
                            HeatmapMode::AirflowPorosity => {
                                let d = (d_field.eval(p)
                                    + eval_override_delta(&extra_overrides, p))
                                .clamp(min_d, max_d);
                                let norm_d = ((d - min_d) / span_d).clamp(0.0, 1.0);
                                (1.0 - norm_d) as f32
                            }
                            HeatmapMode::SocketLinerClearance | HeatmapMode::AtrophyDiff => {
                                unreachable!()
                            }
                        }
                    })
                    .collect();
                return Ok(scalars);
            }

            let (landmarks, _) = state.resolve_clinical_landmarks()?;
            let cfg = state.params.to_heuristic_config()?;
            let heuristic = ClinicalHeuristicField::new(landmarks, cfg.clone())?;
            let min_d = cfg.min_relative_density;
            let max_d = cfg.max_relative_density;
            let span_d = (max_d - min_d).max(1e-6);

            let scalars = mesh
                .vertices
                .iter()
                .map(|v| {
                    let p = Point3::new(v.x, v.y, v.z);
                    match mode {
                        HeatmapMode::HeuristicPressure => {
                            heuristic.eval_pressure(p).clamp(0.0, 1.0) as f32
                        }
                        HeatmapMode::LatticeDensity => {
                            let d = (heuristic.eval_density(p) + eval_override_delta(&overrides, p))
                                .clamp(min_d, max_d);
                            ((d - min_d) / span_d).clamp(0.0, 1.0) as f32
                        }
                        HeatmapMode::AirflowPorosity => {
                            let d = (heuristic.eval_density(p) + eval_override_delta(&overrides, p))
                                .clamp(min_d, max_d);
                            let norm_d = ((d - min_d) / span_d).clamp(0.0, 1.0);
                            (1.0 - norm_d) as f32
                        }
                        HeatmapMode::SocketLinerClearance | HeatmapMode::AtrophyDiff => {
                            unreachable!()
                        }
                    }
                })
                .collect();
            Ok(scalars)
        }
        HeatmapMode::AtrophyDiff => {
            let (Some(ref baseline), Some(ref diff)) =
                (&state.canonical_mesh, &state.longitudinal_diff)
            else {
                return Ok(vec![0.5; mesh.vertices.len()]);
            };
            if part_id < 0.5 && diff.per_vertex_dev_mm.len() == mesh.vertices.len() {
                return diff
                    .per_vertex_dev_mm
                    .iter()
                    .copied()
                    .map(normalize_atrophy_dev_mm)
                    .collect();
            }
            if diff.per_vertex_dev_mm.len() != baseline.vertices.len() {
                return Ok(vec![0.5; mesh.vertices.len()]);
            }
            let sampler = build_atrophy_bvh_sampler(baseline, &diff.per_vertex_dev_mm)?;
            mesh.vertices
                .iter()
                .map(|v| {
                    let d = sampler(Point3::new(v.x, v.y, v.z));
                    normalize_atrophy_dev_mm(d)
                })
                .collect()
        }
        HeatmapMode::SocketLinerClearance => {
            if let Some(ref coupled) = state.coupled_sdfs {
                let nominal = coupled.interface.nominal_radial_clearance_mm.max(0.1);
                // Normalize so 0.0 mm -> 0.0 (tight), nominal (~0.4 mm) -> 0.333 (optimal green),
                // and >= 3*nominal (~1.2 mm) -> 1.0 (open channel / outer wall).
                let norm_scale = 3.0 * nominal;
                let liner_outer = coupled.liner_outer_sdf();
                let scalars = mesh
                    .vertices
                    .iter()
                    .map(|v| {
                        let p = Point3::new(v.x, v.y, v.z);
                        let gap_mm = if part_id < 0.5 {
                            -coupled.socket_inner_sdf.eval(p)
                        } else {
                            liner_outer.eval(p)
                        };
                        (gap_mm / norm_scale).clamp(0.0, 1.0) as f32
                    })
                    .collect();
                Ok(scalars)
            } else if let Some(ref rect) = state.rectification {
                if rect.relief_field_mm.len() == mesh.vertices.len() {
                    let scalars = rect
                        .relief_field_mm
                        .iter()
                        .map(|&d| ((d + 3.0) / 6.0).clamp(0.0, 1.0) as f32)
                        .collect();
                    return Ok(scalars);
                }
                Ok(vec![0.333; mesh.vertices.len()])
            } else {
                Ok(vec![0.333; mesh.vertices.len()])
            }
        }
    }
}

pub(crate) fn build_mesh_render_data_with_scalars(
    mesh: &TriMesh,
    part_id: f32,
    scalars: &[f32],
    geom_revision: u64,
    revision: u64,
) -> OpResult<MeshRenderData> {
    mesh.validate()?;
    let normals = mesh.vertex_normals();
    let (bmin, bmax) = mesh.bounds();

    let vertices = mesh
        .vertices
        .iter()
        .zip(normals.iter())
        .zip(scalars.iter())
        .map(|((v, n), &s)| MeshVertex {
            position: [v.x as f32, v.y as f32, v.z as f32],
            normal: [n.x as f32, n.y as f32, n.z as f32],
            scalar: s,
            part_id,
        })
        .collect();

    let mut indices = Vec::with_capacity(mesh.faces.len() * 3);
    for &[a, b, c] in &mesh.faces {
        indices.push(a as u32);
        indices.push(b as u32);
        indices.push(c as u32);
    }

    Ok(MeshRenderData {
        vertices,
        indices: Arc::new(indices),
        bounds_min: [bmin.x as f32, bmin.y as f32, bmin.z as f32],
        bounds_max: [bmax.x as f32, bmax.y as f32, bmax.z as f32],
        geom_revision,
        revision,
    })
}

pub(crate) fn update_render_data_scalars(
    existing: &MeshRenderData,
    scalars: &[f32],
    revision: u64,
) -> MeshRenderData {
    let mut vertices = existing.vertices.clone();
    for (v, &s) in vertices.iter_mut().zip(scalars.iter()) {
        v.scalar = s;
    }
    MeshRenderData {
        vertices,
        indices: Arc::clone(&existing.indices),
        bounds_min: existing.bounds_min,
        bounds_max: existing.bounds_max,
        geom_revision: existing.geom_revision,
        revision,
    }
}

/// Converts a [`TriMesh`] into indexed GPU-ready [`MeshRenderData`] with per-vertex heatmap scalars.
pub fn build_mesh_render_data(
    mesh: &TriMesh,
    state: &ClinicianState,
    part_id: f32,
    mode: HeatmapMode,
    revision: u64,
) -> OpResult<MeshRenderData> {
    mesh.validate()?;
    let scalars = compute_vertex_scalars(mesh, state, part_id, mode)?;
    build_mesh_render_data_with_scalars(mesh, part_id, &scalars, revision, revision)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::DeviceKind;

    #[test]
    fn all_four_heatmap_modes_compute_finite_normalized_scalars() {
        let mut state = ClinicianState::new();
        state.load_sample(DeviceKind::Transtibial).unwrap();
        state.apply_rectification().unwrap();
        let mesh = state
            .rectification
            .as_ref()
            .unwrap()
            .rectified_mesh
            .clone();

        for mode in HeatmapMode::all() {
            let data = build_mesh_render_data(&mesh, &state, 0.0, mode, 1).unwrap();
            assert_eq!(data.vertices.len(), mesh.vertices.len());
            assert_eq!(data.indices.len(), mesh.faces.len() * 3);
            let mut min_s = f32::INFINITY;
            let mut max_s = f32::NEG_INFINITY;
            for v in &data.vertices {
                assert!(v.scalar.is_finite());
                assert!((0.0..=1.0).contains(&v.scalar));
                min_s = min_s.min(v.scalar);
                max_s = max_s.max(v.scalar);
            }
            if !matches!(
                mode,
                HeatmapMode::SocketLinerClearance | HeatmapMode::AtrophyDiff
            ) {
                assert!(
                    max_s > min_s + 0.05,
                    "expected spatial variation for {mode:?}, got [{min_s}, {max_s}]"
                );
            }
        }

        // Verify AtrophyDiff neutral 0.5 at zero deviation and diverging [0, 1] after -5% atrophy.
        let neutral = compute_vertex_scalars(&mesh, &state, 0.0, HeatmapMode::AtrophyDiff).unwrap();
        assert!(neutral.iter().all(|&s| (s - 0.5).abs() < 1e-6));
        assert!((normalize_atrophy_dev_mm(-5.0).unwrap() - 0.0).abs() < 1e-6);
        assert!((normalize_atrophy_dev_mm(0.0).unwrap() - 0.5).abs() < 1e-6);
        assert!((normalize_atrophy_dev_mm(5.0).unwrap() - 1.0).abs() < 1e-6);

        state.generate_synthetic_atrophy_followup(0.05, 42).unwrap();
        let diff_scalars =
            compute_vertex_scalars(state.canonical_mesh.as_ref().unwrap(), &state, 0.0, HeatmapMode::AtrophyDiff)
                .unwrap();
        assert!(diff_scalars.iter().all(|&s| s.is_finite() && (0.0..=1.0).contains(&s)));
        assert!(
            diff_scalars.iter().copied().fold(f32::INFINITY, f32::min) < 0.35,
            "expected blue atrophy (< 0.35) scalars for -5% follow-up"
        );

        // Verify SocketLinerClearance maps tight contact (~0 mm) < nominal (~0.4 mm) < open channel (>1.2 mm).
        let mut shifted = mesh.clone();
        let normals = mesh.vertex_normals();
        let coupled = state.coupled_sdfs.as_ref().unwrap();
        let offset_total = coupled.total_offset_mm;
        let offset_liner = coupled.liner_thickness_mm;
        // Move vertex 0 onto socket inner wall (~0 mm gap), vertex 1 onto liner outer (~0.4 mm), vertex 2 inside limb (>1.2 mm).
        shifted.vertices[0] = op_core::math3d::v_add(
            mesh.vertices[0],
            op_core::math3d::v_scale(normals[0], offset_total),
        );
        shifted.vertices[1] = op_core::math3d::v_add(
            mesh.vertices[1],
            op_core::math3d::v_scale(normals[1], offset_liner),
        );
        let clearance_scalars =
            compute_vertex_scalars(&shifted, &state, 0.0, HeatmapMode::SocketLinerClearance)
                .unwrap();
        assert!(
            clearance_scalars[0] < 0.15,
            "expected tight contact near 0, got {}",
            clearance_scalars[0]
        );
        assert!(
            (clearance_scalars[1] - 0.333).abs() < 0.15,
            "expected nominal clearance ~0.333, got {}",
            clearance_scalars[1]
        );
        assert!(
            clearance_scalars[2] > 0.9,
            "expected inner-wall gap near 1.0, got {}",
            clearance_scalars[2]
        );
    }
}
