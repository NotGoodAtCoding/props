//! Dual-target `egui_wgpu` 3D viewport with orbit/pan/zoom camera, interactive Z-slice
//! clipping plane, exploded liner/socket toggle, and 4 WebGL2-safe clinical heatmaps.

pub mod camera;
pub mod pipeline;

use std::sync::Arc;

use eframe::egui_wgpu;
use eframe::wgpu;
use egui::{Color32, Pos2, Rect, Stroke, Vec2 as EguiVec2};
use nalgebra::Point3;
use op_core::{OpResult, ScalarField, TriMesh};
use op_lattice::ClinicalHeuristicField;
use op_rectify::SdfGrid;

use crate::state::ClinicianState;
use camera::OrbitCamera;
use pipeline::{
    MeshRenderData, MeshVertex, ViewportCallback, VIEWPORT_DEPTH_FORMAT,
};

pub use pipeline::{init_gpu_resources, VIEWPORT_DEPTH_BUFFER_BITS};

/// Four clinical scalar heatmaps supported by the WebGL2-compatible shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeatmapMode {
    HeuristicPressure,
    LatticeDensity,
    AirflowPorosity,
    SocketLinerClearance,
}

impl HeatmapMode {
    /// All 4 clinical heatmap modes in toolbar display order.
    pub const fn all() -> [Self; 4] {
        [
            Self::HeuristicPressure,
            Self::LatticeDensity,
            Self::AirflowPorosity,
            Self::SocketLinerClearance,
        ]
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::HeuristicPressure => "Contact / Heuristic Pressure",
            Self::LatticeDensity => "Lattice Density",
            Self::AirflowPorosity => "Airflow Porosity",
            Self::SocketLinerClearance => "Socket / Liner Clearance",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::HeuristicPressure => "Pressure",
            Self::LatticeDensity => "Density",
            Self::AirflowPorosity => "Porosity",
            Self::SocketLinerClearance => "Clearance",
        }
    }

    pub const fn index(self) -> u32 {
        match self {
            Self::HeuristicPressure => 0,
            Self::LatticeDensity => 1,
            Self::AirflowPorosity => 2,
            Self::SocketLinerClearance => 3,
        }
    }

    pub const fn legend_endpoints(self) -> (&'static str, &'static str) {
        match self {
            Self::HeuristicPressure => ("Low Relief", "High Bony Peak"),
            Self::LatticeDensity => ("Soft (0.18)", "Stiff (0.55)"),
            Self::AirflowPorosity => ("Dense", "Open Breathable"),
            Self::SocketLinerClearance => ("Tight (0 mm)", "Open (>1.2 mm)"),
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
        }
    }
}

const LARGE_MESH_GRID_THRESHOLD: usize = 20_000;
const SCALAR_GRID_PITCH_MM: f64 = 3.0;
const CLEARANCE_GRID_PITCH_MM: f64 = 2.0;

#[derive(Debug, Clone, PartialEq, Eq)]
struct PartFingerprint {
    tag: u8,
    verts: usize,
    faces: usize,
    sample_hash: u64,
}

impl PartFingerprint {
    fn empty() -> Self {
        Self {
            tag: 0,
            verts: 0,
            faces: 0,
            sample_hash: 0,
        }
    }

    fn from_mesh(tag: u8, mesh: Option<&TriMesh>) -> Self {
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
struct ScalarSyncKey {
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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ClearanceGridKey {
    limb_sdf_ptr: usize,
    limb_mesh_hash: u64,
    liner_thickness_bits: u64,
    total_offset_bits: u64,
}

/// Lightweight 3D trilinear scalar lookup table (WASM-safe, no exterior distance extrapolation).
#[derive(Debug, Clone)]
struct ScalarGrid3D {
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
        let lo = Point3::new(min.x.min(max.x) - 1.0, min.y.min(max.y) - 1.0, min.z.min(max.z) - 1.0);
        let hi = Point3::new(min.x.max(max.x) + 1.0, min.y.max(max.y) + 1.0, min.z.max(max.z) + 1.0);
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
    fn eval(&self, p: Point3<f64>) -> f32 {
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

fn landmarks_hash(landmarks: &std::collections::BTreeMap<String, op_core::Vec3>) -> u64 {
    let mut h = (landmarks.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for (k, v) in landmarks {
        for b in k.as_bytes() {
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (*b as u64);
        }
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB) ^ v.x.to_bits();
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB) ^ v.y.to_bits();
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB) ^ v.z.to_bits();
    }
    h
}

fn mesh_sample_hash(mesh: &TriMesh) -> u64 {
    let mut h = (mesh.vertices.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (mesh.faces.len() as u64).rotate_left(17);
    let n = mesh.vertices.len();
    for idx in [0, n / 2, n.saturating_sub(1)] {
        if let Some(v) = mesh.vertices.get(idx) {
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ v.x.to_bits();
            h = h.wrapping_mul(0x94D0_49BB_1331_11EB) ^ v.y.to_bits();
            h = h.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ v.z.to_bits();
        }
    }
    h
}

fn select_primary_mesh(state: &ClinicianState) -> (u8, Option<&TriMesh>) {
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

fn compute_scalar_sync_key(state: &ClinicianState, mode: HeatmapMode) -> ScalarSyncKey {
    #[cfg(not(target_arch = "wasm32"))]
    let has_fea_plan = state.fea_plan.is_some();
    #[cfg(target_arch = "wasm32")]
    let has_fea_plan = false;

    let (coupled_sdf_ptr, coupled_mesh_hash) = state
        .coupled_sdfs
        .as_ref()
        .map(|c| (Arc::as_ptr(&c.limb_sdf) as usize, mesh_sample_hash(c.limb_sdf.mesh())))
        .unwrap_or((0, 0));

    let uses_heuristic = mode != HeatmapMode::SocketLinerClearance && !has_fea_plan;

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
    }
}

fn build_clearance_grid(coupled: &op_rectify::CoupledSdfs) -> OpResult<Arc<SdfGrid>> {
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

fn build_scalar_grid_for_bounds(
    bmin: Point3<f64>,
    bmax: Point3<f64>,
    state: &ClinicianState,
    mode: HeatmapMode,
) -> OpResult<Option<ScalarGrid3D>> {
    match mode {
        HeatmapMode::HeuristicPressure
        | HeatmapMode::LatticeDensity
        | HeatmapMode::AirflowPorosity => {
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(ref plan) = state.fea_plan {
                let min_d = plan.config.min_relative_density;
                let span_d = (plan.config.max_relative_density - min_d).max(1e-6);
                let p_norm_ref = plan.baseline_peak_pressure_mpa.max(1e-6);
                let p_field = plan.pressure_field();
                let d_field = plan.density_field();
                let grid = ScalarGrid3D::sample(bmin, bmax, SCALAR_GRID_PITCH_MM, |p| match mode {
                    HeatmapMode::HeuristicPressure => (p_field.eval(p) / p_norm_ref).clamp(0.0, 1.0),
                    HeatmapMode::LatticeDensity => ((d_field.eval(p) - min_d) / span_d).clamp(0.0, 1.0),
                    HeatmapMode::AirflowPorosity => {
                        let norm_d = ((d_field.eval(p) - min_d) / span_d).clamp(0.0, 1.0);
                        1.0 - norm_d
                    }
                    HeatmapMode::SocketLinerClearance => unreachable!(),
                });
                return Ok(Some(grid));
            }

            let (landmarks, _) = state.resolve_clinical_landmarks()?;
            let cfg = state.params.to_heuristic_config()?;
            let heuristic = ClinicalHeuristicField::new(landmarks, cfg.clone())?;
            let min_d = cfg.min_relative_density;
            let span_d = (cfg.max_relative_density - cfg.min_relative_density).max(1e-6);
            let grid = ScalarGrid3D::sample(bmin, bmax, SCALAR_GRID_PITCH_MM, |p| match mode {
                HeatmapMode::HeuristicPressure => heuristic.eval_pressure(p).clamp(0.0, 1.0),
                HeatmapMode::LatticeDensity => {
                    ((heuristic.eval_density(p) - min_d) / span_d).clamp(0.0, 1.0)
                }
                HeatmapMode::AirflowPorosity => {
                    let norm_d = ((heuristic.eval_density(p) - min_d) / span_d).clamp(0.0, 1.0);
                    1.0 - norm_d
                }
                HeatmapMode::SocketLinerClearance => unreachable!(),
            });
            Ok(Some(grid))
        }
        HeatmapMode::SocketLinerClearance => Ok(None),
    }
}

fn compute_vertex_scalars_with_caches(
    mesh: &TriMesh,
    state: &ClinicianState,
    part_id: f32,
    mode: HeatmapMode,
    scalar_grid: Option<&ScalarGrid3D>,
    clearance_grid: Option<&SdfGrid>,
) -> OpResult<Vec<f32>> {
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

    if mesh.vertices.len() > LARGE_MESH_GRID_THRESHOLD {
        match mode {
            HeatmapMode::HeuristicPressure
            | HeatmapMode::LatticeDensity
            | HeatmapMode::AirflowPorosity => {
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
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(ref plan) = state.fea_plan {
                let min_d = plan.config.min_relative_density;
                let span_d = (plan.config.max_relative_density - min_d).max(1e-6);
                let p_norm_ref = plan.baseline_peak_pressure_mpa.max(1e-6);
                let p_field = plan.pressure_field();
                let d_field = plan.density_field();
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
                                let d = d_field.eval(p);
                                ((d - min_d) / span_d).clamp(0.0, 1.0) as f32
                            }
                            HeatmapMode::AirflowPorosity => {
                                let d = d_field.eval(p);
                                let norm_d = ((d - min_d) / span_d).clamp(0.0, 1.0);
                                (1.0 - norm_d) as f32
                            }
                            HeatmapMode::SocketLinerClearance => unreachable!(),
                        }
                    })
                    .collect();
                return Ok(scalars);
            }

            let (landmarks, _) = state.resolve_clinical_landmarks()?;
            let cfg = state.params.to_heuristic_config()?;
            let heuristic = ClinicalHeuristicField::new(landmarks, cfg.clone())?;
            let min_d = cfg.min_relative_density;
            let span_d = (cfg.max_relative_density - cfg.min_relative_density).max(1e-6);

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
                            let d = heuristic.eval_density(p);
                            ((d - min_d) / span_d).clamp(0.0, 1.0) as f32
                        }
                        HeatmapMode::AirflowPorosity => {
                            let d = heuristic.eval_density(p);
                            let norm_d = ((d - min_d) / span_d).clamp(0.0, 1.0);
                            (1.0 - norm_d) as f32
                        }
                        HeatmapMode::SocketLinerClearance => unreachable!(),
                    }
                })
                .collect();
            Ok(scalars)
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

fn build_mesh_render_data_with_scalars(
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

fn update_render_data_scalars(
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

/// Stateful 3D viewport controller owning camera, Z-clip plane, heatmap mode, exploded toggle, and GPU cache.
pub struct ViewportState {
    pub camera: OrbitCamera,
    pub heatmap_mode: HeatmapMode,
    pub heatmap_enabled: bool,
    pub z_clip_enabled: bool,
    pub z_clip_mm: f32,
    pub z_bounds_mm: [f32; 2],
    pub exploded_view: bool,
    pub show_primary: bool,
    pub show_socket: bool,
    pub show_landmarks: bool,
    target_format: Option<wgpu::TextureFormat>,
    primary_data: Option<Arc<MeshRenderData>>,
    socket_data: Option<Arc<MeshRenderData>>,
    next_geom_revision: u64,
    next_revision: u64,
    last_primary_fp: Option<PartFingerprint>,
    last_socket_fp: Option<PartFingerprint>,
    last_scalar_key: Option<ScalarSyncKey>,
    clearance_grid: Option<(ClearanceGridKey, Arc<SdfGrid>)>,
    last_build_error: Option<String>,
}

impl Default for ViewportState {
    fn default() -> Self {
        Self::new()
    }
}

impl ViewportState {
    pub fn new() -> Self {
        Self {
            camera: OrbitCamera::default(),
            heatmap_mode: HeatmapMode::HeuristicPressure,
            heatmap_enabled: true,
            z_clip_enabled: false,
            z_clip_mm: 200.0,
            z_bounds_mm: [0.0, 200.0],
            exploded_view: false,
            show_primary: true,
            show_socket: true,
            show_landmarks: true,
            target_format: None,
            primary_data: None,
            socket_data: None,
            next_geom_revision: 1,
            next_revision: 1,
            last_primary_fp: None,
            last_socket_fp: None,
            last_scalar_key: None,
            clearance_grid: None,
            last_build_error: None,
        }
    }

    /// Binds `egui_wgpu` render resources during application startup when a GPU backend is active.
    pub fn init_wgpu(&mut self, cc: &eframe::CreationContext<'_>) {
        if let Some(ref wgpu_rs) = cc.wgpu_render_state {
            self.target_format = Some(wgpu_rs.target_format);
            init_gpu_resources(wgpu_rs);
        }
    }

    /// Returns `true` when `eframe` provided an active `wgpu::Device` / `RenderState`.
    pub fn has_wgpu(&self) -> bool {
        self.target_format.is_some()
    }

    fn current_combined_bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        let mut bmin: Option<[f32; 3]> = None;
        let mut bmax: Option<[f32; 3]> = None;
        let (p_off, s_off) = self.part_offsets();

        let mut accum = |data: &MeshRenderData, off: [f32; 3]| {
            let mn = [
                data.bounds_min[0] + off[0],
                data.bounds_min[1] + off[1],
                data.bounds_min[2] + off[2],
            ];
            let mx = [
                data.bounds_max[0] + off[0],
                data.bounds_max[1] + off[1],
                data.bounds_max[2] + off[2],
            ];
            bmin = Some(match bmin {
                Some(cur) => [cur[0].min(mn[0]), cur[1].min(mn[1]), cur[2].min(mn[2])],
                None => mn,
            });
            bmax = Some(match bmax {
                Some(cur) => [cur[0].max(mx[0]), cur[1].max(mx[1]), cur[2].max(mx[2])],
                None => mx,
            });
        };

        if self.show_primary {
            if let Some(ref p) = self.primary_data {
                accum(p, p_off);
            }
        }
        if self.show_socket {
            if let Some(ref s) = self.socket_data {
                accum(s, s_off);
            }
        }
        bmin.zip(bmax)
    }

    fn part_offsets(&self) -> ([f32; 3], [f32; 3]) {
        if !self.exploded_view || self.primary_data.is_none() || self.socket_data.is_none() {
            return ([0.0; 3], [0.0; 3]);
        }
        let primary_w = self
            .primary_data
            .as_ref()
            .map(|d| (d.bounds_max[0] - d.bounds_min[0]).max(40.0))
            .unwrap_or(80.0);
        let socket_w = self
            .socket_data
            .as_ref()
            .map(|d| (d.bounds_max[0] - d.bounds_min[0]).max(40.0))
            .unwrap_or(80.0);
        let half_shift = 0.5 * (0.5 * primary_w + 0.5 * socket_w + 28.0);
        ([-half_shift, 0.0, 0.0], [half_shift, 0.0, 0.0])
    }

    fn ensure_clearance_grid(&mut self, state: &ClinicianState) -> OpResult<Option<Arc<SdfGrid>>> {
        let Some(ref coupled) = state.coupled_sdfs else {
            self.clearance_grid = None;
            return Ok(None);
        };
        let key = ClearanceGridKey {
            limb_sdf_ptr: Arc::as_ptr(&coupled.limb_sdf) as usize,
            limb_mesh_hash: mesh_sample_hash(coupled.limb_sdf.mesh()),
            liner_thickness_bits: coupled.liner_thickness_mm.to_bits(),
            total_offset_bits: coupled.total_offset_mm.to_bits(),
        };
        if let Some((cached_key, ref grid)) = self.clearance_grid {
            if cached_key == key {
                return Ok(Some(Arc::clone(grid)));
            }
        }
        let grid = build_clearance_grid(coupled)?;
        self.clearance_grid = Some((key, Arc::clone(&grid)));
        Ok(Some(grid))
    }

    /// Rebuilds GPU-ready mesh buffers only when geometry, heatmap mode, or scalar inputs change.
    ///
    /// Geometry (`validate`, `vertex_normals`, `indices`) is rebuilt only for parts whose mesh
    /// fingerprint changed; pure heatmap/scalar updates reuse existing geometry and `Arc<Vec<u32>>`.
    pub fn sync_from_state(&mut self, state: &ClinicianState) {
        let (primary_tag, primary_mesh) = select_primary_mesh(state);
        let primary_fp = PartFingerprint::from_mesh(primary_tag, primary_mesh);
        let socket_fp = PartFingerprint::from_mesh(1, state.socket_mesh.as_ref());
        let scalar_key = compute_scalar_sync_key(state, self.heatmap_mode);

        let primary_geom_changed = self.last_primary_fp.as_ref() != Some(&primary_fp);
        let socket_geom_changed = self.last_socket_fp.as_ref() != Some(&socket_fp);
        let scalars_changed = self.last_scalar_key.as_ref() != Some(&scalar_key);

        if !primary_geom_changed && !socket_geom_changed && !scalars_changed {
            return;
        }

        self.last_build_error = None;

        let need_primary = primary_mesh.is_some() && (primary_geom_changed || scalars_changed);
        let need_socket = state.socket_mesh.is_some() && (socket_geom_changed || scalars_changed);

        let any_large = (need_primary
            && primary_mesh.is_some_and(|m| m.vertices.len() > LARGE_MESH_GRID_THRESHOLD))
            || (need_socket
                && state
                    .socket_mesh
                    .as_ref()
                    .is_some_and(|m| m.vertices.len() > LARGE_MESH_GRID_THRESHOLD));

        let clearance_grid = if self.heatmap_mode == HeatmapMode::SocketLinerClearance && any_large {
            match self.ensure_clearance_grid(state) {
                Ok(g) => g,
                Err(err) => {
                    self.last_build_error = Some(err.to_string());
                    None
                }
            }
        } else {
            None
        };

        let shared_scalar_grid =
            if self.heatmap_mode != HeatmapMode::SocketLinerClearance && any_large {
                let mut bmin: Option<Point3<f64>> = None;
                let mut bmax: Option<Point3<f64>> = None;
                for m in [primary_mesh, state.socket_mesh.as_ref()].into_iter().flatten() {
                    if let Ok((lo, hi)) = m.bounds_points() {
                        bmin = Some(match bmin {
                            Some(cur) => Point3::new(cur.x.min(lo.x), cur.y.min(lo.y), cur.z.min(lo.z)),
                            None => lo,
                        });
                        bmax = Some(match bmax {
                            Some(cur) => Point3::new(cur.x.max(hi.x), cur.y.max(hi.y), cur.z.max(hi.z)),
                            None => hi,
                        });
                    }
                }
                match bmin.zip(bmax) {
                    Some((lo, hi)) => match build_scalar_grid_for_bounds(lo, hi, state, self.heatmap_mode) {
                        Ok(g) => g,
                        Err(err) => {
                            self.last_build_error = Some(err.to_string());
                            None
                        }
                    },
                    None => None,
                }
            } else {
                None
            };

        if primary_mesh.is_none() {
            self.primary_data = None;
        } else if need_primary {
            let mesh = primary_mesh.expect("checked is_some");
            match compute_vertex_scalars_with_caches(
                mesh,
                state,
                0.0,
                self.heatmap_mode,
                shared_scalar_grid.as_ref(),
                clearance_grid.as_deref(),
            ) {
                Ok(scalars) => {
                    let rev = self.next_revision;
                    self.next_revision += 1;
                    if !primary_geom_changed {
                        if let Some(ref existing) = self.primary_data {
                            self.primary_data =
                                Some(Arc::new(update_render_data_scalars(existing, &scalars, rev)));
                        } else {
                            let grev = self.next_geom_revision;
                            self.next_geom_revision += 1;
                            match build_mesh_render_data_with_scalars(mesh, 0.0, &scalars, grev, rev) {
                                Ok(data) => self.primary_data = Some(Arc::new(data)),
                                Err(err) => {
                                    self.last_build_error = Some(err.to_string());
                                    self.primary_data = None;
                                }
                            }
                        }
                    } else {
                        let grev = self.next_geom_revision;
                        self.next_geom_revision += 1;
                        match build_mesh_render_data_with_scalars(mesh, 0.0, &scalars, grev, rev) {
                            Ok(data) => self.primary_data = Some(Arc::new(data)),
                            Err(err) => {
                                self.last_build_error = Some(err.to_string());
                                self.primary_data = None;
                            }
                        }
                    }
                }
                Err(err) => {
                    self.last_build_error = Some(err.to_string());
                    self.primary_data = None;
                }
            }
        }

        if state.socket_mesh.is_none() {
            self.socket_data = None;
        } else if need_socket {
            let mesh = state.socket_mesh.as_ref().expect("checked is_some");
            match compute_vertex_scalars_with_caches(
                mesh,
                state,
                1.0,
                self.heatmap_mode,
                shared_scalar_grid.as_ref(),
                clearance_grid.as_deref(),
            ) {
                Ok(scalars) => {
                    let rev = self.next_revision;
                    self.next_revision += 1;
                    if !socket_geom_changed {
                        if let Some(ref existing) = self.socket_data {
                            self.socket_data =
                                Some(Arc::new(update_render_data_scalars(existing, &scalars, rev)));
                        } else {
                            let grev = self.next_geom_revision;
                            self.next_geom_revision += 1;
                            match build_mesh_render_data_with_scalars(mesh, 1.0, &scalars, grev, rev) {
                                Ok(data) => self.socket_data = Some(Arc::new(data)),
                                Err(err) => {
                                    self.last_build_error = Some(err.to_string());
                                    self.socket_data = None;
                                }
                            }
                        }
                    } else {
                        let grev = self.next_geom_revision;
                        self.next_geom_revision += 1;
                        match build_mesh_render_data_with_scalars(mesh, 1.0, &scalars, grev, rev) {
                            Ok(data) => self.socket_data = Some(Arc::new(data)),
                            Err(err) => {
                                self.last_build_error = Some(err.to_string());
                                self.socket_data = None;
                            }
                        }
                    }
                }
                Err(err) => {
                    self.last_build_error = Some(err.to_string());
                    self.socket_data = None;
                }
            }
        }

        let any_geom_changed = primary_geom_changed || socket_geom_changed;
        if let Some((bmin, bmax)) = self.current_combined_bounds() {
            self.z_bounds_mm = [bmin[2] - 1.0, bmax[2] + 1.0];
            if any_geom_changed {
                self.z_clip_mm = self.z_bounds_mm[1];
                self.camera.fit_to_bounds(bmin, bmax);
            } else {
                self.z_clip_mm = self.z_clip_mm.clamp(self.z_bounds_mm[0], self.z_bounds_mm[1]);
            }
        }

        self.last_primary_fp = Some(primary_fp);
        self.last_socket_fp = Some(socket_fp);
        self.last_scalar_key = Some(scalar_key);
    }

    /// Renders the 3D viewport toolbar, GPU/fallback canvas, colorbar legend, and landmarks.
    pub fn show(&mut self, ui: &mut egui::Ui, state: &ClinicianState) {
        self.sync_from_state(state);
        let prev_mode = self.heatmap_mode;
        self.draw_toolbar(ui, state);
        if self.heatmap_mode != prev_mode {
            self.sync_from_state(state);
        }
        ui.separator();
        self.draw_canvas(ui, state);
    }

    fn draw_toolbar(&mut self, ui: &mut egui::Ui, state: &ClinicianState) {
        ui.horizontal_wrapped(|ui| {
            let mut repaint_needed = false;
            if ui.checkbox(&mut self.heatmap_enabled, "Heatmap").changed() {
                repaint_needed = true;
            }
            ui.add_enabled_ui(self.heatmap_enabled, |ui| {
                for mode in HeatmapMode::all() {
                    if ui
                        .selectable_value(&mut self.heatmap_mode, mode, mode.short_label())
                        .on_hover_text(mode.label())
                        .changed()
                    {
                        repaint_needed = true;
                    }
                }
            });

            ui.separator();
            if ui.checkbox(&mut self.z_clip_enabled, "Z-Slice Clip").changed() {
                repaint_needed = true;
            }
            if self.z_clip_enabled {
                let z_lo = self.z_bounds_mm[0];
                let z_hi = self.z_bounds_mm[1].max(z_lo + 1.0);
                if ui
                    .add(
                        egui::Slider::new(&mut self.z_clip_mm, z_lo..=z_hi)
                            .suffix(" mm")
                            .max_decimals(1),
                    )
                    .changed()
                {
                    repaint_needed = true;
                }
            }

            if state.socket_mesh.is_some() {
                ui.separator();
                let prev_exploded = self.exploded_view;
                if ui
                    .toggle_value(&mut self.exploded_view, "Exploded / Side-by-Side")
                    .changed()
                    || self.exploded_view != prev_exploded
                {
                    if let Some((bmin, bmax)) = self.current_combined_bounds() {
                        self.camera.fit_to_bounds(bmin, bmax);
                    }
                    repaint_needed = true;
                }
                if ui.checkbox(&mut self.show_primary, "Liner").changed() {
                    repaint_needed = true;
                }
                if ui.checkbox(&mut self.show_socket, "Socket").changed() {
                    repaint_needed = true;
                }
            }

            ui.separator();
            if ui.checkbox(&mut self.show_landmarks, "Landmarks").changed() {
                repaint_needed = true;
            }
            if ui.button("Fit View").clicked() {
                self.camera.reset_angles();
                if let Some((bmin, bmax)) = self.current_combined_bounds() {
                    self.camera.fit_to_bounds(bmin, bmax);
                }
                repaint_needed = true;
            }
            if repaint_needed {
                ui.ctx().request_repaint();
            }
        });
    }

    fn draw_canvas(&mut self, ui: &mut egui::Ui, state: &ClinicianState) {
        let avail = ui.available_size();
        let (rect, response) = ui.allocate_exact_size(
            EguiVec2::new(avail.x.max(200.0), avail.y.max(200.0)),
            egui::Sense::click_and_drag(),
        );

        let bounds = self.current_combined_bounds();
        if self.camera.handle_egui_input(ui, &response, bounds) {
            ui.ctx().request_repaint();
        }

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 6.0, Color32::from_rgb(16, 20, 28));

        if let Some(ref err) = self.last_build_error {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                format!("Viewport geometry error: {err}"),
                egui::FontId::proportional(14.0),
                Color32::LIGHT_RED,
            );
            return;
        }

        let (p_off, s_off) = self.part_offsets();
        let primary_slot = if self.show_primary {
            self.primary_data.as_ref().map(|d| (Arc::clone(d), p_off))
        } else {
            None
        };
        let socket_slot = if self.show_socket {
            self.socket_data.as_ref().map(|d| (Arc::clone(d), s_off))
        } else {
            None
        };

        if primary_slot.is_none() && socket_slot.is_none() {
            let msg = if self.primary_data.is_some() || self.socket_data.is_some() {
                "Liner and Socket views are hidden.\nRe-enable Liner or Socket in the viewport toolbar."
            } else {
                "No scan loaded.\nUse Step 1 (Import & Align) to load TT / TF / AFO or upload STL."
            };
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                msg,
                egui::FontId::proportional(16.0),
                Color32::GRAY,
            );
            return;
        }

        if let Some(target_format) = self.target_format {
            let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);
            let eye = self.camera.eye_position();
            let cb = ViewportCallback {
                target_format,
                depth_format: VIEWPORT_DEPTH_FORMAT,
                view_proj: self.camera.view_proj_matrix(aspect),
                camera_eye: [eye.x, eye.y, eye.z],
                z_clip_mm: self.z_clip_mm,
                z_clip_enabled: self.z_clip_enabled,
                heatmap_mode: self.heatmap_mode.index(),
                heatmap_enabled: self.heatmap_enabled,
                primary: primary_slot,
                socket: socket_slot,
            };
            painter.add(egui_wgpu::Callback::new_paint_callback(rect, cb));
        } else {
            // Headless / test fallback when no GPU device is bound.
            self.draw_headless_wireframe(&painter, rect, state, p_off, s_off);
        }

        if self.show_landmarks {
            self.draw_landmark_overlay(&painter, rect, state, p_off);
        }
        self.draw_hud_overlay(&painter, rect, state);
    }

    fn draw_headless_wireframe(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        state: &ClinicianState,
        p_off: [f32; 3],
        s_off: [f32; 3],
    ) {
        let draw_mesh = |mesh: &TriMesh, off: [f32; 3], color: Color32| {
            let stride = (mesh.faces.len() / 2200).max(1);
            let stroke = Stroke::new(1.0, color);
            for &[a, b, c] in mesh.faces.iter().step_by(stride) {
                let va = mesh.vertices[a];
                let vb = mesh.vertices[b];
                let vc = mesh.vertices[c];
                if self.z_clip_enabled
                    && (va.z as f32 > self.z_clip_mm
                        || vb.z as f32 > self.z_clip_mm
                        || vc.z as f32 > self.z_clip_mm)
                {
                    continue;
                }
                if let (Some(p0), Some(p1), Some(p2)) = (
                    self.camera
                        .project_to_rect([va.x as f32 + off[0], va.y as f32 + off[1], va.z as f32 + off[2]], rect),
                    self.camera
                        .project_to_rect([vb.x as f32 + off[0], vb.y as f32 + off[1], vb.z as f32 + off[2]], rect),
                    self.camera
                        .project_to_rect([vc.x as f32 + off[0], vc.y as f32 + off[1], vc.z as f32 + off[2]], rect),
                ) {
                    painter.line_segment([p0, p1], stroke);
                    painter.line_segment([p1, p2], stroke);
                }
            }
        };

        if self.show_socket {
            if let Some(ref sock) = state.socket_mesh {
                draw_mesh(sock, s_off, Color32::from_rgba_unmultiplied(120, 175, 255, 85));
            }
        }
        if self.show_primary {
            if let Some(mesh) = select_primary_mesh(state).1 {
                draw_mesh(mesh, p_off, Color32::from_rgba_unmultiplied(80, 220, 165, 110));
            }
        }
    }

    fn draw_landmark_overlay(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        state: &ClinicianState,
        primary_offset: [f32; 3],
    ) {
        for (name, v) in &state.landmarks {
            let z = v.z as f32;
            if self.z_clip_enabled && z > self.z_clip_mm {
                continue;
            }
            let world = [
                v.x as f32 + primary_offset[0],
                v.y as f32 + primary_offset[1],
                z + primary_offset[2],
            ];
            if let Some(pos) = self.camera.project_to_rect(world, rect) {
                painter.circle_filled(pos, 4.0, Color32::from_rgb(255, 224, 72));
                painter.circle_stroke(pos, 4.5, Stroke::new(1.0, Color32::BLACK));
                painter.text(
                    pos + EguiVec2::new(7.0, -4.0),
                    egui::Align2::LEFT_CENTER,
                    name,
                    egui::FontId::monospace(11.0),
                    Color32::from_rgb(255, 232, 128),
                );
            }
        }
    }

    fn draw_hud_overlay(&self, painter: &egui::Painter, rect: Rect, state: &ClinicianState) {
        // Bottom-left interaction hint & active view label.
        let mode_badge = if state.socket_mesh.is_some() {
            if self.exploded_view {
                "Exploded: TPU Liner (Left) | Rigid Socket (Right)"
            } else {
                "Coupled View: TPU Liner + Rigid Outer Socket"
            }
        } else {
            match select_primary_mesh(state).0 {
                3 => "TPU Liner Preview",
                2 => "Rectified Residual Limb",
                1 => "Canonical Limb Scan",
                _ => "Empty",
            }
        };
        painter.text(
            rect.left_top() + EguiVec2::new(10.0, 10.0),
            egui::Align2::LEFT_TOP,
            mode_badge,
            egui::FontId::proportional(12.0),
            Color32::from_gray(225),
        );

        painter.text(
            rect.left_bottom() + EguiVec2::new(10.0, -10.0),
            egui::Align2::LEFT_BOTTOM,
            "LMB: Orbit | RMB / Shift+Drag: Pan | Scroll: Zoom | Double-Click: Reset",
            egui::FontId::proportional(11.0),
            Color32::from_gray(170),
        );

        // Top-right compact colorbar legend.
        let legend_w = 180.0_f32;
        let legend_h = 54.0_f32;
        let legend_rect = Rect::from_min_size(
            Pos2::new(rect.right() - legend_w - 12.0, rect.top() + 10.0),
            EguiVec2::new(legend_w, legend_h),
        );
        painter.rect_filled(
            legend_rect,
            4.0,
            Color32::from_rgba_unmultiplied(12, 15, 22, 200),
        );
        painter.text(
            legend_rect.left_top() + EguiVec2::new(8.0, 6.0),
            egui::Align2::LEFT_TOP,
            self.heatmap_mode.label(),
            egui::FontId::proportional(11.0),
            Color32::WHITE,
        );

        let bar_rect = Rect::from_min_max(
            legend_rect.left_top() + EguiVec2::new(8.0, 23.0),
            legend_rect.right_top() + EguiVec2::new(-8.0, 33.0),
        );
        let stops = self.heatmap_mode.legend_stops();
        let seg_w = bar_rect.width() / 3.0;
        for i in 0..3 {
            let x0 = bar_rect.left() + i as f32 * seg_w;
            let x1 = x0 + seg_w;
            let mut mesh = egui::Mesh::default();
            mesh.colored_vertex(Pos2::new(x0, bar_rect.top()), stops[i]);
            mesh.colored_vertex(Pos2::new(x1, bar_rect.top()), stops[i + 1]);
            mesh.colored_vertex(Pos2::new(x1, bar_rect.bottom()), stops[i + 1]);
            mesh.colored_vertex(Pos2::new(x0, bar_rect.bottom()), stops[i]);
            mesh.add_triangle(0, 1, 2);
            mesh.add_triangle(0, 2, 3);
            painter.add(egui::Shape::mesh(mesh));
        }

        let (lo_lbl, hi_lbl) = self.heatmap_mode.legend_endpoints();
        painter.text(
            Pos2::new(bar_rect.left(), bar_rect.bottom() + 4.0),
            egui::Align2::LEFT_TOP,
            lo_lbl,
            egui::FontId::proportional(10.0),
            Color32::LIGHT_GRAY,
        );
        painter.text(
            Pos2::new(bar_rect.right(), bar_rect.bottom() + 4.0),
            egui::Align2::RIGHT_TOP,
            hi_lbl,
            egui::FontId::proportional(10.0),
            Color32::LIGHT_GRAY,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{DeviceKind, LinerSkinOption};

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
            if mode != HeatmapMode::SocketLinerClearance {
                assert!(
                    max_s > min_s + 0.05,
                    "expected spatial variation for {mode:?}, got [{min_s}, {max_s}]"
                );
            }
        }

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
        assert!(clearance_scalars[0] < 0.15, "expected tight contact near 0, got {}", clearance_scalars[0]);
        assert!(
            (clearance_scalars[1] - 0.333).abs() < 0.15,
            "expected nominal clearance ~0.333, got {}",
            clearance_scalars[1]
        );
        assert!(clearance_scalars[2] > 0.9, "expected inner-wall gap near 1.0, got {}", clearance_scalars[2]);
    }

    #[test]
    fn viewport_sync_caches_unchanged_state_and_explodes_dual_parts() {
        let mut state = ClinicianState::new();
        state.load_sample(DeviceKind::Transtibial).unwrap();
        let mut vp = ViewportState::new();
        vp.sync_from_state(&state);
        let first_rev = vp.primary_data.as_ref().unwrap().revision;

        // Calling sync again without changes must reuse the cached revision.
        vp.sync_from_state(&state);
        assert_eq!(vp.primary_data.as_ref().unwrap().revision, first_rev);

        // Changing heatmap mode triggers a rebuild.
        vp.heatmap_mode = HeatmapMode::LatticeDensity;
        vp.sync_from_state(&state);
        assert!(vp.primary_data.as_ref().unwrap().revision > first_rev);

        // Exploded mode shifts liner (-X) and socket (+X) cleanly apart.
        let canonical = state.canonical_mesh.clone().unwrap();
        state.liner_mesh = Some(canonical.clone());
        state.socket_mesh = Some(canonical);
        vp.exploded_view = true;
        vp.sync_from_state(&state);
        let (p_off, s_off) = vp.part_offsets();
        assert!(p_off[0] < -20.0);
        assert!(s_off[0] > 20.0);
        assert!((p_off[0] + s_off[0]).abs() < 1e-4);
    }

    #[test]
    fn toggling_liner_and_socket_visibility_never_rebuilds_geometry_or_loses_data() {
        let mut state = ClinicianState::new();
        state.load_sample(DeviceKind::Transtibial).unwrap();
        state.apply_rectification().unwrap();
        let rect = state.rectification.as_ref().unwrap().rectified_mesh.clone();
        state.liner_mesh = Some(rect.clone());
        state.socket_mesh = Some(rect);

        let mut vp = ViewportState::new();
        vp.sync_from_state(&state);
        let p0 = Arc::clone(vp.primary_data.as_ref().unwrap());
        let s0 = Arc::clone(vp.socket_data.as_ref().unwrap());

        // Toggling Liner / Socket / Exploded view must keep cached GPU render data intact.
        vp.show_primary = false;
        vp.sync_from_state(&state);
        vp.show_socket = false;
        vp.sync_from_state(&state);
        vp.show_primary = true;
        vp.show_socket = true;
        vp.exploded_view = true;
        vp.sync_from_state(&state);

        let p1 = vp.primary_data.as_ref().unwrap();
        let s1 = vp.socket_data.as_ref().unwrap();
        assert!(Arc::ptr_eq(&p0, p1));
        assert!(Arc::ptr_eq(&s0, s1));
        assert!(vp.current_combined_bounds().is_some());
    }

    #[test]
    fn switching_heatmap_modes_reuses_geometry_and_large_mesh_grid_matches_exact() {
        let mut state = ClinicianState::new();
        state.load_sample(DeviceKind::Transtibial).unwrap();
        state.apply_rectification().unwrap();
        let rect = state.rectification.as_ref().unwrap().rectified_mesh.clone();
        state.liner_mesh = Some(rect.clone());
        state.socket_mesh = Some(rect.clone());

        let mut vp = ViewportState::new();
        vp.sync_from_state(&state);
        let initial = Arc::clone(vp.primary_data.as_ref().unwrap());
        let initial_geom_rev = initial.geom_revision;

        // Changing skin_mode or nozzle_mm must NOT trigger scalar/geometry rebuilds.
        state.params.liner_skin_mode = LinerSkinOption::WashableOpenCell;
        state.params.nozzle_mm = 0.6;
        vp.sync_from_state(&state);
        assert!(Arc::ptr_eq(&initial, vp.primary_data.as_ref().unwrap()));

        // Switching across all 4 heatmap modes must reuse geom_revision & indices Arc.
        for mode in HeatmapMode::all() {
            vp.heatmap_mode = mode;
            vp.sync_from_state(&state);
            let cur = vp.primary_data.as_ref().unwrap();
            assert_eq!(cur.geom_revision, initial_geom_rev);
            assert!(Arc::ptr_eq(&initial.indices, &cur.indices));
        }

        // Verify ScalarGrid3D and SdfGrid fast paths on > 20k-vertex mesh match exact values.
        let mut dense_verts = Vec::with_capacity(24_000);
        while dense_verts.len() < 24_000 {
            dense_verts.extend_from_slice(&rect.vertices);
        }
        dense_verts.truncate(24_000);
        let dense_mesh = TriMesh::try_new(dense_verts, rect.faces.clone()).unwrap();

        let (bmin, bmax) = dense_mesh.bounds_points().unwrap();
        let p_grid =
            build_scalar_grid_for_bounds(bmin, bmax, &state, HeatmapMode::HeuristicPressure)
                .unwrap()
                .unwrap();
        let c_grid = build_clearance_grid(state.coupled_sdfs.as_ref().unwrap()).unwrap();
        let coupled = state.coupled_sdfs.as_ref().unwrap();

        let exact_p = compute_vertex_scalars(&rect, &state, 0.0, HeatmapMode::HeuristicPressure).unwrap();
        let exact_c = compute_vertex_scalars(&rect, &state, 0.0, HeatmapMode::SocketLinerClearance).unwrap();
        let norm_scale = 3.0 * coupled.interface.nominal_radial_clearance_mm.max(0.1);

        let mut max_p_err = 0.0_f32;
        let mut max_c_err = 0.0_f32;
        for (i, v) in rect.vertices.iter().enumerate().step_by(7) {
            let pt = Point3::new(v.x, v.y, v.z);
            max_p_err = max_p_err.max((p_grid.eval(pt) - exact_p[i]).abs());
            let d_limb = c_grid.eval(pt);
            let c_approx = (-(d_limb - coupled.total_offset_mm) / norm_scale).clamp(0.0, 1.0) as f32;
            max_c_err = max_c_err.max((c_approx - exact_c[i]).abs());
        }
        assert!(max_p_err < 0.05, "pressure grid error too high: {max_p_err}");
        assert!(max_c_err < 0.08, "clearance grid error too high: {max_c_err}");
    }
}
