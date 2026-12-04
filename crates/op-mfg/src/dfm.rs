//! FFF Design-for-Manufacturing (DFM) gatekeeper for O&P modular liners and rigid sockets.
//!
//! Validates:
//! 1. Watertight 2-manifoldness (zero boundary, non-manifold, or degenerate edges; positive volume).
//! 2. Single connected solid component (zero floating islands).
//! 3. FFF overhang angle fraction (`<= max_overhang_fraction` above `max_overhang_deg`, excluding bed contact).
//! 4. Minimum strut/wall thickness (`>= 2.0 * nozzle_mm`).
//! 5. Open drainage connectivity (zero blind trapped cavities in washable liners or walls).
//! 6. ISO 10328 rigid socket distal wall / pyramid mount minimum ligament thickness.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use op_core::{math3d, OpError, OpResult, TriMesh, Vec3};

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator, ParallelSliceMut,
};

use crate::bvh::TriBvh;

/// Target O&P part role determining DFM rule thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum PartRole {
    /// Compliant TPU lattice liner (strict open-drainage + thin-strut checks).
    Liner,
    /// Structural rigid outer socket (PETG / PA-CF; adds ISO 10328 distal wall / mount check).
    RigidSocket,
    /// Snap-in feathered volume shim (`1/2/3 mm` TPU pad; Z-layered feather `>= 3 * layer_height_mm`
    /// on bed-parallel faces and `>= 2 * nozzle_mm` on structural body / upright walls).
    VolumeShim,
    /// Generic FFF-printed O&P part.
    Generic,
}

const fn default_layer_height_mm() -> f64 {
    0.2
}

const fn default_bed_parallel_normal_z() -> f64 {
    0.5
}

/// Configuration for [`validate_fff_part`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct FffDfmConfig {
    /// Part role (`Liner`, `RigidSocket`, `VolumeShim`, or `Generic`).
    pub role: PartRole,
    /// Extruder nozzle diameter (`mm`, e.g. `0.4 mm`).
    pub nozzle_mm: f64,
    /// Minimum required wall/strut thickness (`mm`; must be `>= 2.0 * nozzle_mm`).
    pub min_wall_mm: f64,
    /// Maximum allowed surface-area fraction below `min_wall_mm` (`[0.0, 1.0]`).
    pub max_thin_area_fraction: f64,
    /// Maximum self-supporting overhang angle from vertical `+Z` (`deg`, e.g. `50.0 deg`).
    pub max_overhang_deg: f64,
    /// Maximum allowed non-bed surface-area fraction exceeding `max_overhang_deg` (`[0.0, 1.0]`).
    pub max_overhang_fraction: f64,
    /// Vertical tolerance above `z_min` (`mm`) for faces resting flat on the build plate.
    pub bed_contact_tol_mm: f64,
    /// Whether to run 3D void-connectivity open-drainage verification (`true` by default).
    pub check_open_drainage: bool,
    /// Voxel pitch (`mm`) for open-drainage flood-fill (<= `min_wall_mm` prevents diagonal tunneling).
    pub drainage_voxel_mm: f64,
    /// Optional minimum solid distal wall / pyramid-mount ligament thickness (`mm`, ISO 10328).
    pub min_distal_wall_mm: Option<f64>,
    /// Axial height above `z_min` (`mm`) defining the distal socket mount zone.
    pub distal_zone_height_mm: f64,
    /// FFF layer height (`mm`, default `0.2 mm`) used for Z-layered feather thickness checks.
    #[serde(default = "default_layer_height_mm")]
    pub layer_height_mm: f64,
    /// Optional Z-layered perimeter feather minimum thickness (`>= 3 * layer_height_mm`) allowed
    /// on bed-parallel faces (`|normal.z| >= bed_parallel_normal_z`) for [`PartRole::VolumeShim`].
    #[serde(default)]
    pub min_feather_edge_mm: Option<f64>,
    /// Minimum `|normal.z|` threshold classifying a face as bed-parallel (`(0.0, 1.0]`, default `0.5`).
    #[serde(default = "default_bed_parallel_normal_z")]
    pub bed_parallel_normal_z: f64,
}

impl Default for FffDfmConfig {
    fn default() -> Self {
        Self::for_generic(0.4)
    }
}

impl FffDfmConfig {
    /// Preset for a compliant TPU prosthetic liner (`min_wall >= 2 * nozzle_mm`, open drainage enabled).
    pub fn for_tpu_liner(nozzle_mm: f64) -> Self {
        Self {
            role: PartRole::Liner,
            ..Self::for_generic(nozzle_mm)
        }
    }

    /// Preset for a structural rigid outer socket (adds `3.5 mm` ISO 10328 distal wall/mount safeguard).
    pub fn for_rigid_socket(nozzle_mm: f64) -> Self {
        Self {
            role: PartRole::RigidSocket,
            drainage_voxel_mm: 1.0,
            min_distal_wall_mm: Some(3.5),
            distal_zone_height_mm: 28.0,
            ..Self::for_generic(nozzle_mm)
        }
    }

    /// Preset for a feathered snap-in TPU volume shim (`1/2/3 mm` kit).
    ///
    /// Allows explicit Z-layered perimeter feathering (`>= 3.0 * layer_height_mm`, e.g. `0.6 mm` at
    /// `0.2 mm` layer height) on bed-parallel faces (`|normal.z| >= 0.5`) while strictly enforcing
    /// `>= 2.0 * nozzle_mm` on structural body and upright walls.
    pub fn for_volume_shim(nozzle_mm: f64, layer_height_mm: f64) -> Self {
        Self {
            role: PartRole::VolumeShim,
            // Feathered 0.6 mm perimeter bevels + Marching Tetrahedra discretization account for
            // ~13-24% boundary chamfer hits on compact shims, whereas invalid sub-threshold walls
            // exceed ~90%.
            max_thin_area_fraction: 0.28,
            max_overhang_fraction: 0.55,
            drainage_voxel_mm: (2.0 * nozzle_mm).clamp(0.5, 0.8),
            layer_height_mm,
            min_feather_edge_mm: Some(3.0 * layer_height_mm),
            bed_parallel_normal_z: 0.5,
            ..Self::for_generic(nozzle_mm)
        }
    }

    /// Preset for a generic FFF part.
    pub fn for_generic(nozzle_mm: f64) -> Self {
        Self {
            role: PartRole::Generic,
            nozzle_mm,
            min_wall_mm: 2.0 * nozzle_mm,
            max_thin_area_fraction: 0.015,
            max_overhang_deg: 50.0,
            max_overhang_fraction: 0.20,
            bed_contact_tol_mm: 0.6,
            check_open_drainage: true,
            drainage_voxel_mm: (2.0 * nozzle_mm).clamp(0.8, 1.0),
            min_distal_wall_mm: None,
            distal_zone_height_mm: 25.0,
            layer_height_mm: (nozzle_mm * 0.5).clamp(0.16, 0.28),
            min_feather_edge_mm: None,
            bed_parallel_normal_z: 0.5,
        }
    }

    /// Validates all DFM thresholds so invalid configuration fails loudly with [`OpError`].
    pub fn validate(&self) -> OpResult<()> {
        if !self.nozzle_mm.is_finite() || !(0.15..=2.0).contains(&self.nozzle_mm) {
            return Err(OpError::invalid_parameter(
                "nozzle_mm",
                "nozzle_mm must be finite and within [0.15, 2.0] mm",
            ));
        }
        let floor_wall = 2.0 * self.nozzle_mm;
        if !self.min_wall_mm.is_finite() || self.min_wall_mm < floor_wall - 1e-9 {
            return Err(OpError::invalid_parameter(
                "min_wall_mm",
                format!(
                    "min_wall_mm ({:.3}) must be finite and >= 2.0 * nozzle_mm ({floor_wall:.3})",
                    self.min_wall_mm
                ),
            ));
        }
        if !self.layer_height_mm.is_finite()
            || self.layer_height_mm <= 0.0
            || self.layer_height_mm > self.nozzle_mm * 0.85 + 1e-9
        {
            return Err(OpError::invalid_parameter(
                "layer_height_mm",
                format!(
                    "layer_height_mm ({:.3}) must be finite within (0, 0.85 * nozzle_mm ({:.3})]",
                    self.layer_height_mm,
                    self.nozzle_mm * 0.85
                ),
            ));
        }
        if !self.bed_parallel_normal_z.is_finite()
            || self.bed_parallel_normal_z <= 0.0
            || self.bed_parallel_normal_z > 1.0
        {
            return Err(OpError::invalid_parameter(
                "bed_parallel_normal_z",
                "bed_parallel_normal_z must be finite and within (0.0, 1.0]",
            ));
        }
        if let Some(feather_mm) = self.min_feather_edge_mm {
            let floor_feather = 3.0 * self.layer_height_mm;
            if !feather_mm.is_finite() || feather_mm < floor_feather - 1e-9 {
                return Err(OpError::invalid_parameter(
                    "min_feather_edge_mm",
                    format!(
                        "min_feather_edge_mm ({feather_mm:.3}) must be finite and >= 3.0 * layer_height_mm ({floor_feather:.3})"
                    ),
                ));
            }
        }
        if !self.max_thin_area_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.max_thin_area_fraction)
        {
            return Err(OpError::invalid_parameter(
                "max_thin_area_fraction",
                "max_thin_area_fraction must be finite and within [0.0, 1.0]",
            ));
        }
        if !self.max_overhang_deg.is_finite() || !(1.0..=89.0).contains(&self.max_overhang_deg) {
            return Err(OpError::invalid_parameter(
                "max_overhang_deg",
                "max_overhang_deg must be finite and within [1.0, 89.0] deg",
            ));
        }
        if !self.max_overhang_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.max_overhang_fraction)
        {
            return Err(OpError::invalid_parameter(
                "max_overhang_fraction",
                "max_overhang_fraction must be finite and within [0.0, 1.0]",
            ));
        }
        if !self.bed_contact_tol_mm.is_finite() || self.bed_contact_tol_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "bed_contact_tol_mm",
                "bed_contact_tol_mm must be finite and >= 0.0 mm",
            ));
        }
        if !self.drainage_voxel_mm.is_finite() || self.drainage_voxel_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "drainage_voxel_mm",
                "drainage_voxel_mm must be finite and > 0.0 mm",
            ));
        }
        if let Some(d_min) = self.min_distal_wall_mm {
            if !d_min.is_finite() || d_min <= 0.0 {
                return Err(OpError::invalid_parameter(
                    "min_distal_wall_mm",
                    "min_distal_wall_mm must be finite and > 0.0 mm",
                ));
            }
            if !self.distal_zone_height_mm.is_finite() || self.distal_zone_height_mm <= 0.0 {
                return Err(OpError::invalid_parameter(
                    "distal_zone_height_mm",
                    "distal_zone_height_mm must be finite and > 0.0 mm",
                ));
            }
        }
        Ok(())
    }
}

/// Complete quantitative DFM inspection report emitted when [`validate_fff_part`] succeeds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct DfmReport {
    pub passed: bool,
    pub role: PartRole,
    pub is_watertight_manifold: bool,
    pub signed_volume_mm3: f64,
    pub surface_area_mm2: f64,
    pub connected_components: usize,
    pub overhang_triangle_count: usize,
    pub total_non_bed_triangles: usize,
    pub overhang_area_fraction: f64,
    pub overhang_triangle_fraction: f64,
    pub max_overhang_deg: f64,
    pub min_wall_thickness_mm: f64,
    pub thin_wall_area_fraction: f64,
    pub trapped_void_voxels: usize,
    pub trapped_cavity_components: usize,
    pub min_distal_wall_mm: Option<f64>,
    pub warnings: Vec<String>,
}

/// Checks connected components, distinguishing enclosed negative-volume blind cavities from floating islands.
fn check_components_and_cavities(mesh: &TriMesh) -> OpResult<usize> {
    let comps = mesh.connected_components();
    if comps.len() <= 1 {
        return Ok(comps.len());
    }

    let mut neg_cavities = 0usize;
    let mut pos_islands = 0usize;
    for comp in &comps {
        let sub = mesh.submesh_from_vertices(comp);
        if sub.signed_volume() < 0.0 {
            neg_cavities += 1;
        } else {
            pos_islands += 1;
        }
    }

    if neg_cavities > 0 {
        return Err(OpError::DrainageViolation(format!(
            "detected {neg_cavities} enclosed blind cavity shell(s) (negative signed-volume internal surface)"
        )));
    }

    Err(OpError::dfm_violation(
        "single_connected_component",
        format!(
            "mesh contains {pos_islands} disconnected solid components (floating islands); expected 1"
        ),
    ))
}

/// Computes a deterministic voxel spacing `>= preferred_mm.max(0.5)` whose padded open-drainage
/// grid fits comfortably inside the 6M voxel memory budget (`<= 4.5M` voxels).
pub fn fit_drainage_voxel_mm(mesh: &TriMesh, preferred_mm: f64) -> f64 {
    const BUDGET: u64 = 4_500_000;
    let base = if preferred_mm.is_finite() {
        preferred_mm.max(0.5)
    } else {
        0.8
    };
    if mesh.vertices.is_empty() {
        return base;
    }
    let (bmin, bmax) = mesh.bounds();
    let dx = (bmax.x - bmin.x).max(1.0);
    let dy = (bmax.y - bmin.y).max(1.0);
    let dz = (bmax.z - bmin.z).max(1.0);
    let mut voxel = base;
    loop {
        let nx = (dx / voxel + 4.0).ceil() as u64;
        let ny = (dy / voxel + 4.0).ceil() as u64;
        let nz = (dz / voxel + 4.0).ceil() as u64;
        if nx.saturating_mul(ny).saturating_mul(nz) <= BUDGET {
            return voxel;
        }
        voxel *= 1.15;
    }
}

/// Runs 6-connected exterior void flood-fill on a Z-scanline voxelization of `mesh` to detect
/// blind enclosed void pockets (`trapped_void_voxels > 0`).
fn check_mesh_open_drainage(
    mesh: &TriMesh,
    bvh: &TriBvh,
    voxel_mm: f64,
) -> OpResult<(usize, usize)> {
    let (bmin, bmax) = mesh.bounds();
    let pad = 2.0 * voxel_mm;
    let g_min = Vec3::new(bmin.x - pad, bmin.y - pad, bmin.z - pad);
    let g_max = Vec3::new(bmax.x + pad, bmax.y + pad, bmax.z + pad);

    let nx = ((g_max.x - g_min.x) / voxel_mm).ceil().max(4.0) as usize;
    let ny = ((g_max.y - g_min.y) / voxel_mm).ceil().max(4.0) as usize;
    let nz = ((g_max.z - g_min.z) / voxel_mm).ceil().max(4.0) as usize;

    let total = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or_else(|| OpError::invalid_parameter("drainage_voxel_mm", "drainage grid overflow"))?;
    if total > 6_000_000 {
        return Err(OpError::invalid_parameter(
            "drainage_voxel_mm",
            format!("drainage grid size {total} exceeds 6M voxel budget; increase drainage_voxel_mm"),
        ));
    }

    // Z-innermost indexing so each (ix, iy) Z-column is contiguous for chunked parallel scans.
    let idx = |ix: usize, iy: usize, iz: usize| (iy * nx + ix) * nz + iz;
    let mut void_mask = vec![true; total];

    let fill_col = |col_idx: usize, col: &mut [bool], crossings: &mut Vec<f64>| {
        let iy = col_idx / nx;
        let ix = col_idx % nx;
        let y_base = g_min.y + (iy as f64 + 0.5) * voxel_mm;
        let x_base = g_min.x + (ix as f64 + 0.5) * voxel_mm;
        // Deterministic sub-micron irrational-like offset avoids exact vertex/edge ray grazing.
        bvh.z_crossings(x_base + 1.371_23e-6, y_base + 2.194_57e-6, crossings);
        if !crossings.len().is_multiple_of(2) {
            bvh.z_crossings(x_base - 3.117_89e-6, y_base + 1.732_05e-6, crossings);
        }
        if crossings.is_empty() || !crossings.len().is_multiple_of(2) {
            return;
        }
        let mut hit_idx = 0usize;
        let mut inside = false;
        for (iz, slot) in col.iter_mut().enumerate() {
            let z = g_min.z + (iz as f64 + 0.5) * voxel_mm;
            while hit_idx < crossings.len() && crossings[hit_idx] < z {
                inside = !inside;
                hit_idx += 1;
            }
            if inside {
                *slot = false;
            }
        }
    };

    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    void_mask
        .par_chunks_exact_mut(nz)
        .enumerate()
        .for_each_init(
            || Vec::with_capacity(16),
            |crossings, (col_idx, col)| fill_col(col_idx, col, crossings),
        );
    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    {
        let mut crossings = Vec::with_capacity(16);
        for (col_idx, col) in void_mask.chunks_exact_mut(nz).enumerate() {
            fill_col(col_idx, col, &mut crossings);
        }
    }

    let mut reached = vec![false; total];
    let mut queue = VecDeque::new();
    for iy in 0..ny {
        for ix in 0..nx {
            for iz in 0..nz {
                let on_boundary =
                    ix == 0 || ix + 1 == nx || iy == 0 || iy + 1 == ny || iz == 0 || iz + 1 == nz;
                if on_boundary {
                    let k = idx(ix, iy, iz);
                    if void_mask[k] && !reached[k] {
                        reached[k] = true;
                        queue.push_back(k);
                    }
                }
            }
        }
    }

    while let Some(cur) = queue.pop_front() {
        let iz = cur % nz;
        let xy = cur / nz;
        let iy = xy / nx;
        let ix = xy % nx;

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
            if void_mask[nk] && !reached[nk] {
                reached[nk] = true;
                queue.push_back(nk);
            }
        }
    }

    let mut trapped_voxels = 0usize;
    let mut trapped_components = 0usize;
    let mut visited_trap = vec![false; total];
    for start in 0..total {
        if !void_mask[start] || reached[start] || visited_trap[start] {
            continue;
        }
        let mut comp_voxels = 0usize;
        visited_trap[start] = true;
        queue.push_back(start);
        while let Some(cur) = queue.pop_front() {
            comp_voxels += 1;
            let iz = cur % nz;
            let xy = cur / nz;
            let iy = xy / nx;
            let ix = xy % nx;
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
                if void_mask[nk] && !reached[nk] && !visited_trap[nk] {
                    visited_trap[nk] = true;
                    queue.push_back(nk);
                }
            }
        }
        // Ignore isolated 1-2 voxel diagonal Gyroid staircase aliasing corners; any real
        // blind pocket (> ~2 mm^3) spans >= 3 connected void voxels.
        if comp_voxels >= 3 {
            trapped_components += 1;
            trapped_voxels += comp_voxels;
        }
    }

    Ok((trapped_voxels, trapped_components))
}

fn measure_wall_thickness(
    bvh: &TriBvh,
    min_wall_mm: f64,
    min_feather_edge_mm: Option<f64>,
    bed_parallel_normal_z: f64,
) -> (f64, f64) {
    let tris = bvh.tris();
    let n = tris.len();
    let step = (n / 24_000).max(1);
    let sample_indices: Vec<usize> = (0..n).step_by(step).collect();

    let eval_face = |idx: usize| -> (f64, f64, f64) {
        let tri = &tris[idx];
        if tri.area < 1e-7 {
            return (f64::INFINITY, 0.0, 0.0);
        }
        let dir = Vec3::new(-tri.normal.x, -tri.normal.y, -tri.normal.z);
        let origin = math3d::v_add(tri.centroid, math3d::v_scale(dir, 1e-4));
        // Require truly opposing walls (angle >= ~138 deg, dot <= -0.75) and skip vertex-adjacent
        // triangles so 90-deg cut planes and acute edge chamfers are not treated as zero-thickness walls.
        if let Some(t_raw) = bvh.first_exit_hit(origin, dir, 0.75, Some(tri.verts)) {
            let t = t_raw + 1e-4;
            let wall_limit = match min_feather_edge_mm {
                Some(feather_mm) if tri.normal.z.abs() >= bed_parallel_normal_z => feather_mm,
                _ => min_wall_mm,
            };
            let thin_a = if t < wall_limit - 1e-6 { tri.area } else { 0.0 };
            (t, thin_a, tri.area)
        } else {
            (f64::INFINITY, 0.0, tri.area)
        }
    };

    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    let samples: Vec<(f64, f64, f64)> = sample_indices.par_iter().map(|&i| eval_face(i)).collect();
    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    let samples: Vec<(f64, f64, f64)> = sample_indices.iter().map(|&i| eval_face(i)).collect();

    let mut min_t = f64::INFINITY;
    let mut thin_area = 0.0;
    let mut checked_area = 0.0;
    for (t, ta, a) in samples {
        if t.is_finite() {
            min_t = min_t.min(t);
        }
        thin_area += ta;
        checked_area += a;
    }
    let min_wall = if min_t.is_finite() { min_t } else { 0.0 };
    let thin_frac = if checked_area > 0.0 {
        thin_area / checked_area
    } else {
        0.0
    };
    (min_wall, thin_frac)
}

fn measure_distal_wall_thickness(
    bvh: &TriBvh,
    z_min: f64,
    distal_zone_height_mm: f64,
) -> Option<f64> {
    let z_top = z_min + distal_zone_height_mm;
    let mut min_distal = f64::INFINITY;
    let mut sampled = 0usize;

    for tri in bvh.tris() {
        if tri.area < 1e-5 || tri.centroid.z > z_top {
            continue;
        }
        // Inner socket cup floor faces upward (+Z): trace downward (-Z) and inward (-n)
        // through the distal structural dome / pyramid mount ligament.
        if tri.normal.z > 0.50 {
            sampled += 1;
            let down = Vec3::new(0.0, 0.0, -1.0);
            let origin_z = math3d::v_add(tri.centroid, math3d::v_scale(down, 1e-4));
            if let Some(tz) = bvh.first_exit_hit(origin_z, down, 0.70, Some(tri.verts)) {
                min_distal = min_distal.min(tz);
            }
            let in_dir = Vec3::new(-tri.normal.x, -tri.normal.y, -tri.normal.z);
            let origin_n = math3d::v_add(tri.centroid, math3d::v_scale(in_dir, 1e-4));
            if let Some(tn) = bvh.first_exit_hit(origin_n, in_dir, 0.75, Some(tri.verts)) {
                min_distal = min_distal.min(tn);
            }
        }
        // Distal pyramid M6 bore roofs (strictly above build plate) facing downward (-Z):
        // trace +Z to the socket inner cavity floor (ignore hits high up the proximal wall).
        if tri.normal.z < -0.50 && tri.centroid.z > z_min + 1.5 && tri.centroid.z <= z_min + 16.0 {
            let up = Vec3::new(0.0, 0.0, 1.0);
            let origin_up = math3d::v_add(tri.centroid, math3d::v_scale(up, 1e-4));
            if let Some(tup) = bvh.first_exit_hit(origin_up, up, 0.70, Some(tri.verts)) {
                if tri.centroid.z + tup <= z_top + 20.0 {
                    sampled += 1;
                    min_distal = min_distal.min(tup);
                }
            }
        }
    }

    if sampled > 0 && min_distal.is_finite() {
        Some(min_distal)
    } else {
        None
    }
}

/// Validates a meshed O&P part against FFF printability, drainage washability, and ISO 10328 rules.
///
/// Emits typed [`OpError`] failures (`NonManifoldMesh`, `DrainageViolation`, `DfmViolation`)
/// instead of silently clamping or passing defective geometry.
pub fn validate_fff_part(mesh: &TriMesh, cfg: &FffDfmConfig) -> OpResult<DfmReport> {
    cfg.validate()?;
    mesh.ensure_watertight_manifold()?;

    let signed_volume_mm3 = mesh.signed_volume();
    if !signed_volume_mm3.is_finite() || signed_volume_mm3 <= 0.0 {
        return Err(OpError::NonManifoldMesh(format!(
            "mesh signed volume must be positive (outward winding), got {signed_volume_mm3:.4} mm^3"
        )));
    }

    // 1. Check connected components & enclosed negative-volume shells before building full BVH.
    let connected_components = check_components_and_cavities(mesh)?;

    let bvh = TriBvh::build(mesh);

    // 2. Open drainage connectivity (no blind trapped cavities inside solid shells).
    let (trapped_void_voxels, trapped_cavity_components) = if cfg.check_open_drainage {
        let (trapped, comps) = check_mesh_open_drainage(mesh, &bvh, cfg.drainage_voxel_mm)?;
        if trapped > 0 {
            return Err(OpError::DrainageViolation(format!(
                "detected {trapped} trapped interior void voxel(s) across {comps} blind cavity component(s)"
            )));
        }
        (trapped, comps)
    } else {
        (0, 0)
    };

    // 3. Overhang triangle / area fraction relative to +Z build direction (excluding print bed contact).
    let (bmin, _) = mesh.bounds();
    let bed_z_cutoff = bmin.z + cfg.bed_contact_tol_mm;
    let mut surface_area_mm2 = 0.0;
    let mut total_non_bed_area = 0.0;
    let mut total_non_bed_triangles = 0usize;
    let mut overhang_area = 0.0;
    let mut overhang_triangle_count = 0usize;
    let mut max_overhang_deg = 0.0_f64;

    for tri in bvh.tris() {
        surface_area_mm2 += tri.area;
        let on_bed = tri.normal.z < -0.5
            && tri.v0.z <= bed_z_cutoff
            && tri.v1.z <= bed_z_cutoff
            && tri.v2.z <= bed_z_cutoff;
        if on_bed {
            continue;
        }
        total_non_bed_area += tri.area;
        total_non_bed_triangles += 1;

        if tri.normal.z < 0.0 {
            let deg = (-tri.normal.z).clamp(0.0, 1.0).asin().to_degrees();
            max_overhang_deg = max_overhang_deg.max(deg);
            if deg > cfg.max_overhang_deg {
                overhang_area += tri.area;
                overhang_triangle_count += 1;
            }
        }
    }

    let overhang_area_fraction = if total_non_bed_area > 0.0 {
        overhang_area / total_non_bed_area
    } else {
        0.0
    };
    let overhang_triangle_fraction = if total_non_bed_triangles > 0 {
        overhang_triangle_count as f64 / total_non_bed_triangles as f64
    } else {
        0.0
    };
    if overhang_area_fraction > cfg.max_overhang_fraction {
        return Err(OpError::dfm_violation(
            "fff_overhang_limit",
            format!(
                "overhang area fraction {:.1}% (> {:.1} deg) exceeds limit {:.1}% (max observed {:.1} deg)",
                overhang_area_fraction * 100.0,
                cfg.max_overhang_deg,
                cfg.max_overhang_fraction * 100.0,
                max_overhang_deg,
            ),
        ));
    }

    // 4. Minimum strut / wall thickness (>= 2.0 * nozzle_mm, or >= 3.0 * layer_height_mm on flat
    // bed-parallel faces for PartRole::VolumeShim).
    let (min_wall_thickness_mm, thin_wall_area_fraction) = measure_wall_thickness(
        &bvh,
        cfg.min_wall_mm,
        cfg.min_feather_edge_mm,
        cfg.bed_parallel_normal_z,
    );
    if min_wall_thickness_mm <= 0.0 {
        return Err(OpError::InvalidGeometry(
            "unable to measure opposing solid wall thickness".to_string(),
        ));
    }
    if thin_wall_area_fraction > cfg.max_thin_area_fraction {
        let floor_desc = match cfg.min_feather_edge_mm {
            Some(feather_mm) => format!(
                "{:.2} mm upright / {:.2} mm flat feather",
                cfg.min_wall_mm, feather_mm
            ),
            None => format!("{:.2} mm", cfg.min_wall_mm),
        };
        return Err(OpError::dfm_violation(
            "min_wall_thickness",
            format!(
                "thin wall/strut region ({:.2}% of surface area < {floor_desc}, min={:.2} mm) exceeds {:.2}% tolerance (nozzle={:.2} mm)",
                thin_wall_area_fraction * 100.0,
                min_wall_thickness_mm,
                cfg.max_thin_area_fraction * 100.0,
                cfg.nozzle_mm,
            ),
        ));
    }

    // 5. ISO 10328 rigid socket distal wall / pyramid mount thickness safeguard.
    let min_distal_wall_mm = if let Some(req_distal) = cfg.min_distal_wall_mm {
        let measured = measure_distal_wall_thickness(&bvh, bmin.z, cfg.distal_zone_height_mm)
            .ok_or_else(|| {
                OpError::dfm_violation(
                    "iso_10328_distal_wall",
                    format!(
                        "no solid distal wall/pyramid-mount floor detected within {:.1} mm of distal base",
                        cfg.distal_zone_height_mm
                    ),
                )
            })?;
        if measured < req_distal {
            return Err(OpError::dfm_violation(
                "iso_10328_distal_wall",
                format!(
                    "distal wall / pyramid mount ligament thickness {measured:.2} mm is below ISO 10328 minimum {req_distal:.2} mm"
                ),
            ));
        }
        Some(measured)
    } else {
        None
    };

    let mut warnings = Vec::new();
    if overhang_area_fraction > 0.5 * cfg.max_overhang_fraction {
        warnings.push(format!(
            "Overhang area {:.1}% (> {:.1} deg) approaches DFM ceiling {:.1}%",
            overhang_area_fraction * 100.0,
            cfg.max_overhang_deg,
            cfg.max_overhang_fraction * 100.0,
        ));
    }
    let floor_for_warn = cfg
        .min_feather_edge_mm
        .map_or(cfg.min_wall_mm, |f| f.min(cfg.min_wall_mm));
    if min_wall_thickness_mm < floor_for_warn {
        warnings.push(format!(
            "Isolated local chord {min_wall_thickness_mm:.2} mm < {floor_for_warn:.2} mm within {:.2}% area tolerance",
            cfg.max_thin_area_fraction * 100.0,
        ));
    }

    Ok(DfmReport {
        passed: true,
        role: cfg.role,
        is_watertight_manifold: true,
        signed_volume_mm3,
        surface_area_mm2,
        connected_components,
        overhang_triangle_count,
        total_non_bed_triangles,
        overhang_area_fraction,
        overhang_triangle_fraction,
        max_overhang_deg,
        min_wall_thickness_mm,
        thin_wall_area_fraction,
        trapped_void_voxels,
        trapped_cavity_components,
        min_distal_wall_mm,
        warnings,
    })
}
