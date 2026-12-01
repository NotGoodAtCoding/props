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
use rayon::prelude::*;

/// Target O&P part role determining DFM rule thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum PartRole {
    /// Compliant TPU lattice liner (strict open-drainage + thin-strut checks).
    Liner,
    /// Structural rigid outer socket (PETG / PA-CF; adds ISO 10328 distal wall / mount check).
    RigidSocket,
    /// Generic FFF-printed O&P part.
    Generic,
}

/// Configuration for [`validate_fff_part`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct FffDfmConfig {
    /// Part role (`Liner`, `RigidSocket`, or `Generic`).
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
            nozzle_mm,
            min_wall_mm: 2.0 * nozzle_mm,
            max_thin_area_fraction: 0.015,
            max_overhang_deg: 50.0,
            max_overhang_fraction: 0.20,
            bed_contact_tol_mm: 0.6,
            check_open_drainage: true,
            drainage_voxel_mm: (2.0 * nozzle_mm).max(0.8).min(1.0),
            min_distal_wall_mm: None,
            distal_zone_height_mm: 25.0,
        }
    }

    /// Preset for a structural rigid outer socket (adds `3.5 mm` ISO 10328 distal wall/mount safeguard).
    pub fn for_rigid_socket(nozzle_mm: f64) -> Self {
        Self {
            role: PartRole::RigidSocket,
            nozzle_mm,
            min_wall_mm: 2.0 * nozzle_mm,
            max_thin_area_fraction: 0.015,
            max_overhang_deg: 50.0,
            max_overhang_fraction: 0.20,
            bed_contact_tol_mm: 0.6,
            check_open_drainage: true,
            drainage_voxel_mm: 1.0,
            min_distal_wall_mm: Some(3.5),
            distal_zone_height_mm: 28.0,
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
            drainage_voxel_mm: (2.0 * nozzle_mm).max(0.8).min(1.0),
            min_distal_wall_mm: None,
            distal_zone_height_mm: 25.0,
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

#[derive(Debug, Clone, Copy)]
struct TriGeom {
    verts: [usize; 3],
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    normal: Vec3,
    centroid: Vec3,
    area: f64,
    bmin: Vec3,
    bmax: Vec3,
}

impl TriGeom {
    fn from_face(mesh: &TriMesh, face: [usize; 3]) -> Self {
        let v0 = mesh.vertices[face[0]];
        let v1 = mesh.vertices[face[1]];
        let v2 = mesh.vertices[face[2]];
        let cross = math3d::v_cross(math3d::v_sub(v1, v0), math3d::v_sub(v2, v0));
        let norm2 = math3d::v_norm(cross);
        let area = 0.5 * norm2;
        let normal = if norm2 > 1e-15 {
            math3d::v_scale(cross, 1.0 / norm2)
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        let centroid = math3d::v_scale(math3d::v_add(math3d::v_add(v0, v1), v2), 1.0 / 3.0);
        let bmin = Vec3::new(
            v0.x.min(v1.x).min(v2.x),
            v0.y.min(v1.y).min(v2.y),
            v0.z.min(v1.z).min(v2.z),
        );
        let bmax = Vec3::new(
            v0.x.max(v1.x).max(v2.x),
            v0.y.max(v1.y).max(v2.y),
            v0.z.max(v1.z).max(v2.z),
        );
        Self {
            verts: face,
            v0,
            v1,
            v2,
            normal,
            centroid,
            area,
            bmin,
            bmax,
        }
    }

    #[inline]
    fn shares_vertex(&self, other: [usize; 3]) -> bool {
        self.verts[0] == other[0]
            || self.verts[0] == other[1]
            || self.verts[0] == other[2]
            || self.verts[1] == other[0]
            || self.verts[1] == other[1]
            || self.verts[1] == other[2]
            || self.verts[2] == other[0]
            || self.verts[2] == other[1]
            || self.verts[2] == other[2]
    }
}

#[derive(Debug, Clone)]
enum BvhNodeKind {
    Leaf { start: usize, len: usize },
    Internal { left: usize, right: usize },
}

#[derive(Debug, Clone)]
struct BvhNode {
    bmin: Vec3,
    bmax: Vec3,
    kind: BvhNodeKind,
}

/// Deterministic flat-array AABB BVH over mesh triangles (pure Rust, WASM-safe).
struct TriBvh {
    tris: Vec<TriGeom>,
    order: Vec<usize>,
    nodes: Vec<BvhNode>,
}

impl TriBvh {
    fn build(mesh: &TriMesh) -> Self {
        let tris: Vec<TriGeom> = mesh
            .faces
            .iter()
            .map(|&f| TriGeom::from_face(mesh, f))
            .collect();
        let mut order: Vec<usize> = (0..tris.len()).collect();
        let mut nodes = Vec::with_capacity(tris.len().saturating_mul(2).max(1));
        if !order.is_empty() {
            Self::build_node(&tris, &mut order, 0, tris.len(), &mut nodes);
        }
        Self { tris, order, nodes }
    }

    fn build_node(
        tris: &[TriGeom],
        order: &mut [usize],
        start: usize,
        end: usize,
        nodes: &mut Vec<BvhNode>,
    ) -> usize {
        let mut bmin = tris[order[start]].bmin;
        let mut bmax = tris[order[start]].bmax;
        let mut cmin = tris[order[start]].centroid;
        let mut cmax = tris[order[start]].centroid;
        for &idx in &order[start + 1..end] {
            let t = &tris[idx];
            bmin.x = bmin.x.min(t.bmin.x);
            bmin.y = bmin.y.min(t.bmin.y);
            bmin.z = bmin.z.min(t.bmin.z);
            bmax.x = bmax.x.max(t.bmax.x);
            bmax.y = bmax.y.max(t.bmax.y);
            bmax.z = bmax.z.max(t.bmax.z);
            cmin.x = cmin.x.min(t.centroid.x);
            cmin.y = cmin.y.min(t.centroid.y);
            cmin.z = cmin.z.min(t.centroid.z);
            cmax.x = cmax.x.max(t.centroid.x);
            cmax.y = cmax.y.max(t.centroid.y);
            cmax.z = cmax.z.max(t.centroid.z);
        }

        let len = end - start;
        let node_idx = nodes.len();
        if len <= 6 {
            nodes.push(BvhNode {
                bmin,
                bmax,
                kind: BvhNodeKind::Leaf { start, len },
            });
            return node_idx;
        }

        let ex = cmax.x - cmin.x;
        let ey = cmax.y - cmin.y;
        let ez = cmax.z - cmin.z;
        let axis = if ex >= ey && ex >= ez {
            0
        } else if ey >= ez {
            1
        } else {
            2
        };

        let slice = &mut order[start..end];
        slice.sort_by(|&ia, &ib| {
            let ca = match axis {
                0 => tris[ia].centroid.x,
                1 => tris[ia].centroid.y,
                _ => tris[ia].centroid.z,
            };
            let cb = match axis {
                0 => tris[ib].centroid.x,
                1 => tris[ib].centroid.y,
                _ => tris[ib].centroid.z,
            };
            ca.total_cmp(&cb).then_with(|| ia.cmp(&ib))
        });

        let mid = start + len / 2;
        nodes.push(BvhNode {
            bmin,
            bmax,
            kind: BvhNodeKind::Leaf { start, len: 0 }, // placeholder
        });
        let left = Self::build_node(tris, order, start, mid, nodes);
        let right = Self::build_node(tris, order, mid, end, nodes);
        nodes[node_idx].kind = BvhNodeKind::Internal { left, right };
        node_idx
    }

    #[inline]
    fn ray_hits_aabb(origin: Vec3, inv_dir: Vec3, bmin: Vec3, bmax: Vec3, max_t: f64) -> bool {
        let mut tmin = 0.0_f64;
        let mut tmax = max_t;
        for (o, id, lo, hi) in [
            (origin.x, inv_dir.x, bmin.x, bmax.x),
            (origin.y, inv_dir.y, bmin.y, bmax.y),
            (origin.z, inv_dir.z, bmin.z, bmax.z),
        ] {
            if id.is_finite() {
                let mut t1 = (lo - o) * id;
                let mut t2 = (hi - o) * id;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                tmin = tmin.max(t1);
                tmax = tmax.min(t2);
                if tmin > tmax {
                    return false;
                }
            } else if o < lo || o > hi {
                return false;
            }
        }
        tmax >= 0.0
    }

    #[inline]
    fn ray_tri_intersect(origin: Vec3, dir: Vec3, t: &TriGeom) -> Option<f64> {
        let e1 = math3d::v_sub(t.v1, t.v0);
        let e2 = math3d::v_sub(t.v2, t.v0);
        let pvec = math3d::v_cross(dir, e2);
        let det = math3d::v_dot(e1, pvec);
        if det.abs() < 1e-12 {
            return None;
        }
        let inv_det = 1.0 / det;
        let tvec = math3d::v_sub(origin, t.v0);
        let u = math3d::v_dot(tvec, pvec) * inv_det;
        if !(-1e-6..=1.000001).contains(&u) {
            return None;
        }
        let qvec = math3d::v_cross(tvec, e1);
        let v = math3d::v_dot(dir, qvec) * inv_det;
        if v < -1e-6 || u + v > 1.000001 {
            return None;
        }
        let dist = math3d::v_dot(e2, qvec) * inv_det;
        if dist > 1e-5 {
            Some(dist)
        } else {
            None
        }
    }

    /// Finds the nearest exit hit distance `t > 1e-4` along `dir` where the hit triangle's
    /// outward normal has `dot(hit_normal, dir) >= min_exit_dot`, optionally skipping triangles
    /// sharing a vertex with `ignore_verts`.
    fn first_exit_hit(
        &self,
        origin: Vec3,
        dir: Vec3,
        min_exit_dot: f64,
        ignore_verts: Option<[usize; 3]>,
    ) -> Option<f64> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = Vec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
        let mut best_t = f64::INFINITY;
        let mut stack = [0usize; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp]];
            if !Self::ray_hits_aabb(origin, inv_dir, node.bmin, node.bmax, best_t) {
                continue;
            }
            match node.kind {
                BvhNodeKind::Leaf { start, len } => {
                    for &tri_idx in &self.order[start..start + len] {
                        let tri = &self.tris[tri_idx];
                        if let Some(iv) = ignore_verts {
                            if tri.shares_vertex(iv) {
                                continue;
                            }
                        }
                        if math3d::v_dot(tri.normal, dir) < min_exit_dot {
                            continue;
                        }
                        if let Some(t) = Self::ray_tri_intersect(origin, dir, tri) {
                            if t > 1e-4 && t < best_t {
                                best_t = t;
                            }
                        }
                    }
                }
                BvhNodeKind::Internal { left, right } => {
                    if sp + 2 <= stack.len() {
                        stack[sp] = left;
                        stack[sp + 1] = right;
                        sp += 2;
                    }
                }
            }
        }
        if best_t.is_finite() {
            Some(best_t)
        } else {
            None
        }
    }

    /// Collects sorted Z coordinates where a vertical `+Z` line at `(x, y)` intersects the mesh.
    fn z_crossings(&self, x: f64, y: f64, out: &mut Vec<f64>) {
        out.clear();
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = [0usize; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp]];
            if x < node.bmin.x - 1e-9
                || x > node.bmax.x + 1e-9
                || y < node.bmin.y - 1e-9
                || y > node.bmax.y + 1e-9
            {
                continue;
            }
            match node.kind {
                BvhNodeKind::Leaf { start, len } => {
                    for &tri_idx in &self.order[start..start + len] {
                        let t = &self.tris[tri_idx];
                        if x < t.bmin.x - 1e-9
                            || x > t.bmax.x + 1e-9
                            || y < t.bmin.y - 1e-9
                            || y > t.bmax.y + 1e-9
                        {
                            continue;
                        }
                        let ax = t.v0.x;
                        let ay = t.v0.y;
                        let bx = t.v1.x - ax;
                        let by = t.v1.y - ay;
                        let cx = t.v2.x - ax;
                        let cy = t.v2.y - ay;
                        let det = bx * cy - by * cx;
                        if det.abs() < 1e-14 {
                            continue;
                        }
                        let px = x - ax;
                        let py = y - ay;
                        let inv_det = 1.0 / det;
                        let u = (px * cy - py * cx) * inv_det;
                        let v = (bx * py - by * px) * inv_det;
                        if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
                            let z = t.v0.z + u * (t.v1.z - t.v0.z) + v * (t.v2.z - t.v0.z);
                            out.push(z);
                        }
                    }
                }
                BvhNodeKind::Internal { left, right } => {
                    if sp + 2 <= stack.len() {
                        stack[sp] = left;
                        stack[sp + 1] = right;
                        sp += 2;
                    }
                }
            }
        }
        out.sort_by(|a, b| a.total_cmp(b));
    }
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

    let idx = |ix: usize, iy: usize, iz: usize| (iz * ny + iy) * nx + ix;
    let mut void_mask = vec![true; total];

    let mut crossings = Vec::with_capacity(16);
    for iy in 0..ny {
        let y_base = g_min.y + (iy as f64 + 0.5) * voxel_mm;
        for ix in 0..nx {
            let x_base = g_min.x + (ix as f64 + 0.5) * voxel_mm;
            // Deterministic sub-micron irrational-like offset avoids exact vertex/edge ray grazing.
            bvh.z_crossings(x_base + 1.371_23e-6, y_base + 2.194_57e-6, &mut crossings);
            if crossings.len() % 2 != 0 {
                bvh.z_crossings(x_base - 3.117_89e-6, y_base + 1.732_05e-6, &mut crossings);
            }
            if crossings.is_empty() || crossings.len() % 2 != 0 {
                continue;
            }
            let mut hit_idx = 0usize;
            let mut inside = false;
            for iz in 0..nz {
                let z = g_min.z + (iz as f64 + 0.5) * voxel_mm;
                while hit_idx < crossings.len() && crossings[hit_idx] < z {
                    inside = !inside;
                    hit_idx += 1;
                }
                if inside {
                    void_mask[idx(ix, iy, iz)] = false;
                }
            }
        }
    }

    let mut reached = vec![false; total];
    let mut queue = VecDeque::new();
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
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
        let iz = cur / (nx * ny);
        let rem = cur % (nx * ny);
        let iy = rem / nx;
        let ix = rem % nx;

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
            let iz = cur / (nx * ny);
            let rem = cur % (nx * ny);
            let iy = rem / nx;
            let ix = rem % nx;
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

fn measure_wall_thickness(bvh: &TriBvh, min_wall_mm: f64) -> (f64, f64) {
    let n = bvh.tris.len();
    let step = (n / 24_000).max(1);
    let sample_indices: Vec<usize> = (0..n).step_by(step).collect();

    let eval_face = |idx: usize| -> (f64, f64, f64) {
        let tri = &bvh.tris[idx];
        if tri.area < 1e-7 {
            return (f64::INFINITY, 0.0, 0.0);
        }
        let dir = Vec3::new(-tri.normal.x, -tri.normal.y, -tri.normal.z);
        let origin = math3d::v_add(tri.centroid, math3d::v_scale(dir, 1e-4));
        // Require truly opposing walls (angle >= ~138 deg, dot <= -0.75) and skip vertex-adjacent
        // triangles so 90-deg cut planes and acute edge chamfers are not treated as zero-thickness walls.
        if let Some(t) = bvh.first_exit_hit(origin, dir, 0.75, Some(tri.verts)) {
            let thin_a = if t < min_wall_mm { tri.area } else { 0.0 };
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

    for tri in &bvh.tris {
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

    for tri in &bvh.tris {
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

    // 4. Minimum strut / wall thickness (>= 2.0 * nozzle_mm).
    let (min_wall_thickness_mm, thin_wall_area_fraction) =
        measure_wall_thickness(&bvh, cfg.min_wall_mm);
    if min_wall_thickness_mm <= 0.0 {
        return Err(OpError::InvalidGeometry(
            "unable to measure opposing solid wall thickness".to_string(),
        ));
    }
    if thin_wall_area_fraction > cfg.max_thin_area_fraction {
        return Err(OpError::dfm_violation(
            "min_wall_thickness",
            format!(
                "thin wall/strut region ({:.2}% of surface area < {:.2} mm, min={:.2} mm) exceeds {:.2}% tolerance (nozzle={:.2} mm)",
                thin_wall_area_fraction * 100.0,
                cfg.min_wall_mm,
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
    if min_wall_thickness_mm < cfg.min_wall_mm {
        warnings.push(format!(
            "Isolated local chord {min_wall_thickness_mm:.2} mm < {:.2} mm within {:.2}% area tolerance",
            cfg.min_wall_mm,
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
