//! Feature-gated (`sdf`) BVH-accelerated signed distance fields, 1-Lipschitz interval bounds,
//! pre-sampled trilinear mipmap grids, and coupled liner/socket SDF synthesis.

use std::collections::HashMap;
use std::sync::Arc;

use nalgebra::{Point3, Vector3};
use op_core::{
    eval_lipschitz_interval, math3d, validate_aabb, IntervalField, LinerSocketInterface, OpError,
    OpResult, ScalarField, SliceSummary, TriMesh, Vec2,
};
use parry3d::bounding_volume::BoundingVolume;
use parry3d::partitioning::BvhNode;
use parry3d::query::{PointQuery, PointQueryWithLocation, Ray, RayCast};
use parry3d::shape::{TriMesh as ParryTriMesh, TriMeshFlags};

const SKEW_RAY_DIRS: [[f64; 3]; 3] = [
    [1.0, 0.314_159_265_358_979_3, 0.271_828_182_845_904_5],
    [0.271_828_182_845_904_5, 1.0, 0.314_159_265_358_979_3],
    [0.314_159_265_358_979_3, 0.271_828_182_845_904_5, 1.0],
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TriFeature {
    Face,
    Edge(u8),
    Vertex(u8),
}

/// BVH-accelerated signed distance field backed by `parry3d::shape::TriMesh`
/// with exact `f64` triangle distance refinement, Baerentzen angle-weighted
/// pseudo-normals, and skew ray-parity verification.
///
/// Sign convention: `< 0.0` inside the closed solid, `0.0` on the surface, `> 0.0` outside.
/// Implements [`IntervalField`] with the exact 1-Lipschitz bound (`K = 1.0`).
#[derive(Clone)]
pub struct MeshSdf {
    mesh: TriMesh,
    parry_mesh: ParryTriMesh,
    bounds_min: Point3<f64>,
    bounds_max: Point3<f64>,
    face_normals: Vec<Vector3<f64>>,
    edge_pseudo_normals: Vec<[Vector3<f64>; 3]>,
    vertex_pseudo_normals: Vec<Vector3<f64>>,
}

impl std::fmt::Debug for MeshSdf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MeshSdf")
            .field("vertices", &self.mesh.vertices.len())
            .field("faces", &self.mesh.faces.len())
            .field("bounds_min", &self.bounds_min)
            .field("bounds_max", &self.bounds_max)
            .finish()
    }
}

impl MeshSdf {
    /// Builds a BVH-accelerated [`MeshSdf`] from a closed, outward-wound manifold [`TriMesh`].
    pub fn try_new(mesh: &TriMesh) -> OpResult<Self> {
        mesh.ensure_watertight_manifold()?;
        let signed_vol = mesh.signed_volume();
        if !signed_vol.is_finite() || signed_vol <= 0.0 {
            return Err(OpError::InvalidGeometry(format!(
                "MeshSdf requires positive outward-wound signed volume, got {signed_vol:.6e}"
            )));
        }

        let (bounds_min, bounds_max) = mesh.bounds_points()?;

        let parry_vertices: Vec<Point3<f32>> = mesh
            .vertices
            .iter()
            .map(|v| Point3::new(v.x as f32, v.y as f32, v.z as f32))
            .collect();
        let parry_indices: Vec<[u32; 3]> = mesh
            .faces
            .iter()
            .map(|&[a, b, c]| [a as u32, b as u32, c as u32])
            .collect();

        let parry_mesh =
            ParryTriMesh::with_flags(parry_vertices, parry_indices, TriMeshFlags::ORIENTED)
                .map_err(|err| OpError::SdfError(format!("parry3d TriMesh build failed: {err}")))?;
        if parry_mesh.pseudo_normals().is_none() {
            return Err(OpError::SdfError(
                "parry3d TriMesh failed to build angle-weighted pseudo-normals".to_string(),
            ));
        }

        let (face_normals, edge_pseudo_normals, vertex_pseudo_normals) =
            compute_pseudonormals_f64(mesh)?;

        Ok(Self {
            mesh: mesh.clone(),
            parry_mesh,
            bounds_min,
            bounds_max,
            face_normals,
            edge_pseudo_normals,
            vertex_pseudo_normals,
        })
    }

    /// Returns the underlying `f64` triangle mesh.
    pub fn mesh(&self) -> &TriMesh {
        &self.mesh
    }

    /// Returns the underlying `parry3d` BVH triangle mesh.
    pub fn parry_mesh(&self) -> &ParryTriMesh {
        &self.parry_mesh
    }

    /// Returns the axis-aligned `(min, max)` bounds of the mesh in `mm`.
    pub const fn bounds(&self) -> (Point3<f64>, Point3<f64>) {
        (self.bounds_min, self.bounds_max)
    }

    /// Validated signed-distance query returning `Err` on non-finite query coordinates.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in MeshSdf::try_eval: {p:?}"
            )));
        }
        Ok(self.eval(p))
    }

    /// Validated 1-Lipschitz interval query returning `Err` on non-finite or inverted AABB bounds.
    pub fn try_eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> OpResult<(f64, f64)> {
        validate_aabb(min, max)?;
        Ok(self.eval_interval(min, max))
    }

    /// Returns `true` if `p` is strictly inside or on the mesh according to `parry3d`'s `TriMeshFlags::ORIENTED` query.
    pub fn is_inside_parry(&self, p: Point3<f64>) -> bool {
        let p_f32 = Point3::new(p.x as f32, p.y as f32, p.z as f32);
        let (proj, _) = self
            .parry_mesh
            .project_local_point_and_get_location(&p_f32, true);
        proj.is_inside
    }

    /// Returns `true` if `p` is inside the mesh via majority parity over 3 deterministic skew rays
    /// accelerated by `parry3d`'s BVH with exact `f64` Möller–Trumbore intersections.
    pub fn is_inside_ray_parity(&self, p: Point3<f64>) -> bool {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return false;
        }
        // Quick exterior AABB check.
        let margin = 1e-6;
        if p.x < self.bounds_min.x - margin
            || p.x > self.bounds_max.x + margin
            || p.y < self.bounds_min.y - margin
            || p.y > self.bounds_max.y + margin
            || p.z < self.bounds_min.z - margin
            || p.z > self.bounds_max.z + margin
        {
            return false;
        }

        let p_f32 = Point3::new(p.x as f32, p.y as f32, p.z as f32);
        let mut inside_votes = 0usize;
        for raw_dir in SKEW_RAY_DIRS {
            let dir = Vector3::new(raw_dir[0], raw_dir[1], raw_dir[2]).normalize();
            let dir_f32 = Vector3::new(dir.x as f32, dir.y as f32, dir.z as f32);
            let ray_f32 = Ray::new(p_f32, dir_f32);

            let mut crossings = 0usize;
            for leaf_id in self.parry_mesh.bvh().leaves(|node: &BvhNode| {
                node.aabb()
                    .loosened(1e-3)
                    .cast_local_ray(&ray_f32, f32::MAX, true)
                    .is_some()
            }) {
                let [ia, ib, ic] = self.mesh.faces[leaf_id as usize];
                let va = self.mesh.vertices[ia].to_point3();
                let vb = self.mesh.vertices[ib].to_point3();
                let vc = self.mesh.vertices[ic].to_point3();
                if ray_intersects_triangle_f64(p, dir, va, vb, vc) {
                    crossings += 1;
                }
            }
            if crossings % 2 == 1 {
                inside_votes += 1;
            }
        }
        inside_votes >= 2
    }

    /// Computes exact `f64` closest point, distance, face index, and feature on the mesh
    /// via a single `parry3d` BVH best-first traversal with exact `f64` leaf refinement.
    fn closest_feature_f64(&self, p: Point3<f64>) -> (f64, Point3<f64>, usize, TriFeature) {
        let p_f32 = Point3::new(p.x as f32, p.y as f32, p.z as f32);
        let best = std::cell::Cell::new((f64::INFINITY, Point3::origin(), 0usize, TriFeature::Face));

        let _ = self.parry_mesh.bvh().find_best(
            f32::MAX,
            |node: &BvhNode, best_so_far: f32| {
                let d_aabb = node.aabb().distance_to_local_point(&p_f32, true);
                let slack = if best_so_far.is_finite() {
                    1e-3_f32 + best_so_far * 1e-4_f32
                } else {
                    0.0
                };
                (d_aabb - slack).max(0.0)
            },
            |leaf_id: u32, _best_so_far: f32| {
                let tri_idx = leaf_id as usize;
                let [ia, ib, ic] = self.mesh.faces[tri_idx];
                let (q, feat) = closest_point_on_triangle_f64(
                    p,
                    self.mesh.vertices[ia].to_point3(),
                    self.mesh.vertices[ib].to_point3(),
                    self.mesh.vertices[ic].to_point3(),
                );
                let d2 = (p - q).norm_squared();
                if d2 < best.get().0 {
                    best.set((d2, q, tri_idx, feat));
                }
                Some(d2.sqrt() as f32)
            },
        );

        let (best_d2, best_q, best_tri, best_feat) = best.get();
        (best_d2.sqrt(), best_q, best_tri, best_feat)
    }

    fn feature_pseudonormal(&self, tri_idx: usize, feat: TriFeature) -> Vector3<f64> {
        match feat {
            TriFeature::Face => self.face_normals[tri_idx],
            TriFeature::Edge(e) => self.edge_pseudo_normals[tri_idx][e as usize],
            TriFeature::Vertex(lv) => {
                let v_idx = self.mesh.faces[tri_idx][lv as usize];
                self.vertex_pseudo_normals[v_idx]
            }
        }
    }
}

impl ScalarField for MeshSdf {
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        let (dist, q, tri_idx, feat) = self.closest_feature_f64(p);
        if dist <= 1e-12 {
            return 0.0;
        }
        let pseudo_n = self.feature_pseudonormal(tri_idx, feat);
        let dot = (p - q).dot(&pseudo_n);
        let inside = if dot.abs() <= dist * 1e-6 {
            // Near-grazing tie-break via deterministic 3-ray parity.
            self.is_inside_ray_parity(p)
        } else {
            dot <= 0.0
        };
        if inside {
            -dist
        } else {
            dist
        }
    }
}

impl IntervalField for MeshSdf {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        eval_lipschitz_interval(self, min, max, 1.0)
    }
}

/// Signed-distance field shifted by `-offset_mm` (`inner(p) - offset_mm`),
/// expanding the zero-isosurface outward by `offset_mm` while preserving 1-Lipschitz interval bounds.
#[derive(Debug, Clone)]
pub struct OffsetSdf<F> {
    inner: F,
    offset_mm: f64,
}

impl<F> OffsetSdf<F> {
    /// Creates an offset SDF `inner(p) - offset_mm`.
    pub fn new(inner: F, offset_mm: f64) -> OpResult<Self> {
        if !offset_mm.is_finite() {
            return Err(OpError::invalid_parameter(
                "offset_mm",
                "SDF offset must be finite",
            ));
        }
        Ok(Self { inner, offset_mm })
    }

    /// Returns the underlying field.
    pub fn inner(&self) -> &F {
        &self.inner
    }

    /// Returns the outward offset in `mm`.
    pub const fn offset_mm(&self) -> f64 {
        self.offset_mm
    }
}

impl<F: ScalarField> ScalarField for OffsetSdf<F> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.inner.eval(p) - self.offset_mm
    }
}

impl<F: IntervalField> IntervalField for OffsetSdf<F> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (lo, hi) = self.inner.eval_interval(min, max);
        (lo - self.offset_mm, hi - self.offset_mm)
    }
}

#[derive(Debug, Clone)]
struct MipLevel {
    dims: [usize; 3],
    bounds: Vec<(f64, f64)>,
}

/// Pre-sampled uniform 3D trilinear signed-distance grid with a min/max mipmap pyramid
/// for `O(1)` conservative octree interval pruning.
///
/// Outside the sampled bounding box `[origin, max_point]`, evaluation smoothly extends the
/// clamped boundary value via `trilinear(clamp(p)) + dist_to_box(p)` so interval bounds
/// remain strictly sound everywhere in `R^3`.
#[derive(Debug, Clone)]
pub struct SdfGrid {
    origin: Point3<f64>,
    max_point: Point3<f64>,
    voxel_size_mm: f64,
    dims: [usize; 3],
    values: Vec<f64>,
    mipmap: Vec<MipLevel>,
}

impl SdfGrid {
    /// Samples any [`ScalarField`] on a uniform 3D grid covering `[min, max]` with spacing `voxel_size_mm`
    /// and constructs its min/max mipmap pyramid.
    pub fn from_field<F: ScalarField + ?Sized>(
        field: &F,
        min: Point3<f64>,
        max: Point3<f64>,
        voxel_size_mm: f64,
    ) -> OpResult<Self> {
        validate_aabb(min, max)?;
        if !voxel_size_mm.is_finite() || voxel_size_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "voxel_size_mm",
                "SdfGrid voxel_size_mm must be finite and > 0 mm",
            ));
        }

        let nx = ((max.x - min.x) / voxel_size_mm).ceil().max(1.0) as usize + 1;
        let ny = ((max.y - min.y) / voxel_size_mm).ceil().max(1.0) as usize + 1;
        let nz = ((max.z - min.z) / voxel_size_mm).ceil().max(1.0) as usize + 1;

        let total_nodes = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| OpError::invalid_parameter("voxel_size_mm", "grid dimensions overflow"))?;
        if total_nodes > 32_000_000 {
            return Err(OpError::invalid_parameter(
                "voxel_size_mm",
                format!("SdfGrid node count {total_nodes} exceeds 32M node safety limit"),
            ));
        }

        let max_point = Point3::new(
            min.x + (nx - 1) as f64 * voxel_size_mm,
            min.y + (ny - 1) as f64 * voxel_size_mm,
            min.z + (nz - 1) as f64 * voxel_size_mm,
        );

        let values = {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let workers = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .min(nz);
                if workers > 1 && total_nodes >= 16_384 && nz > 1 {
                    let mut buf = vec![0.0_f64; total_nodes];
                    let slice_len = nx * ny;
                    let k_per_chunk = nz.div_ceil(workers);
                    let chunk_results = std::thread::scope(|scope| {
                        let mut handles = Vec::new();
                        for (chunk_idx, chunk) in buf.chunks_mut(k_per_chunk * slice_len).enumerate()
                        {
                            let k_start = chunk_idx * k_per_chunk;
                            handles.push(scope.spawn(move || -> OpResult<()> {
                                for (local_k, k_slice) in chunk.chunks_mut(slice_len).enumerate() {
                                    let k = k_start + local_k;
                                    let z = min.z + k as f64 * voxel_size_mm;
                                    for j in 0..ny {
                                        let y = min.y + j as f64 * voxel_size_mm;
                                        let row = &mut k_slice[j * nx..(j + 1) * nx];
                                        for (i, dst) in row.iter_mut().enumerate() {
                                            let x = min.x + i as f64 * voxel_size_mm;
                                            let v = field.eval(Point3::new(x, y, z));
                                            if !v.is_finite() {
                                                return Err(OpError::SdfError(format!(
                                                    "non-finite SDF sample at grid index ({i}, {j}, {k})"
                                                )));
                                            }
                                            *dst = v;
                                        }
                                    }
                                }
                                Ok(())
                            }));
                        }
                        handles
                            .into_iter()
                            .map(|h| match h.join() {
                                Ok(res) => res,
                                Err(_) => Err(OpError::SdfError(
                                    "SdfGrid parallel sampling worker panicked".to_string(),
                                )),
                            })
                            .collect::<Vec<_>>()
                    });
                    for res in chunk_results {
                        res?;
                    }
                    buf
                } else {
                    Self::sample_sequential(field, min, voxel_size_mm, [nx, ny, nz], total_nodes)?
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                Self::sample_sequential(field, min, voxel_size_mm, [nx, ny, nz], total_nodes)?
            }
        };

        let mipmap = build_minmax_mipmap([nx, ny, nz], &values);

        Ok(Self {
            origin: min,
            max_point,
            voxel_size_mm,
            dims: [nx, ny, nz],
            values,
            mipmap,
        })
    }

    fn sample_sequential<F: ScalarField + ?Sized>(
        field: &F,
        min: Point3<f64>,
        voxel_size_mm: f64,
        dims: [usize; 3],
        total_nodes: usize,
    ) -> OpResult<Vec<f64>> {
        let [nx, ny, nz] = dims;
        let mut values = Vec::with_capacity(total_nodes);
        for k in 0..nz {
            let z = min.z + k as f64 * voxel_size_mm;
            for j in 0..ny {
                let y = min.y + j as f64 * voxel_size_mm;
                for i in 0..nx {
                    let x = min.x + i as f64 * voxel_size_mm;
                    let v = field.eval(Point3::new(x, y, z));
                    if !v.is_finite() {
                        return Err(OpError::SdfError(format!(
                            "non-finite SDF sample at grid index ({i}, {j}, {k})"
                        )));
                    }
                    values.push(v);
                }
            }
        }
        Ok(values)
    }

    /// Returns the grid minimum corner (`mm`).
    pub const fn origin(&self) -> Point3<f64> {
        self.origin
    }

    /// Returns the grid maximum corner (`mm`).
    pub const fn max_point(&self) -> Point3<f64> {
        self.max_point
    }

    /// Returns the uniform voxel spacing (`mm`).
    pub const fn voxel_size_mm(&self) -> f64 {
        self.voxel_size_mm
    }

    /// Returns the grid sample dimensions `[nx, ny, nz]`.
    pub const fn dims(&self) -> [usize; 3] {
        self.dims
    }

    /// Returns the number of min/max mipmap levels.
    pub fn mipmap_levels(&self) -> usize {
        self.mipmap.len()
    }

    #[inline]
    fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.dims[1] + j) * self.dims[0] + i
    }

    /// Evaluates clamped trilinear interpolation without exterior distance extension.
    pub fn eval_trilinear_clamped(&self, p: Point3<f64>) -> f64 {
        let [nx, ny, nz] = self.dims;
        let fx = ((p.x - self.origin.x) / self.voxel_size_mm).clamp(0.0, (nx - 1) as f64);
        let fy = ((p.y - self.origin.y) / self.voxel_size_mm).clamp(0.0, (ny - 1) as f64);
        let fz = ((p.z - self.origin.z) / self.voxel_size_mm).clamp(0.0, (nz - 1) as f64);

        let i0 = (fx.floor() as usize).min(nx - 2);
        let j0 = (fy.floor() as usize).min(ny - 2);
        let k0 = (fz.floor() as usize).min(nz - 2);
        let i1 = i0 + 1;
        let j1 = j0 + 1;
        let k1 = k0 + 1;

        let tx = fx - i0 as f64;
        let ty = fy - j0 as f64;
        let tz = fz - k0 as f64;

        let c000 = self.values[self.idx(i0, j0, k0)];
        let c100 = self.values[self.idx(i1, j0, k0)];
        let c010 = self.values[self.idx(i0, j1, k0)];
        let c110 = self.values[self.idx(i1, j1, k0)];
        let c001 = self.values[self.idx(i0, j0, k1)];
        let c101 = self.values[self.idx(i1, j0, k1)];
        let c011 = self.values[self.idx(i0, j1, k1)];
        let c111 = self.values[self.idx(i1, j1, k1)];

        let c00 = c000 + tx * (c100 - c000);
        let c10 = c010 + tx * (c110 - c010);
        let c01 = c001 + tx * (c101 - c001);
        let c11 = c011 + tx * (c111 - c011);

        let c0 = c00 + ty * (c10 - c00);
        let c1 = c01 + ty * (c11 - c01);
        c0 + tz * (c1 - c0)
    }

    fn query_mipmap_cells(&self, c_min: Point3<f64>, c_max: Point3<f64>) -> (f64, f64) {
        let [cx_max_cell, cy_max_cell, cz_max_cell] =
            [self.dims[0] - 2, self.dims[1] - 2, self.dims[2] - 2];
        let x0 = ((c_min.x - self.origin.x) / self.voxel_size_mm)
            .floor()
            .clamp(0.0, cx_max_cell as f64) as usize;
        let x1 = ((c_max.x - self.origin.x) / self.voxel_size_mm)
            .floor()
            .clamp(0.0, cx_max_cell as f64) as usize;
        let y0 = ((c_min.y - self.origin.y) / self.voxel_size_mm)
            .floor()
            .clamp(0.0, cy_max_cell as f64) as usize;
        let y1 = ((c_max.y - self.origin.y) / self.voxel_size_mm)
            .floor()
            .clamp(0.0, cy_max_cell as f64) as usize;
        let z0 = ((c_min.z - self.origin.z) / self.voxel_size_mm)
            .floor()
            .clamp(0.0, cz_max_cell as f64) as usize;
        let z1 = ((c_max.z - self.origin.z) / self.voxel_size_mm)
            .floor()
            .clamp(0.0, cz_max_cell as f64) as usize;

        let mut level = 0usize;
        while level + 1 < self.mipmap.len()
            && (((x1 >> level) - (x0 >> level)) > 2
                || ((y1 >> level) - (y0 >> level)) > 2
                || ((z1 >> level) - (z0 >> level)) > 2)
        {
            level += 1;
        }

        let mip = &self.mipmap[level];
        let [mx, my, mz] = mip.dims;
        let bx0 = (x0 >> level).min(mx - 1);
        let bx1 = (x1 >> level).min(mx - 1);
        let by0 = (y0 >> level).min(my - 1);
        let by1 = (y1 >> level).min(my - 1);
        let bz0 = (z0 >> level).min(mz - 1);
        let bz1 = (z1 >> level).min(mz - 1);

        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for bz in bz0..=bz1 {
            for by in by0..=by1 {
                for bx in bx0..=bx1 {
                    let (b_lo, b_hi) = mip.bounds[(bz * my + by) * mx + bx];
                    lo = lo.min(b_lo);
                    hi = hi.max(b_hi);
                }
            }
        }
        (lo, hi)
    }
}

impl ScalarField for SdfGrid {
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        let p_clamped = Point3::new(
            p.x.clamp(self.origin.x, self.max_point.x),
            p.y.clamp(self.origin.y, self.max_point.y),
            p.z.clamp(self.origin.z, self.max_point.z),
        );
        let base = self.eval_trilinear_clamped(p_clamped);
        let ext = (p - p_clamped).norm();
        base + ext
    }
}

impl IntervalField for SdfGrid {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if !min.coords.iter().all(|v| v.is_finite()) || !max.coords.iter().all(|v| v.is_finite()) {
            return (f64::NAN, f64::NAN);
        }
        let bmin = Point3::new(min.x.min(max.x), min.y.min(max.y), min.z.min(max.z));
        let bmax = Point3::new(min.x.max(max.x), min.y.max(max.y), min.z.max(max.z));

        let c_min = Point3::new(
            bmin.x.clamp(self.origin.x, self.max_point.x),
            bmin.y.clamp(self.origin.y, self.max_point.y),
            bmin.z.clamp(self.origin.z, self.max_point.z),
        );
        let c_max = Point3::new(
            bmax.x.clamp(self.origin.x, self.max_point.x),
            bmax.y.clamp(self.origin.y, self.max_point.y),
            bmax.z.clamp(self.origin.z, self.max_point.z),
        );

        let (lo_grid, hi_grid) = self.query_mipmap_cells(c_min, c_max);

        let mut ext_min2 = 0.0;
        let mut ext_max2 = 0.0;
        for axis in 0..3 {
            let g_lo = self.origin[axis];
            let g_hi = self.max_point[axis];
            let a = bmin[axis];
            let b = bmax[axis];
            if b < g_lo {
                let d_near = g_lo - b;
                let d_far = g_lo - a;
                ext_min2 += d_near * d_near;
                ext_max2 += d_far * d_far;
            } else if a > g_hi {
                let d_near = a - g_hi;
                let d_far = b - g_hi;
                ext_min2 += d_near * d_near;
                ext_max2 += d_far * d_far;
            } else {
                let far = (g_lo - a).max(b - g_hi).max(0.0);
                ext_max2 += far * far;
            }
        }
        (lo_grid + ext_min2.sqrt(), hi_grid + ext_max2.sqrt())
    }
}

/// Coupled rectified-limb and socket-inner signed distance fields sharing one BVH.
///
/// Both fields obey `< 0` inside, `0` on surface, `> 0` outside, and satisfy:
/// `limb_sdf.eval(p) - socket_inner_sdf.eval(p) == total_offset_mm`
/// where `total_offset_mm = liner_thickness_mm + interface.nominal_radial_clearance_mm`.
#[derive(Debug, Clone)]
pub struct CoupledSdfs {
    pub limb_sdf: Arc<MeshSdf>,
    pub socket_inner_sdf: OffsetSdf<Arc<MeshSdf>>,
    pub liner_thickness_mm: f64,
    pub interface: LinerSocketInterface,
    pub total_offset_mm: f64,
}

impl CoupledSdfs {
    /// Returns the liner outer boundary SDF (`limb_sdf - liner_thickness_mm`).
    pub fn liner_outer_sdf(&self) -> OffsetSdf<Arc<MeshSdf>> {
        OffsetSdf {
            inner: Arc::clone(&self.limb_sdf),
            offset_mm: self.liner_thickness_mm,
        }
    }

    /// Evaluates the closed liner wall region SDF (`<= 0` between `limb_sdf == 0` and `liner_outer == 0`).
    #[inline]
    pub fn eval_liner_shell(&self, p: Point3<f64>) -> f64 {
        let d = self.limb_sdf.eval(p);
        (-d).max(d - self.liner_thickness_mm)
    }

    /// Pre-samples `limb_sdf` onto a trilinear mipmap [`SdfGrid`] padded by `padding_mm`.
    pub fn sample_limb_grid(&self, padding_mm: f64, voxel_size_mm: f64) -> OpResult<SdfGrid> {
        self.sample_field_grid(&*self.limb_sdf, padding_mm, voxel_size_mm)
    }

    /// Pre-samples `socket_inner_sdf` onto a trilinear mipmap [`SdfGrid`] padded by `padding_mm`.
    pub fn sample_socket_inner_grid(
        &self,
        padding_mm: f64,
        voxel_size_mm: f64,
    ) -> OpResult<SdfGrid> {
        self.sample_field_grid(&self.socket_inner_sdf, padding_mm, voxel_size_mm)
    }

    fn sample_field_grid<F: ScalarField>(
        &self,
        field: &F,
        padding_mm: f64,
        voxel_size_mm: f64,
    ) -> OpResult<SdfGrid> {
        if !padding_mm.is_finite() || padding_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "padding_mm",
                "SdfGrid padding must be finite and >= 0 mm",
            ));
        }
        let (bmin, bmax) = self.limb_sdf.bounds();
        let pad = padding_mm + self.total_offset_mm;
        let g_min = Point3::new(bmin.x - pad, bmin.y - pad, bmin.z - pad);
        let g_max = Point3::new(bmax.x + pad, bmax.y + pad, bmax.z + pad);
        SdfGrid::from_field(field, g_min, g_max, voxel_size_mm)
    }
}

/// Builds coupled `limb_sdf` and `socket_inner_sdf` from a rectified watertight limb mesh,
/// nominal liner thickness (`mm`), and [`LinerSocketInterface`].
pub fn build_coupled_liner_socket_sdfs(
    rectified: &TriMesh,
    thickness_mm: f64,
    iface: &LinerSocketInterface,
) -> OpResult<CoupledSdfs> {
    let total_offset_mm = iface.total_socket_inner_offset_mm(thickness_mm)?;
    let limb_sdf = Arc::new(MeshSdf::try_new(rectified)?);
    let socket_inner_sdf = OffsetSdf::new(Arc::clone(&limb_sdf), total_offset_mm)?;
    Ok(CoupledSdfs {
        limb_sdf,
        socket_inner_sdf,
        liner_thickness_mm: thickness_mm,
        interface: *iface,
        total_offset_mm,
    })
}

/// Extracts the zero-isosurface 2D contour of `field` at slice height `z_mm`
/// using an [`IntervalField`]-pruned quadtree with cached grid-node evaluations
/// and secant + bisection root refinement, returning its [`SliceSummary`].
pub fn measure_sdf_slice_z<F: IntervalField + ?Sized>(
    field: &F,
    min_xy: [f64; 2],
    max_xy: [f64; 2],
    z_mm: f64,
    step_mm: f64,
) -> OpResult<SliceSummary> {
    if !z_mm.is_finite()
        || !step_mm.is_finite()
        || step_mm <= 0.0
        || !min_xy[0].is_finite()
        || !min_xy[1].is_finite()
        || !max_xy[0].is_finite()
        || !max_xy[1].is_finite()
        || min_xy[0] >= max_xy[0]
        || min_xy[1] >= max_xy[1]
    {
        return Err(OpError::invalid_parameter(
            "slice_bounds",
            "slice XY bounds, z_mm, and step_mm must be finite with min < max and step_mm > 0",
        ));
    }

    let nx_cells = ((max_xy[0] - min_xy[0]) / step_mm).ceil().max(2.0) as usize;
    let ny_cells = ((max_xy[1] - min_xy[1]) / step_mm).ceil().max(2.0) as usize;
    if nx_cells > 2048 || ny_cells > 2048 {
        return Err(OpError::invalid_parameter(
            "step_mm",
            "SDF slice grid resolution exceeds 2048x2048 limit",
        ));
    }
    let dx = (max_xy[0] - min_xy[0]) / nx_cells as f64;
    let dy = (max_xy[1] - min_xy[1]) / ny_cells as f64;

    let mut node_cache: HashMap<(usize, usize), f64> = HashMap::new();
    let mut eval_node = |ix: usize, iy: usize| -> OpResult<f64> {
        if let Some(&v) = node_cache.get(&(ix, iy)) {
            return Ok(v);
        }
        let x = min_xy[0] + ix as f64 * dx;
        let y = min_xy[1] + iy as f64 * dy;
        let v = field.eval(Point3::new(x, y, z_mm));
        if !v.is_finite() {
            return Err(OpError::SdfError(format!(
                "non-finite SDF value at slice ({x}, {y}, {z_mm})"
            )));
        }
        node_cache.insert((ix, iy), v);
        Ok(v)
    };

    let refine_edge = |p0: [f64; 2], v0: f64, p1: [f64; 2], v1: f64| -> Vec2 {
        let mut a = p0;
        let mut fa = v0;
        let mut b = p1;
        let mut fb = v1;
        if (fa - fb).abs() > 1e-12 {
            let t0 = (-fa / (fb - fa)).clamp(0.0, 1.0);
            let xm = a[0] + t0 * (b[0] - a[0]);
            let ym = a[1] + t0 * (b[1] - a[1]);
            let fm = field.eval(Point3::new(xm, ym, z_mm));
            if fm.abs() <= 1e-3 {
                return Vec2::new(xm, ym);
            }
            if (fa <= 0.0) == (fm <= 0.0) {
                a = [xm, ym];
                fa = fm;
            } else {
                b = [xm, ym];
                fb = fm;
            }
        }
        for _ in 0..3 {
            let xm = 0.5 * (a[0] + b[0]);
            let ym = 0.5 * (a[1] + b[1]);
            let fm = field.eval(Point3::new(xm, ym, z_mm));
            if (fa <= 0.0) == (fm <= 0.0) {
                a = [xm, ym];
                fa = fm;
            } else {
                b = [xm, ym];
                fb = fm;
            }
        }
        let t = if (fb - fa).abs() > 1e-12 {
            (-fa / (fb - fa)).clamp(0.0, 1.0)
        } else {
            0.5
        };
        Vec2::new(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
    };

    let mut pts = Vec::new();
    let mut stack = vec![(0usize, 0usize, nx_cells, ny_cells)];

    while let Some((ix0, iy0, ix1, iy1)) = stack.pop() {
        let x0 = min_xy[0] + ix0 as f64 * dx;
        let y0 = min_xy[1] + iy0 as f64 * dy;
        let x1 = min_xy[0] + ix1 as f64 * dx;
        let y1 = min_xy[1] + iy1 as f64 * dy;

        let (lo, hi) = field.eval_interval(Point3::new(x0, y0, z_mm), Point3::new(x1, y1, z_mm));
        if !lo.is_finite() || !hi.is_finite() {
            return Err(OpError::SdfError(format!(
                "non-finite SDF interval at slice z={z_mm} box=[({x0}, {y0}), ({x1}, {y1})]"
            )));
        }
        if lo > 0.0 || hi < 0.0 {
            continue;
        }

        let span_x = ix1 - ix0;
        let span_y = iy1 - iy0;
        if span_x <= 1 && span_y <= 1 {
            let v00 = eval_node(ix0, iy0)?;
            let v10 = eval_node(ix1, iy0)?;
            let v11 = eval_node(ix1, iy1)?;
            let v01 = eval_node(ix0, iy1)?;
            for (pa, va, pb, vb) in [
                ([x0, y0], v00, [x1, y0], v10),
                ([x1, y0], v10, [x1, y1], v11),
                ([x1, y1], v11, [x0, y1], v01),
                ([x0, y1], v01, [x0, y0], v00),
            ] {
                if (va <= 0.0) != (vb <= 0.0) {
                    pts.push(refine_edge(pa, va, pb, vb));
                }
            }
            continue;
        }

        let ixm = ix0 + span_x / 2;
        let iym = iy0 + span_y / 2;
        match (span_x > 1, span_y > 1) {
            (true, true) => {
                stack.push((ix0, iy0, ixm, iym));
                stack.push((ixm, iy0, ix1, iym));
                stack.push((ix0, iym, ixm, iy1));
                stack.push((ixm, iym, ix1, iy1));
            }
            (true, false) => {
                stack.push((ix0, iy0, ixm, iy1));
                stack.push((ixm, iy0, ix1, iy1));
            }
            (false, true) => {
                stack.push((ix0, iy0, ix1, iym));
                stack.push((ix0, iym, ix1, iy1));
            }
            (false, false) => unreachable!(),
        }
    }

    if pts.len() < 3 {
        return Ok(SliceSummary {
            z_mm,
            taut_circumference_mm: 0.0,
            hull_area_mm2: 0.0,
            points: 0,
            depth_from_anchor_mm: 0.0,
        });
    }

    let hull = math3d::convex_hull_2d(&pts);
    Ok(SliceSummary {
        z_mm,
        taut_circumference_mm: math3d::polygon_perimeter_2d(&hull, true),
        hull_area_mm2: math3d::polygon_area_2d(&hull),
        points: pts.len(),
        depth_from_anchor_mm: 0.0,
    })
}

/// Measures SDF zero-isosurface cross-sectional circumferences downward from `anchor_z_mm`
/// in `slice_step_mm` increments up to `max_depth_mm`.
pub fn measure_sdf_circumferences<F: IntervalField + ?Sized>(
    field: &F,
    bounds_min: Point3<f64>,
    bounds_max: Point3<f64>,
    anchor_z_mm: f64,
    slice_step_mm: f64,
    max_depth_mm: f64,
    grid_step_mm: f64,
) -> OpResult<Vec<SliceSummary>> {
    validate_aabb(bounds_min, bounds_max)?;
    if !anchor_z_mm.is_finite()
        || !slice_step_mm.is_finite()
        || slice_step_mm <= 0.0
        || !max_depth_mm.is_finite()
        || max_depth_mm < 0.0
    {
        return Err(OpError::invalid_parameter(
            "slice_step_mm",
            "anchor_z_mm, slice_step_mm > 0, and max_depth_mm >= 0 must be finite",
        ));
    }

    let min_xy = [bounds_min.x, bounds_min.y];
    let max_xy = [bounds_max.x, bounds_max.y];
    let mut results = Vec::new();
    let mut depth = 0.0;
    while depth <= max_depth_mm + 1e-9 {
        let z = anchor_z_mm - depth;
        if z < bounds_min.z || z > bounds_max.z {
            depth += slice_step_mm;
            continue;
        }
        let mut sl = measure_sdf_slice_z(field, min_xy, max_xy, z, grid_step_mm)?;
        if sl.points >= 6 {
            sl.depth_from_anchor_mm = depth;
            results.push(sl);
        }
        depth += slice_step_mm;
    }
    Ok(results)
}

fn build_minmax_mipmap(dims: [usize; 3], values: &[f64]) -> Vec<MipLevel> {
    let [nx, ny, nz] = dims;
    let cx = nx - 1;
    let cy = ny - 1;
    let cz = nz - 1;
    let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;

    let mut level0 = Vec::with_capacity(cx * cy * cz);
    for k in 0..cz {
        for j in 0..cy {
            for i in 0..cx {
                let corners = [
                    values[idx(i, j, k)],
                    values[idx(i + 1, j, k)],
                    values[idx(i, j + 1, k)],
                    values[idx(i + 1, j + 1, k)],
                    values[idx(i, j, k + 1)],
                    values[idx(i + 1, j, k + 1)],
                    values[idx(i, j + 1, k + 1)],
                    values[idx(i + 1, j + 1, k + 1)],
                ];
                let lo = corners.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                level0.push((lo, hi));
            }
        }
    }

    let mut levels = vec![MipLevel {
        dims: [cx, cy, cz],
        bounds: level0,
    }];

    loop {
        let prev = levels.last().expect("at least level 0 exists");
        let [px, py, pz] = prev.dims;
        if px == 1 && py == 1 && pz == 1 {
            break;
        }
        let nx_l = px.div_ceil(2);
        let ny_l = py.div_ceil(2);
        let nz_l = pz.div_ceil(2);
        let mut next_bounds = Vec::with_capacity(nx_l * ny_l * nz_l);

        for kz in 0..nz_l {
            let z_start = kz * 2;
            let z_end = (z_start + 2).min(pz);
            for ky in 0..ny_l {
                let y_start = ky * 2;
                let y_end = (y_start + 2).min(py);
                for kx in 0..nx_l {
                    let x_start = kx * 2;
                    let x_end = (x_start + 2).min(px);
                    let mut lo = f64::INFINITY;
                    let mut hi = f64::NEG_INFINITY;
                    for sz in z_start..z_end {
                        for sy in y_start..y_end {
                            for sx in x_start..x_end {
                                let (c_lo, c_hi) = prev.bounds[(sz * py + sy) * px + sx];
                                lo = lo.min(c_lo);
                                hi = hi.max(c_hi);
                            }
                        }
                    }
                    next_bounds.push((lo, hi));
                }
            }
        }

        levels.push(MipLevel {
            dims: [nx_l, ny_l, nz_l],
            bounds: next_bounds,
        });
    }

    levels
}

#[allow(clippy::type_complexity)]
fn compute_pseudonormals_f64(
    mesh: &TriMesh,
) -> OpResult<(Vec<Vector3<f64>>, Vec<[Vector3<f64>; 3]>, Vec<Vector3<f64>>)> {
    let n_verts = mesh.vertices.len();
    let n_faces = mesh.faces.len();
    let mut face_normals = Vec::with_capacity(n_faces);
    let mut vertex_acc = vec![Vector3::<f64>::zeros(); n_verts];
    let mut edge_faces: HashMap<(usize, usize), Vec<usize>> =
        HashMap::with_capacity(n_faces * 2);

    for (fi, &[ia, ib, ic]) in mesh.faces.iter().enumerate() {
        let a = mesh.vertices[ia].to_point3();
        let b = mesh.vertices[ib].to_point3();
        let c = mesh.vertices[ic].to_point3();
        let ab = b - a;
        let ac = c - a;
        let raw_n = ab.cross(&ac);
        let norm = raw_n.norm();
        if norm <= 1e-12 || !norm.is_finite() {
            return Err(OpError::NonManifoldMesh(format!(
                "degenerate face {fi} during MeshSdf pseudo-normal build"
            )));
        }
        let unit_n = raw_n / norm;
        face_normals.push(unit_n);

        // Angle-weighted vertex pseudo-normals (Baerentzen & Aanaes 2005).
        let corners = [(ia, b - a, c - a), (ib, c - b, a - b), (ic, a - c, b - c)];
        for (v_idx, e1, e2) in corners {
            let sin_a = e1.cross(&e2).norm();
            let cos_a = e1.dot(&e2);
            let angle = sin_a.atan2(cos_a);
            vertex_acc[v_idx] += unit_n * angle;
        }

        for (u, v) in [(ia, ib), (ib, ic), (ic, ia)] {
            let key = if u < v { (u, v) } else { (v, u) };
            edge_faces.entry(key).or_default().push(fi);
        }
    }

    let mut edge_pseudo_normals = vec![[Vector3::<f64>::zeros(); 3]; n_faces];
    for (fi, &[ia, ib, ic]) in mesh.faces.iter().enumerate() {
        for (e_slot, (u, v)) in [(0, (ia, ib)), (1, (ib, ic)), (2, (ic, ia))] {
            let key = if u < v { (u, v) } else { (v, u) };
            let incident = edge_faces.get(&key).ok_or_else(|| {
                OpError::NonManifoldMesh(format!("missing edge {key:?} in MeshSdf"))
            })?;
            let mut sum_n = Vector3::<f64>::zeros();
            for &fj in incident {
                sum_n += face_normals[fj];
            }
            let n_len = sum_n.norm();
            edge_pseudo_normals[fi][e_slot] = if n_len > 1e-12 {
                sum_n / n_len
            } else {
                face_normals[fi]
            };
        }
    }

    let mut vertex_pseudo_normals = Vec::with_capacity(n_verts);
    for (vi, acc) in vertex_acc.into_iter().enumerate() {
        let len = acc.norm();
        if len <= 1e-12 || !len.is_finite() {
            return Err(OpError::NonManifoldMesh(format!(
                "zero-length vertex pseudo-normal at vertex {vi}"
            )));
        }
        vertex_pseudo_normals.push(acc / len);
    }

    Ok((face_normals, edge_pseudo_normals, vertex_pseudo_normals))
}

#[inline]
fn closest_point_on_triangle_f64(
    p: Point3<f64>,
    a: Point3<f64>,
    b: Point3<f64>,
    c: Point3<f64>,
) -> (Point3<f64>, TriFeature) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;

    let d1 = ab.dot(&ap);
    let d2 = ac.dot(&ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, TriFeature::Vertex(0));
    }

    let bp = p - b;
    let d3 = ab.dot(&bp);
    let d4 = ac.dot(&bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, TriFeature::Vertex(1));
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v, TriFeature::Edge(0));
    }

    let cp = p - c;
    let d5 = ab.dot(&cp);
    let d6 = ac.dot(&cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, TriFeature::Vertex(2));
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w, TriFeature::Edge(2));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, TriFeature::Edge(1));
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (a + ab * v + ac * w, TriFeature::Face)
}

#[inline]
fn ray_intersects_triangle_f64(
    origin: Point3<f64>,
    dir: Vector3<f64>,
    a: Point3<f64>,
    b: Point3<f64>,
    c: Point3<f64>,
) -> bool {
    let e1 = b - a;
    let e2 = c - a;
    let pvec = dir.cross(&e2);
    let det = e1.dot(&pvec);
    if det.abs() < 1e-14 {
        return false;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - a;
    let u = tvec.dot(&pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let qvec = tvec.cross(&e1);
    let v = dir.dot(&qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return false;
    }
    let t = e2.dot(&qvec) * inv_det;
    t > 1e-9
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use op_core::{DeterministicRng, Tri, Vec3};

    use super::*;
    use crate::synthetic::generate_transtibial_limb;

    fn make_frustum_mesh(
        z_min: f64,
        z_max: f64,
        r_bottom: f64,
        r_top: f64,
        n_rings: usize,
        n_seg: usize,
    ) -> TriMesh {
        let mut vertices = Vec::new();
        let mut faces: Vec<Tri> = Vec::new();

        for r in 0..=n_rings {
            let t = r as f64 / n_rings as f64;
            let z = z_min + t * (z_max - z_min);
            let rad = r_bottom + t * (r_top - r_bottom);
            for s in 0..n_seg {
                let theta = 2.0 * PI * (s as f64) / (n_seg as f64);
                vertices.push(Vec3::new(rad * theta.cos(), rad * theta.sin(), z));
            }
        }
        for r in 0..n_rings {
            for s in 0..n_seg {
                let sn = (s + 1) % n_seg;
                let a = r * n_seg + s;
                let b = r * n_seg + sn;
                let c = (r + 1) * n_seg + sn;
                let d = (r + 1) * n_seg + s;
                faces.push([a, b, c]);
                faces.push([a, c, d]);
            }
        }

        let bottom_center = vertices.len();
        vertices.push(Vec3::new(0.0, 0.0, z_min));
        for s in 0..n_seg {
            let sn = (s + 1) % n_seg;
            faces.push([bottom_center, sn, s]);
        }

        let top_center = vertices.len();
        vertices.push(Vec3::new(0.0, 0.0, z_max));
        let top_ring = n_rings * n_seg;
        for s in 0..n_seg {
            let sn = (s + 1) % n_seg;
            faces.push([top_center, top_ring + s, top_ring + sn]);
        }

        TriMesh::try_new(vertices, faces).expect("valid closed frustum mesh")
    }

    fn assert_interval_soundness_for<F: IntervalField>(
        field: &F,
        region_min: Point3<f64>,
        region_max: Point3<f64>,
        seed: u64,
    ) {
        let mut rng = DeterministicRng::new(seed);
        for _ in 0..48 {
            let x0 = rng.range_f64(region_min.x, region_max.x - 1.0);
            let y0 = rng.range_f64(region_min.y, region_max.y - 1.0);
            let z0 = rng.range_f64(region_min.z, region_max.z - 1.0);
            let dx = rng.range_f64(0.5, 22.0);
            let dy = rng.range_f64(0.5, 22.0);
            let dz = rng.range_f64(0.5, 22.0);
            let min = Point3::new(x0, y0, z0);
            let max = Point3::new(x0 + dx, y0 + dy, z0 + dz);
            let (lo, hi) = field.eval_interval(min, max);
            assert!(lo <= hi, "inverted interval ({lo}, {hi})");

            for _ in 0..24 {
                let p = Point3::new(
                    rng.range_f64(min.x, max.x),
                    rng.range_f64(min.y, max.y),
                    rng.range_f64(min.z, max.z),
                );
                let v = field.eval(p);
                assert!(
                    v >= lo - 1e-11 && v <= hi + 1e-11,
                    "interval [{lo}, {hi}] failed to bound {v} at {p:?}"
                );
            }
        }
    }

    #[test]
    fn sign_consistency_pseudonormal_parry_and_ray_parity() {
        let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 40, 56, 42)
            .expect("TT limb should generate");
        let sdf = MeshSdf::try_new(&tt.mesh).expect("MeshSdf should build");
        let (bmin, bmax) = sdf.bounds();

        let mut rng = DeterministicRng::new(0x5DF0_0001);
        let mut inside_count = 0usize;
        let mut outside_count = 0usize;

        for _ in 0..250 {
            let p = Point3::new(
                rng.range_f64(bmin.x - 15.0, bmax.x + 15.0),
                rng.range_f64(bmin.y - 15.0, bmax.y + 15.0),
                rng.range_f64(bmin.z - 15.0, bmax.z + 15.0),
            );
            let d = sdf.eval(p);
            if d.abs() < 1e-3 {
                continue;
            }
            let sdf_inside = d < 0.0;
            let ray_inside = sdf.is_inside_ray_parity(p);
            let parry_inside = sdf.is_inside_parry(p);

            assert_eq!(
                sdf_inside, ray_inside,
                "MeshSdf sign disagrees with 3-ray parity at {p:?} (d={d})"
            );
            assert_eq!(
                sdf_inside, parry_inside,
                "MeshSdf sign disagrees with parry3d ORIENTED at {p:?} (d={d})"
            );
            if sdf_inside {
                inside_count += 1;
            } else {
                outside_count += 1;
            }
        }
        assert!(inside_count > 20 && outside_count > 20);

        // Also check points right near edges and vertices on an analytical cylinder.
        let cyl = make_frustum_mesh(-50.0, 50.0, 35.0, 35.0, 10, 32);
        let cyl_sdf = MeshSdf::try_new(&cyl).expect("cylinder MeshSdf");
        assert!(cyl_sdf.eval(Point3::new(0.0, 0.0, 0.0)) < -34.0);
        assert!(cyl_sdf.eval(Point3::new(45.0, 0.0, 0.0)) > 9.5);
        // Near top rim edge:
        assert!(cyl_sdf.eval(Point3::new(34.5, 0.0, 49.5)) < 0.0);
        assert!(cyl_sdf.eval(Point3::new(35.5, 0.0, 50.5)) > 0.0);
    }

    #[test]
    fn lipschitz_interval_soundness_mesh_sdf_and_sdf_grid() {
        let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 32, 48, 7)
            .expect("TT limb should generate");
        let iface = LinerSocketInterface::default();
        let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 6.0, &iface)
            .expect("coupled SDFs should build");

        let (bmin, bmax) = coupled.limb_sdf.bounds();
        let region_min = Point3::new(bmin.x - 15.0, bmin.y - 15.0, bmin.z - 15.0);
        let region_max = Point3::new(bmax.x + 15.0, bmax.y + 15.0, bmax.z + 15.0);

        assert_interval_soundness_for(&coupled.limb_sdf, region_min, region_max, 0x5DF0_0002);
        assert_interval_soundness_for(
            &coupled.socket_inner_sdf,
            region_min,
            region_max,
            0x5DF0_0003,
        );

        // Pre-sampled SdfGrid with mipmap bounds (including queries that straddle/leave the grid).
        let grid = coupled
            .sample_limb_grid(8.0, 8.0)
            .expect("SdfGrid should build");
        assert!(grid.mipmap_levels() >= 3);
        let grid_region_min = Point3::new(
            grid.origin().x - 12.0,
            grid.origin().y - 12.0,
            grid.origin().z - 12.0,
        );
        let grid_region_max = Point3::new(
            grid.max_point().x + 12.0,
            grid.max_point().y + 12.0,
            grid.max_point().z + 12.0,
        );
        assert_interval_soundness_for(&grid, grid_region_min, grid_region_max, 0x5DF0_0004);

        // Tightness sanity check: a small interior box should produce a tighter interval than the root mipmap.
        let root_iv = grid.eval_interval(grid.origin(), grid.max_point());
        let small_iv = grid.eval_interval(Point3::new(-4.0, -4.0, -50.0), Point3::new(4.0, 4.0, -42.0));
        assert!(
            (small_iv.1 - small_iv.0) < (root_iv.1 - root_iv.0) * 0.5,
            "mipmap did not tighten interval: small={small_iv:?} vs root={root_iv:?}"
        );
    }

    #[test]
    fn coupled_liner_socket_offset_thickness_and_error_cases() {
        let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 32, 48, 99)
            .expect("TT limb should generate");
        let iface = LinerSocketInterface::default();
        let thickness = 6.0;
        let expected_offset = thickness + iface.nominal_radial_clearance_mm;

        let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, thickness, &iface)
            .expect("coupled SDFs should build");
        assert!((coupled.total_offset_mm - expected_offset).abs() < 1e-12);

        let mut rng = DeterministicRng::new(0x5DF0_0005);
        let (bmin, bmax) = coupled.limb_sdf.bounds();
        for _ in 0..100 {
            let p = Point3::new(
                rng.range_f64(bmin.x - 20.0, bmax.x + 20.0),
                rng.range_f64(bmin.y - 20.0, bmax.y + 20.0),
                rng.range_f64(bmin.z - 20.0, bmax.z + 20.0),
            );
            let d_limb = coupled.limb_sdf.eval(p);
            let d_sock = coupled.socket_inner_sdf.eval(p);
            assert!(
                ((d_limb - d_sock) - expected_offset).abs() < 1e-12,
                "offset mismatch: limb={d_limb}, socket={d_sock}, expected={expected_offset}"
            );
        }

        // Verify shell SDF is negative inside the liner thickness band and positive outside.
        let v_on_limb = tt.mesh.vertices[0].to_point3();
        assert!(coupled.limb_sdf.eval(v_on_limb).abs() < 1e-9);
        assert!((coupled.socket_inner_sdf.eval(v_on_limb) + expected_offset).abs() < 1e-9);
        assert!(coupled.eval_liner_shell(v_on_limb).abs() < 1e-9);

        // Error checks: no silent fallbacks.
        assert!(matches!(
            build_coupled_liner_socket_sdfs(&tt.mesh, 0.0, &iface),
            Err(OpError::InvalidParameter { .. })
        ));
        assert!(matches!(
            build_coupled_liner_socket_sdfs(&tt.mesh, f64::NAN, &iface),
            Err(OpError::InvalidParameter { .. })
        ));

        let mut bad_iface = iface;
        bad_iface.nominal_radial_clearance_mm = 0.05;
        assert!(matches!(
            build_coupled_liner_socket_sdfs(&tt.mesh, thickness, &bad_iface),
            Err(OpError::InvalidParameter { .. })
        ));

        // Open mesh (drop one face) must fail with NonManifoldMesh.
        let mut open_mesh = tt.mesh.clone();
        open_mesh.faces.pop();
        assert!(matches!(
            MeshSdf::try_new(&open_mesh),
            Err(OpError::NonManifoldMesh(_))
        ));

        // Inverted winding mesh must fail with InvalidGeometry.
        let mut inverted = tt.mesh.clone();
        for f in &mut inverted.faces {
            f.swap(1, 2);
        }
        assert!(matches!(
            MeshSdf::try_new(&inverted),
            Err(OpError::InvalidGeometry(_))
        ));

        // Non-finite query errors cleanly.
        assert!(matches!(
            coupled
                .limb_sdf
                .try_eval(Point3::new(f64::NAN, 0.0, 0.0)),
            Err(OpError::SdfError(_))
        ));
    }

    #[test]
    fn slice_circumferences_at_10mm_intervals_match_ground_truth() {
        // 1. Analytical ground truth: linear tapered frustum R(z) from 32 mm at z = -150 to 48 mm at z = 10.
        let z0 = -150.0;
        let z1 = 10.0;
        let r0 = 32.0;
        let r1 = 48.0;
        let slope: f64 = (r1 - r0) / (z1 - z0);
        let cos_alpha = 1.0 / (1.0 + slope * slope).sqrt();
        let frustum = make_frustum_mesh(z0, z1, r0, r1, 32, 96);

        let iface = LinerSocketInterface::default();
        let thickness = 6.0;
        let coupled = build_coupled_liner_socket_sdfs(&frustum, thickness, &iface)
            .expect("frustum coupled SDFs");

        let mut z = -140.0;
        let mut checked_analytical = 0usize;
        while z <= 0.0 {
            let t = (z - z0) / (z1 - z0);
            let r_exact = r0 + t * (r1 - r0);
            let c_exact = 2.0 * PI * r_exact;

            let sl_limb = measure_sdf_slice_z(
                &*coupled.limb_sdf,
                [-70.0, -70.0],
                [70.0, 70.0],
                z,
                2.0,
            )
            .expect("frustum limb slice");
            assert!(
                (sl_limb.taut_circumference_mm - c_exact).abs() < 0.45,
                "z={z}: SDF circumference {} vs analytical {c_exact}",
                sl_limb.taut_circumference_mm
            );

            // Normal offset d expands horizontal radius by d / cos(alpha).
            let r_sock_exact = r_exact + coupled.total_offset_mm / cos_alpha;
            let c_sock_exact = 2.0 * PI * r_sock_exact;
            let sl_sock = measure_sdf_slice_z(
                &coupled.socket_inner_sdf,
                [-70.0, -70.0],
                [70.0, 70.0],
                z,
                2.0,
            )
            .expect("frustum socket slice");
            assert!(
                (sl_sock.taut_circumference_mm - c_sock_exact).abs() < 0.5,
                "z={z}: socket SDF circumference {} vs analytical {c_sock_exact}",
                sl_sock.taut_circumference_mm
            );

            checked_analytical += 1;
            z += 10.0;
        }
        assert_eq!(checked_analytical, 15);

        // 2. Synthetic transtibial limb at 10 mm Z intervals vs TriMesh::slice_z ground truth.
        let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 48, 72, 42)
            .expect("TT limb should generate");
        let tt_coupled = build_coupled_liner_socket_sdfs(&tt.mesh, thickness, &iface)
            .expect("TT coupled SDFs");
        let (bmin, bmax) = tt_coupled.limb_sdf.bounds();
        let pad = tt_coupled.total_offset_mm + 8.0;
        let s_min = Point3::new(bmin.x - pad, bmin.y - pad, bmin.z - pad);
        let s_max = Point3::new(bmax.x + pad, bmax.y + pad, bmax.z + pad);

        let sdf_slices = measure_sdf_circumferences(
            &*tt_coupled.limb_sdf,
            s_min,
            s_max,
            0.0,
            10.0,
            150.0,
            2.0,
        )
        .expect("TT SDF 10mm slices");
        let sock_slices = measure_sdf_circumferences(
            &tt_coupled.socket_inner_sdf,
            s_min,
            s_max,
            0.0,
            10.0,
            150.0,
            2.0,
        )
        .expect("TT socket SDF 10mm slices");

        assert_eq!(sdf_slices.len(), 16);
        assert_eq!(sock_slices.len(), 16);

        let min_radial_circ_gain = 2.0 * PI * tt_coupled.total_offset_mm;
        for (sl_sdf, sl_sock) in sdf_slices.iter().zip(&sock_slices) {
            let sl_mesh = tt.mesh.slice_z(sl_sdf.z_mm);
            let err_mm = (sl_sdf.taut_circumference_mm - sl_mesh.taut_circumference_mm).abs();
            assert!(
                err_mm < 0.75,
                "TT z={}: SDF girth {:.3} vs mesh girth {:.3} (err={err_mm:.3} mm)",
                sl_sdf.z_mm,
                sl_sdf.taut_circumference_mm,
                sl_mesh.taut_circumference_mm
            );
            let gain = sl_sock.taut_circumference_mm - sl_sdf.taut_circumference_mm;
            assert!(
                gain >= min_radial_circ_gain - 0.6,
                "TT z={}: socket girth gain {gain:.3} < expected >= {min_radial_circ_gain:.3}",
                sl_sdf.z_mm
            );
        }
    }
}
