//! BVH-accelerated mesh signed distance fields and constant-offset wrappers.

use std::collections::HashMap;

use nalgebra::{Point3, Vector3};
use op_core::{
    eval_lipschitz_interval, math3d, undirected_edge_key, validate_aabb, IntervalField, OpError,
    OpResult, ScalarField, TriMesh, Vec3,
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
        bvh_closest_feature_f64(&self.mesh, &self.parry_mesh, p)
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

/// BVH-accelerated closest-point and signed-distance surface query supporting both
/// closed watertight meshes (via [`MeshSdf`]) and open-cuff surface scans.
pub(crate) struct BvhSurfaceQuery {
    inner: BvhSurfaceKind,
}

enum BvhSurfaceKind {
    Watertight(MeshSdf),
    Open {
        mesh: TriMesh,
        parry_mesh: ParryTriMesh,
        face_normals: Vec<Vector3<f64>>,
        vertex_normals: Vec<Vec3>,
    },
}

fn bvh_closest_feature_f64(
    mesh: &TriMesh,
    parry_mesh: &ParryTriMesh,
    p: Point3<f64>,
) -> (f64, Point3<f64>, usize, TriFeature) {
    let p_f32 = Point3::new(p.x as f32, p.y as f32, p.z as f32);
    let best = std::cell::Cell::new((f64::INFINITY, Point3::origin(), 0usize, TriFeature::Face));

    let _ = parry_mesh.bvh().find_best(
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
            let [ia, ib, ic] = mesh.faces[tri_idx];
            let (q, feat) = closest_point_on_triangle_f64(
                p,
                mesh.vertices[ia].to_point3(),
                mesh.vertices[ib].to_point3(),
                mesh.vertices[ic].to_point3(),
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

impl BvhSurfaceQuery {
    pub(crate) fn try_new(mesh: &TriMesh) -> OpResult<Self> {
        mesh.validate()?;
        if let Ok(sdf) = MeshSdf::try_new(mesh) {
            return Ok(Self {
                inner: BvhSurfaceKind::Watertight(sdf),
            });
        }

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
        let parry_mesh = ParryTriMesh::new(parry_vertices, parry_indices)
            .map_err(|err| OpError::SdfError(format!("parry3d TriMesh build failed: {err}")))?;
        let face_normals = mesh
            .face_normals()
            .into_iter()
            .map(|n| n.to_vector3())
            .collect();
        let vertex_normals = mesh.vertex_normals();

        Ok(Self {
            inner: BvhSurfaceKind::Open {
                mesh: mesh.clone(),
                parry_mesh,
                face_normals,
                vertex_normals,
            },
        })
    }

    #[inline]
    pub(crate) fn closest_point(&self, p: Vec3) -> (Vec3, Vec3, f64) {
        let pt = p.to_point3();
        match &self.inner {
            BvhSurfaceKind::Watertight(sdf) => {
                let (dist, q, tri_idx, feat) = sdf.closest_feature_f64(pt);
                let n = sdf.feature_pseudonormal(tri_idx, feat);
                (Vec3::from_point3(q), Vec3::from_vector3(n), dist)
            }
            BvhSurfaceKind::Open {
                mesh,
                parry_mesh,
                face_normals,
                vertex_normals,
            } => {
                let (dist, q, tri_idx, feat) = bvh_closest_feature_f64(mesh, parry_mesh, pt);
                let n = match feat {
                    TriFeature::Face | TriFeature::Edge(_) => {
                        Vec3::from_vector3(face_normals[tri_idx])
                    }
                    TriFeature::Vertex(lv) => vertex_normals[mesh.faces[tri_idx][lv as usize]],
                };
                (Vec3::from_point3(q), n, dist)
            }
        }
    }

    /// Signed distance (`< 0` inside, `> 0` outside).
    #[inline]
    pub(crate) fn signed_distance(&self, p: Vec3) -> f64 {
        match &self.inner {
            BvhSurfaceKind::Watertight(sdf) => sdf.eval(p.to_point3()),
            BvhSurfaceKind::Open { .. } => {
                let (q, n, dist) = self.closest_point(p);
                if dist <= 1e-12 {
                    0.0
                } else if math3d::v_dot(math3d::v_sub(p, q), n) <= 0.0 {
                    -dist
                } else {
                    dist
                }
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
    pub(super) inner: F,
    pub(super) offset_mm: f64,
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
            edge_faces.entry(undirected_edge_key(u, v)).or_default().push(fi);
        }
    }

    let mut edge_pseudo_normals = vec![[Vector3::<f64>::zeros(); 3]; n_faces];
    for (fi, &[ia, ib, ic]) in mesh.faces.iter().enumerate() {
        for (e_slot, (u, v)) in [(0, (ia, ib)), (1, (ib, ic)), (2, (ic, ia))] {
            let key = undirected_edge_key(u, v);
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
