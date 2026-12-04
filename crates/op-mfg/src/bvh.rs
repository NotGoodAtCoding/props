//! Deterministic flat-array AABB BVH over mesh triangles (pure Rust, WASM-safe).

use op_core::{math3d, TriMesh, Vec3};

#[derive(Debug, Clone, Copy)]
pub(crate) struct TriGeom {
    pub(crate) verts: [usize; 3],
    pub(crate) v0: Vec3,
    pub(crate) v1: Vec3,
    pub(crate) v2: Vec3,
    pub(crate) normal: Vec3,
    pub(crate) centroid: Vec3,
    pub(crate) area: f64,
    pub(crate) bmin: Vec3,
    pub(crate) bmax: Vec3,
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

/// Deterministic flat-array AABB BVH over mesh triangles.
pub(crate) struct TriBvh {
    tris: Vec<TriGeom>,
    order: Vec<usize>,
    nodes: Vec<BvhNode>,
}

impl TriBvh {
    pub(crate) fn build(mesh: &TriMesh) -> Self {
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

    #[inline]
    pub(crate) fn tris(&self) -> &[TriGeom] {
        &self.tris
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
        let mid_rel = len / 2;
        slice.select_nth_unstable_by(mid_rel, |&ia, &ib| {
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

        let mid = start + mid_rel;
        nodes.push(BvhNode {
            bmin,
            bmax,
            kind: BvhNodeKind::Leaf { start, len: 0 },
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
            (origin.x, inv_dir.x, bmin.x - 1e-5, bmax.x + 1e-5),
            (origin.y, inv_dir.y, bmin.y - 1e-5, bmax.y + 1e-5),
            (origin.z, inv_dir.z, bmin.z - 1e-5, bmax.z + 1e-5),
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
    fn ray_tri_intersect(
        origin: Vec3,
        dir: Vec3,
        t: &TriGeom,
        det_tol: f64,
        uv_tol: f64,
        min_t: f64,
    ) -> Option<f64> {
        let e1 = math3d::v_sub(t.v1, t.v0);
        let e2 = math3d::v_sub(t.v2, t.v0);
        let pvec = math3d::v_cross(dir, e2);
        let det = math3d::v_dot(e1, pvec);
        if det.abs() < det_tol {
            return None;
        }
        let inv_det = 1.0 / det;
        let tvec = math3d::v_sub(origin, t.v0);
        let u = math3d::v_dot(tvec, pvec) * inv_det;
        if u < -uv_tol || u > 1.0 + uv_tol {
            return None;
        }
        let qvec = math3d::v_cross(tvec, e1);
        let v = math3d::v_dot(dir, qvec) * inv_det;
        if v < -uv_tol || u + v > 1.0 + uv_tol {
            return None;
        }
        let dist = math3d::v_dot(e2, qvec) * inv_det;
        if dist > min_t {
            Some(dist)
        } else {
            None
        }
    }

    /// Finds the nearest exit hit distance `t > 1e-4` along `dir` where the hit triangle's
    /// outward normal has `dot(hit_normal, dir) >= min_exit_dot`, optionally skipping triangles
    /// sharing a vertex with `ignore_verts`.
    pub(crate) fn first_exit_hit(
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
        let mut stack = Vec::with_capacity(64);
        stack.push(0);

        while let Some(node_idx) = stack.pop() {
            let node = &self.nodes[node_idx];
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
                        if let Some(t) =
                            Self::ray_tri_intersect(origin, dir, tri, 1e-12, 1e-6, 1e-5)
                        {
                            if t > 1e-4 && t < best_t {
                                best_t = t;
                            }
                        }
                    }
                }
                BvhNodeKind::Internal { left, right } => {
                    stack.push(left);
                    stack.push(right);
                }
            }
        }
        if best_t.is_finite() {
            Some(best_t)
        } else {
            None
        }
    }

    /// Returns the furthest hit distance `t > 1e-4` along `(origin, dir)`, or `0.0` if unhit.
    pub(crate) fn ray_max_t(&self, origin: Vec3, dir: Vec3) -> f64 {
        if self.nodes.is_empty() {
            return 0.0;
        }
        let inv_dir = Vec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
        let mut max_t = 0.0_f64;
        let mut stack = Vec::with_capacity(64);
        stack.push(0);

        while let Some(node_idx) = stack.pop() {
            let node = &self.nodes[node_idx];
            if !Self::ray_hits_aabb(origin, inv_dir, node.bmin, node.bmax, f64::INFINITY) {
                continue;
            }
            match node.kind {
                BvhNodeKind::Leaf { start, len } => {
                    for &tri_idx in &self.order[start..start + len] {
                        if let Some(t) = Self::ray_tri_intersect(
                            origin,
                            dir,
                            &self.tris[tri_idx],
                            1e-9,
                            1e-5,
                            1e-4,
                        ) {
                            max_t = max_t.max(t);
                        }
                    }
                }
                BvhNodeKind::Internal { left, right } => {
                    stack.push(left);
                    stack.push(right);
                }
            }
        }
        max_t
    }

    /// Collects sorted Z coordinates where a vertical `+Z` line at `(x, y)` intersects the mesh.
    pub(crate) fn z_crossings(&self, x: f64, y: f64, out: &mut Vec<f64>) {
        out.clear();
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = Vec::with_capacity(64);
        stack.push(0);

        while let Some(node_idx) = stack.pop() {
            let node = &self.nodes[node_idx];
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
                    stack.push(left);
                    stack.push(right);
                }
            }
        }
        out.sort_by(|a, b| a.total_cmp(b));
    }
}
