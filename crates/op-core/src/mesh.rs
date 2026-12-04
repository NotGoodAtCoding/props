//! Core triangle mesh representation, `nalgebra` bridges, binary/ASCII STL I/O, topology, geodesics, and slicing.

use std::cmp::Ordering;
use std::collections::{BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque};

use bytemuck::cast_slice;
use nalgebra::Point3;
use serde::{Deserialize, Serialize};

use crate::error::{OpError, OpResult};
pub use crate::stl::{read_stl_bytes, try_write_binary_stl_bytes, write_binary_stl_bytes};
use crate::units::math3d;
use crate::units::{Vec2, Vec3};

/// Indexed triangle face `(a, b, c)`.
pub type Tri = [usize; 3];

/// Canonical undirected edge key `(min(u, v), max(u, v))`.
#[inline]
pub const fn undirected_edge_key(u: usize, v: usize) -> (usize, usize) {
    if u < v {
        (u, v)
    } else {
        (v, u)
    }
}

/// Edge topology summary for manifoldness and watertightness verification.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct EdgeTopology {
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub winding_mismatches: usize,
    pub degenerate_faces: usize,
}

/// Cross-sectional Z-slice taut-tape measurement.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct SliceSummary {
    pub z_mm: f64,
    pub taut_circumference_mm: f64,
    pub hull_area_mm2: f64,
    pub points: usize,
    pub depth_from_anchor_mm: f64,
}

/// Lightweight indexed triangle mesh (`mm`, right-handed Z-up) with geometric, topological, and `nalgebra` helpers.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct TriMesh {
    pub vertices: Vec<Vec3>,
    #[cfg_attr(feature = "openapi", schema(value_type = Vec<Vec<usize>>))]
    pub faces: Vec<Tri>,
}

#[derive(Debug, Clone, Copy)]
struct HeapItem {
    dist: f64,
    idx: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.idx == other.idx && self.dist.to_bits() == other.dist.to_bits()
    }
}

impl Eq for HeapItem {}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl TriMesh {
    /// Creates a new mesh from vertices and indexed triangle faces.
    pub fn new(vertices: Vec<Vec3>, faces: Vec<Tri>) -> Self {
        Self { vertices, faces }
    }

    /// Creates and validates a mesh, rejecting empty geometry, non-finite coordinates, or out-of-bounds indices.
    pub fn try_new(vertices: Vec<Vec3>, faces: Vec<Tri>) -> OpResult<Self> {
        let mesh = Self { vertices, faces };
        mesh.validate()?;
        Ok(mesh)
    }

    /// Validates that the mesh is non-empty, has finite vertex coordinates, and all face indices are in bounds.
    pub fn validate(&self) -> OpResult<()> {
        if self.vertices.is_empty() || self.faces.is_empty() {
            return Err(OpError::InvalidGeometry(
                "mesh must contain at least one vertex and one face".to_string(),
            ));
        }
        for (i, v) in self.vertices.iter().enumerate() {
            if !v.is_finite() {
                return Err(OpError::InvalidGeometry(format!(
                    "vertex {i} has non-finite coordinates: {v:?}"
                )));
            }
        }
        let n_verts = self.vertices.len();
        for (f_idx, &[a, b, c]) in self.faces.iter().enumerate() {
            if a >= n_verts || b >= n_verts || c >= n_verts {
                return Err(OpError::InvalidGeometry(format!(
                    "face {f_idx} references out-of-bounds vertex index [{a}, {b}, {c}] (len={n_verts})"
                )));
            }
        }
        Ok(())
    }

    /// Constructs a validated `TriMesh` from `nalgebra::Point3<f64>` vertices.
    pub fn from_nalgebra_points(points: &[Point3<f64>], faces: Vec<Tri>) -> OpResult<Self> {
        let vertices: Vec<Vec3> = points.iter().copied().map(Vec3::from_point3).collect();
        Self::try_new(vertices, faces)
    }

    /// Copies mesh vertices into a `Vec<nalgebra::Point3<f64>>`.
    pub fn to_nalgebra_points(&self) -> Vec<Point3<f64>> {
        self.iter_points().collect()
    }

    /// Iterates over mesh vertices as `nalgebra::Point3<f64>` without allocating.
    #[inline]
    pub fn iter_points(&self) -> impl Iterator<Item = Point3<f64>> + '_ {
        self.vertices.iter().copied().map(Vec3::to_point3)
    }

    /// Returns vertex `idx` as a `nalgebra::Point3<f64>`, or an error if out of bounds.
    #[inline]
    pub fn point(&self, idx: usize) -> OpResult<Point3<f64>> {
        self.vertices
            .get(idx)
            .copied()
            .map(Vec3::to_point3)
            .ok_or_else(|| {
                OpError::InvalidGeometry(format!(
                    "vertex index {idx} out of bounds (len={})",
                    self.vertices.len()
                ))
            })
    }

    /// Zero-copy view of vertices as `&[[f64; 3]]` via `bytemuck`.
    #[inline]
    pub fn vertices_as_arrays(&self) -> &[[f64; 3]] {
        cast_slice(&self.vertices)
    }

    /// Returns axis-aligned `(min, max)` bounds.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        if self.vertices.is_empty() {
            return (Vec3::default(), Vec3::default());
        }
        let mut min_v = self.vertices[0];
        let mut max_v = self.vertices[0];
        for &v in &self.vertices[1..] {
            min_v.x = min_v.x.min(v.x);
            min_v.y = min_v.y.min(v.y);
            min_v.z = min_v.z.min(v.z);
            max_v.x = max_v.x.max(v.x);
            max_v.y = max_v.y.max(v.y);
            max_v.z = max_v.z.max(v.z);
        }
        (min_v, max_v)
    }

    /// Returns validated axis-aligned `(min, max)` bounds as `nalgebra::Point3<f64>`.
    pub fn bounds_points(&self) -> OpResult<(Point3<f64>, Point3<f64>)> {
        if self.vertices.is_empty() {
            return Err(OpError::InvalidGeometry(
                "cannot compute bounds of empty mesh".to_string(),
            ));
        }
        let (min_v, max_v) = self.bounds();
        Ok((min_v.to_point3(), max_v.to_point3()))
    }

    /// Returns the arithmetic vertex centroid.
    pub fn centroid(&self) -> Vec3 {
        if self.vertices.is_empty() {
            return Vec3::default();
        }
        let inv = 1.0 / self.vertices.len() as f64;
        let mut sum = Vec3::default();
        for &v in &self.vertices {
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
        }
        math3d::v_scale(sum, inv)
    }

    /// Computes unit face normals.
    pub fn face_normals(&self) -> Vec<Vec3> {
        let fallback = Vec3::new(0.0, 0.0, 1.0);
        self.faces
            .iter()
            .map(|&[a, b, c]| {
                let n = math3d::v_cross(
                    math3d::v_sub(self.vertices[b], self.vertices[a]),
                    math3d::v_sub(self.vertices[c], self.vertices[a]),
                );
                math3d::v_unit(n, fallback)
            })
            .collect()
    }

    /// Computes area-weighted unit vertex normals.
    pub fn vertex_normals(&self) -> Vec<Vec3> {
        let mut acc = vec![Vec3::default(); self.vertices.len()];
        for &[a, b, c] in &self.faces {
            let fn_vec = math3d::v_cross(
                math3d::v_sub(self.vertices[b], self.vertices[a]),
                math3d::v_sub(self.vertices[c], self.vertices[a]),
            );
            for idx in [a, b, c] {
                acc[idx] = math3d::v_add(acc[idx], fn_vec);
            }
        }
        let fallback = Vec3::new(0.0, 0.0, 1.0);
        acc.into_iter()
            .map(|n| math3d::v_unit(n, fallback))
            .collect()
    }

    /// Computes signed mesh volume in `mm^3` (positive for outward-wound closed solids).
    pub fn signed_volume(&self) -> f64 {
        let mut total = 0.0;
        for &[a, b, c] in &self.faces {
            total += math3d::v_dot(
                self.vertices[a],
                math3d::v_cross(self.vertices[b], self.vertices[c]),
            );
        }
        total / 6.0
    }

    /// Audits half-edge consistency, boundaries, non-manifold edges, and degenerate triangles.
    pub fn edge_topology(&self) -> EdgeTopology {
        if self.faces.is_empty() || self.vertices.is_empty() {
            return EdgeTopology {
                boundary_edges: 0,
                non_manifold_edges: 0,
                winding_mismatches: 0,
                degenerate_faces: 0,
            };
        }

        let n_verts = self.vertices.len();
        let mut counts = vec![0usize; n_verts];
        let mut degenerate = 0usize;

        for &[a, b, c] in &self.faces {
            if a == b || b == c || c == a {
                degenerate += 1;
            } else {
                let area2 = math3d::v_norm(math3d::v_cross(
                    math3d::v_sub(self.vertices[b], self.vertices[a]),
                    math3d::v_sub(self.vertices[c], self.vertices[a]),
                ));
                if area2 < 1e-12 {
                    degenerate += 1;
                }
            }
            counts[a.min(b)] += 1;
            counts[b.min(c)] += 1;
            counts[c.min(a)] += 1;
        }

        let mut offsets = Vec::with_capacity(n_verts + 1);
        let mut sum = 0usize;
        offsets.push(0);
        for &c in &counts {
            sum += c;
            offsets.push(sum);
        }

        let mut cursors = offsets[..n_verts].to_vec();
        let mut entries = vec![(0usize, 0u8); sum];
        for &[a, b, c] in &self.faces {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let lo = u.min(v);
                let hi = u.max(v);
                let dir = if u == v {
                    2
                } else if u < v {
                    0
                } else {
                    1
                };
                let pos = cursors[lo];
                cursors[lo] = pos + 1;
                entries[pos] = (hi, dir);
            }
        }

        let mut boundary_edges = 0usize;
        let mut non_manifold_edges = 0usize;
        let mut winding_mismatches = 0usize;

        for lo in 0..n_verts {
            let bucket = &mut entries[offsets[lo]..offsets[lo + 1]];
            if bucket.is_empty() {
                continue;
            }
            bucket.sort_unstable();
            let mut idx = 0usize;
            while idx < bucket.len() {
                let hi = bucket[idx].0;
                let mut fwd = 0usize;
                let mut rev = 0usize;
                let mut self_cnt = 0usize;
                while idx < bucket.len() && bucket[idx].0 == hi {
                    match bucket[idx].1 {
                        0 => fwd += 1,
                        1 => rev += 1,
                        _ => self_cnt += 1,
                    }
                    idx += 1;
                }
                let total = fwd + rev + self_cnt;
                if total > 2 {
                    non_manifold_edges += 1;
                }
                if hi == lo {
                    if self_cnt > 1 {
                        winding_mismatches += 1;
                    }
                } else {
                    if fwd > 1 {
                        winding_mismatches += 1;
                    }
                    if rev > 1 {
                        winding_mismatches += 1;
                    }
                    if fwd == 1 && rev == 0 {
                        boundary_edges += 1;
                    }
                    if rev == 1 && fwd == 0 {
                        boundary_edges += 1;
                    }
                }
            }
        }

        EdgeTopology {
            boundary_edges,
            non_manifold_edges,
            winding_mismatches,
            degenerate_faces: degenerate,
        }
    }

    /// Returns `true` if the mesh is a closed, consistently wound 2-manifold with no degenerate faces.
    pub fn is_watertight_manifold(&self) -> bool {
        if self.faces.is_empty() {
            return false;
        }
        let topo = self.edge_topology();
        topo.boundary_edges == 0
            && topo.non_manifold_edges == 0
            && topo.winding_mismatches == 0
            && topo.degenerate_faces == 0
    }

    /// Verifies watertightness and returns a descriptive [`OpError::NonManifoldMesh`] on failure.
    pub fn ensure_watertight_manifold(&self) -> OpResult<()> {
        self.validate()?;
        let topo = self.edge_topology();
        if topo.boundary_edges > 0
            || topo.non_manifold_edges > 0
            || topo.winding_mismatches > 0
            || topo.degenerate_faces > 0
        {
            return Err(OpError::NonManifoldMesh(format!(
                "boundary_edges={}, non_manifold_edges={}, winding_mismatches={}, degenerate_faces={}",
                topo.boundary_edges,
                topo.non_manifold_edges,
                topo.winding_mismatches,
                topo.degenerate_faces
            )));
        }
        Ok(())
    }

    /// Extracts ordered closed vertex loops along mesh boundaries deterministically.
    pub fn boundary_loops(&self) -> Vec<Vec<usize>> {
        let mut half_edges: HashSet<(usize, usize)> = HashSet::with_capacity(self.faces.len() * 3);
        for &[a, b, c] in &self.faces {
            half_edges.insert((a, b));
            half_edges.insert((b, c));
            half_edges.insert((c, a));
        }

        let mut next_map: HashMap<usize, Vec<usize>> = HashMap::new();
        for &(u, v) in &half_edges {
            if !half_edges.contains(&(v, u)) {
                next_map.entry(u).or_default().push(v);
            }
        }
        let mut starts: Vec<usize> = next_map.keys().copied().collect();
        starts.sort_unstable();
        for targets in next_map.values_mut() {
            targets.sort_unstable();
        }

        let mut visited_edges: HashSet<(usize, usize)> = HashSet::new();
        let mut loops: Vec<Vec<usize>> = Vec::new();
        for start in starts {
            let targets = next_map.get(&start).cloned().unwrap_or_default();
            for nxt in targets {
                if visited_edges.contains(&(start, nxt)) {
                    continue;
                }
                let mut lp = vec![start];
                let mut u = start;
                let mut v = nxt;
                while !visited_edges.contains(&(u, v)) {
                    visited_edges.insert((u, v));
                    if v == start {
                        break;
                    }
                    lp.push(v);
                    let next_cand = next_map.get(&v).and_then(|cands| {
                        cands
                            .iter()
                            .copied()
                            .find(|&w| !visited_edges.contains(&(v, w)))
                    });
                    match next_cand {
                        Some(w) => {
                            u = v;
                            v = w;
                        }
                        None => break,
                    }
                }
                if lp.len() >= 3 {
                    loops.push(lp);
                }
            }
        }
        loops
    }

    /// Returns face-connected vertex components sorted largest-first.
    pub fn connected_components(&self) -> Vec<Vec<usize>> {
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); self.vertices.len()];
        for &[a, b, c] in &self.faces {
            adj[a].push(b);
            adj[a].push(c);
            adj[b].push(a);
            adj[b].push(c);
            adj[c].push(a);
            adj[c].push(b);
        }

        let mut seen = vec![false; self.vertices.len()];
        let mut comps: Vec<Vec<usize>> = Vec::new();
        for i in 0..self.vertices.len() {
            if seen[i] || adj[i].is_empty() {
                continue;
            }
            let mut q = VecDeque::new();
            q.push_back(i);
            seen[i] = true;
            let mut comp = Vec::new();
            while let Some(u) = q.pop_front() {
                comp.push(u);
                for &w in &adj[u] {
                    if !seen[w] {
                        seen[w] = true;
                        q.push_back(w);
                    }
                }
            }
            comps.push(comp);
        }
        comps.sort_by_key(|c| std::cmp::Reverse(c.len()));
        comps
    }

    /// Extracts a compacted submesh keeping triangles whose vertices are all in `keep_vertices`.
    pub fn submesh_from_vertices(&self, keep_vertices: &[usize]) -> Self {
        let keep_set: HashSet<usize> = keep_vertices.iter().copied().collect();
        let mut remap: HashMap<usize, usize> = HashMap::with_capacity(keep_set.len());
        let mut new_verts = Vec::with_capacity(keep_set.len());
        let mut new_faces = Vec::new();

        for &[a, b, c] in &self.faces {
            if keep_set.contains(&a) && keep_set.contains(&b) && keep_set.contains(&c) {
                let mut tri = [0usize; 3];
                for (slot, old_idx) in [a, b, c].into_iter().enumerate() {
                    let next_id = new_verts.len();
                    let mapped = *remap.entry(old_idx).or_insert_with(|| {
                        new_verts.push(self.vertices[old_idx]);
                        next_id
                    });
                    tri[slot] = mapped;
                }
                new_faces.push(tri);
            }
        }
        Self::new(new_verts, new_faces)
    }

    /// Computes multi-source Dijkstra geodesic edge distances on this mesh.
    pub fn geodesic_distances(&self, seeds: &[usize]) -> Vec<f64> {
        let n = self.vertices.len();
        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut seen_edge: HashSet<(usize, usize)> = HashSet::with_capacity(self.faces.len() * 2);
        for &[a, b, c] in &self.faces {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                if seen_edge.insert(key) {
                    let w = math3d::v_dist(self.vertices[u], self.vertices[v]);
                    adj[u].push((v, w));
                    adj[v].push((u, w));
                }
            }
        }

        let mut dist = vec![f64::INFINITY; n];
        let mut pq = BinaryHeap::new();
        for &s in seeds {
            if s < n && dist[s] > 0.0 {
                dist[s] = 0.0;
                pq.push(HeapItem { dist: 0.0, idx: s });
            }
        }

        while let Some(HeapItem { dist: d, idx: u }) = pq.pop() {
            if d > dist[u] {
                continue;
            }
            for &(v, w) in &adj[u] {
                let nd = d + w;
                if nd < dist[v] {
                    dist[v] = nd;
                    pq.push(HeapItem { dist: nd, idx: v });
                }
            }
        }
        dist
    }

    /// Finds the vertex index closest to `point`.
    pub fn nearest_vertex(&self, point: Vec3) -> usize {
        let mut best_i = 0;
        let mut best_d2 = f64::INFINITY;
        for (i, &v) in self.vertices.iter().enumerate() {
            let dx = v.x - point.x;
            let dy = v.y - point.y;
            let dz = v.z - point.z;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best_d2 {
                best_d2 = d2;
                best_i = i;
            }
        }
        best_i
    }

    /// Finds the vertex index closest to `point` (`nalgebra::Point3<f64>`), returning an error on empty mesh.
    pub fn nearest_vertex_point(&self, point: Point3<f64>) -> OpResult<usize> {
        if self.vertices.is_empty() {
            return Err(OpError::InvalidGeometry(
                "cannot find nearest vertex on empty mesh".to_string(),
            ));
        }
        Ok(self.nearest_vertex(Vec3::from_point3(point)))
    }

    /// Slices the mesh with plane `z = z_height` and computes taut-tape hull perimeter and area.
    pub fn slice_z(&self, z_height: f64) -> SliceSummary {
        let mut pts: Vec<Vec2> = Vec::new();
        for &[a, b, c] in &self.faces {
            let va = self.vertices[a];
            let vb = self.vertices[b];
            let vc = self.vertices[c];
            let zmin = va.z.min(vb.z).min(vc.z);
            let zmax = va.z.max(vb.z).max(vc.z);
            if zmax < z_height || zmin > z_height {
                continue;
            }
            for (p0, p1) in [(va, vb), (vb, vc), (vc, va)] {
                let dz0 = p0.z - z_height;
                let dz1 = p1.z - z_height;
                if (dz0 <= 0.0 && 0.0 <= dz1) || (dz1 <= 0.0 && 0.0 <= dz0) {
                    let denom = p1.z - p0.z;
                    if denom.abs() < 1e-12 {
                        continue;
                    }
                    let t = (z_height - p0.z) / denom;
                    if (0.0..=1.0).contains(&t) {
                        pts.push(Vec2::new(
                            p0.x + t * (p1.x - p0.x),
                            p0.y + t * (p1.y - p0.y),
                        ));
                    }
                }
            }
        }
        if pts.len() < 3 {
            return SliceSummary {
                z_mm: z_height,
                taut_circumference_mm: 0.0,
                hull_area_mm2: 0.0,
                points: 0,
                depth_from_anchor_mm: 0.0,
            };
        }
        let hull = math3d::convex_hull_2d(&pts);
        SliceSummary {
            z_mm: z_height,
            taut_circumference_mm: math3d::polygon_perimeter_2d(&hull, true),
            hull_area_mm2: math3d::polygon_area_2d(&hull),
            points: pts.len(),
            depth_from_anchor_mm: 0.0,
        }
    }

    /// Returns deterministic ordered one-ring neighbor sets per vertex.
    pub fn vertex_adjacency(&self) -> Vec<BTreeSet<usize>> {
        let mut adj = vec![BTreeSet::new(); self.vertices.len()];
        for &[a, b, c] in &self.faces {
            adj[a].insert(b);
            adj[a].insert(c);
            adj[b].insert(a);
            adj[b].insert(c);
            adj[c].insert(a);
            adj[c].insert(b);
        }
        adj
    }

    /// Returns a copy of this mesh with `f` applied to every vertex.
    pub fn transformed<F>(&self, f: F) -> Self
    where
        F: Fn(Vec3) -> Vec3,
    {
        Self::new(
            self.vertices.iter().copied().map(f).collect(),
            self.faces.clone(),
        )
    }
}
