//! Structured radial-extruded P1 tetrahedral liner meshing without external TetGen dependencies.
//!
//! Each surface triangle on the rectified limb mesh is extruded across `num_layers` (typically 2–3)
//! concentric prism layers and split into 3 conforming, positively-oriented `Tet4` elements using
//! Dompierre's minimum-global-vertex-index diagonal rule so adjacent prisms always match across
//! shared quad faces.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use nalgebra::{Point3, Vector3};
use op_core::{OpError, OpResult, ScalarField, Tri, TriMesh, Vec3};
use op_fem_core::{tet4_det_jacobian, FemElement, FemMesh};
use op_rectify::CoupledSdfs;
use serde::{Deserialize, Serialize};

/// Configuration for structured radial extrusion of a prosthetic liner volume mesh.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RadialExtrusionConfig {
    /// Number of radial prism layers (`2..=3` typical, valid `1..=16`).
    pub num_layers: usize,
    /// Optional explicit liner wall thickness (`mm`). Defaults to `coupled.liner_thickness_mm`.
    pub thickness_mm: Option<f64>,
    /// Optional upper Z cutoff (`mm`) to extract an open-top cup liner below the proximal trimline.
    pub proximal_trim_z_mm: Option<f64>,
    /// Optional lower Z cutoff (`mm`).
    pub distal_trim_z_mm: Option<f64>,
    /// If `true`, omit planar horizontal end-cap triangles (`|n_z| > 0.98`) so a capped cylinder
    /// extrudes cleanly into an open-ended cylindrical sleeve.
    pub skip_planar_caps: bool,
}

impl Default for RadialExtrusionConfig {
    fn default() -> Self {
        Self {
            num_layers: 2,
            thickness_mm: None,
            proximal_trim_z_mm: None,
            distal_trim_z_mm: None,
            skip_planar_caps: false,
        }
    }
}

impl RadialExtrusionConfig {
    /// Validates extrusion parameters.
    pub fn validate(&self) -> OpResult<()> {
        if self.num_layers == 0 || self.num_layers > 16 {
            return Err(OpError::invalid_parameter(
                "num_layers",
                format!("num_layers must be in 1..=16 (got {})", self.num_layers),
            ));
        }
        if let Some(t) = self.thickness_mm {
            if !t.is_finite() || t <= 0.0 {
                return Err(OpError::invalid_parameter(
                    "thickness_mm",
                    format!("liner thickness must be finite and > 0 mm (got {t})"),
                ));
            }
        }
        if let Some(z_hi) = self.proximal_trim_z_mm {
            if !z_hi.is_finite() {
                return Err(OpError::invalid_parameter(
                    "proximal_trim_z_mm",
                    "proximal_trim_z_mm must be finite",
                ));
            }
        }
        if let Some(z_lo) = self.distal_trim_z_mm {
            if !z_lo.is_finite() {
                return Err(OpError::invalid_parameter(
                    "distal_trim_z_mm",
                    "distal_trim_z_mm must be finite",
                ));
            }
        }
        if let (Some(z_lo), Some(z_hi)) = (self.distal_trim_z_mm, self.proximal_trim_z_mm) {
            if z_lo >= z_hi {
                return Err(OpError::invalid_parameter(
                    "trim_z",
                    format!("distal_trim_z_mm ({z_lo}) must be < proximal_trim_z_mm ({z_hi})"),
                ));
            }
        }
        Ok(())
    }
}

/// Structured radial-extruded P1 tetrahedral mesh of a compliant prosthetic liner.
///
/// Nodes are laid out deterministically by layer:
/// `node(layer, base_idx) = layer * nodes_per_layer + base_idx` for `layer in 0..=num_layers`.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtrudedLinerMesh {
    /// Validated all-`Tet4` finite element mesh (`mm`, Z-up).
    pub fem_mesh: FemMesh,
    /// Number of radial prism layers (`>= 1`).
    pub num_layers: usize,
    /// Number of vertices in each radial surface layer.
    pub nodes_per_layer: usize,
    /// Extruded wall thickness (`mm`).
    pub thickness_mm: f64,
    /// Base surface triangle connectivity indexed into `0..nodes_per_layer`.
    pub base_tris: Vec<[usize; 3]>,
    /// Global node indices on the inner (limb-facing) surface (`layer = 0`).
    pub inner_nodes: Vec<usize>,
    /// Global node indices on the outer (socket-facing) surface (`layer = num_layers`).
    pub outer_nodes: Vec<usize>,
    /// Lumped tributary surface area per inner surface vertex (`mm^2`).
    pub inner_nodal_areas: Vec<f64>,
    /// Unit outward surface normal per inner surface vertex.
    pub inner_normals: Vec<Vector3<f64>>,
    /// Lumped tributary surface area per outer surface vertex (`mm^2`).
    pub outer_nodal_areas: Vec<f64>,
    /// Unit outward surface normal per outer surface vertex.
    pub outer_normals: Vec<Vector3<f64>>,
    /// Base surface vertex indices (`0..nodes_per_layer`) lying on open boundary edges.
    pub rim_base_indices: Vec<usize>,
}

impl ExtrudedLinerMesh {
    /// Returns the global node index at `(layer, base_idx)`.
    #[inline]
    pub fn node_at(&self, layer: usize, base_idx: usize) -> OpResult<usize> {
        if layer > self.num_layers {
            return Err(OpError::invalid_parameter(
                "layer",
                format!("layer {layer} out of range 0..={}", self.num_layers),
            ));
        }
        if base_idx >= self.nodes_per_layer {
            return Err(OpError::invalid_parameter(
                "base_idx",
                format!(
                    "base vertex index {base_idx} out of range 0..{}",
                    self.nodes_per_layer
                ),
            ));
        }
        Ok(layer * self.nodes_per_layer + base_idx)
    }

    /// Returns the radial layer index `0..num_layers` containing `elem_id`.
    #[inline]
    pub fn layer_of_element(&self, elem_id: usize) -> OpResult<usize> {
        let tets_per_layer = self.base_tris.len() * 3;
        if elem_id >= self.fem_mesh.num_elements() || tets_per_layer == 0 {
            return Err(OpError::invalid_parameter(
                "elem_id",
                format!(
                    "element index {elem_id} out of range 0..{}",
                    self.fem_mesh.num_elements()
                ),
            ));
        }
        Ok(elem_id / tets_per_layer)
    }

    /// Computes the reference centroid (`mm`) of element `elem_id`.
    pub fn element_centroid(&self, elem_id: usize) -> OpResult<Point3<f64>> {
        let elem = self.fem_mesh.elements.get(elem_id).ok_or_else(|| {
            OpError::invalid_parameter(
                "elem_id",
                format!(
                    "element index {elem_id} out of range 0..{}",
                    self.fem_mesh.num_elements()
                ),
            )
        })?;
        let mut sum = Vector3::zeros();
        let nodes = elem.nodes();
        for &nid in nodes {
            sum += self.fem_mesh.nodes[nid].coords;
        }
        Ok(Point3::from(sum / (nodes.len() as f64)))
    }

    /// Returns the inner (`layer = 0`) surface as a [`TriMesh`].
    pub fn inner_surface_trimesh(&self) -> OpResult<TriMesh> {
        let pts = &self.fem_mesh.nodes[0..self.nodes_per_layer];
        TriMesh::from_nalgebra_points(pts, self.base_tris.clone())
    }

    /// Returns the outer (`layer = num_layers`) surface as a [`TriMesh`].
    pub fn outer_surface_trimesh(&self) -> OpResult<TriMesh> {
        let start = self.num_layers * self.nodes_per_layer;
        let pts = &self.fem_mesh.nodes[start..start + self.nodes_per_layer];
        TriMesh::from_nalgebra_points(pts, self.base_tris.clone())
    }
}

/// Extrudes a coarse liner [`FemMesh`] directly from [`CoupledSdfs`].
///
/// Uses `coupled.limb_sdf.mesh()` (optionally filtered by `config`) and checks that
/// the initial outer liner surface does not already penetrate `coupled.socket_inner_sdf`.
pub fn extrude_coupled_liner(
    coupled: &CoupledSdfs,
    config: &RadialExtrusionConfig,
) -> OpResult<ExtrudedLinerMesh> {
    config.validate()?;
    let thickness_mm = config.thickness_mm.unwrap_or(coupled.liner_thickness_mm);
    if !thickness_mm.is_finite() || thickness_mm <= 0.0 {
        return Err(OpError::invalid_parameter(
            "thickness_mm",
            "extruded liner thickness must be finite and > 0 mm",
        ));
    }
    if thickness_mm > coupled.total_offset_mm + 1e-6 {
        return Err(OpError::invalid_parameter(
            "thickness_mm",
            format!(
                "liner thickness {thickness_mm:.3} mm exceeds coupled socket_inner offset {:.3} mm",
                coupled.total_offset_mm
            ),
        ));
    }

    let full_mesh = coupled.limb_sdf.mesh();
    let filtered = filter_surface_mesh(full_mesh, config)?;
    let extruded = extrude_surface_mesh(
        &filtered,
        config.num_layers,
        thickness_mm,
        Some(&*coupled.limb_sdf),
    )?;

    // Verify no outer surface node starts pre-penetrating socket_inner_sdf beyond numerical noise.
    for &nid in &extruded.outer_nodes {
        let p = extruded.fem_mesh.nodes[nid];
        let g = coupled.socket_inner_sdf.eval(p);
        if !g.is_finite() {
            return Err(OpError::SdfError(format!(
                "non-finite socket_inner_sdf at outer liner node {nid}: {p:?}"
            )));
        }
        if g > 0.05 {
            return Err(OpError::InvalidGeometry(format!(
                "extruded outer liner node {nid} ({p:?}) pre-penetrates socket_inner_sdf by {g:.3} mm"
            )));
        }
    }

    Ok(extruded)
}

/// Filters a base surface mesh according to Z trimlines and planar-cap options,
/// compacting referenced vertices in deterministic index order.
pub fn filter_surface_mesh(
    mesh: &TriMesh,
    config: &RadialExtrusionConfig,
) -> OpResult<TriMesh> {
    mesh.validate()?;
    config.validate()?;

    let mut kept_faces = Vec::new();
    for &[a, b, c] in &mesh.faces {
        let va = mesh.vertices[a];
        let vb = mesh.vertices[b];
        let vc = mesh.vertices[c];
        let cz = (va.z + vb.z + vc.z) / 3.0;
        if let Some(z_hi) = config.proximal_trim_z_mm {
            if cz > z_hi {
                continue;
            }
        }
        if let Some(z_lo) = config.distal_trim_z_mm {
            if cz < z_lo {
                continue;
            }
        }
        if config.skip_planar_caps {
            let e1 = Vector3::new(vb.x - va.x, vb.y - va.y, vb.z - va.z);
            let e2 = Vector3::new(vc.x - va.x, vc.y - va.y, vc.z - va.z);
            let n = e1.cross(&e2);
            let n_norm = n.norm();
            if n_norm <= 1e-12 {
                return Err(OpError::InvalidGeometry(
                    "degenerate triangle encountered during surface filtering".to_string(),
                ));
            }
            if (n.z / n_norm).abs() > 0.98 {
                continue;
            }
        }
        kept_faces.push([a, b, c]);
    }

    if kept_faces.is_empty() {
        return Err(OpError::InvalidGeometry(
            "surface filter retained zero triangles".to_string(),
        ));
    }

    compact_surface_mesh(mesh, &kept_faces)
}

fn compact_surface_mesh(mesh: &TriMesh, faces: &[Tri]) -> OpResult<TriMesh> {
    let mut used = BTreeSet::new();
    for &[a, b, c] in faces {
        used.insert(a);
        used.insert(b);
        used.insert(c);
    }

    let mut remap = BTreeMap::new();
    let mut vertices = Vec::with_capacity(used.len());
    for old_idx in used {
        let new_idx = vertices.len();
        remap.insert(old_idx, new_idx);
        vertices.push(mesh.vertices[old_idx]);
    }

    let new_faces: Vec<Tri> = faces
        .iter()
        .map(|&[a, b, c]| [remap[&a], remap[&b], remap[&c]])
        .collect();
    TriMesh::try_new(vertices, new_faces)
}

/// Extrudes any consistently outward-wound manifold surface [`TriMesh`] into a conforming
/// `Tet4` volume mesh with `num_layers` radial prism layers.
///
/// Every prism `(v0, v1, v2) -> (w0, w1, w2)` is subdivided into 3 tetrahedra using
/// Dompierre's minimum-vertex-index diagonal rule so adjacent prisms always match across
/// shared quadrilateral faces.
pub fn extrude_surface_mesh(
    surface: &TriMesh,
    num_layers: usize,
    thickness_mm: f64,
    orientation_sdf: Option<&dyn ScalarField>,
) -> OpResult<ExtrudedLinerMesh> {
    surface.validate()?;
    if num_layers == 0 || num_layers > 16 {
        return Err(OpError::invalid_parameter(
            "num_layers",
            format!("num_layers must be in 1..=16 (got {num_layers})"),
        ));
    }
    if !thickness_mm.is_finite() || thickness_mm <= 0.0 {
        return Err(OpError::invalid_parameter(
            "thickness_mm",
            format!("thickness_mm must be finite and > 0 (got {thickness_mm})"),
        ));
    }

    // Ensure every vertex is referenced and validate surface topology (manifold, consistent winding).
    let topo = surface.edge_topology();
    if topo.non_manifold_edges > 0 || topo.winding_mismatches > 0 || topo.degenerate_faces > 0 {
        return Err(OpError::NonManifoldMesh(format!(
            "cannot extrude non-manifold or degenerate surface: non_manifold={}, winding_mismatches={}, degenerate={}",
            topo.non_manifold_edges, topo.winding_mismatches, topo.degenerate_faces
        )));
    }
    let clean = compact_surface_mesh(surface, &surface.faces)?;
    let n_verts = clean.vertices.len();

    let (inner_normals, inner_nodal_areas) = compute_surface_normals_and_areas(&clean)?;
    let base_points: Vec<Point3<f64>> = clean.to_nalgebra_points();

    // If an orientation SDF is supplied, verify outward winding without silently flipping.
    if let Some(sdf) = orientation_sdf {
        let probe = (0.1 * thickness_mm).clamp(1e-3, 0.25);
        let mut outward_score = 0.0_f64;
        for (p, n) in base_points.iter().zip(&inner_normals) {
            let s_out = sdf.eval(Point3::from(p.coords + n * probe));
            let s_in = sdf.eval(Point3::from(p.coords - n * probe));
            if !s_out.is_finite() || !s_in.is_finite() {
                return Err(OpError::SdfError(
                    "non-finite orientation SDF evaluation during extrusion".to_string(),
                ));
            }
            outward_score += s_out - s_in;
        }
        if outward_score <= 0.0 {
            return Err(OpError::InvalidGeometry(
                "surface normals point inward relative to orientation SDF; expected outward CCW winding"
                    .to_string(),
            ));
        }
    }

    // Verify each base triangle normal agrees with the average vertex extrusion direction.
    for (f_idx, &[a, b, c]) in clean.faces.iter().enumerate() {
        let pa = base_points[a];
        let pb = base_points[b];
        let pc = base_points[c];
        let face_vec = (pb - pa).cross(&(pc - pa));
        let avg_n = inner_normals[a] + inner_normals[b] + inner_normals[c];
        if face_vec.dot(&avg_n) <= 0.0 {
            return Err(OpError::InvalidGeometry(format!(
                "base triangle {f_idx} normal opposes vertex extrusion direction"
            )));
        }
    }

    // Generate concentric node layers.
    let mut nodes = Vec::with_capacity((num_layers + 1) * n_verts);
    for layer in 0..=num_layers {
        let t = (layer as f64) / (num_layers as f64);
        let offset = t * thickness_mm;
        for i in 0..n_verts {
            nodes.push(Point3::from(base_points[i].coords + inner_normals[i] * offset));
        }
    }

    // Split each prism into 3 positively-oriented, quad-conformal Tet4 elements.
    let mut elements = Vec::with_capacity(num_layers * clean.faces.len() * 3);
    for layer in 0..num_layers {
        let bot_off = layer * n_verts;
        let top_off = (layer + 1) * n_verts;
        for &[v0, v1, v2] in &clean.faces {
            let tets = split_prism_to_3_tets(v0, v1, v2, bot_off, top_off);
            for tet in tets {
                let coords = [nodes[tet[0]], nodes[tet[1]], nodes[tet[2]], nodes[tet[3]]];
                let elem_id = elements.len();
                let _ = tet4_det_jacobian(&coords, elem_id)?;
                elements.push(FemElement::Tet4(tet));
            }
        }
    }

    let fem_mesh = FemMesh::try_new(nodes, elements)?;

    // Compute outer surface normals and tributary areas on layer `num_layers`.
    let outer_start = num_layers * n_verts;
    let outer_pts: Vec<Vec3> = fem_mesh.nodes[outer_start..outer_start + n_verts]
        .iter()
        .map(|p| Vec3::from_point3(*p))
        .collect();
    let outer_surface = TriMesh::try_new(outer_pts, clean.faces.clone())?;
    let (outer_normals, outer_nodal_areas) = compute_surface_normals_and_areas(&outer_surface)?;

    let rim_base_indices = collect_boundary_vertices(&clean.faces);
    let inner_nodes: Vec<usize> = (0..n_verts).collect();
    let outer_nodes: Vec<usize> = (outer_start..outer_start + n_verts).collect();

    Ok(ExtrudedLinerMesh {
        fem_mesh,
        num_layers,
        nodes_per_layer: n_verts,
        thickness_mm,
        base_tris: clean.faces,
        inner_nodes,
        outer_nodes,
        inner_nodal_areas,
        inner_normals,
        outer_nodal_areas,
        outer_normals,
        rim_base_indices,
    })
}

/// Splits the prism `(v0, v1, v2) -> (v0 + top, v1 + top, v2 + top)` into 3 conforming `Tet4`
/// elements using Dompierre's minimum-global-vertex-index rule.
///
/// Rotating `(v0, v1, v2)` preserves triangle orientation. Every shared quad face `{u, v}`
/// chooses the unique diagonal connecting `min(u, v)` (bottom) to `max(u, v)` (top).
#[inline]
fn split_prism_to_3_tets(
    v0: usize,
    v1: usize,
    v2: usize,
    bot_off: usize,
    top_off: usize,
) -> [[usize; 4]; 3] {
    // Cyclically rotate so `a = min(v0, v1, v2)` while keeping outward CCW order `(a, b, c)`.
    let (a0, b0, c0) = if v0 <= v1 && v0 <= v2 {
        (v0, v1, v2)
    } else if v1 <= v0 && v1 <= v2 {
        (v1, v2, v0)
    } else {
        (v2, v0, v1)
    };

    let a = bot_off + a0;
    let b = bot_off + b0;
    let c = bot_off + c0;
    let top_a = top_off + a0;
    let top_b = top_off + b0;
    let top_c = top_off + c0;

    if b0 < c0 {
        // Quad (b, c, C, B) uses diagonal b -> C.
        [
            [a, b, c, top_c],
            [a, b, top_c, top_b],
            [a, top_a, top_b, top_c],
        ]
    } else {
        // Quad (b, c, C, B) uses diagonal c -> B.
        [
            [a, b, c, top_b],
            [a, c, top_c, top_b],
            [a, top_a, top_b, top_c],
        ]
    }
}

fn compute_surface_normals_and_areas(
    mesh: &TriMesh,
) -> OpResult<(Vec<Vector3<f64>>, Vec<f64>)> {
    let n = mesh.vertices.len();
    let mut normal_acc = vec![Vector3::zeros(); n];
    let mut area_acc = vec![0.0_f64; n];

    for (f_idx, &[a, b, c]) in mesh.faces.iter().enumerate() {
        let pa = mesh.vertices[a].to_point3();
        let pb = mesh.vertices[b].to_point3();
        let pc = mesh.vertices[c].to_point3();
        let ab = pb - pa;
        let ac = pc - pa;
        let cross = ab.cross(&ac);
        let norm2 = cross.norm();
        if !norm2.is_finite() || norm2 <= 1e-12 {
            return Err(OpError::InvalidGeometry(format!(
                "degenerate surface triangle {f_idx} with area {:.3e}",
                0.5 * norm2
            )));
        }
        let unit_face_n = cross / norm2;
        let tri_area = 0.5 * norm2;
        let third_area = tri_area / 3.0;

        // Angle-weighted vertex normals (Baerentzen) are invariant to quad-split diagonal choice.
        let pts = [pa, pb, pc];
        let indices = [a, b, c];
        for k in 0..3 {
            let p0 = pts[k];
            let p1 = pts[(k + 1) % 3];
            let p2 = pts[(k + 2) % 3];
            let e1 = (p1 - p0).normalize();
            let e2 = (p2 - p0).normalize();
            let angle = e1.dot(&e2).clamp(-1.0, 1.0).acos();
            normal_acc[indices[k]] += unit_face_n * angle;
            area_acc[indices[k]] += third_area;
        }
    }

    let mut unit_normals = Vec::with_capacity(n);
    for (i, n_vec) in normal_acc.into_iter().enumerate() {
        let len = n_vec.norm();
        if !len.is_finite() || len <= 1e-12 {
            return Err(OpError::InvalidGeometry(format!(
                "surface vertex {i} has zero accumulated normal"
            )));
        }
        unit_normals.push(n_vec / len);
    }

    Ok((unit_normals, area_acc))
}

fn collect_boundary_vertices(faces: &[Tri]) -> Vec<usize> {
    let mut half_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for &[a, b, c] in faces {
        half_edges.insert((a, b));
        half_edges.insert((b, c));
        half_edges.insert((c, a));
    }
    let mut rim = BTreeSet::new();
    for &(u, v) in &half_edges {
        if !half_edges.contains(&(v, u)) {
            rim.insert(u);
            rim.insert(v);
        }
    }
    rim.into_iter().collect()
}

/// Generates a closed, outward-wound watertight cylindrical [`TriMesh`] with flat end caps
/// at `z = z_min` and `z = z_max` (`mm`, Z-up).
pub fn make_capped_cylinder_mesh(
    radius_mm: f64,
    z_min: f64,
    z_max: f64,
    n_rings: usize,
    n_seg: usize,
) -> OpResult<TriMesh> {
    if !radius_mm.is_finite() || radius_mm <= 0.0 {
        return Err(OpError::invalid_parameter(
            "radius_mm",
            "cylinder radius must be finite and > 0 mm",
        ));
    }
    if !z_min.is_finite() || !z_max.is_finite() || z_min >= z_max {
        return Err(OpError::invalid_parameter(
            "z_bounds",
            "cylinder requires finite z_min < z_max",
        ));
    }
    if n_rings < 2 || n_seg < 6 {
        return Err(OpError::invalid_parameter(
            "resolution",
            "cylinder requires n_rings >= 2 and n_seg >= 6",
        ));
    }

    let mut vertices = Vec::with_capacity(n_rings * n_seg + 2);
    let mut faces = Vec::with_capacity((n_rings - 1) * n_seg * 2 + 2 * n_seg);

    for r in 0..n_rings {
        let t = r as f64 / (n_rings - 1) as f64;
        let z = z_min + t * (z_max - z_min);
        for s in 0..n_seg {
            let theta = 2.0 * PI * (s as f64) / (n_seg as f64);
            vertices.push(Vec3::new(radius_mm * theta.cos(), radius_mm * theta.sin(), z));
        }
    }

    for r in 0..(n_rings - 1) {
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

    let bot_center = vertices.len();
    vertices.push(Vec3::new(0.0, 0.0, z_min));
    for s in 0..n_seg {
        let sn = (s + 1) % n_seg;
        faces.push([bot_center, sn, s]);
    }

    let top_center = vertices.len();
    vertices.push(Vec3::new(0.0, 0.0, z_max));
    let top_ring = (n_rings - 1) * n_seg;
    for s in 0..n_seg {
        let sn = (s + 1) % n_seg;
        faces.push([top_center, top_ring + s, top_ring + sn]);
    }

    let mesh = TriMesh::try_new(vertices, faces)?;
    mesh.ensure_watertight_manifold()?;
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use op_core::LinerSocketInterface;
    use op_rectify::{build_coupled_liner_socket_sdfs, generate_transtibial_limb};

    use super::*;

    #[test]
    fn radial_extrusion_cylinder_and_tt_limb_all_positive_jacobians() {
        // 1. Open cylindrical sleeve extruded from a capped cylinder SDF.
        let cyl = make_capped_cylinder_mesh(40.0, 0.0, 60.0, 7, 24).unwrap();
        let iface = LinerSocketInterface::default();
        let coupled = build_coupled_liner_socket_sdfs(&cyl, 6.0, &iface).unwrap();

        let cfg = RadialExtrusionConfig {
            num_layers: 3,
            thickness_mm: None,
            proximal_trim_z_mm: None,
            distal_trim_z_mm: None,
            skip_planar_caps: true,
        };
        let sleeve = extrude_coupled_liner(&coupled, &cfg).unwrap();
        assert_eq!(sleeve.num_layers, 3);
        assert_eq!(sleeve.nodes_per_layer, 7 * 24);
        assert_eq!(sleeve.fem_mesh.num_nodes(), 4 * 7 * 24);
        assert_eq!(sleeve.base_tris.len(), 6 * 24 * 2);
        assert_eq!(sleeve.fem_mesh.num_elements(), 3 * sleeve.base_tris.len() * 3);
        assert_eq!(sleeve.rim_base_indices.len(), 2 * 24);

        // Verify outer radius matches R_in + 6.0 and total inner area matches polygon cylinder area.
        for &nid in &sleeve.outer_nodes {
            let p = sleeve.fem_mesh.nodes[nid];
            let r = p.x.hypot(p.y);
            assert!((r - 46.0).abs() < 1e-6, "unexpected outer radius {r}");
        }
        let inner_area: f64 = sleeve.inner_nodal_areas.iter().sum();
        let poly_circ = 24.0 * 2.0 * 40.0 * (PI / 24.0).sin();
        assert!((inner_area - poly_circ * 60.0).abs() < 1e-6);

        // 2. Closed synthetic transtibial limb extruded across 2 radial layers.
        let tt = generate_transtibial_limb(160.0, 50.0, 32.0, 30.0, false, false, 14, 24, 17)
            .unwrap();
        let tt_coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 5.0, &iface).unwrap();
        let tt_cfg = RadialExtrusionConfig {
            num_layers: 2,
            ..Default::default()
        };
        let tt_liner = extrude_coupled_liner(&tt_coupled, &tt_cfg).unwrap();
        assert!(tt_liner.rim_base_indices.is_empty());
        assert!(tt_liner.fem_mesh.total_volume().unwrap() > 0.0);
        tt_liner.fem_mesh.validate().unwrap();
    }
}
