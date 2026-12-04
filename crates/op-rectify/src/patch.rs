//! Pressure-tolerant anatomical patch extraction, PCA tangent frame, and
//! `IntervalField`-sound 3D patch boundary distance field (`I2-010`).
//!
//! Coordinates are strictly in millimeters (`mm`, right-handed Z-up).

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::f64::consts::TAU;
use std::sync::Arc;

use nalgebra::Point3;
use op_core::{
    box_center_and_half_diag, eval_lipschitz_interval, lipschitz_interval, math3d,
    undirected_edge_key, validate_aabb, IntervalField, OpError, OpResult, ScalarField, TriMesh,
    Vec2, Vec3,
};
use serde::{Deserialize, Serialize};

use crate::brim::estimate_trimline_center_xy;
use crate::metrology::LongitudinalDiffResult;

/// Default smoothstep feathering border width along patch perimeters (`mm`).
pub const DEFAULT_FEATHER_BORDER_MM: f64 = 10.0;

/// Selection criteria for extracting a pressure-tolerant anatomical patch on a limb mesh.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum PatchSelection {
    /// Explicit set of mesh vertex indices forming a connected surface patch.
    VertexMask(Vec<usize>),
    /// Spherical/cylindrical anatomical region centered on a landmark (`mm`), optionally clipped in Z.
    LandmarkRegion {
        center_mm: Vec3,
        radius_mm: f64,
        z_bounds: Option<[f64; 2]>,
    },
    /// Per-vertex longitudinal surface deviation (`Delta d`, `mm`) thresholded at `< threshold_mm`
    /// (typically `-1.5 mm` from [`LongitudinalDiffResult::per_vertex_dev_mm`]).
    AtrophyThreshold {
        diff_mm: Vec<f64>,
        threshold_mm: f64,
    },
}

impl PatchSelection {
    /// Constructs a [`PatchSelection::LandmarkRegion`].
    pub fn landmark_region(
        center_mm: Vec3,
        radius_mm: f64,
        z_bounds: Option<[f64; 2]>,
    ) -> Self {
        Self::LandmarkRegion {
            center_mm,
            radius_mm,
            z_bounds,
        }
    }

    /// Constructs a [`PatchSelection::AtrophyThreshold`] from a [`LongitudinalDiffResult`].
    pub fn from_atrophy_diff(diff: &LongitudinalDiffResult, threshold_mm: f64) -> Self {
        Self::AtrophyThreshold {
            diff_mm: diff.per_vertex_dev_mm.clone(),
            threshold_mm,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct CachedMaskSdf(Option<Arc<PatchMaskSdf>>);

impl PartialEq for CachedMaskSdf {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// Validated pressure-tolerant anatomical patch with local PCA tangent frame and submesh.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct AnatomicalPatch {
    /// Ordered closed primary (longest) boundary loop vertices in millimeters.
    pub boundary_loop_mm: Vec<Vec3>,
    /// All boundary loops ordered longest-first (`mm`).
    #[serde(default)]
    pub all_boundary_loops_mm: Vec<Vec<Vec3>>,
    /// Area-weighted surface centroid of the patch (`mm`).
    pub center_mm: Vec3,
    /// Area-weighted outward unit mean normal of the patch.
    pub mean_normal: Vec3,
    /// Primary PCA tangent unit vector (largest tangential variance) orthogonal to `mean_normal`.
    pub pca_tangent_u: Vec3,
    /// Secondary PCA tangent unit vector forming a right-handed orthonormal frame `(u, v, n)`.
    pub pca_tangent_v: Vec3,
    /// Total azimuthal/angular arc subtended by the patch (`deg`, in `[0, 360]`).
    pub subtended_arc_deg: f64,
    /// Total surface area of the patch triangles (`mm^2`).
    pub surface_area_mm2: f64,
    /// Perimeter smoothstep feathering border width (`mm`, default `10.0`).
    pub feather_border_mm: f64,
    /// Sorted original mesh vertex indices belonging to the extracted patch.
    pub vertex_indices: Vec<usize>,
    /// Compacted submesh of the extracted patch (`mm`).
    pub submesh: TriMesh,
    #[serde(skip)]
    cached_mask_sdf: CachedMaskSdf,
}

impl AnatomicalPatch {
    /// Returns a [`PatchMaskSdf`] for this patch, using the full-limb 3D BVH field when available
    /// or falling back to a 1-Lipschitz tangent-plane polygon field after deserialization.
    pub fn mask_sdf(&self) -> OpResult<PatchMaskSdf> {
        if let Some(sdf) = &self.cached_mask_sdf.0 {
            return Ok((**sdf).clone());
        }
        PatchMaskSdf::from_patch(self)
    }

    /// Rebuilds the full-limb 3D BVH [`PatchMaskSdf`] using the parent limb `mesh`.
    pub fn mask_sdf_with_mesh(&self, mesh: &TriMesh) -> OpResult<PatchMaskSdf> {
        PatchMaskSdf::from_patch_and_mesh(self, mesh)
    }
}

/// Extracts a single non-empty, connected pressure-tolerant [`AnatomicalPatch`] using the
/// default `10.0 mm` perimeter feather border.
pub fn extract_pressure_tolerant_patch(
    mesh: &TriMesh,
    selection: &PatchSelection,
) -> OpResult<AnatomicalPatch> {
    extract_pressure_tolerant_patch_with_feather(mesh, selection, DEFAULT_FEATHER_BORDER_MM)
}

/// Extracts a single non-empty, connected pressure-tolerant [`AnatomicalPatch`] with an
/// explicit `feather_border_mm` (`> 0`).
///
/// Rejects empty, out-of-bounds, non-manifold, closed, or disconnected selections with
/// [`OpError::InvalidGeometry`].
pub fn extract_pressure_tolerant_patch_with_feather(
    mesh: &TriMesh,
    selection: &PatchSelection,
    feather_border_mm: f64,
) -> OpResult<AnatomicalPatch> {
    mesh.validate()?;
    validate_feather_border(feather_border_mm)?;

    let selected = select_vertices(mesh, selection)?;
    let n_verts = mesh.vertices.len();
    let mut in_mask = vec![false; n_verts];
    for &vi in &selected {
        in_mask[vi] = true;
    }

    let mut patch_face_indices = Vec::new();
    let mut rest_face_indices = Vec::new();
    let mut used_in_faces = vec![false; n_verts];
    for (f_idx, &[a, b, c]) in mesh.faces.iter().enumerate() {
        if in_mask[a] && in_mask[b] && in_mask[c] {
            patch_face_indices.push(f_idx);
            used_in_faces[a] = true;
            used_in_faces[b] = true;
            used_in_faces[c] = true;
        } else {
            rest_face_indices.push(f_idx);
        }
    }

    if patch_face_indices.is_empty() {
        return Err(OpError::InvalidGeometry(
            "patch selection contains no complete mesh triangles".to_string(),
        ));
    }

    let isolated_count = selected.iter().filter(|&&vi| !used_in_faces[vi]).count();
    if isolated_count > 0 {
        return Err(OpError::InvalidGeometry(format!(
            "patch selection is disconnected or noisy: {isolated_count} selected vertex/vertices do not belong to any patch triangle"
        )));
    }

    build_validated_patch(
        mesh,
        selected,
        &patch_face_indices,
        &rest_face_indices,
        feather_border_mm,
    )
}

/// Extracts all connected pressure-tolerant [`AnatomicalPatch`] components sorted largest-area-first.
///
/// Useful for [`PatchSelection::AtrophyThreshold`] when longitudinal atrophy affects multiple
/// distinct anatomical regions (filtering out isolated single-vertex/edge noise with zero faces).
pub fn extract_pressure_tolerant_patches(
    mesh: &TriMesh,
    selection: &PatchSelection,
    feather_border_mm: f64,
) -> OpResult<Vec<AnatomicalPatch>> {
    mesh.validate()?;
    validate_feather_border(feather_border_mm)?;

    if !matches!(selection, PatchSelection::AtrophyThreshold { .. }) {
        let single =
            extract_pressure_tolerant_patch_with_feather(mesh, selection, feather_border_mm)?;
        return Ok(vec![single]);
    }

    let selected = select_vertices(mesh, selection)?;
    let n_verts = mesh.vertices.len();
    let mut in_mask = vec![false; n_verts];
    for &vi in &selected {
        in_mask[vi] = true;
    }

    let mut patch_face_mask = vec![false; mesh.faces.len()];
    let mut patch_faces_all = Vec::new();
    for (f_idx, &[a, b, c]) in mesh.faces.iter().enumerate() {
        if in_mask[a] && in_mask[b] && in_mask[c] {
            patch_face_mask[f_idx] = true;
            patch_faces_all.push(f_idx);
        }
    }
    if patch_faces_all.is_empty() {
        return Err(OpError::InvalidGeometry(
            "atrophy selection contains no complete mesh triangles".to_string(),
        ));
    }

    // Group patch triangles into edge-connected face components deterministically.
    let mut edge_to_faces: HashMap<(usize, usize), Vec<usize>> =
        HashMap::with_capacity(patch_faces_all.len() * 3);
    for &f_idx in &patch_faces_all {
        let [a, b, c] = mesh.faces[f_idx];
        for (u, v) in [(a, b), (b, c), (c, a)] {
            edge_to_faces
                .entry(undirected_edge_key(u, v))
                .or_default()
                .push(f_idx);
        }
    }
    for list in edge_to_faces.values_mut() {
        list.sort_unstable();
    }

    let mut visited_face = vec![false; mesh.faces.len()];
    let mut components: Vec<Vec<usize>> = Vec::new();
    let mut queue = VecDeque::new();
    for &start_f in &patch_faces_all {
        if visited_face[start_f] {
            continue;
        }
        visited_face[start_f] = true;
        queue.push_back(start_f);
        let mut comp_faces = Vec::new();
        while let Some(f_idx) = queue.pop_front() {
            comp_faces.push(f_idx);
            let [a, b, c] = mesh.faces[f_idx];
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if let Some(adj_faces) = edge_to_faces.get(&undirected_edge_key(u, v)) {
                    for &nf in adj_faces {
                        if !visited_face[nf] {
                            visited_face[nf] = true;
                            queue.push_back(nf);
                        }
                    }
                }
            }
        }
        comp_faces.sort_unstable();
        components.push(comp_faces);
    }

    let mut patches = Vec::with_capacity(components.len());
    for comp_faces in components {
        let mut comp_face_flag = vec![false; mesh.faces.len()];
        let mut vert_set = BTreeSet::new();
        for &f_idx in &comp_faces {
            comp_face_flag[f_idx] = true;
            let [a, b, c] = mesh.faces[f_idx];
            vert_set.insert(a);
            vert_set.insert(b);
            vert_set.insert(c);
        }
        let comp_verts: Vec<usize> = vert_set.into_iter().collect();
        let rest_faces: Vec<usize> = (0..mesh.faces.len())
            .filter(|&f_idx| !comp_face_flag[f_idx])
            .collect();
        let patch = build_validated_patch(
            mesh,
            comp_verts,
            &comp_faces,
            &rest_faces,
            feather_border_mm,
        )?;
        patches.push(patch);
    }

    patches.sort_by(|a, b| {
        b.surface_area_mm2
            .total_cmp(&a.surface_area_mm2)
            .then_with(|| a.center_mm.z.total_cmp(&b.center_mm.z))
            .then_with(|| a.vertex_indices.cmp(&b.vertex_indices))
    });
    Ok(patches)
}

fn validate_feather_border(feather_border_mm: f64) -> OpResult<()> {
    if !feather_border_mm.is_finite() || feather_border_mm <= 0.0 {
        return Err(OpError::invalid_parameter(
            "feather_border_mm",
            format!("feather_border_mm must be finite and > 0, got {feather_border_mm}"),
        ));
    }
    Ok(())
}

fn select_vertices(mesh: &TriMesh, selection: &PatchSelection) -> OpResult<Vec<usize>> {
    let n_verts = mesh.vertices.len();
    match selection {
        PatchSelection::VertexMask(indices) => {
            if indices.is_empty() {
                return Err(OpError::InvalidGeometry(
                    "VertexMask patch selection cannot be empty".to_string(),
                ));
            }
            let mut set = BTreeSet::new();
            for &vi in indices {
                if vi >= n_verts {
                    return Err(OpError::InvalidGeometry(format!(
                        "VertexMask index {vi} out of bounds (mesh has {n_verts} vertices)"
                    )));
                }
                set.insert(vi);
            }
            Ok(set.into_iter().collect())
        }
        PatchSelection::LandmarkRegion {
            center_mm,
            radius_mm,
            z_bounds,
        } => {
            if !center_mm.is_finite() {
                return Err(OpError::invalid_parameter(
                    "center_mm",
                    "LandmarkRegion center_mm must be finite",
                ));
            }
            if !radius_mm.is_finite() || *radius_mm <= 0.0 {
                return Err(OpError::invalid_parameter(
                    "radius_mm",
                    format!("LandmarkRegion radius_mm must be finite and > 0, got {radius_mm}"),
                ));
            }
            if let Some([z_min, z_max]) = z_bounds {
                if !z_min.is_finite() || !z_max.is_finite() || z_min > z_max {
                    return Err(OpError::invalid_parameter(
                        "z_bounds",
                        format!("invalid LandmarkRegion z_bounds [{z_min}, {z_max}]"),
                    ));
                }
            }

            let r2 = radius_mm * radius_mm;
            let mut selected = Vec::new();
            for (i, &v) in mesh.vertices.iter().enumerate() {
                if let Some([z_min, z_max]) = z_bounds {
                    if v.z < *z_min || v.z > *z_max {
                        continue;
                    }
                }
                let d = math3d::v_sub(v, *center_mm);
                if math3d::v_dot(d, d) <= r2 {
                    selected.push(i);
                }
            }
            if selected.is_empty() {
                return Err(OpError::InvalidGeometry(
                    "LandmarkRegion selected zero mesh vertices".to_string(),
                ));
            }
            Ok(selected)
        }
        PatchSelection::AtrophyThreshold {
            diff_mm,
            threshold_mm,
        } => {
            if diff_mm.len() != n_verts {
                return Err(OpError::InvalidGeometry(format!(
                    "AtrophyThreshold diff_mm length {} does not match mesh vertex count {n_verts}",
                    diff_mm.len()
                )));
            }
            if !threshold_mm.is_finite() {
                return Err(OpError::invalid_parameter(
                    "threshold_mm",
                    "AtrophyThreshold threshold_mm must be finite",
                ));
            }
            let mut selected = Vec::new();
            for (i, &d) in diff_mm.iter().enumerate() {
                if !d.is_finite() {
                    return Err(OpError::InvalidGeometry(format!(
                        "AtrophyThreshold diff_mm contains non-finite value at vertex {i}"
                    )));
                }
                if d < *threshold_mm {
                    selected.push(i);
                }
            }
            if selected.is_empty() {
                return Err(OpError::InvalidGeometry(format!(
                    "AtrophyThreshold selected zero vertices below {threshold_mm:.3} mm"
                )));
            }
            Ok(selected)
        }
    }
}

fn build_validated_patch(
    mesh: &TriMesh,
    vertex_indices: Vec<usize>,
    patch_face_indices: &[usize],
    rest_face_indices: &[usize],
    feather_border_mm: f64,
) -> OpResult<AnatomicalPatch> {
    let submesh = compact_submesh_from_faces(mesh, patch_face_indices)?;
    let topo = submesh.edge_topology();
    if topo.non_manifold_edges > 0 || topo.winding_mismatches > 0 || topo.degenerate_faces > 0 {
        return Err(OpError::InvalidGeometry(format!(
            "patch submesh has invalid topology: non_manifold_edges={}, winding_mismatches={}, degenerate_faces={}",
            topo.non_manifold_edges, topo.winding_mismatches, topo.degenerate_faces
        )));
    }
    if topo.boundary_edges == 0 {
        return Err(OpError::InvalidGeometry(
            "patch submesh has no boundary edges (closed surface is not a patch)".to_string(),
        ));
    }

    let comps = submesh.connected_components();
    if comps.len() != 1 {
        return Err(OpError::InvalidGeometry(format!(
            "patch selection is disconnected ({} vertex components)",
            comps.len()
        )));
    }
    if !faces_are_edge_connected(&submesh) {
        return Err(OpError::InvalidGeometry(
            "patch triangles are not edge-connected (bowtie or pinched vertex)".to_string(),
        ));
    }
    if has_pinched_boundary_vertex(&submesh) {
        return Err(OpError::InvalidGeometry(
            "patch boundary has a pinched non-manifold vertex".to_string(),
        ));
    }

    let raw_loops = submesh.boundary_loops();
    if raw_loops.is_empty() {
        return Err(OpError::InvalidGeometry(
            "patch submesh yielded no closed boundary loops".to_string(),
        ));
    }

    let mut loops_mm: Vec<Vec<Vec3>> = raw_loops
        .into_iter()
        .map(|lp| lp.into_iter().map(|vi| submesh.vertices[vi]).collect())
        .collect();
    loops_mm.sort_by(|a, b| {
        loop_perimeter(b)
            .total_cmp(&loop_perimeter(a))
            .then_with(|| b.len().cmp(&a.len()))
    });
    let boundary_loop_mm = loops_mm[0].clone();

    let (surface_area_mm2, center_mm, mean_normal, pca_tangent_u, pca_tangent_v) =
        compute_patch_frame(&submesh)?;
    let subtended_arc_deg = compute_subtended_arc_deg(mesh, &submesh, mean_normal)?;

    let rest_triangles = collect_triangles(mesh, rest_face_indices);
    let mask_sdf = PatchMaskSdf::from_components(
        &submesh,
        &rest_triangles,
        &loops_mm,
        center_mm,
        pca_tangent_u,
        pca_tangent_v,
        feather_border_mm,
    )?;

    Ok(AnatomicalPatch {
        boundary_loop_mm,
        all_boundary_loops_mm: loops_mm,
        center_mm,
        mean_normal,
        pca_tangent_u,
        pca_tangent_v,
        subtended_arc_deg,
        surface_area_mm2,
        feather_border_mm,
        vertex_indices,
        submesh,
        cached_mask_sdf: CachedMaskSdf(Some(Arc::new(mask_sdf))),
    })
}

fn compact_submesh_from_faces(mesh: &TriMesh, face_indices: &[usize]) -> OpResult<TriMesh> {
    let mut remap: HashMap<usize, usize> = HashMap::new();
    let mut new_verts = Vec::new();
    let mut new_faces = Vec::with_capacity(face_indices.len());
    for &f_idx in face_indices {
        let [a, b, c] = mesh.faces[f_idx];
        let mut tri = [0usize; 3];
        for (slot, old_idx) in [a, b, c].into_iter().enumerate() {
            let next_id = new_verts.len();
            let mapped = *remap.entry(old_idx).or_insert_with(|| {
                new_verts.push(mesh.vertices[old_idx]);
                next_id
            });
            tri[slot] = mapped;
        }
        new_faces.push(tri);
    }
    TriMesh::try_new(new_verts, new_faces)
}

fn collect_triangles(mesh: &TriMesh, face_indices: &[usize]) -> Vec<[Point3<f64>; 3]> {
    face_indices
        .iter()
        .map(|&f_idx| {
            let [a, b, c] = mesh.faces[f_idx];
            [
                mesh.vertices[a].to_point3(),
                mesh.vertices[b].to_point3(),
                mesh.vertices[c].to_point3(),
            ]
        })
        .collect()
}

fn faces_are_edge_connected(submesh: &TriMesh) -> bool {
    if submesh.faces.is_empty() {
        return false;
    }
    let mut edge_to_faces: HashMap<(usize, usize), Vec<usize>> =
        HashMap::with_capacity(submesh.faces.len() * 3);
    for (f_idx, &[a, b, c]) in submesh.faces.iter().enumerate() {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            edge_to_faces
                .entry(undirected_edge_key(u, v))
                .or_default()
                .push(f_idx);
        }
    }
    let mut visited = vec![false; submesh.faces.len()];
    let mut queue = VecDeque::new();
    visited[0] = true;
    queue.push_back(0usize);
    let mut count = 0usize;
    while let Some(f_idx) = queue.pop_front() {
        count += 1;
        let [a, b, c] = submesh.faces[f_idx];
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if let Some(nbrs) = edge_to_faces.get(&undirected_edge_key(u, v)) {
                for &nf in nbrs {
                    if !visited[nf] {
                        visited[nf] = true;
                        queue.push_back(nf);
                    }
                }
            }
        }
    }
    count == submesh.faces.len()
}

fn has_pinched_boundary_vertex(submesh: &TriMesh) -> bool {
    let mut half_edges = std::collections::HashSet::with_capacity(submesh.faces.len() * 3);
    for &[a, b, c] in &submesh.faces {
        half_edges.insert((a, b));
        half_edges.insert((b, c));
        half_edges.insert((c, a));
    }
    let mut out_degree = vec![0usize; submesh.vertices.len()];
    for &(u, v) in &half_edges {
        if !half_edges.contains(&(v, u)) {
            out_degree[u] += 1;
            if out_degree[u] > 1 {
                return true;
            }
        }
    }
    false
}

fn loop_perimeter(loop_pts: &[Vec3]) -> f64 {
    if loop_pts.len() < 2 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..loop_pts.len() {
        let j = (i + 1) % loop_pts.len();
        sum += math3d::v_dist(loop_pts[i], loop_pts[j]);
    }
    sum
}

fn compute_patch_frame(submesh: &TriMesh) -> OpResult<(f64, Vec3, Vec3, Vec3, Vec3)> {
    let mut total_area = 0.0;
    let mut weighted_centroid = Vec3::default();
    let mut weighted_normal = Vec3::default();
    let mut vertex_weights = vec![0.0_f64; submesh.vertices.len()];

    for &[a, b, c] in &submesh.faces {
        let va = submesh.vertices[a];
        let vb = submesh.vertices[b];
        let vc = submesh.vertices[c];
        let cross = math3d::v_cross(math3d::v_sub(vb, va), math3d::v_sub(vc, va));
        let area = 0.5 * math3d::v_norm(cross);
        if area <= 1e-12 {
            continue;
        }
        let tri_center = math3d::v_scale(math3d::v_add(math3d::v_add(va, vb), vc), 1.0 / 3.0);
        total_area += area;
        weighted_centroid = math3d::v_add(weighted_centroid, math3d::v_scale(tri_center, area));
        weighted_normal = math3d::v_add(weighted_normal, cross);
        let vw = area / 3.0;
        vertex_weights[a] += vw;
        vertex_weights[b] += vw;
        vertex_weights[c] += vw;
    }

    if !total_area.is_finite() || total_area <= 1e-6 {
        return Err(OpError::InvalidGeometry(format!(
            "patch surface area is too small or invalid: {total_area}"
        )));
    }

    let center_mm = math3d::v_scale(weighted_centroid, 1.0 / total_area);
    let radial_fallback = math3d::v_unit(
        Vec3::new(center_mm.x, center_mm.y, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
    );
    let mean_normal = if math3d::v_norm(weighted_normal) > 1e-9 * total_area {
        math3d::v_unit(weighted_normal, radial_fallback)
    } else {
        radial_fallback
    };

    // Area-weighted tangential covariance matrix in the plane orthogonal to `mean_normal`.
    let mut cov = [[0.0_f64; 3]; 3];
    let mut weight_sum = 0.0;
    for (i, &v) in submesh.vertices.iter().enumerate() {
        let w = vertex_weights[i];
        if w <= 0.0 {
            continue;
        }
        let d = math3d::v_sub(v, center_mm);
        let proj_n = math3d::v_dot(d, mean_normal);
        let t = math3d::v_sub(d, math3d::v_scale(mean_normal, proj_n));
        let arr = [t.x, t.y, t.z];
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += w * arr[r] * arr[c];
            }
        }
        weight_sum += w;
    }
    if weight_sum > 0.0 {
        let inv = 1.0 / weight_sum;
        for row in &mut cov {
            for val in row {
                *val *= inv;
            }
        }
    }

    let (_, evecs) = math3d::jacobi_eigen_3x3(cov, 64);
    let cand0 = evecs[0];
    let mut u_raw = math3d::v_sub(
        cand0,
        math3d::v_scale(mean_normal, math3d::v_dot(cand0, mean_normal)),
    );
    if math3d::v_norm(u_raw) < 1e-9 {
        let ref_axis = if mean_normal.z.abs() < 0.9 {
            Vec3::new(0.0, 0.0, 1.0)
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        u_raw = math3d::v_cross(ref_axis, mean_normal);
    }
    let mut pca_tangent_u = math3d::v_unit(u_raw, Vec3::new(1.0, 0.0, 0.0));
    let mut pca_tangent_v = math3d::v_unit(
        math3d::v_cross(mean_normal, pca_tangent_u),
        Vec3::new(0.0, 0.0, 1.0),
    );

    // Deterministic canonical sign:
    // - If major axis is predominantly vertical (|u.z| > 1/sqrt(2)), orient +u proximally (+Z).
    // - Otherwise orient +u so +v points proximally (+Z), yielding upright right-handed tangent axes.
    let flip = if pca_tangent_u.z.abs() > std::f64::consts::FRAC_1_SQRT_2 {
        pca_tangent_u.z < 0.0
    } else if pca_tangent_v.z.abs() > 1e-9 {
        pca_tangent_v.z < 0.0
    } else {
        (pca_tangent_u.x, pca_tangent_u.y, pca_tangent_u.z) < (0.0, 0.0, 0.0)
    };
    if flip {
        pca_tangent_u = -pca_tangent_u;
        pca_tangent_v = math3d::v_unit(
            math3d::v_cross(mean_normal, pca_tangent_u),
            Vec3::new(0.0, 0.0, 1.0),
        );
    }

    Ok((
        total_area,
        center_mm,
        mean_normal,
        pca_tangent_u,
        pca_tangent_v,
    ))
}

fn circular_arc_deg(vertices: &[Vec3], cx: f64, cy: f64) -> f64 {
    let mut angles: Vec<f64> = vertices
        .iter()
        .filter_map(|v| {
            let dx = v.x - cx;
            let dy = v.y - cy;
            if dx.hypot(dy) > 1e-6 {
                Some(dy.atan2(dx))
            } else {
                None
            }
        })
        .collect();
    if angles.len() < 2 {
        return 0.0;
    }
    angles.sort_by(|a, b| a.total_cmp(b));
    let mut max_gap = 0.0_f64;
    for i in 0..angles.len() {
        let gap = if i + 1 < angles.len() {
            angles[i + 1] - angles[i]
        } else {
            (angles[0] + TAU) - angles[i]
        };
        if gap > max_gap {
            max_gap = gap;
        }
    }
    (TAU - max_gap).clamp(0.0, TAU).to_degrees()
}

fn compute_subtended_arc_deg(
    full_mesh: &TriMesh,
    submesh: &TriMesh,
    mean_normal: Vec3,
) -> OpResult<f64> {
    let (cx, cy) = estimate_trimline_center_xy(full_mesh)?;
    let full_arc = circular_arc_deg(&full_mesh.vertices, cx, cy);
    if full_arc >= 270.0 {
        return Ok(circular_arc_deg(&submesh.vertices, cx, cy));
    }

    // Fallback for standalone partial/flat patch meshes: normal-cone angular spread.
    let v_norms = submesh.vertex_normals();
    let max_angle_rad = v_norms
        .iter()
        .map(|&n| math3d::v_dot(n, mean_normal).clamp(-1.0, 1.0).acos())
        .fold(0.0_f64, f64::max);
    Ok((2.0 * max_angle_rad).to_degrees().clamp(0.0, 360.0))
}

/// Exact `IntervalField`-sound 3D signed distance field to a patch's boundary.
///
/// Sign convention:
/// - `< 0.0`: inside the anatomical patch footprint (magnitude increases inward from the boundary).
/// - `== 0.0`: on the patch boundary perimeter.
/// - `> 0.0`: outside the patch footprint (magnitude increases away from the boundary).
///
/// When constructed from a full limb mesh + patch, uses the exact 3D BVH distance difference
/// `clamp(2 * (d_patch(p) - d_rest(p)), -d_boundary(p), +d_boundary(p))`, which equals the
/// exact signed Euclidean boundary distance on the limb surface and remains globally 4-Lipschitz
/// with exact conservative interval bounds. When constructed solely from a serialized
/// [`AnatomicalPatch`], falls back to a 1-Lipschitz tangent-plane projected boundary polygon SDF.
#[derive(Clone)]
pub struct PatchMaskSdf {
    mode: PatchMaskSdfMode,
    feather_border_mm: f64,
}

impl std::fmt::Debug for PatchMaskSdf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.mode {
            PatchMaskSdfMode::SurfaceBvh {
                patch_bvh,
                rest_bvh,
                boundary_bvh,
            } => f
                .debug_struct("PatchMaskSdf::SurfaceBvh")
                .field("patch_tris", &patch_bvh.triangles.len())
                .field("rest_tris", &rest_bvh.triangles.len())
                .field("boundary_segs", &boundary_bvh.segments.len())
                .field("feather_border_mm", &self.feather_border_mm)
                .finish(),
            PatchMaskSdfMode::ProjectedPolygon { loops_2d, .. } => f
                .debug_struct("PatchMaskSdf::ProjectedPolygon")
                .field("loops", &loops_2d.len())
                .field("feather_border_mm", &self.feather_border_mm)
                .finish(),
        }
    }
}

#[derive(Debug, Clone)]
enum PatchMaskSdfMode {
    SurfaceBvh {
        patch_bvh: TriBvh,
        rest_bvh: TriBvh,
        boundary_bvh: SegmentBvh,
    },
    ProjectedPolygon {
        center_mm: Point3<f64>,
        tangent_u: Vec3,
        tangent_v: Vec3,
        loops_2d: Vec<Vec<Vec2>>,
    },
}

impl PatchMaskSdf {
    /// Builds a full-limb 3D BVH [`PatchMaskSdf`] from `patch` and its parent `mesh`.
    pub fn from_patch_and_mesh(patch: &AnatomicalPatch, mesh: &TriMesh) -> OpResult<Self> {
        mesh.validate()?;
        patch.submesh.validate()?;
        validate_feather_border(patch.feather_border_mm)?;

        let in_patch: BTreeSet<usize> = patch.vertex_indices.iter().copied().collect();
        let mut rest_triangles = Vec::new();
        for &[a, b, c] in &mesh.faces {
            if !(in_patch.contains(&a) && in_patch.contains(&b) && in_patch.contains(&c)) {
                rest_triangles.push([
                    mesh.vertices[a].to_point3(),
                    mesh.vertices[b].to_point3(),
                    mesh.vertices[c].to_point3(),
                ]);
            }
        }
        let loops = if patch.all_boundary_loops_mm.is_empty() {
            vec![patch.boundary_loop_mm.clone()]
        } else {
            patch.all_boundary_loops_mm.clone()
        };
        Self::from_components(
            &patch.submesh,
            &rest_triangles,
            &loops,
            patch.center_mm,
            patch.pca_tangent_u,
            patch.pca_tangent_v,
            patch.feather_border_mm,
        )
    }

    /// Builds a [`PatchMaskSdf`] directly from an [`AnatomicalPatch`] (uses cached full-limb BVH
    /// if present, otherwise uses a 1-Lipschitz tangent-plane polygon SDF).
    pub fn from_patch(patch: &AnatomicalPatch) -> OpResult<Self> {
        if let Some(cached) = &patch.cached_mask_sdf.0 {
            return Ok((**cached).clone());
        }
        patch.submesh.validate()?;
        validate_feather_border(patch.feather_border_mm)?;
        let loops = if patch.all_boundary_loops_mm.is_empty() {
            vec![patch.boundary_loop_mm.clone()]
        } else {
            patch.all_boundary_loops_mm.clone()
        };
        Self::projected_polygon(
            &loops,
            patch.center_mm,
            patch.pca_tangent_u,
            patch.pca_tangent_v,
            patch.feather_border_mm,
        )
    }

    fn from_components(
        submesh: &TriMesh,
        rest_triangles: &[[Point3<f64>; 3]],
        loops_mm: &[Vec<Vec3>],
        center_mm: Vec3,
        tangent_u: Vec3,
        tangent_v: Vec3,
        feather_border_mm: f64,
    ) -> OpResult<Self> {
        if rest_triangles.is_empty() {
            return Self::projected_polygon(
                loops_mm,
                center_mm,
                tangent_u,
                tangent_v,
                feather_border_mm,
            );
        }

        let patch_triangles: Vec<[Point3<f64>; 3]> = submesh
            .faces
            .iter()
            .map(|&[a, b, c]| {
                [
                    submesh.vertices[a].to_point3(),
                    submesh.vertices[b].to_point3(),
                    submesh.vertices[c].to_point3(),
                ]
            })
            .collect();
        let mut boundary_segs = Vec::new();
        for lp in loops_mm {
            if lp.len() >= 2 {
                for i in 0..lp.len() {
                    let j = (i + 1) % lp.len();
                    boundary_segs.push([lp[i].to_point3(), lp[j].to_point3()]);
                }
            }
        }
        if boundary_segs.is_empty() {
            return Err(OpError::InvalidGeometry(
                "patch boundary contains no segments".to_string(),
            ));
        }

        Ok(Self {
            mode: PatchMaskSdfMode::SurfaceBvh {
                patch_bvh: TriBvh::build(patch_triangles)?,
                rest_bvh: TriBvh::build(rest_triangles.to_vec())?,
                boundary_bvh: SegmentBvh::build(boundary_segs)?,
            },
            feather_border_mm,
        })
    }

    fn projected_polygon(
        loops_mm: &[Vec<Vec3>],
        center_mm: Vec3,
        tangent_u: Vec3,
        tangent_v: Vec3,
        feather_border_mm: f64,
    ) -> OpResult<Self> {
        let mut loops_2d = Vec::with_capacity(loops_mm.len());
        for lp in loops_mm {
            if lp.len() >= 3 {
                let poly: Vec<Vec2> = lp
                    .iter()
                    .map(|&pt| {
                        let d = math3d::v_sub(pt, center_mm);
                        Vec2::new(math3d::v_dot(d, tangent_u), math3d::v_dot(d, tangent_v))
                    })
                    .collect();
                loops_2d.push(poly);
            }
        }
        if loops_2d.is_empty() {
            return Err(OpError::InvalidGeometry(
                "patch boundary loops must contain at least 3 vertices".to_string(),
            ));
        }
        Ok(Self {
            mode: PatchMaskSdfMode::ProjectedPolygon {
                center_mm: center_mm.to_point3(),
                tangent_u,
                tangent_v,
                loops_2d,
            },
            feather_border_mm,
        })
    }

    /// Returns the configured perimeter feather border width (`mm`).
    #[inline]
    pub const fn feather_border_mm(&self) -> f64 {
        self.feather_border_mm
    }

    /// Validated signed distance query (`mm`), returning `Err` on non-finite coordinates.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(
                "PatchMaskSdf query point contains non-finite coordinates".to_string(),
            ));
        }
        Ok(self.eval(p))
    }

    /// Unsigned 3D Euclidean distance (`mm`) from `p` to the patch perimeter boundary.
    pub fn boundary_distance(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        match &self.mode {
            PatchMaskSdfMode::SurfaceBvh { boundary_bvh, .. } => boundary_bvh.distance(p),
            PatchMaskSdfMode::ProjectedPolygon {
                center_mm,
                tangent_u,
                tangent_v,
                loops_2d,
            } => {
                let d = p - *center_mm;
                let uv = Vec2::new(
                    d.x * tangent_u.x + d.y * tangent_u.y + d.z * tangent_u.z,
                    d.x * tangent_v.x + d.y * tangent_v.y + d.z * tangent_v.z,
                );
                polygon_boundary_distance_2d(uv, loops_2d)
            }
        }
    }

    /// Smooth C^2 quintic feathering weight in `[0.0, 1.0]` (`0.0` outside, `1.0` inward of
    /// `feather_border_mm`).
    #[inline]
    pub fn feather_weight(&self, p: Point3<f64>) -> f64 {
        let d = self.eval(p);
        if !d.is_finite() {
            return f64::NAN;
        }
        self.feather_weight_from_dist(d)
    }

    #[inline]
    fn feather_weight_from_dist(&self, d: f64) -> f64 {
        if d >= 0.0 {
            0.0
        } else {
            let u = (-d / self.feather_border_mm).clamp(0.0, 1.0);
            math3d::smoothstep5(u)
        }
    }

    /// Conservative interval bounds `[min_w, max_w]` for [`Self::feather_weight`] over `[min, max]`.
    pub fn feather_weight_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        let (d_lo, d_hi) = self.eval_interval(min, max);
        // feather_weight_from_dist is monotonically non-increasing in signed distance d.
        let w_lo = self.feather_weight_from_dist(d_hi);
        let w_hi = self.feather_weight_from_dist(d_lo);
        (w_lo, w_hi)
    }
}

impl ScalarField for PatchMaskSdf {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        match &self.mode {
            PatchMaskSdfMode::SurfaceBvh {
                patch_bvh,
                rest_bvh,
                boundary_bvh,
            } => {
                let ds = patch_bvh.distance(p);
                let dr = rest_bvh.distance(p);
                let db = boundary_bvh.distance(p);
                (2.0 * (ds - dr)).clamp(-db, db)
            }
            PatchMaskSdfMode::ProjectedPolygon {
                center_mm,
                tangent_u,
                tangent_v,
                loops_2d,
            } => {
                let d = p - *center_mm;
                let uv = Vec2::new(
                    d.x * tangent_u.x + d.y * tangent_u.y + d.z * tangent_u.z,
                    d.x * tangent_v.x + d.y * tangent_v.y + d.z * tangent_v.z,
                );
                signed_polygon_distance_2d(uv, loops_2d)
            }
        }
    }
}

impl IntervalField for PatchMaskSdf {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        const PAD: f64 = 1e-11;
        match &self.mode {
            PatchMaskSdfMode::SurfaceBvh {
                patch_bvh,
                rest_bvh,
                boundary_bvh,
            } => {
                let (center, r) = box_center_and_half_diag(min, max);
                let ds = patch_bvh.distance(center);
                let dr = rest_bvh.distance(center);
                let db = boundary_bvh.distance(center);

                let s_lo = (ds - r).max(0.0);
                let s_hi = ds + r;
                let r_lo = (dr - r).max(0.0);
                let r_hi = dr + r;
                let b_lo = (db - r).max(0.0);
                let b_hi = db + r;

                let a_lo = 2.0 * (s_lo - r_hi);
                let a_hi = 2.0 * (s_hi - r_lo);

                let lo = if a_lo >= 0.0 {
                    a_lo.min(b_lo)
                } else {
                    a_lo.max(-b_hi)
                };
                let hi = if a_hi >= 0.0 {
                    a_hi.min(b_hi)
                } else {
                    a_hi.max(-b_lo)
                };

                let val_c = (2.0 * (ds - dr)).clamp(-db, db);
                let (lip_lo, lip_hi) = lipschitz_interval(val_c, r, 4.0);
                (lo.max(lip_lo) - PAD, hi.min(lip_hi) + PAD)
            }
            PatchMaskSdfMode::ProjectedPolygon { .. } => {
                let (lo, hi) = eval_lipschitz_interval(self, min, max, 1.0);
                (lo - PAD, hi + PAD)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust deterministic triangle & segment BVHs (no parry3d dependency)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct BvhNode {
    min: Point3<f64>,
    max: Point3<f64>,
    /// For leaf nodes: `count > 0`, `first` is index into items slice.
    /// For internal nodes: `count == 0`, `first` is left child index and `right` is right child index.
    first: usize,
    right: usize,
    count: usize,
}

#[derive(Debug, Clone)]
struct TriBvh {
    triangles: Vec<[Point3<f64>; 3]>,
    nodes: Vec<BvhNode>,
}

impl TriBvh {
    fn build(mut triangles: Vec<[Point3<f64>; 3]>) -> OpResult<Self> {
        if triangles.is_empty() {
            return Err(OpError::InvalidGeometry(
                "TriBvh requires at least one triangle".to_string(),
            ));
        }
        let len = triangles.len();
        let mut nodes = Vec::with_capacity(len * 2);
        Self::build_node(&mut triangles, &mut nodes, 0, len);
        Ok(Self { triangles, nodes })
    }

    fn build_node(
        triangles: &mut [[Point3<f64>; 3]],
        nodes: &mut Vec<BvhNode>,
        start: usize,
        end: usize,
    ) -> usize {
        let node_idx = nodes.len();
        let (min, max) = tri_slice_bounds(&triangles[start..end]);
        nodes.push(BvhNode {
            min,
            max,
            first: start,
            right: 0,
            count: end - start,
        });

        let count = end - start;
        if count <= 4 {
            return node_idx;
        }

        let extent = max - min;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };

        let mid = start + count / 2;
        triangles[start..end].select_nth_unstable_by(mid - start, |a, b| {
            let ca = a[0][axis] + a[1][axis] + a[2][axis];
            let cb = b[0][axis] + b[1][axis] + b[2][axis];
            ca.total_cmp(&cb)
        });

        let left_idx = Self::build_node(triangles, nodes, start, mid);
        let right_idx = Self::build_node(triangles, nodes, mid, end);
        nodes[node_idx].first = left_idx;
        nodes[node_idx].right = right_idx;
        nodes[node_idx].count = 0;
        node_idx
    }

    fn distance(&self, p: Point3<f64>) -> f64 {
        let mut best_d2 = f64::INFINITY;
        let mut stack = Vec::with_capacity(32);
        stack.push(0usize);

        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx];
            if aabb_dist_sq(p, node.min, node.max) >= best_d2 {
                continue;
            }
            if node.count > 0 {
                for &[a, b, c] in &self.triangles[node.first..node.first + node.count] {
                    let d2 = point_triangle_dist_sq(p, a, b, c);
                    if d2 < best_d2 {
                        best_d2 = d2;
                    }
                }
            } else {
                let left = node.first;
                let right = node.right;
                let d2_l = aabb_dist_sq(p, self.nodes[left].min, self.nodes[left].max);
                let d2_r = aabb_dist_sq(p, self.nodes[right].min, self.nodes[right].max);
                // Push farther child first so closer child is popped first.
                if d2_l < d2_r {
                    if d2_r < best_d2 {
                        stack.push(right);
                    }
                    if d2_l < best_d2 {
                        stack.push(left);
                    }
                } else {
                    if d2_l < best_d2 {
                        stack.push(left);
                    }
                    if d2_r < best_d2 {
                        stack.push(right);
                    }
                }
            }
        }
        best_d2.sqrt()
    }
}

#[derive(Debug, Clone)]
struct SegmentBvh {
    segments: Vec<[Point3<f64>; 2]>,
    nodes: Vec<BvhNode>,
}

impl SegmentBvh {
    fn build(mut segments: Vec<[Point3<f64>; 2]>) -> OpResult<Self> {
        if segments.is_empty() {
            return Err(OpError::InvalidGeometry(
                "SegmentBvh requires at least one segment".to_string(),
            ));
        }
        let len = segments.len();
        let mut nodes = Vec::with_capacity(len * 2);
        Self::build_node(&mut segments, &mut nodes, 0, len);
        Ok(Self { segments, nodes })
    }

    fn build_node(
        segments: &mut [[Point3<f64>; 2]],
        nodes: &mut Vec<BvhNode>,
        start: usize,
        end: usize,
    ) -> usize {
        let node_idx = nodes.len();
        let (min, max) = seg_slice_bounds(&segments[start..end]);
        nodes.push(BvhNode {
            min,
            max,
            first: start,
            right: 0,
            count: end - start,
        });

        let count = end - start;
        if count <= 4 {
            return node_idx;
        }

        let extent = max - min;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };

        let mid = start + count / 2;
        segments[start..end].select_nth_unstable_by(mid - start, |a, b| {
            let ca = a[0][axis] + a[1][axis];
            let cb = b[0][axis] + b[1][axis];
            ca.total_cmp(&cb)
        });

        let left_idx = Self::build_node(segments, nodes, start, mid);
        let right_idx = Self::build_node(segments, nodes, mid, end);
        nodes[node_idx].first = left_idx;
        nodes[node_idx].right = right_idx;
        nodes[node_idx].count = 0;
        node_idx
    }

    fn distance(&self, p: Point3<f64>) -> f64 {
        let mut best_d2 = f64::INFINITY;
        let mut stack = Vec::with_capacity(32);
        stack.push(0usize);

        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx];
            if aabb_dist_sq(p, node.min, node.max) >= best_d2 {
                continue;
            }
            if node.count > 0 {
                for &[a, b] in &self.segments[node.first..node.first + node.count] {
                    let d2 = point_segment_dist_sq(p, a, b);
                    if d2 < best_d2 {
                        best_d2 = d2;
                    }
                }
            } else {
                let left = node.first;
                let right = node.right;
                let d2_l = aabb_dist_sq(p, self.nodes[left].min, self.nodes[left].max);
                let d2_r = aabb_dist_sq(p, self.nodes[right].min, self.nodes[right].max);
                if d2_l < d2_r {
                    if d2_r < best_d2 {
                        stack.push(right);
                    }
                    if d2_l < best_d2 {
                        stack.push(left);
                    }
                } else {
                    if d2_l < best_d2 {
                        stack.push(left);
                    }
                    if d2_r < best_d2 {
                        stack.push(right);
                    }
                }
            }
        }
        best_d2.sqrt()
    }
}

fn tri_slice_bounds(tris: &[[Point3<f64>; 3]]) -> (Point3<f64>, Point3<f64>) {
    let mut min = tris[0][0];
    let mut max = tris[0][0];
    for tri in tris {
        for &p in tri {
            min.x = min.x.min(p.x);
            min.y = min.y.min(p.y);
            min.z = min.z.min(p.z);
            max.x = max.x.max(p.x);
            max.y = max.y.max(p.y);
            max.z = max.z.max(p.z);
        }
    }
    (min, max)
}

fn seg_slice_bounds(segs: &[[Point3<f64>; 2]]) -> (Point3<f64>, Point3<f64>) {
    let mut min = segs[0][0];
    let mut max = segs[0][0];
    for seg in segs {
        for &p in seg {
            min.x = min.x.min(p.x);
            min.y = min.y.min(p.y);
            min.z = min.z.min(p.z);
            max.x = max.x.max(p.x);
            max.y = max.y.max(p.y);
            max.z = max.z.max(p.z);
        }
    }
    (min, max)
}

#[inline]
fn aabb_dist_sq(p: Point3<f64>, min: Point3<f64>, max: Point3<f64>) -> f64 {
    let dx = if p.x < min.x {
        min.x - p.x
    } else if p.x > max.x {
        p.x - max.x
    } else {
        0.0
    };
    let dy = if p.y < min.y {
        min.y - p.y
    } else if p.y > max.y {
        p.y - max.y
    } else {
        0.0
    };
    let dz = if p.z < min.z {
        min.z - p.z
    } else if p.z > max.z {
        p.z - max.z
    } else {
        0.0
    };
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn point_segment_dist_sq(p: Point3<f64>, a: Point3<f64>, b: Point3<f64>) -> f64 {
    let ab = b - a;
    let ap = p - a;
    let ab2 = ab.norm_squared();
    let t = if ab2 > 0.0 {
        (ap.dot(&ab) / ab2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (p - (a + ab * t)).norm_squared()
}

#[inline]
fn point_triangle_dist_sq(p: Point3<f64>, a: Point3<f64>, b: Point3<f64>, c: Point3<f64>) -> f64 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;

    let d1 = ab.dot(&ap);
    let d2 = ac.dot(&ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (p - a).norm_squared();
    }

    let bp = p - b;
    let d3 = ab.dot(&bp);
    let d4 = ac.dot(&bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (p - b).norm_squared();
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (p - (a + ab * v)).norm_squared();
    }

    let cp = p - c;
    let d5 = ab.dot(&cp);
    let d6 = ac.dot(&cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (p - c).norm_squared();
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (p - (a + ac * w)).norm_squared();
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).norm_squared();
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (p - (a + ab * v + ac * w)).norm_squared()
}

fn polygon_boundary_distance_2d(p: Vec2, loops: &[Vec<Vec2>]) -> f64 {
    let mut min_d2 = f64::INFINITY;
    for poly in loops {
        for i in 0..poly.len() {
            let a = poly[i];
            let b = poly[(i + 1) % poly.len()];
            let abx = b.x - a.x;
            let aby = b.y - a.y;
            let apx = p.x - a.x;
            let apy = p.y - a.y;
            let ab2 = abx * abx + aby * aby;
            let t = if ab2 > 0.0 {
                ((apx * abx + apy * aby) / ab2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let dx = p.x - (a.x + t * abx);
            let dy = p.y - (a.y + t * aby);
            let d2 = dx * dx + dy * dy;
            if d2 < min_d2 {
                min_d2 = d2;
            }
        }
    }
    min_d2.sqrt()
}

fn signed_polygon_distance_2d(p: Vec2, loops: &[Vec<Vec2>]) -> f64 {
    let d = polygon_boundary_distance_2d(p, loops);
    let mut inside = false;
    for poly in loops {
        for i in 0..poly.len() {
            let a = poly[i];
            let b = poly[(i + 1) % poly.len()];
            if (a.y > p.y) != (b.y > p.y) {
                let x_int = (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x;
                if p.x < x_int {
                    inside = !inside;
                }
            }
        }
    }
    if inside {
        -d
    } else {
        d
    }
}
