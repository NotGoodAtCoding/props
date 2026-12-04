//! Rigid ICP scan registration, landmark-weighted Horn alignment, PCA multi-start,
//! signed surface deviation heatmaps, exact clipped volume tracking, and 10 mm circumference tables.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use nalgebra::Matrix4;
use serde::{Deserialize, Serialize};

use op_core::{math3d, OpError, OpResult, TriMesh, Vec3};

#[cfg(feature = "sdf")]
use crate::sdf::BvhSurfaceQuery;

/// Default anatomical bony landmarks weighted heavily during longitudinal ICP to prevent
/// soft-tissue atrophy Z-slide bias along tapered residual limbs.
pub const DEFAULT_BONY_LANDMARKS: &[&str] =
    &["patella", "tibial_crest", "fibular_head", "distal_end"];

/// Quantitative comparison between a baseline scan and an aligned follow-up/rectified scan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScanComparisonResult {
    pub aligned_followup: TriMesh,
    pub rmse_mm: f64,
    pub mean_signed_dev_mm: f64,
    pub max_abs_dev_mm: f64,
    pub baseline_volume_ml: f64,
    pub followup_volume_ml: f64,
    pub volume_change_pct: f64,
    pub per_vertex_dev_mm: Vec<f64>,
    pub icp_iterations: usize,
}

/// Configuration for landmark-weighted longitudinal scan registration and atrophy diffing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct AtrophyDiffConfig {
    /// Whether to run rigid alignment before measuring surface deviations and volume change.
    pub align_icp: bool,
    /// Maximum ICP refinement iterations.
    pub max_iters: usize,
    /// Number of surface sample points used during ICP alignment.
    pub sample_count: usize,
    /// Convergence tolerance on incremental alignment RMS delta (`mm`).
    pub tol_mm: f64,
    /// Fraction of soft-tissue surface correspondences retained per iteration (`0.5..=1.0`).
    pub trim_fraction: f64,
    /// Z-axis spacing (`mm`) for the cross-sectional circumference delta table (default `10.0`).
    pub slice_interval_mm: f64,
    /// Alignment weight assigned to bony landmarks (`w_bony`, default `20.0`).
    pub bony_weight: f64,
    /// Alignment weight assigned to soft-tissue correspondences (`w_soft`, default `1.0`).
    pub soft_tissue_weight: f64,
    /// Neighborhood radius (`mm`) around bony landmarks receiving elevated surface weights.
    pub bony_landmark_radius_mm: f64,
    /// Landmark names treated as bony anchors.
    pub bony_landmarks: Vec<String>,
    /// Optional anatomical landmark coordinates on the baseline scan (`mm`).
    pub baseline_landmarks: BTreeMap<String, Vec3>,
    /// Optional anatomical landmark coordinates on the follow-up scan (`mm`).
    pub followup_landmarks: BTreeMap<String, Vec3>,
}

impl Default for AtrophyDiffConfig {
    fn default() -> Self {
        Self {
            align_icp: true,
            max_iters: 40,
            sample_count: 480,
            tol_mm: 1e-4,
            trim_fraction: 0.85,
            slice_interval_mm: 10.0,
            bony_weight: 20.0,
            soft_tissue_weight: 1.0,
            bony_landmark_radius_mm: 18.0,
            bony_landmarks: DEFAULT_BONY_LANDMARKS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            baseline_landmarks: BTreeMap::new(),
            followup_landmarks: BTreeMap::new(),
        }
    }
}

impl AtrophyDiffConfig {
    /// Attaches baseline and follow-up anatomical landmark maps (`mm`).
    pub fn with_landmarks(
        mut self,
        baseline_landmarks: BTreeMap<String, Vec3>,
        followup_landmarks: BTreeMap<String, Vec3>,
    ) -> Self {
        self.baseline_landmarks = baseline_landmarks;
        self.followup_landmarks = followup_landmarks;
        self
    }

    /// Validates numeric parameters and landmark coordinates.
    pub fn validate(&self) -> OpResult<()> {
        if self.max_iters == 0 || self.sample_count == 0 {
            return Err(OpError::invalid_parameter(
                "icp",
                "max_iters and sample_count must be >= 1",
            ));
        }
        if !self.tol_mm.is_finite() || self.tol_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "tol_mm",
                "tol_mm must be finite and > 0",
            ));
        }
        if !self.trim_fraction.is_finite() || !(0.5..=1.0).contains(&self.trim_fraction) {
            return Err(OpError::invalid_parameter(
                "trim_fraction",
                "trim_fraction must be finite and in [0.5, 1.0]",
            ));
        }
        if !self.slice_interval_mm.is_finite() || self.slice_interval_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "slice_interval_mm",
                "slice_interval_mm must be finite and > 0",
            ));
        }
        if !self.bony_weight.is_finite() || self.bony_weight <= 0.0 {
            return Err(OpError::invalid_parameter(
                "bony_weight",
                "bony_weight must be finite and > 0",
            ));
        }
        if !self.soft_tissue_weight.is_finite() || self.soft_tissue_weight <= 0.0 {
            return Err(OpError::invalid_parameter(
                "soft_tissue_weight",
                "soft_tissue_weight must be finite and > 0",
            ));
        }
        if !self.bony_landmark_radius_mm.is_finite() || self.bony_landmark_radius_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "bony_landmark_radius_mm",
                "bony_landmark_radius_mm must be finite and >= 0",
            ));
        }
        for (name, pt) in &self.baseline_landmarks {
            if !pt.is_finite() {
                return Err(OpError::invalid_parameter(
                    "baseline_landmarks",
                    format!("landmark '{name}' has non-finite coordinates"),
                ));
            }
        }
        for (name, pt) in &self.followup_landmarks {
            if !pt.is_finite() {
                return Err(OpError::invalid_parameter(
                    "followup_landmarks",
                    format!("landmark '{name}' has non-finite coordinates"),
                ));
            }
        }
        Ok(())
    }
}

/// Cross-sectional taut-tape circumference delta at a single Z level (`mm`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct CircumferenceDeltaRow {
    pub z_mm: f64,
    pub baseline_circumference_mm: f64,
    pub followup_circumference_mm: f64,
    pub delta_circumference_mm: f64,
    pub delta_circumference_pct: f64,
    pub baseline_area_mm2: f64,
    pub followup_area_mm2: f64,
}

/// Quantitative longitudinal atrophy/swelling comparison between baseline and follow-up scans.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct LongitudinalDiffResult {
    pub aligned_followup: TriMesh,
    pub rotation: [[f64; 3]; 3],
    pub translation_mm: Vec3,
    pub rmse_mm: f64,
    pub icp_convergence_rmse_mm: f64,
    pub mean_signed_dev_mm: f64,
    pub max_abs_dev_mm: f64,
    pub common_z_range_mm: [f64; 2],
    pub baseline_volume_ml: f64,
    pub followup_volume_ml: f64,
    pub delta_volume_ml: f64,
    pub volume_change_pct: f64,
    pub per_vertex_dev_mm: Vec<f64>,
    pub circumference_deltas: Vec<CircumferenceDeltaRow>,
    pub icp_iterations: usize,
    pub used_landmark_init: bool,
}

#[inline]
fn mat3_mul_vec(r: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        r[0][0] * v.x + r[0][1] * v.y + r[0][2] * v.z,
        r[1][0] * v.x + r[1][1] * v.y + r[1][2] * v.z,
        r[2][0] * v.x + r[2][1] * v.y + r[2][2] * v.z,
    )
}

#[inline]
fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[inline]
fn compose_rigid(
    r_outer: &[[f64; 3]; 3],
    t_outer: Vec3,
    r_inner: &[[f64; 3]; 3],
    t_inner: Vec3,
) -> ([[f64; 3]; 3], Vec3) {
    let r = mat3_mul(r_outer, r_inner);
    let t = math3d::v_add(mat3_mul_vec(r_outer, t_inner), t_outer);
    (r, t)
}

#[inline]
fn quat_to_mat3(w: f64, x: f64, y: f64, z: f64) -> [[f64; 3]; 3] {
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

fn rodrigues_matrix(axis: Vec3, angle_rad: f64) -> [[f64; 3]; 3] {
    let u = math3d::v_unit(axis, Vec3::new(0.0, 0.0, 1.0));
    let c = angle_rad.cos();
    let s = angle_rad.sin();
    let oc = 1.0 - c;
    [
        [
            c + u.x * u.x * oc,
            u.x * u.y * oc - u.z * s,
            u.x * u.z * oc + u.y * s,
        ],
        [
            u.y * u.x * oc + u.z * s,
            c + u.y * u.y * oc,
            u.y * u.z * oc - u.x * s,
        ],
        [
            u.z * u.x * oc - u.y * s,
            u.z * u.y * oc + u.x * s,
            c + u.z * u.z * oc,
        ],
    ]
}

fn weighted_horn_inner(
    src_pts: &[Vec3],
    dst_pts: &[Vec3],
    weights: Option<&[f64]>,
) -> OpResult<([[f64; 3]; 3], Vec3)> {
    if src_pts.is_empty() || src_pts.len() != dst_pts.len() {
        return Err(OpError::invalid_parameter(
            "src_pts",
            "src_pts and dst_pts must be non-empty and have equal length",
        ));
    }
    if let Some(w) = weights {
        if w.len() != src_pts.len() {
            return Err(OpError::invalid_parameter(
                "weights",
                "weights must have the same length as src_pts and dst_pts",
            ));
        }
    }

    let mut total_w = 0.0_f64;
    let mut cs = Vec3::default();
    let mut cd = Vec3::default();
    for (idx, (p, q)) in src_pts.iter().zip(dst_pts).enumerate() {
        if !p.is_finite() || !q.is_finite() {
            return Err(OpError::InvalidGeometry(
                "point sets contain non-finite coordinates".to_string(),
            ));
        }
        let w = match weights {
            Some(ws) => {
                let wi = ws[idx];
                if !wi.is_finite() || wi < 0.0 {
                    return Err(OpError::invalid_parameter(
                        "weights",
                        "all weights must be finite and >= 0",
                    ));
                }
                wi
            }
            None => 1.0,
        };
        total_w += w;
        cs.x += w * p.x;
        cs.y += w * p.y;
        cs.z += w * p.z;
        cd.x += w * q.x;
        cd.y += w * q.y;
        cd.z += w * q.z;
    }

    if !total_w.is_finite() || total_w <= 1e-12 {
        return Err(OpError::invalid_parameter(
            "weights",
            "sum of weights must be finite and > 0",
        ));
    }

    let inv_w = 1.0 / total_w;
    cs = math3d::v_scale(cs, inv_w);
    cd = math3d::v_scale(cd, inv_w);

    let (mut sxx, mut sxy, mut sxz) = (0.0, 0.0, 0.0);
    let (mut syx, mut syy, mut syz) = (0.0, 0.0, 0.0);
    let (mut szx, mut szy, mut szz) = (0.0, 0.0, 0.0);

    for (idx, (p, q)) in src_pts.iter().zip(dst_pts).enumerate() {
        let w = weights.map_or(1.0, |ws| ws[idx]);
        if w == 0.0 {
            continue;
        }
        let px = p.x - cs.x;
        let py = p.y - cs.y;
        let pz = p.z - cs.z;
        let qx = q.x - cd.x;
        let qy = q.y - cd.y;
        let qz = q.z - cd.z;
        sxx += w * px * qx;
        sxy += w * px * qy;
        sxz += w * px * qz;
        syx += w * py * qx;
        syy += w * py * qy;
        syz += w * py * qz;
        szx += w * pz * qx;
        szy += w * pz * qy;
        szz += w * pz * qz;
    }

    let n_mat = Matrix4::new(
        sxx + syy + szz,
        syz - szy,
        szx - sxz,
        sxy - syx,
        syz - szy,
        sxx - syy - szz,
        sxy + syx,
        szx + sxz,
        szx - sxz,
        sxy + syx,
        -sxx + syy - szz,
        syz + szy,
        sxy - syx,
        szx + sxz,
        syz + szy,
        -sxx - syy + szz,
    );

    let eig = n_mat.symmetric_eigen();
    let mut best_idx = 0usize;
    let mut best_val = eig.eigenvalues[0];
    for i in 1..4 {
        if eig.eigenvalues[i] > best_val {
            best_val = eig.eigenvalues[i];
            best_idx = i;
        }
    }
    let qcol = eig.eigenvectors.column(best_idx);
    let qnorm = qcol.norm();
    if !qnorm.is_finite() || qnorm <= 1e-12 {
        return Err(OpError::InvalidGeometry(
            "degenerate eigenvector in Horn rigid registration".to_string(),
        ));
    }
    let w = qcol[0] / qnorm;
    let x = qcol[1] / qnorm;
    let y = qcol[2] / qnorm;
    let z = qcol[3] / qnorm;

    let rot = quat_to_mat3(w, x, y, z);
    let rc = mat3_mul_vec(&rot, cs);
    let t = math3d::v_sub(cd, rc);
    Ok((rot, t))
}

/// Computes the least-squares rigid transform `(R, t)` mapping `src_pts` onto `dst_pts`
/// via Horn's unit-quaternion method.
pub fn horn_rigid_transform(
    src_pts: &[Vec3],
    dst_pts: &[Vec3],
) -> OpResult<([[f64; 3]; 3], Vec3)> {
    weighted_horn_inner(src_pts, dst_pts, None)
}

/// Computes the weighted least-squares rigid transform `(R, t)` mapping `src_pts` onto `dst_pts`
/// via Horn's unit-quaternion method, anchoring high-weight bony landmarks against soft-tissue drift.
pub fn weighted_horn_rigid_transform(
    src_pts: &[Vec3],
    dst_pts: &[Vec3],
    weights: &[f64],
) -> OpResult<([[f64; 3]; 3], Vec3)> {
    weighted_horn_inner(src_pts, dst_pts, Some(weights))
}

fn build_spatial_hash(points: &[Vec3], cell_mm: f64) -> BTreeMap<(i32, i32, i32), Vec<usize>> {
    let mut grid: BTreeMap<(i32, i32, i32), Vec<usize>> = BTreeMap::new();
    let inv = 1.0 / cell_mm;
    for (i, p) in points.iter().enumerate() {
        let key = (
            (p.x * inv).floor() as i32,
            (p.y * inv).floor() as i32,
            (p.z * inv).floor() as i32,
        );
        grid.entry(key).or_default().push(i);
    }
    grid
}

fn nearest_index(
    pt: Vec3,
    target: &[Vec3],
    grid: &BTreeMap<(i32, i32, i32), Vec<usize>>,
    cell_mm: f64,
) -> usize {
    let inv = 1.0 / cell_mm;
    let gx = (pt.x * inv).floor() as i32;
    let gy = (pt.y * inv).floor() as i32;
    let gz = (pt.z * inv).floor() as i32;

    let mut best_i: Option<usize> = None;
    let mut best_d2 = f64::INFINITY;
    for r in 1..=2_i32 {
        for dx in -r..=r {
            for dy in -r..=r {
                for dz in -r..=r {
                    if r == 2 && dx.abs().max(dy.abs()).max(dz.abs()) < 2 {
                        continue;
                    }
                    if let Some(indices) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                        for &j in indices {
                            let q = target[j];
                            let dxp = pt.x - q.x;
                            let dyp = pt.y - q.y;
                            let dzp = pt.z - q.z;
                            let d2 = dxp * dxp + dyp * dyp + dzp * dzp;
                            if d2 < best_d2 {
                                best_d2 = d2;
                                best_i = Some(j);
                            }
                        }
                    }
                }
            }
        }
        if let Some(idx) = best_i {
            return idx;
        }
    }

    let mut fallback_idx = 0usize;
    for (j, &q) in target.iter().enumerate() {
        let dxp = pt.x - q.x;
        let dyp = pt.y - q.y;
        let dzp = pt.z - q.z;
        let d2 = dxp * dxp + dyp * dyp + dzp * dzp;
        if d2 < best_d2 {
            best_d2 = d2;
            fallback_idx = j;
        }
    }
    fallback_idx
}

#[cfg(not(feature = "sdf"))]
fn closest_point_on_triangle_vec3(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;

    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

enum SurfaceLookup {
    #[cfg(feature = "sdf")]
    Bvh(BvhSurfaceQuery),
    #[cfg(not(feature = "sdf"))]
    Hash {
        mesh: TriMesh,
        vertex_normals: Vec<Vec3>,
        vertex_faces: Vec<Vec<usize>>,
        grid: BTreeMap<(i32, i32, i32), Vec<usize>>,
    },
}

impl SurfaceLookup {
    fn new(mesh: &TriMesh) -> OpResult<Self> {
        #[cfg(feature = "sdf")]
        {
            Ok(Self::Bvh(BvhSurfaceQuery::try_new(mesh)?))
        }
        #[cfg(not(feature = "sdf"))]
        {
            mesh.validate()?;
            let mut vertex_faces = vec![Vec::new(); mesh.vertices.len()];
            for (fi, &[a, b, c]) in mesh.faces.iter().enumerate() {
                vertex_faces[a].push(fi);
                vertex_faces[b].push(fi);
                vertex_faces[c].push(fi);
            }
            let vertex_normals = mesh.vertex_normals();
            let grid = build_spatial_hash(&mesh.vertices, 8.0);
            Ok(Self::Hash {
                mesh: mesh.clone(),
                vertex_normals,
                vertex_faces,
                grid,
            })
        }
    }

    #[inline]
    fn closest_point_and_normal(&self, p: Vec3) -> (Vec3, Vec3, f64) {
        match self {
            #[cfg(feature = "sdf")]
            Self::Bvh(query) => query.closest_point(p),
            #[cfg(not(feature = "sdf"))]
            Self::Hash {
                mesh,
                vertex_normals,
                vertex_faces,
                grid,
            } => {
                let vi = nearest_index(p, &mesh.vertices, grid, 8.0);
                let mut best_q = mesh.vertices[vi];
                let mut best_d2 = (p - best_q).dot(p - best_q);
                for &fi in &vertex_faces[vi] {
                    let [ia, ib, ic] = mesh.faces[fi];
                    let q = closest_point_on_triangle_vec3(
                        p,
                        mesh.vertices[ia],
                        mesh.vertices[ib],
                        mesh.vertices[ic],
                    );
                    let d = p - q;
                    let d2 = d.dot(d);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_q = q;
                    }
                }
                (best_q, vertex_normals[vi], best_d2.sqrt())
            }
        }
    }

    #[inline]
    fn signed_deviation(&self, baseline_pt: Vec3, _baseline_normal: Vec3) -> f64 {
        match self {
            #[cfg(feature = "sdf")]
            Self::Bvh(query) => -query.signed_distance(baseline_pt),
            #[cfg(not(feature = "sdf"))]
            Self::Hash { .. } => {
                let (q, _, _) = self.closest_point_and_normal(baseline_pt);
                math3d::v_dot(math3d::v_sub(q, baseline_pt), _baseline_normal)
            }
        }
    }
}

/// Rigidly aligns `source_mesh` onto `target_mesh` using trimmed point-to-point ICP.
pub fn icp_align_scans(
    source_mesh: &TriMesh,
    target_mesh: &TriMesh,
    max_iters: usize,
    sample_count: usize,
    tol_mm: f64,
) -> OpResult<(TriMesh, usize)> {
    source_mesh.validate()?;
    target_mesh.validate()?;
    if max_iters == 0 || sample_count == 0 {
        return Err(OpError::invalid_parameter(
            "icp",
            "max_iters and sample_count must be >= 1",
        ));
    }
    if !tol_mm.is_finite() || tol_mm <= 0.0 {
        return Err(OpError::invalid_parameter(
            "tol_mm",
            "tol_mm must be finite and > 0",
        ));
    }

    let dst_verts = &target_mesh.vertices;
    let grid = build_spatial_hash(dst_verts, 8.0);

    let shift = math3d::v_sub(target_mesh.centroid(), source_mesh.centroid());
    let mut cur_verts: Vec<Vec3> = source_mesh
        .vertices
        .iter()
        .map(|&v| math3d::v_add(v, shift))
        .collect();

    let step = (cur_verts.len() / sample_count).max(1);
    let sample_indices: Vec<usize> = (0..cur_verts.len()).step_by(step).collect();
    let mut prev_rmse = f64::INFINITY;
    let mut iters_done = 0usize;

    let mut dists: Vec<(f64, usize)> = Vec::with_capacity(sample_indices.len());
    let mut inlier_src: Vec<Vec3> = Vec::with_capacity(sample_indices.len());
    let mut inlier_dst: Vec<Vec3> = Vec::with_capacity(sample_indices.len());

    for it in 1..=max_iters {
        iters_done = it;
        dists.clear();
        let src_sample: Vec<Vec3> = sample_indices.iter().map(|&i| cur_verts[i]).collect();
        let dst_sample: Vec<Vec3> = src_sample
            .iter()
            .map(|&p| dst_verts[nearest_index(p, dst_verts, &grid, 8.0)])
            .collect();

        for (idx, (&p, &q)) in src_sample.iter().zip(&dst_sample).enumerate() {
            let d = math3d::v_sub(p, q);
            dists.push((math3d::v_dot(d, d), idx));
        }
        dists.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Trim top 15% outlier distances so local atrophy or relief does not skew rigid fit.
        let keep_n = ((0.85 * dists.len() as f64) as usize)
            .max(12)
            .min(dists.len());
        inlier_src.clear();
        inlier_dst.clear();
        let mut sum_d2 = 0.0_f64;
        for &(d2, idx) in &dists[..keep_n] {
            inlier_src.push(src_sample[idx]);
            inlier_dst.push(dst_sample[idx]);
            sum_d2 += d2;
        }

        let (rot, t) = horn_rigid_transform(&inlier_src, &inlier_dst)?;
        for v in &mut cur_verts {
            *v = math3d::v_add(mat3_mul_vec(&rot, *v), t);
        }

        let rmse = (sum_d2 / keep_n as f64).sqrt();
        if (prev_rmse - rmse).abs() < tol_mm {
            break;
        }
        prev_rmse = rmse;
    }

    let aligned = TriMesh::try_new(cur_verts, source_mesh.faces.clone())?;
    Ok((aligned, iters_done))
}

struct PcaBasis {
    centroid: Vec3,
    axes: [Vec3; 3],
    evals: [f64; 3],
}

fn pca_right_handed_basis(mesh: &TriMesh) -> PcaBasis {
    let c = mesh.centroid();
    let mut cov = [[0.0_f64; 3]; 3];
    for &v in &mesh.vertices {
        let d = math3d::v_sub(v, c);
        cov[0][0] += d.x * d.x;
        cov[0][1] += d.x * d.y;
        cov[0][2] += d.x * d.z;
        cov[1][1] += d.y * d.y;
        cov[1][2] += d.y * d.z;
        cov[2][2] += d.z * d.z;
    }
    cov[1][0] = cov[0][1];
    cov[2][0] = cov[0][2];
    cov[2][1] = cov[1][2];

    let inv_n = 1.0 / (mesh.vertices.len().max(1) as f64);
    for row in &mut cov {
        for val in row.iter_mut() {
            *val *= inv_n;
        }
    }

    let (evals, mut axes) = math3d::jacobi_eigen_3x3(cov, 50);
    if math3d::v_dot(math3d::v_cross(axes[0], axes[1]), axes[2]) < 0.0 {
        axes[2] = math3d::v_scale(axes[2], -1.0);
    }
    PcaBasis {
        centroid: c,
        axes,
        evals,
    }
}

#[inline]
fn scale_transverse_about_axis(p: Vec3, origin: Vec3, axis: Vec3, alpha_perp: f64) -> Vec3 {
    if (alpha_perp - 1.0).abs() < 1e-9 {
        return p;
    }
    let d = math3d::v_sub(p, origin);
    let axial = math3d::v_dot(d, axis);
    let perp = math3d::v_sub(d, math3d::v_scale(axis, axial));
    math3d::v_add(
        origin,
        math3d::v_add(math3d::v_scale(axis, axial), math3d::v_scale(perp, alpha_perp)),
    )
}

fn estimate_median_transverse_ratio(
    source_verts: &[Vec3],
    sample_indices: &[usize],
    target_lookup: &SurfaceLookup,
    dst_origin: Vec3,
    dst_axis: Vec3,
    rot: &[[f64; 3]; 3],
    trans: Vec3,
) -> f64 {
    let mut ratios = Vec::with_capacity(sample_indices.len());
    for &idx in sample_indices {
        let p = math3d::v_add(mat3_mul_vec(rot, source_verts[idx]), trans);
        let (q, _, _) = target_lookup.closest_point_and_normal(p);
        let dp = math3d::v_sub(p, dst_origin);
        let rp = math3d::v_sub(dp, math3d::v_scale(dst_axis, math3d::v_dot(dp, dst_axis)));
        let rp2 = math3d::v_dot(rp, rp);
        if rp2 < 25.0 {
            continue;
        }
        let dq = math3d::v_sub(q, dst_origin);
        let rq = math3d::v_sub(dq, math3d::v_scale(dst_axis, math3d::v_dot(dq, dst_axis)));
        let ratio = math3d::v_dot(rq, rp) / rp2;
        if ratio.is_finite() && (0.75..=1.35).contains(&ratio) {
            ratios.push(ratio);
        }
    }
    if ratios.len() < 8 {
        return 1.0;
    }
    ratios.sort_by(|a, b| a.total_cmp(b));
    let med = ratios[ratios.len() / 2];
    if (med - 1.0).abs() < 0.003 {
        1.0
    } else {
        med.clamp(0.75, 1.35)
    }
}

fn basis_align_rotation(dst: &[Vec3; 3], src: &[Vec3; 3], signs: [f64; 3]) -> [[f64; 3]; 3] {
    let mut r = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        let s0 = signs[i];
        let d = [dst[i].x, dst[i].y, dst[i].z];
        let u = [src[i].x, src[i].y, src[i].z];
        for row in 0..3 {
            for col in 0..3 {
                r[row][col] += s0 * d[row] * u[col];
            }
        }
    }
    r
}

fn is_bony_landmark(name: &str, bony_list: &[String]) -> bool {
    bony_list.iter().any(|b| b == name)
}

#[derive(Clone)]
struct PairedLandmark {
    src: Vec3,
    dst: Vec3,
    weight: f64,
}

fn collect_paired_landmarks(config: &AtrophyDiffConfig) -> Vec<PairedLandmark> {
    let mut out = Vec::new();
    for (name, &dst) in &config.baseline_landmarks {
        if let Some(&src) = config.followup_landmarks.get(name) {
            let weight = if is_bony_landmark(name, &config.bony_landmarks) {
                config.bony_weight
            } else {
                config.soft_tissue_weight
            };
            out.push(PairedLandmark { src, dst, weight });
        }
    }
    out
}

fn collect_bony_anchor_points(config: &AtrophyDiffConfig) -> Vec<Vec3> {
    let mut anchors = Vec::new();
    for name in &config.bony_landmarks {
        if let Some(&pt) = config.baseline_landmarks.get(name) {
            anchors.push(pt);
        }
    }
    if anchors.is_empty() && !config.baseline_landmarks.is_empty() {
        for &pt in config.baseline_landmarks.values() {
            anchors.push(pt);
        }
    }
    anchors
}

fn compute_sample_indices(len: usize, sample_count: usize) -> Vec<usize> {
    let step = (len / sample_count).max(1);
    (0..len).step_by(step).collect()
}

fn score_pose_trimmed_mse(
    sample_pts: &[Vec3],
    target_lookup: &SurfaceLookup,
    rot: &[[f64; 3]; 3],
    trans: Vec3,
    trim_fraction: f64,
) -> f64 {
    let mut d2s: Vec<f64> = sample_pts
        .iter()
        .map(|&v| {
            let p = math3d::v_add(mat3_mul_vec(rot, v), trans);
            let (_, _, d) = target_lookup.closest_point_and_normal(p);
            d * d
        })
        .collect();
    d2s.sort_by(|a, b| a.total_cmp(b));
    let keep = ((trim_fraction * d2s.len() as f64) as usize)
        .max(8)
        .min(d2s.len());
    d2s[..keep].iter().sum::<f64>() / keep as f64
}

struct IcpAlignContext<'a> {
    target_lookup: &'a SurfaceLookup,
    paired_landmarks: &'a [PairedLandmark],
    bony_anchors: &'a [Vec3],
    config: &'a AtrophyDiffConfig,
}

fn run_weighted_icp_steps(
    source_verts: &[Vec3],
    sample_indices: &[usize],
    ctx: &IcpAlignContext<'_>,
    use_surface_bony_weights: bool,
    init_pose: ([[f64; 3]; 3], Vec3),
    max_iters: usize,
) -> OpResult<([[f64; 3]; 3], Vec3, f64, usize)> {
    let target_lookup = ctx.target_lookup;
    let paired_landmarks = ctx.paired_landmarks;
    let bony_anchors = ctx.bony_anchors;
    let config = ctx.config;
    let (mut rot, mut trans) = init_pose;
    let mut prev_rmse = f64::INFINITY;
    let mut iters_done = 0usize;
    let r2_bony = if use_surface_bony_weights {
        config.bony_landmark_radius_mm * config.bony_landmark_radius_mm
    } else {
        0.0
    };

    let mut soft_dists: Vec<(f64, usize)> = Vec::with_capacity(sample_indices.len());
    let mut bony_samples: Vec<(Vec3, Vec3, f64)> = Vec::with_capacity(sample_indices.len());
    let mut soft_samples: Vec<(Vec3, Vec3)> = Vec::with_capacity(sample_indices.len());
    let mut fit_src: Vec<Vec3> = Vec::with_capacity(sample_indices.len() + paired_landmarks.len());
    let mut fit_dst: Vec<Vec3> = Vec::with_capacity(sample_indices.len() + paired_landmarks.len());
    let mut fit_w: Vec<f64> = Vec::with_capacity(sample_indices.len() + paired_landmarks.len());

    for it in 1..=max_iters {
        iters_done = it;
        soft_dists.clear();
        bony_samples.clear();
        soft_samples.clear();

        for &idx in sample_indices {
            let p = math3d::v_add(mat3_mul_vec(&rot, source_verts[idx]), trans);
            let (q, _, d) = target_lookup.closest_point_and_normal(p);
            let mut near_bony = false;
            if r2_bony > 0.0 {
                for &anchor in bony_anchors {
                    let da = math3d::v_sub(q, anchor);
                    if math3d::v_dot(da, da) <= r2_bony {
                        near_bony = true;
                        break;
                    }
                }
            }
            if near_bony {
                bony_samples.push((p, q, config.bony_weight));
            } else {
                let s_idx = soft_samples.len();
                soft_samples.push((p, q));
                soft_dists.push((d * d, s_idx));
            }
        }

        soft_dists.sort_by(|a, b| a.0.total_cmp(&b.0));
        let keep_soft = ((config.trim_fraction * soft_dists.len() as f64) as usize)
            .max(12.min(soft_dists.len()))
            .min(soft_dists.len());

        // Scale paired bony landmark weights relative to sample density when landmarks act as
        // consistent rigid bone anchors; if landmarks themselves scaled with atrophy, keep
        // balanced weights so asymmetric landmark positions don't bias transverse centering.
        let lm_scale = if paired_landmarks.is_empty() {
            1.0
        } else {
            (keep_soft as f64 / (paired_landmarks.len() as f64 * 4.0)).max(1.0)
        };

        fit_src.clear();
        fit_dst.clear();
        fit_w.clear();

        // Keep all bony-landmark anchors and bony-region points untrimmed so radial atrophy
        // or soft-tissue trim cannot discard the anatomical Z-anchors.
        for lm in paired_landmarks {
            let lp = math3d::v_add(mat3_mul_vec(&rot, lm.src), trans);
            fit_src.push(lp);
            fit_dst.push(lm.dst);
            fit_w.push(lm.weight * lm_scale);
        }
        for &(p, q, w) in &bony_samples {
            fit_src.push(p);
            fit_dst.push(q);
            fit_w.push(w);
        }

        let mut weighted_d2_sum = 0.0_f64;
        let mut weight_sum = 0.0_f64;
        for &(p, q, w) in &bony_samples {
            let d = math3d::v_sub(p, q);
            weighted_d2_sum += w * math3d::v_dot(d, d);
            weight_sum += w;
        }
        for lm in paired_landmarks {
            let lp = math3d::v_add(mat3_mul_vec(&rot, lm.src), trans);
            let d = math3d::v_sub(lp, lm.dst);
            let w = lm.weight * lm_scale;
            weighted_d2_sum += w * math3d::v_dot(d, d);
            weight_sum += w;
        }
        for &(d2, s_idx) in &soft_dists[..keep_soft] {
            let (p, q) = soft_samples[s_idx];
            fit_src.push(p);
            fit_dst.push(q);
            fit_w.push(config.soft_tissue_weight);
            weighted_d2_sum += config.soft_tissue_weight * d2;
            weight_sum += config.soft_tissue_weight;
        }

        if fit_src.len() < 3 {
            return Err(OpError::InvalidGeometry(
                "insufficient point correspondences for rigid alignment".to_string(),
            ));
        }

        let (step_r, step_t) = weighted_horn_rigid_transform(&fit_src, &fit_dst, &fit_w)?;
        (rot, trans) = compose_rigid(&step_r, step_t, &rot, trans);

        let rmse = (weighted_d2_sum / weight_sum.max(1e-12)).sqrt();
        if (prev_rmse - rmse).abs() < config.tol_mm {
            prev_rmse = rmse;
            break;
        }
        prev_rmse = rmse;
    }

    Ok((rot, trans, prev_rmse, iters_done))
}

fn build_transverse_proxy_verts(
    verts: &[Vec3],
    origin: Vec3,
    axis: Vec3,
    alpha_perp: f64,
) -> Vec<Vec3> {
    if (alpha_perp - 1.0).abs() < 1e-9 {
        return verts.to_vec();
    }
    verts
        .iter()
        .map(|&v| scale_transverse_about_axis(v, origin, axis, alpha_perp))
        .collect()
}

fn coarse_init_pose(
    source_mesh: &TriMesh,
    src_pca: &PcaBasis,
    dst_pca: &PcaBasis,
    ctx: &IcpAlignContext<'_>,
) -> OpResult<([[f64; 3]; 3], Vec3, f64, bool)> {
    let paired_landmarks = ctx.paired_landmarks;
    let target_lookup = ctx.target_lookup;
    let config = ctx.config;
    let c_src = src_pca.centroid;
    let u_src = &src_pca.axes;
    let evals_src = &src_pca.evals;
    let c_dst = dst_pca.centroid;
    let u_dst = &dst_pca.axes;
    let evals_dst = &dst_pca.evals;

    if paired_landmarks.len() >= 3 {
        let src: Vec<Vec3> = paired_landmarks.iter().map(|l| l.src).collect();
        let dst: Vec<Vec3> = paired_landmarks.iter().map(|l| l.dst).collect();
        let w: Vec<f64> = paired_landmarks.iter().map(|l| l.weight).collect();
        let (r, t) = weighted_horn_rigid_transform(&src, &dst, &w)?;
        return Ok((r, t, 1.0, true));
    }

    // PCA covariance principal-axis alignment testing all 4 proper sign flips x 8 Z-yaw seeds.
    let alpha_init = if evals_src[0] > 1.5 * evals_src[1] && evals_dst[0] > 1.5 * evals_dst[1] {
        let ratio = ((evals_dst[1] + evals_dst[2]).max(1e-6)
            / (evals_src[1] + evals_src[2]).max(1e-6))
        .sqrt();
        if (ratio - 1.0).abs() < 0.003 {
            1.0
        } else {
            ratio.clamp(0.75, 1.35)
        }
    } else {
        1.0
    };

    let proxy_verts = build_transverse_proxy_verts(&source_mesh.vertices, c_src, u_src[0], alpha_init);
    let coarse_indices = compute_sample_indices(proxy_verts.len(), 128);
    let coarse_pts: Vec<Vec3> = coarse_indices.iter().map(|&i| proxy_verts[i]).collect();

    const PROPER_FLIPS: [[f64; 3]; 4] = [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];

    let mut seeds: Vec<(f64, usize, [[f64; 3]; 3], Vec3)> = Vec::with_capacity(32);
    for (f_idx, &signs) in PROPER_FLIPS.iter().enumerate() {
        let r_pca = basis_align_rotation(u_dst, u_src, signs);
        for k in 0..8usize {
            let yaw = 2.0 * PI * (k as f64) / 8.0;
            let r_yaw = rodrigues_matrix(u_dst[0], yaw);
            let r_init = mat3_mul(&r_yaw, &r_pca);
            let t_init = math3d::v_sub(c_dst, mat3_mul_vec(&r_init, c_src));
            let score = score_pose_trimmed_mse(
                &coarse_pts,
                target_lookup,
                &r_init,
                t_init,
                config.trim_fraction,
            );
            seeds.push((score, f_idx * 8 + k, r_init, t_init));
        }
    }

    seeds.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut best_score = f64::INFINITY;
    let mut best_pose = (seeds[0].2, seeds[0].3);
    for &(_, _, r0, t0) in seeds.iter().take(6) {
        let (r_ref, t_ref, _, _) = run_weighted_icp_steps(
            &proxy_verts,
            &coarse_indices,
            ctx,
            true,
            (r0, t0),
            6,
        )?;
        let sc = score_pose_trimmed_mse(
            &coarse_pts,
            target_lookup,
            &r_ref,
            t_ref,
            config.trim_fraction,
        );
        if sc < best_score {
            best_score = sc;
            best_pose = (r_ref, t_ref);
        }
    }

    Ok((best_pose.0, best_pose.1, alpha_init, false))
}

fn clip_poly_plane(poly: &[Vec3], z_plane: f64, keep_above: bool) -> Vec<Vec3> {
    if poly.is_empty() {
        return Vec::new();
    }
    let inside = |p: Vec3| -> bool {
        if keep_above {
            p.z >= z_plane
        } else {
            p.z <= z_plane
        }
    };
    let intersect = |a: Vec3, b: Vec3| -> Vec3 {
        let denom = b.z - a.z;
        if denom.abs() < 1e-15 {
            Vec3::new(a.x, a.y, z_plane)
        } else {
            let t = ((z_plane - a.z) / denom).clamp(0.0, 1.0);
            Vec3::new(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), z_plane)
        }
    };

    let mut out = Vec::with_capacity(poly.len() + 2);
    let n = poly.len();
    for i in 0..n {
        let cur = poly[i];
        let nxt = poly[(i + 1) % n];
        let c_in = inside(cur);
        let n_in = inside(nxt);
        match (c_in, n_in) {
            (true, true) => out.push(nxt),
            (true, false) => out.push(intersect(cur, nxt)),
            (false, true) => {
                out.push(intersect(cur, nxt));
                out.push(nxt);
            }
            (false, false) => {}
        }
    }
    out
}

fn close_simple_boundary_loops(mesh: &TriMesh) -> TriMesh {
    let mut directed = BTreeMap::<(usize, usize), usize>::new();
    for &[a, b, c] in &mesh.faces {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            *directed.entry((u, v)).or_default() += 1;
        }
    }
    let mut next_map = BTreeMap::<usize, Vec<usize>>::new();
    for (&(u, v), &count) in &directed {
        if count == 1 && !directed.contains_key(&(v, u)) {
            // Reversed boundary edge closes the hole with matching outward winding.
            next_map.entry(v).or_default().push(u);
        }
    }
    if next_map.is_empty() {
        return mesh.clone();
    }

    let mut verts = mesh.vertices.clone();
    let mut faces = mesh.faces.clone();
    while let Some(&start) = next_map.keys().next() {
        let mut loop_verts = Vec::new();
        let mut cur = start;
        let mut closed = false;
        for _ in 0..=verts.len() {
            loop_verts.push(cur);
            let next = match next_map.get_mut(&cur) {
                Some(list) if !list.is_empty() => {
                    let n = list.remove(0);
                    if list.is_empty() {
                        next_map.remove(&cur);
                    }
                    n
                }
                _ => break,
            };
            if next == start {
                closed = true;
                break;
            }
            cur = next;
        }
        if closed && loop_verts.len() >= 3 {
            let mut center = Vec3::default();
            for &vi in &loop_verts {
                center = math3d::v_add(center, verts[vi]);
            }
            center = math3d::v_scale(center, 1.0 / loop_verts.len() as f64);
            let c_idx = verts.len();
            verts.push(center);
            for k in 0..loop_verts.len() {
                let u = loop_verts[k];
                let v = loop_verts[(k + 1) % loop_verts.len()];
                faces.push([u, v, c_idx]);
            }
        }
    }

    TriMesh::new(verts, faces)
}

/// Computes the exact signed volume (`mm^3`) of a closed mesh clipped to the slab `[z_lo, z_hi]`.
///
/// If the input mesh has an open proximal cuff (`boundary_edges > 0`), any simple boundary loops
/// are fan-capped before slab clipping so common-Z volume remains well-defined and translation-invariant.
pub fn clipped_signed_volume_mm3(mesh: &TriMesh, z_lo: f64, z_hi: f64) -> OpResult<f64> {
    mesh.validate()?;
    if !z_lo.is_finite() || !z_hi.is_finite() || z_lo >= z_hi {
        return Err(OpError::invalid_parameter(
            "z_bounds",
            format!("clipped Z interval [{z_lo}, {z_hi}] must be finite with z_lo < z_hi"),
        ));
    }

    let closed_mesh;
    let work_mesh = if mesh.edge_topology().boundary_edges == 0 {
        mesh
    } else {
        closed_mesh = close_simple_boundary_loops(mesh);
        &closed_mesh
    };

    let c = work_mesh.centroid();
    let shift = Vec3::new(c.x, c.y, 0.5 * (z_lo + z_hi));
    let z_lo_s = z_lo - shift.z;
    let z_hi_s = z_hi - shift.z;
    let eps = 1e-11_f64;

    let mut vol6 = 0.0_f64;
    for &[ia, ib, ic] in &work_mesh.faces {
        let va = math3d::v_sub(work_mesh.vertices[ia], shift);
        let vb = math3d::v_sub(work_mesh.vertices[ib], shift);
        let vc = math3d::v_sub(work_mesh.vertices[ic], shift);

        if va.z <= z_lo_s + eps && vb.z <= z_lo_s + eps && vc.z <= z_lo_s + eps {
            continue;
        }
        if va.z >= z_hi_s - eps && vb.z >= z_hi_s - eps && vc.z >= z_hi_s - eps {
            continue;
        }

        if va.z > z_lo_s + eps
            && vb.z > z_lo_s + eps
            && vc.z > z_lo_s + eps
            && va.z < z_hi_s - eps
            && vb.z < z_hi_s - eps
            && vc.z < z_hi_s - eps
        {
            vol6 += math3d::v_dot(va, math3d::v_cross(vb, vc));
            continue;
        }

        let poly_lo = clip_poly_plane(&[va, vb, vc], z_lo_s, true);
        let poly = clip_poly_plane(&poly_lo, z_hi_s, false);
        if poly.len() < 3 {
            continue;
        }

        for k in 1..(poly.len() - 1) {
            vol6 += math3d::v_dot(poly[0], math3d::v_cross(poly[k], poly[k + 1]));
        }

        for k in 0..poly.len() {
            let p0 = poly[k];
            let p1 = poly[(k + 1) % poly.len()];
            if (p0.z - z_hi_s).abs() <= eps && (p1.z - z_hi_s).abs() <= eps {
                vol6 += z_hi_s * (p1.x * p0.y - p1.y * p0.x);
            } else if (p0.z - z_lo_s).abs() <= eps && (p1.z - z_lo_s).abs() <= eps {
                vol6 += z_lo_s * (p1.x * p0.y - p1.y * p0.x);
            }
        }
    }

    Ok(vol6 / 6.0)
}

fn slice_volume_ml(mesh: &TriMesh, z_min: f64, z_max: f64, step_mm: f64) -> f64 {
    let mut total_mm3 = 0.0_f64;
    let mut z = z_min + 0.5 * step_mm;
    while z < z_max {
        let sl = mesh.slice_z(z);
        if sl.points >= 6 {
            total_mm3 += sl.hull_area_mm2 * step_mm;
        }
        z += step_mm;
    }
    total_mm3 / 1000.0
}

fn compute_circumference_deltas(
    baseline: &TriMesh,
    aligned_followup: &TriMesh,
    z_lo: f64,
    z_hi: f64,
    step_mm: f64,
) -> Vec<CircumferenceDeltaRow> {
    let margin = (0.15 * step_mm).min(0.25 * (z_hi - z_lo));
    let start_z = z_lo + margin;
    let end_z = z_hi - margin;
    if end_z <= start_z {
        return Vec::new();
    }

    let mut z_levels = Vec::new();
    let k_start = (start_z / step_mm).ceil() as i64;
    let k_end = (end_z / step_mm).floor() as i64;
    for k in k_start..=k_end {
        z_levels.push((k as f64) * step_mm);
    }
    if z_levels.is_empty() {
        z_levels.push(0.5 * (z_lo + z_hi));
    }

    let mut rows = Vec::with_capacity(z_levels.len());
    for z in z_levels {
        let b_sl = baseline.slice_z(z);
        let f_sl = aligned_followup.slice_z(z);
        if b_sl.points < 3 || f_sl.points < 3 || b_sl.taut_circumference_mm <= 1e-6 {
            continue;
        }
        let delta = f_sl.taut_circumference_mm - b_sl.taut_circumference_mm;
        let pct = (delta / b_sl.taut_circumference_mm) * 100.0;
        rows.push(CircumferenceDeltaRow {
            z_mm: z,
            baseline_circumference_mm: b_sl.taut_circumference_mm,
            followup_circumference_mm: f_sl.taut_circumference_mm,
            delta_circumference_mm: delta,
            delta_circumference_pct: pct,
            baseline_area_mm2: b_sl.hull_area_mm2,
            followup_area_mm2: f_sl.hull_area_mm2,
        });
    }
    rows
}

/// Aligns `followup_mesh` onto `baseline_mesh` using landmark-weighted Horn ICP and deterministic
/// PCA multi-start initialization, then computes signed surface deviations, exact common-Z
/// clipped volume `Delta V`, and a `10 mm` Z-interval circumference delta table.
pub fn compare_scans_longitudinal(
    baseline_mesh: &TriMesh,
    followup_mesh: &TriMesh,
    config: &AtrophyDiffConfig,
) -> OpResult<LongitudinalDiffResult> {
    baseline_mesh.validate()?;
    followup_mesh.validate()?;
    config.validate()?;

    let paired_landmarks = collect_paired_landmarks(config);
    let bony_anchors = collect_bony_anchor_points(config);

    let (aligned, rotation, translation_mm, icp_iterations, icp_convergence_rmse_mm, used_landmark_init) =
        if config.align_icp {
            let target_lookup = SurfaceLookup::new(baseline_mesh)?;
            let src_pca = pca_right_handed_basis(followup_mesh);
            let dst_pca = pca_right_handed_basis(baseline_mesh);
            let c_src = src_pca.centroid;
            let u_src = &src_pca.axes;
            let evals_src = &src_pca.evals;
            let c_dst = dst_pca.centroid;
            let u_dst = &dst_pca.axes;
            let evals_dst = &dst_pca.evals;
            let longitudinal_axis_clear =
                evals_src[0] > 1.5 * evals_src[1] && evals_dst[0] > 1.5 * evals_dst[1];

            let init_ctx = IcpAlignContext {
                target_lookup: &target_lookup,
                paired_landmarks: &paired_landmarks,
                bony_anchors: &bony_anchors,
                config,
            };
            let (mut rot, mut trans, mut alpha_surf, used_lm) =
                coarse_init_pose(followup_mesh, &src_pca, &dst_pca, &init_ctx)?;

            let sample_indices =
                compute_sample_indices(followup_mesh.vertices.len(), config.sample_count);

            let pca_alpha_init =
                if longitudinal_axis_clear {
                    let ratio = ((evals_dst[1] + evals_dst[2]).max(1e-6)
                        / (evals_src[1] + evals_src[2]).max(1e-6))
                    .sqrt();
                    if (ratio - 1.0).abs() < 0.003 {
                        1.0
                    } else {
                        ratio.clamp(0.75, 1.35)
                    }
                } else {
                    1.0
                };

            let lm_init_rmse = if paired_landmarks.len() >= 3 {
                let mut sum_w = 0.0_f64;
                let mut sum_wd2 = 0.0_f64;
                for lm in &paired_landmarks {
                    let p = math3d::v_add(mat3_mul_vec(&rot, lm.src), trans);
                    let d = math3d::v_sub(p, lm.dst);
                    sum_wd2 += lm.weight * math3d::v_dot(d, d);
                    sum_w += lm.weight;
                }
                (sum_wd2 / sum_w.max(1e-12)).sqrt()
            } else {
                0.0
            };

            if used_lm && longitudinal_axis_clear {
                if lm_init_rmse >= 0.25 && (pca_alpha_init - 1.0).abs() >= 0.003 {
                    alpha_surf = pca_alpha_init;
                } else {
                    alpha_surf = estimate_median_transverse_ratio(
                        &followup_mesh.vertices,
                        &sample_indices,
                        &target_lookup,
                        c_dst,
                        u_dst[0],
                        &rot,
                        trans,
                    );
                }
            }

            let mut conv_rmse = 0.0;
            let mut total_iters = 0usize;
            let mut alpha_lm = if longitudinal_axis_clear
                && !paired_landmarks.is_empty()
                && lm_init_rmse >= 0.25
            {
                alpha_surf
            } else {
                1.0
            };
            for round in 0..2 {
                let proxy_verts = build_transverse_proxy_verts(
                    &followup_mesh.vertices,
                    c_src,
                    u_src[0],
                    alpha_surf,
                );
                let proxy_landmarks: Vec<PairedLandmark> = if lm_init_rmse >= 0.25 {
                    // Landmarks themselves scaled radially with the limb; let the 360-degree
                    // normalized surface guide transverse centering while landmarks anchor Z.
                    paired_landmarks
                        .iter()
                        .map(|lm| PairedLandmark {
                            src: scale_transverse_about_axis(lm.src, c_src, u_src[0], alpha_lm),
                            dst: lm.dst,
                            weight: config.soft_tissue_weight,
                        })
                        .collect()
                } else {
                    paired_landmarks
                        .iter()
                        .map(|lm| PairedLandmark {
                            src: scale_transverse_about_axis(lm.src, c_src, u_src[0], alpha_lm),
                            dst: lm.dst,
                            weight: lm.weight,
                        })
                        .collect()
                };

                let round_iters = if round == 0 {
                    (config.max_iters / 2).max(8)
                } else {
                    config.max_iters
                };
                // Only elevate surface weights near bony anchors when paired landmarks aren't
                // already anchoring the rigid frame (or when surface & landmark scales agree).
                let use_surface_bony = paired_landmarks.len() < 3
                    || (lm_init_rmse < 0.25 && (alpha_surf - alpha_lm).abs() < 0.01);
                let round_ctx = IcpAlignContext {
                    target_lookup: &target_lookup,
                    paired_landmarks: &proxy_landmarks,
                    bony_anchors: &bony_anchors,
                    config,
                };
                let (r_out, t_out, rmse_out, iters) = run_weighted_icp_steps(
                    &proxy_verts,
                    &sample_indices,
                    &round_ctx,
                    use_surface_bony,
                    (rot, trans),
                    round_iters,
                )?;
                rot = r_out;
                trans = t_out;
                conv_rmse = rmse_out;
                total_iters += iters;

                if round == 0 && longitudinal_axis_clear {
                    let refined_alpha = estimate_median_transverse_ratio(
                        &followup_mesh.vertices,
                        &sample_indices,
                        &target_lookup,
                        c_dst,
                        u_dst[0],
                        &rot,
                        trans,
                    );
                    let refined_alpha_lm = if !paired_landmarks.is_empty() && lm_init_rmse >= 0.25 {
                        refined_alpha
                    } else {
                        1.0
                    };
                    if (refined_alpha - alpha_surf).abs() < 5e-4
                        && (refined_alpha_lm - alpha_lm).abs() < 5e-4
                    {
                        break;
                    }
                    alpha_surf = refined_alpha;
                    alpha_lm = refined_alpha_lm;
                }
            }

            let aligned_verts: Vec<Vec3> = followup_mesh
                .vertices
                .iter()
                .map(|&v| math3d::v_add(mat3_mul_vec(&rot, v), trans))
                .collect();
            let aligned = TriMesh::try_new(aligned_verts, followup_mesh.faces.clone())?;
            (aligned, rot, trans, total_iters, conv_rmse, used_lm)
        } else {
            let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            (followup_mesh.clone(), id, Vec3::default(), 0, 0.0, false)
        };

    let aligned_lookup = SurfaceLookup::new(&aligned)?;
    let b_norms = baseline_mesh.vertex_normals();
    let devs: Vec<f64> = baseline_mesh
        .vertices
        .iter()
        .zip(&b_norms)
        .map(|(&bv, &bn)| aligned_lookup.signed_deviation(bv, bn))
        .collect();

    let n = devs.len().max(1) as f64;
    let rmse_mm = (devs.iter().map(|d| d * d).sum::<f64>() / n).sqrt();
    let mean_signed_dev_mm = devs.iter().sum::<f64>() / n;
    let max_abs_dev_mm = devs.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);

    let (b0, b1) = baseline_mesh.bounds();
    let (f0, f1) = aligned.bounds();
    let z_lo = b0.z.max(f0.z);
    let z_hi = b1.z.min(f1.z);
    if !z_lo.is_finite() || !z_hi.is_finite() || z_lo >= z_hi {
        return Err(OpError::InvalidGeometry(format!(
            "baseline and aligned follow-up have no overlapping Z range: [{z_lo:.3}, {z_hi:.3}]"
        )));
    }

    let baseline_volume_ml = clipped_signed_volume_mm3(baseline_mesh, z_lo, z_hi)? / 1000.0;
    let followup_volume_ml = clipped_signed_volume_mm3(&aligned, z_lo, z_hi)? / 1000.0;
    if baseline_volume_ml <= 1e-6 {
        return Err(OpError::InvalidGeometry(format!(
            "baseline common-Z clipped volume must be positive, got {baseline_volume_ml:.6} mL"
        )));
    }
    let delta_volume_ml = followup_volume_ml - baseline_volume_ml;
    let volume_change_pct = (delta_volume_ml / baseline_volume_ml) * 100.0;

    let circumference_deltas = compute_circumference_deltas(
        baseline_mesh,
        &aligned,
        z_lo,
        z_hi,
        config.slice_interval_mm,
    );

    Ok(LongitudinalDiffResult {
        aligned_followup: aligned,
        rotation,
        translation_mm,
        rmse_mm,
        icp_convergence_rmse_mm,
        mean_signed_dev_mm,
        max_abs_dev_mm,
        common_z_range_mm: [z_lo, z_hi],
        baseline_volume_ml,
        followup_volume_ml,
        delta_volume_ml,
        volume_change_pct,
        per_vertex_dev_mm: devs,
        circumference_deltas,
        icp_iterations,
        used_landmark_init,
    })
}

/// Aligns `followup_mesh` onto `baseline_mesh` and computes signed normal deviation and volume change.
pub fn compare_scans(
    baseline_mesh: &TriMesh,
    followup_mesh: &TriMesh,
    align_icp: bool,
) -> OpResult<ScanComparisonResult> {
    baseline_mesh.validate()?;
    followup_mesh.validate()?;

    let (aligned, icp_iterations) = if align_icp {
        icp_align_scans(followup_mesh, baseline_mesh, 20, 320, 1e-3)?
    } else {
        (followup_mesh.clone(), 0)
    };

    let b_norms = baseline_mesh.vertex_normals();
    let a_grid = build_spatial_hash(&aligned.vertices, 8.0);

    let mut devs = Vec::with_capacity(baseline_mesh.vertices.len());
    for (&bv, &bn) in baseline_mesh.vertices.iter().zip(&b_norms) {
        let j = nearest_index(bv, &aligned.vertices, &a_grid, 8.0);
        let av = aligned.vertices[j];
        devs.push(math3d::v_dot(math3d::v_sub(av, bv), bn));
    }

    let n = devs.len().max(1) as f64;
    let rmse_mm = (devs.iter().map(|d| d * d).sum::<f64>() / n).sqrt();
    let mean_signed_dev_mm = devs.iter().sum::<f64>() / n;
    let max_abs_dev_mm = devs.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);

    let (b0, b1) = baseline_mesh.bounds();
    let (f0, f1) = aligned.bounds();
    let z_lo = b0.z.max(f0.z);
    let z_hi = b1.z.min(f1.z);
    let baseline_volume_ml = slice_volume_ml(baseline_mesh, z_lo, z_hi, 10.0);
    let followup_volume_ml = slice_volume_ml(&aligned, z_lo, z_hi, 10.0);
    let volume_change_pct =
        ((followup_volume_ml - baseline_volume_ml) / baseline_volume_ml.max(1e-6)) * 100.0;

    Ok(ScanComparisonResult {
        aligned_followup: aligned,
        rmse_mm,
        mean_signed_dev_mm,
        max_abs_dev_mm,
        baseline_volume_ml,
        followup_volume_ml,
        volume_change_pct,
        per_vertex_dev_mm: devs,
        icp_iterations,
    })
}
