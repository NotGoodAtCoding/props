//! Rigid ICP scan registration, signed surface deviation heatmaps, and limb volume tracking.

use std::collections::BTreeMap;

use nalgebra::Matrix4;
use serde::{Deserialize, Serialize};

use op_core::{math3d, OpError, OpResult, TriMesh, Vec3};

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

#[inline]
fn mat3_mul_vec(r: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        r[0][0] * v.x + r[0][1] * v.y + r[0][2] * v.z,
        r[1][0] * v.x + r[1][1] * v.y + r[1][2] * v.z,
        r[2][0] * v.x + r[2][1] * v.y + r[2][2] * v.z,
    )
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

/// Computes the least-squares rigid transform `(R, t)` mapping `src_pts` onto `dst_pts`
/// via Horn's unit-quaternion method.
pub fn horn_rigid_transform(
    src_pts: &[Vec3],
    dst_pts: &[Vec3],
) -> OpResult<([[f64; 3]; 3], Vec3)> {
    if src_pts.is_empty() || src_pts.len() != dst_pts.len() {
        return Err(OpError::invalid_parameter(
            "src_pts",
            "src_pts and dst_pts must be non-empty and have equal length",
        ));
    }
    let n = src_pts.len() as f64;
    let mut cs = Vec3::default();
    let mut cd = Vec3::default();
    for (p, q) in src_pts.iter().zip(dst_pts) {
        if !p.is_finite() || !q.is_finite() {
            return Err(OpError::InvalidGeometry(
                "point sets contain non-finite coordinates".to_string(),
            ));
        }
        cs.x += p.x;
        cs.y += p.y;
        cs.z += p.z;
        cd.x += q.x;
        cd.y += q.y;
        cd.z += q.z;
    }
    cs = math3d::v_scale(cs, 1.0 / n);
    cd = math3d::v_scale(cd, 1.0 / n);

    let (mut sxx, mut sxy, mut sxz) = (0.0, 0.0, 0.0);
    let (mut syx, mut syy, mut syz) = (0.0, 0.0, 0.0);
    let (mut szx, mut szy, mut szz) = (0.0, 0.0, 0.0);

    for (p, q) in src_pts.iter().zip(dst_pts) {
        let px = p.x - cs.x;
        let py = p.y - cs.y;
        let pz = p.z - cs.z;
        let qx = q.x - cd.x;
        let qy = q.y - cd.y;
        let qz = q.z - cd.z;
        sxx += px * qx;
        sxy += px * qy;
        sxz += px * qz;
        syx += py * qx;
        syy += py * qy;
        syz += py * qz;
        szx += pz * qx;
        szy += pz * qy;
        szz += pz * qz;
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
        let keep_n = ((0.85 * dists.len() as f64) as usize).max(12).min(dists.len());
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
