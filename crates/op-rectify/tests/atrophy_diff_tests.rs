use std::collections::BTreeMap;

use op_core::{math3d, DeterministicRng, OpError, TriMesh, Vec3};
use op_rectify::{
    clipped_signed_volume_mm3, compare_scans_longitudinal, generate_transtibial_limb,
    weighted_horn_rigid_transform, AtrophyDiffConfig,
};

fn random_rigid_transform(seed: u64) -> (Vec3, f64, Vec3) {
    let mut rng = DeterministicRng::new(seed);
    let ax = rng.range_f64(-1.0, 1.0);
    let ay = rng.range_f64(-1.0, 1.0);
    let az = rng.range_f64(-1.0, 1.0);
    let axis = math3d::v_unit(Vec3::new(ax, ay, az), Vec3::new(0.2, 0.5, 0.85));
    let angle_deg = rng.range_f64(40.0, 170.0);
    let tx = rng.range_f64(-80.0, 80.0);
    let ty = rng.range_f64(-80.0, 80.0);
    let tz = rng.range_f64(-80.0, 80.0);
    (axis, angle_deg.to_radians(), Vec3::new(tx, ty, tz))
}

fn transform_point(p: Vec3, axis: Vec3, angle_rad: f64, trans: Vec3) -> Vec3 {
    let r = math3d::rodrigues_rotate(p, axis, angle_rad, Vec3::default());
    math3d::v_add(r, trans)
}

fn rigid_vertex_rmse(a: &TriMesh, b: &TriMesh) -> f64 {
    assert_eq!(a.vertices.len(), b.vertices.len());
    let sum_d2: f64 = a
        .vertices
        .iter()
        .zip(&b.vertices)
        .map(|(&va, &vb)| {
            let d = math3d::v_sub(va, vb);
            math3d::v_dot(d, d)
        })
        .sum();
    (sum_d2 / a.vertices.len() as f64).sqrt()
}

fn make_box_mesh(x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64) -> TriMesh {
    let vertices = vec![
        Vec3::new(x0, y0, z0),
        Vec3::new(x1, y0, z0),
        Vec3::new(x1, y1, z0),
        Vec3::new(x0, y1, z0),
        Vec3::new(x0, y0, z1),
        Vec3::new(x1, y0, z1),
        Vec3::new(x1, y1, z1),
        Vec3::new(x0, y1, z1),
    ];
    let faces = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ];
    TriMesh::try_new(vertices, faces).expect("valid box mesh")
}

#[test]
fn weighted_horn_anchors_bony_points_and_validates_inputs() {
    let src = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(10.0, 0.0, 0.0),
        Vec3::new(0.0, 10.0, 0.0),
        Vec3::new(0.0, 0.0, 20.0),
    ];
    let axis = Vec3::new(0.3, -0.7, 0.65);
    let angle = 68.0_f64.to_radians();
    let trans = Vec3::new(15.0, -22.0, 9.0);
    let mut dst: Vec<Vec3> = src
        .iter()
        .map(|&p| transform_point(p, axis, angle, trans))
        .collect();

    // Perturb the last point (soft tissue outlier) while giving the first 3 bony weight = 20.0.
    dst[3] = math3d::v_add(dst[3], Vec3::new(0.0, 0.0, -6.0));
    let weights = vec![20.0, 20.0, 20.0, 0.01];
    let (rot, t) = weighted_horn_rigid_transform(&src, &dst, &weights).unwrap();
    for i in 0..3 {
        let p = Vec3::new(
            rot[0][0] * src[i].x + rot[0][1] * src[i].y + rot[0][2] * src[i].z + t.x,
            rot[1][0] * src[i].x + rot[1][1] * src[i].y + rot[1][2] * src[i].z + t.y,
            rot[2][0] * src[i].x + rot[2][1] * src[i].y + rot[2][2] * src[i].z + t.z,
        );
        assert!(
            math3d::v_dist(p, dst[i]) < 0.05,
            "bony anchor {i} drifted by {} mm",
            math3d::v_dist(p, dst[i])
        );
    }

    assert!(matches!(
        weighted_horn_rigid_transform(&src, &dst, &[1.0, -1.0, 1.0, 1.0]),
        Err(OpError::InvalidParameter { .. })
    ));
    assert!(matches!(
        weighted_horn_rigid_transform(&src, &dst, &[0.0, 0.0, 0.0, 0.0]),
        Err(OpError::InvalidParameter { .. })
    ));
    assert!(matches!(
        weighted_horn_rigid_transform(&src[..3], &dst, &[1.0, 1.0, 1.0]),
        Err(OpError::InvalidParameter { .. })
    ));
}

#[test]
fn clipped_signed_volume_matches_exact_analytical_slabs() {
    let box_mesh = make_box_mesh(10.0, 30.0, -5.0, 15.0, -20.0, 60.0);
    // Cross-section = 20 * 20 = 400 mm^2; slab [-5, 35] has height 40 mm => 16,000 mm^3.
    let v_slab = clipped_signed_volume_mm3(&box_mesh, -5.0, 35.0).unwrap();
    assert!(
        (v_slab - 16_000.0).abs() < 1e-6,
        "expected 16000 mm^3, got {v_slab}"
    );

    // Exact boundary planes matching faces must also be exact.
    let v_full = clipped_signed_volume_mm3(&box_mesh, -20.0, 60.0).unwrap();
    assert!(
        (v_full - 32_000.0).abs() < 1e-6,
        "expected 32000 mm^3, got {v_full}"
    );

    let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 36, 48, 101)
        .unwrap()
        .mesh;
    let (b0, b1) = tt.bounds();
    let v_tt_clip = clipped_signed_volume_mm3(&tt, b0.z - 1.0, b1.z + 1.0).unwrap();
    let v_tt_raw = tt.signed_volume();
    assert!(
        (v_tt_clip - v_tt_raw).abs() < 1e-4,
        "clipped={v_tt_clip} vs raw={v_tt_raw}"
    );
}

#[test]
fn longitudinal_diff_recovers_large_rotation_and_atrophy_with_landmarks() {
    let base_case =
        generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 40, 56, 42).unwrap();
    let base = &base_case.mesh;

    // Soft-tissue radial -5% atrophy (posterior/circumferential shrinkage while bony landmarks
    // remain anatomically anchored, or full radial -5% shrinkage).
    let shrunk = base.transformed(|v| Vec3::new(v.x * 0.95, v.y * 0.95, v.z));
    let expected_delta_pct = (0.95_f64 * 0.95 - 1.0) * 100.0; // -9.75%

    let (axis, angle_rad, trans) = random_rigid_transform(0xA7B0_0001);
    let moved = shrunk.transformed(|v| transform_point(v, axis, angle_rad, trans));

    // Follow-up bony landmarks stay anchored at the bony prominence Z/coordinates (simulating
    // real bone landmarks unaffected by soft-tissue atrophy).
    let moved_landmarks: BTreeMap<String, Vec3> = base_case
        .landmark_coords
        .iter()
        .map(|(k, &v)| (k.clone(), transform_point(v, axis, angle_rad, trans)))
        .collect();

    let cfg = AtrophyDiffConfig::default()
        .with_landmarks(base_case.landmark_coords.clone(), moved_landmarks);
    let res = compare_scans_longitudinal(base, &moved, &cfg).unwrap();
    assert!(res.used_landmark_init);

    let rigid_rmse = rigid_vertex_rmse(&res.aligned_followup, &shrunk);
    assert!(
        rigid_rmse < 0.2,
        "landmark-weighted ICP rigid transform RMSE too high: {rigid_rmse:.4} mm"
    );
    assert!(
        (res.volume_change_pct - expected_delta_pct).abs() < 0.5,
        "volume_change_pct {} differed from analytical {expected_delta_pct} by > 0.5%",
        res.volume_change_pct
    );
    assert!(
        res.mean_signed_dev_mm < -1.0,
        "expected negative mean signed dev for atrophy, got {}",
        res.mean_signed_dev_mm
    );
    assert!(
        res.circumference_deltas.len() >= 20,
        "expected >= 20 rows at 10 mm intervals, got {}",
        res.circumference_deltas.len()
    );
    for row in &res.circumference_deltas {
        assert!(
            (row.delta_circumference_pct - (-5.0)).abs() < 1.0,
            "row at z={} had unexpected circumference delta {}%",
            row.z_mm,
            row.delta_circumference_pct
        );
    }
}

#[test]
fn longitudinal_diff_pca_multistart_recovers_5pct_radial_atrophy_without_landmarks() {
    let base_case =
        generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 40, 56, 77).unwrap();
    let base = &base_case.mesh;
    let c = base.centroid();
    let shrunk = base.transformed(|v| {
        Vec3::new(
            c.x + (v.x - c.x) * 0.95,
            c.y + (v.y - c.y) * 0.95,
            v.z,
        )
    });
    let expected_delta_pct = (0.95_f64 * 0.95 - 1.0) * 100.0; // -9.75%

    for seed in [0x51D0_0001_u64, 0x51D0_0002_u64, 0x51D0_0003_u64] {
        let (axis, angle_rad, trans) = random_rigid_transform(seed);
        let moved = shrunk.transformed(|v| transform_point(v, axis, angle_rad, trans));

        let cfg = AtrophyDiffConfig::default();
        let res = compare_scans_longitudinal(base, &moved, &cfg).unwrap();
        assert!(!res.used_landmark_init);

        let rigid_rmse = rigid_vertex_rmse(&res.aligned_followup, &shrunk);
        assert!(
            rigid_rmse < 0.2,
            "seed {seed:#x}: PCA multi-start ICP rigid RMSE={rigid_rmse:.4} mm (expected < 0.2 mm)"
        );
        assert!(
            (res.volume_change_pct - expected_delta_pct).abs() < 0.5,
            "seed {seed:#x}: Delta V={}%, expected {expected_delta_pct}%",
            res.volume_change_pct
        );
    }
}

#[test]
fn longitudinal_diff_regional_calf_atrophy_and_error_validation() {
    let base_case =
        generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 40, 56, 19).unwrap();
    let base = &base_case.mesh;

    // Localized posterior calf atrophy (-6 mm) leaving bony landmarks untouched.
    let atrophied = base.transformed(|v| {
        if v.y < -15.0 && (-140.0..=-20.0).contains(&v.z) {
            let wy = ((-v.y - 15.0) / 30.0).clamp(0.0, 1.0);
            let wz = (1.0 - ((v.z + 80.0) / 60.0).powi(2)).clamp(0.0, 1.0);
            Vec3::new(v.x, v.y + 6.0 * wy * wz, v.z)
        } else {
            v
        }
    });

    let (axis, angle_rad, trans) = random_rigid_transform(0xCA1F_0009);
    let moved = atrophied.transformed(|v| transform_point(v, axis, angle_rad, trans));
    let moved_landmarks: BTreeMap<String, Vec3> = base_case
        .landmark_coords
        .iter()
        .map(|(k, &v)| (k.clone(), transform_point(v, axis, angle_rad, trans)))
        .collect();

    let cfg = AtrophyDiffConfig::default()
        .with_landmarks(base_case.landmark_coords.clone(), moved_landmarks);
    let res = compare_scans_longitudinal(base, &moved, &cfg).unwrap();
    let rigid_rmse = rigid_vertex_rmse(&res.aligned_followup, &atrophied);
    assert!(
        rigid_rmse < 0.2,
        "regional calf atrophy rigid RMSE={rigid_rmse:.4} mm (expected < 0.2 mm)"
    );
    assert!(res.delta_volume_ml < -10.0);
    assert!(res.per_vertex_dev_mm.iter().copied().fold(f64::INFINITY, f64::min) < -2.0);

    // Non-overlapping Z bounds with align_icp=false must error cleanly.
    let shifted_z = base.transformed(|v| Vec3::new(v.x, v.y, v.z + 500.0));
    let no_icp = AtrophyDiffConfig {
        align_icp: false,
        ..Default::default()
    };
    assert!(matches!(
        compare_scans_longitudinal(base, &shifted_z, &no_icp),
        Err(OpError::InvalidGeometry(_))
    ));

    // Invalid config parameters must return typed OpError::InvalidParameter.
    let bad_cfg = AtrophyDiffConfig {
        bony_weight: -1.0,
        ..Default::default()
    };
    assert!(matches!(
        compare_scans_longitudinal(base, &shifted_z, &bad_cfg),
        Err(OpError::InvalidParameter { .. })
    ));
}

#[test]
fn longitudinal_diff_supports_open_cuff_and_scaled_landmarks() {
    let base_case =
        generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, true, false, 28, 40, 11).unwrap();
    let base = &base_case.mesh;
    let c = base.centroid();
    let scale_pt = |v: Vec3| Vec3::new(c.x + (v.x - c.x) * 0.95, c.y + (v.y - c.y) * 0.95, v.z);
    let shrunk = base.transformed(scale_pt);
    let expected_delta_pct = (0.95_f64 * 0.95 - 1.0) * 100.0;

    let (axis, angle_rad, trans) = random_rigid_transform(0x09E4_C0FF);
    let moved = shrunk.transformed(|v| transform_point(v, axis, angle_rad, trans));
    let moved_landmarks: BTreeMap<String, Vec3> = base_case
        .landmark_coords
        .iter()
        .map(|(k, &v)| (k.clone(), transform_point(scale_pt(v), axis, angle_rad, trans)))
        .collect();

    let cfg = AtrophyDiffConfig::default()
        .with_landmarks(base_case.landmark_coords.clone(), moved_landmarks);
    let res = compare_scans_longitudinal(base, &moved, &cfg).unwrap();
    let rigid_rmse = rigid_vertex_rmse(&res.aligned_followup, &shrunk);
    assert!(
        rigid_rmse < 0.2,
        "open-cuff scaled-landmark rigid RMSE={rigid_rmse:.4} mm (expected < 0.2 mm)"
    );
    assert!(
        (res.volume_change_pct - expected_delta_pct).abs() < 0.5,
        "open-cuff Delta V={}%, expected {expected_delta_pct}%",
        res.volume_change_pct
    );
    assert!(!res.circumference_deltas.is_empty());
}
