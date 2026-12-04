use nalgebra::{Point3, Vector3};
use op_core::{DeterministicRng, IntervalField, OpError, ScalarField};
use op_lattice::BatchIntervalField;
use op_orthotics::{
    generate_forearm_wrist_hand, ingest_forearm_scan, ForearmConfig, ForearmSide,
    SplintTrimConfig, SplintTrimEnvelope, FOREARM_LANDMARK_NAMES,
};
use op_rectify::{corrupt_scan, run_scan_qa, ScanCorruptionConfig};

fn assert_interval_sound(
    env: &SplintTrimEnvelope,
    name: &str,
    cx: f64,
    cy: f64,
    z_mid: f64,
    num_boxes: usize,
    seed: u64,
) {
    let mut rng = DeterministicRng::new(seed);
    let thumb = env.config().thumb_center_mm;

    for box_idx in 0..num_boxes {
        let (min, max) = match box_idx % 5 {
            // Straddling centerline (cx, cy).
            0 => {
                let hx = rng.range_f64(0.5, 22.0);
                let hy = rng.range_f64(0.5, 22.0);
                let cz = z_mid + rng.range_f64(-60.0, 60.0);
                let hz = rng.range_f64(0.5, 18.0);
                (
                    Point3::new(cx - hx, cy - hy, cz - hz),
                    Point3::new(cx + hx * 0.8 + 0.1, cy + hy * 0.9 + 0.1, cz + hz),
                )
            }
            // Straddling the -X branch cut / ulnar boundary.
            1 => {
                let x0 = cx - rng.range_f64(15.0, 50.0);
                let hx = rng.range_f64(1.0, 14.0);
                let hy = rng.range_f64(1.0, 14.0);
                let cz = z_mid + rng.range_f64(-65.0, 65.0);
                let hz = rng.range_f64(0.5, 16.0);
                (
                    Point3::new(x0 - hx, cy - hy, cz - hz),
                    Point3::new(x0 + hx, cy + hy * 1.1 + 0.1, cz + hz),
                )
            }
            // Straddling the Gothic-arch thumb cutout and apex.
            2 => {
                let tx = thumb[0] + rng.range_f64(-5.0, 40.0);
                let ty = thumb[1] + rng.range_f64(-22.0, 22.0);
                let tz = thumb[2] + rng.range_f64(-20.0, 28.0);
                let hx = rng.range_f64(0.5, 14.0);
                let hy = rng.range_f64(0.5, 14.0);
                let hz = rng.range_f64(0.5, 14.0);
                (
                    Point3::new(tx - hx, ty - hy, tz - hz),
                    Point3::new(tx + hx, ty + hy, tz + hz),
                )
            }
            // Zero-volume point boxes.
            3 => {
                let p = Point3::new(
                    cx + rng.range_f64(-55.0, 55.0),
                    cy + rng.range_f64(-45.0, 45.0),
                    z_mid + rng.range_f64(-80.0, 80.0),
                );
                (p, p)
            }
            // General 3D octree boxes across the splint AABB.
            _ => {
                let x0 = cx + rng.range_f64(-55.0, 45.0);
                let y0 = cy + rng.range_f64(-45.0, 35.0);
                let z0 = z_mid + rng.range_f64(-85.0, 75.0);
                (
                    Point3::new(x0, y0, z0),
                    Point3::new(
                        x0 + rng.range_f64(0.5, 16.0),
                        y0 + rng.range_f64(0.5, 16.0),
                        z0 + rng.range_f64(0.5, 16.0),
                    ),
                )
            }
        };

        let (lo, hi) = env.eval_interval(min, max);
        assert!(
            lo.is_finite() && hi.is_finite() && lo <= hi,
            "{name} invalid interval ({lo}, {hi}) on box {box_idx}"
        );

        let corners = [
            Point3::new(min.x, min.y, min.z),
            Point3::new(max.x, min.y, min.z),
            Point3::new(min.x, max.y, min.z),
            Point3::new(max.x, max.y, min.z),
            Point3::new(min.x, min.y, max.z),
            Point3::new(max.x, min.y, max.z),
            Point3::new(min.x, max.y, max.z),
            Point3::new(max.x, max.y, max.z),
        ];
        for p in corners {
            let v = env.eval(p);
            assert!(
                v.is_finite() && v >= lo - 1e-10 && v <= hi + 1e-10,
                "{name} corner {p:?} eval={v} outside [{lo}, {hi}] on box {box_idx}"
            );
        }

        for _ in 0..5 {
            let p = Point3::new(
                rng.range_f64(min.x, max.x),
                rng.range_f64(min.y, max.y),
                rng.range_f64(min.z, max.z),
            );
            let v = env.eval(p);
            assert!(
                v.is_finite() && v >= lo - 1e-10 && v <= hi + 1e-10,
                "{name} sample {p:?} eval={v} outside [{lo}, {hi}] on box {box_idx}"
            );
        }
    }
}

#[test]
fn synthetic_forearm_is_deterministic_watertight_and_passes_scan_qa() {
    let cfg = ForearmConfig::default();
    let case_a = generate_forearm_wrist_hand(&cfg, 42).expect("seed 42 should build");
    let case_b = generate_forearm_wrist_hand(&cfg, 42).expect("seed 42 should repeat");
    let case_c = generate_forearm_wrist_hand(&cfg, 99).expect("seed 99 should build");

    assert_eq!(case_a.mesh.vertices, case_b.mesh.vertices);
    assert_eq!(case_a.mesh.faces, case_b.mesh.faces);
    assert_eq!(case_a.landmark_coords, case_b.landmark_coords);
    assert_ne!(case_a.mesh.vertices, case_c.mesh.vertices);

    assert!(case_a.mesh.is_watertight_manifold());
    let vol = case_a.mesh.signed_volume();
    assert!(vol > 300_000.0, "expected realistic forearm volume, got {vol}");

    for name in FOREARM_LANDMARK_NAMES {
        assert!(
            case_a.landmarks.contains_key(name) && case_a.landmark_coords.contains_key(name),
            "missing landmark {name}"
        );
    }

    // Verify radial_styloid and thumb landmarks lie on +X for Left, -X for Right.
    assert!(case_a.landmark_coords["radial_styloid"].x > 15.0);
    assert!(case_a.landmark_coords["ulnar_styloid"].x < -15.0);
    assert!(case_a.landmark_coords["thumb_webspace"].x > 25.0);

    let right_cfg = ForearmConfig {
        side: ForearmSide::Right,
        ..ForearmConfig::default()
    };
    let right_case = generate_forearm_wrist_hand(&right_cfg, 0).expect("right forearm");
    assert!(right_case.mesh.is_watertight_manifold());
    assert!(right_case.mesh.signed_volume() > 0.0);
    assert!(right_case.landmark_coords["radial_styloid"].x < -15.0);
    assert!(right_case.landmark_coords["ulnar_styloid"].x > 15.0);

    // Direct op_rectify::run_scan_qa without landmark hints must PASS and preserve +Z proximal.
    let (aligned_auto, qa_auto) =
        run_scan_qa(&case_a.mesh, None, None).expect("auto scan QA should succeed");
    assert_eq!(
        qa_auto.status, "PASS",
        "unexpected QA errors={:?} warnings={:?}",
        qa_auto.errors, qa_auto.warnings
    );
    assert!(aligned_auto.is_watertight_manifold());
    assert!(aligned_auto.signed_volume() > 0.0);
    assert!(!qa_auto.slices.is_empty());

    // Full ingest_forearm_scan pipeline with landmarks.
    let ingested = ingest_forearm_scan(
        &case_a.mesh,
        &case_a.landmark_coords,
        Some(&case_a.landmarks),
        false,
    )
    .expect("ingest_forearm_scan should pass without repair");
    assert_eq!(ingested.qa_report.status, "PASS");
    assert!(ingested.repair_report.is_none());
    assert!(ingested.mesh.is_watertight_manifold());
    assert!(ingested.mesh.signed_volume() > 0.0);
    assert!(
        ingested.landmarks["proximal_forearm"].z > ingested.landmarks["palmar_crease"].z + 80.0
    );
}

#[test]
fn ingest_forearm_scan_rejects_or_repairs_corrupted_mesh() {
    let case = generate_forearm_wrist_hand(&ForearmConfig::default(), 7).unwrap();
    let corrupted = corrupt_scan(
        &case.mesh,
        &ScanCorruptionConfig {
            tear_hole: true,
            seed: 7,
            ..ScanCorruptionConfig::default()
        },
    )
    .unwrap();

    let err = ingest_forearm_scan(&corrupted, &case.landmark_coords, None, false)
        .expect_err("non-watertight scan without auto_repair must error");
    assert!(matches!(err, OpError::InvalidGeometry(_)));

    let repaired = ingest_forearm_scan(&corrupted, &case.landmark_coords, None, true)
        .expect("auto_repair should close tear hole");
    assert!(repaired.repair_report.is_some());
    assert!(repaired.mesh.is_watertight_manifold());
    assert!(repaired.mesh.signed_volume() > 0.0);

    // Verify translated scan without landmark indices still remaps landmarks into aligned frame.
    let offset = op_core::Vec3::new(35.0, -20.0, 50.0);
    let shifted_mesh = case.mesh.transformed(|p| p + offset);
    let shifted_lms: std::collections::BTreeMap<String, op_core::Vec3> = case
        .landmark_coords
        .iter()
        .map(|(k, &v)| (k.clone(), v + offset))
        .collect();
    let re_aligned = ingest_forearm_scan(&shifted_mesh, &shifted_lms, None, false)
        .expect("shifted scan should align cleanly");
    assert!(re_aligned.landmarks["proximal_forearm"].z.abs() < 1e-6);
    assert!(re_aligned.landmarks["radial_styloid"].x > 15.0);
}

#[test]
fn splint_trim_envelope_dorsal_opening_and_gothic_thumb_aperture_overhang() {
    let case = generate_forearm_wrist_hand(&ForearmConfig::default(), 11).unwrap();
    let cfg = SplintTrimConfig::from_forearm_case(&case).unwrap();
    let env = SplintTrimEnvelope::new(cfg).unwrap();

    let z_wrist = case.landmark_coords["radial_styloid"].z;
    let cx = cfg.centerline_xy[0];
    let cy = cfg.centerline_xy[1];

    // Palmar wall (+Y) inside axial bounds must be retained (<= 0).
    let palmar_pt = Point3::new(cx, cy + 28.0, z_wrist);
    assert!(
        env.eval(palmar_pt) < -5.0,
        "palmar wall should be retained, got {}",
        env.eval(palmar_pt)
    );

    // Dorsal-ulnar opening (-115 deg) must be trimmed (> 0).
    let open_rad = cfg.opening_center_azimuth_deg.to_radians();
    let open_pt = Point3::new(
        cx + 30.0 * open_rad.cos(),
        cy + 30.0 * open_rad.sin(),
        z_wrist,
    );
    assert!(
        env.eval(open_pt) > 5.0,
        "dorsal-ulnar opening should be trimmed, got {}",
        env.eval(open_pt)
    );

    // Beyond distal and proximal Z trimlines must be trimmed (> 0).
    assert!(env.eval(Point3::new(cx, cy + 28.0, cfg.z_distal_mm - 2.0)) > 0.0);
    assert!(env.eval(Point3::new(cx, cy + 28.0, cfg.z_proximal_mm + 2.0)) > 0.0);

    // Thumb aperture center on the radial side must be cut out (> 0 in envelope, < 0 in cutout).
    let thumb_rad = cfg.thumb_azimuth_deg.to_radians();
    let thumb_wall = Point3::new(
        cfg.thumb_center_mm[0] + 24.0 * thumb_rad.cos(),
        cfg.thumb_center_mm[1] + 24.0 * thumb_rad.sin(),
        cfg.thumb_center_mm[2],
    );
    assert!(env.eval_thumb_cutout(thumb_wall) < -5.0);
    assert!(env.eval(thumb_wall) > 5.0);

    // Opposite ulnar side at the same Z must remain retained (< 0).
    let ulnar_wall = Point3::new(
        cfg.thumb_center_mm[0] - 32.0 * thumb_rad.cos(),
        cfg.thumb_center_mm[1] - 32.0 * thumb_rad.sin(),
        cfg.thumb_center_mm[2],
    );
    assert!(env.eval_thumb_cutout(ulnar_wall) > 10.0);
    assert!(env.eval(ulnar_wall) < -2.0);

    // Verify Gothic-arch upper roof tangent overhang angle <= 45 deg everywhere above thumb center.
    let thumb_dir = Vector3::new(thumb_rad.cos(), thumb_rad.sin(), 0.0);
    let thumb_tan = Vector3::new(-thumb_rad.sin(), thumb_rad.cos(), 0.0);
    let wall_base = Point3::new(
        cfg.thumb_center_mm[0] + 28.0 * thumb_dir.x,
        cfg.thumb_center_mm[1] + 28.0 * thumb_dir.y,
        cfg.thumb_center_mm[2],
    );

    let eps = 1e-4;
    let apex_rise = cfg.thumb_apex_z_mm() - cfg.thumb_center_mm[2];
    let mut checked_roof_samples = 0usize;
    for iz in 1..28 {
        let dz = (iz as f64 / 28.0) * (apex_rise - 0.5);
        for side in [-1.0, 1.0] {
            // Bisect along horizontal tangent `s` to locate the Gothic-arch boundary (`cutout = 0`).
            let mut s_lo = 0.0;
            let mut s_hi = cfg.thumb_half_width_mm + 2.0;
            for _ in 0..40 {
                let s_mid = 0.5 * (s_lo + s_hi);
                let p = wall_base + thumb_tan * (side * s_mid) + Vector3::new(0.0, 0.0, dz);
                if env.eval_thumb_cutout(p) < 0.0 {
                    s_lo = s_mid;
                } else {
                    s_hi = s_mid;
                }
            }
            let s_edge = 0.5 * (s_lo + s_hi);
            let p_edge = wall_base + thumb_tan * (side * s_edge) + Vector3::new(0.0, 0.0, dz);

            // Gradient of `eval_thumb_cutout` points into the solid (out of the cutout void).
            let gx = (env.eval_thumb_cutout(p_edge + Vector3::new(eps, 0.0, 0.0))
                - env.eval_thumb_cutout(p_edge - Vector3::new(eps, 0.0, 0.0)))
                / (2.0 * eps);
            let gy = (env.eval_thumb_cutout(p_edge + Vector3::new(0.0, eps, 0.0))
                - env.eval_thumb_cutout(p_edge - Vector3::new(0.0, eps, 0.0)))
                / (2.0 * eps);
            let gz = (env.eval_thumb_cutout(p_edge + Vector3::new(0.0, 0.0, eps))
                - env.eval_thumb_cutout(p_edge - Vector3::new(0.0, 0.0, eps)))
                / (2.0 * eps);

            // Outward normal of the solid at the roof is `-grad(cutout)` (points downward into void).
            let g_norm = (gx * gx + gy * gy + gz * gz).sqrt();
            let nz_solid = -gz / g_norm;
            let nxy_solid = (gx * gx + gy * gy).sqrt() / g_norm;
            if nz_solid < 0.0 {
                let overhang_deg = (-nz_solid).atan2(nxy_solid).to_degrees();
                assert!(
                    overhang_deg <= 45.0,
                    "Gothic roof overhang {overhang_deg:.2} deg > 45 deg at dz={dz:.2}"
                );
                checked_roof_samples += 1;
            }
        }
    }
    assert!(checked_roof_samples > 40);

    // Also verify mirrored Right-side thumb cutout and dorsal-ulnar opening.
    let right_case = generate_forearm_wrist_hand(
        &ForearmConfig {
            side: ForearmSide::Right,
            ..ForearmConfig::default()
        },
        11,
    )
    .unwrap();
    let right_cfg = SplintTrimConfig::from_forearm_case(&right_case).unwrap();
    let right_env = SplintTrimEnvelope::new(right_cfg).unwrap();
    let right_thumb_rad = right_cfg.thumb_azimuth_deg.to_radians();
    let right_thumb_wall = Point3::new(
        right_cfg.thumb_center_mm[0] + 24.0 * right_thumb_rad.cos(),
        right_cfg.thumb_center_mm[1] + 24.0 * right_thumb_rad.sin(),
        right_cfg.thumb_center_mm[2],
    );
    assert!(right_env.eval_thumb_cutout(right_thumb_wall) < -5.0);
    assert!(right_env.eval(right_thumb_wall) > 5.0);
}

#[test]
fn splint_trim_envelope_interval_soundness_and_validation() {
    let left_case = generate_forearm_wrist_hand(&ForearmConfig::default(), 13).unwrap();
    let left_cfg = SplintTrimConfig::from_forearm_case(&left_case).unwrap();
    let left_env = SplintTrimEnvelope::new(left_cfg).unwrap();
    let z_mid = 0.5 * (left_cfg.z_distal_mm + left_cfg.z_proximal_mm);
    assert_interval_sound(
        &left_env,
        "LeftGauntlet",
        left_cfg.centerline_xy[0],
        left_cfg.centerline_xy[1],
        z_mid,
        1000,
        101,
    );

    // Test 90 deg and > 90 deg opening half-angles (volar cock-up splint regime) + Right side.
    let right_case = generate_forearm_wrist_hand(
        &ForearmConfig {
            side: ForearmSide::Right,
            ..ForearmConfig::default()
        },
        27,
    )
    .unwrap();
    let mut right_cfg = SplintTrimConfig::from_forearm_case(&right_case).unwrap();
    right_cfg.opening_half_angle_deg = 90.0;
    let right_env_90 = SplintTrimEnvelope::new(right_cfg).unwrap();
    assert_interval_sound(
        &right_env_90,
        "RightHalf90",
        right_cfg.centerline_xy[0],
        right_cfg.centerline_xy[1],
        0.5 * (right_cfg.z_distal_mm + right_cfg.z_proximal_mm),
        600,
        202,
    );

    right_cfg.opening_half_angle_deg = 115.0;
    let right_env_obtuse = SplintTrimEnvelope::new(right_cfg).unwrap();
    assert_interval_sound(
        &right_env_obtuse,
        "RightVolar115",
        right_cfg.centerline_xy[0],
        right_cfg.centerline_xy[1],
        0.5 * (right_cfg.z_distal_mm + right_cfg.z_proximal_mm),
        600,
        303,
    );

    // BatchIntervalField & error checks.
    let pts = vec![
        Point3::new(0.0, 30.0, -60.0),
        Point3::new(35.0, 10.0, -90.0),
    ];
    let mut batch_out = Vec::new();
    left_env.eval_batch_into(&pts, &mut batch_out).unwrap();
    assert_eq!(batch_out.len(), 2);
    assert!((batch_out[0] - left_env.eval(pts[0])).abs() < 1e-12);
    assert!((batch_out[1] - left_env.eval(pts[1])).abs() < 1e-12);

    assert!(left_env
        .try_eval(Point3::new(f64::NAN, 0.0, 0.0))
        .is_err());
    assert!(left_env
        .try_eval_interval(Point3::new(5.0, 0.0, 0.0), Point3::new(1.0, 2.0, 2.0))
        .is_err());

    // Reject overhang > 45 deg.
    let mut bad_cfg = left_cfg;
    bad_cfg.thumb_roof_overhang_deg = 48.0;
    assert!(SplintTrimEnvelope::new(bad_cfg).is_err());
}
