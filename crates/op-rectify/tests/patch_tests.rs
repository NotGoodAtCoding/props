use std::collections::BTreeMap;

use nalgebra::Point3;
use op_core::{math3d, DeterministicRng, IntervalField, OpError, ScalarField, TriMesh, Vec3};
use op_rectify::{
    compare_scans_longitudinal, extract_pressure_tolerant_patch,
    extract_pressure_tolerant_patch_with_feather, extract_pressure_tolerant_patches,
    generate_transtibial_limb, AnatomicalPatch, AtrophyDiffConfig, PatchMaskSdf, PatchSelection,
    DEFAULT_FEATHER_BORDER_MM,
};

fn assert_orthonormal_right_handed_frame(patch: &AnatomicalPatch) {
    let u = patch.pca_tangent_u;
    let v = patch.pca_tangent_v;
    let n = patch.mean_normal;

    assert!(
        (math3d::v_norm(u) - 1.0).abs() < 1e-9,
        "u not unit: {}",
        math3d::v_norm(u)
    );
    assert!(
        (math3d::v_norm(v) - 1.0).abs() < 1e-9,
        "v not unit: {}",
        math3d::v_norm(v)
    );
    assert!(
        (math3d::v_norm(n) - 1.0).abs() < 1e-9,
        "n not unit: {}",
        math3d::v_norm(n)
    );
    assert!(
        math3d::v_dot(u, v).abs() < 1e-9,
        "u.v = {}",
        math3d::v_dot(u, v)
    );
    assert!(
        math3d::v_dot(u, n).abs() < 1e-9,
        "u.n = {}",
        math3d::v_dot(u, n)
    );
    assert!(
        math3d::v_dot(v, n).abs() < 1e-9,
        "v.n = {}",
        math3d::v_dot(v, n)
    );
    let cross = math3d::v_cross(u, v);
    assert!(
        math3d::v_dist(cross, n) < 1e-9,
        "frame (u, v, n) is not right-handed: u x v = {cross:?}, n = {n:?}"
    );
}

fn assert_mask_interval_sound(sdf: &PatchMaskSdf, center: Vec3, name: &str, seed: u64) {
    let mut rng = DeterministicRng::new(seed);
    for box_idx in 0..1000 {
        let (min, max) = match box_idx % 4 {
            // Boxes near/straddling the patch center and boundary.
            0 => {
                let cx = center.x + rng.range_f64(-35.0, 35.0);
                let cy = center.y + rng.range_f64(-35.0, 35.0);
                let cz = center.z + rng.range_f64(-45.0, 45.0);
                let hx = rng.range_f64(0.5, 18.0);
                let hy = rng.range_f64(0.5, 18.0);
                let hz = rng.range_f64(0.5, 18.0);
                (
                    Point3::new(cx - hx, cy - hy, cz - hz),
                    Point3::new(cx + hx, cy + hy, cz + hz),
                )
            }
            // Boxes spanning across the entire limb diameter.
            1 => {
                let cx = rng.range_f64(-60.0, 60.0);
                let cy = rng.range_f64(-60.0, 60.0);
                let cz = rng.range_f64(-150.0, 20.0);
                let hx = rng.range_f64(2.0, 25.0);
                let hy = rng.range_f64(2.0, 25.0);
                let hz = rng.range_f64(2.0, 25.0);
                (
                    Point3::new(cx - hx, cy - hy, cz - hz),
                    Point3::new(cx + hx, cy + hy, cz + hz),
                )
            }
            // Degenerate point boxes.
            2 => {
                let p = Point3::new(
                    rng.range_f64(-70.0, 70.0),
                    rng.range_f64(-70.0, 70.0),
                    rng.range_f64(-160.0, 30.0),
                );
                (p, p)
            }
            // Small octree leaf voxels near surface.
            _ => {
                let cx = center.x + rng.range_f64(-25.0, 25.0);
                let cy = center.y + rng.range_f64(-25.0, 25.0);
                let cz = center.z + rng.range_f64(-35.0, 35.0);
                let h = rng.range_f64(0.15, 2.0);
                (
                    Point3::new(cx - h, cy - h, cz - h),
                    Point3::new(cx + h, cy + h, cz + h),
                )
            }
        };

        let (lo, hi) = sdf.eval_interval(min, max);
        assert!(
            lo.is_finite() && hi.is_finite() && lo <= hi,
            "{name}: invalid interval ({lo}, {hi}) at box {box_idx}"
        );
        let (w_lo, w_hi) = sdf.feather_weight_interval(min, max);
        assert!(
            w_lo.is_finite() && w_hi.is_finite() && w_lo <= w_hi && w_lo >= 0.0 && w_hi <= 1.0,
            "{name}: invalid feather weight interval ({w_lo}, {w_hi}) at box {box_idx}"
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
            let val = sdf.eval(p);
            assert!(
                val.is_finite() && val >= lo - 1e-10 && val <= hi + 1e-10,
                "{name}: corner {p:?} eval={val} outside [{lo}, {hi}] at box {box_idx}"
            );
            let w = sdf.feather_weight(p);
            assert!(
                w.is_finite() && w >= w_lo - 1e-12 && w <= w_hi + 1e-12,
                "{name}: corner {p:?} weight={w} outside [{w_lo}, {w_hi}] at box {box_idx}"
            );
        }
        for _ in 0..4 {
            let p = Point3::new(
                rng.range_f64(min.x, max.x),
                rng.range_f64(min.y, max.y),
                rng.range_f64(min.z, max.z),
            );
            let val = sdf.eval(p);
            assert!(
                val.is_finite() && val >= lo - 1e-10 && val <= hi + 1e-10,
                "{name}: interior {p:?} eval={val} outside [{lo}, {hi}] at box {box_idx}"
            );
        }
    }
}

#[test]
fn extracts_gastrocnemius_and_medial_tibial_flare_patches_deterministically() {
    let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 40, 56, 42).unwrap();
    let mesh = &tt.mesh;

    // 1. Posterior gastrocnemius / calf belly patch via LandmarkRegion.
    let calf_sel = PatchSelection::LandmarkRegion {
        center_mm: Vec3::new(0.0, -45.0, -75.0),
        radius_mm: 36.0,
        z_bounds: Some([-120.0, -30.0]),
    };
    let calf_a = extract_pressure_tolerant_patch(mesh, &calf_sel).unwrap();
    let calf_b = extract_pressure_tolerant_patch(mesh, &calf_sel).unwrap();
    assert_eq!(calf_a, calf_b, "patch extraction must be deterministic");
    assert_orthonormal_right_handed_frame(&calf_a);
    assert_eq!(calf_a.feather_border_mm, DEFAULT_FEATHER_BORDER_MM);
    assert!(calf_a.boundary_loop_mm.len() >= 8);
    assert!(calf_a.surface_area_mm2 > 500.0);
    assert!(
        calf_a.mean_normal.y < -0.7,
        "calf normal should face posteriorly (-Y): {:?}",
        calf_a.mean_normal
    );
    assert!(
        calf_a.subtended_arc_deg > 25.0 && calf_a.subtended_arc_deg < 110.0,
        "unexpected calf subtended arc: {} deg",
        calf_a.subtended_arc_deg
    );

    // Explicitly elongated vertical calf strip via VertexMask must orient pca_tangent_u along +Z.
    let tall_mask: Vec<usize> = mesh
        .vertices
        .iter()
        .enumerate()
        .filter(|(_, v)| v.y < -25.0 && v.x.abs() < 18.0 && (-125.0..=-25.0).contains(&v.z))
        .map(|(i, _)| i)
        .collect();
    let tall_calf =
        extract_pressure_tolerant_patch(mesh, &PatchSelection::VertexMask(tall_mask)).unwrap();
    assert_orthonormal_right_handed_frame(&tall_calf);
    assert!(
        tall_calf.pca_tangent_u.z > 0.9,
        "expected PCA major tangent along +Z on vertically elongated calf strip, got {:?}",
        tall_calf.pca_tangent_u
    );

    // 2. Medial tibial flare patch (straddling the -X / theta = +-pi branch cut).
    let flare_sel = PatchSelection::LandmarkRegion {
        center_mm: Vec3::new(-48.0, 0.0, -45.0),
        radius_mm: 24.0,
        z_bounds: None,
    };
    let flare = extract_pressure_tolerant_patch(mesh, &flare_sel).unwrap();
    assert_orthonormal_right_handed_frame(&flare);
    assert!(
        flare.mean_normal.x < -0.7,
        "medial flare normal should face medially (-X): {:?}",
        flare.mean_normal
    );
    assert!(
        flare.subtended_arc_deg > 15.0 && flare.subtended_arc_deg < 90.0,
        "branch-cut seam must not corrupt subtended arc: {} deg",
        flare.subtended_arc_deg
    );

    // Explicit VertexMask extraction of the same vertices must produce an identical patch.
    let flare_from_mask =
        extract_pressure_tolerant_patch(mesh, &PatchSelection::VertexMask(flare.vertex_indices.clone()))
            .unwrap();
    assert_eq!(flare_from_mask, flare);
}

#[test]
fn patch_mask_sdf_and_json_roundtrip_are_interval_sound() {
    let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 36, 48, 7).unwrap();
    let mesh = &tt.mesh;

    let calf_sel = PatchSelection::LandmarkRegion {
        center_mm: Vec3::new(0.0, -46.0, -72.0),
        radius_mm: 32.0,
        z_bounds: None,
    };
    let patch = extract_pressure_tolerant_patch(mesh, &calf_sel).unwrap();
    let sdf = patch.mask_sdf().unwrap();

    // Patch centroid on surface should be strictly inside (negative distance), boundary ~ 0,
    // opposite anterior side strictly outside (positive distance).
    let center_surface_pt = patch.submesh.vertices[patch.submesh.nearest_vertex(patch.center_mm)];
    let d_center = sdf.eval(center_surface_pt.to_point3());
    assert!(
        d_center < -10.0,
        "interior surface point should have d < -10 mm, got {d_center}"
    );
    assert!((sdf.feather_weight(center_surface_pt.to_point3()) - 1.0).abs() < 1e-12);

    for &bp in &patch.boundary_loop_mm {
        let d_b = sdf.eval(bp.to_point3());
        assert!(
            d_b.abs() < 1e-6,
            "boundary vertex {bp:?} should have |d| ~ 0, got {d_b}"
        );
        assert_eq!(sdf.feather_weight(bp.to_point3()), 0.0);
    }

    let anterior_pt = Point3::new(0.0, 50.0, -72.0);
    let d_ant = sdf.eval(anterior_pt);
    assert!(
        d_ant > 20.0,
        "opposite anterior point should be well outside patch, got {d_ant}"
    );
    assert_eq!(sdf.feather_weight(anterior_pt), 0.0);

    assert_mask_interval_sound(&sdf, patch.center_mm, "SurfaceBvh", 0x9A7C_0001);

    // Lossless serde round-trip + projected-polygon fallback IntervalField check.
    let json = serde_json::to_string(&patch).unwrap();
    let restored: AnatomicalPatch = serde_json::from_str(&json).unwrap();
    assert_eq!(restored.vertex_indices, patch.vertex_indices);
    assert_eq!(restored.submesh.faces, patch.submesh.faces);
    assert_eq!(restored.boundary_loop_mm.len(), patch.boundary_loop_mm.len());
    assert!(math3d::v_dist(restored.center_mm, patch.center_mm) < 1e-12);
    assert!(math3d::v_dist(restored.mean_normal, patch.mean_normal) < 1e-12);
    assert!(math3d::v_dist(restored.pca_tangent_u, patch.pca_tangent_u) < 1e-12);
    assert!(math3d::v_dist(restored.pca_tangent_v, patch.pca_tangent_v) < 1e-12);
    assert!((restored.subtended_arc_deg - patch.subtended_arc_deg).abs() < 1e-12);
    assert!((restored.surface_area_mm2 - patch.surface_area_mm2).abs() < 1e-12);
    for (a, b) in restored
        .boundary_loop_mm
        .iter()
        .zip(&patch.boundary_loop_mm)
    {
        assert!(math3d::v_dist(*a, *b) < 1e-12);
    }
    let fallback_sdf = restored.mask_sdf().unwrap();
    assert!(fallback_sdf.eval(patch.center_mm.to_point3()) < -5.0);
    assert_mask_interval_sound(&fallback_sdf, patch.center_mm, "ProjectedPolygon", 0x9A7C_0002);

    // Non-finite query points / inverted AABBs fail cleanly.
    assert!(sdf.try_eval(Point3::new(f64::NAN, 0.0, 0.0)).is_err());
    let (bad_lo, bad_hi) = sdf.eval_interval(Point3::new(10.0, 0.0, 0.0), Point3::new(0.0, 1.0, 1.0));
    assert!(bad_lo.is_nan() && bad_hi.is_nan());
}

#[test]
fn rejects_empty_disconnected_noisy_and_invalid_patches() {
    let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 32, 40, 99).unwrap();
    let mesh = &tt.mesh;

    // 1. Empty VertexMask.
    assert!(matches!(
        extract_pressure_tolerant_patch(mesh, &PatchSelection::VertexMask(Vec::new())),
        Err(OpError::InvalidGeometry(_))
    ));

    // 2. Out-of-bounds vertex index.
    assert!(matches!(
        extract_pressure_tolerant_patch(mesh, &PatchSelection::VertexMask(vec![mesh.vertices.len()])),
        Err(OpError::InvalidGeometry(_))
    ));

    // 3. Disconnected noisy mask: valid calf patch + 1 stray anterior vertex.
    let valid_patch = extract_pressure_tolerant_patch(
        mesh,
        &PatchSelection::LandmarkRegion {
            center_mm: Vec3::new(0.0, -45.0, -75.0),
            radius_mm: 24.0,
            z_bounds: None,
        },
    )
    .unwrap();
    let stray_anterior = mesh.nearest_vertex(Vec3::new(0.0, 55.0, -75.0));
    let mut noisy = valid_patch.vertex_indices.clone();
    noisy.push(stray_anterior);
    assert!(matches!(
        extract_pressure_tolerant_patch(mesh, &PatchSelection::VertexMask(noisy)),
        Err(OpError::InvalidGeometry(_))
    ));

    // 4. Two disconnected patches (calf + anterior shin).
    let anterior_patch = extract_pressure_tolerant_patch(
        mesh,
        &PatchSelection::LandmarkRegion {
            center_mm: Vec3::new(0.0, 45.0, -75.0),
            radius_mm: 20.0,
            z_bounds: None,
        },
    )
    .unwrap();
    let mut two_islands = valid_patch.vertex_indices.clone();
    two_islands.extend(&anterior_patch.vertex_indices);
    assert!(matches!(
        extract_pressure_tolerant_patch(mesh, &PatchSelection::VertexMask(two_islands)),
        Err(OpError::InvalidGeometry(_))
    ));

    // 5. Bowtie / pinched vertex in a planar 2x2 grid (triangles [0,1,4] and [2,3,4]? Build explicit bowtie).
    let bowtie_mesh = TriMesh::try_new(
        vec![
            Vec3::new(-10.0, -10.0, 0.0),
            Vec3::new(10.0, -10.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(-10.0, 10.0, 0.0),
            Vec3::new(10.0, 10.0, 0.0),
        ],
        vec![[0, 1, 2], [2, 4, 3]],
    )
    .unwrap();
    assert!(matches!(
        extract_pressure_tolerant_patch(&bowtie_mesh, &PatchSelection::VertexMask(vec![0, 1, 2, 3, 4])),
        Err(OpError::InvalidGeometry(_))
    ));

    // 6. Closed whole mesh has no boundary loop -> rejected.
    let all_verts: Vec<usize> = (0..mesh.vertices.len()).collect();
    assert!(matches!(
        extract_pressure_tolerant_patch(mesh, &PatchSelection::VertexMask(all_verts)),
        Err(OpError::InvalidGeometry(_))
    ));

    // 7. Invalid LandmarkRegion / feather parameters.
    assert!(matches!(
        extract_pressure_tolerant_patch(
            mesh,
            &PatchSelection::LandmarkRegion {
                center_mm: Vec3::new(0.0, 0.0, 0.0),
                radius_mm: -5.0,
                z_bounds: None,
            }
        ),
        Err(OpError::InvalidParameter { .. })
    ));
    assert!(matches!(
        extract_pressure_tolerant_patch_with_feather(
            mesh,
            &PatchSelection::VertexMask(valid_patch.vertex_indices.clone()),
            0.0,
        ),
        Err(OpError::InvalidParameter { .. })
    ));
}

#[test]
fn extracts_compensating_patches_from_longitudinal_atrophy_diff() {
    let base_case =
        generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 40, 56, 19).unwrap();
    let base = &base_case.mesh;

    // Localized posterior calf atrophy (-5.5 mm) leaving bony landmarks anchored.
    let atrophied = base.transformed(|v| {
        if v.y < -15.0 && (-135.0..=-25.0).contains(&v.z) {
            let wy = ((-v.y - 15.0) / 30.0).clamp(0.0, 1.0);
            let wz = (1.0 - ((v.z + 80.0) / 55.0).powi(2)).clamp(0.0, 1.0);
            Vec3::new(v.x, v.y + 5.5 * wy * wz, v.z)
        } else {
            v
        }
    });

    let cfg = AtrophyDiffConfig::default().with_landmarks(
        base_case.landmark_coords.clone(),
        base_case.landmark_coords.clone(),
    );
    let diff = compare_scans_longitudinal(base, &atrophied, &cfg).unwrap();

    let sel = PatchSelection::from_atrophy_diff(&diff, -1.5);
    let patches =
        extract_pressure_tolerant_patches(base, &sel, DEFAULT_FEATHER_BORDER_MM).unwrap();
    assert_eq!(patches.len(), 1);
    let calf_patch = &patches[0];
    assert_orthonormal_right_handed_frame(calf_patch);
    assert!(calf_patch.mean_normal.y < -0.7);
    assert!(calf_patch.center_mm.z < -40.0 && calf_patch.center_mm.z > -120.0);
    assert!(calf_patch.surface_area_mm2 > 400.0);

    // Every patch vertex must correspond to Delta d < -1.5 mm.
    for &vi in &calf_patch.vertex_indices {
        assert!(
            diff.per_vertex_dev_mm[vi] < -1.5,
            "patch vertex {vi} had dev={} >= -1.5",
            diff.per_vertex_dev_mm[vi]
        );
    }

    // Single-patch extractor also succeeds on a clean single atrophy pocket.
    let single = extract_pressure_tolerant_patch(base, &sel).unwrap();
    assert_eq!(single, *calf_patch);

    // Two separate synthetic atrophy pockets should be rejected by single-patch extractor
    // and both extracted largest-first by extract_pressure_tolerant_patches.
    let mut two_pocket_diff = vec![0.0_f64; base.vertices.len()];
    for (i, &v) in base.vertices.iter().enumerate() {
        if math3d::v_dist(v, Vec3::new(0.0, -45.0, -80.0)) < 24.0 {
            two_pocket_diff[i] = -3.0;
        } else if math3d::v_dist(v, Vec3::new(-45.0, 0.0, -45.0)) < 16.0 {
            two_pocket_diff[i] = -2.2;
        }
    }
    let two_sel = PatchSelection::AtrophyThreshold {
        diff_mm: two_pocket_diff,
        threshold_mm: -1.5,
    };
    assert!(matches!(
        extract_pressure_tolerant_patch(base, &two_sel),
        Err(OpError::InvalidGeometry(_))
    ));
    let multi = extract_pressure_tolerant_patches(base, &two_sel, DEFAULT_FEATHER_BORDER_MM).unwrap();
    assert_eq!(multi.len(), 2);
    assert!(multi[0].surface_area_mm2 >= multi[1].surface_area_mm2);
    let _: BTreeMap<_, _> = base_case.landmark_coords;
}
