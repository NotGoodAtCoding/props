use nalgebra::Point3;
use op_core::{
    math3d, ClinicalAnnotation, ClinicalId, DeterministicRng, IntervalField, OpError, RbfKernel,
    ResolutionStatus, ScalarField, SymptomType, TriMesh,
};
use op_rectify::{
    annotation_operation_id, apply_annotation_suggestion, apply_recipe, collect_density_overrides,
    default_recipe_for_device, generate_transtibial_limb, mesh_sha256_hex,
    remove_annotation_suggestion, suggest_action_for_annotation, OpRecipe, SuggestedAdjustment,
    RECOMMENDED_SHIM_THICKNESSES_MM,
};

fn max_vertex_diff_mm(a: &TriMesh, b: &TriMesh) -> f64 {
    assert_eq!(a.vertices.len(), b.vertices.len());
    a.vertices
        .iter()
        .zip(&b.vertices)
        .map(|(&va, &vb)| math3d::v_dist(va, vb))
        .fold(0.0_f64, f64::max)
}

fn make_annotation(
    seed: u64,
    position_mm: Point3<f64>,
    radius_mm: f64,
    symptom: SymptomType,
    severity: u8,
) -> ClinicalAnnotation {
    ClinicalAnnotation::new(
        ClinicalId::from_seed(seed),
        "2026-12-04T01:00:00Z",
        position_mm,
        radius_mm,
        symptom,
        severity,
        None,
        None,
        ResolutionStatus::Open,
        "Clinical fit check",
    )
    .expect("valid test annotation")
}

#[test]
fn suggest_action_maps_pain_redness_blister_pinching_and_slippage_deterministically() {
    let pos = Point3::new(2.0, 44.0, -70.0);

    for symptom in [
        SymptomType::BonyPain,
        SymptomType::Redness,
        SymptomType::Blister,
        SymptomType::Pinching,
    ] {
        let mut prev_offset = 0.0_f64;
        let mut prev_delta = 0.0_f64;
        for severity in 1..=5 {
            let ann = make_annotation(0x1000 + u64::from(severity), pos, 18.0, symptom, severity);
            let s1 = suggest_action_for_annotation(&ann).expect("suggestion should succeed");
            let s2 = suggest_action_for_annotation(&ann).expect("deterministic repeat");
            assert_eq!(s1, s2);

            match s1 {
                SuggestedAdjustment::LocalRelief {
                    modifier_id,
                    operation_id,
                    recipe_operation,
                    relief_offset_mm,
                    density_override,
                } => {
                    assert_ne!(modifier_id, ann.id);
                    assert_eq!(operation_id, format!("ann_{}", ann.id));
                    assert_eq!(recipe_operation["op"], "sculpt_stroke");
                    assert_eq!(recipe_operation["id"], operation_id);
                    assert_eq!(recipe_operation["falloff"], "gaussian");
                    assert_eq!(recipe_operation["mode"], "add");
                    assert_eq!(recipe_operation["radius_mm"], 18.0);
                    assert_eq!(
                        recipe_operation["xyz"],
                        serde_json::json!([pos.x, pos.y, pos.z])
                    );

                    assert!(
                        (1.5..=3.0).contains(&relief_offset_mm),
                        "relief_offset_mm {relief_offset_mm} out of [1.5, 3.0]"
                    );
                    assert!(
                        (-0.20..=-0.10).contains(&density_override.density_delta),
                        "density_delta {} out of [-0.20, -0.10]",
                        density_override.density_delta
                    );
                    assert_eq!(density_override.annotation_id, Some(ann.id));
                    assert_eq!(density_override.center_mm, pos);
                    assert_eq!(density_override.radius_mm, 18.0);
                    assert_eq!(density_override.kernel, RbfKernel::Gaussian);

                    if severity == 3 {
                        assert!((relief_offset_mm - 2.25).abs() < 1e-12);
                        assert!((density_override.density_delta - (-0.15)).abs() < 1e-12);
                    }
                    if severity > 1 {
                        assert!(relief_offset_mm > prev_offset);
                        assert!(density_override.density_delta < prev_delta);
                    }
                    prev_offset = relief_offset_mm;
                    prev_delta = density_override.density_delta;
                }
                other => panic!("expected LocalRelief for {symptom:?}, got {other:?}"),
            }
        }
    }

    let slip = make_annotation(0x2000, pos, 24.0, SymptomType::Slippage, 4);
    let slip_adj = suggest_action_for_annotation(&slip).expect("slippage suggestion");
    assert_eq!(
        slip_adj,
        SuggestedAdjustment::VolumeShimPatch {
            annotation_id: slip.id,
            center_mm: pos,
            radius_mm: 24.0,
            recommended_thicknesses_mm: RECOMMENDED_SHIM_THICKNESSES_MM,
        }
    );

    // Invalid annotation severity must fail loudly.
    let mut invalid = make_annotation(0x3000, pos, 15.0, SymptomType::BonyPain, 3);
    invalid.severity = 0;
    assert!(matches!(
        suggest_action_for_annotation(&invalid),
        Err(OpError::InvalidParameter { .. })
    ));
}

#[test]
fn apply_and_remove_annotation_suggestion_round_trips_within_1e5_mm_without_mutating_scan() {
    let seed: u64 = 42;
    let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 40, 56, seed)
        .expect("synthetic TT limb");
    let scan_hash_before = mesh_sha256_hex(&tt.mesh);

    let mut recipe = default_recipe_for_device("tt", &tt.landmark_coords);
    let baseline = apply_recipe(&tt.mesh, &recipe).expect("baseline recipe evaluation");

    let crest_vec = tt.landmark_coords["tibial_crest"];
    let crest_pt = Point3::new(crest_vec.x, crest_vec.y, crest_vec.z);
    let mut ann = make_annotation(0xDEAD_BEEF, crest_pt, 20.0, SymptomType::BonyPain, 3);
    let expected_op_id = annotation_operation_id(ann.id);

    let applied = apply_annotation_suggestion(&mut recipe, &mut ann)
        .expect("apply_annotation_suggestion should succeed");
    let expected_mod_id = match &applied {
        SuggestedAdjustment::LocalRelief { modifier_id, .. } => *modifier_id,
        other => panic!("expected LocalRelief, got {other:?}"),
    };
    assert_eq!(ann.linked_modifier_id, Some(expected_mod_id));
    assert_eq!(
        recipe
            .operations
            .iter()
            .filter(|op| op.get("id").and_then(|v| v.as_str()) == Some(expected_op_id.as_str()))
            .count(),
        1
    );

    // Re-applying after changing severity upserts in place instead of duplicating.
    ann.severity = 5;
    let updated = apply_annotation_suggestion(&mut recipe, &mut ann)
        .expect("re-applying annotation should upsert in place");
    match updated {
        SuggestedAdjustment::LocalRelief {
            relief_offset_mm, ..
        } => assert!((relief_offset_mm - 3.0).abs() < 1e-12),
        other => panic!("expected LocalRelief, got {other:?}"),
    }
    assert_eq!(
        recipe
            .operations
            .iter()
            .filter(|op| op.get("id").and_then(|v| v.as_str()) == Some(expected_op_id.as_str()))
            .count(),
        1
    );

    // Rectified mesh moves outward over the pain pin; canonical scan remains untouched.
    let edited = apply_recipe(&tt.mesh, &recipe).expect("apply recipe with annotation relief");
    assert_eq!(mesh_sha256_hex(&tt.mesh), scan_hash_before);
    let crest_idx = tt.landmarks["tibial_crest"];
    let normal = tt.mesh.vertex_normals()[crest_idx];
    let relief_delta = math3d::v_dot(
        math3d::v_sub(
            edited.rectified_mesh.vertices[crest_idx],
            baseline.rectified_mesh.vertices[crest_idx],
        ),
        normal,
    );
    assert!(
        relief_delta > 2.5,
        "expected >= 2.5 mm outward relief at severity 5, got {relief_delta} mm"
    );

    // Removing the annotation suggestion + JSON round-trip reproduces baseline within < 1e-5 mm.
    assert!(remove_annotation_suggestion(&mut recipe, &mut ann));
    assert_eq!(ann.linked_modifier_id, None);
    let json = recipe.to_json_pretty().expect("serialize reverted recipe");
    let decoded = OpRecipe::from_json(&json).expect("deserialize reverted recipe");
    let restored = apply_recipe(&tt.mesh, &decoded).expect("apply reverted recipe");
    let round_trip_err = max_vertex_diff_mm(&restored.rectified_mesh, &baseline.rectified_mesh);
    assert!(
        round_trip_err < 1e-5,
        "annotation round-trip error {round_trip_err} mm >= 1e-5 mm"
    );
    assert_eq!(mesh_sha256_hex(&tt.mesh), scan_hash_before);

    // Slippage symptom flags a VolumeShimPatch and clears any linked relief modifier.
    let mut slip_ann = make_annotation(0xCAFE_0001, crest_pt, 22.0, SymptomType::Slippage, 4);
    let ops_before = recipe.operations.len();
    let slip_res =
        apply_annotation_suggestion(&mut recipe, &mut slip_ann).expect("slippage apply");
    assert!(matches!(
        slip_res,
        SuggestedAdjustment::VolumeShimPatch { .. }
    ));
    assert_eq!(slip_ann.linked_modifier_id, None);
    assert_eq!(recipe.operations.len(), ops_before);
}

#[test]
fn suggested_density_overrides_satisfy_1000_box_interval_soundness_and_active_filtering() {
    let p_pain = Point3::new(0.0, 46.0, -75.0);
    let p_red = Point3::new(48.0, 0.0, -25.0);
    let p_resolved = Point3::new(-40.0, 10.0, -50.0);
    let p_slip = Point3::new(0.0, -45.0, -90.0);

    let ann_pain = make_annotation(11, p_pain, 20.0, SymptomType::BonyPain, 3);
    let ann_red = make_annotation(12, p_red, 16.0, SymptomType::Redness, 5);
    let mut ann_resolved = make_annotation(13, p_resolved, 18.0, SymptomType::Blister, 4);
    ann_resolved.status = ResolutionStatus::Resolved;
    let ann_slip = make_annotation(14, p_slip, 25.0, SymptomType::Slippage, 3);

    let overrides =
        collect_density_overrides(&[ann_pain, ann_red, ann_resolved, ann_slip]).expect("overrides");
    assert_eq!(overrides.len(), 2);
    assert!((overrides[0].density_delta - (-0.15)).abs() < 1e-12);
    assert!((overrides[1].density_delta - (-0.20)).abs() < 1e-12);

    let mut rng = DeterministicRng::new(0x7777_8888);
    for term in &overrides {
        for _ in 0..1000 {
            let cx = rng.range_f64(-80.0, 80.0);
            let cy = rng.range_f64(-80.0, 80.0);
            let cz = rng.range_f64(-160.0, 40.0);
            let hx = rng.range_f64(0.5, 20.0);
            let hy = rng.range_f64(0.5, 20.0);
            let hz = rng.range_f64(0.5, 20.0);
            let min = Point3::new(cx - hx, cy - hy, cz - hz);
            let max = Point3::new(cx + hx, cy + hy, cz + hz);

            let (lo, hi) = term.eval_interval(min, max);
            assert!(lo.is_finite() && hi.is_finite() && lo <= hi);

            for _sample in 0..4 {
                let p = Point3::new(
                    rng.range_f64(min.x, max.x),
                    rng.range_f64(min.y, max.y),
                    rng.range_f64(min.z, max.z),
                );
                let val = term.eval(p);
                assert!(
                    val >= lo - 1e-12 && val <= hi + 1e-12,
                    "val {val} outside [{lo}, {hi}]"
                );
            }
            // Center probe if inside box.
            let clamped = Point3::new(
                term.center_mm.x.clamp(min.x, max.x),
                term.center_mm.y.clamp(min.y, max.y),
                term.center_mm.z.clamp(min.z, max.z),
            );
            let v_c = term.eval(clamped);
            assert!(v_c >= lo - 1e-12 && v_c <= hi + 1e-12);
        }
    }
}
