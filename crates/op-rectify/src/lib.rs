//! Stage 1 clinical O&P geometry kernel: scan QA, mesh repair, non-destructive rectification,
//! procedural anatomical generators, and watertight socket/AFO shelling.

pub mod gait_bridge;
pub mod metrology;
pub mod recipe;
pub mod rectify;
pub mod repair;
pub mod scan_qa;
#[cfg(feature = "sdf")]
pub mod sdf;
pub mod shell;
pub mod synthetic;

pub use gait_bridge::{
    analyze_gait_mot, analyze_gait_mot_str, parse_opensim_mot, parse_opensim_mot_str,
    GaitClinicalSummary, GaitTable,
};
pub use metrology::{compare_scans, horn_rigid_transform, icp_align_scans, ScanComparisonResult};
pub use recipe::{default_recipe_for_device, diff_recipes, mesh_sha256_hex, OpRecipe};
pub use rectify::{apply_afo_posture, apply_recipe, taubin_smooth_mesh, RectificationResult};
pub use repair::{repair_scan_mesh, RepairReport};
pub use scan_qa::{run_scan_qa, ScanQaReport};
#[cfg(feature = "sdf")]
pub use sdf::{
    build_coupled_liner_socket_sdfs, measure_sdf_circumferences, measure_sdf_slice_z,
    CoupledSdfs, MeshSdf, OffsetSdf, SdfGrid,
};
pub use shell::{
    build_afo_shell, build_tf_socket_shell, build_tt_socket_shell, export_carver_positive,
    CarverPositiveResult, ShellBuildResult,
};
pub use synthetic::{
    corrupt_scan, generate_foot_ankle_mesh, generate_transfemoral_limb, generate_transtibial_limb,
    ScanCorruptionConfig, SyntheticLimbCase,
};

#[cfg(test)]
mod tests {
    use op_core::{math3d, OpError, TriMesh, Vec3};

    use super::*;

    fn max_vertex_diff_mm(a: &TriMesh, b: &TriMesh) -> f64 {
        assert_eq!(a.vertices.len(), b.vertices.len());
        a.vertices
            .iter()
            .zip(&b.vertices)
            .map(|(&va, &vb)| math3d::v_dist(va, vb))
            .fold(0.0_f64, f64::max)
    }

    #[test]
    fn full_tt_limb_knee_patella_qa_and_contoured_trimlines() {
        let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 44, 64, 0)
            .expect("TT limb generation should succeed");
        assert!(tt.mesh.is_watertight_manifold());
        assert!(tt.mesh.signed_volume() > 0.0);

        // Verify broad, low-profile patella above MPT and below suprapatellar dip.
        let pat_y = tt
            .mesh
            .vertices
            .iter()
            .filter(|v| (28.0..=38.0).contains(&v.z) && v.x.abs() < 8.0)
            .map(|v| v.y)
            .fold(f64::NEG_INFINITY, f64::max);
        let pat_side_y = tt
            .mesh
            .vertices
            .iter()
            .filter(|v| (28.0..=38.0).contains(&v.z) && (14.0..=22.0).contains(&v.x.abs()))
            .map(|v| v.y)
            .fold(f64::NEG_INFINITY, f64::max);
        let supra_y = tt
            .mesh
            .vertices
            .iter()
            .filter(|v| (56.0..=63.0).contains(&v.z) && v.x.abs() < 8.0)
            .map(|v| v.y)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(pat_y - supra_y > 5.0);
        assert!(pat_y - pat_side_y < 4.0);

        let (aligned, qa) = run_scan_qa(
            &tt.mesh,
            tt.landmark_coords.get("mpt").copied(),
            tt.landmark_coords.get("distal_end").copied(),
        )
        .expect("scan QA should succeed");
        assert_eq!(qa.status, "PASS", "QA errors: {:?}", qa.errors);

        for preset in ["ptb", "ptb_sc", "ptb_scsp"] {
            let tl = serde_json::json!({ "preset": preset });
            let sh = build_tt_socket_shell(&aligned, 4.5, 2.5, 5.0, 5.0, Some(38.0), Some(&tl))
                .expect("contoured socket shell should build");
            assert!(
                sh.shell_mesh.is_watertight_manifold(),
                "{preset} shell not watertight"
            );
            assert!(sh.shell_mesh.signed_volume() > 0.0);

            let cv =
                export_carver_positive(&aligned, 12.0, 40.0, 12.7, 95.0, Some(38.0), Some(&tl))
                    .expect("carver positive should build");
            assert!(
                cv.positive_mesh.is_watertight_manifold(),
                "{preset} carver not watertight"
            );
        }
    }

    #[test]
    fn tf_limb_qa_rectify_shell_and_carver() {
        let tf = generate_transfemoral_limb(235.0, 68.0, 95.0, false, 58, 64, 7)
            .expect("TF limb generation should succeed");
        assert!(tf.mesh.is_watertight_manifold());
        assert!(tf.mesh.signed_volume() > 0.0);

        let (aligned, qa) = run_scan_qa(
            &tf.mesh,
            tf.landmark_coords.get("mpt").copied(),
            tf.landmark_coords.get("distal_end").copied(),
        )
        .expect("TF scan QA should succeed");
        assert_eq!(qa.status, "PASS", "TF QA errors: {:?}", qa.errors);

        let rec = default_recipe_for_device("tf", &tf.landmark_coords);
        let res = apply_recipe(&aligned, &rec).expect("TF rectify should succeed");
        let sh = build_tf_socket_shell(
            &res.rectified_mesh,
            5.5,
            3.0,
            5.0,
            8.0,
            Some(45.0),
            rec.shell.get("trimline"),
        )
        .expect("TF shell should build");
        assert!(sh.shell_mesh.is_watertight_manifold());
        assert!(sh.shell_mesh.signed_volume() > 0.0);
    }

    #[test]
    fn afo_anatomical_heel_arch_forefoot_and_shell() {
        let afo0 = generate_foot_ankle_mesh(0.0, 0.0, 240.0, 230.0, 56, 60, 0)
            .expect("neutral foot-ankle mesh should generate");
        assert!(afo0.mesh.is_watertight_manifold());

        let ach_y = afo0
            .mesh
            .vertices
            .iter()
            .filter(|v| (78.0..=90.0).contains(&v.z))
            .map(|v| v.y)
            .fold(f64::INFINITY, f64::min);
        let heel_y = afo0
            .mesh
            .vertices
            .iter()
            .filter(|v| (10.0..=35.0).contains(&v.z))
            .map(|v| v.y)
            .fold(f64::INFINITY, f64::min);
        assert!(ach_y - heel_y > 10.0);

        let afo_pf = generate_foot_ankle_mesh(12.0, 5.0, 240.0, 230.0, 56, 60, 0)
            .expect("plantarflexed foot-ankle mesh should generate");
        let neutral = apply_afo_posture(&afo_pf.mesh, 12.0, 5.0, 10.0)
            .expect("AFO posture correction should succeed");
        let sh = build_afo_shell(&neutral, 4.5, 2.5, 10.0).expect("AFO shell should build");
        assert!(sh.shell_mesh.is_watertight_manifold());
        assert!(sh.shell_mesh.signed_volume() > 0.0);
        assert!(sh.trimline_min_radius_mm >= 8.0);
    }

    #[test]
    fn sculpt_strokes_and_taubin_smoothing() {
        let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 44, 64, 3)
            .expect("TT limb generation should succeed");
        let n0 = tt.mesh.vertex_normals();
        let pt_add = tt.landmark_coords["tibial_crest"];
        let pt_rem = tt.landmark_coords["popliteal"];

        let mut rec = default_recipe_for_device("tt", &tt.landmark_coords);
        rec.liner_thickness_mm = 0.0;
        rec.operations = vec![
            serde_json::json!({
                "op": "sculpt_stroke",
                "id": "add_crest",
                "mode": "add",
                "points": [[pt_add.x, pt_add.y, pt_add.z], [pt_add.x, pt_add.y, pt_add.z - 25.0]],
                "offset_mm": 5.0,
                "radius_mm": 22.0,
                "falloff": "gaussian"
            }),
            serde_json::json!({
                "op": "sculpt_stroke",
                "id": "rem_pop",
                "mode": "remove",
                "points": [[pt_rem.x, pt_rem.y, pt_rem.z]],
                "offset_mm": 4.5,
                "radius_mm": 24.0,
                "falloff": "flat_pad"
            }),
        ];

        let res_raw = apply_recipe(&tt.mesh, &rec).expect("rectify should succeed");
        let idx_add = tt.landmarks["tibial_crest"];
        let idx_rem = tt.landmarks["popliteal"];
        let d_add = math3d::v_dot(
            math3d::v_sub(
                res_raw.rectified_mesh.vertices[idx_add],
                tt.mesh.vertices[idx_add],
            ),
            n0[idx_add],
        );
        let d_rem = math3d::v_dot(
            math3d::v_sub(
                res_raw.rectified_mesh.vertices[idx_rem],
                tt.mesh.vertices[idx_rem],
            ),
            n0[idx_rem],
        );
        assert!(d_add > 4.0);
        assert!(d_rem < -3.5);

        rec.operations.push(serde_json::json!({
            "op": "smooth",
            "id": "smooth_global",
            "iterations": 4,
            "strength": 0.5
        }));
        let res_sm = apply_recipe(&tt.mesh, &rec).expect("smooth rectify should succeed");
        assert!(res_sm.rectified_mesh.is_watertight_manifold());
        let vol_ratio = (res_sm.rectified_mesh.signed_volume()
            - res_raw.rectified_mesh.signed_volume())
        .abs()
            / res_raw.rectified_mesh.signed_volume().max(1.0);
        assert!(vol_ratio < 0.01);
    }

    #[test]
    fn modifier_round_trip_reversibility_within_1e5_mm() {
        let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 40, 56, 42)
            .expect("TT limb should generate");
        let pt_crest = tt.landmark_coords["tibial_crest"];

        // 1. Non-destructive OpRecipe apply -> JSON round-trip -> revert reproduces M_0 within < 1e-5 mm.
        let mut base_recipe = default_recipe_for_device("tt", &tt.landmark_coords);
        base_recipe.liner_thickness_mm = 0.0;
        base_recipe.operations.clear();

        let baseline = apply_recipe(&tt.mesh, &base_recipe).expect("baseline apply");
        assert!(max_vertex_diff_mm(&baseline.rectified_mesh, &tt.mesh) < 1e-12);

        let modifiers = vec![
            serde_json::json!({"op": "global_compression", "id": "mod_glob", "z_range_mm": [-220.0, 42.0], "percent": -4.0, "transition_mm": 20.0}),
            serde_json::json!({"op": "zoned_compression", "id": "mod_zone", "z_range_mm": [-160.0, -40.0], "percent": -2.5, "transition_mm": 15.0}),
            serde_json::json!({"op": "landmark_relief", "id": "mod_pt_bar", "landmark": "pt_bar", "offset_mm": -6.0, "radius_mm": 20.0}),
            serde_json::json!({"op": "landmark_relief", "id": "mod_fib_relief", "landmark": "fibular_head", "offset_mm": 4.5, "radius_mm": 24.0, "falloff": "flat_pad"}),
            serde_json::json!({"op": "sculpt_stroke", "id": "mod_sculpt", "mode": "add", "points": [[pt_crest.x, pt_crest.y, pt_crest.z]], "offset_mm": 3.5, "radius_mm": 18.0}),
            serde_json::json!({"op": "smooth", "id": "mod_smooth", "iterations": 4, "strength": 0.5}),
        ];

        for modifier in modifiers {
            let mod_id = modifier["id"].as_str().unwrap().to_string();
            let mut edited = base_recipe.clone();
            edited.upsert_operation(modifier).expect("upsert modifier");

            let encoded = edited.to_json_pretty().expect("serialize recipe");
            let decoded = OpRecipe::from_json(&encoded).expect("deserialize recipe");
            let modified = apply_recipe(&tt.mesh, &decoded).expect("apply modifier");
            let disp = max_vertex_diff_mm(&modified.rectified_mesh, &tt.mesh);
            assert!(
                disp > 0.2,
                "modifier {mod_id} produced unexpectedly small displacement {disp}"
            );

            let mut reverted = decoded;
            assert!(reverted.remove_operation_by_id(&mod_id));
            let rev_json = reverted.to_json_pretty().expect("serialize reverted");
            let rev_decoded = OpRecipe::from_json(&rev_json).expect("deserialize reverted");
            let restored = apply_recipe(&tt.mesh, &rev_decoded).expect("apply reverted");

            let err_mm = max_vertex_diff_mm(&restored.rectified_mesh, &tt.mesh);
            assert!(
                err_mm < 1e-5,
                "non-destructive round-trip error {err_mm} mm >= 1e-5 mm for {mod_id}"
            );
        }

        // 2. Also verify AFO posture non-destructive round-trip on an AFO limb.
        let afo = generate_foot_ankle_mesh(12.0, 5.0, 240.0, 230.0, 44, 48, 9)
            .expect("AFO mesh should generate");
        let mut afo_rec = default_recipe_for_device("afo", &afo.landmark_coords);
        afo_rec.operations.clear();
        let afo_base = apply_recipe(&afo.mesh, &afo_rec).expect("AFO baseline");
        let mut afo_mod = afo_rec.clone();
        afo_mod
            .upsert_operation(serde_json::json!({
                "op": "afo_posture",
                "id": "mod_afo_posture",
                "dorsiflexion_deg": 12.0,
                "eversion_deg": 5.0,
                "heel_pitch_mm": 10.0
            }))
            .unwrap();
        let afo_deformed = apply_recipe(&afo.mesh, &afo_mod).expect("AFO posture apply");
        assert!(max_vertex_diff_mm(&afo_deformed.rectified_mesh, &afo_base.rectified_mesh) > 5.0);
        assert!(afo_mod.remove_operation_by_id("mod_afo_posture"));
        let afo_restored = apply_recipe(&afo.mesh, &afo_mod).expect("AFO revert apply");
        assert!(max_vertex_diff_mm(&afo_restored.rectified_mesh, &afo.mesh) < 1e-5);

        // 3. Verify equal-and-opposite M_0 modifier cancellation (for linear M_0 operators).
        let mut cancel_rec = base_recipe.clone();
        cancel_rec.operations = vec![
            serde_json::json!({"op": "global_compression", "id": "gc_fwd", "z_range_mm": [-220.0, 42.0], "percent": -4.0, "transition_mm": 20.0}),
            serde_json::json!({"op": "global_compression", "id": "gc_inv", "z_range_mm": [-220.0, 42.0], "percent": 4.0, "transition_mm": 20.0}),
            serde_json::json!({"op": "landmark_relief", "id": "pt_fwd", "landmark": "pt_bar", "offset_mm": -6.0, "radius_mm": 20.0}),
            serde_json::json!({"op": "landmark_relief", "id": "pt_inv", "landmark": "pt_bar", "offset_mm": 6.0, "radius_mm": 20.0}),
            serde_json::json!({"op": "sculpt_stroke", "id": "sc_fwd", "mode": "add", "points": [[pt_crest.x, pt_crest.y, pt_crest.z]], "offset_mm": 4.0, "radius_mm": 20.0, "falloff": "flat_pad"}),
            serde_json::json!({"op": "sculpt_stroke", "id": "sc_inv", "mode": "remove", "points": [[pt_crest.x, pt_crest.y, pt_crest.z]], "offset_mm": 4.0, "radius_mm": 20.0, "falloff": "flat_pad"}),
        ];
        let canceled = apply_recipe(&tt.mesh, &cancel_rec).expect("canceled recipe");
        let cancel_err_mm = max_vertex_diff_mm(&canceled.rectified_mesh, &tt.mesh);
        assert!(
            cancel_err_mm < 1e-5,
            "equal-and-opposite M_0 cancellation error {cancel_err_mm} mm >= 1e-5 mm"
        );
    }

    #[test]
    fn deterministic_generation_repair_and_diff() {
        let a = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 32, 48, 12345)
            .expect("seed 12345");
        let b = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 32, 48, 12345)
            .expect("seed 12345 repeat");
        let c = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 32, 48, 67890)
            .expect("seed 67890");
        assert_eq!(a.mesh, b.mesh);
        assert_ne!(a.mesh.vertices, c.mesh.vertices);

        let rec = default_recipe_for_device("tt", &a.landmark_coords);
        let r1 = apply_recipe(&a.mesh, &rec).unwrap();
        let r2 = apply_recipe(&a.mesh, &rec).unwrap();
        assert_eq!(r1.rectified_mesh, r2.rectified_mesh);

        // Repair: duplicate vertex + flipped face on a closed box.
        let mut cube = a.mesh.clone();
        cube.faces[0] = [cube.faces[0][0], cube.faces[0][2], cube.faces[0][1]];
        let (repaired, rep) = repair_scan_mesh(&cube, 1e-4, false, false, 0.06).unwrap();
        assert!(rep.flipped_faces > 0);
        assert!(repaired.is_watertight_manifold());

        // Recipe diffing.
        let mut modified = rec.clone();
        modified.liner_thickness_mm = 5.0;
        modified.remove_operation_by_id("pop");
        modified
            .upsert_operation(serde_json::json!({"op": "smooth", "id": "sm1", "iterations": 3}))
            .unwrap();
        let diff = diff_recipes(&rec, &modified);
        assert!(diff.contains_key("liner_thickness_mm"));
        assert!(diff.contains_key("operations"));
    }

    #[test]
    fn typed_op_errors_with_no_silent_fallbacks() {
        let empty = TriMesh::default();
        assert!(matches!(
            run_scan_qa(&empty, None, None),
            Err(OpError::InvalidGeometry(_))
        ));

        let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, false, 24, 32, 1)
            .expect("TT limb");
        assert!(matches!(
            repair::weld_and_clean(&tt.mesh, -0.5),
            Err(OpError::InvalidParameter { .. })
        ));
        assert!(matches!(
            scan_qa::measure_circumferences(&tt.mesh, 0.0, 0.0, 100.0),
            Err(OpError::InvalidParameter { .. })
        ));
        assert!(matches!(
            generate_transtibial_limb(-10.0, 54.0, 34.0, 35.0, false, false, 24, 32, 1),
            Err(OpError::InvalidParameter { .. })
        ));
        assert!(matches!(
            build_tt_socket_shell(&tt.mesh, 0.0, 2.5, 5.0, 5.0, None, None),
            Err(OpError::InvalidParameter { .. })
        ));

        let mut bad_rec = default_recipe_for_device("tt", &tt.landmark_coords);
        bad_rec.liner_thickness_mm = 25.0;
        assert!(matches!(
            apply_recipe(&tt.mesh, &bad_rec),
            Err(OpError::InvalidRecipe(_))
        ));

        let mut nan_op_rec = default_recipe_for_device("tt", &tt.landmark_coords);
        nan_op_rec.operations = vec![serde_json::json!({
            "op": "landmark_relief",
            "id": "bad_lm",
            "landmark": "nonexistent_landmark",
            "offset_mm": 4.0
        })];
        assert!(matches!(
            apply_recipe(&tt.mesh, &nan_op_rec),
            Err(OpError::InvalidRecipe(_))
        ));

        let mut bad_zrange_rec = default_recipe_for_device("tt", &tt.landmark_coords);
        bad_zrange_rec.operations = vec![serde_json::json!({
            "op": "zoned_compression",
            "id": "bad_z",
            "z_range_mm": ["bad", 10.0],
            "percent": -3.0
        })];
        assert!(matches!(
            apply_recipe(&tt.mesh, &bad_zrange_rec),
            Err(OpError::InvalidRecipe(_))
        ));

        let mut bad_smooth_rec = default_recipe_for_device("tt", &tt.landmark_coords);
        bad_smooth_rec.operations = vec![serde_json::json!({
            "op": "smooth",
            "id": "bad_sm",
            "iterations": 0
        })];
        assert!(matches!(
            apply_recipe(&tt.mesh, &bad_smooth_rec),
            Err(OpError::InvalidRecipe(_))
        ));
    }

    #[test]
    fn metrology_icp_recovers_rigid_motion_and_atrophy() {
        let base = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, true, false, 24, 32, 0)
            .unwrap()
            .mesh;
        let axis = Vec3::new(1.0, 0.2, 0.0);
        let origin = Vec3::default();
        let moved = base.transformed(|v| {
            let r = math3d::rodrigues_rotate(v, axis, 10.0_f64.to_radians(), origin);
            Vec3::new(r.x + 5.0, r.y - 3.0, r.z + 8.0)
        });
        let icp = compare_scans(&base, &moved, true).unwrap();
        assert!(icp.rmse_mm < 0.5, "ICP RMSE too high: {}", icp.rmse_mm);

        let shrunk = base.transformed(|v| Vec3::new(v.x * 0.96, v.y * 0.96, v.z));
        let atrophy = compare_scans(&base, &shrunk, true).unwrap();
        assert!(
            atrophy.volume_change_pct < -5.0,
            "expected < -5% atrophy, got {}",
            atrophy.volume_change_pct
        );
    }

    #[test]
    fn gait_bridge_parses_sample_mot_and_sizes_load() {
        let mot = include_str!("../../../examples/sample_gait.mot");
        let rep = analyze_gait_mot_str(mot, "left", 80.0).unwrap();
        assert_eq!(rep.affected_side, "left");
        assert_eq!(rep.sample_count, 9);
        assert!(rep.knee_flexion_asymmetry_pct > 25.0);
        assert!(rep.min_ankle_angle_affected_deg <= -14.0);
        assert!(rep.recommended_iso10328_force_n > 3000.0);
        assert!(!rep.recommendations.is_empty());

        assert!(matches!(
            analyze_gait_mot_str(mot, "center", 80.0),
            Err(OpError::InvalidParameter { .. })
        ));
    }

    #[test]
    fn corrupt_scan_triggers_scan_qa_failures() {
        let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, true, false, 24, 32, 0)
            .unwrap()
            .mesh;
        let bad = corrupt_scan(
            &tt,
            &ScanCorruptionConfig {
                scale_factor: 1.03,
                seam_step_mm: 3.0,
                double_wall: true,
                floaters: 2,
                tear_hole: true,
                seed: 42,
                ..Default::default()
            },
        )
        .unwrap();
        let (_, rep) = run_scan_qa(&bad, None, None).unwrap();
        assert_eq!(rep.status, "FAIL");
        assert!(rep.internal_tear_loops >= 1);
        assert!(rep.double_wall_vertices > 15);
    }
}
