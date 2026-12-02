//! Reproducible Rust benchmark runner for EXP-1 through EXP-5.
//!
//! Run:
//!   cargo run -p op-core --release --example run_experiments
//!   cargo run -p op-core --release --example run_experiments -- --exp EXP-1

use std::collections::BTreeMap;
use std::env;
use std::process::ExitCode;
use std::time::Instant;

use op_core::{math3d, OpError, OpResult, Vec3};
use op_mfg::{export_3mf_bytes, lint_device, try_generate_4axis_gcode_and_simulate};
use op_rectify::{
    apply_afo_posture, apply_recipe, build_afo_shell, build_tf_socket_shell,
    build_tt_socket_shell, compare_scans, corrupt_scan, default_recipe_for_device,
    export_carver_positive, generate_foot_ankle_mesh, generate_transtibial_limb,
    repair_scan_mesh, run_scan_qa, OpRecipe, ScanCorruptionConfig,
};
use serde_json::{json, Map, Value};

fn round_n(val: f64, decimals: i32) -> f64 {
    let f = 10_f64.powi(decimals);
    (val * f).round() / f
}

fn run_exp1() -> OpResult<(Value, bool)> {
    let t0 = Instant::now();
    let mut errors = Vec::new();
    let mut detected_corruptions = 0usize;

    for seed in 0..5_u64 {
        let case = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, true, false, 36, 48, seed)?;
        let (_, gt_rep) = run_scan_qa(
            &case.mesh,
            case.landmark_coords.get("mpt").copied(),
            case.landmark_coords.get("distal_end").copied(),
        )?;
        let mut gt = BTreeMap::new();
        for s in &gt_rep.slices {
            gt.insert(s.depth_from_anchor_mm.round() as i64, s.taut_circumference_mm);
        }

        let tilted = corrupt_scan(
            &case.mesh,
            &ScanCorruptionConfig {
                tilt_deg: 15.0,
                jitter_mm: 0.3,
                seed: 100 + seed,
                ..Default::default()
            },
        )?;
        let rad = 15.0_f64.to_radians();
        let axis = Vec3::new(1.0, 0.25, 0.0);
        let origin = Vec3::default();
        let mpt_r = math3d::rodrigues_rotate(case.landmark_coords["mpt"], axis, rad, origin);
        let dst_r = math3d::rodrigues_rotate(case.landmark_coords["distal_end"], axis, rad, origin);
        let (_, rep) = run_scan_qa(&tilted, Some(mpt_r), Some(dst_r))?;
        for s in &rep.slices {
            let d = s.depth_from_anchor_mm.round() as i64;
            if let Some(&gt_circ) = gt.get(&d) {
                errors.push((s.taut_circumference_mm - gt_circ).abs());
            }
        }

        let bad = corrupt_scan(
            &case.mesh,
            &ScanCorruptionConfig {
                scale_factor: 1.03,
                seam_step_mm: 3.0,
                double_wall: true,
                floaters: 2,
                tear_hole: true,
                seed: 42 + seed,
                ..Default::default()
            },
        )?;
        let (_, bad_rep) = run_scan_qa(&bad, None, None)?;
        if bad_rep.status == "FAIL"
            && bad_rep.internal_tear_loops >= 1
            && bad_rep.double_wall_vertices > 15
        {
            detected_corruptions += 1;
        }
    }

    // EXP-1B: 3D ICP alignment + limb volume atrophy tracking.
    let base_0 = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, true, false, 36, 48, 0)?.mesh;
    let moved_0 = base_0.transformed(|p| {
        let q = math3d::rodrigues_rotate(
            p,
            Vec3::new(1.0, 0.2, 0.0),
            10.0_f64.to_radians(),
            Vec3::default(),
        );
        Vec3::new(q.x + 5.0, q.y - 3.0, q.z + 8.0)
    });
    let icp_res = compare_scans(&base_0, &moved_0, true)?;
    let shrunk_0 = base_0.transformed(|p| Vec3::new(p.x * 0.96, p.y * 0.96, p.z));
    let atrophy_res = compare_scans(&base_0, &shrunk_0, true)?;

    let dt = t0.elapsed().as_secs_f64();
    let mean_err = errors.iter().sum::<f64>() / errors.len().max(1) as f64;
    let max_err = errors.iter().copied().fold(0.0_f64, f64::max);
    let passed = mean_err <= 1.5
        && detected_corruptions == 5
        && icp_res.rmse_mm < 0.5
        && atrophy_res.volume_change_pct < -5.0
        && dt < 25.0;

    Ok((
        json!({
            "mean_circumference_err_mm": round_n(mean_err, 3),
            "max_circumference_err_mm": round_n(max_err, 3),
            "corrupted_detection_rate": format!("{detected_corruptions}/5"),
            "exp1b_icp_rmse_mm": round_n(icp_res.rmse_mm, 3),
            "exp1b_atrophy_vol_change_pct": round_n(atrophy_res.volume_change_pct, 2),
            "elapsed_s": round_n(dt, 3),
            "pass": passed,
        }),
        passed,
    ))
}

fn build_exp2_recipe(case: &op_rectify::SyntheticLimbCase, global_pct: f64, dist_pct: f64) -> OpRecipe {
    let mut r = default_recipe_for_device("tt", &case.landmark_coords);
    r.device_type = "transtibial_socket".to_string();
    r.liner_thickness_mm = 3.0;
    r.landmarks.clear();
    let pt_xyz = case.landmark_coords["mpt"];
    let fib_xyz = case.landmark_coords["fibular_head"];
    r.landmarks
        .insert("pt_bar".to_string(), json!({"xyz": [pt_xyz.x, pt_xyz.y, pt_xyz.z]}));
    r.landmarks.insert(
        "fibular_head".to_string(),
        json!({"xyz": [fib_xyz.x, fib_xyz.y, fib_xyz.z]}),
    );
    r.operations = vec![
        json!({"op": "global_compression", "id": "glob", "z_range_mm": [-200.0, 50.0], "percent": global_pct, "transition_mm": 0.0}),
        json!({"op": "zoned_compression", "id": "dist", "z_range_mm": [-200.0, -100.0], "percent": dist_pct, "transition_mm": 20.0}),
        json!({"op": "landmark_relief", "id": "pt", "landmark": "pt_bar", "offset_mm": -6.0, "radius_mm": 20.0}),
        json!({"op": "landmark_relief", "id": "fib", "landmark": "fibular_head", "offset_mm": 4.0, "radius_mm": 24.0}),
    ];
    r
}

fn run_exp2() -> OpResult<(Value, bool)> {
    let t0 = Instant::now();
    let mut max_zoned_drift = 0.0_f64;
    let mut max_relief_drift = 0.0_f64;

    for seed in 0..5_u64 {
        let case = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, true, false, 36, 48, seed)?;
        let r_base = build_exp2_recipe(&case, -3.0, 0.0);
        let r_zoned = build_exp2_recipe(&case, -3.0, -4.0);
        let r_glob = build_exp2_recipe(&case, -1.0, 0.0);

        let o1 = apply_recipe(&case.mesh, &r_base)?;
        let o2 = apply_recipe(&case.mesh, &r_zoned)?;
        let o3 = apply_recipe(&case.mesh, &r_glob)?;

        for (i, v) in case.mesh.vertices.iter().enumerate() {
            if v.z > -70.0 {
                max_zoned_drift = max_zoned_drift.max(math3d::v_dist(
                    o1.rectified_mesh.vertices[i],
                    o2.rectified_mesh.vertices[i],
                ));
            }
        }

        let n0 = case.mesh.vertex_normals();
        for lm in ["pt_bar", "fibular_head"] {
            let idx = o1.resolved_landmarks[lm];
            let h1 = math3d::v_dot(
                math3d::v_sub(o1.rectified_mesh.vertices[idx], o1.base_compressed_mesh.vertices[idx]),
                n0[idx],
            );
            let h3 = math3d::v_dot(
                math3d::v_sub(o3.rectified_mesh.vertices[idx], o3.base_compressed_mesh.vertices[idx]),
                n0[idx],
            );
            max_relief_drift = max_relief_drift.max((h1 - h3).abs());
        }
    }

    let dt = t0.elapsed().as_secs_f64();
    let passed = max_zoned_drift < 0.2 && max_relief_drift < 0.2;
    Ok((
        json!({
            "max_zoned_drift_mm": round_n(max_zoned_drift, 5),
            "max_relief_height_drift_mm": round_n(max_relief_drift, 5),
            "elapsed_s": round_n(dt, 3),
            "pass": passed,
        }),
        passed,
    ))
}

fn run_exp2b_and_exp3() -> OpResult<(Value, bool)> {
    let t0 = Instant::now();
    let mut tt_watertight = 0usize;
    let mut afo_watertight = 0usize;
    let mut max_align_err_deg = 0.0_f64;

    let origin = Vec3::default();
    let expected_n = math3d::rodrigues_rotate(
        math3d::rodrigues_rotate(
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(1.0, 0.0, 0.0),
            5.0_f64.to_radians(),
            origin,
        ),
        Vec3::new(0.0, 1.0, 0.0),
        5.0_f64.to_radians(),
        origin,
    );

    for seed in 0..10_u64 {
        let case = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, true, false, 36, 48, seed)?;
        let res = build_tt_socket_shell(&case.mesh, 4.5, 2.5, 5.0, 5.0, None, None)?;
        if res.shell_mesh.is_watertight_manifold() && res.shell_mesh.signed_volume() > 0.0 {
            tt_watertight += 1;
        }
        let dot = math3d::v_dot(res.alignment_normal, expected_n).clamp(-1.0, 1.0);
        max_align_err_deg = max_align_err_deg.max(dot.acos().to_degrees());
    }

    for pf in [8.0, 10.0, 12.0, 14.0, 15.0] {
        let afo_case = generate_foot_ankle_mesh(pf, 5.0, 240.0, 225.0, 32, 32, 0)?;
        let neutral = apply_afo_posture(&afo_case.mesh, pf, 5.0, 10.0)?;
        let res = build_afo_shell(&neutral, 4.5, 2.5, 10.0)?;
        if res.shell_mesh.is_watertight_manifold() && res.shell_mesh.signed_volume() > 0.0 {
            afo_watertight += 1;
        }
    }

    let mut hardened_ok = 0usize;
    for seed in 0..3_u64 {
        let closed_raw =
            generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, false, 32, 48, seed)?.mesh;
        let torn = corrupt_scan(
            &closed_raw,
            &ScanCorruptionConfig {
                tear_hole: true,
                jitter_mm: 0.2,
                seed: 30 + seed,
                ..Default::default()
            },
        )?;
        let (repaired, _) = repair_scan_mesh(&torn, 1e-4, true, true, 0.06)?;
        let sh_tt = build_tt_socket_shell(&repaired, 4.5, 2.5, 5.0, 5.0, None, None)?;
        let sh_tf = build_tf_socket_shell(&repaired, 5.5, 3.0, 5.0, 8.0, None, None)?;
        if sh_tt.shell_mesh.is_watertight_manifold()
            && sh_tt.shell_mesh.signed_volume() > 0.0
            && sh_tf.shell_mesh.is_watertight_manifold()
            && sh_tf.shell_mesh.signed_volume() > 0.0
        {
            hardened_ok += 1;
        }
    }

    let dt = t0.elapsed().as_secs_f64();
    let passed =
        tt_watertight == 10 && afo_watertight == 5 && hardened_ok == 3 && max_align_err_deg <= 0.2;
    Ok((
        json!({
            "tt_watertight": format!("{tt_watertight}/10"),
            "afo_watertight": format!("{afo_watertight}/5"),
            "hardened_closed_torn_and_tf": format!("{hardened_ok}/3"),
            "max_alignment_err_deg": round_n(max_align_err_deg, 4),
            "elapsed_s": round_n(dt, 3),
            "pass": passed,
        }),
        passed,
    ))
}

fn run_exp4_and_exp5() -> OpResult<(Value, bool)> {
    let t0 = Instant::now();
    let case = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, true, false, 36, 48, 0)?;
    let shell_res = build_tt_socket_shell(&case.mesh, 4.5, 2.5, 5.0, 5.0, None, None)?;
    let prusa = export_3mf_bytes(
        &shell_res.shell_mesh,
        &shell_res.modifier_mesh,
        "prusaslicer",
        100,
        6,
    )?;
    let orca = export_3mf_bytes(
        &shell_res.shell_mesh,
        &shell_res.modifier_mesh,
        "orcaslicer",
        100,
        6,
    )?;
    let both_3mf = !prusa.is_empty() && !orca.is_empty();

    let lint_ok = lint_device(&shell_res.shell_mesh, 2.5, 8.0, None, Some(2.5)).passed;
    let sharp_trim = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(2.0, 2.0, 0.0),
    ];
    let lint_bad =
        !lint_device(&shell_res.shell_mesh, 2.5, 8.0, Some(&sharp_trim), Some(1.8)).passed;

    let mut carver_ok = 0usize;
    let mut gcode_rms_max = 0.0_f64;
    let mut gcode_gouges = 0usize;
    for seed in 0..5_u64 {
        let c = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, true, false, 36, 48, seed)?;
        let carv = export_carver_positive(&c.mesh, 12.0, 40.0, 12.7, 95.0, None, None)?;
        if carv.positive_mesh.is_watertight_manifold() && carv.positive_mesh.signed_volume() > 0.0
        {
            carver_ok += 1;
        }
        if seed < 2 {
            let cam_res =
                try_generate_4axis_gcode_and_simulate(&carv.positive_mesh, 4.0, 2.0, 60)?;
            gcode_rms_max = gcode_rms_max.max(cam_res.rms_error_mm);
            if cam_res.max_gouge_mm > 0.0 || cam_res.mandrel_collisions > 0 {
                gcode_gouges += 1;
            }
        }
    }

    let dt = t0.elapsed().as_secs_f64();
    let passed = both_3mf
        && lint_ok
        && lint_bad
        && carver_ok == 5
        && gcode_rms_max <= 0.5
        && gcode_gouges == 0;
    Ok((
        json!({
            "3mf_dual_schema": both_3mf,
            "linter_discriminates": lint_ok && lint_bad,
            "carver_watertight": format!("{carver_ok}/5"),
            "exp5b_4axis_gcode_max_rms_mm": round_n(gcode_rms_max, 4),
            "exp5b_gouges_or_collisions": gcode_gouges,
            "elapsed_s": round_n(dt, 3),
            "pass": passed,
        }),
        passed,
    ))
}

fn run_main() -> OpResult<bool> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut exp = "all".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: cargo run -p op-core --release --example run_experiments -- [--exp all|EXP-1|EXP-2|EXP-2B_and_EXP-3|EXP-4_and_EXP-5]"
                );
                return Ok(true);
            }
            "--exp" => {
                if i + 1 >= args.len() {
                    return Err(OpError::invalid_parameter("--exp", "missing value after --exp"));
                }
                i += 1;
                exp = args[i].clone();
            }
            other => {
                return Err(OpError::invalid_parameter(
                    "args",
                    format!("unknown argument '{other}'"),
                ));
            }
        }
        i += 1;
    }

    let selected: &[&str] = match exp.as_str() {
        "all" => &["EXP-1", "EXP-2", "EXP-2B_and_EXP-3", "EXP-4_and_EXP-5"],
        "EXP-1" => &["EXP-1"],
        "EXP-2" => &["EXP-2"],
        "EXP-2B_and_EXP-3" => &["EXP-2B_and_EXP-3"],
        "EXP-4_and_EXP-5" => &["EXP-4_and_EXP-5"],
        other => {
            return Err(OpError::invalid_parameter(
                "--exp",
                format!("unknown experiment '{other}'"),
            ));
        }
    };

    let mut summary = Map::new();
    let mut all_passed = true;
    for &name in selected {
        let (val, pass) = match name {
            "EXP-1" => run_exp1()?,
            "EXP-2" => run_exp2()?,
            "EXP-2B_and_EXP-3" => run_exp2b_and_exp3()?,
            "EXP-4_and_EXP-5" => run_exp4_and_exp5()?,
            _ => unreachable!(),
        };
        all_passed &= pass;
        summary.insert(name.to_string(), val);
    }

    println!(
        "{}",
        serde_json::to_string_pretty(&Value::Object(summary))
            .map_err(|e| OpError::Serialization(e.to_string()))?
    );
    Ok(all_passed)
}

fn main() -> ExitCode {
    match run_main() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
