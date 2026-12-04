//! Subcommand handlers (`demo`, `qa`, `build`, `lint`, `diff`, `cam`, `compare`, `gait`, `hygiene`, `shims`, `splint`) for `op-cli`.

use std::fs;
use std::path::PathBuf;

use op_core::{OpError, OpResult};
use op_lattice::hygiene_skin::HygieneSkinMode;
use op_lattice::TopologyKind;
use op_mfg::{lint_device, try_generate_4axis_gcode_and_simulate, LinerMaterialProfile};
use op_orthotics::{ForearmSide, SplintMaterial, SplintPattern, DEFAULT_SPLINT_NATIVE_VOXEL_MM};
use op_rectify::{
    analyze_gait_mot, compare_scans_longitudinal, default_recipe_for_device, diff_recipes,
    generate_foot_ankle_mesh, generate_transfemoral_limb, generate_transtibial_limb,
    mesh_sha256_hex, run_scan_qa, AtrophyDiffConfig, OpRecipe,
};
use serde_json::{json, Value};

use crate::io::{
    io_err, next_flag_value, parse_target, read_stl_file, write_stl_file, write_text_file,
    CliOutput,
};
use crate::pipeline::{
    apply_bar_calibration, build_device_from_mesh, format_circumference_deltas_csv,
    load_compare_landmarks_json, parse_f64_flag, parse_pair_f64, parse_positive_f64_flag,
    parse_u64_flag, parse_vec3_flag, run_hygiene_pipeline, run_shims_pipeline, run_splint_pipeline,
    HygienePipelineConfig, ShimsPipelineConfig, SplintPipelineConfig,
};

pub(crate) fn cmd_demo(args: &[String]) -> OpResult<Option<CliOutput>> {
    let mut out_dir: Option<PathBuf> = None;
    let mut device = "tt".to_string();
    let mut target = "orcaslicer".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: op-cli demo --out-dir DIR [--device tt|tf|afo] [--target orcaslicer|prusaslicer]"
                );
                return Ok(None);
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(next_flag_value(args, &mut i, "--out-dir")?))
            }
            "--device" => device = next_flag_value(args, &mut i, "--device")?.to_string(),
            "--target" => target = next_flag_value(args, &mut i, "--target")?.to_string(),
            other => {
                return Err(OpError::invalid_parameter(
                    "args",
                    format!("unknown option '{other}' for 'demo'"),
                ));
            }
        }
        i += 1;
    }

    let out_dir = out_dir
        .ok_or_else(|| OpError::invalid_parameter("--out-dir", "'demo' requires --out-dir DIR"))?;
    if !matches!(device.as_str(), "tt" | "tf" | "afo") {
        return Err(OpError::invalid_parameter(
            "--device",
            format!("device must be 'tt', 'tf', or 'afo' (got '{device}')"),
        ));
    }

    fs::create_dir_all(&out_dir).map_err(|e| {
        io_err(
            e,
            format!("failed to create output directory '{}'", out_dir.display()),
        )
    })?;

    let case = match device.as_str() {
        "afo" => generate_foot_ankle_mesh(12.0, 5.0, 240.0, 225.0, 32, 32, 0)?,
        "tf" => generate_transfemoral_limb(240.0, 74.0, 48.0, false, 32, 48, 0)?,
        _ => generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, false, 32, 48, 0)?,
    };

    let scan_path = out_dir.join("sample_scan.stl");
    write_stl_file(&scan_path, &case.mesh, "op-cli synthetic scan")?;

    let mut recipe = default_recipe_for_device(&device, &case.landmark_coords);
    recipe.scan_sha256 = mesh_sha256_hex(&case.mesh);
    let recipe_path = out_dir.join("sample.oprecipe.json");
    write_text_file(&recipe_path, &(recipe.to_json_pretty()? + "\n"))?;

    let skip_realign = device == "afo";
    let (mut summary, passed) =
        build_device_from_mesh(&case.mesh, recipe, &out_dir, &target, skip_realign)?;
    summary["device"] = Value::String(device);
    summary["sample_scan"] = Value::String(scan_path.display().to_string());
    summary["sample_recipe"] = Value::String(recipe_path.display().to_string());

    Ok(Some(CliOutput {
        json: summary,
        passed,
    }))
}

pub(crate) fn cmd_qa(args: &[String]) -> OpResult<Option<CliOutput>> {
    let mut scan: Option<PathBuf> = None;
    let mut out_stl: Option<PathBuf> = None;
    let mut measured_bar_mm: Option<f64> = None;
    let mut expected_bar_mm = 100.0_f64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: op-cli qa <SCAN.stl> [--out-stl PATH] [--measured-bar-mm FLOAT] [--expected-bar-mm FLOAT]"
                );
                return Ok(None);
            }
            "--out-stl" => {
                out_stl = Some(PathBuf::from(next_flag_value(args, &mut i, "--out-stl")?))
            }
            "--measured-bar-mm" => {
                let raw = next_flag_value(args, &mut i, "--measured-bar-mm")?;
                measured_bar_mm = Some(raw.parse::<f64>().map_err(|_| {
                    OpError::invalid_parameter("--measured-bar-mm", "expected numeric value")
                })?);
            }
            "--expected-bar-mm" => {
                let raw = next_flag_value(args, &mut i, "--expected-bar-mm")?;
                expected_bar_mm = raw.parse::<f64>().map_err(|_| {
                    OpError::invalid_parameter("--expected-bar-mm", "expected numeric value")
                })?;
            }
            val if !val.starts_with('-') && scan.is_none() => scan = Some(PathBuf::from(val)),
            other => {
                return Err(OpError::invalid_parameter(
                    "args",
                    format!("unexpected argument '{other}' for 'qa'"),
                ));
            }
        }
        i += 1;
    }

    let scan = scan.ok_or_else(|| OpError::invalid_parameter("scan", "missing <SCAN.stl>"))?;
    let raw = read_stl_file(&scan)?;
    let (clean, report) = run_scan_qa(&raw, None, None)?;
    let report = apply_bar_calibration(report, measured_bar_mm, expected_bar_mm)?;
    if let Some(out) = out_stl {
        write_stl_file(&out, &clean, "op-cli aligned scan")?;
    }
    let passed = report.status != "FAIL";
    let json = serde_json::to_value(&report).map_err(|e| OpError::Serialization(e.to_string()))?;
    Ok(Some(CliOutput { json, passed }))
}

pub(crate) fn cmd_build(args: &[String]) -> OpResult<Option<CliOutput>> {
    let mut scan: Option<PathBuf> = None;
    let mut recipe_path: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut target = "orcaslicer".to_string();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: op-cli build <SCAN.stl> <RECIPE.oprecipe.json> --out-dir DIR [--target orcaslicer|prusaslicer]"
                );
                return Ok(None);
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(next_flag_value(args, &mut i, "--out-dir")?))
            }
            "--target" => target = next_flag_value(args, &mut i, "--target")?.to_string(),
            val if !val.starts_with('-') => {
                if scan.is_none() {
                    scan = Some(PathBuf::from(val));
                } else if recipe_path.is_none() {
                    recipe_path = Some(PathBuf::from(val));
                } else {
                    return Err(OpError::invalid_parameter(
                        "args",
                        format!("unexpected positional argument '{val}' for 'build'"),
                    ));
                }
            }
            other => {
                return Err(OpError::invalid_parameter(
                    "args",
                    format!("unknown option '{other}' for 'build'"),
                ));
            }
        }
        i += 1;
    }

    let scan = scan.ok_or_else(|| OpError::invalid_parameter("scan", "missing <SCAN.stl>"))?;
    let recipe_path = recipe_path
        .ok_or_else(|| OpError::invalid_parameter("recipe", "missing <RECIPE.oprecipe.json>"))?;
    let out_dir = out_dir
        .ok_or_else(|| OpError::invalid_parameter("--out-dir", "'build' requires --out-dir DIR"))?;

    let raw = read_stl_file(&scan)?;
    let recipe_str = fs::read_to_string(&recipe_path).map_err(|e| {
        io_err(
            e,
            format!("failed to read recipe '{}'", recipe_path.display()),
        )
    })?;
    let recipe = OpRecipe::from_json(&recipe_str)?;
    let skip_realign = recipe.device_type == "afo";
    let (json, passed) = build_device_from_mesh(&raw, recipe, &out_dir, &target, skip_realign)?;
    Ok(Some(CliOutput { json, passed }))
}

pub(crate) fn cmd_lint(args: &[String]) -> OpResult<Option<CliOutput>> {
    let mut shell_stl: Option<PathBuf> = None;
    let mut min_wall_mm = 2.5_f64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("USAGE: op-cli lint <SHELL.stl> [--min-wall-mm FLOAT]");
                return Ok(None);
            }
            "--min-wall-mm" => {
                let raw = next_flag_value(args, &mut i, "--min-wall-mm")?;
                min_wall_mm = raw.parse::<f64>().map_err(|_| {
                    OpError::invalid_parameter("--min-wall-mm", "expected numeric value")
                })?;
            }
            val if !val.starts_with('-') && shell_stl.is_none() => {
                shell_stl = Some(PathBuf::from(val));
            }
            other => {
                return Err(OpError::invalid_parameter(
                    "args",
                    format!("unexpected argument '{other}' for 'lint'"),
                ));
            }
        }
        i += 1;
    }

    let shell_stl =
        shell_stl.ok_or_else(|| OpError::invalid_parameter("shell_stl", "missing <SHELL.stl>"))?;
    if !min_wall_mm.is_finite() || min_wall_mm <= 0.0 {
        return Err(OpError::invalid_parameter(
            "--min-wall-mm",
            "minimum wall thickness must be finite and > 0 mm",
        ));
    }

    let mesh = read_stl_file(&shell_stl)?;
    let rep = lint_device(&mesh, min_wall_mm, 8.0, None, None);
    let passed = rep.passed;
    let json = serde_json::to_value(&rep).map_err(|e| OpError::Serialization(e.to_string()))?;
    Ok(Some(CliOutput { json, passed }))
}

pub(crate) fn cmd_diff(args: &[String]) -> OpResult<Option<CliOutput>> {
    let mut v1: Option<PathBuf> = None;
    let mut v2: Option<PathBuf> = None;
    for arg in args {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("USAGE: op-cli diff <RECIPE_V1.json> <RECIPE_V2.json>");
                return Ok(None);
            }
            val if !val.starts_with('-') => {
                if v1.is_none() {
                    v1 = Some(PathBuf::from(val));
                } else if v2.is_none() {
                    v2 = Some(PathBuf::from(val));
                } else {
                    return Err(OpError::invalid_parameter(
                        "args",
                        format!("unexpected argument '{val}' for 'diff'"),
                    ));
                }
            }
            other => {
                return Err(OpError::invalid_parameter(
                    "args",
                    format!("unknown option '{other}' for 'diff'"),
                ));
            }
        }
    }

    let v1 = v1.ok_or_else(|| OpError::invalid_parameter("recipe_v1", "missing first recipe"))?;
    let v2 = v2.ok_or_else(|| OpError::invalid_parameter("recipe_v2", "missing second recipe"))?;
    let r1 = OpRecipe::from_json(
        &fs::read_to_string(&v1)
            .map_err(|e| io_err(e, format!("failed to read '{}'", v1.display())))?,
    )?;
    let r2 = OpRecipe::from_json(
        &fs::read_to_string(&v2)
            .map_err(|e| io_err(e, format!("failed to read '{}'", v2.display())))?,
    )?;
    let diff = diff_recipes(&r1, &r2);
    Ok(Some(CliOutput {
        json: Value::Object(diff),
        passed: true,
    }))
}

pub(crate) fn cmd_cam(args: &[String]) -> OpResult<Option<CliOutput>> {
    let mut positive_stl: Option<PathBuf> = None;
    let mut out_gcode: Option<PathBuf> = None;
    let mut ball_radius_mm = 4.0_f64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: op-cli cam <POSITIVE.stl> --out-gcode PATH [--ball-radius-mm FLOAT]"
                );
                return Ok(None);
            }
            "--out-gcode" => {
                out_gcode = Some(PathBuf::from(next_flag_value(args, &mut i, "--out-gcode")?));
            }
            "--ball-radius-mm" => {
                let raw = next_flag_value(args, &mut i, "--ball-radius-mm")?;
                ball_radius_mm = raw.parse::<f64>().map_err(|_| {
                    OpError::invalid_parameter("--ball-radius-mm", "expected numeric value")
                })?;
            }
            val if !val.starts_with('-') && positive_stl.is_none() => {
                positive_stl = Some(PathBuf::from(val));
            }
            other => {
                return Err(OpError::invalid_parameter(
                    "args",
                    format!("unexpected argument '{other}' for 'cam'"),
                ));
            }
        }
        i += 1;
    }

    let positive_stl = positive_stl
        .ok_or_else(|| OpError::invalid_parameter("positive_stl", "missing <POSITIVE.stl>"))?;
    let out_gcode = out_gcode.ok_or_else(|| {
        OpError::invalid_parameter("--out-gcode", "'cam' requires --out-gcode PATH")
    })?;

    let pos = read_stl_file(&positive_stl)?;
    let cam = try_generate_4axis_gcode_and_simulate(&pos, ball_radius_mm, 2.0, 60)?;
    write_text_file(&out_gcode, &cam.gcode)?;

    let passed = cam.max_gouge_mm == 0.0 && cam.mandrel_collisions == 0;
    let json = json!({
        "gcode_path": out_gcode.display().to_string(),
        "line_count": cam.line_count,
        "rms_error_mm": (cam.rms_error_mm * 10_000.0).round() / 10_000.0,
        "max_gouge_mm": (cam.max_gouge_mm * 10_000.0).round() / 10_000.0,
        "mandrel_collisions": cam.mandrel_collisions,
        "warnings": cam.warnings,
    });
    Ok(Some(CliOutput { json, passed }))
}

pub(crate) fn cmd_compare(args: &[String]) -> OpResult<Option<CliOutput>> {
    let mut baseline: Option<PathBuf> = None;
    let mut followup: Option<PathBuf> = None;
    let mut out_stl: Option<PathBuf> = None;
    let mut landmarks_json: Option<PathBuf> = None;
    let mut out_csv: Option<PathBuf> = None;
    let mut slice_interval_mm = 10.0_f64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: op-cli compare <BASELINE.stl> <FOLLOWUP.stl> [--out-stl PATH] [--landmarks-json PATH] [--out-csv PATH] [--slice-interval-mm FLOAT]"
                );
                return Ok(None);
            }
            "--out-stl" => {
                out_stl = Some(PathBuf::from(next_flag_value(args, &mut i, "--out-stl")?))
            }
            "--landmarks-json" => {
                landmarks_json = Some(PathBuf::from(next_flag_value(
                    args,
                    &mut i,
                    "--landmarks-json",
                )?));
            }
            "--out-csv" => {
                out_csv = Some(PathBuf::from(next_flag_value(args, &mut i, "--out-csv")?))
            }
            "--slice-interval-mm" => {
                let raw = next_flag_value(args, &mut i, "--slice-interval-mm")?;
                slice_interval_mm = parse_positive_f64_flag(raw, "--slice-interval-mm")?;
            }
            val if !val.starts_with('-') => {
                if baseline.is_none() {
                    baseline = Some(PathBuf::from(val));
                } else if followup.is_none() {
                    followup = Some(PathBuf::from(val));
                } else {
                    return Err(OpError::invalid_parameter(
                        "args",
                        format!("unexpected argument '{val}' for 'compare'"),
                    ));
                }
            }
            other => {
                return Err(OpError::invalid_parameter(
                    "args",
                    format!("unknown option '{other}' for 'compare'"),
                ));
            }
        }
        i += 1;
    }

    let baseline = baseline
        .ok_or_else(|| OpError::invalid_parameter("baseline_stl", "missing <BASELINE.stl>"))?;
    let followup = followup
        .ok_or_else(|| OpError::invalid_parameter("followup_stl", "missing <FOLLOWUP.stl>"))?;

    let m_base = read_stl_file(&baseline)?;
    let m_fol = read_stl_file(&followup)?;
    if m_base.faces.len() < 4 || m_fol.faces.len() < 4 {
        return Err(OpError::InvalidGeometry(
            "scan mesh must contain at least 4 triangles to define a 3D surface".to_string(),
        ));
    }

    let mut cfg = AtrophyDiffConfig {
        slice_interval_mm,
        ..AtrophyDiffConfig::default()
    };
    if let Some(lm_path) = landmarks_json {
        let lm = load_compare_landmarks_json(&lm_path)?;
        cfg = cfg.with_landmarks(lm.baseline, lm.followup);
        if let Some(bony) = lm.bony_landmarks {
            cfg.bony_landmarks = bony;
        }
        if let Some(w) = lm.bony_weight {
            cfg.bony_weight = w;
        }
        if let Some(w) = lm.soft_tissue_weight {
            cfg.soft_tissue_weight = w;
        }
        if let Some(r) = lm.bony_landmark_radius_mm {
            cfg.bony_landmark_radius_mm = r;
        }
    }

    let res = compare_scans_longitudinal(&m_base, &m_fol, &cfg)?;
    if let Some(out) = out_stl {
        write_stl_file(&out, &res.aligned_followup, "op-cli ICP aligned scan")?;
    }

    let csv_text = format_circumference_deltas_csv(&res.circumference_deltas);
    if let Some(ref csv_path) = out_csv {
        write_text_file(csv_path, &csv_text)?;
    }

    let json = json!({
        "rmse_mm": (res.rmse_mm * 1000.0).round() / 1000.0,
        "icp_convergence_rmse_mm": (res.icp_convergence_rmse_mm * 1000.0).round() / 1000.0,
        "mean_signed_dev_mm": (res.mean_signed_dev_mm * 1000.0).round() / 1000.0,
        "max_abs_dev_mm": (res.max_abs_dev_mm * 1000.0).round() / 1000.0,
        "common_z_range_mm": res.common_z_range_mm,
        "baseline_volume_ml": (res.baseline_volume_ml * 10.0).round() / 10.0,
        "followup_volume_ml": (res.followup_volume_ml * 10.0).round() / 10.0,
        "delta_volume_ml": (res.delta_volume_ml * 10.0).round() / 10.0,
        "volume_change_pct": (res.volume_change_pct * 100.0).round() / 100.0,
        "icp_iterations": res.icp_iterations,
        "used_landmark_init": res.used_landmark_init,
        "slice_interval_mm": slice_interval_mm,
        "circumference_deltas": res.circumference_deltas,
        "circumference_deltas_csv": csv_text,
        "out_csv": out_csv.as_ref().map(|p| p.display().to_string()),
    });
    Ok(Some(CliOutput { json, passed: true }))
}

pub(crate) fn cmd_gait(args: &[String]) -> OpResult<Option<CliOutput>> {
    let mut mot_file: Option<PathBuf> = None;
    let mut side = "left".to_string();
    let mut body_mass_kg = 80.0_f64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: op-cli gait <FILE.mot> [--side left|right] [--body-mass-kg FLOAT]"
                );
                return Ok(None);
            }
            "--side" => side = next_flag_value(args, &mut i, "--side")?.to_string(),
            "--body-mass-kg" => {
                let raw = next_flag_value(args, &mut i, "--body-mass-kg")?;
                body_mass_kg = raw.parse::<f64>().map_err(|_| {
                    OpError::invalid_parameter("--body-mass-kg", "expected numeric value")
                })?;
            }
            val if !val.starts_with('-') && mot_file.is_none() => {
                mot_file = Some(PathBuf::from(val));
            }
            other => {
                return Err(OpError::invalid_parameter(
                    "args",
                    format!("unexpected argument '{other}' for 'gait'"),
                ));
            }
        }
        i += 1;
    }

    let mot_file =
        mot_file.ok_or_else(|| OpError::invalid_parameter("mot_file", "missing <FILE.mot>"))?;
    let rep = analyze_gait_mot(&mot_file, &side, body_mass_kg)?;
    let json = serde_json::to_value(&rep).map_err(|e| OpError::Serialization(e.to_string()))?;
    Ok(Some(CliOutput { json, passed: true }))
}

pub(crate) fn cmd_hygiene(args: &[String]) -> OpResult<Option<CliOutput>> {
    let mut scan_stl: Option<PathBuf> = None;
    let mut recipe_path: Option<PathBuf> = None;
    let mut cfg = HygienePipelineConfig {
        mode: HygieneSkinMode::MembraneWithDrainage,
        topology: TopologyKind::Gyroid,
        density: 0.30,
        liner_thickness_mm: None,
        voxel_mm: 0.5,
        min_pore_mm: 2.0,
        no_ports: false,
        no_flush_flutes: false,
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: op-cli hygiene <SCAN.stl> [<RECIPE.oprecipe.json>] [--recipe PATH] [--mode membrane|open_channel] [--topology gyroid|offset_diamond|re_entrant_auxetic] [--density FLOAT] [--liner-thickness-mm FLOAT] [--voxel-mm FLOAT] [--min-pore-mm FLOAT] [--no-ports] [--no-flush-flutes]"
                );
                return Ok(None);
            }
            "--recipe" => {
                recipe_path = Some(PathBuf::from(next_flag_value(args, &mut i, "--recipe")?));
            }
            "--mode" => {
                let raw = next_flag_value(args, &mut i, "--mode")?;
                cfg.mode = match raw {
                    "membrane" | "membrane_with_drainage" => HygieneSkinMode::MembraneWithDrainage,
                    "open_channel" | "open-channel" => HygieneSkinMode::OpenChannel,
                    other => {
                        return Err(OpError::invalid_parameter(
                            "--mode",
                            format!("expected 'membrane' or 'open_channel' (got '{other}')"),
                        ));
                    }
                };
            }
            "--topology" => {
                let raw = next_flag_value(args, &mut i, "--topology")?;
                cfg.topology = match raw {
                    "gyroid" => TopologyKind::Gyroid,
                    "offset_diamond" | "offset-diamond" => TopologyKind::OffsetDiamond,
                    "re_entrant_auxetic" | "re-entrant-auxetic" | "auxetic" => {
                        TopologyKind::ReEntrantAuxetic
                    }
                    other => {
                        return Err(OpError::invalid_parameter(
                            "--topology",
                            format!(
                                "expected 'gyroid', 'offset_diamond', or 're_entrant_auxetic' (got '{other}')"
                            ),
                        ));
                    }
                };
            }
            "--density" => {
                let raw = next_flag_value(args, &mut i, "--density")?;
                cfg.density = parse_positive_f64_flag(raw, "--density")?;
            }
            "--liner-thickness-mm" => {
                let raw = next_flag_value(args, &mut i, "--liner-thickness-mm")?;
                cfg.liner_thickness_mm =
                    Some(parse_positive_f64_flag(raw, "--liner-thickness-mm")?);
            }
            "--voxel-mm" => {
                let raw = next_flag_value(args, &mut i, "--voxel-mm")?;
                cfg.voxel_mm = parse_positive_f64_flag(raw, "--voxel-mm")?;
            }
            "--min-pore-mm" => {
                let raw = next_flag_value(args, &mut i, "--min-pore-mm")?;
                cfg.min_pore_mm = parse_f64_flag(raw, "--min-pore-mm")?;
            }
            "--no-ports" => cfg.no_ports = true,
            "--no-flush-flutes" => cfg.no_flush_flutes = true,
            val if !val.starts_with('-') => {
                if scan_stl.is_none() {
                    scan_stl = Some(PathBuf::from(val));
                } else if recipe_path.is_none() {
                    recipe_path = Some(PathBuf::from(val));
                } else {
                    return Err(OpError::invalid_parameter(
                        "args",
                        format!("unexpected positional argument '{val}' for 'hygiene'"),
                    ));
                }
            }
            other => {
                return Err(OpError::invalid_parameter(
                    "args",
                    format!("unknown option '{other}' for 'hygiene'"),
                ));
            }
        }
        i += 1;
    }

    let scan_stl =
        scan_stl.ok_or_else(|| OpError::invalid_parameter("scan_stl", "missing <SCAN.stl>"))?;
    let scan_mesh = read_stl_file(&scan_stl)?;
    let recipe = match recipe_path {
        Some(p) => {
            let txt = fs::read_to_string(&p)
                .map_err(|e| io_err(e, format!("failed to read recipe '{}'", p.display())))?;
            Some(OpRecipe::from_json(&txt)?)
        }
        None => None,
    };

    let json = run_hygiene_pipeline(&scan_mesh, recipe, &cfg)?;
    Ok(Some(CliOutput { json, passed: true }))
}

pub(crate) fn cmd_shims(args: &[String]) -> OpResult<Option<CliOutput>> {
    let mut scan_stl: Option<PathBuf> = None;
    let mut out_3mf: Option<PathBuf> = None;
    let mut cfg = ShimsPipelineConfig {
        patch_center: None,
        patch_radius_mm: 17.5,
        patch_z_bounds: None,
        target: parse_target("orcaslicer")?,
        material: LinerMaterialProfile::Tpu95A,
        nozzle_mm: 0.4,
        layer_height_mm: 0.2,
        plate_mm: [220.0, 220.0],
        gap_mm: 6.0,
        liner_thickness_mm: 6.0,
        voxel_mm: None,
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: op-cli shims <SCAN.stl> --out-3mf PATH [--patch-center X,Y,Z] [--patch-radius-mm FLOAT] [--z-bounds Z_MIN,Z_MAX] [--target orcaslicer|prusaslicer] [--material tpu95a|tpu85a] [--nozzle-mm FLOAT] [--layer-height-mm FLOAT] [--plate-mm W,D] [--gap-mm FLOAT] [--liner-thickness-mm FLOAT] [--voxel-mm FLOAT]"
                );
                return Ok(None);
            }
            "--out-3mf" => {
                out_3mf = Some(PathBuf::from(next_flag_value(args, &mut i, "--out-3mf")?))
            }
            "--patch-center" => {
                let raw = next_flag_value(args, &mut i, "--patch-center")?;
                cfg.patch_center = Some(parse_vec3_flag(raw, "--patch-center")?);
            }
            "--patch-radius-mm" => {
                let raw = next_flag_value(args, &mut i, "--patch-radius-mm")?;
                cfg.patch_radius_mm = parse_positive_f64_flag(raw, "--patch-radius-mm")?;
            }
            "--z-bounds" => {
                let raw = next_flag_value(args, &mut i, "--z-bounds")?;
                cfg.patch_z_bounds = Some(parse_pair_f64(raw, "--z-bounds")?);
            }
            "--target" => {
                let raw = next_flag_value(args, &mut i, "--target")?;
                cfg.target = parse_target(raw)?;
            }
            "--material" => {
                let raw = next_flag_value(args, &mut i, "--material")?;
                cfg.material = match raw {
                    "tpu95a" | "tpu_95a" | "TPU95A" => LinerMaterialProfile::Tpu95A,
                    "tpu85a" | "tpu_85a" | "TPU85A" => LinerMaterialProfile::Tpu85A,
                    other => {
                        return Err(OpError::invalid_parameter(
                            "--material",
                            format!("expected 'tpu95a' or 'tpu85a' (got '{other}')"),
                        ));
                    }
                };
            }
            "--nozzle-mm" => {
                let raw = next_flag_value(args, &mut i, "--nozzle-mm")?;
                cfg.nozzle_mm = parse_positive_f64_flag(raw, "--nozzle-mm")?;
            }
            "--layer-height-mm" => {
                let raw = next_flag_value(args, &mut i, "--layer-height-mm")?;
                cfg.layer_height_mm = parse_positive_f64_flag(raw, "--layer-height-mm")?;
            }
            "--plate-mm" => {
                let raw = next_flag_value(args, &mut i, "--plate-mm")?;
                cfg.plate_mm = parse_pair_f64(raw, "--plate-mm")?;
            }
            "--gap-mm" => {
                let raw = next_flag_value(args, &mut i, "--gap-mm")?;
                cfg.gap_mm = parse_positive_f64_flag(raw, "--gap-mm")?;
            }
            "--liner-thickness-mm" => {
                let raw = next_flag_value(args, &mut i, "--liner-thickness-mm")?;
                cfg.liner_thickness_mm = parse_positive_f64_flag(raw, "--liner-thickness-mm")?;
            }
            "--voxel-mm" => {
                let raw = next_flag_value(args, &mut i, "--voxel-mm")?;
                cfg.voxel_mm = Some(parse_positive_f64_flag(raw, "--voxel-mm")?);
            }
            val if !val.starts_with('-') && scan_stl.is_none() => {
                scan_stl = Some(PathBuf::from(val));
            }
            other => {
                return Err(OpError::invalid_parameter(
                    "args",
                    format!("unexpected argument '{other}' for 'shims'"),
                ));
            }
        }
        i += 1;
    }

    let scan_stl =
        scan_stl.ok_or_else(|| OpError::invalid_parameter("scan_stl", "missing <SCAN.stl>"))?;
    let out_3mf = out_3mf.ok_or_else(|| {
        OpError::invalid_parameter("--out-3mf", "'shims' requires --out-3mf PATH")
    })?;

    let scan_mesh = read_stl_file(&scan_stl)?;
    let json = run_shims_pipeline(&scan_mesh, &cfg, &out_3mf)?;
    Ok(Some(CliOutput { json, passed: true }))
}

pub(crate) fn cmd_splint(args: &[String]) -> OpResult<Option<CliOutput>> {
    let mut out_3mf: Option<PathBuf> = None;
    let mut cfg = SplintPipelineConfig {
        scan_stl: None,
        landmarks_json: None,
        out_stl: None,
        out_dfm_json: None,
        side: ForearmSide::Left,
        material: SplintMaterial::Petg,
        pattern: SplintPattern::DiamondVoronoi,
        target: parse_target("orcaslicer")?,
        voxel_mm: DEFAULT_SPLINT_NATIVE_VOXEL_MM,
        run_dfm: true,
        seed: 42,
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: op-cli splint [<FOREARM.stl>] --out-3mf PATH [--landmarks-json PATH] [--out-stl PATH] [--out-dfm-json PATH] [--side left|right] [--material petg|tpu95a] [--pattern gyroid|voronoi] [--target orcaslicer|prusaslicer] [--voxel-mm FLOAT] [--no-dfm] [--seed U64]"
                );
                return Ok(None);
            }
            "--out-3mf" => {
                out_3mf = Some(PathBuf::from(next_flag_value(args, &mut i, "--out-3mf")?))
            }
            "--landmarks-json" => {
                cfg.landmarks_json = Some(PathBuf::from(next_flag_value(
                    args,
                    &mut i,
                    "--landmarks-json",
                )?));
            }
            "--out-stl" => {
                cfg.out_stl = Some(PathBuf::from(next_flag_value(args, &mut i, "--out-stl")?));
            }
            "--out-dfm-json" => {
                cfg.out_dfm_json = Some(PathBuf::from(next_flag_value(
                    args,
                    &mut i,
                    "--out-dfm-json",
                )?));
            }
            "--side" => {
                let raw = next_flag_value(args, &mut i, "--side")?;
                cfg.side = match raw {
                    "left" => ForearmSide::Left,
                    "right" => ForearmSide::Right,
                    other => {
                        return Err(OpError::invalid_parameter(
                            "--side",
                            format!("expected 'left' or 'right' (got '{other}')"),
                        ));
                    }
                };
            }
            "--material" => {
                let raw = next_flag_value(args, &mut i, "--material")?;
                cfg.material = match raw {
                    "petg" | "PETG" => SplintMaterial::Petg,
                    "tpu95a" | "tpu_95a" | "TPU95A" => SplintMaterial::Tpu95A,
                    other => {
                        return Err(OpError::invalid_parameter(
                            "--material",
                            format!("expected 'petg' or 'tpu95a' (got '{other}')"),
                        ));
                    }
                };
            }
            "--pattern" => {
                let raw = next_flag_value(args, &mut i, "--pattern")?;
                cfg.pattern = match raw {
                    "voronoi" | "diamond_voronoi" => SplintPattern::DiamondVoronoi,
                    "gyroid" => SplintPattern::Gyroid,
                    other => {
                        return Err(OpError::invalid_parameter(
                            "--pattern",
                            format!("expected 'voronoi' or 'gyroid' (got '{other}')"),
                        ));
                    }
                };
            }
            "--target" => {
                let raw = next_flag_value(args, &mut i, "--target")?;
                cfg.target = parse_target(raw)?;
            }
            "--voxel-mm" => {
                let raw = next_flag_value(args, &mut i, "--voxel-mm")?;
                cfg.voxel_mm = parse_positive_f64_flag(raw, "--voxel-mm")?;
            }
            "--no-dfm" => cfg.run_dfm = false,
            "--seed" => {
                let raw = next_flag_value(args, &mut i, "--seed")?;
                cfg.seed = parse_u64_flag(raw, "--seed")?;
            }
            val if !val.starts_with('-') && cfg.scan_stl.is_none() => {
                cfg.scan_stl = Some(PathBuf::from(val));
            }
            other => {
                return Err(OpError::invalid_parameter(
                    "args",
                    format!("unexpected argument '{other}' for 'splint'"),
                ));
            }
        }
        i += 1;
    }

    let out_3mf = out_3mf.ok_or_else(|| {
        OpError::invalid_parameter("--out-3mf", "'splint' requires --out-3mf PATH")
    })?;
    let (json, passed) = run_splint_pipeline(&cfg, &out_3mf)?;
    Ok(Some(CliOutput { json, passed }))
}
