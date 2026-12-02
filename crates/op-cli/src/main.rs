//! Headless CLI for `props` O&P CAD/CAM workflows (mm, N, MPa; right-handed +Z proximal).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use op_core::{
    read_stl_bytes, try_write_binary_stl_bytes, OpError, OpResult, TriMesh,
};
use op_mfg::{
    export_3mf_bytes, export_fabrication_dossier_bundle, lint_device,
    try_generate_4axis_gcode_and_simulate, SlicerTarget,
};
use op_rectify::{
    analyze_gait_mot, apply_recipe, build_afo_shell, build_tf_socket_shell,
    build_tt_socket_shell, compare_scans, default_recipe_for_device, diff_recipes,
    export_carver_positive, generate_foot_ankle_mesh, generate_transfemoral_limb,
    generate_transtibial_limb, mesh_sha256_hex, run_scan_qa, OpRecipe, ScanQaReport,
};
use serde_json::{json, Value};

const GLOBAL_HELP: &str = "\
op-cli: Headless Pure-Rust O&P CAD/CAM CLI (mm, N, MPa; +Z proximal)

USAGE:
  cargo run -p op-cli --release -- <COMMAND> [OPTIONS]
  op-cli <COMMAND> [OPTIONS]

COMMANDS:
  demo      Generate synthetic TT/TF/AFO sample scan + recipe and compile all artifacts
  qa        Run chairside scan QA, canonical alignment, and 20 mm taut-tape measurements
  build     Compile STL scan + .oprecipe.json into shell STL, .3mf, carver mold, and dossier
  lint      Audit a shell STL for manifoldness, minimum wall thickness, and trimline radius
  diff      Compare two .oprecipe.json files and emit structured revision diff
  cam       Generate 4-axis rotary foam-carver G-code and verify ball-nose stock removal
  compare   Rigidly align two scans via 3D ICP and report RMSE + limb volume change
  gait      Parse OpenSim/OpenCap .mot kinematics for asymmetry and ISO 10328 load sizing

Run `op-cli <COMMAND> --help` for subcommand options and examples.
";

struct CliOutput {
    json: Value,
    passed: bool,
}

fn read_stl_file(path: &Path) -> OpResult<TriMesh> {
    let bytes = fs::read(path)
        .map_err(|e| OpError::Serialization(format!("failed to read STL '{}': {e}", path.display())))?;
    read_stl_bytes(&bytes, 1e-5)
}

fn write_stl_file(path: &Path, mesh: &TriMesh, header: &str) -> OpResult<()> {
    let bytes = try_write_binary_stl_bytes(mesh, header)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                OpError::Serialization(format!(
                    "failed to create directory '{}': {e}",
                    parent.display()
                ))
            })?;
        }
    }
    fs::write(path, bytes)
        .map_err(|e| OpError::Serialization(format!("failed to write STL '{}': {e}", path.display())))
}

fn write_text_file(path: &Path, text: &str) -> OpResult<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                OpError::Serialization(format!(
                    "failed to create directory '{}': {e}",
                    parent.display()
                ))
            })?;
        }
    }
    fs::write(path, text.as_bytes()).map_err(|e| {
        OpError::Serialization(format!("failed to write '{}': {e}", path.display()))
    })
}

fn parse_target(raw: &str) -> OpResult<SlicerTarget> {
    SlicerTarget::from_str_name(raw)
}

fn build_device_from_mesh(
    raw_mesh: &TriMesh,
    mut recipe: OpRecipe,
    out_dir: &Path,
    target_str: &str,
    skip_realign: bool,
) -> OpResult<(Value, bool)> {
    let target = parse_target(target_str)?;
    let target_name = match target {
        SlicerTarget::OrcaSlicer => "orcaslicer",
        SlicerTarget::PrusaSlicer => "prusaslicer",
    };

    let (canonical, qa_report) = if skip_realign {
        let (_, rep) = run_scan_qa(raw_mesh, None, None)?;
        (raw_mesh.clone(), rep)
    } else {
        run_scan_qa(raw_mesh, None, None)?
    };

    if recipe.scan_sha256.is_empty() {
        recipe.scan_sha256 = mesh_sha256_hex(&canonical);
    }
    let rect = apply_recipe(&canonical, &recipe)?;

    fs::create_dir_all(out_dir).map_err(|e| {
        OpError::Serialization(format!(
            "failed to create output directory '{}': {e}",
            out_dir.display()
        ))
    })?;

    let rect_stl_path = out_dir.join("rectified_positive.stl");
    write_stl_file(&rect_stl_path, &rect.rectified_mesh, "op-cli rectified positive")?;

    let trimline_val = recipe.shell.get("trimline");
    let (shell_res, trim_z) = if recipe.device_type == "afo" {
        let s = build_afo_shell(
            &rect.rectified_mesh,
            recipe.shell_f64("wall_distal_mm", 4.5),
            recipe.shell_f64("wall_proximal_mm", 2.5),
            recipe.shell_f64("trimline_fillet_mm", 10.0),
        )?;
        (s, None)
    } else if recipe.device_type == "transfemoral_socket" {
        let tz = recipe.shell_f64("proximal_trim_z_mm", 45.0);
        let s = build_tf_socket_shell(
            &rect.rectified_mesh,
            recipe.shell_f64("wall_distal_mm", 5.5),
            recipe.shell_f64("wall_proximal_mm", 3.0),
            recipe.alignment_f64("flexion_deg", 5.0),
            recipe.alignment_f64("adduction_deg", 8.0),
            Some(tz),
            trimline_val,
        )?;
        (s, Some(tz))
    } else {
        let tz = recipe.shell_f64("proximal_trim_z_mm", 38.0);
        let s = build_tt_socket_shell(
            &rect.rectified_mesh,
            recipe.shell_f64("wall_distal_mm", 4.5),
            recipe.shell_f64("wall_proximal_mm", 2.5),
            recipe.alignment_f64("flexion_deg", 5.0),
            recipe.alignment_f64("adduction_deg", 5.0),
            Some(tz),
            trimline_val,
        )?;
        (s, Some(tz))
    };

    let shell_stl_path = out_dir.join("device_shell.stl");
    write_stl_file(&shell_stl_path, &shell_res.shell_mesh, "op-cli device shell")?;

    let threemf_path = out_dir.join(format!("device_{target_name}.3mf"));
    let threemf_bytes = export_3mf_bytes(
        &shell_res.shell_mesh,
        &shell_res.modifier_mesh,
        target_name,
        100,
        6,
    )?;
    fs::write(&threemf_path, threemf_bytes).map_err(|e| {
        OpError::Serialization(format!("failed to write '{}': {e}", threemf_path.display()))
    })?;

    let mut outputs = json!({
        "rectified_positive": rect_stl_path.display().to_string(),
        "device_shell": shell_stl_path.display().to_string(),
        "slicer_3mf": threemf_path.display().to_string(),
    });

    if recipe.device_type != "afo" {
        let carver = export_carver_positive(
            &rect.rectified_mesh,
            12.0,
            40.0,
            12.7,
            95.0,
            trim_z,
            trimline_val,
        )?;
        let carver_path = out_dir.join("carver_positive.stl");
        write_stl_file(&carver_path, &carver.positive_mesh, "op-cli carver positive")?;
        outputs["carver_positive"] = Value::String(carver_path.display().to_string());
    }

    let lint_rep = lint_device(
        &shell_res.shell_mesh,
        2.5,
        8.0,
        None,
        Some(recipe.shell_f64("wall_proximal_mm", 2.5)),
    );
    let (dossier_json, dossier_md, dossier_pdf) =
        export_fabrication_dossier_bundle(&recipe, &qa_report, &lint_rep);

    let dossier_json_path = out_dir.join("device_dossier.json");
    let dossier_md_path = out_dir.join("device_dossier.md");
    let dossier_pdf_path = out_dir.join("device_dossier.pdf");
    write_text_file(&dossier_json_path, &dossier_json)?;
    write_text_file(&dossier_md_path, &dossier_md)?;
    fs::write(&dossier_pdf_path, dossier_pdf).map_err(|e| {
        OpError::Serialization(format!(
            "failed to write '{}': {e}",
            dossier_pdf_path.display()
        ))
    })?;

    outputs["dossier_json"] = Value::String(dossier_json_path.display().to_string());
    outputs["dossier_md"] = Value::String(dossier_md_path.display().to_string());
    outputs["dossier_pdf"] = Value::String(dossier_pdf_path.display().to_string());

    let summary = json!({
        "qa_status": qa_report.status,
        "lint_passed": lint_rep.passed,
        "out_dir": out_dir.display().to_string(),
        "outputs": outputs,
    });
    Ok((summary, lint_rep.passed))
}

fn next_flag_value<'a>(args: &'a [String], i: &mut usize, flag: &str) -> OpResult<&'a str> {
    if *i + 1 >= args.len() {
        return Err(OpError::invalid_parameter(
            flag,
            format!("missing value after '{flag}'"),
        ));
    }
    *i += 1;
    Ok(args[*i].as_str())
}

fn cmd_demo(args: &[String]) -> OpResult<Option<CliOutput>> {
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
            "--out-dir" => out_dir = Some(PathBuf::from(next_flag_value(args, &mut i, "--out-dir")?)),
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

    let out_dir = out_dir.ok_or_else(|| {
        OpError::invalid_parameter("--out-dir", "'demo' requires --out-dir DIR")
    })?;
    if !matches!(device.as_str(), "tt" | "tf" | "afo") {
        return Err(OpError::invalid_parameter(
            "--device",
            format!("device must be 'tt', 'tf', or 'afo' (got '{device}')"),
        ));
    }

    fs::create_dir_all(&out_dir).map_err(|e| {
        OpError::Serialization(format!(
            "failed to create output directory '{}': {e}",
            out_dir.display()
        ))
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

fn apply_bar_calibration(
    mut report: ScanQaReport,
    measured: Option<f64>,
    expected: f64,
) -> OpResult<ScanQaReport> {
    if !expected.is_finite() || expected <= 0.0 {
        return Err(OpError::invalid_parameter(
            "--expected-bar-mm",
            "expected calibration bar length must be finite and > 0 mm",
        ));
    }
    if let Some(m) = measured {
        if !m.is_finite() || m <= 0.0 {
            return Err(OpError::invalid_parameter(
                "--measured-bar-mm",
                "measured calibration bar length must be finite and > 0 mm",
            ));
        }
        let ratio = m / expected;
        report.detected_scale_ratio = Some(ratio);
        if (ratio - 1.0).abs() > 0.02 {
            report.errors.push(format!(
                "Calibration scale mismatch ({ratio:.4}x vs expected 1.000x)"
            ));
            report.status = "FAIL".to_string();
        }
    }
    Ok(report)
}

fn cmd_qa(args: &[String]) -> OpResult<Option<CliOutput>> {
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
            "--out-stl" => out_stl = Some(PathBuf::from(next_flag_value(args, &mut i, "--out-stl")?)),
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
    let json = serde_json::to_value(&report)
        .map_err(|e| OpError::Serialization(e.to_string()))?;
    Ok(Some(CliOutput { json, passed }))
}

fn cmd_build(args: &[String]) -> OpResult<Option<CliOutput>> {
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
            "--out-dir" => out_dir = Some(PathBuf::from(next_flag_value(args, &mut i, "--out-dir")?)),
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
        OpError::Serialization(format!(
            "failed to read recipe '{}': {e}",
            recipe_path.display()
        ))
    })?;
    let recipe = OpRecipe::from_json(&recipe_str)?;
    let skip_realign = recipe.device_type == "afo";
    let (json, passed) = build_device_from_mesh(&raw, recipe, &out_dir, &target, skip_realign)?;
    Ok(Some(CliOutput { json, passed }))
}

fn cmd_lint(args: &[String]) -> OpResult<Option<CliOutput>> {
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

    let shell_stl = shell_stl
        .ok_or_else(|| OpError::invalid_parameter("shell_stl", "missing <SHELL.stl>"))?;
    if !min_wall_mm.is_finite() || min_wall_mm <= 0.0 {
        return Err(OpError::invalid_parameter(
            "--min-wall-mm",
            "minimum wall thickness must be finite and > 0 mm",
        ));
    }

    let mesh = read_stl_file(&shell_stl)?;
    let rep = lint_device(&mesh, min_wall_mm, 8.0, None, None);
    let passed = rep.passed;
    let json = serde_json::to_value(&rep)
        .map_err(|e| OpError::Serialization(e.to_string()))?;
    Ok(Some(CliOutput { json, passed }))
}

fn cmd_diff(args: &[String]) -> OpResult<Option<CliOutput>> {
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
            .map_err(|e| OpError::Serialization(format!("failed to read '{}': {e}", v1.display())))?,
    )?;
    let r2 = OpRecipe::from_json(
        &fs::read_to_string(&v2)
            .map_err(|e| OpError::Serialization(format!("failed to read '{}': {e}", v2.display())))?,
    )?;
    let diff = diff_recipes(&r1, &r2);
    Ok(Some(CliOutput {
        json: Value::Object(diff),
        passed: true,
    }))
}

fn cmd_cam(args: &[String]) -> OpResult<Option<CliOutput>> {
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

fn cmd_compare(args: &[String]) -> OpResult<Option<CliOutput>> {
    let mut baseline: Option<PathBuf> = None;
    let mut followup: Option<PathBuf> = None;
    let mut out_stl: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("USAGE: op-cli compare <BASELINE.stl> <FOLLOWUP.stl> [--out-stl PATH]");
                return Ok(None);
            }
            "--out-stl" => out_stl = Some(PathBuf::from(next_flag_value(args, &mut i, "--out-stl")?)),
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
    let res = compare_scans(&m_base, &m_fol, true)?;
    if let Some(out) = out_stl {
        write_stl_file(&out, &res.aligned_followup, "op-cli ICP aligned scan")?;
    }

    let json = json!({
        "rmse_mm": (res.rmse_mm * 1000.0).round() / 1000.0,
        "mean_signed_dev_mm": (res.mean_signed_dev_mm * 1000.0).round() / 1000.0,
        "max_abs_dev_mm": (res.max_abs_dev_mm * 1000.0).round() / 1000.0,
        "baseline_volume_ml": (res.baseline_volume_ml * 10.0).round() / 10.0,
        "followup_volume_ml": (res.followup_volume_ml * 10.0).round() / 10.0,
        "volume_change_pct": (res.volume_change_pct * 100.0).round() / 100.0,
        "icp_iterations": res.icp_iterations,
    });
    Ok(Some(CliOutput { json, passed: true }))
}

fn cmd_gait(args: &[String]) -> OpResult<Option<CliOutput>> {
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

    let mot_file = mot_file
        .ok_or_else(|| OpError::invalid_parameter("mot_file", "missing <FILE.mot>"))?;
    let rep = analyze_gait_mot(&mot_file, &side, body_mass_kg)?;
    let json = serde_json::to_value(&rep)
        .map_err(|e| OpError::Serialization(e.to_string()))?;
    Ok(Some(CliOutput { json, passed: true }))
}

fn dispatch(args: &[String]) -> OpResult<Option<CliOutput>> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        print!("{GLOBAL_HELP}");
        return Ok(None);
    }

    let cmd = args[0].as_str();
    let rest = &args[1..];
    match cmd {
        "demo" => cmd_demo(rest),
        "qa" => cmd_qa(rest),
        "build" => cmd_build(rest),
        "lint" => cmd_lint(rest),
        "diff" => cmd_diff(rest),
        "cam" => cmd_cam(rest),
        "compare" => cmd_compare(rest),
        "gait" => cmd_gait(rest),
        other => Err(OpError::invalid_parameter(
            "command",
            format!("unknown command '{other}'. Run `op-cli --help` for usage."),
        )),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(Some(out)) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&out.json).unwrap_or_else(|_| "{}".to_string())
            );
            if out.passed {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Ok(None) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
