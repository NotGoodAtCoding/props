//! Shared Stage 1 clinical build pipeline and QA bar calibration helpers for `op-cli`.

use std::fs;
use std::path::Path;

use op_core::{OpError, OpResult, TriMesh};
use op_mfg::{export_3mf_bytes, export_fabrication_dossier_bundle, lint_device, SlicerTarget};
use op_rectify::{
    apply_recipe, build_afo_shell, build_tf_socket_shell, build_tt_socket_shell,
    export_carver_positive, mesh_sha256_hex, run_scan_qa, OpRecipe, ScanQaReport,
};
use serde_json::{json, Value};

use crate::io::{io_err, parse_target, write_stl_file, write_text_file};

pub(crate) fn build_device_from_mesh(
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
        io_err(e, format!("failed to create output directory '{}'", out_dir.display()))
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
    fs::write(&threemf_path, threemf_bytes)
        .map_err(|e| io_err(e, format!("failed to write '{}'", threemf_path.display())))?;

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
    fs::write(&dossier_pdf_path, dossier_pdf)
        .map_err(|e| io_err(e, format!("failed to write '{}'", dossier_pdf_path.display())))?;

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

pub(crate) fn apply_bar_calibration(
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
