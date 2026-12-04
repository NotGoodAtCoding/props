//! Shared Stage 1 clinical build pipeline and QA bar calibration helpers for `op-cli`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use nalgebra::Point3;
use op_core::{ConstantField, LinerSocketInterface, OpError, OpResult, TriMesh, Vec3};
use op_lattice::emboss::EmbossLabelConfig;
use op_lattice::hygiene_skin::{HygieneSkinConfig, HygieneSkinLiner, HygieneSkinMode};
use op_lattice::mesher::{mesh_field, MesherConfig};
use op_lattice::shims::{build_embossed_volume_shim_kit, VolumeShimConfig};
use op_lattice::{BlendLatticeSpec, BlendedLatticeField, ConstantWeights, TopologyKind};
use op_mfg::{
    export_3mf_bytes, export_batch_plate_3mf_bytes, export_fabrication_dossier_bundle, lint_device,
    orient_shim_for_print_plate, validate_fff_part, validate_sdf_flushability, BatchPlatePart,
    FffDfmConfig, FlushabilityConfig, LinerMaterialProfile, PrintProfileMetadata, SlicerTarget,
};
use op_orthotics::{
    build_splint_from_forearm_case, build_splint_from_mesh, export_splint_3mf_bytes,
    generate_forearm_wrist_hand, ForearmConfig, ForearmSide, SplintMaterial, SplintPattern,
};
use op_rectify::{
    apply_recipe, build_afo_shell, build_coupled_liner_socket_sdfs, build_tf_socket_shell,
    build_tt_socket_shell, export_carver_positive, extract_pressure_tolerant_patch,
    mesh_sha256_hex, run_scan_qa, CircumferenceDeltaRow, OpRecipe, PatchSelection, ScanQaReport,
    SdfGrid,
};
use serde_json::{json, Value};

use crate::io::{io_err, parse_target, read_stl_file, write_stl_file, write_text_file};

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
        io_err(
            e,
            format!("failed to create output directory '{}'", out_dir.display()),
        )
    })?;

    let rect_stl_path = out_dir.join("rectified_positive.stl");
    write_stl_file(
        &rect_stl_path,
        &rect.rectified_mesh,
        "op-cli rectified positive",
    )?;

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
    write_stl_file(
        &shell_stl_path,
        &shell_res.shell_mesh,
        "op-cli device shell",
    )?;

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
        write_stl_file(
            &carver_path,
            &carver.positive_mesh,
            "op-cli carver positive",
        )?;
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
        io_err(
            e,
            format!("failed to write '{}'", dossier_pdf_path.display()),
        )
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

#[derive(Debug, Clone)]
pub(crate) struct CompareLandmarksInput {
    pub baseline: BTreeMap<String, Vec3>,
    pub followup: BTreeMap<String, Vec3>,
    pub bony_landmarks: Option<Vec<String>>,
    pub bony_weight: Option<f64>,
    pub soft_tissue_weight: Option<f64>,
    pub bony_landmark_radius_mm: Option<f64>,
}

pub(crate) fn parse_f64_flag(raw: &str, flag: &str) -> OpResult<f64> {
    let val = raw
        .parse::<f64>()
        .map_err(|_| OpError::invalid_parameter(flag, "expected numeric value"))?;
    if !val.is_finite() {
        return Err(OpError::invalid_parameter(flag, "value must be finite"));
    }
    Ok(val)
}

pub(crate) fn parse_positive_f64_flag(raw: &str, flag: &str) -> OpResult<f64> {
    let val = parse_f64_flag(raw, flag)?;
    if val <= 0.0 {
        return Err(OpError::invalid_parameter(
            flag,
            "value must be finite and > 0",
        ));
    }
    Ok(val)
}

pub(crate) fn parse_u64_flag(raw: &str, flag: &str) -> OpResult<u64> {
    raw.parse::<u64>()
        .map_err(|_| OpError::invalid_parameter(flag, "expected unsigned integer value"))
}

pub(crate) fn parse_pair_f64(raw: &str, flag: &str) -> OpResult<[f64; 2]> {
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 2 {
        return Err(OpError::invalid_parameter(
            flag,
            "expected two comma-separated numbers (A,B)",
        ));
    }
    Ok([
        parse_f64_flag(parts[0].trim(), flag)?,
        parse_f64_flag(parts[1].trim(), flag)?,
    ])
}

pub(crate) fn parse_vec3_flag(raw: &str, flag: &str) -> OpResult<Vec3> {
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 3 {
        return Err(OpError::invalid_parameter(
            flag,
            "expected three comma-separated numbers (X,Y,Z)",
        ));
    }
    Ok(Vec3::new(
        parse_f64_flag(parts[0].trim(), flag)?,
        parse_f64_flag(parts[1].trim(), flag)?,
        parse_f64_flag(parts[2].trim(), flag)?,
    ))
}

fn parse_vec3_json(val: &Value, context: &str) -> OpResult<Vec3> {
    if let Some(arr) = val.as_array() {
        if arr.len() != 3 {
            return Err(OpError::invalid_parameter(
                context,
                "coordinate array must have 3 numeric entries",
            ));
        }
        let x = arr[0]
            .as_f64()
            .ok_or_else(|| OpError::invalid_parameter(context, "x must be numeric"))?;
        let y = arr[1]
            .as_f64()
            .ok_or_else(|| OpError::invalid_parameter(context, "y must be numeric"))?;
        let z = arr[2]
            .as_f64()
            .ok_or_else(|| OpError::invalid_parameter(context, "z must be numeric"))?;
        let pt = Vec3::new(x, y, z);
        if !pt.is_finite() {
            return Err(OpError::invalid_parameter(
                context,
                "landmark coordinates must be finite",
            ));
        }
        return Ok(pt);
    }

    if let Some(xyz) = val.get("xyz") {
        return parse_vec3_json(xyz, context);
    }

    if let Some(obj) = val.as_object() {
        let x = obj
            .get("x")
            .and_then(Value::as_f64)
            .ok_or_else(|| OpError::invalid_parameter(context, "missing numeric 'x'"))?;
        let y = obj
            .get("y")
            .and_then(Value::as_f64)
            .ok_or_else(|| OpError::invalid_parameter(context, "missing numeric 'y'"))?;
        let z = obj
            .get("z")
            .and_then(Value::as_f64)
            .ok_or_else(|| OpError::invalid_parameter(context, "missing numeric 'z'"))?;
        let pt = Vec3::new(x, y, z);
        if !pt.is_finite() {
            return Err(OpError::invalid_parameter(
                context,
                "landmark coordinates must be finite",
            ));
        }
        return Ok(pt);
    }

    Err(OpError::invalid_parameter(
        context,
        "expected [x, y, z], {\"x\":..,\"y\":..,\"z\":..}, or {\"xyz\":[x,y,z]}",
    ))
}

fn parse_landmark_map(val: &Value, context: &str) -> OpResult<BTreeMap<String, Vec3>> {
    let obj = val.as_object().ok_or_else(|| {
        OpError::invalid_parameter(context, "landmark collection must be a JSON object")
    })?;
    let mut out = BTreeMap::new();
    for (name, coord) in obj {
        out.insert(
            name.clone(),
            parse_vec3_json(coord, &format!("{context}.{name}"))?,
        );
    }
    Ok(out)
}

pub(crate) fn load_compare_landmarks_json(path: &Path) -> OpResult<CompareLandmarksInput> {
    let text = fs::read_to_string(path).map_err(|e| {
        io_err(
            e,
            format!("failed to read landmarks JSON '{}'", path.display()),
        )
    })?;
    let root: Value = serde_json::from_str(&text).map_err(|e| {
        OpError::invalid_parameter(
            "--landmarks-json",
            format!("invalid JSON in '{}': {e}", path.display()),
        )
    })?;

    let base_val = root
        .get("baseline")
        .or_else(|| root.get("baseline_landmarks"))
        .ok_or_else(|| {
            OpError::invalid_parameter(
                "--landmarks-json",
                "missing 'baseline' or 'baseline_landmarks' object",
            )
        })?;
    let fol_val = root
        .get("followup")
        .or_else(|| root.get("followup_landmarks"))
        .ok_or_else(|| {
            OpError::invalid_parameter(
                "--landmarks-json",
                "missing 'followup' or 'followup_landmarks' object",
            )
        })?;

    let baseline = parse_landmark_map(base_val, "--landmarks-json.baseline")?;
    let followup = parse_landmark_map(fol_val, "--landmarks-json.followup")?;
    if baseline.is_empty() || followup.is_empty() {
        return Err(OpError::invalid_parameter(
            "--landmarks-json",
            "baseline and followup landmark maps must both be non-empty",
        ));
    }

    let bony_landmarks = if let Some(arr) = root.get("bony_landmarks") {
        let items = arr.as_array().ok_or_else(|| {
            OpError::invalid_parameter("--landmarks-json", "'bony_landmarks' must be an array")
        })?;
        let mut names = Vec::with_capacity(items.len());
        for item in items {
            let s = item.as_str().ok_or_else(|| {
                OpError::invalid_parameter(
                    "--landmarks-json",
                    "'bony_landmarks' entries must be strings",
                )
            })?;
            names.push(s.to_string());
        }
        Some(names)
    } else {
        None
    };

    let bony_weight = parse_optional_f64_field(&root, "bony_weight", "--landmarks-json")?;
    let soft_tissue_weight =
        parse_optional_f64_field(&root, "soft_tissue_weight", "--landmarks-json")?;
    let bony_landmark_radius_mm =
        parse_optional_f64_field(&root, "bony_landmark_radius_mm", "--landmarks-json")?;

    Ok(CompareLandmarksInput {
        baseline,
        followup,
        bony_landmarks,
        bony_weight,
        soft_tissue_weight,
        bony_landmark_radius_mm,
    })
}

fn parse_optional_f64_field(root: &Value, key: &str, context: &str) -> OpResult<Option<f64>> {
    let Some(val) = root.get(key) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let num = val.as_f64().ok_or_else(|| {
        OpError::invalid_parameter(context, format!("'{key}' must be a finite number"))
    })?;
    if !num.is_finite() {
        return Err(OpError::invalid_parameter(
            context,
            format!("'{key}' must be finite"),
        ));
    }
    Ok(Some(num))
}

pub(crate) fn load_single_landmarks_json(path: &Path) -> OpResult<BTreeMap<String, Vec3>> {
    let text = fs::read_to_string(path).map_err(|e| {
        io_err(
            e,
            format!("failed to read landmarks JSON '{}'", path.display()),
        )
    })?;
    let root: Value = serde_json::from_str(&text).map_err(|e| {
        OpError::invalid_parameter(
            "--landmarks-json",
            format!("invalid JSON in '{}': {e}", path.display()),
        )
    })?;
    let map_val = root.get("landmarks").unwrap_or(&root);
    parse_landmark_map(map_val, "--landmarks-json")
}

pub(crate) fn format_circumference_deltas_csv(rows: &[CircumferenceDeltaRow]) -> String {
    let mut csv = String::from(
        "z_mm,baseline_circumference_mm,followup_circumference_mm,delta_circumference_mm,delta_circumference_pct,baseline_area_mm2,followup_area_mm2\n",
    );
    for r in rows {
        csv.push_str(&format!(
            "{:.3},{:.4},{:.4},{:.4},{:.4},{:.3},{:.3}\n",
            r.z_mm,
            r.baseline_circumference_mm,
            r.followup_circumference_mm,
            r.delta_circumference_mm,
            r.delta_circumference_pct,
            r.baseline_area_mm2,
            r.followup_area_mm2
        ));
    }
    csv
}

#[derive(Debug, Clone)]
pub(crate) struct HygienePipelineConfig {
    pub mode: HygieneSkinMode,
    pub topology: TopologyKind,
    pub density: f64,
    pub liner_thickness_mm: Option<f64>,
    pub voxel_mm: f64,
    pub min_pore_mm: f64,
    pub no_ports: bool,
    pub no_flush_flutes: bool,
}

fn find_distal_apex(mesh: &TriMesh) -> Point3<f64> {
    let (bmin, _) = mesh.bounds();
    let mut sum = Vec3::default();
    let mut count = 0usize;
    for &v in &mesh.vertices {
        if v.z <= bmin.z + 2.0 {
            sum = Vec3::new(sum.x + v.x, sum.y + v.y, sum.z + v.z);
            count += 1;
        }
    }
    if count > 0 {
        let inv = 1.0 / count as f64;
        Point3::new(sum.x * inv, sum.y * inv, bmin.z)
    } else {
        let c = mesh.centroid();
        Point3::new(c.x, c.y, bmin.z)
    }
}

pub(crate) fn run_hygiene_pipeline(
    raw_scan: &TriMesh,
    recipe: Option<OpRecipe>,
    cfg: &HygienePipelineConfig,
) -> OpResult<Value> {
    raw_scan.validate()?;
    raw_scan.ensure_watertight_manifold()?;

    let (limb_mesh, recipe_distal, recipe_thickness) = if let Some(mut rec) = recipe {
        if rec.scan_sha256.is_empty() {
            rec.scan_sha256 = mesh_sha256_hex(raw_scan);
        }
        let rect = apply_recipe(raw_scan, &rec)?;
        let distal = match rec.landmarks.get("distal_end") {
            Some(v) => Some(parse_vec3_json(v, "recipe.landmarks.distal_end")?.to_point3()),
            None => None,
        };
        // Stage 1 recipes default `liner_thickness_mm` to 3.0 mm; lattice hygiene liners require >= 4.5 mm.
        let thick = if rec.liner_thickness_mm >= 4.5 {
            Some(rec.liner_thickness_mm)
        } else {
            None
        };
        (rect.rectified_mesh, distal, thick)
    } else {
        (raw_scan.clone(), None, None)
    };

    let liner_thickness_mm = cfg.liner_thickness_mm.or(recipe_thickness).unwrap_or(6.0);
    if !liner_thickness_mm.is_finite() || liner_thickness_mm <= 0.0 {
        return Err(OpError::invalid_parameter(
            "--liner-thickness-mm",
            "liner thickness must be finite and > 0 mm",
        ));
    }

    let coupled = build_coupled_liner_socket_sdfs(
        &limb_mesh,
        liner_thickness_mm,
        &LinerSocketInterface::default(),
    )?;
    let limb_grid = coupled.sample_limb_grid(10.0, 2.0)?;
    let distal_apex = recipe_distal.unwrap_or_else(|| find_distal_apex(&limb_mesh));

    let (bmin, bmax) = coupled.limb_sdf.bounds();
    let span_z = bmax.z - bmin.z;
    let z_min = distal_apex.z - 12.0;
    let z_max = bmax.z - (0.12 * span_z).max(12.0);
    if z_max <= z_min + 10.0 {
        return Err(OpError::InvalidGeometry(format!(
            "limb axial span [{:.2}, {:.2}] mm is too short for hygiene liner cuff",
            bmin.z, bmax.z
        )));
    }

    let mut skin_cfg = match cfg.mode {
        HygieneSkinMode::MembraneWithDrainage => {
            HygieneSkinConfig::membrane_with_distal_ports(distal_apex, liner_thickness_mm)?
        }
        HygieneSkinMode::OpenChannel => {
            HygieneSkinConfig::open_channel_with_distal_ports(distal_apex, liner_thickness_mm)?
        }
    }
    .with_z_bounds(z_min, z_max)?;

    if cfg.no_flush_flutes {
        skin_cfg.flush_flute_count = 0;
    }
    if cfg.no_ports {
        skin_cfg.drainage_ports.clear();
        skin_cfg.validate()?;
    }

    let lattice = BlendedLatticeField::new(
        BlendLatticeSpec::default(),
        ConstantWeights::pure(cfg.topology),
        ConstantField::new(cfg.density)?,
    )?;
    let liner = HygieneSkinLiner::new(limb_grid.clone(), lattice, skin_cfg)?;

    let bounds_min = Point3::new(bmin.x - 8.0, bmin.y - 8.0, z_min);
    let bounds_max = Point3::new(bmax.x + 8.0, bmax.y + 8.0, z_max);
    let flush_cfg = FlushabilityConfig::new(bounds_min, bounds_max, liner_thickness_mm)?
        .with_voxel_size_mm(cfg.voxel_mm)?
        .with_min_hydraulic_pore_mm(cfg.min_pore_mm)?;

    let report = validate_sdf_flushability(&liner, &limb_grid, &flush_cfg)?;
    let mode_str = match cfg.mode {
        HygieneSkinMode::MembraneWithDrainage => "membrane",
        HygieneSkinMode::OpenChannel => "open_channel",
    };
    let topo_str = match cfg.topology {
        TopologyKind::Gyroid => "gyroid",
        TopologyKind::OffsetDiamond => "offset_diamond",
        TopologyKind::ReEntrantAuxetic => "re_entrant_auxetic",
    };

    Ok(json!({
        "passed": true,
        "mode": mode_str,
        "topology": topo_str,
        "relative_density": cfg.density,
        "liner_thickness_mm": liner_thickness_mm,
        "report": report,
    }))
}

#[derive(Debug, Clone)]
pub(crate) struct ShimsPipelineConfig {
    pub patch_center: Option<Vec3>,
    pub patch_radius_mm: f64,
    pub patch_z_bounds: Option<[f64; 2]>,
    pub target: SlicerTarget,
    pub material: LinerMaterialProfile,
    pub nozzle_mm: f64,
    pub layer_height_mm: f64,
    pub plate_mm: [f64; 2],
    pub gap_mm: f64,
    pub liner_thickness_mm: f64,
    pub voxel_mm: Option<f64>,
}

fn default_posterior_patch_selection(mesh: &TriMesh, radius_mm: f64) -> OpResult<PatchSelection> {
    if !radius_mm.is_finite() || radius_mm <= 2.0 {
        return Err(OpError::invalid_parameter(
            "--patch-radius-mm",
            "patch radius must be finite and > 2.0 mm",
        ));
    }
    let (bmin, bmax) = mesh.bounds();
    let z_mid = bmin.z + 0.55 * (bmax.z - bmin.z);
    let band_half = (0.12 * (bmax.z - bmin.z)).max(12.0);
    let mut best: Option<Vec3> = None;
    for &v in &mesh.vertices {
        if (v.z - z_mid).abs() <= band_half && best.is_none_or(|b| v.y < b.y) {
            best = Some(v);
        }
    }
    let center = best.unwrap_or_else(|| {
        mesh.vertices
            .iter()
            .copied()
            .min_by(|a, b| a.y.total_cmp(&b.y))
            .unwrap_or_default()
    });
    Ok(PatchSelection::LandmarkRegion {
        center_mm: center,
        radius_mm,
        z_bounds: Some([center.z - radius_mm, center.z + radius_mm]),
    })
}

pub(crate) fn run_shims_pipeline(
    scan_mesh: &TriMesh,
    cfg: &ShimsPipelineConfig,
    out_3mf: &Path,
) -> OpResult<Value> {
    scan_mesh.validate()?;
    scan_mesh.ensure_watertight_manifold()?;

    let selection = if let Some(center) = cfg.patch_center {
        let z_bounds = cfg.patch_z_bounds.or(Some([
            center.z - cfg.patch_radius_mm,
            center.z + cfg.patch_radius_mm,
        ]));
        PatchSelection::LandmarkRegion {
            center_mm: center,
            radius_mm: cfg.patch_radius_mm,
            z_bounds,
        }
    } else {
        default_posterior_patch_selection(scan_mesh, cfg.patch_radius_mm)?
    };

    let coupled = build_coupled_liner_socket_sdfs(
        scan_mesh,
        cfg.liner_thickness_mm,
        &LinerSocketInterface::default(),
    )?;
    let patch = extract_pressure_tolerant_patch(scan_mesh, &selection)?;

    let (pmin, pmax) = patch.submesh.bounds();
    let pad = 14.0;
    let g_min = Point3::new(pmin.x - pad, pmin.y - pad, pmin.z - pad);
    let g_max = Point3::new(pmax.x + pad, pmax.y + pad, pmax.z + pad);
    let liner_outer = coupled.liner_outer_sdf();
    let grid = Arc::new(SdfGrid::from_field(&liner_outer, g_min, g_max, 0.75)?);

    let kit = build_embossed_volume_shim_kit(
        grid,
        &patch,
        VolumeShimConfig::default(),
        EmbossLabelConfig::default(),
    )?;
    let mesh_cfg = match cfg.voxel_mm {
        Some(v) => MesherConfig::with_voxel_size(v)?,
        None => kit.shim_1mm().suggested_mesher_config()?,
    };

    let dfm_cfg = FffDfmConfig::for_volume_shim(cfg.nozzle_mm, cfg.layer_height_mm);
    let names = ["shim_1mm", "shim_2mm", "shim_3mm"];
    let mut batch_parts = Vec::with_capacity(3);
    let mut parts_summary = Vec::with_capacity(3);

    for (shim, &name) in kit.shims.iter().zip(names.iter()) {
        let (smin, smax) = shim.suggested_bounds()?;
        let raw = mesh_field(shim, smin, smax, mesh_cfg)?;
        raw.ensure_watertight_manifold()?;
        let oriented = orient_shim_for_print_plate(&raw, &patch)?;
        let dfm = validate_fff_part(&oriented, &dfm_cfg)?;
        parts_summary.push(json!({
            "name": name,
            "thickness_mm": shim.config().thickness_mm,
            "triangles": oriented.faces.len(),
            "vertices": oriented.vertices.len(),
            "dfm_passed": dfm.passed,
            "min_wall_thickness_mm": (dfm.min_wall_thickness_mm * 1000.0).round() / 1000.0,
            "trapped_void_voxels": dfm.trapped_void_voxels,
        }));
        batch_parts.push(BatchPlatePart::new(name, oriented)?);
    }

    let profile =
        PrintProfileMetadata::for_volume_shim(cfg.material, cfg.nozzle_mm, cfg.layer_height_mm)?;
    let bytes =
        export_batch_plate_3mf_bytes(&batch_parts, cfg.plate_mm, cfg.gap_mm, cfg.target, &profile)?;

    if let Some(parent) = out_3mf.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                io_err(
                    e,
                    format!("failed to create directory '{}'", parent.display()),
                )
            })?;
        }
    }
    fs::write(out_3mf, &bytes)
        .map_err(|e| io_err(e, format!("failed to write '{}'", out_3mf.display())))?;

    Ok(json!({
        "passed": true,
        "out_3mf": out_3mf.display().to_string(),
        "bytes_3mf": bytes.len(),
        "patch_surface_area_mm2": (patch.surface_area_mm2 * 100.0).round() / 100.0,
        "subtended_arc_deg": (patch.subtended_arc_deg * 100.0).round() / 100.0,
        "plate_mm": cfg.plate_mm,
        "gap_mm": cfg.gap_mm,
        "parts": parts_summary,
    }))
}

#[derive(Debug, Clone)]
pub(crate) struct SplintPipelineConfig {
    pub scan_stl: Option<PathBuf>,
    pub landmarks_json: Option<PathBuf>,
    pub out_stl: Option<PathBuf>,
    pub out_dfm_json: Option<PathBuf>,
    pub side: ForearmSide,
    pub material: SplintMaterial,
    pub pattern: SplintPattern,
    pub target: SlicerTarget,
    pub voxel_mm: f64,
    pub run_dfm: bool,
    pub seed: u64,
}

pub(crate) fn run_splint_pipeline(
    cfg: &SplintPipelineConfig,
    out_3mf: &Path,
) -> OpResult<(Value, bool)> {
    let out = if let Some(scan_path) = &cfg.scan_stl {
        let mesh = read_stl_file(scan_path)?;
        let landmarks = match &cfg.landmarks_json {
            Some(p) => load_single_landmarks_json(p)?,
            None => BTreeMap::new(),
        };
        build_splint_from_mesh(
            &mesh,
            &landmarks,
            cfg.side,
            cfg.material,
            cfg.pattern,
            cfg.voxel_mm,
            cfg.run_dfm,
            cfg.seed,
        )?
    } else {
        let case = generate_forearm_wrist_hand(
            &ForearmConfig {
                side: cfg.side,
                ..ForearmConfig::default()
            },
            cfg.seed,
        )?;
        build_splint_from_forearm_case(
            &case,
            cfg.material,
            cfg.pattern,
            cfg.voxel_mm,
            cfg.run_dfm,
            cfg.seed,
        )?
    };

    let bytes = export_splint_3mf_bytes(&out.mesh, &out.config, cfg.target)?;
    if let Some(parent) = out_3mf.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                io_err(
                    e,
                    format!("failed to create directory '{}'", parent.display()),
                )
            })?;
        }
    }
    fs::write(out_3mf, &bytes)
        .map_err(|e| io_err(e, format!("failed to write '{}'", out_3mf.display())))?;

    if let Some(stl_path) = &cfg.out_stl {
        write_stl_file(stl_path, &out.mesh, "op-cli open-lattice forearm splint")?;
    }
    if let (Some(dfm_path), Some(rep)) = (&cfg.out_dfm_json, &out.dfm_report) {
        let rendered =
            serde_json::to_string_pretty(rep).map_err(|e| OpError::Serialization(e.to_string()))?;
        write_text_file(dfm_path, &(rendered + "\n"))?;
    }

    let passed = out.dfm_report.as_ref().is_none_or(|r| r.passed);
    let summary = json!({
        "passed": passed,
        "out_3mf": out_3mf.display().to_string(),
        "bytes_3mf": bytes.len(),
        "out_stl": cfg.out_stl.as_ref().map(|p| p.display().to_string()),
        "out_dfm_json": cfg.out_dfm_json.as_ref().map(|p| p.display().to_string()),
        "side": match cfg.side {
            ForearmSide::Left => "left",
            ForearmSide::Right => "right",
        },
        "material": match cfg.material {
            SplintMaterial::Petg => "petg",
            SplintMaterial::Tpu95A => "tpu95a",
        },
        "pattern": match cfg.pattern {
            SplintPattern::Gyroid => "gyroid",
            SplintPattern::DiamondVoronoi => "voronoi",
        },
        "voxel_size_mm": cfg.voxel_mm,
        "seed": cfg.seed,
        "elapsed_ms": (out.elapsed_ms * 100.0).round() / 100.0,
        "triangles": out.mesh.faces.len(),
        "vertices": out.mesh.vertices.len(),
        "dfm_report": out.dfm_report,
    });

    Ok((summary, passed))
}
