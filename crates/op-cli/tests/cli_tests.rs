use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use op_core::{math3d, try_write_binary_stl_bytes, TriMesh, Vec3};
use op_rectify::{default_recipe_for_device, generate_transtibial_limb, mesh_sha256_hex};
use serde_json::{json, Value};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn run_cli(args: &[&str]) -> (i32, Value, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_op-cli"))
        .args(args)
        .output()
        .expect("execute op-cli binary");
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    let val: Value = serde_json::from_str(&stdout).unwrap_or_else(|e| {
        panic!("invalid JSON stdout ({e}):\nstdout:\n{stdout}\nstderr:\n{stderr}");
    });
    (code, val, stderr)
}

#[test]
fn cli_end_to_end_subcommands_pass() {
    let tmp = std::env::temp_dir().join(format!("op_cli_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. demo (TT)
    let demo_tt = tmp.join("demo_tt");
    let (code, val, stderr) = run_cli(&[
        "demo",
        "--out-dir",
        demo_tt.to_str().unwrap(),
        "--device",
        "tt",
        "--target",
        "orcaslicer",
    ]);
    assert_eq!(code, 0, "demo tt failed: {stderr}");
    assert_eq!(val["lint_passed"], Value::Bool(true));
    assert!(demo_tt.join("device_shell.stl").is_file());
    assert!(demo_tt.join("device_orcaslicer.3mf").is_file());
    assert!(demo_tt.join("carver_positive.stl").is_file());
    assert!(demo_tt.join("device_dossier.pdf").is_file());

    // 2. demo (AFO)
    let demo_afo = tmp.join("demo_afo");
    let (code, val, stderr) = run_cli(&[
        "demo",
        "--out-dir",
        demo_afo.to_str().unwrap(),
        "--device",
        "afo",
        "--target",
        "prusaslicer",
    ]);
    assert_eq!(code, 0, "demo afo failed: {stderr}");
    assert_eq!(val["lint_passed"], Value::Bool(true));
    assert!(demo_afo.join("device_prusaslicer.3mf").is_file());

    // 3. qa
    let aligned_stl = tmp.join("aligned.stl");
    let (code, val, stderr) = run_cli(&[
        "qa",
        demo_tt.join("sample_scan.stl").to_str().unwrap(),
        "--out-stl",
        aligned_stl.to_str().unwrap(),
        "--measured-bar-mm",
        "100",
        "--expected-bar-mm",
        "100",
    ]);
    assert_eq!(code, 0, "qa failed: {stderr}");
    assert!(val["status"] == "PASS" || val["status"] == "WARN");
    assert!(aligned_stl.is_file());

    // 4. build
    let build_out = tmp.join("build_tt");
    let (code, val, stderr) = run_cli(&[
        "build",
        demo_tt.join("sample_scan.stl").to_str().unwrap(),
        demo_tt.join("sample.oprecipe.json").to_str().unwrap(),
        "--out-dir",
        build_out.to_str().unwrap(),
        "--target",
        "orcaslicer",
    ]);
    assert_eq!(code, 0, "build failed: {stderr}");
    assert_eq!(val["lint_passed"], Value::Bool(true));

    // 5. lint
    let (code, val, stderr) = run_cli(&[
        "lint",
        build_out.join("device_shell.stl").to_str().unwrap(),
        "--min-wall-mm",
        "2.5",
    ]);
    assert_eq!(code, 0, "lint failed: {stderr}");
    assert_eq!(val["passed"], Value::Bool(true));

    // 6. diff
    let root = workspace_root();
    let (code, val, stderr) = run_cli(&[
        "diff",
        root.join("examples/tt_socket.oprecipe.json")
            .to_str()
            .unwrap(),
        root.join("examples/tt_socket_v2.oprecipe.json")
            .to_str()
            .unwrap(),
    ]);
    assert_eq!(code, 0, "diff failed: {stderr}");
    assert!(val.as_object().is_some_and(|m| !m.is_empty()));

    // 7. cam
    let gcode_path = tmp.join("carver.gcode");
    let (code, val, stderr) = run_cli(&[
        "cam",
        build_out.join("carver_positive.stl").to_str().unwrap(),
        "--out-gcode",
        gcode_path.to_str().unwrap(),
        "--ball-radius-mm",
        "4.0",
    ]);
    assert_eq!(code, 0, "cam failed: {stderr}");
    assert_eq!(val["mandrel_collisions"], Value::from(0));
    assert!(gcode_path.is_file());

    // 8. compare
    let (code, val, stderr) = run_cli(&[
        "compare",
        demo_tt.join("sample_scan.stl").to_str().unwrap(),
        demo_tt.join("rectified_positive.stl").to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "compare failed: {stderr}");
    assert!(val["rmse_mm"].as_f64().is_some());

    // 9. gait
    let (code, val, stderr) = run_cli(&[
        "gait",
        root.join("examples/sample_gait.mot").to_str().unwrap(),
        "--side",
        "left",
        "--body-mass-kg",
        "80",
    ]);
    assert_eq!(code, 0, "gait failed: {stderr}");
    assert!(val["recommended_iso10328_force_n"].as_f64().unwrap() > 3000.0);

    let _ = fs::remove_dir_all(&tmp);
}

fn write_binary_stl(path: &Path, mesh: &TriMesh) {
    let bytes = try_write_binary_stl_bytes(mesh, "op-cli test mesh").expect("encode STL");
    fs::write(path, bytes).expect("write STL");
}

fn write_open_nonmanifold_stl(path: &Path) {
    let mesh = TriMesh::try_new(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(0.0, 10.0, 0.0),
        ],
        vec![[0, 1, 2]],
    )
    .expect("valid single-triangle mesh");
    write_binary_stl(path, &mesh);
}

#[test]
fn cli_compare_landmarks_json_and_csv_deterministic() {
    let tmp = std::env::temp_dir().join(format!("op_cli_compare_i2_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let base_case = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 18, 24, 42)
        .expect("synthetic TT limb");
    let shrunk = base_case
        .mesh
        .transformed(|v| Vec3::new(v.x * 0.95, v.y * 0.95, v.z));
    let axis = math3d::v_unit(Vec3::new(0.3, -0.5, 0.8), Vec3::new(0.0, 0.0, 1.0));
    let angle_rad = 45.0_f64.to_radians();
    let trans = Vec3::new(25.0, -18.0, 12.0);
    let xform = |v: Vec3| {
        math3d::v_add(
            math3d::rodrigues_rotate(v, axis, angle_rad, Vec3::default()),
            trans,
        )
    };
    let moved = shrunk.transformed(xform);

    let base_stl = tmp.join("baseline.stl");
    let fol_stl = tmp.join("followup.stl");
    write_binary_stl(&base_stl, &base_case.mesh);
    write_binary_stl(&fol_stl, &moved);

    let followup_lm: BTreeMap<String, Vec3> = base_case
        .landmark_coords
        .iter()
        .map(|(k, &v)| (k.clone(), xform(v)))
        .collect();
    let lm_path = tmp.join("landmarks.json");
    let lm_json = json!({
        "baseline": base_case.landmark_coords,
        "followup": followup_lm,
    });
    fs::write(&lm_path, serde_json::to_string_pretty(&lm_json).unwrap()).unwrap();

    let csv_a = tmp.join("deltas_a.csv");
    let csv_b = tmp.join("deltas_b.csv");
    let aligned_stl = tmp.join("aligned.stl");

    let (code_a, val_a, stderr_a) = run_cli(&[
        "compare",
        base_stl.to_str().unwrap(),
        fol_stl.to_str().unwrap(),
        "--landmarks-json",
        lm_path.to_str().unwrap(),
        "--out-csv",
        csv_a.to_str().unwrap(),
        "--out-stl",
        aligned_stl.to_str().unwrap(),
    ]);
    assert_eq!(code_a, 0, "compare --landmarks-json failed: {stderr_a}");
    assert_eq!(val_a["used_landmark_init"], Value::Bool(true));
    assert!(aligned_stl.is_file());
    assert!(csv_a.is_file());

    let vol_pct = val_a["volume_change_pct"].as_f64().unwrap();
    assert!(
        (vol_pct - (-9.75)).abs() < 1.0,
        "expected ~-9.75% volume change, got {vol_pct}"
    );
    let rows = val_a["circumference_deltas"].as_array().unwrap();
    assert!(
        rows.len() >= 15,
        "expected >= 15 10 mm rows, got {}",
        rows.len()
    );

    let (code_b, val_b, stderr_b) = run_cli(&[
        "compare",
        base_stl.to_str().unwrap(),
        fol_stl.to_str().unwrap(),
        "--landmarks-json",
        lm_path.to_str().unwrap(),
        "--out-csv",
        csv_b.to_str().unwrap(),
    ]);
    assert_eq!(code_b, 0, "repeat compare failed: {stderr_b}");
    assert_eq!(val_a["volume_change_pct"], val_b["volume_change_pct"]);
    assert_eq!(
        fs::read_to_string(&csv_a).unwrap(),
        fs::read_to_string(&csv_b).unwrap()
    );

    // Invalid/non-watertight STL geometry must exit non-zero with typed JSON error.
    let bad_stl = tmp.join("bad_open.stl");
    write_open_nonmanifold_stl(&bad_stl);
    let (err_code, err_val, _) = run_cli(&[
        "compare",
        base_stl.to_str().unwrap(),
        bad_stl.to_str().unwrap(),
    ]);
    assert_ne!(err_code, 0);
    assert_eq!(err_val["passed"], Value::Bool(false));
    assert_eq!(err_val["status"], Value::String("ERROR".to_string()));
    assert!(err_val["error"]["error_type"].as_str().is_some());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_hygiene_passes_and_rejects_trapped_void_and_invalid_geometry() {
    let tmp = std::env::temp_dir().join(format!("op_cli_hygiene_i2_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let tt = generate_transtibial_limb(160.0, 52.0, 34.0, 35.0, false, false, 20, 28, 42)
        .expect("synthetic TT limb");
    let scan_stl = tmp.join("tt_scan.stl");
    write_binary_stl(&scan_stl, &tt.mesh);

    let mut recipe = default_recipe_for_device("tt", &tt.landmark_coords);
    recipe.scan_sha256 = mesh_sha256_hex(&tt.mesh);
    let recipe_path = tmp.join("tt.oprecipe.json");
    fs::write(&recipe_path, recipe.to_json_pretty().unwrap()).unwrap();

    let (code_a, val_a, stderr_a) = run_cli(&[
        "hygiene",
        scan_stl.to_str().unwrap(),
        recipe_path.to_str().unwrap(),
        "--mode",
        "open_channel",
        "--topology",
        "gyroid",
        "--voxel-mm",
        "0.9",
    ]);
    assert_eq!(code_a, 0, "hygiene valid failed: {stderr_a}");
    assert_eq!(val_a["passed"], Value::Bool(true));
    assert_eq!(val_a["report"]["trapped_void_voxels"], Value::from(0));
    assert!(val_a["report"]["min_channel_diameter_mm"].as_f64().unwrap() >= 2.0);

    // Deterministic repeatability.
    let (code_b, val_b, _) = run_cli(&[
        "hygiene",
        scan_stl.to_str().unwrap(),
        recipe_path.to_str().unwrap(),
        "--mode",
        "open_channel",
        "--topology",
        "gyroid",
        "--voxel-mm",
        "0.9",
    ]);
    assert_eq!(code_b, 0);
    assert_eq!(
        val_a["report"]["interior_void_voxels"],
        val_b["report"]["interior_void_voxels"]
    );

    // Disabling flush flutes on membrane+gyroid traps pockets -> TrappedVoidDetected.
    let (trap_code, trap_val, _) = run_cli(&[
        "hygiene",
        scan_stl.to_str().unwrap(),
        "--mode",
        "membrane",
        "--topology",
        "gyroid",
        "--voxel-mm",
        "1.2",
        "--no-flush-flutes",
    ]);
    assert_ne!(trap_code, 0);
    assert_eq!(trap_val["passed"], Value::Bool(false));
    assert_eq!(
        trap_val["error"]["error_type"],
        Value::String("TrappedVoidDetected".to_string())
    );

    // Disabling drainage ports on membrane -> DrainageViolation.
    let (port_code, port_val, _) = run_cli(&[
        "hygiene",
        scan_stl.to_str().unwrap(),
        "--mode",
        "membrane",
        "--no-ports",
    ]);
    assert_ne!(port_code, 0);
    assert_eq!(port_val["passed"], Value::Bool(false));
    assert_eq!(
        port_val["error"]["error_type"],
        Value::String("DrainageViolation".to_string())
    );

    // Invalid geometry -> non-zero typed JSON error.
    let bad_stl = tmp.join("bad_open.stl");
    write_open_nonmanifold_stl(&bad_stl);
    let (bad_code, bad_val, _) = run_cli(&["hygiene", bad_stl.to_str().unwrap()]);
    assert_ne!(bad_code, 0);
    assert_eq!(bad_val["passed"], Value::Bool(false));
    assert_eq!(
        bad_val["error"]["error_type"],
        Value::String("NonManifoldMesh".to_string())
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_shims_batch_plate_3mf_and_invalid_geometry() {
    let tmp = std::env::temp_dir().join(format!("op_cli_shims_i2_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let tt = generate_transtibial_limb(175.0, 54.0, 34.0, 35.0, false, true, 16, 24, 77)
        .expect("synthetic TT limb");
    let scan_stl = tmp.join("tt_shims.stl");
    write_binary_stl(&scan_stl, &tt.mesh);

    let plate_a = tmp.join("shim_plate_a.3mf");
    let plate_b = tmp.join("shim_plate_b.3mf");

    let (code_a, val_a, stderr_a) = run_cli(&[
        "shims",
        scan_stl.to_str().unwrap(),
        "--out-3mf",
        plate_a.to_str().unwrap(),
        "--patch-center",
        "0,-45,-75",
        "--patch-radius-mm",
        "17.5",
        "--z-bounds",
        "-91,-59",
        "--target",
        "orcaslicer",
    ]);
    assert_eq!(code_a, 0, "shims failed: {stderr_a}");
    assert_eq!(val_a["passed"], Value::Bool(true));
    assert_eq!(val_a["parts"].as_array().unwrap().len(), 3);
    assert!(plate_a.is_file());

    let bytes_a = fs::read(&plate_a).unwrap();
    assert!(bytes_a.starts_with(b"PK\x03\x04"));
    let text_a = String::from_utf8_lossy(&bytes_a);
    assert!(text_a.contains("shim_1mm"));
    assert!(text_a.contains("shim_2mm"));
    assert!(text_a.contains("shim_3mm"));
    assert!(text_a.contains("undyed_natural"));
    assert!(text_a.contains("ISO 10993"));

    let (code_b, _, stderr_b) = run_cli(&[
        "shims",
        scan_stl.to_str().unwrap(),
        "--out-3mf",
        plate_b.to_str().unwrap(),
        "--patch-center",
        "0,-45,-75",
        "--patch-radius-mm",
        "17.5",
        "--z-bounds",
        "-91,-59",
        "--target",
        "orcaslicer",
    ]);
    assert_eq!(code_b, 0, "repeat shims failed: {stderr_b}");
    assert_eq!(bytes_a, fs::read(&plate_b).unwrap());

    // Undersized build plate -> DfmViolation(build_plate_overflow).
    let plate_small = tmp.join("shim_plate_small.3mf");
    let (ov_code, ov_val, _) = run_cli(&[
        "shims",
        scan_stl.to_str().unwrap(),
        "--out-3mf",
        plate_small.to_str().unwrap(),
        "--patch-center",
        "0,-45,-75",
        "--patch-radius-mm",
        "17.5",
        "--z-bounds",
        "-91,-59",
        "--plate-mm",
        "40,40",
    ]);
    assert_ne!(ov_code, 0);
    assert_eq!(ov_val["passed"], Value::Bool(false));
    assert_eq!(
        ov_val["error"]["error_type"],
        Value::String("DfmViolation".to_string())
    );
    assert_eq!(
        ov_val["error"]["rule"],
        Value::String("build_plate_overflow".to_string())
    );

    // Invalid STL -> non-zero typed JSON error.
    let bad_stl = tmp.join("bad_open.stl");
    write_open_nonmanifold_stl(&bad_stl);
    let (bad_code, bad_val, _) = run_cli(&[
        "shims",
        bad_stl.to_str().unwrap(),
        "--out-3mf",
        plate_small.to_str().unwrap(),
    ]);
    assert_ne!(bad_code, 0);
    assert_eq!(bad_val["passed"], Value::Bool(false));
    assert_eq!(
        bad_val["error"]["error_type"],
        Value::String("NonManifoldMesh".to_string())
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_splint_3mf_dfm_and_invalid_geometry() {
    let tmp = std::env::temp_dir().join(format!("op_cli_splint_i2_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let splint_a = tmp.join("splint_a.3mf");
    let splint_b = tmp.join("splint_b.3mf");
    let dfm_json = tmp.join("splint_dfm.json");
    let splint_stl = tmp.join("splint_mesh.stl");

    let (code_a, val_a, stderr_a) = run_cli(&[
        "splint",
        "--out-3mf",
        splint_a.to_str().unwrap(),
        "--out-dfm-json",
        dfm_json.to_str().unwrap(),
        "--out-stl",
        splint_stl.to_str().unwrap(),
        "--side",
        "left",
        "--material",
        "petg",
        "--pattern",
        "voronoi",
        "--voxel-mm",
        "1.2",
        "--seed",
        "42",
    ]);
    assert_eq!(code_a, 0, "splint failed: {stderr_a}");
    assert_eq!(val_a["passed"], Value::Bool(true));
    assert_eq!(val_a["dfm_report"]["passed"], Value::Bool(true));
    assert!(splint_a.is_file());
    assert!(dfm_json.is_file());
    assert!(splint_stl.is_file());

    let bytes_a = fs::read(&splint_a).unwrap();
    assert!(bytes_a.starts_with(b"PK\x03\x04"));
    let text_a = String::from_utf8_lossy(&bytes_a);
    assert!(text_a.contains("PETG"));
    assert!(text_a.contains("undyed_natural"));
    assert!(text_a.contains("ISO 10993"));

    let dfm_parsed: Value = serde_json::from_str(&fs::read_to_string(&dfm_json).unwrap()).unwrap();
    assert_eq!(dfm_parsed["passed"], Value::Bool(true));

    // Deterministic repeatability with identical seed (skipping redundant debug DFM pass).
    let (code_b, _, stderr_b) = run_cli(&[
        "splint",
        "--out-3mf",
        splint_b.to_str().unwrap(),
        "--side",
        "left",
        "--material",
        "petg",
        "--pattern",
        "voronoi",
        "--voxel-mm",
        "1.2",
        "--no-dfm",
        "--seed",
        "42",
    ]);
    assert_eq!(code_b, 0, "repeat splint failed: {stderr_b}");
    assert_eq!(bytes_a, fs::read(&splint_b).unwrap());

    // Invalid forearm STL -> non-zero typed JSON error.
    let bad_stl = tmp.join("bad_forearm.stl");
    write_open_nonmanifold_stl(&bad_stl);
    let bad_3mf = tmp.join("bad_splint.3mf");
    let (bad_code, bad_val, _) = run_cli(&[
        "splint",
        bad_stl.to_str().unwrap(),
        "--out-3mf",
        bad_3mf.to_str().unwrap(),
    ]);
    assert_ne!(bad_code, 0);
    assert_eq!(bad_val["passed"], Value::Bool(false));
    assert!(bad_val["error"]["error_type"].as_str().is_some());

    let _ = fs::remove_dir_all(&tmp);
}
