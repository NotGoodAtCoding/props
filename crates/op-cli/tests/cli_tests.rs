use std::fs;
use std::path::PathBuf;
use std::process::Command;

use serde_json::Value;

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
        root.join("examples/tt_socket.oprecipe.json").to_str().unwrap(),
        root.join("examples/tt_socket_v2.oprecipe.json").to_str().unwrap(),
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
