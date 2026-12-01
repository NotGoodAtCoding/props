//! Stage 1 clinical O&P demo: synthetic TT scan QA, non-destructive `.oprecipe.json`
//! rectification, revision diffing, watertight socket shelling, and CNC carver positive export.
//!
//! Run:
//!   cargo run -p op-rectify --release --example rectify_and_shell
//!   cargo run -p op-rectify --release --example rectify_and_shell -- --out-dir ./demo_rust_stage1

use std::collections::BTreeMap;
use std::path::PathBuf;

use op_core::{math3d, try_write_binary_stl_bytes, OpError, OpResult, TriMesh, Vec3};
use op_rectify::{
    apply_recipe, build_tt_socket_shell, default_recipe_for_device, diff_recipes,
    export_carver_positive, generate_transtibial_limb, run_scan_qa,
};

const SEED: u64 = 42;

fn parse_out_dir() -> OpResult<Option<PathBuf>> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--out-dir" {
            let dir = args.next().ok_or_else(|| {
                OpError::invalid_parameter("--out-dir", "expected directory path after --out-dir")
            })?;
            return Ok(Some(PathBuf::from(dir)));
        }
    }
    Ok(None)
}

fn remap_landmarks(
    indices: &BTreeMap<String, usize>,
    raw: &TriMesh,
    aligned: &TriMesh,
    fallback: &BTreeMap<String, Vec3>,
) -> BTreeMap<String, Vec3> {
    if aligned.vertices.len() == raw.vertices.len() {
        indices
            .iter()
            .map(|(k, &idx)| (k.clone(), aligned.vertices[idx]))
            .collect()
    } else {
        fallback.clone()
    }
}

fn run() -> OpResult<()> {
    let out_dir = parse_out_dir()?;

    // 1. Generate deterministic synthetic transtibial residual limb (mm, Z-up).
    let case = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 44, 64, SEED)?;
    println!(
        "[1/4] Generated synthetic TT scan: {} vertices, {} faces (seed={SEED})",
        case.mesh.vertices.len(),
        case.mesh.faces.len()
    );

    // 2. Chairside Scan QA & 20 mm taut-tape circumference slicing.
    let (aligned, qa) = run_scan_qa(
        &case.mesh,
        case.landmark_coords.get("mpt").copied(),
        case.landmark_coords.get("distal_end").copied(),
    )?;
    println!(
        "[2/4] Scan QA status={} | floaters_removed={} | slices={}",
        qa.status,
        qa.floater_components_removed,
        qa.slices.len()
    );
    for slice in qa.slices.iter().take(4) {
        println!(
            "      z={:>6.1} mm -> taut_circ={:>6.1} mm, area={:>7.1} mm^2",
            slice.z_mm, slice.taut_circumference_mm, slice.hull_area_mm2
        );
    }

    // 3. Non-destructive M_0 rectification (v1 -> v2) and structured recipe diff.
    let landmarks = remap_landmarks(&case.landmarks, &case.mesh, &aligned, &case.landmark_coords);
    let recipe_v1 = default_recipe_for_device("tt", &landmarks);
    let res_v1 = apply_recipe(&aligned, &recipe_v1)?;

    let mut recipe_v2 = recipe_v1.clone();
    recipe_v2.upsert_operation(serde_json::json!({
        "op": "global_compression",
        "id": "glob",
        "z_range_mm": [-220.0, 42.0],
        "percent": -1.5,
        "transition_mm": 20.0
    }))?;
    recipe_v2.upsert_operation(serde_json::json!({
        "op": "landmark_relief",
        "id": "fib",
        "landmark": "fibular_head",
        "offset_mm": 5.5,
        "radius_mm": 24.0
    }))?;
    let res_v2 = apply_recipe(&aligned, &recipe_v2)?;
    let diff = diff_recipes(&recipe_v1, &recipe_v2);
    let max_delta_v1_v2 = res_v1
        .rectified_mesh
        .vertices
        .iter()
        .zip(&res_v2.rectified_mesh.vertices)
        .map(|(&a, &b)| math3d::v_dist(a, b))
        .fold(0.0_f64, f64::max);
    println!(
        "[3/4] Applied v1 & v2 recipes in M_0 | diff keys={:?} | max v1->v2 vertex delta={max_delta_v1_v2:.2} mm",
        diff.keys().collect::<Vec<_>>()
    );

    // 4. Watertight contoured TT socket shell & CNC foam-carver positive.
    let trim_z = recipe_v2.shell_f64("proximal_trim_z_mm", 38.0);
    let trimline = recipe_v2.shell.get("trimline");
    let shell = build_tt_socket_shell(
        &res_v2.rectified_mesh,
        recipe_v2.shell_f64("wall_distal_mm", 4.5),
        recipe_v2.shell_f64("wall_proximal_mm", 2.5),
        recipe_v2.alignment_f64("flexion_deg", 5.0),
        recipe_v2.alignment_f64("adduction_deg", 5.0),
        Some(trim_z),
        trimline,
    )?;
    shell.shell_mesh.ensure_watertight_manifold()?;

    let carver = export_carver_positive(
        &res_v2.rectified_mesh,
        12.0,
        40.0,
        12.7,
        95.0,
        Some(trim_z),
        trimline,
    )?;
    carver.positive_mesh.ensure_watertight_manifold()?;
    println!(
        "[4/4] Built watertight shell ({} tris, {:.1} cm^3) & carver positive ({} tris)",
        shell.shell_mesh.faces.len(),
        shell.shell_mesh.signed_volume() * 1e-3,
        carver.positive_mesh.faces.len()
    );

    if let Some(dir) = out_dir {
        std::fs::create_dir_all(&dir)?;
        std::fs::write(
            dir.join("sample_scan.stl"),
            try_write_binary_stl_bytes(&aligned, "op-rectify sample_scan")?,
        )?;
        std::fs::write(
            dir.join("rectified_positive.stl"),
            try_write_binary_stl_bytes(&res_v2.rectified_mesh, "op-rectify rectified_positive")?,
        )?;
        std::fs::write(
            dir.join("device_shell.stl"),
            try_write_binary_stl_bytes(&shell.shell_mesh, "op-rectify device_shell")?,
        )?;
        std::fs::write(
            dir.join("carver_positive.stl"),
            try_write_binary_stl_bytes(&carver.positive_mesh, "op-rectify carver_positive")?,
        )?;
        std::fs::write(
            dir.join("recipe_v2.oprecipe.json"),
            recipe_v2.to_json_pretty()? + "\n",
        )?;
        println!("Saved Stage 1 artifacts to {}", dir.display());
    }

    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("rectify_and_shell error: {err}");
        std::process::exit(1);
    }
}
