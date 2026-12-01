//! Implicit multi-topology lattice liner demo (`op-lattice` + `op-rectify`).
//!
//! Synthesizes a blended Gyroid / OffsetDiamond / ReEntrantAuxetic TPU liner over a synthetic
//! transtibial residual limb with washable distal drainage ports and liner/socket mating features.
//!
//! Run:
//!   cargo run -p op-lattice --release --example lattice_liner_demo
//!   cargo run -p op-lattice --release --example lattice_liner_demo -- --out-dir ./demo_rust_lattice
//!   cargo run -p op-lattice --release --example lattice_liner_demo -- --high-res --out-dir ./demo_rust_lattice

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use nalgebra::Point3;
use op_core::{try_write_binary_stl_bytes, LinerSocketInterface, OpError, OpResult};
use op_lattice::{
    mesh_field, verify_open_drainage, ClinicalHeuristicField, ClinicalLandmarks, DrainagePort,
    HygieneSkinConfig, HygieneSkinLiner, MatedLinerField, MatingFeatureConfig, MesherConfig,
};
use op_rectify::{build_coupled_liner_socket_sdfs, generate_transtibial_limb, SdfGrid};

const SEED: u64 = 42;
const LINER_THICKNESS_MM: f64 = 6.0;

struct CliArgs {
    out_dir: Option<PathBuf>,
    high_res: bool,
}

fn parse_args() -> OpResult<CliArgs> {
    let mut out_dir = None;
    let mut high_res = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out-dir" => {
                let dir = args.next().ok_or_else(|| {
                    OpError::invalid_parameter("--out-dir", "expected directory path after --out-dir")
                })?;
                out_dir = Some(PathBuf::from(dir));
            }
            "--high-res" => high_res = true,
            other => {
                return Err(OpError::invalid_parameter(
                    "cli_arg",
                    format!("unknown flag {other:?}; supported: --out-dir <DIR>, --high-res"),
                ));
            }
        }
    }
    Ok(CliArgs { out_dir, high_res })
}

fn run() -> OpResult<()> {
    let args = parse_args()?;
    let case = generate_transtibial_limb(160.0, 52.0, 34.0, 35.0, false, false, 28, 40, SEED)?;
    let landmarks = ClinicalLandmarks::from_map(&case.landmark_coords)?;
    let iface = LinerSocketInterface::default();
    let coupled = build_coupled_liner_socket_sdfs(&case.mesh, LINER_THICKNESS_MM, &iface)?;

    let distal_apex = landmarks
        .distal_end
        .ok_or_else(|| OpError::InvalidGeometry("missing distal_end landmark".to_string()))?;
    let (bmin, bmax) = coupled.limb_sdf.bounds();
    let z_min = distal_apex.z - 12.0;
    // Preview mode meshes a distal-to-mid-shaft band by default so interactive runs stay fast;
    // pass --high-res for 0.5 mm FFF resolution.
    let z_max = if args.high_res {
        15.0_f64.min(bmax.z - 5.0)
    } else {
        (distal_apex.z + 55.0).min(bmax.z - 5.0)
    };

    let limb_grid = Arc::new(SdfGrid::from_field(
        &*coupled.limb_sdf,
        Point3::new(bmin.x - 10.0, bmin.y - 10.0, z_min - 4.0),
        Point3::new(bmax.x + 10.0, bmax.y + 10.0, z_max + 4.0),
        2.0,
    )?);

    // Build landmark-driven clinical heuristic blending Gyroid / OffsetDiamond / Auxetic.
    let heuristic = ClinicalHeuristicField::from_landmarks(landmarks)?;
    let blended = heuristic.build_blended_lattice()?;

    let central_drain = DrainagePort::new(
        Point3::new(
            distal_apex.x,
            distal_apex.y,
            distal_apex.z + LINER_THICKNESS_MM + 8.0,
        ),
        Point3::new(
            distal_apex.x,
            distal_apex.y,
            distal_apex.z - LINER_THICKNESS_MM - 10.0,
        ),
        3.5,
    )?;
    let mut skin_cfg = HygieneSkinConfig::membrane_with_distal_ports(distal_apex, LINER_THICKNESS_MM)?
        .with_drainage_ports(vec![central_drain])?
        .with_skin_thicknesses(1.2, 1.2)?
        .with_z_bounds(z_min, z_max)?;
    skin_cfg.skin_fillet_mm = 1.15;

    let hygiene = HygieneSkinLiner::new(Arc::clone(&limb_grid), blended, skin_cfg.clone())?;
    let box_min = Point3::new(bmin.x - 8.0, bmin.y - 8.0, z_min);
    let box_max = Point3::new(bmax.x + 8.0, bmax.y + 8.0, z_max);

    let drain_report = verify_open_drainage(
        &hygiene,
        &*limb_grid,
        LINER_THICKNESS_MM,
        &skin_cfg.drainage_ports,
        box_min,
        box_max,
        0.8,
    )?;
    println!(
        "[1/2] Open-drainage check: trapped_void_voxels={}, drained_void_voxels={}",
        drain_report.trapped_void_voxels, drain_report.drained_void_voxels
    );

    let mating_cfg =
        MatingFeatureConfig::for_limb_bounds(iface, LINER_THICKNESS_MM, distal_apex, z_max)?;
    let mated_liner = MatedLinerField::new(hygiene, mating_cfg)?;

    let mesher_cfg = if args.high_res {
        MesherConfig::native_high_res()
    } else {
        MesherConfig::wasm_preview()
    };
    let t0 = Instant::now();
    let liner_mesh = mesh_field(&mated_liner, box_min, box_max, mesher_cfg.clone())?;
    let elapsed = t0.elapsed().as_secs_f64();
    liner_mesh.ensure_watertight_manifold()?;
    println!(
        "[2/2] Meshed blended TPU liner at {:.2} mm pitch in {elapsed:.2}s: {} verts, {} tris, vol={:.1} cm^3",
        mesher_cfg.voxel_size_mm,
        liner_mesh.vertices.len(),
        liner_mesh.faces.len(),
        liner_mesh.signed_volume() * 1e-3
    );

    if let Some(dir) = args.out_dir {
        std::fs::create_dir_all(&dir)?;
        let out_path = dir.join("liner_lattice.stl");
        std::fs::write(
            &out_path,
            try_write_binary_stl_bytes(&liner_mesh, "op-lattice demo liner")?,
        )?;
        println!("Saved liner STL to {}", out_path.display());
    }

    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("lattice_liner_demo error: {err}");
        std::process::exit(1);
    }
}
