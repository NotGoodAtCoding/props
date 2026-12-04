//! Headless CLI for `props` O&P CAD/CAM workflows (mm, N, MPa; right-handed +Z proximal).

mod commands;
mod io;
mod pipeline;

use std::env;
use std::process::ExitCode;

use op_core::{OpError, OpResult};

use commands::{
    cmd_build, cmd_cam, cmd_compare, cmd_demo, cmd_diff, cmd_gait, cmd_hygiene, cmd_lint, cmd_qa,
    cmd_shims, cmd_splint,
};
use io::CliOutput;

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
  compare   Rigidly align two scans via 3D/landmark-weighted ICP, volume Delta V, and 10 mm deltas
  gait      Parse OpenSim/OpenCap .mot kinematics for asymmetry and ISO 10328 load sizing
  hygiene   Run sparse 0.5 mm brick flood-fill & hydraulic pore check on a washable liner
  shims     Generate 1/2/3 mm embossed snap-in volume shim kit on a single batch-plate .3mf
  splint    Generate open-lattice forearm/wrist splint .3mf and zero-support FFF DFM report

Run `op-cli <COMMAND> --help` for subcommand options and examples.
";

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
        "hygiene" => cmd_hygiene(rest),
        "shims" => cmd_shims(rest),
        "splint" => cmd_splint(rest),
        other => Err(OpError::invalid_parameter(
            "command",
            format!("unknown command '{other}'. Run `op-cli --help` for usage."),
        )),
    }
}

fn op_error_to_json(err: &OpError) -> serde_json::Value {
    match err {
        OpError::InvalidParameter { name, reason } => serde_json::json!({
            "error_type": "InvalidParameter",
            "name": name,
            "reason": reason,
            "message": err.to_string(),
        }),
        OpError::InvalidGeometry(detail) => serde_json::json!({
            "error_type": "InvalidGeometry",
            "detail": detail,
            "message": err.to_string(),
        }),
        OpError::NonManifoldMesh(detail) => serde_json::json!({
            "error_type": "NonManifoldMesh",
            "detail": detail,
            "message": err.to_string(),
        }),
        OpError::BooleanFailed(detail) => serde_json::json!({
            "error_type": "BooleanFailed",
            "detail": detail,
            "message": err.to_string(),
        }),
        OpError::SdfError(detail) => serde_json::json!({
            "error_type": "SdfError",
            "detail": detail,
            "message": err.to_string(),
        }),
        OpError::DfmViolation { rule, detail } => serde_json::json!({
            "error_type": "DfmViolation",
            "rule": rule,
            "detail": detail,
            "message": err.to_string(),
        }),
        OpError::DrainageViolation(detail) => serde_json::json!({
            "error_type": "DrainageViolation",
            "detail": detail,
            "message": err.to_string(),
        }),
        OpError::TrappedVoidDetected {
            trapped_voxels,
            component_count,
            voxel_size_mm,
            detail,
        } => serde_json::json!({
            "error_type": "TrappedVoidDetected",
            "trapped_voxels": trapped_voxels,
            "component_count": component_count,
            "voxel_size_mm": voxel_size_mm,
            "detail": detail,
            "message": err.to_string(),
        }),
        OpError::InvertedElement {
            element_id,
            jacobian,
        } => serde_json::json!({
            "error_type": "InvertedElement",
            "element_id": element_id,
            "jacobian": jacobian,
            "message": err.to_string(),
        }),
        OpError::SolverDidNotConverge {
            solver,
            iterations,
            residual,
            reason,
        } => serde_json::json!({
            "error_type": "SolverDidNotConverge",
            "solver": solver,
            "iterations": iterations,
            "residual": residual,
            "reason": reason,
            "message": err.to_string(),
        }),
        OpError::InvalidRecipe(detail) => serde_json::json!({
            "error_type": "InvalidRecipe",
            "detail": detail,
            "message": err.to_string(),
        }),
        OpError::Serialization(detail) => serde_json::json!({
            "error_type": "Serialization",
            "detail": detail,
            "message": err.to_string(),
        }),
        OpError::Io(io_err) => serde_json::json!({
            "error_type": "Io",
            "detail": io_err.to_string(),
            "message": err.to_string(),
        }),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(Some(out)) => match serde_json::to_string_pretty(&out.json) {
            Ok(rendered) => {
                println!("{rendered}");
                if out.passed {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                }
            }
            Err(err) => {
                eprintln!("error: failed to serialize CLI output: {err}");
                ExitCode::FAILURE
            }
        },
        Ok(None) => ExitCode::SUCCESS,
        Err(err) => {
            let payload = serde_json::json!({
                "status": "ERROR",
                "passed": false,
                "error": op_error_to_json(&err),
            });
            if let Ok(rendered) = serde_json::to_string_pretty(&payload) {
                println!("{rendered}");
            }
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
