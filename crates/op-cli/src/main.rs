//! Headless CLI for `props` O&P CAD/CAM workflows (mm, N, MPa; right-handed +Z proximal).

mod commands;
mod io;
mod pipeline;

use std::env;
use std::process::ExitCode;

use op_core::{OpError, OpResult};

use commands::{
    cmd_build, cmd_cam, cmd_compare, cmd_demo, cmd_diff, cmd_gait, cmd_lint, cmd_qa,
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
  compare   Rigidly align two scans via 3D ICP and report RMSE + limb volume change
  gait      Parse OpenSim/OpenCap .mot kinematics for asymmetry and ISO 10328 load sizing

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
        other => Err(OpError::invalid_parameter(
            "command",
            format!("unknown command '{other}'. Run `op-cli --help` for usage."),
        )),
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
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
