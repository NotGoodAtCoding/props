//! Normalize external OpenLimbTT / OpenLimbTF benchmark STLs to clinical millimeters.
//!
//! Note: OpenLimbTT and OpenLimbTF are licensed under CC-BY-SA 4.0 / CC-BY 4.0 by the
//! University of Southampton ABEL group and are NOT vendored into this repository.
//!
//! Usage (offline normalization of local STLs):
//!   cargo run -p op-rectify --release --example normalize_openlimb -- \
//!     --input ./raw_openlimb --out-dir ./normalized_tt --target-length-mm 180
//!
//! Usage (online git clone + normalization):
//!   cargo run -p op-rectify --release --example normalize_openlimb -- \
//!     --clone tt --dest ./data_external --target-length-mm 180

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use op_core::{read_stl_bytes, try_write_binary_stl_bytes, OpError, OpResult, Vec3};
use op_rectify::repair_scan_mesh;

const HELP: &str = "\
normalize_openlimb: Normalize OpenLimbTT / OpenLimbTF benchmark STLs to clinical millimeters

USAGE:
  cargo run -p op-rectify --release --example normalize_openlimb -- --input <STL_OR_DIR> --out-dir <DIR> [--target-length-mm 180]
  cargo run -p op-rectify --release --example normalize_openlimb -- --clone <tt|tf|both> --dest <DIR> [--target-length-mm 180]

OPTIONS:
  --input <PATH>           Local .stl file or directory of .stl files to normalize offline
  --out-dir <DIR>          Output directory for normalized binary STLs
  --clone <tt|tf|both>     Clone ABEL OpenLimb repositories online and normalize up to 10 STLs each
  --dest <DIR>             Destination workspace for --clone mode (default: ./data_external)
  --target-length-mm <F64> Target axial limb length in mm when input spans < 10 units (default: 180.0)
";

fn normalize_openlimb_stl(src: &Path, dst: &Path, target_length_mm: f64) -> OpResult<()> {
    if !target_length_mm.is_finite() || target_length_mm <= 20.0 {
        return Err(OpError::invalid_parameter(
            "--target-length-mm",
            "target length must be finite and > 20 mm",
        ));
    }
    let bytes = fs::read(src)
        .map_err(|e| OpError::Serialization(format!("failed to read '{}': {e}", src.display())))?;
    let raw = read_stl_bytes(&bytes, 1e-6)?;
    let (bmin, bmax) = raw.bounds();
    let z_span = (bmax.z - bmin.z).max(1e-6);
    let scale = if z_span < 10.0 {
        target_length_mm / z_span
    } else {
        1.0
    };
    let scaled = raw.transformed(|p| {
        Vec3::new(p.x * scale, p.y * scale, (p.z - bmax.z) * scale)
    });
    let (repaired, _) = repair_scan_mesh(&scaled, 1e-4, false, true, 0.05)?;
    let out_bytes = try_write_binary_stl_bytes(&repaired, "op-rectify normalized openlimb")?;
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            OpError::Serialization(format!(
                "failed to create output directory '{}': {e}",
                parent.display()
            ))
        })?;
    }
    fs::write(dst, out_bytes)
        .map_err(|e| OpError::Serialization(format!("failed to write '{}': {e}", dst.display())))
}

fn collect_stls(dir: &Path, out: &mut Vec<PathBuf>) -> OpResult<()> {
    let entries = fs::read_dir(dir).map_err(|e| {
        OpError::Serialization(format!("failed to read directory '{}': {e}", dir.display()))
    })?;
    for entry in entries {
        let entry = entry.map_err(|e| OpError::Serialization(e.to_string()))?;
        let path = entry.path();
        if path.is_dir() {
            collect_stls(&path, out)?;
        } else if path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("stl"))
        {
            out.push(path);
        }
    }
    Ok(())
}

fn run() -> OpResult<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{HELP}");
        return Ok(());
    }

    let mut input: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut clone_ds: Option<String> = None;
    let mut dest = PathBuf::from("./data_external");
    let mut target_length_mm = 180.0_f64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => {
                i += 1;
                input = Some(PathBuf::from(args.get(i).ok_or_else(|| {
                    OpError::invalid_parameter("--input", "missing path after --input")
                })?));
            }
            "--out-dir" => {
                i += 1;
                out_dir = Some(PathBuf::from(args.get(i).ok_or_else(|| {
                    OpError::invalid_parameter("--out-dir", "missing path after --out-dir")
                })?));
            }
            "--clone" => {
                i += 1;
                clone_ds = Some(
                    args.get(i)
                        .ok_or_else(|| {
                            OpError::invalid_parameter("--clone", "missing value after --clone")
                        })?
                        .clone(),
                );
            }
            "--dest" => {
                i += 1;
                dest = PathBuf::from(args.get(i).ok_or_else(|| {
                    OpError::invalid_parameter("--dest", "missing path after --dest")
                })?);
            }
            "--target-length-mm" => {
                i += 1;
                let raw = args.get(i).ok_or_else(|| {
                    OpError::invalid_parameter(
                        "--target-length-mm",
                        "missing float after --target-length-mm",
                    )
                })?;
                target_length_mm = raw.parse::<f64>().map_err(|_| {
                    OpError::invalid_parameter("--target-length-mm", "expected numeric value")
                })?;
            }
            other => {
                return Err(OpError::invalid_parameter(
                    "args",
                    format!("unknown option '{other}'"),
                ));
            }
        }
        i += 1;
    }

    if let Some(in_path) = input {
        let out_root = out_dir.ok_or_else(|| {
            OpError::invalid_parameter("--out-dir", "--input requires --out-dir")
        })?;
        fs::create_dir_all(&out_root)
            .map_err(|e| OpError::Serialization(format!("mkdir '{}': {e}", out_root.display())))?;
        let mut files = Vec::new();
        if in_path.is_file() {
            files.push(in_path);
        } else if in_path.is_dir() {
            collect_stls(&in_path, &mut files)?;
            files.sort();
        } else {
            return Err(OpError::invalid_parameter(
                "--input",
                format!("input path does not exist: '{}'", in_path.display()),
            ));
        }
        for src in files {
            let fname = src
                .file_name()
                .ok_or_else(|| OpError::InvalidGeometry("STL path has no file name".to_string()))?;
            let dst = out_root.join(fname);
            normalize_openlimb_stl(&src, &dst, target_length_mm)?;
            println!("Normalized {} -> {}", src.display(), dst.display());
        }
        return Ok(());
    }

    if let Some(ds) = clone_ds {
        let keys: &[&str] = match ds.as_str() {
            "tt" => &["tt"],
            "tf" => &["tf"],
            "both" => &["tt", "tf"],
            other => {
                return Err(OpError::invalid_parameter(
                    "--clone",
                    format!("expected 'tt', 'tf', or 'both' (got '{other}')"),
                ));
            }
        };
        fs::create_dir_all(&dest)
            .map_err(|e| OpError::Serialization(format!("mkdir '{}': {e}", dest.display())))?;
        for &key in keys {
            let upper = key.to_ascii_uppercase();
            let repo_dir = dest.join(format!("OpenLimb{upper}"));
            if !repo_dir.exists() {
                let url = format!("https://github.com/abel-research/OpenLimb{upper}.git");
                let status = Command::new("git")
                    .args(["clone", "--depth", "1", &url])
                    .arg(&repo_dir)
                    .status()
                    .map_err(|e| OpError::Serialization(format!("failed to launch git: {e}")))?;
                if !status.success() {
                    return Err(OpError::Serialization(format!(
                        "git clone failed with status {status}"
                    )));
                }
            }
            let norm_dir = dest.join(format!("normalized_{key}"));
            let mut stls = Vec::new();
            collect_stls(&repo_dir, &mut stls)?;
            stls.sort();
            for src in stls.into_iter().take(10) {
                let fname = src.file_name().unwrap();
                let dst = norm_dir.join(fname);
                normalize_openlimb_stl(&src, &dst, target_length_mm)?;
                println!("Normalized {} -> {}", src.display(), dst.display());
            }
        }
        return Ok(());
    }

    Err(OpError::invalid_parameter(
        "args",
        "specify either --input <PATH> --out-dir <DIR> or --clone <tt|tf|both>",
    ))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
