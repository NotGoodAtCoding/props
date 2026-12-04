//! File I/O, CLI argument helpers, and structured JSON output types for `op-cli`.

use std::fs;
use std::path::Path;

use op_core::{read_stl_bytes, try_write_binary_stl_bytes, OpError, OpResult, TriMesh};
use op_mfg::SlicerTarget;
use serde_json::Value;

pub(crate) struct CliOutput {
    pub(crate) json: Value,
    pub(crate) passed: bool,
}

pub(crate) fn io_err(err: std::io::Error, msg: impl Into<String>) -> OpError {
    OpError::Io(std::io::Error::new(
        err.kind(),
        format!("{}: {err}", msg.into()),
    ))
}

pub(crate) fn read_stl_file(path: &Path) -> OpResult<TriMesh> {
    let bytes =
        fs::read(path).map_err(|e| io_err(e, format!("failed to read STL '{}'", path.display())))?;
    read_stl_bytes(&bytes, 1e-5)
}

pub(crate) fn write_stl_file(path: &Path, mesh: &TriMesh, header: &str) -> OpResult<()> {
    let bytes = try_write_binary_stl_bytes(mesh, header)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                io_err(e, format!("failed to create directory '{}'", parent.display()))
            })?;
        }
    }
    fs::write(path, bytes)
        .map_err(|e| io_err(e, format!("failed to write STL '{}'", path.display())))
}

pub(crate) fn write_text_file(path: &Path, text: &str) -> OpResult<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                io_err(e, format!("failed to create directory '{}'", parent.display()))
            })?;
        }
    }
    fs::write(path, text.as_bytes())
        .map_err(|e| io_err(e, format!("failed to write '{}'", path.display())))
}

pub(crate) fn parse_target(raw: &str) -> OpResult<SlicerTarget> {
    SlicerTarget::from_str_name(raw)
}

pub(crate) fn next_flag_value<'a>(
    args: &'a [String],
    i: &mut usize,
    flag: &str,
) -> OpResult<&'a str> {
    if *i + 1 >= args.len() {
        return Err(OpError::invalid_parameter(
            flag,
            format!("missing value after '{flag}'"),
        ));
    }
    *i += 1;
    Ok(args[*i].as_str())
}
