//! Pure-Rust WebAssembly clinical O&P geometry, rectification, shelling, and dual-CAM kernel.

pub use op_core::{math3d, mesh, OpError, OpResult};
pub use op_mfg::{carver_cam, export_3mf, linter};
pub use op_rectify::{recipe, rectify, repair, scan_qa, shell, synthetic};

#[cfg(feature = "openapi")]
pub mod openapi;
pub mod session;
pub mod wasm_api;

pub use crate::session::WorkstationKernel;
pub use crate::wasm_api::OpCoreWasm;
