//! Pure-Rust O&P additive and subtractive manufacturing module.
//!
//! Provides:
//! - [`dfm`]: FFF Design-for-Manufacturing gatekeeper (watertight manifoldness, single connected
//!   component, overhang limits, minimum strut/wall thickness, open drainage connectivity, and
//!   ISO 10328 rigid socket distal wall / pyramid mount thickness safeguards).
//! - [`hygiene`]: Interval-pruned sparse `8x8x8` bit-packed brick SDF flushability and
//!   3D squared-EDT hydraulic pore diameter validator (`>= 2.0 mm` open channels).
//! - [`export_3mf`]: Slicer-ready `.3mf` archive generator (`orcaslicer` / `prusaslicer`) with
//!   dual-part `patient_liner_tpu.3mf` and `patient_socket_rigid.3mf` profile metadata.
//! - [`linter`]: Pre-print safety linter and pure-Rust PDF-1.4 / Markdown / JSON fabrication dossier.
//! - [`carver_cam`]: 4-axis rotary CNC foam-carver G-code generator and stock-removal verifier.

pub(crate) mod bvh;
pub mod carver_cam;
pub mod dfm;
pub mod export_3mf;
pub mod hygiene;
pub mod linter;

pub use carver_cam::{
    generate_4axis_gcode_and_simulate, try_generate_4axis_gcode_and_simulate, CarverCamResult,
};
pub use dfm::{
    fit_drainage_voxel_mm, validate_fff_part, DfmReport, FffDfmConfig, PartRole,
};
pub use export_3mf::{
    export_3mf_bytes, export_batch_plate_3mf_bytes, export_dual_part_3mf, export_part_3mf_bytes,
    orient_shim_for_print_plate, orient_shim_with_normal, pack_parts_on_plate, BatchPlatePart,
    DualPart3mfBundle, LinerMaterialProfile, PackedPlatePart, PigmentPolicy, PrintProfileMetadata,
    SeamPosition, SlicerTarget, SocketMaterialProfile, DEFAULT_SKIN_SAFE_BIOCOMPATIBILITY_STANDARD,
    SUBTENDED_ARC_CONVEX_DOWN_MAX_DEG,
};
pub use hygiene::{validate_sdf_flushability, FlushabilityConfig, FlushabilityReport};
pub use linter::{
    estimate_min_wall_thickness_mm, export_fabrication_dossier_bundle,
    export_fabrication_dossier_pdf_bytes, lint_device, LintReport,
};
