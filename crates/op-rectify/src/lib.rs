//! Stage 1 clinical O&P geometry kernel: scan QA, mesh repair, non-destructive rectification,
//! procedural anatomical generators, and watertight socket/AFO shelling.

pub mod annotations;
pub mod brim;
pub mod gait_bridge;
pub mod metrology;
pub mod patch;
pub mod recipe;
pub mod rectify;
pub mod repair;
pub mod scan_qa;
#[cfg(feature = "sdf")]
pub mod sdf;
pub mod shell;
pub mod synthetic;

pub use annotations::{
    annotation_operation_id, apply_annotation_suggestion, collect_density_overrides,
    deterministic_modifier_id, remove_annotation_suggestion, suggest_action_for_annotation,
    SuggestedAdjustment, RECOMMENDED_SHIM_THICKNESSES_MM,
};
pub use brim::{
    estimate_trimline_center_xy, vec3_slice_to_points, BrimDistanceField, BrimTargetTopology,
    BrimWeightField, ComfortBrimSpec, FlexionSectorField, FlexionSectorTag, MeshBrimDistances,
    TrimlineCurve, MAX_BRIM_DENSITY, MAX_FLARE_MM, MAX_TRANSITION_BAND_MM, MIN_BRIM_DENSITY,
    MIN_FLARE_MM, MIN_TRANSITION_BAND_MM, TRIMLINE_HARMONICS,
};
pub use gait_bridge::{
    analyze_gait_mot, analyze_gait_mot_str, parse_opensim_mot, parse_opensim_mot_str,
    GaitClinicalSummary, GaitTable,
};
pub use metrology::{
    clipped_signed_volume_mm3, compare_scans, compare_scans_longitudinal, horn_rigid_transform,
    icp_align_scans, weighted_horn_rigid_transform, AtrophyDiffConfig, CircumferenceDeltaRow,
    LongitudinalDiffResult, ScanComparisonResult, DEFAULT_BONY_LANDMARKS,
};
pub use patch::{
    extract_pressure_tolerant_patch, extract_pressure_tolerant_patch_with_feather,
    extract_pressure_tolerant_patches, AnatomicalPatch, PatchMaskSdf, PatchSelection,
    DEFAULT_FEATHER_BORDER_MM,
};
pub use recipe::{default_recipe_for_device, diff_recipes, mesh_sha256_hex, OpRecipe};
pub use rectify::{apply_afo_posture, apply_recipe, taubin_smooth_mesh, RectificationResult};
pub use repair::{repair_scan_mesh, RepairReport};
pub use scan_qa::{remap_landmarks, run_scan_qa, ScanQaReport};
#[cfg(feature = "sdf")]
pub use sdf::{
    build_coupled_liner_socket_sdfs, measure_sdf_circumferences, measure_sdf_slice_z,
    CoupledSdfs, MeshSdf, OffsetSdf, SdfGrid,
};
pub use shell::{
    build_afo_shell, build_tf_socket_shell, build_tt_socket_shell, export_carver_positive,
    CarverPositiveResult, ShellBuildResult,
};
pub use synthetic::{
    corrupt_scan, generate_foot_ankle_mesh, generate_transfemoral_limb, generate_transtibial_limb,
    ScanCorruptionConfig, SyntheticLimbCase,
};
