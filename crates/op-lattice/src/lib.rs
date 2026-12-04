//! Dual-target implicit FFF-printable lattice engine for O&P modular liners and sockets.
//!
//! Coordinates are strictly in millimeters (`mm`, right-handed Z-up with `+Z` proximal/build axis).
//! Native builds enable `fidget::jit` and `rayon` via the `native` feature; `--no-default-features`
//! compiles cleanly for `wasm32-unknown-unknown` using `fidget::vm` single-threaded.

pub mod afo;
pub mod blend;
pub mod bridge;
pub mod comfort_brim;
pub mod emboss;
pub mod heuristic_field;
pub mod hygiene_skin;
pub mod mating;
pub mod mesher;
pub mod shims;
pub mod socket;
pub mod stiffness;
pub mod unit_cells;
pub mod weights;

pub use afo::{
    AfoLinerConfig, AfoLinerField, AfoRigidShellConfig, AfoRigidShellField, AfoTrimConfig,
    AfoTrimEnvelope,
};
pub use blend::{BlendLatticeSpec, BlendedLatticeField};
pub use comfort_brim::{
    build_comfort_brim_lattice, ComfortBrimDensityField, ComfortBrimEnvelope,
    ComfortBrimTopologyWeights, MAX_BRIM_FLARE_ANGLE_DEG, MIN_RETENTION_BRIM_OFFSET_MM,
    SAFE_BRIM_RAMP_ANGLE_DEG, SMOOTHSTEP5_MAX_SLOPE,
};
pub use emboss::{
    format_shim_thickness_label, is_supported_emboss_char, layout_vector_label,
    verify_embossed_shim, EmbossLabelConfig, EmbossVerificationReport, EmbossedLabelField,
    VectorLabelLayout, DEFAULT_EMBOSS_CHAR_HEIGHT_MM, DEFAULT_EMBOSS_RELIEF_MM,
    DEFAULT_EMBOSS_SEGMENT_LEN_MM, DEFAULT_EMBOSS_STROKE_WIDTH_MM, MIN_EMBOSS_CHAR_HEIGHT_MM,
    MIN_EMBOSS_STROKE_WIDTH_MM,
};
pub use stiffness::{
    invert_blended_stiffness_to_density, invert_target_stiffness_to_density,
    OrthotropicCellEstimate, OrthotropicStiffnessLookup, StiffnessTargetAxis,
    TabulatedStiffnessLookup, TargetStiffnessDensityField,
};
pub use weights::{
    ConstantWeights, NormalizedWeightField, SoftmaxWeightField, TopologyWeightField,
};
pub use bridge::{
    classify_interval, smooth_max, smooth_min, AxialZSlab, CellClass, FidgetIntervalField,
    IntervalDifference, IntervalIntersection, IntervalSmoothIntersection, IntervalSmoothUnion,
    IntervalUnion, LatticeBridge, ShellRegion, UniformShellRegion,
};
pub use heuristic_field::{
    ClampedRbfField, ClinicalDensityField, ClinicalHeuristicField, ClinicalLandmarks,
    ClinicalTopologyWeights, HeuristicFieldConfig,
};
pub use hygiene_skin::{
    verify_open_drainage, DrainagePort, DrainageReport, HygieneSkinConfig, HygieneSkinLiner,
    HygieneSkinMode,
};
pub use mating::{
    verify_liner_socket_clearance, ClearanceReport, DistalKeywayField, MatedEnvelope,
    MatedLinerField, MatingFeatureConfig, RetentionBrimField,
};
pub use mesher::{
    mesh_field, mesh_interval_field, BatchIntervalField, MesherConfig, MesherJob, MesherPhase,
    MesherProgress, MesherStep, OwnedBatchAdapter, ScalarBatchAdapter,
};
pub use shims::{
    build_embossed_volume_shim_kit, build_volume_shim_kit, verify_shim_conformance,
    ShimConformanceReport, ShimDetentField, ShimKeyNub, VolumeShimConfig, VolumeShimField,
    VolumeShimKit, DEFAULT_FEATHER_BORDER_MM, DEFAULT_FEATHER_EDGE_MM, DEFAULT_KEY_CLEARANCE_MM,
    DEFAULT_KEY_NUB_DIAMETER_MM, DEFAULT_KEY_NUB_HEIGHT_MM, MIN_KEY_CLEARANCE_MM,
    SHIM_KIT_THICKNESSES_MM,
};
pub use socket::{
    generate_gyroid_aligned_vents, PyramidMountSpec, RigidSocketConfig, RigidSocketField, VentPort,
    VentilationConfig,
};
pub use unit_cells::{
    analyze_unit_cell_overhang, build_unit_cell_tree, calibrate_density_param,
    eval_tree_grad_batch, eval_tree_interval, eval_tree_points, gyroid_tree, offset_diamond_tree,
    re_entrant_auxetic_tree, OverhangReport, TopologyKind, UnitCellSpec, AUXETIC_Z_RATIO,
};
