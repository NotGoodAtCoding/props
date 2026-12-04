//! Open-lattice upper-limb orthotics: deterministic forearm-wrist-hand fixtures,
//! `op-rectify` scan ingestion, Gothic-arch thumb aperture trimlines, and FFF-printable splint shells.
//!
//! Coordinate convention: right-handed Z-up (`+Z` proximal toward elbow, `+Y` palmar/volar),
//! strictly in millimeters (`mm`).

pub mod forearm;
pub mod splint_shell;
pub mod strap_slots;
pub mod trimline;

pub use forearm::{
    generate_forearm_wrist_hand, ingest_forearm_scan, ForearmConfig, ForearmSide,
    IngestedForearmScan, SyntheticForearmCase, FOREARM_LANDMARK_NAMES,
};
pub use splint_shell::{
    build_splint_from_forearm_case, build_splint_from_mesh, build_splint_with_config,
    export_splint_3mf_bytes, splint_dfm_config, DiamondVoronoiField, OpenLatticeSplintField,
    SplintBuildOutput, SplintMaterial, SplintPattern, SplintShellConfig, ZStretchedGyroidField,
    DEFAULT_SPLINT_CELL_SIZE_MM, DEFAULT_SPLINT_INNER_CLEARANCE_MM,
    DEFAULT_SPLINT_NATIVE_VOXEL_MM, DEFAULT_SPLINT_RIM_WIDTH_MM,
    DEFAULT_SPLINT_WALL_THICKNESS_MM,
};
pub use strap_slots::{
    auto_place_dorsal_ulnar_strap_slots, VelcroStrapSlot, DEFAULT_STRAP_BORDER_OFFSET_MM,
    DEFAULT_STRAP_BOSS_MARGIN_TAN_MM, DEFAULT_STRAP_BOSS_MARGIN_Z_MM,
    DEFAULT_STRAP_BOSS_PROTRUSION_MM, DEFAULT_STRAP_PEAK_OVERHANG_DEG,
    DEFAULT_STRAP_SLOT_LENGTH_MM, DEFAULT_STRAP_SLOT_WIDTH_MM,
};
pub use trimline::{
    SplintTrimConfig, SplintTrimEnvelope, DEFAULT_THUMB_RIM_FILLET_MM,
    DEFAULT_THUMB_ROOF_OVERHANG_DEG, MAX_THUMB_ROOF_OVERHANG_DEG,
};
