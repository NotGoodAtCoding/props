//! Open-lattice upper-limb orthotics: deterministic forearm-wrist-hand fixtures,
//! `op-rectify` scan ingestion, Gothic-arch thumb aperture trimlines, and FFF-printable splint shells.
//!
//! Coordinate convention: right-handed Z-up (`+Z` proximal toward elbow, `+Y` palmar/volar),
//! strictly in millimeters (`mm`).

pub mod forearm;
pub mod trimline;

pub use forearm::{
    generate_forearm_wrist_hand, ingest_forearm_scan, ForearmConfig, ForearmSide,
    IngestedForearmScan, SyntheticForearmCase, FOREARM_LANDMARK_NAMES,
};
pub use trimline::{
    SplintTrimConfig, SplintTrimEnvelope, DEFAULT_THUMB_RIM_FILLET_MM,
    DEFAULT_THUMB_ROOF_OVERHANG_DEG, MAX_THUMB_ROOF_OVERHANG_DEG,
};
