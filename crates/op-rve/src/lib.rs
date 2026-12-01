//! Periodic voxel Representative Volume Element (RVE) meshing and homogenization
//! for O&P TPU lattice unit cells.
//!
//! Coordinates are strictly in millimeters (`mm`, right-handed Z-up with `+Z` axial/build axis),
//! forces in Newtons (`N`), and moduli/stresses in Megapascals (`MPa` = `N/mm^2`).
//!
//! Under `--no-default-features`, this crate compiles cleanly on `wasm32-unknown-unknown`
//! without `faer`, `op-fem-core`, or `op-lattice`.

#[cfg(feature = "native")]
pub mod buckling;
#[cfg(feature = "openapi")]
pub mod openapi;
#[cfg(feature = "native")]
pub mod pbc;
#[cfg(feature = "native")]
pub mod sweep;
pub mod table;
#[cfg(feature = "native")]
pub mod voxel_rve;

#[cfg(feature = "native")]
pub use buckling::{
    solve_pbc_buckling, solve_pbc_buckling_per_element, BucklingCriterion, BucklingStepReport,
    PbcBucklingConfig, PbcBucklingResult, PbcCompressionMode,
};
#[cfg(feature = "native")]
pub use pbc::{
    solve_pbc_linear, solve_pbc_linear_per_element, OrthotropicProperties, PbcDofMap,
    PbcLinearResult, PbcModeSolution,
};
#[cfg(feature = "native")]
pub use sweep::{
    generate_and_write_ron_table, run_tpu_rve_sweep, RveSweepConfig, DEFAULT_SWEEP_DENSITIES,
};
#[cfg(feature = "native")]
pub use table::RveFilamentLookup;
pub use table::{
    query_tpu_rve, OrthotropicCellProps, RveCurve, RveSweepPoint, RveTopology, RveTpuTable,
    TpuFilament,
};
#[cfg(feature = "native")]
pub use voxel_rve::{PeriodicNodePair, PeriodicVoxelMesh, VoxelGridSpec};
