//! Dual-target implicit FFF-printable lattice engine for O&P modular liners and sockets.
//!
//! Coordinates are strictly in millimeters (`mm`, right-handed Z-up with `+Z` proximal/build axis).
//! Native builds enable `fidget::jit` and `rayon` via the `native` feature; `--no-default-features`
//! compiles cleanly for `wasm32-unknown-unknown` using `fidget::vm` single-threaded.

pub mod blend;
pub mod bridge;
pub mod heuristic_field;
pub mod unit_cells;

pub use blend::{
    BlendLatticeSpec, BlendedLatticeField, ConstantWeights, NormalizedWeightField,
    SoftmaxWeightField, TopologyWeightField,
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
pub use unit_cells::{
    analyze_unit_cell_overhang, build_unit_cell_tree, calibrate_density_param,
    eval_tree_grad_batch, eval_tree_interval, eval_tree_points, gyroid_tree, offset_diamond_tree,
    re_entrant_auxetic_tree, OverhangReport, TopologyKind, UnitCellSpec, AUXETIC_Z_RATIO,
};
