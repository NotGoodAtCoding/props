//! Macroscopic prosthetic liner finite-element analysis (`op-macro-fea`).
//!
//! Provides:
//! - Pure-Rust structured radial extrusion of rectified `TriMesh` surfaces into conforming `Tet4`
//!   liner meshes (`extruded_mesh`),
//! - Spatially varying residual-limb soft-tissue Winkler foundation springs (`winkler_limb`), and
//! - Unilateral penalty / Augmented-Lagrangian contact against `socket_inner_sdf` (`contact`), and
//! - Three clinical biomechanical load cases (`Stance/Heel-Strike`, `-5%` shrinkage, `+5%`
//!   swelling) emitting `P(x)` and `V(x)` scalar fields (`load_cases`).
//!
//! Coordinate frame: right-handed Z-up (`+Z` proximal). Units: strictly `mm`, `N`, and `MPa`.

pub mod contact;
pub mod extruded_mesh;
pub mod load_cases;
pub mod optimizer;
pub mod winkler_limb;

pub use contact::{
    build_contact_smooth_sdf, rve_cell_to_neo_hookean, solve_liner_contact,
    solve_liner_contact_with_smooth_sdf, solve_uniform_liner_contact, ContactConfig,
    ContactNodeReport, LinerContactSolution, LinerContactSystem, SmoothSdfField,
};
pub use extruded_mesh::{
    extrude_coupled_liner, extrude_surface_mesh, filter_surface_mesh, make_capped_cylinder_mesh,
    ExtrudedLinerMesh, RadialExtrusionConfig,
};
pub use load_cases::{
    solve_clinical_load_cases, solve_stance_load_case, solve_uniform_clinical_load_cases,
    solve_volume_swing_load_case, ClinicalLoadCaseKind, ClinicalLoadCasesConfig,
    ClinicalLoadCasesResult, NodalSurfaceScalarField, SingleLoadCaseResult, StanceLoadConfig,
    VolumeSwingConfig,
};
pub use optimizer::{
    build_optimized_element_materials, build_optimized_fields_from_pv,
    optimize_liner_from_load_cases, run_field_driven_optimization, solve_baseline_uniform_cases,
    OptimizedDensityField, OptimizedLinerPlan, OptimizedTopologyWeights, OptimizerConfig,
};
pub use winkler_limb::{
    WinklerConfig, WinklerFoundation, WinklerSpring, WinklerStiffnessField, WinklerSupportMode,
};
