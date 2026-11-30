//! Macroscopic prosthetic liner finite-element analysis (`op-macro-fea`).
//!
//! Provides:
//! - Pure-Rust structured radial extrusion of rectified `TriMesh` surfaces into conforming `Tet4`
//!   liner meshes (`extruded_mesh`),
//! - Spatially varying residual-limb soft-tissue Winkler foundation springs (`winkler_limb`), and
//! - Unilateral penalty / Augmented-Lagrangian contact against `socket_inner_sdf` (`contact`).
//!
//! Coordinate frame: right-handed Z-up (`+Z` proximal). Units: strictly `mm`, `N`, and `MPa`.

pub mod contact;
pub mod extruded_mesh;
pub mod winkler_limb;

pub use contact::{
    rve_cell_to_neo_hookean, solve_liner_contact, solve_uniform_liner_contact, ContactConfig,
    ContactNodeReport, LinerContactSolution, LinerContactSystem,
};
pub use extruded_mesh::{
    extrude_coupled_liner, extrude_surface_mesh, filter_surface_mesh, make_capped_cylinder_mesh,
    ExtrudedLinerMesh, RadialExtrusionConfig,
};
pub use winkler_limb::{
    WinklerConfig, WinklerFoundation, WinklerSpring, WinklerStiffnessField, WinklerSupportMode,
};
