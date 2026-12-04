//! Lean solid-mechanics FEM crate (`F-bar P1` tetrahedra and `Q1 SRI` hexahedra)
//! built directly on `faer` and `nalgebra`.
//!
//! Units are strictly millimeters (`mm`), Newtons (`N`), and Megapascals (`MPa` = `N/mm^2`),
//! in a right-handed Z-up coordinate system.

pub mod elements;
pub mod linear_elastic;
pub mod mesh;
pub mod neo_hookean;
pub mod newton;
pub mod solver;

pub use elements::{
    hex8_b_matrix, hex8_full_stiffness, hex8_spatial_gradients_at, hex8_sri_stiffness,
    hex8_strain_and_stress_sri, tet4_b_matrix, tet4_deviatoric_stiffness, tet4_full_stiffness,
    tet4_strain_and_stress, tet4_volume_and_grads, ElementFormulation, IsotropicMaterial,
};
pub use linear_elastic::{
    assemble_global_stiffness, assemble_global_stiffness_per_element,
    compute_tet4_nodal_dilatations, solve_linear_elastic, solve_linear_elastic_per_element,
    LinearElasticSolution,
};
pub use mesh::{
    hex8_gauss_points, hex8_jacobian_at, hex8_ref_gradients, node_displacement, tet4_det_jacobian,
    FemElement, FemMesh, HEX8_REF_COORDS,
};
pub use neo_hookean::{
    assemble_neo_hookean, assemble_neo_hookean_per_element, eval_fbar_volumetric,
    evaluate_neo_hookean_energy_and_forces, evaluate_neo_hookean_energy_and_forces_per_element,
    recover_neo_hookean_element_states, FBarVolumetricTerms, NeoHookeanAssembly,
    NeoHookeanElementState, NeoHookeanMaterial, NeoHookeanPointState, NeoHookeanScratch,
    PreparedNeoHookeanMesh,
};
pub use newton::{
    check_tangent_stability, solve_neo_hookean, solve_neo_hookean_per_element,
    solve_newton_raphson, solve_newton_raphson_from, solve_newton_raphson_with_cache,
    HyperelasticSolution, LoadStepReport, NeoHookeanSystem, NewtonConfig, NonlinearEvaluation,
    NonlinearSystem,
};
pub use solver::{
    condense_dirichlet_system, map_sparse_creation_error, solve_linear_system_with_bcs,
    solve_spd_cholesky, sym_lower_matvec, CondensedSystem, DirichletBc, SparseLdlt,
    SparseSolveOutput,
};
