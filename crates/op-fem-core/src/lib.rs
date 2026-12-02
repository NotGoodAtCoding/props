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
    hex8_b_matrix, hex8_full_stiffness, hex8_sri_stiffness, hex8_strain_and_stress_sri,
    tet4_b_matrix, tet4_deviatoric_stiffness, tet4_full_stiffness, tet4_strain_and_stress,
    tet4_volume_and_grads, ElementFormulation, IsotropicMaterial,
};
pub use linear_elastic::{
    assemble_global_stiffness, assemble_global_stiffness_per_element,
    compute_tet4_nodal_dilatations, solve_linear_elastic, solve_linear_elastic_per_element,
    LinearElasticSolution,
};
pub use mesh::{
    hex8_gauss_points, hex8_jacobian_at, hex8_ref_gradients, tet4_det_jacobian, FemElement,
    FemMesh, HEX8_REF_COORDS,
};
pub use neo_hookean::{
    assemble_neo_hookean, assemble_neo_hookean_per_element, evaluate_neo_hookean_energy_and_forces,
    evaluate_neo_hookean_energy_and_forces_per_element, recover_neo_hookean_element_states,
    NeoHookeanAssembly, NeoHookeanElementState, NeoHookeanMaterial, NeoHookeanPointState,
    NeoHookeanScratch, PreparedNeoHookeanMesh,
};
pub use newton::{
    check_tangent_stability, solve_neo_hookean, solve_neo_hookean_per_element,
    solve_newton_raphson, solve_newton_raphson_from, solve_newton_raphson_with_cache,
    HyperelasticSolution, LoadStepReport, NeoHookeanSystem, NewtonConfig, NonlinearEvaluation,
    NonlinearSystem,
};
pub use solver::{
    condense_dirichlet_system, solve_linear_system_with_bcs, solve_spd_cholesky, CondensedSystem,
    DirichletBc, SparseLdlt, SparseSolveOutput,
};

#[cfg(test)]
mod tests {
    use nalgebra::Point3;
    use op_core::OpError;

    use super::*;

    /// Runs a uniaxial Z-loading patch test on a `[0, 1]^3` cube with minimal rigid-body BCs
    /// (free lateral Poisson contraction/expansion) and verifies `< 0.1%` stress/strain/displacement error.
    fn run_uniaxial_patch_test(
        mesh: &FemMesh,
        youngs_mpa: f64,
        nu: f64,
        applied_axial_strain: f64,
        formulation: ElementFormulation,
    ) {
        let mat = IsotropicMaterial::new(youngs_mpa, nu).expect("valid material");
        let tol = 1e-9;

        // Minimal statically determinate boundary conditions for uniaxial Z-loading on [0, 1]^3:
        // - Bottom face z = 0: uz = 0
        // - Origin (0, 0, 0): ux = 0, uy = 0
        // - Point (1, 0, 0): uy = 0 (removes rigid rotation about Z)
        // - Top face z = 1: uz = applied_axial_strain (since L = 1 mm)
        let mut bcs = Vec::new();
        for (nid, p) in mesh.nodes.iter().enumerate() {
            if p.z.abs() <= tol {
                bcs.push(DirichletBc::new(nid, 2, 0.0).unwrap());
                if p.x.abs() <= tol && p.y.abs() <= tol {
                    bcs.push(DirichletBc::new(nid, 0, 0.0).unwrap());
                    bcs.push(DirichletBc::new(nid, 1, 0.0).unwrap());
                } else if (p.x - 1.0).abs() <= tol && p.y.abs() <= tol {
                    bcs.push(DirichletBc::new(nid, 1, 0.0).unwrap());
                }
            }
            if (p.z - 1.0).abs() <= tol {
                bcs.push(DirichletBc::new(nid, 2, applied_axial_strain).unwrap());
            }
        }

        let forces = vec![0.0_f64; mesh.num_dofs()];
        let sol = solve_linear_elastic(mesh, &mat, formulation, &forces, &bcs)
            .expect("patch test linear solve must succeed");

        let expected_lateral_strain = -nu * applied_axial_strain;
        let expected_sigma_zz = youngs_mpa * applied_axial_strain;

        // Check nodal displacement field u = (eps_lat * x, eps_lat * y, eps_zz * z).
        let mut max_disp_err = 0.0_f64;
        for (nid, p) in mesh.nodes.iter().enumerate() {
            let u = sol.node_displacement(nid).unwrap();
            let ux_ref = expected_lateral_strain * p.x;
            let uy_ref = expected_lateral_strain * p.y;
            let uz_ref = applied_axial_strain * p.z;
            let err = ((u.x - ux_ref).powi(2) + (u.y - uy_ref).powi(2) + (u.z - uz_ref).powi(2))
                .sqrt();
            max_disp_err = max_disp_err.max(err);
        }
        let disp_rel_err = max_disp_err / applied_axial_strain.abs();
        assert!(
            disp_rel_err < 1e-3,
            "displacement relative error {disp_rel_err:.6e} >= 0.1% (nu={nu})"
        );

        // Check element stresses against analytical uniaxial stress [0, 0, E * eps_zz, 0, 0, 0].
        let elem_results = sol.element_strains_and_stresses(mesh, &mat).unwrap();
        let mut max_stress_err = 0.0_f64;
        for (elem_id, (strain, stress)) in elem_results.iter().enumerate() {
            let s_err = (stress[2] - expected_sigma_zz).abs() / expected_sigma_zz.abs();
            let trans_err = (stress[0].abs()
                + stress[1].abs()
                + stress[3].abs()
                + stress[4].abs()
                + stress[5].abs())
                / expected_sigma_zz.abs();
            max_stress_err = max_stress_err.max(s_err).max(trans_err);
            let e_err = (strain[2] - applied_axial_strain).abs() / applied_axial_strain.abs();
            assert!(
                e_err < 1e-3,
                "element {elem_id} axial strain error {e_err:.6e} >= 0.1%"
            );
        }
        assert!(
            max_stress_err < 1e-3,
            "stress relative error {max_stress_err:.6e} >= 0.1% (nu={nu})"
        );

        // Check total reaction force on top face z = 1 equals E * eps_zz * Area (Area = 1 mm^2).
        let mut top_fz = 0.0;
        for (nid, p) in mesh.nodes.iter().enumerate() {
            if (p.z - 1.0).abs() <= tol {
                top_fz += sol.reactions[3 * nid + 2];
            }
        }
        let force_rel_err = (top_fz - expected_sigma_zz).abs() / expected_sigma_zz.abs();
        assert!(
            force_rel_err < 1e-3,
            "top reaction force relative error {force_rel_err:.6e} >= 0.1% (nu={nu})"
        );
    }

    #[test]
    fn patch_test_linear_uniaxial_tension_and_compression() {
        let hex_regular = FemMesh::unit_cube_hex(3, 3, 3).unwrap();
        let mut hex_distorted = FemMesh::unit_cube_hex(3, 3, 3).unwrap();
        hex_distorted.perturb_interior_nodes(0.05, 0xF001_0001).unwrap();

        let tet_regular = FemMesh::unit_cube_tet6(3, 3, 3).unwrap();
        let mut tet_distorted = FemMesh::unit_cube_tet6(3, 3, 3).unwrap();
        tet_distorted.perturb_interior_nodes(0.04, 0xF001_0002).unwrap();

        for &nu in &[0.30, 0.48] {
            for &strain in &[0.02, -0.02] {
                run_uniaxial_patch_test(
                    &hex_regular,
                    12.0,
                    nu,
                    strain,
                    ElementFormulation::FBarSri,
                );
                run_uniaxial_patch_test(
                    &hex_distorted,
                    12.0,
                    nu,
                    strain,
                    ElementFormulation::FBarSri,
                );
                run_uniaxial_patch_test(
                    &tet_regular,
                    12.0,
                    nu,
                    strain,
                    ElementFormulation::FBarSri,
                );
                run_uniaxial_patch_test(
                    &tet_distorted,
                    12.0,
                    nu,
                    strain,
                    ElementFormulation::FBarSri,
                );
            }
        }
    }

    #[test]
    fn patch_test_linear_anti_locking_near_incompressible_nu_048() {
        // Confined cantilever bending at nu = 0.48: standard full-integration P1 tets
        // severely lock (far stiffer / much smaller tip deflection), whereas F-bar P1 tet
        // and Q1 SRI hex agree closely without locking.
        let mat = IsotropicMaterial::new(10.0, 0.48).unwrap();
        let length = 10.0;
        let width = 2.0;
        let height = 2.0;
        let min = Point3::origin();
        let max = Point3::new(length, width, height);

        let hex_mesh = FemMesh::box_hex(min, max, 12, 3, 3).unwrap();
        let tet_mesh = FemMesh::box_tet6(min, max, 12, 3, 3).unwrap();

        let solve_cantilever = |mesh: &FemMesh, formulation: ElementFormulation| -> f64 {
            let tol = 1e-9;
            let mut bcs = Vec::new();
            let mut forces = vec![0.0; mesh.num_dofs()];
            let mut tip_nodes = Vec::new();
            for (nid, p) in mesh.nodes.iter().enumerate() {
                if p.x.abs() <= tol {
                    bcs.extend(DirichletBc::fixed_node(nid));
                }
                if (p.x - length).abs() <= tol {
                    tip_nodes.push(nid);
                }
            }
            let load_per_node = -1.0 / (tip_nodes.len() as f64);
            for &nid in &tip_nodes {
                forces[3 * nid + 2] = load_per_node;
            }
            let sol = solve_linear_elastic(mesh, &mat, formulation, &forces, &bcs).unwrap();
            let avg_tip_w: f64 = tip_nodes
                .iter()
                .map(|&nid| sol.node_displacement(nid).unwrap().z)
                .sum::<f64>()
                / (tip_nodes.len() as f64);
            avg_tip_w
        };

        let w_hex_sri = solve_cantilever(&hex_mesh, ElementFormulation::FBarSri);
        let w_hex_locked = solve_cantilever(&hex_mesh, ElementFormulation::StandardFullIntegration);
        let w_tet_fbar = solve_cantilever(&tet_mesh, ElementFormulation::FBarSri);
        let w_tet_locked = solve_cantilever(&tet_mesh, ElementFormulation::StandardFullIntegration);

        // Both stabilized formulations must deflect downwards significantly more than locked elements.
        assert!(
            w_hex_sri < -15.0 && w_tet_fbar < -15.0,
            "expected large bending deflection without locking: hex_sri={w_hex_sri}, tet_fbar={w_tet_fbar}"
        );
        assert!(
            w_tet_fbar.abs() > 2.0 * w_tet_locked.abs(),
            "expected F-bar P1 tet ({w_tet_fbar}) to relieve >2x locking vs standard P1 tet ({w_tet_locked})"
        );
        assert!(
            w_hex_sri.abs() > 1.2 * w_hex_locked.abs(),
            "expected Q1 SRI hex ({w_hex_sri}) to relieve locking vs full-integration Q1 hex ({w_hex_locked})"
        );
        let rel_diff = (w_tet_fbar - w_hex_sri).abs() / w_hex_sri.abs();
        assert!(
            rel_diff < 0.30,
            "F-bar tet ({w_tet_fbar}) and Q1 SRI hex ({w_hex_sri}) diverged by {rel_diff:.3}"
        );
    }

    #[test]
    fn error_handling_no_silent_fallbacks() {
        // Inverted tetrahedron must emit OpError::InvertedElement.
        let inverted_tet = FemMesh::try_new(
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(0.0, 0.0, 1.0),
                Point3::new(0.0, 1.0, 0.0),
            ],
            vec![FemElement::Tet4([0, 1, 2, 3])],
        );
        assert!(matches!(
            inverted_tet,
            Err(OpError::InvertedElement { element_id: 0, .. })
        ));

        // Invalid Poisson's ratio must emit OpError::InvalidParameter.
        assert!(matches!(
            IsotropicMaterial::new(10.0, 0.5),
            Err(OpError::InvalidParameter { .. })
        ));
        assert!(matches!(
            IsotropicMaterial::new(0.0, 0.3),
            Err(OpError::InvalidParameter { .. })
        ));

        // Underconstrained mesh (missing BCs -> singular stiffness) must emit SolverDidNotConverge.
        let mesh = FemMesh::unit_cube_hex(1, 1, 1).unwrap();
        let mat = IsotropicMaterial::new(10.0, 0.3).unwrap();
        let forces = vec![0.0; mesh.num_dofs()];
        let res = solve_linear_elastic(&mesh, &mat, ElementFormulation::FBarSri, &forces, &[]);
        assert!(matches!(res, Err(OpError::SolverDidNotConverge { .. })));

        // Conflicting Dirichlet BCs must emit InvalidParameter.
        let bcs = vec![
            DirichletBc::new(0, 0, 0.0).unwrap(),
            DirichletBc::new(0, 0, 1.0).unwrap(),
        ];
        let res_conflict =
            solve_linear_elastic(&mesh, &mat, ElementFormulation::FBarSri, &forces, &bcs);
        assert!(matches!(res_conflict, Err(OpError::InvalidParameter { .. })));
    }

    #[test]
    fn sparse_ldlt_detects_spd_and_indefinite_pivots() {
        let mesh = FemMesh::unit_cube_hex(2, 2, 2).unwrap();
        let mat = IsotropicMaterial::new(10.0, 0.48).unwrap();
        let k = assemble_global_stiffness(&mesh, &mat, ElementFormulation::FBarSri).unwrap();
        let mut bcs = Vec::new();
        for (nid, p) in mesh.nodes.iter().enumerate() {
            if p.z.abs() <= 1e-9 {
                bcs.extend(DirichletBc::fixed_node(nid));
            }
        }
        let rhs = vec![0.0; mesh.num_dofs()];
        let condensed = condense_dirichlet_system(&k, &rhs, &bcs).unwrap();
        let ldlt = SparseLdlt::factorize(&condensed.k_ff).unwrap();
        assert!(!ldlt.has_negative_pivot());
        assert!(ldlt.min_pivot() > 0.0);

        // Indefinite 2x2 symmetric matrix [[1, 0], [0, -2]] must report negative pivot.
        let indef = faer::sparse::SparseColMat::<usize, f64>::try_new_from_triplets(
            2,
            2,
            &[
                faer::sparse::Triplet::new(0, 0, 1.0),
                faer::sparse::Triplet::new(1, 1, -2.0),
            ],
        )
        .unwrap();
        let ldlt_indef = SparseLdlt::factorize(&indef).unwrap();
        assert!(ldlt_indef.has_negative_pivot());
        assert!((ldlt_indef.min_pivot() + 2.0).abs() < 1e-12);
    }

    /// Computes exact analytical transverse stretch `lambda_1`, `PK1` stress `P_33`,
    /// Cauchy stress `sigma_33`, and energy density for uniaxial stretch `lambda_3`.
    fn analytical_uniaxial_neohookean(
        mat: &NeoHookeanMaterial,
        lambda_3: f64,
    ) -> (f64, f64, f64, f64) {
        let mu = mat.lame_mu();
        let lambda = mat.lame_lambda();
        // Solve mu * (x - 1) + lambda * ln(x * lambda_3) = 0 for x = lambda_1^2 > 0.
        let mut x = lambda_3.powf(-2.0 * mat.poissons_ratio);
        for _ in 0..40 {
            let f = mu * (x - 1.0) + lambda * (x * lambda_3).ln();
            let df = mu + lambda / x;
            let step = f / df;
            x = (x - step).max(1e-8);
            if step.abs() < 1e-14 {
                break;
            }
        }
        let lambda_1 = x.sqrt();
        let j = x * lambda_3;
        let ln_j = j.ln();
        let pk1_33 = mu * (lambda_3 - 1.0 / lambda_3) + lambda * ln_j / lambda_3;
        let cauchy_33 = pk1_33 * lambda_3 / j;
        let psi = 0.5 * mu * (2.0 * x + lambda_3 * lambda_3 - 3.0) - mu * ln_j
            + 0.5 * lambda * ln_j * ln_j;
        (lambda_1, pk1_33, cauchy_33, psi)
    }

    fn run_neohookean_uniaxial_patch_test(
        mesh: &FemMesh,
        youngs_mpa: f64,
        nu: f64,
        applied_axial_strain: f64,
        formulation: ElementFormulation,
    ) {
        let mat = NeoHookeanMaterial::new(youngs_mpa, nu).expect("valid material");
        let lambda_3 = 1.0 + applied_axial_strain;
        let (lambda_1, expected_pk1_33, expected_cauchy_33, expected_psi) =
            analytical_uniaxial_neohookean(&mat, lambda_3);
        let tol = 1e-9;

        let mut bcs = Vec::new();
        for (nid, p) in mesh.nodes.iter().enumerate() {
            if p.z.abs() <= tol {
                bcs.push(DirichletBc::new(nid, 2, 0.0).unwrap());
                if p.x.abs() <= tol && p.y.abs() <= tol {
                    bcs.push(DirichletBc::new(nid, 0, 0.0).unwrap());
                    bcs.push(DirichletBc::new(nid, 1, 0.0).unwrap());
                } else if (p.x - 1.0).abs() <= tol && p.y.abs() <= tol {
                    bcs.push(DirichletBc::new(nid, 1, 0.0).unwrap());
                }
            }
            if (p.z - 1.0).abs() <= tol {
                bcs.push(DirichletBc::new(nid, 2, applied_axial_strain).unwrap());
            }
        }

        let forces = vec![0.0_f64; mesh.num_dofs()];
        let config = NewtonConfig {
            num_load_steps: 4,
            ..NewtonConfig::default()
        };
        let sol = solve_neo_hookean(mesh, &mat, formulation, &forces, &bcs, &config)
            .expect("Neo-Hookean patch test must converge");

        assert!(!sol.has_negative_pivot);
        assert!(sol.min_tangent_pivot > 0.0);
        assert!(sol.min_jacobian > 0.0);

        let mut max_disp_err = 0.0_f64;
        for (nid, p) in mesh.nodes.iter().enumerate() {
            let u = sol.node_displacement(nid).unwrap();
            let ux_ref = (lambda_1 - 1.0) * p.x;
            let uy_ref = (lambda_1 - 1.0) * p.y;
            let uz_ref = (lambda_3 - 1.0) * p.z;
            let err =
                ((u.x - ux_ref).powi(2) + (u.y - uy_ref).powi(2) + (u.z - uz_ref).powi(2)).sqrt();
            max_disp_err = max_disp_err.max(err);
        }
        let disp_rel_err = max_disp_err / applied_axial_strain.abs();
        assert!(
            disp_rel_err < 1e-3,
            "hyperelastic displacement relative error {disp_rel_err:.6e} >= 0.1% (nu={nu}, eps={applied_axial_strain})"
        );

        let states = sol.element_states(mesh, &mat, formulation).unwrap();
        for (elem_id, st) in states.iter().enumerate() {
            let s_err =
                (st.cauchy_voigt[2] - expected_cauchy_33).abs() / expected_cauchy_33.abs();
            let trans_err = (st.cauchy_voigt[0].abs()
                + st.cauchy_voigt[1].abs()
                + st.cauchy_voigt[3].abs()
                + st.cauchy_voigt[4].abs()
                + st.cauchy_voigt[5].abs())
                / expected_cauchy_33.abs();
            assert!(
                s_err < 1e-3 && trans_err < 1e-3,
                "element {elem_id} Cauchy stress error s_err={s_err:.6e}, trans_err={trans_err:.6e} >= 0.1%"
            );
            let p_err = (st.pk1_stress[(2, 2)] - expected_pk1_33).abs() / expected_pk1_33.abs();
            assert!(
                p_err < 1e-3,
                "element {elem_id} PK1 stress error {p_err:.6e} >= 0.1%"
            );
        }

        let mut top_fz = 0.0;
        for (nid, p) in mesh.nodes.iter().enumerate() {
            if (p.z - 1.0).abs() <= tol {
                top_fz += sol.reactions[3 * nid + 2];
            }
        }
        let force_rel_err = (top_fz - expected_pk1_33).abs() / expected_pk1_33.abs();
        assert!(
            force_rel_err < 1e-3,
            "top reaction force relative error {force_rel_err:.6e} >= 0.1% (nu={nu}, eps={applied_axial_strain})"
        );

        let energy_rel_err = (sol.potential_energy - expected_psi).abs() / expected_psi.abs();
        assert!(
            energy_rel_err < 1e-3,
            "strain energy relative error {energy_rel_err:.6e} >= 0.1%"
        );
    }

    #[test]
    fn patch_test_neohookean_uniaxial_20_percent_tension_and_compression() {
        let hex_regular = FemMesh::unit_cube_hex(3, 3, 3).unwrap();
        let mut hex_distorted = FemMesh::unit_cube_hex(3, 3, 3).unwrap();
        hex_distorted.perturb_interior_nodes(0.05, 0xF014_0001).unwrap();

        let tet_regular = FemMesh::unit_cube_tet6(3, 3, 3).unwrap();
        let mut tet_distorted = FemMesh::unit_cube_tet6(3, 3, 3).unwrap();
        tet_distorted.perturb_interior_nodes(0.04, 0xF014_0002).unwrap();

        for &nu in &[0.30, 0.48] {
            for &strain in &[0.20, -0.20] {
                run_neohookean_uniaxial_patch_test(
                    &hex_regular,
                    12.0,
                    nu,
                    strain,
                    ElementFormulation::FBarSri,
                );
                run_neohookean_uniaxial_patch_test(
                    &hex_distorted,
                    12.0,
                    nu,
                    strain,
                    ElementFormulation::FBarSri,
                );
                run_neohookean_uniaxial_patch_test(
                    &tet_regular,
                    12.0,
                    nu,
                    strain,
                    ElementFormulation::FBarSri,
                );
                run_neohookean_uniaxial_patch_test(
                    &tet_distorted,
                    12.0,
                    nu,
                    strain,
                    ElementFormulation::FBarSri,
                );
            }
        }
    }

    #[test]
    fn patch_test_neohookean_consistent_tangent_finite_difference() {
        let mut rng = op_core::DeterministicRng::new(0xF014_0003);
        let mat = NeoHookeanMaterial::new(8.5, 0.48).unwrap();

        let mut hex_mesh = FemMesh::unit_cube_hex(2, 2, 2).unwrap();
        hex_mesh.perturb_interior_nodes(0.04, 0xF014_0004).unwrap();
        let mut tet_mesh = FemMesh::unit_cube_tet6(2, 2, 2).unwrap();
        tet_mesh.perturb_interior_nodes(0.03, 0xF014_0005).unwrap();

        for mesh in [&hex_mesh, &tet_mesh] {
            for &formulation in &[
                ElementFormulation::FBarSri,
                ElementFormulation::StandardFullIntegration,
            ] {
                let n_dofs = mesh.num_dofs();
                let mut u = vec![0.0; n_dofs];
                let mut v = vec![0.0; n_dofs];
                for i in 0..n_dofs {
                    u[i] = rng.range_f64(-0.04, 0.04);
                    v[i] = rng.range_f64(-1.0, 1.0);
                }

                let asm = assemble_neo_hookean(mesh, &mat, formulation, &u).unwrap();
                let eps = 1e-6;
                let mut u_plus = u.clone();
                let mut u_minus = u.clone();
                for i in 0..n_dofs {
                    u_plus[i] += eps * v[i];
                    u_minus[i] -= eps * v[i];
                }
                let (e_plus, f_plus, _) =
                    evaluate_neo_hookean_energy_and_forces(mesh, &mat, formulation, &u_plus)
                        .unwrap();
                let (e_minus, f_minus, _) =
                    evaluate_neo_hookean_energy_and_forces(mesh, &mat, formulation, &u_minus)
                        .unwrap();

                // Verify gradient = dPi/du.
                let fd_de = (e_plus - e_minus) / (2.0 * eps);
                let analytical_de: f64 = asm
                    .internal_forces
                    .iter()
                    .zip(&v)
                    .map(|(f, vi)| f * vi)
                    .sum();
                let grad_err = (fd_de - analytical_de).abs() / analytical_de.abs().max(1e-9);
                assert!(
                    grad_err < 1e-6,
                    "gradient FD mismatch {grad_err:.3e} for {formulation:?}"
                );

                // Verify consistent tangent K * v = d(f_int)/du * v.
                let v_col = faer::Col::from_fn(n_dofs, |i| v[i]);
                let kv = &asm.tangent * &v_col;
                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                for i in 0..n_dofs {
                    let fd_df = (f_plus[i] - f_minus[i]) / (2.0 * eps);
                    num += (fd_df - kv[i]).powi(2);
                    den += kv[i].powi(2);
                }
                let tang_rel_err = num.sqrt() / den.sqrt().max(1e-9);
                assert!(
                    tang_rel_err < 1e-6,
                    "tangent FD mismatch {tang_rel_err:.3e} for {formulation:?}"
                );
            }
        }
    }

    #[test]
    fn patch_test_neohookean_anti_locking_near_incompressible_nu_048() {
        let mat = NeoHookeanMaterial::new(10.0, 0.48).unwrap();
        let length = 10.0;
        let min = Point3::origin();
        let max = Point3::new(length, 2.0, 2.0);
        let hex_mesh = FemMesh::box_hex(min, max, 10, 2, 2).unwrap();
        let tet_mesh = FemMesh::box_tet6(min, max, 10, 2, 2).unwrap();

        let solve_beam = |mesh: &FemMesh, formulation: ElementFormulation| -> f64 {
            let tol = 1e-9;
            let mut bcs = Vec::new();
            let mut forces = vec![0.0; mesh.num_dofs()];
            let mut tip_nodes = Vec::new();
            for (nid, p) in mesh.nodes.iter().enumerate() {
                if p.x.abs() <= tol {
                    bcs.extend(DirichletBc::fixed_node(nid));
                }
                if (p.x - length).abs() <= tol {
                    tip_nodes.push(nid);
                }
            }
            let f_z = -0.15 / (tip_nodes.len() as f64);
            for &nid in &tip_nodes {
                forces[3 * nid + 2] = f_z;
            }
            let config = NewtonConfig {
                num_load_steps: 4,
                ..NewtonConfig::default()
            };
            let sol = solve_neo_hookean(mesh, &mat, formulation, &forces, &bcs, &config).unwrap();
            tip_nodes
                .iter()
                .map(|&nid| sol.node_displacement(nid).unwrap().z)
                .sum::<f64>()
                / (tip_nodes.len() as f64)
        };

        let w_hex_fbar = solve_beam(&hex_mesh, ElementFormulation::FBarSri);
        let w_hex_full = solve_beam(&hex_mesh, ElementFormulation::StandardFullIntegration);
        let w_tet_fbar = solve_beam(&tet_mesh, ElementFormulation::FBarSri);
        let w_tet_full = solve_beam(&tet_mesh, ElementFormulation::StandardFullIntegration);

        assert!(
            w_tet_fbar.abs() > 2.0 * w_tet_full.abs(),
            "F-bar Tet4 ({w_tet_fbar}) should relieve >2x locking vs standard Tet4 ({w_tet_full})"
        );
        assert!(
            w_hex_fbar.abs() > 1.2 * w_hex_full.abs(),
            "F-bar Hex8 ({w_hex_fbar}) should relieve locking vs standard Hex8 ({w_hex_full})"
        );
    }

    #[test]
    fn patch_test_neohookean_error_diagnostics_and_buckling_pivot() {
        // 1. Inverted element (compressed past zero volume) must return OpError::InvertedElement.
        let mesh = FemMesh::unit_cube_hex(1, 1, 1).unwrap();
        let mat = NeoHookeanMaterial::new(10.0, 0.30).unwrap();
        let mut u_inv = vec![0.0; mesh.num_dofs()];
        for (nid, p) in mesh.nodes.iter().enumerate() {
            if (p.z - 1.0).abs() <= 1e-9 {
                u_inv[3 * nid + 2] = -1.2;
            }
        }
        let inv_res = evaluate_neo_hookean_energy_and_forces(
            &mesh,
            &mat,
            ElementFormulation::FBarSri,
            &u_inv,
        );
        assert!(matches!(inv_res, Err(OpError::InvertedElement { .. })));

        // 2. Solver failure (underconstrained or insufficient iterations) must return SolverDidNotConverge.
        let mut bcs = Vec::new();
        for (nid, p) in mesh.nodes.iter().enumerate() {
            if p.z.abs() <= 1e-9 {
                bcs.extend(DirichletBc::fixed_node(nid));
            }
            if (p.z - 1.0).abs() <= 1e-9 {
                bcs.push(DirichletBc::new(nid, 2, 0.25).unwrap());
            }
        }
        let forces = vec![0.0; mesh.num_dofs()];
        let tiny_iter_cfg = NewtonConfig {
            num_load_steps: 1,
            max_iterations: 1,
            relative_tolerance: 1e-14,
            absolute_tolerance: 1e-14,
            max_step_bisections: 0,
            ..NewtonConfig::default()
        };
        let fail_res = solve_neo_hookean(
            &mesh,
            &mat,
            ElementFormulation::FBarSri,
            &forces,
            &bcs,
            &tiny_iter_cfg,
        );
        assert!(matches!(
            fail_res,
            Err(OpError::SolverDidNotConverge { .. })
        ));

        // 3. Slender column under heavy axial compression exhibits negative LDLT pivot (buckling onset).
        let column = FemMesh::box_hex(Point3::origin(), Point3::new(1.0, 1.0, 12.0), 1, 1, 12)
            .unwrap();
        let mut col_bcs = Vec::new();
        for (nid, p) in column.nodes.iter().enumerate() {
            if p.z.abs() <= 1e-9 {
                col_bcs.extend(DirichletBc::fixed_node(nid));
            } else if (p.z - 12.0).abs() <= 1e-9 {
                col_bcs.push(DirichletBc::new(nid, 0, 0.0).unwrap());
                col_bcs.push(DirichletBc::new(nid, 1, 0.0).unwrap());
                col_bcs.push(DirichletBc::new(nid, 2, -1.8).unwrap());
            }
        }
        let col_forces = vec![0.0; column.num_dofs()];
        let col_cfg = NewtonConfig {
            num_load_steps: 6,
            ..NewtonConfig::default()
        };
        let col_sol = solve_neo_hookean(
            &column,
            &mat,
            ElementFormulation::FBarSri,
            &col_forces,
            &col_bcs,
            &col_cfg,
        )
        .unwrap();
        assert!(
            col_sol.has_negative_pivot && col_sol.min_tangent_pivot <= 0.0,
            "expected negative LDLT pivot in post-buckling compressed column, got min_pivot={}",
            col_sol.min_tangent_pivot
        );

        let abort_cfg = NewtonConfig {
            abort_on_negative_pivot: true,
            max_step_bisections: 0,
            ..col_cfg
        };
        let abort_res = solve_neo_hookean(
            &column,
            &mat,
            ElementFormulation::FBarSri,
            &col_forces,
            &col_bcs,
            &abort_cfg,
        );
        assert!(matches!(
            abort_res,
            Err(OpError::SolverDidNotConverge { .. })
        ));
    }

    #[test]
    fn sparse_ldlt_refactorize_matches_fresh_factorize_across_same_and_changed_patterns() {
        let mesh = FemMesh::unit_cube_hex(2, 2, 2).unwrap();
        let mat1 = IsotropicMaterial::new(10.0, 0.45).unwrap();
        let mat2 = IsotropicMaterial::new(25.0, 0.30).unwrap();
        let k1 = assemble_global_stiffness(&mesh, &mat1, ElementFormulation::FBarSri).unwrap();
        let k2 = assemble_global_stiffness(&mesh, &mat2, ElementFormulation::FBarSri).unwrap();

        let mut bcs = Vec::new();
        for (nid, p) in mesh.nodes.iter().enumerate() {
            if p.z.abs() <= 1e-9 {
                bcs.extend(DirichletBc::fixed_node(nid));
            }
        }
        let rhs0 = vec![0.0; mesh.num_dofs()];
        let c1 = condense_dirichlet_system(&k1, &rhs0, &bcs).unwrap();
        let c2 = condense_dirichlet_system(&k2, &rhs0, &bcs).unwrap();
        let rhs: Vec<f64> = (0..c1.free_to_global.len())
            .map(|i| ((i % 7) as f64) * 0.3 - 0.5)
            .collect();

        // Same sparsity pattern: refactorize + solve_with_scratch must match fresh factorize + solve.
        let mut cached = SparseLdlt::factorize(&c1.k_ff).unwrap();
        cached.refactorize(&c2.k_ff).unwrap();
        let x_cached = cached.solve_with_scratch(&rhs).unwrap();

        let fresh2 = SparseLdlt::factorize(&c2.k_ff).unwrap();
        let x_fresh = fresh2.solve(&rhs).unwrap();

        assert!((cached.min_pivot() - fresh2.min_pivot()).abs() < 1e-12);
        assert_eq!(cached.has_negative_pivot(), fresh2.has_negative_pivot());
        for (a, b) in x_cached.iter().zip(&x_fresh) {
            assert!((a - b).abs() < 1e-12, "mismatch: {a} vs {b}");
        }

        // Different sparsity pattern + indefinite matrix: falls back to full factorize cleanly.
        let indef = faer::sparse::SparseColMat::<usize, f64>::try_new_from_triplets(
            2,
            2,
            &[
                faer::sparse::Triplet::new(0, 0, 2.0),
                faer::sparse::Triplet::new(1, 0, 1.0),
                faer::sparse::Triplet::new(0, 1, 1.0),
                faer::sparse::Triplet::new(1, 1, -3.0),
            ],
        )
        .unwrap();
        cached.refactorize(&indef).unwrap();
        assert!(cached.has_negative_pivot());
        let x_indef_cached = cached.solve_with_scratch(&[1.0, 2.0]).unwrap();
        let fresh_indef = SparseLdlt::factorize(&indef).unwrap();
        let x_indef_fresh = fresh_indef.solve(&[1.0, 2.0]).unwrap();
        for (a, b) in x_indef_cached.iter().zip(&x_indef_fresh) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn prepared_neohookean_mesh_matches_reference_assembly() {
        let mut meshes = vec![
            FemMesh::unit_cube_tet6(2, 2, 2).unwrap(),
            FemMesh::unit_cube_hex(2, 2, 2).unwrap(),
        ];
        // Distort interior nodes deterministically so element Jacobians and F vary spatially.
        for m in &mut meshes {
            for (nid, p) in m.nodes.iter_mut().enumerate() {
                if p.x > 0.05 && p.x < 0.95 && p.y > 0.05 && p.y < 0.95 && p.z > 0.05 && p.z < 0.95
                {
                    p.x += 0.04 * ((nid as f64) * 1.3).sin();
                    p.y += 0.04 * ((nid as f64) * 0.7).cos();
                    p.z += 0.03 * ((nid as f64) * 2.1).sin();
                }
            }
        }

        for mesh in &meshes {
            let n_elems = mesh.num_elements();
            let mats: Vec<NeoHookeanMaterial> = (0..n_elems)
                .map(|i| {
                    NeoHookeanMaterial::new(1.5 + 0.2 * (i % 5) as f64, 0.35 + 0.03 * (i % 4) as f64)
                        .unwrap()
                })
                .collect();
            let u: Vec<f64> = (0..mesh.num_dofs())
                .map(|d| 0.03 * ((d as f64) * 0.37).sin())
                .collect();

            for formulation in [
                ElementFormulation::StandardFullIntegration,
                ElementFormulation::FBarSri,
            ] {
                let ref_asm =
                    assemble_neo_hookean_per_element(mesh, &mats, formulation, &u).unwrap();
                let prepared = PreparedNeoHookeanMesh::new(mesh, formulation).unwrap();
                let mut scratch = prepared.new_scratch();

                let (e_nf, f_nf, min_j_nf) = prepared
                    .evaluate_energy_and_forces(&mats, &u, &mut scratch)
                    .unwrap();
                let (e_p, f_p, min_j_p, vals) =
                    prepared.assemble_values(&mats, &u, &mut scratch).unwrap();
                let mat_p = prepared.build_tangent_mat(vals);

                assert!((e_p - ref_asm.strain_energy).abs() < 1e-11);
                assert!((e_nf - ref_asm.strain_energy).abs() < 1e-11);
                assert!((min_j_p - ref_asm.min_jacobian).abs() < 1e-12);
                assert!((min_j_nf - ref_asm.min_jacobian).abs() < 1e-12);
                for (a, b) in f_p.iter().zip(&ref_asm.internal_forces) {
                    assert!((a - b).abs() < 1e-11, "force mismatch {a} vs {b}");
                }
                for (a, b) in f_nf.iter().zip(&ref_asm.internal_forces) {
                    assert!((a - b).abs() < 1e-11, "force_nf mismatch {a} vs {b}");
                }

                // Compare every entry (including zeros) against reference matrix via matvec on basis vectors.
                let n_dofs = mesh.num_dofs();
                assert_eq!(mat_p.nrows(), n_dofs);
                assert_eq!(mat_p.ncols(), n_dofs);
                let sym_ref = ref_asm.tangent.symbolic();
                let sym_p = mat_p.symbolic();
                for col in 0..n_dofs {
                    let mut col_dense_ref = vec![0.0_f64; n_dofs];
                    for (r, &v) in sym_ref.row_idx_of_col(col).zip(ref_asm.tangent.val_of_col(col).iter()) {
                        col_dense_ref[r] += v;
                    }
                    let mut col_dense_p = vec![0.0_f64; n_dofs];
                    for (r, &v) in sym_p.row_idx_of_col(col).zip(mat_p.val_of_col(col).iter()) {
                        col_dense_p[r] += v;
                    }
                    for r in 0..n_dofs {
                        assert!(
                            (col_dense_p[r] - col_dense_ref[r]).abs() < 1e-10,
                            "tangent ({r}, {col}) mismatch: {} vs {}",
                            col_dense_p[r],
                            col_dense_ref[r]
                        );
                    }
                }
            }
        }
    }
}
