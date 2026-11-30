//! Global sparse stiffness assembly and linear-elastic boundary-value solver.

use std::collections::BTreeMap;

use faer::sparse::{SparseColMat, Triplet};
use nalgebra::{SVector, Vector3};
use op_core::{OpError, OpResult};

use crate::elements::{
    hex8_full_stiffness, hex8_sri_stiffness, hex8_strain_and_stress_sri, tet4_deviatoric_stiffness,
    tet4_full_stiffness, tet4_strain_and_stress, tet4_volume_and_grads, ElementFormulation,
    IsotropicMaterial,
};
use crate::mesh::{FemElement, FemMesh};
use crate::solver::{map_creation_error, solve_linear_system_with_bcs, DirichletBc};

/// Solution of a 3D linear-elastic boundary-value problem.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearElasticSolution {
    /// Global nodal displacements `[ux_0, uy_0, uz_0, ...]` in `mm`.
    pub displacements: Vec<f64>,
    /// Nodal reaction forces `K * u - f` in `N`.
    pub reactions: Vec<f64>,
    /// Free-DOF residual norm `||K_FF u_F - rhs_F||_2`.
    pub residual_norm: f64,
    /// Relative free-DOF residual.
    pub relative_residual: f64,
    /// Nodal-averaged dilatation `theta_bar_A` (populated for `Tet4` F-bar meshes).
    pub nodal_dilatations: Vec<f64>,
}

impl LinearElasticSolution {
    /// Returns the 3D displacement vector (`mm`) at `node`.
    pub fn node_displacement(&self, node: usize) -> OpResult<Vector3<f64>> {
        let base = 3 * node;
        if base + 2 >= self.displacements.len() {
            return Err(OpError::invalid_parameter(
                "node",
                format!("node index {node} out of bounds"),
            ));
        }
        Ok(Vector3::new(
            self.displacements[base],
            self.displacements[base + 1],
            self.displacements[base + 2],
        ))
    }

    /// Recovers Voigt strain `[exx, eyy, ezz, gxy, gyz, gzx]` and Cauchy stress (`MPa`) per element.
    pub fn element_strains_and_stresses(
        &self,
        mesh: &FemMesh,
        material: &IsotropicMaterial,
    ) -> OpResult<Vec<(SVector<f64, 6>, SVector<f64, 6>)>> {
        let materials = vec![*material; mesh.num_elements()];
        self.element_strains_and_stresses_per_element(mesh, &materials)
    }

    /// Recovers Voigt strain and Cauchy stress (`MPa`) per element with spatially varying materials.
    pub fn element_strains_and_stresses_per_element(
        &self,
        mesh: &FemMesh,
        materials: &[IsotropicMaterial],
    ) -> OpResult<Vec<(SVector<f64, 6>, SVector<f64, 6>)>> {
        if materials.len() != mesh.num_elements() {
            return Err(OpError::invalid_parameter(
                "materials",
                format!(
                    "expected {} materials, got {}",
                    mesh.num_elements(),
                    materials.len()
                ),
            ));
        }
        let mut results = Vec::with_capacity(mesh.num_elements());
        for (elem_id, elem) in mesh.elements.iter().enumerate() {
            let mat = &materials[elem_id];
            match elem {
                FemElement::Tet4(n) => {
                    let coords = [
                        mesh.nodes[n[0]],
                        mesh.nodes[n[1]],
                        mesh.nodes[n[2]],
                        mesh.nodes[n[3]],
                    ];
                    let mut u_elem = SVector::<f64, 12>::zeros();
                    for (a, &nid) in n.iter().enumerate() {
                        u_elem[3 * a] = self.displacements[3 * nid];
                        u_elem[3 * a + 1] = self.displacements[3 * nid + 1];
                        u_elem[3 * a + 2] = self.displacements[3 * nid + 2];
                    }
                    let nodal_theta = if self.nodal_dilatations.len() == mesh.num_nodes() {
                        Some([
                            self.nodal_dilatations[n[0]],
                            self.nodal_dilatations[n[1]],
                            self.nodal_dilatations[n[2]],
                            self.nodal_dilatations[n[3]],
                        ])
                    } else {
                        None
                    };
                    results.push(tet4_strain_and_stress(
                        &coords,
                        &u_elem,
                        nodal_theta,
                        mat,
                        elem_id,
                    )?);
                }
                FemElement::Hex8(n) => {
                    let coords = [
                        mesh.nodes[n[0]],
                        mesh.nodes[n[1]],
                        mesh.nodes[n[2]],
                        mesh.nodes[n[3]],
                        mesh.nodes[n[4]],
                        mesh.nodes[n[5]],
                        mesh.nodes[n[6]],
                        mesh.nodes[n[7]],
                    ];
                    let mut u_elem = SVector::<f64, 24>::zeros();
                    for (a, &nid) in n.iter().enumerate() {
                        u_elem[3 * a] = self.displacements[3 * nid];
                        u_elem[3 * a + 1] = self.displacements[3 * nid + 1];
                        u_elem[3 * a + 2] = self.displacements[3 * nid + 2];
                    }
                    results.push(hex8_strain_and_stress_sri(&coords, &u_elem, mat, elem_id)?);
                }
            }
        }
        Ok(results)
    }
}

/// Assembles the unconstrained global stiffness matrix `K` (`3N x 3N`) for a uniform material.
pub fn assemble_global_stiffness(
    mesh: &FemMesh,
    material: &IsotropicMaterial,
    formulation: ElementFormulation,
) -> OpResult<SparseColMat<usize, f64>> {
    let materials = vec![*material; mesh.num_elements()];
    assemble_global_stiffness_per_element(mesh, &materials, formulation)
}

/// Assembles the unconstrained global stiffness matrix `K` (`3N x 3N`) with per-element materials.
pub fn assemble_global_stiffness_per_element(
    mesh: &FemMesh,
    materials: &[IsotropicMaterial],
    formulation: ElementFormulation,
) -> OpResult<SparseColMat<usize, f64>> {
    mesh.validate()?;
    if materials.len() != mesh.num_elements() {
        return Err(OpError::invalid_parameter(
            "materials",
            format!(
                "expected {} element materials, got {}",
                mesh.num_elements(),
                materials.len()
            ),
        ));
    }

    let n_nodes = mesh.num_nodes();
    let n_dofs = mesh.num_dofs();
    let mut triplets: Vec<Triplet<usize, usize, f64>> = Vec::new();

    // Nodal accumulators for F-bar / nodal-averaged B-bar Tet4 volumetric stabilization.
    let mut has_tet4 = false;
    let mut tet_nodal_vol = vec![0.0_f64; n_nodes];
    let mut tet_nodal_kappa_vol = vec![0.0_f64; n_nodes];
    let mut tet_nodal_grad_weights: Vec<BTreeMap<usize, [f64; 3]>> =
        vec![BTreeMap::new(); n_nodes];

    for (elem_id, elem) in mesh.elements.iter().enumerate() {
        let mat = &materials[elem_id];
        match elem {
            FemElement::Tet4(n) => {
                let coords = [
                    mesh.nodes[n[0]],
                    mesh.nodes[n[1]],
                    mesh.nodes[n[2]],
                    mesh.nodes[n[3]],
                ];
                match formulation {
                    ElementFormulation::FBarSri => {
                        has_tet4 = true;
                        let (vol, grads, k_dev) = tet4_deviatoric_stiffness(&coords, mat, elem_id)?;
                        push_local_matrix(&mut triplets, n, &k_dev);

                        let quarter_vol = 0.25 * vol;
                        let quarter_kappa_vol = quarter_vol * mat.bulk_modulus();
                        for &owner in n {
                            tet_nodal_vol[owner] += quarter_vol;
                            tet_nodal_kappa_vol[owner] += quarter_kappa_vol;
                            let entry = &mut tet_nodal_grad_weights[owner];
                            for (b, &node_b) in n.iter().enumerate() {
                                let w = entry.entry(node_b).or_insert([0.0; 3]);
                                w[0] += quarter_vol * grads[b].x;
                                w[1] += quarter_vol * grads[b].y;
                                w[2] += quarter_vol * grads[b].z;
                            }
                        }
                    }
                    ElementFormulation::StandardFullIntegration => {
                        let k_e = tet4_full_stiffness(&coords, mat, elem_id)?;
                        push_local_matrix(&mut triplets, n, &k_e);
                    }
                }
            }
            FemElement::Hex8(n) => {
                let coords = [
                    mesh.nodes[n[0]],
                    mesh.nodes[n[1]],
                    mesh.nodes[n[2]],
                    mesh.nodes[n[3]],
                    mesh.nodes[n[4]],
                    mesh.nodes[n[5]],
                    mesh.nodes[n[6]],
                    mesh.nodes[n[7]],
                ];
                let k_e = match formulation {
                    ElementFormulation::FBarSri => hex8_sri_stiffness(&coords, mat, elem_id)?,
                    ElementFormulation::StandardFullIntegration => {
                        hex8_full_stiffness(&coords, mat, elem_id)?
                    }
                };
                push_local_matrix(&mut triplets, n, &k_e);
            }
        }
    }

    if has_tet4 {
        for owner in 0..n_nodes {
            let v_a = tet_nodal_vol[owner];
            if v_a <= 0.0 {
                continue;
            }
            let alpha = tet_nodal_kappa_vol[owner];
            let inv_v = 1.0 / v_a;
            let weights = &tet_nodal_grad_weights[owner];

            let mut dof_weights = Vec::with_capacity(3 * weights.len());
            for (&nid, &[wx, wy, wz]) in weights {
                dof_weights.push((3 * nid, wx * inv_v));
                dof_weights.push((3 * nid + 1, wy * inv_v));
                dof_weights.push((3 * nid + 2, wz * inv_v));
            }
            for &(di, gi) in &dof_weights {
                for &(dj, gj) in &dof_weights {
                    let val = alpha * gi * gj;
                    if val != 0.0 {
                        triplets.push(Triplet::new(di, dj, val));
                    }
                }
            }
        }
    }

    SparseColMat::<usize, f64>::try_new_from_triplets(n_dofs, n_dofs, &triplets)
        .map_err(|e| map_creation_error("k_global", e))
}

fn push_local_matrix<const D: usize>(
    triplets: &mut Vec<Triplet<usize, usize, f64>>,
    nodes: &[usize],
    k_local: &nalgebra::SMatrix<f64, D, D>,
) {
    for (a, &node_a) in nodes.iter().enumerate() {
        let ga = 3 * node_a;
        for ca in 0..3 {
            let row = ga + ca;
            let la = 3 * a + ca;
            for (b, &node_b) in nodes.iter().enumerate() {
                let gb = 3 * node_b;
                for cb in 0..3 {
                    let col = gb + cb;
                    let lb = 3 * b + cb;
                    let val = k_local[(la, lb)];
                    if val != 0.0 {
                        triplets.push(Triplet::new(row, col, val));
                    }
                }
            }
        }
    }
}

/// Computes nodal-averaged dilatations `theta_bar_A` for `Tet4` elements given displacement `u`.
pub fn compute_tet4_nodal_dilatations(mesh: &FemMesh, displacements: &[f64]) -> OpResult<Vec<f64>> {
    let n_nodes = mesh.num_nodes();
    if displacements.len() != 3 * n_nodes {
        return Err(OpError::invalid_parameter(
            "displacements",
            "displacement length does not match 3 * num_nodes",
        ));
    }
    let mut vol_acc = vec![0.0_f64; n_nodes];
    let mut theta_acc = vec![0.0_f64; n_nodes];
    for (elem_id, elem) in mesh.elements.iter().enumerate() {
        if let FemElement::Tet4(n) = elem {
            let coords = [
                mesh.nodes[n[0]],
                mesh.nodes[n[1]],
                mesh.nodes[n[2]],
                mesh.nodes[n[3]],
            ];
            let (vol, grads) = tet4_volume_and_grads(&coords, elem_id)?;
            let mut theta_e = 0.0;
            for (a, &nid) in n.iter().enumerate() {
                let u_a = Vector3::new(
                    displacements[3 * nid],
                    displacements[3 * nid + 1],
                    displacements[3 * nid + 2],
                );
                theta_e += grads[a].dot(&u_a);
            }
            let qv = 0.25 * vol;
            for &nid in n {
                vol_acc[nid] += qv;
                theta_acc[nid] += qv * theta_e;
            }
        }
    }
    Ok(vol_acc
        .into_iter()
        .zip(theta_acc)
        .map(|(v, tv)| if v > 0.0 { tv / v } else { 0.0 })
        .collect())
}

/// Solves a 3D linear-elastic boundary-value problem using F-bar/SRI stabilization by default.
pub fn solve_linear_elastic(
    mesh: &FemMesh,
    material: &IsotropicMaterial,
    formulation: ElementFormulation,
    nodal_forces: &[f64],
    bcs: &[DirichletBc],
) -> OpResult<LinearElasticSolution> {
    let materials = vec![*material; mesh.num_elements()];
    solve_linear_elastic_per_element(mesh, &materials, formulation, nodal_forces, bcs)
}

/// Solves a 3D linear-elastic boundary-value problem with per-element isotropic materials.
pub fn solve_linear_elastic_per_element(
    mesh: &FemMesh,
    materials: &[IsotropicMaterial],
    formulation: ElementFormulation,
    nodal_forces: &[f64],
    bcs: &[DirichletBc],
) -> OpResult<LinearElasticSolution> {
    let k_global = assemble_global_stiffness_per_element(mesh, materials, formulation)?;
    let solved = solve_linear_system_with_bcs(&k_global, nodal_forces, bcs)?;
    let nodal_dilatations = if matches!(formulation, ElementFormulation::FBarSri) {
        compute_tet4_nodal_dilatations(mesh, &solved.displacements)?
    } else {
        Vec::new()
    };

    Ok(LinearElasticSolution {
        displacements: solved.displacements,
        reactions: solved.reactions,
        residual_norm: solved.residual_norm,
        relative_residual: solved.relative_residual,
        nodal_dilatations,
    })
}
