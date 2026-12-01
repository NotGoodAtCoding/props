//! Linear orthotropic Periodic Boundary Condition (PBC) homogenization on voxel RVEs.
//!
//! Enforces `u(x + L_i) - u(x) = E_macro * L_i` via master-slave DOF condensation across the
//! 6 canonical Voigt unit strain modes `[eps_xx, eps_yy, eps_zz, gamma_xy, gamma_yz, gamma_zx]`,
//! solving all 6 modes with a single sparse Cholesky factorization of the condensed stiffness matrix.

use faer::linalg::solvers::Solve;
use faer::sparse::{CreationError, SparseColMat, Triplet};
use faer::{Col, Side};
use nalgebra::{Matrix3, SMatrix, SVector, Vector3};
use op_core::{OpError, OpResult};
use op_fem_core::{
    hex8_b_matrix, hex8_full_stiffness, hex8_gauss_points, hex8_jacobian_at, hex8_sri_stiffness,
    hex8_strain_and_stress_sri, ElementFormulation, FemElement, IsotropicMaterial,
};
use serde::{Deserialize, Serialize};

use crate::voxel_rve::PeriodicVoxelMesh;

/// Master-slave periodic DOF condensation map and rigid-body translation pin.
#[derive(Debug, Clone, PartialEq)]
pub struct PbcDofMap {
    /// Total unconstrained mesh DOFs (`3 * num_nodes`).
    pub total_dofs: usize,
    /// Number of canonical periodic master nodes.
    pub num_masters: usize,
    /// Index of the pinned canonical master node (all 3 translation DOFs fixed to `0`).
    pub pin_master_idx: usize,
    /// Number of reduced free DOFs (`3 * (num_masters - 1)`).
    pub num_reduced_dofs: usize,
    /// Maps each mesh node `0..num_nodes` to `Some(reduced_base_dof)` or `None` if pinned.
    pub node_to_reduced_base: Vec<Option<usize>>,
    /// Periodic shift vector `[sx * Lx, sy * Ly, sz * Lz]` (`mm`) of each node relative to its master.
    pub node_shift_mm: Vec<Vector3<f64>>,
}

impl PbcDofMap {
    /// Builds the master-slave PBC DOF condensation map for `rve` by pinning master node `0`.
    pub fn from_rve(rve: &PeriodicVoxelMesh) -> OpResult<Self> {
        rve.verify_periodic_topology()?;
        let num_nodes = rve.mesh.num_nodes();
        let num_masters = rve.periodicity.master_nodes.len();
        if num_masters < 2 {
            return Err(OpError::InvalidGeometry(
                "periodic RVE must have at least 2 canonical master nodes".to_string(),
            ));
        }

        let pin_master_idx = 0usize;
        let num_reduced_dofs = 3 * (num_masters - 1);
        let [lx, ly, lz] = rve.spec.cell_dims_mm;

        let mut node_to_reduced_base = Vec::with_capacity(num_nodes);
        let mut node_shift_mm = Vec::with_capacity(num_nodes);

        for nid in 0..num_nodes {
            let master_nid = rve.periodicity.node_master[nid];
            let dense_m = rve.periodicity.master_to_dense[master_nid].ok_or_else(|| {
                OpError::InvalidGeometry(format!(
                    "node {nid} maps to non-master node {master_nid}"
                ))
            })?;
            let red_base = if dense_m == pin_master_idx {
                None
            } else if dense_m < pin_master_idx {
                Some(3 * dense_m)
            } else {
                Some(3 * (dense_m - 1))
            };
            node_to_reduced_base.push(red_base);

            let [sx, sy, sz] = rve.periodicity.node_shift[nid];
            node_shift_mm.push(Vector3::new(
                sx as f64 * lx,
                sy as f64 * ly,
                sz as f64 * lz,
            ));
        }

        Ok(Self {
            total_dofs: 3 * num_nodes,
            num_masters,
            pin_master_idx,
            num_reduced_dofs,
            node_to_reduced_base,
            node_shift_mm,
        })
    }

    /// Computes the full-mesh PBC jump vector `g` (`g_p = E_macro * delta_L_p`) for symmetric
    /// macroscopic strain tensor `macro_strain_tensor`.
    pub fn macro_jump_vector(&self, macro_strain_tensor: &Matrix3<f64>) -> Vec<f64> {
        let mut g = vec![0.0; self.total_dofs];
        for (nid, shift) in self.node_shift_mm.iter().enumerate() {
            if shift.x == 0.0 && shift.y == 0.0 && shift.z == 0.0 {
                continue;
            }
            let j = macro_strain_tensor * shift;
            let base = 3 * nid;
            g[base] = j.x;
            g[base + 1] = j.y;
            g[base + 2] = j.z;
        }
        g
    }

    /// Expands reduced periodic DOFs `u_reduced` and jump `jump_g` into full-mesh displacements `u = P_red u_red + g`.
    pub fn expand_displacement(&self, u_reduced: &[f64], jump_g: &[f64]) -> OpResult<Vec<f64>> {
        if u_reduced.len() != self.num_reduced_dofs {
            return Err(OpError::invalid_parameter(
                "u_reduced",
                format!(
                    "expected {} reduced DOFs, got {}",
                    self.num_reduced_dofs,
                    u_reduced.len()
                ),
            ));
        }
        if jump_g.len() != self.total_dofs {
            return Err(OpError::invalid_parameter(
                "jump_g",
                format!(
                    "expected {} total DOFs, got {}",
                    self.total_dofs,
                    jump_g.len()
                ),
            ));
        }
        let mut u_full = jump_g.to_vec();
        for (nid, &red_base) in self.node_to_reduced_base.iter().enumerate() {
            if let Some(rb) = red_base {
                let gb = 3 * nid;
                u_full[gb] += u_reduced[rb];
                u_full[gb + 1] += u_reduced[rb + 1];
                u_full[gb + 2] += u_reduced[rb + 2];
            }
        }
        Ok(u_full)
    }

    /// Condenses an unconstrained sparse matrix `K_full` into `K_red = P_red^T K_full P_red`.
    pub fn condense_matrix(
        &self,
        k_full: &SparseColMat<usize, f64>,
    ) -> OpResult<SparseColMat<usize, f64>> {
        if k_full.nrows() != self.total_dofs || k_full.ncols() != self.total_dofs {
            return Err(OpError::invalid_parameter(
                "k_full",
                format!(
                    "expected {}x{} matrix, got {}x{}",
                    self.total_dofs,
                    self.total_dofs,
                    k_full.nrows(),
                    k_full.ncols()
                ),
            ));
        }
        let sym = k_full.symbolic();
        let mut triplets = Vec::with_capacity(k_full.compute_nnz());
        for col in 0..self.total_dofs {
            let col_node = col / 3;
            let col_comp = col % 3;
            let Some(red_col_base) = self.node_to_reduced_base[col_node] else {
                continue;
            };
            let red_col = red_col_base + col_comp;
            let rows = sym.row_idx_of_col(col);
            let vals = k_full.val_of_col(col);
            for (row, &val) in rows.zip(vals.iter()) {
                let row_node = row / 3;
                let row_comp = row % 3;
                if let Some(red_row_base) = self.node_to_reduced_base[row_node] {
                    triplets.push(Triplet::new(red_row_base + row_comp, red_col, val));
                }
            }
        }
        SparseColMat::<usize, f64>::try_new_from_triplets(
            self.num_reduced_dofs,
            self.num_reduced_dofs,
            &triplets,
        )
        .map_err(|e| map_creation_error("k_red", e))
    }

    /// Condenses a full-DOF force/residual vector `f_full` into `f_red = P_red^T f_full`.
    pub fn condense_vector(&self, vec_full: &[f64]) -> OpResult<Vec<f64>> {
        if vec_full.len() != self.total_dofs {
            return Err(OpError::invalid_parameter(
                "vec_full",
                format!(
                    "expected {} DOFs, got {}",
                    self.total_dofs,
                    vec_full.len()
                ),
            ));
        }
        let mut vec_red = vec![0.0; self.num_reduced_dofs];
        for (nid, &red_base) in self.node_to_reduced_base.iter().enumerate() {
            if let Some(rb) = red_base {
                let gb = 3 * nid;
                vec_red[rb] += vec_full[gb];
                vec_red[rb + 1] += vec_full[gb + 1];
                vec_red[rb + 2] += vec_full[gb + 2];
            }
        }
        Ok(vec_red)
    }
}

/// Homogenized orthotropic / transversely isotropic effective elastic constants (`MPa`).
///
/// Voigt component order is `[xx, yy, zz, xy, yz, zx]` with `+Z` as the axial build/limb axis
/// and `X, Y` as transverse/radial axes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrthotropicProperties {
    /// Effective Young's modulus along `X` (`MPa`).
    pub e_x_mpa: f64,
    /// Effective Young's modulus along `Y` (`MPa`).
    pub e_y_mpa: f64,
    /// Effective Young's modulus along `Z` (`MPa`).
    pub e_z_mpa: f64,
    /// Axial Young's modulus along `+Z` (`= e_z_mpa`) in `MPa`.
    pub e_axial_mpa: f64,
    /// Mean radial/transverse Young's modulus `0.5 * (e_x_mpa + e_y_mpa)` in `MPa`.
    pub e_radial_mpa: f64,
    /// Effective Poisson's ratio `nu_xy = -eps_y / eps_x` under uniaxial `X` stress.
    pub nu_xy: f64,
    /// Effective Poisson's ratio `nu_xz = -eps_z / eps_x` under uniaxial `X` stress.
    pub nu_xz: f64,
    /// Effective Poisson's ratio `nu_yz = -eps_z / eps_y` under uniaxial `Y` stress.
    pub nu_yz: f64,
    /// Effective directional Poisson's ratio `nu_zx = -eps_x / eps_z` under uniaxial `Z` stress.
    pub nu_zx: f64,
    /// Effective directional Poisson's ratio `nu_zy = -eps_y / eps_z` under uniaxial `Z` stress.
    pub nu_zy: f64,
    /// Mean axial-to-radial Poisson's ratio `0.5 * (nu_zx + nu_zy)` (`< 0` for auxetic cells).
    pub nu_axial_radial: f64,
    /// Effective shear modulus `G_xy` (`MPa`).
    pub g_xy_mpa: f64,
    /// Effective shear modulus `G_yz` (`MPa`).
    pub g_yz_mpa: f64,
    /// Effective shear modulus `G_zx` (`MPa`).
    pub g_zx_mpa: f64,
    /// Symmetrized `6x6` homogenized stiffness matrix `C_eff` (`MPa`).
    pub stiffness_voigt: [[f64; 6]; 6],
    /// Homogenized `6x6` compliance matrix `S_eff = C_eff^{-1}` (`MPa^-1`).
    pub compliance_voigt: [[f64; 6]; 6],
    /// Solid volume fraction of the meshed RVE.
    pub relative_density: f64,
}

/// Solution data for one of the 6 canonical PBC homogenization strain modes.
#[derive(Debug, Clone, PartialEq)]
pub struct PbcModeSolution {
    /// Mode index `0..6` in `[xx, yy, zz, xy, yz, zx]` Voigt order.
    pub mode_index: usize,
    /// Applied canonical macroscopic unit strain vector.
    pub macro_strain: [f64; 6],
    /// Full-mesh displacement vector `[ux_0, uy_0, uz_0, ...]` (`mm`).
    pub displacements: Vec<f64>,
    /// Volume-averaged macroscopic Cauchy stress (`MPa`) recovered from element integration.
    pub macro_stress_volume_avg: [f64; 6],
    /// Relative linear solve residual `||K_red u_red - rhs_red||_2 / max(||rhs_red||_2, 1.0)`.
    pub relative_residual: f64,
}

/// Full output of 6-mode linear PBC homogenization on a [`PeriodicVoxelMesh`].
#[derive(Debug, Clone, PartialEq)]
pub struct PbcLinearResult {
    /// Extracted orthotropic effective elastic constants and 6x6 tensors.
    pub properties: OrthotropicProperties,
    /// Individual solutions for each of the 6 canonical unit strain modes.
    pub modes: [PbcModeSolution; 6],
    /// Maximum relative linear residual across all 6 modes.
    pub max_relative_residual: f64,
    /// Maximum asymmetry `max |C_ij - C_ji|` (`MPa`) before symmetrization.
    pub max_symmetry_error: f64,
    /// Maximum discrepancy `max |C_energy - C_stress_avg|` (`MPa`) verifying Hill-Mandel equivalence.
    pub max_stress_energy_diff: f64,
}

/// Converts a Voigt engineering strain vector `[exx, eyy, ezz, gxy, gyz, gzx]` into a symmetric 3x3 strain tensor.
pub fn voigt_strain_to_tensor(voigt: &[f64; 6]) -> Matrix3<f64> {
    let gxy = 0.5 * voigt[3];
    let gyz = 0.5 * voigt[4];
    let gzx = 0.5 * voigt[5];
    Matrix3::new(
        voigt[0], gxy, gzx, //
        gxy, voigt[1], gyz, //
        gzx, gyz, voigt[2],
    )
}

/// Runs 6-mode linear PBC homogenization for a uniform isotropic base material.
pub fn solve_pbc_linear(
    rve: &PeriodicVoxelMesh,
    material: &IsotropicMaterial,
    formulation: ElementFormulation,
) -> OpResult<PbcLinearResult> {
    let materials = vec![*material; rve.mesh.num_elements()];
    solve_pbc_linear_internal(rve, &materials, true, formulation)
}

/// Runs 6-mode linear PBC homogenization with per-element isotropic base materials.
pub fn solve_pbc_linear_per_element(
    rve: &PeriodicVoxelMesh,
    materials: &[IsotropicMaterial],
    formulation: ElementFormulation,
) -> OpResult<PbcLinearResult> {
    if materials.len() != rve.mesh.num_elements() {
        return Err(OpError::invalid_parameter(
            "materials",
            format!(
                "expected {} element materials, got {}",
                rve.mesh.num_elements(),
                materials.len()
            ),
        ));
    }
    solve_pbc_linear_internal(rve, materials, false, formulation)
}

fn solve_pbc_linear_internal(
    rve: &PeriodicVoxelMesh,
    materials: &[IsotropicMaterial],
    uniform_material: bool,
    formulation: ElementFormulation,
) -> OpResult<PbcLinearResult> {
    let dof_map = PbcDofMap::from_rve(rve)?;
    let n_elems = rve.mesh.num_elements();
    if n_elems == 0 {
        return Err(OpError::InvalidGeometry(
            "RVE mesh contains zero elements".to_string(),
        ));
    }

    // Build 6 canonical unit strain modes and their jump vectors.
    let mut unit_strains = [[0.0_f64; 6]; 6];
    let mut jump_vectors: Vec<Vec<f64>> = Vec::with_capacity(6);
    for (k, strain) in unit_strains.iter_mut().enumerate() {
        strain[k] = 1.0;
        let eps_mat = voigt_strain_to_tensor(strain);
        jump_vectors.push(dof_map.macro_jump_vector(&eps_mat));
    }

    // Precompute cached voxel stiffness when material and voxel geometry are uniform.
    let cached_k: Option<SMatrix<f64, 24, 24>> = if uniform_material {
        let coords = hex_coords(&rve.mesh, 0)?;
        Some(element_hex_stiffness(&coords, &materials[0], 0, formulation)?)
    } else {
        None
    };

    let n_red = dof_map.num_reduced_dofs;
    let mut triplets: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(n_elems * 300);
    let mut rhs_modes = vec![vec![0.0_f64; n_red]; 6];

    for (elem_id, elem) in rve.mesh.elements.iter().enumerate() {
        let FemElement::Hex8(nodes) = elem else {
            return Err(OpError::InvalidGeometry(format!(
                "PBC voxel solver requires Hex8 elements (found non-Hex8 at element {elem_id})"
            )));
        };

        let k_e = if let Some(ref k_cached) = cached_k {
            *k_cached
        } else {
            let coords = hex_coords(&rve.mesh, elem_id)?;
            element_hex_stiffness(&coords, &materials[elem_id], elem_id, formulation)?
        };

        let mut red_bases = [None; 8];
        let mut has_shift = false;
        for a in 0..8 {
            let nid = nodes[a];
            red_bases[a] = dof_map.node_to_reduced_base[nid];
            let sh = &dof_map.node_shift_mm[nid];
            if sh.x != 0.0 || sh.y != 0.0 || sh.z != 0.0 {
                has_shift = true;
            }
        }

        // Scatter element stiffness into condensed K_red (lower triangle only for fast Cholesky).
        for (a, &ra_opt) in red_bases.iter().enumerate() {
            let Some(ra_base) = ra_opt else {
                continue;
            };
            for ca in 0..3 {
                let row = ra_base + ca;
                let la = 3 * a + ca;
                for (b, &rb_opt) in red_bases.iter().enumerate() {
                    let Some(rb_base) = rb_opt else {
                        continue;
                    };
                    for cb in 0..3 {
                        let col = rb_base + cb;
                        if row >= col {
                            let val = k_e[(la, 3 * b + cb)];
                            if val != 0.0 {
                                triplets.push(Triplet::new(row, col, val));
                            }
                        }
                    }
                }
            }
        }

        // Accumulate rhs_red = -P_red^T K_full g_k (only boundary-wrapping elements contribute).
        if has_shift {
            for mode in 0..6 {
                let g = &jump_vectors[mode];
                let mut g_e = SVector::<f64, 24>::zeros();
                for (a, &nid) in nodes.iter().enumerate() {
                    let gb = 3 * nid;
                    g_e[3 * a] = g[gb];
                    g_e[3 * a + 1] = g[gb + 1];
                    g_e[3 * a + 2] = g[gb + 2];
                }
                let f_e = -(k_e * g_e);
                let rhs = &mut rhs_modes[mode];
                for (a, &ra_opt) in red_bases.iter().enumerate() {
                    if let Some(ra_base) = ra_opt {
                        rhs[ra_base] += f_e[3 * a];
                        rhs[ra_base + 1] += f_e[3 * a + 1];
                        rhs[ra_base + 2] += f_e[3 * a + 2];
                    }
                }
            }
        }
    }

    let k_red = SparseColMat::<usize, f64>::try_new_from_triplets(n_red, n_red, &triplets)
        .map_err(|e| map_creation_error("k_red", e))?;

    let llt = k_red.sp_cholesky(Side::Lower).map_err(|err| {
        OpError::solver_did_not_converge(
            "faer_pbc_cholesky",
            1,
            f64::NAN,
            format!("PBC condensed stiffness Cholesky factorization failed: {err:?}"),
        )
    })?;

    let mut u_full_modes: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::new());
    let mut mode_residuals = [0.0_f64; 6];
    let mut max_relative_residual = 0.0_f64;

    for mode in 0..6 {
        let rhs_col = Col::from_fn(n_red, |i| rhs_modes[mode][i]);
        let sol_col = llt.solve(&rhs_col);
        let mut u_red = Vec::with_capacity(n_red);
        for i in 0..n_red {
            let v = sol_col[i];
            if !v.is_finite() {
                return Err(OpError::solver_did_not_converge(
                    "faer_pbc_cholesky",
                    1,
                    f64::NAN,
                    format!("non-finite reduced displacement at mode {mode}, DOF {i}"),
                ));
            }
            u_red.push(v);
        }

        // Verify residual ||K_red u_red - rhs_red||_2 using symmetric lower-triangular matvec.
        let ku = sym_lower_matvec(&k_red, &u_red);
        let mut r2 = 0.0_f64;
        let mut b2 = 0.0_f64;
        for i in 0..n_red {
            let diff = ku[i] - rhs_modes[mode][i];
            r2 += diff * diff;
            b2 += rhs_modes[mode][i] * rhs_modes[mode][i];
        }
        let rel = r2.sqrt() / b2.sqrt().max(1.0);
        if !rel.is_finite() || rel > 1e-7 {
            return Err(OpError::solver_did_not_converge(
                "faer_pbc_cholesky",
                1,
                r2.sqrt(),
                format!("PBC mode {mode} residual too large (relative={rel:.3e})"),
            ));
        }
        mode_residuals[mode] = rel;
        max_relative_residual = max_relative_residual.max(rel);
        u_full_modes[mode] = dof_map.expand_displacement(&u_red, &jump_vectors[mode])?;
    }

    // Recover homogenized 6x6 stiffness via both Hill-Mandel strain energy and volume-averaged stress.
    let v_rve = rve.spec.total_volume_mm3();
    let v_elem =
        rve.voxel_dims_mm[0] * rve.voxel_dims_mm[1] * rve.voxel_dims_mm[2];
    let mut c_energy = SMatrix::<f64, 6, 6>::zeros();
    let mut c_stress = SMatrix::<f64, 6, 6>::zeros();

    for (elem_id, elem) in rve.mesh.elements.iter().enumerate() {
        let FemElement::Hex8(nodes) = elem else {
            unreachable!("validated Hex8 above");
        };
        let coords = hex_coords(&rve.mesh, elem_id)?;
        let k_e = if let Some(ref k_cached) = cached_k {
            *k_cached
        } else {
            element_hex_stiffness(&coords, &materials[elem_id], elem_id, formulation)?
        };
        let mat = &materials[elem_id];

        let mut u_elems = [SVector::<f64, 24>::zeros(); 6];
        let mut ku_elems = [SVector::<f64, 24>::zeros(); 6];
        for m in 0..6 {
            let u_m = &u_full_modes[m];
            let ue = &mut u_elems[m];
            for (a, &nid) in nodes.iter().enumerate() {
                let gb = 3 * nid;
                ue[3 * a] = u_m[gb];
                ue[3 * a + 1] = u_m[gb + 1];
                ue[3 * a + 2] = u_m[gb + 2];
            }
            ku_elems[m] = k_e * (*ue);

            let (_strain, stress) =
                hex_element_strain_and_stress(&coords, ue, mat, elem_id, formulation)?;
            for row in 0..6 {
                c_stress[(row, m)] += v_elem * stress[row];
            }
        }

        for i in 0..6 {
            for j in i..6 {
                let e_ij = u_elems[i].dot(&ku_elems[j]);
                c_energy[(i, j)] += e_ij;
                if i != j {
                    c_energy[(j, i)] += e_ij;
                }
            }
        }
    }

    c_energy /= v_rve;
    c_stress /= v_rve;

    let mut max_symmetry_error = 0.0_f64;
    let mut max_stress_energy_diff = 0.0_f64;
    for i in 0..6 {
        for j in 0..6 {
            max_symmetry_error = max_symmetry_error.max((c_stress[(i, j)] - c_stress[(j, i)]).abs());
            max_stress_energy_diff =
                max_stress_energy_diff.max((c_energy[(i, j)] - c_stress[(i, j)]).abs());
        }
    }

    let c_sym = (c_energy + c_energy.transpose()) * 0.5;
    if c_sym.cholesky().is_none() {
        return Err(OpError::solver_did_not_converge(
            "pbc_homogenization",
            1,
            f64::NAN,
            format!(
                "homogenized stiffness matrix is singular or indefinite (percolates={:?})",
                rve.percolates
            ),
        ));
    }
    let s_eff = c_sym.try_inverse().ok_or_else(|| {
        OpError::solver_did_not_converge(
            "pbc_homogenization",
            1,
            f64::NAN,
            "failed to invert homogenized stiffness matrix",
        )
    })?;

    let properties = extract_orthotropic_properties(&c_sym, &s_eff, rve.relative_density)?;

    let mut modes_vec = Vec::with_capacity(6);
    for m in 0..6 {
        let mut macro_stress = [0.0_f64; 6];
        for r in 0..6 {
            macro_stress[r] = c_stress[(r, m)];
        }
        modes_vec.push(PbcModeSolution {
            mode_index: m,
            macro_strain: unit_strains[m],
            displacements: std::mem::take(&mut u_full_modes[m]),
            macro_stress_volume_avg: macro_stress,
            relative_residual: mode_residuals[m],
        });
    }
    let modes: [PbcModeSolution; 6] = modes_vec.try_into().expect("exactly 6 modes");

    Ok(PbcLinearResult {
        properties,
        modes,
        max_relative_residual,
        max_symmetry_error,
        max_stress_energy_diff,
    })
}

fn extract_orthotropic_properties(
    c_eff: &SMatrix<f64, 6, 6>,
    s_eff: &SMatrix<f64, 6, 6>,
    relative_density: f64,
) -> OpResult<OrthotropicProperties> {
    let e_x_mpa = 1.0 / s_eff[(0, 0)];
    let e_y_mpa = 1.0 / s_eff[(1, 1)];
    let e_z_mpa = 1.0 / s_eff[(2, 2)];
    let g_xy_mpa = 1.0 / s_eff[(3, 3)];
    let g_yz_mpa = 1.0 / s_eff[(4, 4)];
    let g_zx_mpa = 1.0 / s_eff[(5, 5)];

    for (name, val) in [
        ("e_x_mpa", e_x_mpa),
        ("e_y_mpa", e_y_mpa),
        ("e_z_mpa", e_z_mpa),
        ("g_xy_mpa", g_xy_mpa),
        ("g_yz_mpa", g_yz_mpa),
        ("g_zx_mpa", g_zx_mpa),
    ] {
        if !val.is_finite() || val <= 0.0 {
            return Err(OpError::solver_did_not_converge(
                "pbc_homogenization",
                1,
                f64::NAN,
                format!("non-positive effective modulus {name} = {val}"),
            ));
        }
    }

    let nu_xy = -s_eff[(1, 0)] / s_eff[(0, 0)];
    let nu_xz = -s_eff[(2, 0)] / s_eff[(0, 0)];
    let nu_yz = -s_eff[(2, 1)] / s_eff[(1, 1)];
    let nu_zx = -s_eff[(0, 2)] / s_eff[(2, 2)];
    let nu_zy = -s_eff[(1, 2)] / s_eff[(2, 2)];

    let mut stiffness_voigt = [[0.0_f64; 6]; 6];
    let mut compliance_voigt = [[0.0_f64; 6]; 6];
    for r in 0..6 {
        for c in 0..6 {
            stiffness_voigt[r][c] = c_eff[(r, c)];
            compliance_voigt[r][c] = s_eff[(r, c)];
        }
    }

    Ok(OrthotropicProperties {
        e_x_mpa,
        e_y_mpa,
        e_z_mpa,
        e_axial_mpa: e_z_mpa,
        e_radial_mpa: 0.5 * (e_x_mpa + e_y_mpa),
        nu_xy,
        nu_xz,
        nu_yz,
        nu_zx,
        nu_zy,
        nu_axial_radial: 0.5 * (nu_zx + nu_zy),
        g_xy_mpa,
        g_yz_mpa,
        g_zx_mpa,
        stiffness_voigt,
        compliance_voigt,
        relative_density,
    })
}

fn hex_coords(mesh: &op_fem_core::FemMesh, elem_id: usize) -> OpResult<[nalgebra::Point3<f64>; 8]> {
    match mesh.elements.get(elem_id) {
        Some(FemElement::Hex8(n)) => Ok([
            mesh.nodes[n[0]],
            mesh.nodes[n[1]],
            mesh.nodes[n[2]],
            mesh.nodes[n[3]],
            mesh.nodes[n[4]],
            mesh.nodes[n[5]],
            mesh.nodes[n[6]],
            mesh.nodes[n[7]],
        ]),
        _ => Err(OpError::InvalidGeometry(format!(
            "expected Hex8 element at index {elem_id}"
        ))),
    }
}

fn element_hex_stiffness(
    coords: &[nalgebra::Point3<f64>; 8],
    mat: &IsotropicMaterial,
    elem_id: usize,
    formulation: ElementFormulation,
) -> OpResult<SMatrix<f64, 24, 24>> {
    match formulation {
        ElementFormulation::FBarSri => hex8_sri_stiffness(coords, mat, elem_id),
        ElementFormulation::StandardFullIntegration => hex8_full_stiffness(coords, mat, elem_id),
    }
}

fn hex_element_strain_and_stress(
    coords: &[nalgebra::Point3<f64>; 8],
    u_elem: &SVector<f64, 24>,
    mat: &IsotropicMaterial,
    elem_id: usize,
    formulation: ElementFormulation,
) -> OpResult<(SVector<f64, 6>, SVector<f64, 6>)> {
    match formulation {
        ElementFormulation::FBarSri => hex8_strain_and_stress_sri(coords, u_elem, mat, elem_id),
        ElementFormulation::StandardFullIntegration => {
            let d = mat.constitutive_matrix();
            let mut strain_sum = SVector::<f64, 6>::zeros();
            let mut stress_sum = SVector::<f64, 6>::zeros();
            let mut vol = 0.0_f64;
            for (xi, eta, zeta) in hex8_gauss_points() {
                let (jac, det_j, ref_grads) = hex8_jacobian_at(coords, xi, eta, zeta, elem_id)?;
                let inv_t = jac.transpose().try_inverse().ok_or(OpError::InvertedElement {
                    element_id: elem_id,
                    jacobian: det_j,
                })?;
                let mut grads = [Vector3::zeros(); 8];
                for a in 0..8 {
                    grads[a] = inv_t * ref_grads[a];
                }
                let b = hex8_b_matrix(&grads);
                let eps = b * u_elem;
                let sig = d * eps;
                strain_sum += eps * det_j;
                stress_sum += sig * det_j;
                vol += det_j;
            }
            Ok((strain_sum / vol, stress_sum / vol))
        }
    }
}

/// Symmetric matrix-vector product `y = A * x` where `A` stores only the lower triangle (`row >= col`).
fn sym_lower_matvec(mat_lower: &SparseColMat<usize, f64>, x: &[f64]) -> Vec<f64> {
    let n = mat_lower.nrows();
    let mut y = vec![0.0_f64; n];
    let sym = mat_lower.symbolic();
    for col in 0..n {
        let x_col = x[col];
        let rows = sym.row_idx_of_col(col);
        let vals = mat_lower.val_of_col(col);
        for (row, &val) in rows.zip(vals.iter()) {
            if row == col {
                y[row] += val * x_col;
            } else if row > col {
                y[row] += val * x_col;
                y[col] += val * x[row];
            }
        }
    }
    y
}

fn map_creation_error(name: &str, err: CreationError) -> OpError {
    OpError::invalid_parameter(name, format!("sparse matrix construction failed: {err:?}"))
}

#[cfg(test)]
mod tests {
    use op_lattice::{TopologyKind, UnitCellSpec};

    use super::*;
    use crate::voxel_rve::VoxelGridSpec;

    #[test]
    fn pbc_linear_solid_cube_sanity_check() {
        let e_base = 26.0;
        for &nu in &[0.30, 0.48] {
            let mat = IsotropicMaterial::new(e_base, nu).unwrap();
            let spec = VoxelGridSpec::new([6, 6, 8], [6.0, 6.0, 14.4]).unwrap();
            let rve = PeriodicVoxelMesh::solid_cube(spec).unwrap();
            assert_eq!(rve.percolates, [true, true, true]);
            assert!((rve.relative_density - 1.0).abs() < 1e-12);
            assert_eq!(rve.periodicity.opposite_face_pairs[0].len(), 7 * 9);
            assert_eq!(rve.periodicity.opposite_face_pairs[1].len(), 7 * 9);
            assert_eq!(rve.periodicity.opposite_face_pairs[2].len(), 7 * 7);

            let res = solve_pbc_linear(&rve, &mat, ElementFormulation::FBarSri).unwrap();
            let props = &res.properties;

            let rel_err_axial = (props.e_axial_mpa - e_base).abs() / e_base;
            let rel_err_radial = (props.e_radial_mpa - e_base).abs() / e_base;
            assert!(
                rel_err_axial < 1e-3,
                "E_axial={:.6} vs E_base={e_base} (err={rel_err_axial:.3e}, nu={nu})",
                props.e_axial_mpa
            );
            assert!(
                rel_err_radial < 1e-3,
                "E_radial={:.6} vs E_base={e_base} (err={rel_err_radial:.3e}, nu={nu})",
                props.e_radial_mpa
            );
            assert!(
                (props.nu_axial_radial - nu).abs() < 1e-3,
                "nu_axial_radial={:.6} vs nu={nu}",
                props.nu_axial_radial
            );

            let expected_g = mat.lame_mu();
            for g in [props.g_xy_mpa, props.g_yz_mpa, props.g_zx_mpa] {
                assert!(
                    (g - expected_g).abs() / expected_g < 1e-3,
                    "G={g:.6} vs mu={expected_g:.6}"
                );
            }
            assert!(res.max_relative_residual < 1e-10);
            assert!(res.max_symmetry_error < 1e-9);
            assert!(res.max_stress_energy_diff < 1e-9);
        }
    }

    #[test]
    fn pbc_linear_auxetic_negative_poisson_ratio() {
        let tpu_95a = IsotropicMaterial::new(26.0, 0.45).unwrap();
        let cell = UnitCellSpec::new(TopologyKind::ReEntrantAuxetic, 10.0, 0.18).unwrap();
        let rve = PeriodicVoxelMesh::from_unit_cell(&cell, [24, 24, 24]).unwrap();
        rve.verify_periodic_topology().unwrap();
        assert_eq!(rve.percolates, [true, true, true]);
        assert!(!rve.periodicity.opposite_face_pairs[0].is_empty());
        assert!(!rve.periodicity.opposite_face_pairs[1].is_empty());
        assert!(!rve.periodicity.opposite_face_pairs[2].is_empty());

        let res = solve_pbc_linear(&rve, &tpu_95a, ElementFormulation::FBarSri).unwrap();
        let props = &res.properties;

        assert!(
            props.nu_axial_radial < 0.0,
            "expected negative directional Poisson's ratio for ReEntrantAuxetic, got nu_axial_radial={:.4} (nu_zx={:.4}, nu_zy={:.4})",
            props.nu_axial_radial,
            props.nu_zx,
            props.nu_zy
        );
        assert!(props.nu_zx < 0.0 && props.nu_zy < 0.0);
        assert!(props.e_axial_mpa > 0.0 && props.e_axial_mpa < tpu_95a.youngs_modulus_mpa);
        assert!(props.e_radial_mpa > 0.0 && props.e_radial_mpa < tpu_95a.youngs_modulus_mpa);
        assert!(res.max_relative_residual < 1e-7);
        assert!(res.max_symmetry_error < 1e-5);
        assert!(res.max_stress_energy_diff < 1e-5);
    }

    #[test]
    fn pbc_linear_gyroid_and_offset_diamond_orthotropic_properties() {
        let tpu_85a = IsotropicMaterial::new(12.0, 0.48).unwrap();

        let gyroid_spec = UnitCellSpec::new(TopologyKind::Gyroid, 24.0, 0.30).unwrap();
        let gyroid_rve = PeriodicVoxelMesh::from_unit_cell(&gyroid_spec, [24, 24, 24]).unwrap();
        assert_eq!(gyroid_rve.percolates, [true, true, true]);
        let gyroid_res = solve_pbc_linear(&gyroid_rve, &tpu_85a, ElementFormulation::FBarSri).unwrap();
        assert!(gyroid_res.properties.e_axial_mpa > 0.0);
        assert!(gyroid_res.properties.e_radial_mpa > 0.0);
        assert!(gyroid_res.properties.nu_axial_radial > 0.0);
        assert!(
            (gyroid_res.properties.e_axial_mpa - gyroid_res.properties.e_radial_mpa).abs()
                / gyroid_res.properties.e_axial_mpa
                < 0.05
        );
        assert!(gyroid_res.max_stress_energy_diff < 1e-5);

        let diamond_spec = UnitCellSpec::new(TopologyKind::OffsetDiamond, 12.0, 0.30).unwrap();
        let diamond_rve = PeriodicVoxelMesh::from_unit_cell(&diamond_spec, [24, 24, 24]).unwrap();
        assert_eq!(diamond_rve.percolates, [true, true, true]);
        let diamond_res =
            solve_pbc_linear(&diamond_rve, &tpu_85a, ElementFormulation::FBarSri).unwrap();
        assert!(diamond_res.properties.e_axial_mpa > 0.0);
        assert!(diamond_res.properties.e_radial_mpa > 0.0);
        assert!(diamond_res.properties.nu_axial_radial > 0.0);
        assert!(
            (diamond_res.properties.e_axial_mpa - diamond_res.properties.e_radial_mpa).abs()
                / diamond_res.properties.e_axial_mpa
                < 0.05
        );
        assert!(diamond_res.max_stress_energy_diff < 1e-5);
    }

    #[test]
    fn pbc_linear_prunes_floating_islands_and_rejects_invalid_rves() {
        // 1. All-void mask -> InvalidGeometry.
        let grid = VoxelGridSpec::new([6, 6, 6], [6.0, 6.0, 6.0]).unwrap();
        let empty = vec![false; grid.total_voxels()];
        assert!(matches!(
            PeriodicVoxelMesh::from_voxel_mask(grid, &empty),
            Err(OpError::InvalidGeometry(_))
        ));

        // 2. Wrong mask length -> InvalidParameter.
        assert!(matches!(
            PeriodicVoxelMesh::from_voxel_mask(grid, &[true; 10]),
            Err(OpError::InvalidParameter { .. })
        ));

        // 3. Solid cube + floating island in a 6x6x6 grid:
        // Actually make a cross-shaped 3D percolating pillar plus one detached single-voxel island.
        let mut mask = vec![false; 6 * 6 * 6];
        let vox = |x: usize, y: usize, z: usize| (z * 6 + y) * 6 + x;
        for i in 0..6 {
            // 3 orthogonal bars crossing at (2,2,2) -> 1 connected percolating component.
            mask[vox(i, 2, 2)] = true;
            mask[vox(2, i, 2)] = true;
            mask[vox(2, 2, i)] = true;
        }
        // Detached island at (5,5,5) (wait: (5,5,5) doesn't touch (2,*,*) periodically!).
        mask[vox(5, 5, 5)] = true;
        let rve = PeriodicVoxelMesh::from_voxel_mask(grid, &mask).unwrap();
        assert_eq!(rve.component_count, 2);
        assert_eq!(rve.raw_solid_count, 17);
        assert_eq!(rve.active_voxels.len(), 16);
        assert_eq!(rve.percolates, [true, true, true]);

        // 4. Non-percolating slab (no Z connection) must return SolverDidNotConverge instead of NaN/garbage.
        let mut slab = vec![false; 6 * 6 * 6];
        for y in 0..6 {
            for x in 0..6 {
                slab[vox(x, y, 2)] = true;
            }
        }
        let slab_rve = PeriodicVoxelMesh::from_voxel_mask(grid, &slab).unwrap();
        assert_eq!(slab_rve.percolates, [true, true, false]);
        let mat = IsotropicMaterial::new(10.0, 0.3).unwrap();
        let res = solve_pbc_linear(&slab_rve, &mat, ElementFormulation::FBarSri);
        assert!(matches!(res, Err(OpError::SolverDidNotConverge { .. })));
    }
}
