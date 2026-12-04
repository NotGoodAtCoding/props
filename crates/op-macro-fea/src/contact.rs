//! Unilateral penalty and Augmented-Lagrangian contact against the rigid `socket_inner_sdf`.
//!
//! Uses Rockafellar-Wets `C^1` smooth Augmented-Lagrangian normal penalty potential:
//! ```text
//! p_aug,i(g_i) = max(0, lambda_i + k_p * g_i)
//! Phi_i(g_i)   = (1 / (2 * k_p)) * (p_aug,i(g_i)^2 - lambda_i^2)
//! ```
//! where `g_i = socket_inner_sdf(X_i + u_i)` (`> 0` denotes penetration into the rigid socket
//! wall, `<= 0` denotes free cavity clearance).
//!
//! When `ContactConfig::smooth_grid_voxel_size_mm` is enabled (default `4.0 mm`), the rigid socket
//! SDF is pre-sampled onto a `C^2` tricubic B-spline grid [`TricubicSdfGrid`] for `O(1)`
//! crease-free evaluation and exact analytical gradients during Newton-Raphson, followed by
//! exact penetration verification against the caller's `socket_inner_sdf`.

use std::sync::Arc;

use nalgebra::{Matrix3, Point3, Vector3};
use op_core::{math3d, OpError, OpResult, ScalarField};
use op_fem_core::{
    node_displacement, recover_neo_hookean_element_states, solve_newton_raphson_with_cache,
    DirichletBc, ElementFormulation, HyperelasticSolution, NeoHookeanElementState,
    NeoHookeanMaterial, NeoHookeanScratch, NewtonConfig, NonlinearEvaluation, NonlinearSystem,
    PreparedNeoHookeanMesh, SparseLdlt,
};
use op_rve::{query_tpu_rve, RveTopology, TpuFilament};
use serde::{Deserialize, Serialize};

use crate::extruded_mesh::ExtrudedLinerMesh;
use crate::smooth_sdf::FdSmoothSdf;
pub use crate::smooth_sdf::{SmoothSdfField, TricubicSdfGrid};
use crate::winkler_limb::WinklerFoundation;

#[inline]
fn project_3x3_psd(m: &Matrix3<f64>) -> Matrix3<f64> {
    let arr = [
        [m[(0, 0)], 0.5 * (m[(0, 1)] + m[(1, 0)]), 0.5 * (m[(0, 2)] + m[(2, 0)])],
        [0.5 * (m[(0, 1)] + m[(1, 0)]), m[(1, 1)], 0.5 * (m[(1, 2)] + m[(2, 1)])],
        [0.5 * (m[(0, 2)] + m[(2, 0)]), 0.5 * (m[(1, 2)] + m[(2, 1)]), m[(2, 2)]],
    ];
    let (evals, evecs) = math3d::jacobi_eigen_3x3(arr, 24);
    let mut out = Matrix3::zeros();
    for k in 0..3 {
        let lam = evals[k].max(0.0);
        if lam > 0.0 {
            let v = Vector3::new(evecs[k].x, evecs[k].y, evecs[k].z);
            out += (v * v.transpose()) * lam;
        }
    }
    out
}

/// Configuration for unilateral rigid-socket contact and Augmented-Lagrangian outer iterations.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContactConfig {
    /// Initial contact penalty stiffness per unit area (`MPa/mm` = `N/mm^3`).
    pub penalty_stiffness_mpa_per_mm: f64,
    /// Enable outer Augmented-Lagrangian multiplier updates (`lambda_i += k_p * g_i`).
    pub use_augmented_lagrangian: bool,
    /// Maximum outer Augmented-Lagrangian iterations (ignored when `use_augmented_lagrangian == false`).
    pub max_al_iterations: usize,
    /// Maximum permissible rigid-socket penetration (`mm`). Exceeding this after the AL budget fails cleanly.
    pub target_max_penetration_mm: f64,
    /// Penalty growth factor between AL outer iterations when penetration exceeds target (`>= 1.0`).
    pub penalty_growth_factor: f64,
    /// Upper cap on escalated penalty stiffness (`MPa/mm`).
    pub max_penalty_stiffness_mpa_per_mm: f64,
    /// Central finite-difference step (`mm`) when evaluating direct non-grid SDF gradients.
    pub grad_fd_step_mm: f64,
    /// Optional voxel spacing (`mm`) for pre-sampling `socket_inner_sdf` onto a `C^2`
    /// [`TricubicSdfGrid`] (default `Some(4.0)` for fast, crease-free Newton convergence).
    /// Final penetration is always verified against the exact caller-supplied `socket_inner_sdf`.
    pub smooth_grid_voxel_size_mm: Option<f64>,
    /// Volumetric stabilization formulation (`FBarSri` by default for near-incompressible TPU).
    pub formulation: ElementFormulation,
    /// Inner Newton-Raphson solver configuration.
    pub newton_config: NewtonConfig,
}

impl Default for ContactConfig {
    fn default() -> Self {
        Self {
            penalty_stiffness_mpa_per_mm: 80.0,
            use_augmented_lagrangian: true,
            max_al_iterations: 8,
            target_max_penetration_mm: 0.03,
            penalty_growth_factor: 2.0,
            max_penalty_stiffness_mpa_per_mm: 2_500.0,
            grad_fd_step_mm: 1e-4,
            smooth_grid_voxel_size_mm: Some(4.0),
            formulation: ElementFormulation::FBarSri,
            newton_config: NewtonConfig {
                num_load_steps: 4,
                max_iterations: 40,
                relative_tolerance: 1e-6,
                absolute_tolerance: 1e-5,
                armijo_c1: 1e-4,
                line_search_shrink: 0.5,
                max_line_search_steps: 24,
                max_step_bisections: 5,
                abort_on_negative_pivot: false,
            },
        }
    }
}

impl ContactConfig {
    /// Validates contact and solver configuration parameters.
    pub fn validate(&self) -> OpResult<()> {
        if !self.penalty_stiffness_mpa_per_mm.is_finite()
            || self.penalty_stiffness_mpa_per_mm <= 0.0
        {
            return Err(OpError::invalid_parameter(
                "penalty_stiffness_mpa_per_mm",
                "penalty_stiffness_mpa_per_mm must be finite and > 0",
            ));
        }
        if self.use_augmented_lagrangian && self.max_al_iterations == 0 {
            return Err(OpError::invalid_parameter(
                "max_al_iterations",
                "max_al_iterations must be >= 1 when use_augmented_lagrangian is true",
            ));
        }
        if !self.target_max_penetration_mm.is_finite() || self.target_max_penetration_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "target_max_penetration_mm",
                "target_max_penetration_mm must be finite and > 0 mm",
            ));
        }
        if !self.penalty_growth_factor.is_finite() || self.penalty_growth_factor < 1.0 {
            return Err(OpError::invalid_parameter(
                "penalty_growth_factor",
                "penalty_growth_factor must be finite and >= 1.0",
            ));
        }
        if !self.max_penalty_stiffness_mpa_per_mm.is_finite()
            || self.max_penalty_stiffness_mpa_per_mm < self.penalty_stiffness_mpa_per_mm
        {
            return Err(OpError::invalid_parameter(
                "max_penalty_stiffness_mpa_per_mm",
                "max_penalty_stiffness_mpa_per_mm must be >= penalty_stiffness_mpa_per_mm",
            ));
        }
        if !self.grad_fd_step_mm.is_finite() || self.grad_fd_step_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "grad_fd_step_mm",
                "grad_fd_step_mm must be finite and > 0 mm",
            ));
        }
        if let Some(vox) = self.smooth_grid_voxel_size_mm {
            if !vox.is_finite() || vox <= 0.0 {
                return Err(OpError::invalid_parameter(
                    "smooth_grid_voxel_size_mm",
                    "smooth_grid_voxel_size_mm must be finite and > 0 mm",
                ));
            }
        }
        self.newton_config.validate()
    }
}

/// Per-node rigid-socket contact diagnostics on the outer liner surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactNodeReport {
    /// Global node index in `ExtrudedLinerMesh::fem_mesh`.
    pub node: usize,
    /// Index in `ExtrudedLinerMesh::outer_nodes`.
    pub outer_index: usize,
    /// Lumped tributary surface area (`mm^2`).
    pub area_mm2: f64,
    /// Evaluated `socket_inner_sdf(X_i + u_i)` (`mm`; `> 0` means penetration).
    pub sdf_value_mm: f64,
    /// Non-negative penetration `max(0, sdf_value_mm)` (`mm`).
    pub penetration_mm: f64,
    /// Contact normal pressure `MPa` (`N/mm^2`).
    pub contact_pressure_mpa: f64,
    /// Unit outward socket normal at the deformed node position.
    pub normal: Vector3<f64>,
}

/// Converged hyperelastic liner equilibrium with Winkler limb springs and rigid socket contact.
#[derive(Debug, Clone, PartialEq)]
pub struct LinerContactSolution {
    /// Global converged displacements (`mm`).
    pub displacements: Vec<f64>,
    /// Global reaction vector `r(u)` (`N`).
    pub reactions: Vec<f64>,
    /// Total potential energy (`N*mm`).
    pub potential_energy: f64,
    /// Final free-DOF residual norm (`N`).
    pub residual_norm: f64,
    /// Final relative free-DOF residual.
    pub relative_residual: f64,
    /// Minimum element Jacobian determinant `det(F) > 0`.
    pub min_jacobian: f64,
    /// Minimum sparse `LDL^T` pivot of `K_FF` at equilibrium.
    pub min_tangent_pivot: f64,
    /// `true` if equilibrium tangent `K_FF` had a non-positive pivot.
    pub has_negative_pivot: bool,
    /// Outer Augmented-Lagrangian iterations executed (`1` for pure penalty).
    pub al_iterations: usize,
    /// Total inner Newton iterations across all load steps and AL updates.
    pub newton_iterations_total: usize,
    /// Maximum rigid-socket penetration `max_i max(0, g_i)` (`mm`).
    pub max_penetration_mm: f64,
    /// Peak contact pressure on the outer liner surface (`MPa`).
    pub max_contact_pressure_mpa: f64,
    /// Number of active outer contact nodes (`p_aug > 0`).
    pub active_contact_nodes: usize,
    /// Per-outer-node contact reports.
    pub contact_nodes: Vec<ContactNodeReport>,
    /// Per-inner-node Winkler compressive interface pressures (`MPa`).
    pub inner_pressures_mpa: Vec<f64>,
    /// Final Augmented-Lagrangian multipliers (`MPa`) per outer node.
    pub multipliers_mpa: Vec<f64>,
}

impl LinerContactSolution {
    /// Returns the 3D displacement vector (`mm`) at `node`.
    pub fn node_displacement(&self, node: usize) -> OpResult<Vector3<f64>> {
        node_displacement(&self.displacements, node)
    }

    /// Recovers Neo-Hookean element states (`F_bar`, Cauchy stress, PK1 stress, strain energy).
    pub fn element_states(
        &self,
        liner: &ExtrudedLinerMesh,
        materials: &[NeoHookeanMaterial],
        formulation: ElementFormulation,
    ) -> OpResult<Vec<NeoHookeanElementState>> {
        recover_neo_hookean_element_states(&liner.fem_mesh, materials, formulation, &self.displacements)
    }
}

/// Maps an `(RveTopology, rel_density, TpuFilament)` cell query from `op-rve` to an effective
/// compressible [`NeoHookeanMaterial`] (`mean_modulus_mpa`, filament base Poisson's ratio).
pub fn rve_cell_to_neo_hookean(
    topology: RveTopology,
    rel_density: f64,
    filament: TpuFilament,
) -> OpResult<NeoHookeanMaterial> {
    let props = query_tpu_rve(topology, rel_density, filament)?;
    let nu = if props.nu_axial_radial > 0.0 && props.nu_axial_radial < 0.49 {
        props.nu_axial_radial
    } else {
        filament.base_poissons_ratio()
    };
    NeoHookeanMaterial::new(props.mean_modulus_mpa(), nu)
}

/// Nonlinear system combining hyperelastic Neo-Hookean liner elements, inner Winkler limb springs,
/// and Rockafellar-Wets Augmented-Lagrangian unilateral contact against a rigid socket SDF.
pub struct LinerContactSystem<'a> {
    liner: &'a ExtrudedLinerMesh,
    prepared: Arc<PreparedNeoHookeanMesh>,
    scratch: NeoHookeanScratch,
    materials: Vec<NeoHookeanMaterial>,
    winkler: &'a WinklerFoundation,
    socket_sdf: Arc<dyn SmoothSdfField>,
    nodal_forces: &'a [f64],
    penalty_stiffness: f64,
    multipliers: Vec<f64>,
    reference_force_floor: f64,
}

impl<'a> LinerContactSystem<'a> {
    /// Constructs and validates a coupled liner-Winkler-contact nonlinear system using a [`SmoothSdfField`].
    #[allow(clippy::too_many_arguments)]
    pub fn with_smooth_sdf(
        liner: &'a ExtrudedLinerMesh,
        materials: Vec<NeoHookeanMaterial>,
        formulation: ElementFormulation,
        winkler: &'a WinklerFoundation,
        socket_sdf: Arc<dyn SmoothSdfField>,
        nodal_forces: &'a [f64],
        penalty_stiffness: f64,
    ) -> OpResult<Self> {
        let prepared = Arc::new(PreparedNeoHookeanMesh::new(&liner.fem_mesh, formulation)?);
        Self::with_smooth_sdf_and_prepared(
            liner,
            prepared,
            materials,
            winkler,
            socket_sdf,
            nodal_forces,
            penalty_stiffness,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_smooth_sdf_and_prepared(
        liner: &'a ExtrudedLinerMesh,
        prepared: Arc<PreparedNeoHookeanMesh>,
        materials: Vec<NeoHookeanMaterial>,
        winkler: &'a WinklerFoundation,
        socket_sdf: Arc<dyn SmoothSdfField>,
        nodal_forces: &'a [f64],
        penalty_stiffness: f64,
    ) -> OpResult<Self> {
        if materials.len() != prepared.num_elements() {
            return Err(OpError::invalid_parameter(
                "materials",
                format!(
                    "expected {} element materials, got {}",
                    prepared.num_elements(),
                    materials.len()
                ),
            ));
        }
        if nodal_forces.len() != prepared.num_dofs() {
            return Err(OpError::invalid_parameter(
                "nodal_forces",
                format!(
                    "expected {} nodal force entries, got {}",
                    prepared.num_dofs(),
                    nodal_forces.len()
                ),
            ));
        }
        if let Some((i, _)) = nodal_forces.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(OpError::invalid_parameter(
                "nodal_forces",
                format!("non-finite external force at DOF {i}"),
            ));
        }
        if !penalty_stiffness.is_finite() || penalty_stiffness <= 0.0 {
            return Err(OpError::invalid_parameter(
                "penalty_stiffness",
                "penalty_stiffness must be finite and > 0",
            ));
        }
        let n_outer = liner.outer_nodes.len();
        let scratch = prepared.new_scratch();
        Ok(Self {
            liner,
            prepared,
            scratch,
            materials,
            winkler,
            socket_sdf,
            nodal_forces,
            penalty_stiffness,
            multipliers: vec![0.0; n_outer],
            reference_force_floor: 0.0,
        })
    }

    /// Constructs and validates a coupled system wrapping any `ScalarField` with central FD gradients.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        liner: &'a ExtrudedLinerMesh,
        materials: Vec<NeoHookeanMaterial>,
        formulation: ElementFormulation,
        winkler: &'a WinklerFoundation,
        socket_inner_sdf: Arc<dyn ScalarField>,
        nodal_forces: &'a [f64],
        penalty_stiffness: f64,
        grad_fd_step_mm: f64,
    ) -> OpResult<Self> {
        if !grad_fd_step_mm.is_finite() || grad_fd_step_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "grad_fd_step_mm",
                "grad_fd_step_mm must be finite and > 0",
            ));
        }
        let fd_sdf: Arc<dyn SmoothSdfField> = Arc::new(FdSmoothSdf::new(
            socket_inner_sdf,
            grad_fd_step_mm,
        ));
        Self::with_smooth_sdf(
            liner,
            materials,
            formulation,
            winkler,
            fd_sdf,
            nodal_forces,
            penalty_stiffness,
        )
    }

    fn accumulate_contact<F: FnMut(usize, &Matrix3<f64>)>(
        &self,
        displacements: &[f64],
        energy: &mut f64,
        internal_forces: &mut [f64],
        mut block_fn: Option<F>,
    ) -> OpResult<()> {
        let k_p = self.penalty_stiffness;
        let inv_2kp = 0.5 / k_p;
        // C^2 smooth unilateral regularization width (1 micron) eliminates active-set zig-zagging.
        let eps = 1e-3_f64;
        for (outer_idx, &node) in self.liner.outer_nodes.iter().enumerate() {
            let base = 3 * node;
            let x_ref = self.liner.fem_mesh.nodes[node];
            let x_def = Point3::new(
                x_ref.x + displacements[base],
                x_ref.y + displacements[base + 1],
                x_ref.z + displacements[base + 2],
            );
            let lam = self.multipliers[outer_idx];
            let area = self.liner.outer_nodal_areas[outer_idx];

            // Fast scalar probe when inactive; full gradient when active.
            let g_probe = self.socket_sdf.eval(x_def);
            if !g_probe.is_finite() {
                return Err(OpError::SdfError(format!(
                    "non-finite socket_inner_sdf at outer node {node} ({x_def:?})"
                )));
            }
            let x_probe = lam / k_p + g_probe;
            if x_probe <= 0.0 {
                *energy -= area * inv_2kp * lam * lam;
                continue;
            }

            let (g, grad, hess) = if block_fn.is_some() {
                self.socket_sdf.eval_value_grad_hess(x_def)?
            } else {
                let (v, g_vec) = self.socket_sdf.eval_value_and_grad(x_def)?;
                (v, g_vec, Matrix3::zeros())
            };
            let x_gap = lam / k_p + g;
            if x_gap > 0.0 {
                let g_norm = grad.norm();
                if g_norm <= 1e-8 {
                    return Err(OpError::SdfError(format!(
                        "degenerate zero gradient of socket_inner_sdf at {x_def:?}"
                    )));
                }
                let (psi, psi_p, psi_pp) = if x_gap < eps {
                    (
                        (x_gap * x_gap * x_gap) / (6.0 * eps),
                        (x_gap * x_gap) / (2.0 * eps),
                        x_gap / eps,
                    )
                } else {
                    (
                        0.5 * x_gap * x_gap - 0.5 * eps * x_gap + (eps * eps) / 6.0,
                        x_gap - 0.5 * eps,
                        1.0,
                    )
                };

                *energy += area * (k_p * psi - inv_2kp * lam * lam);
                let p_eff = k_p * psi_p;
                let f_c = grad * (area * p_eff);
                internal_forces[base] += f_c.x;
                internal_forces[base + 1] += f_c.y;
                internal_forces[base + 2] += f_c.z;

                if let Some(ref mut emit) = block_fn {
                    let hess_psd = project_3x3_psd(&hess);
                    let k_block = (grad * grad.transpose()) * (area * k_p * psi_pp)
                        + hess_psd * (area * p_eff);
                    emit(node, &k_block);
                }
            } else {
                *energy -= area * inv_2kp * lam * lam;
            }
        }
        Ok(())
    }
}

impl NonlinearSystem for LinerContactSystem<'_> {
    fn num_dofs(&self) -> usize {
        self.prepared.num_dofs()
    }

    fn evaluate(
        &mut self,
        displacements: &[f64],
        load_factor: f64,
        need_tangent: bool,
    ) -> OpResult<NonlinearEvaluation> {
        let mut energy = 0.0_f64;
        let mut internal_forces;
        let min_jacobian;
        let mut vals_opt: Option<Vec<f64>> = None;

        if need_tangent {
            let (e, f, mj, vals) =
                self.prepared
                    .assemble_values(&self.materials, displacements, &mut self.scratch)?;
            energy += e;
            internal_forces = f;
            min_jacobian = mj;
            vals_opt = Some(vals);
        } else {
            let (e, f, mj) = self.prepared.evaluate_energy_and_forces(
                &self.materials,
                displacements,
                &mut self.scratch,
            )?;
            energy += e;
            internal_forces = f;
            min_jacobian = mj;
        }

        if let Some(ref mut vals) = vals_opt {
            self.winkler.accumulate_with_block_fn(
                displacements,
                load_factor,
                &mut energy,
                &mut internal_forces,
                Some(|node, block: &Matrix3<f64>| {
                    self.prepared.add_diag_block_3x3(vals, node, block);
                }),
            )?;
            self.accumulate_contact(
                displacements,
                &mut energy,
                &mut internal_forces,
                Some(|node, block: &Matrix3<f64>| {
                    self.prepared.add_diag_block_3x3(vals, node, block);
                }),
            )?;
        } else {
            self.winkler.accumulate_with_block_fn(
                displacements,
                load_factor,
                &mut energy,
                &mut internal_forces,
                None::<fn(usize, &Matrix3<f64>)>,
            )?;
            self.accumulate_contact(
                displacements,
                &mut energy,
                &mut internal_forces,
                None::<fn(usize, &Matrix3<f64>)>,
            )?;
        }

        let mut ext_work = 0.0_f64;
        for (i, &f_ext) in self.nodal_forces.iter().enumerate() {
            let scaled = load_factor * f_ext;
            internal_forces[i] -= scaled;
            ext_work += scaled * displacements[i];
        }

        let tangent = vals_opt.map(|vals| self.prepared.build_tangent_mat(vals));

        Ok(NonlinearEvaluation {
            potential_energy: Some(energy - ext_work),
            residual: internal_forces,
            tangent,
            min_jacobian,
        })
    }

    fn reference_force_scale(&self, load_factor: f64) -> f64 {
        let ext_norm = load_factor.abs()
            * self
                .nodal_forces
                .iter()
                .map(|f| f * f)
                .sum::<f64>()
                .sqrt();
        ext_norm.max(self.reference_force_floor)
    }
}

/// Pre-builds the smooth SDF evaluator (`TricubicSdfGrid` when `smooth_grid_voxel_size_mm` is
/// `Some`, or central finite-difference wrapper otherwise) for reuse across multiple load cases.
pub fn build_contact_smooth_sdf(
    liner: &ExtrudedLinerMesh,
    socket_inner_sdf: Arc<dyn ScalarField>,
    config: &ContactConfig,
) -> OpResult<Arc<dyn SmoothSdfField>> {
    config.validate()?;
    match config.smooth_grid_voxel_size_mm {
        Some(voxel_mm) => {
            let (bmin, bmax) = liner.fem_mesh.aabb()?;
            let pad = (liner.thickness_mm + 8.0).max(12.0);
            let g_min = Point3::new(bmin.x - pad, bmin.y - pad, bmin.z - pad);
            let g_max = Point3::new(bmax.x + pad, bmax.y + pad, bmax.z + pad);
            Ok(Arc::new(TricubicSdfGrid::from_field(
                &*socket_inner_sdf,
                g_min,
                g_max,
                voxel_mm,
            )?))
        }
        None => Ok(Arc::new(FdSmoothSdf::new(
            socket_inner_sdf,
            config.grad_fd_step_mm,
        ))),
    }
}

/// Solves nonlinear hyperelastic liner equilibrium with Winkler soft-tissue foundation
/// and unilateral rigid-socket contact (penalty or Augmented Lagrangian).
pub fn solve_liner_contact(
    liner: &ExtrudedLinerMesh,
    materials: &[NeoHookeanMaterial],
    winkler: &WinklerFoundation,
    socket_inner_sdf: Arc<dyn ScalarField>,
    nodal_forces: &[f64],
    bcs: &[DirichletBc],
    config: &ContactConfig,
) -> OpResult<LinerContactSolution> {
    let smooth_sdf = build_contact_smooth_sdf(liner, Arc::clone(&socket_inner_sdf), config)?;
    solve_liner_contact_with_smooth_sdf(
        liner,
        materials,
        winkler,
        socket_inner_sdf,
        smooth_sdf,
        nodal_forces,
        bcs,
        None,
        config,
    )
}

/// Solves nonlinear hyperelastic liner equilibrium using a prebuilt [`SmoothSdfField`] and
/// optional warm-start initial displacement vector (`1` load step when provided).
#[allow(clippy::too_many_arguments)]
pub fn solve_liner_contact_with_smooth_sdf(
    liner: &ExtrudedLinerMesh,
    materials: &[NeoHookeanMaterial],
    winkler: &WinklerFoundation,
    socket_inner_sdf: Arc<dyn ScalarField>,
    smooth_sdf: Arc<dyn SmoothSdfField>,
    nodal_forces: &[f64],
    bcs: &[DirichletBc],
    initial_displacements: Option<&[f64]>,
    config: &ContactConfig,
) -> OpResult<LinerContactSolution> {
    config.validate()?;
    let prepared = Arc::new(PreparedNeoHookeanMesh::new(
        &liner.fem_mesh,
        config.formulation,
    )?);
    let mut ldlt_cache = None;
    solve_liner_contact_with_prepared_mesh(
        liner,
        prepared,
        &mut ldlt_cache,
        materials,
        winkler,
        socket_inner_sdf,
        smooth_sdf,
        nodal_forces,
        bcs,
        initial_displacements,
        config,
    )
}

/// Solves nonlinear hyperelastic liner equilibrium reusing a precomputed [`PreparedNeoHookeanMesh`]
/// and cached [`SparseLdlt`] symbolic Cholesky factorization across AL iterations and outer loops.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_liner_contact_with_prepared_mesh(
    liner: &ExtrudedLinerMesh,
    prepared: Arc<PreparedNeoHookeanMesh>,
    ldlt_cache: &mut Option<SparseLdlt>,
    materials: &[NeoHookeanMaterial],
    winkler: &WinklerFoundation,
    socket_inner_sdf: Arc<dyn ScalarField>,
    smooth_sdf: Arc<dyn SmoothSdfField>,
    nodal_forces: &[f64],
    bcs: &[DirichletBc],
    initial_displacements: Option<&[f64]>,
    config: &ContactConfig,
) -> OpResult<LinerContactSolution> {
    config.validate()?;

    let mut system = LinerContactSystem::with_smooth_sdf_and_prepared(
        liner,
        prepared,
        materials.to_vec(),
        winkler,
        Arc::clone(&smooth_sdf),
        nodal_forces,
        config.penalty_stiffness_mpa_per_mm,
    )?;

    let max_al = if config.use_augmented_lagrangian {
        config.max_al_iterations
    } else {
        1
    };

    let mut total_newton_iters = 0usize;
    let mut final_sol: Option<(HyperelasticSolution, Vec<f64>, Vec<f64>)> = None;
    let mut al_iters_run = 0usize;
    let zero_u = if initial_displacements.is_none() {
        vec![0.0_f64; system.num_dofs()]
    } else {
        Vec::new()
    };

    for al_iter in 0..max_al {
        al_iters_run = al_iter + 1;
        let sol = if al_iter == 0 {
            if let Some(u_init) = initial_displacements {
                let warm_cfg = NewtonConfig {
                    num_load_steps: 1,
                    ..config.newton_config
                };
                solve_newton_raphson_with_cache(&mut system, u_init, bcs, &warm_cfg, ldlt_cache)?
            } else {
                solve_newton_raphson_with_cache(
                    &mut system,
                    &zero_u,
                    bcs,
                    &config.newton_config,
                    ldlt_cache,
                )?
            }
        } else {
            let warm_cfg = NewtonConfig {
                num_load_steps: 1,
                ..config.newton_config
            };
            let prev_u = &final_sol
                .as_ref()
                .expect("al_iter > 0 has previous solution")
                .0
                .displacements;
            solve_newton_raphson_with_cache(&mut system, prev_u, bcs, &warm_cfg, ldlt_cache)?
        };

        for r in &sol.step_reports {
            total_newton_iters += r.iterations;
        }
        if sol.min_jacobian <= 0.0 || !sol.min_jacobian.is_finite() {
            return Err(OpError::InvertedElement {
                element_id: 0,
                jacobian: sol.min_jacobian,
            });
        }

        if al_iter == 0 {
            let react_norm = sol.reactions.iter().map(|v| v * v).sum::<f64>().sqrt();
            system.reference_force_floor = react_norm.max(1.0);
        }

        let mut max_pen_exact = 0.0_f64;
        let mut g_smooth_vals = Vec::with_capacity(liner.outer_nodes.len());
        let mut g_exact_vals = Vec::with_capacity(liner.outer_nodes.len());
        for &node in &liner.outer_nodes {
            let base = 3 * node;
            let p_ref = liner.fem_mesh.nodes[node];
            let p_def = Point3::new(
                p_ref.x + sol.displacements[base],
                p_ref.y + sol.displacements[base + 1],
                p_ref.z + sol.displacements[base + 2],
            );
            let g_smooth = smooth_sdf.eval(p_def);
            let g_exact = socket_inner_sdf.eval(p_def);
            if !g_smooth.is_finite() || !g_exact.is_finite() {
                return Err(OpError::SdfError(format!(
                    "non-finite socket_inner_sdf during AL check at node {node}"
                )));
            }
            if g_exact > max_pen_exact {
                max_pen_exact = g_exact;
            }
            g_smooth_vals.push(g_smooth);
            g_exact_vals.push(g_exact);
        }

        if max_pen_exact <= config.target_max_penetration_mm {
            final_sol = Some((sol, g_smooth_vals, g_exact_vals));
            break;
        }

        if al_iter + 1 < max_al && config.use_augmented_lagrangian {
            for (i, &g) in g_exact_vals.iter().enumerate() {
                system.multipliers[i] =
                    (system.multipliers[i] + system.penalty_stiffness * g).max(0.0);
            }
            system.penalty_stiffness = (system.penalty_stiffness * config.penalty_growth_factor)
                .min(config.max_penalty_stiffness_mpa_per_mm);
            final_sol = Some((sol, g_smooth_vals, g_exact_vals));
        } else {
            return Err(OpError::solver_did_not_converge(
                "augmented_lagrangian_contact",
                al_iters_run,
                max_pen_exact,
                format!(
                    "rigid-socket penetration {max_pen_exact:.4} mm exceeded target {:.4} mm",
                    config.target_max_penetration_mm
                ),
            ));
        }
    }

    let (sol, g_smooth_vals, g_exact_vals) = final_sol.expect("at least one AL iteration ran");
    let mut contact_nodes = Vec::with_capacity(liner.outer_nodes.len());
    let mut max_penetration_mm = 0.0_f64;
    let mut max_contact_pressure_mpa = 0.0_f64;
    let mut active_contact_nodes = 0usize;

    for (outer_idx, ((&node, &g_s), &g_ex)) in liner
        .outer_nodes
        .iter()
        .zip(&g_smooth_vals)
        .zip(&g_exact_vals)
        .enumerate()
    {
        let base = 3 * node;
        let p_ref = liner.fem_mesh.nodes[node];
        let p_def = Point3::new(
            p_ref.x + sol.displacements[base],
            p_ref.y + sol.displacements[base + 1],
            p_ref.z + sol.displacements[base + 2],
        );
        let p_aug = (system.multipliers[outer_idx] + system.penalty_stiffness * g_s).max(0.0);
        let normal = if p_aug > 0.0 {
            active_contact_nodes += 1;
            let (_, grad) = smooth_sdf.eval_value_and_grad(p_def)?;
            let gn = grad.norm();
            if gn > 1e-8 {
                grad / gn
            } else {
                liner.outer_normals[outer_idx]
            }
        } else {
            liner.outer_normals[outer_idx]
        };
        let pen = g_ex.max(0.0);
        max_penetration_mm = max_penetration_mm.max(pen);
        max_contact_pressure_mpa = max_contact_pressure_mpa.max(p_aug);
        contact_nodes.push(ContactNodeReport {
            node,
            outer_index: outer_idx,
            area_mm2: liner.outer_nodal_areas[outer_idx],
            sdf_value_mm: g_ex,
            penetration_mm: pen,
            contact_pressure_mpa: p_aug,
            normal,
        });
    }

    let inner_pressures_mpa = winkler.recover_interface_pressures(&sol.displacements)?;

    Ok(LinerContactSolution {
        displacements: sol.displacements,
        reactions: sol.reactions,
        potential_energy: sol.potential_energy,
        residual_norm: sol.residual_norm,
        relative_residual: sol.relative_residual,
        min_jacobian: sol.min_jacobian,
        min_tangent_pivot: sol.min_tangent_pivot,
        has_negative_pivot: sol.has_negative_pivot,
        al_iterations: al_iters_run,
        newton_iterations_total: total_newton_iters,
        max_penetration_mm,
        max_contact_pressure_mpa,
        active_contact_nodes,
        contact_nodes,
        inner_pressures_mpa,
        multipliers_mpa: system.multipliers,
    })
}

/// Convenience wrapper solving with a single uniform [`NeoHookeanMaterial`] across all elements.
pub fn solve_uniform_liner_contact(
    liner: &ExtrudedLinerMesh,
    material: NeoHookeanMaterial,
    winkler: &WinklerFoundation,
    socket_inner_sdf: Arc<dyn ScalarField>,
    nodal_forces: &[f64],
    bcs: &[DirichletBc],
    config: &ContactConfig,
) -> OpResult<LinerContactSolution> {
    let materials = vec![material; liner.fem_mesh.num_elements()];
    solve_liner_contact(
        liner,
        &materials,
        winkler,
        socket_inner_sdf,
        nodal_forces,
        bcs,
        config,
    )
}

#[cfg(test)]
mod tests {
    use op_core::LinerSocketInterface;
    use op_rectify::{build_coupled_liner_socket_sdfs, generate_transtibial_limb};

    use super::*;
    use crate::extruded_mesh::{
        extrude_coupled_liner, make_capped_cylinder_mesh, RadialExtrusionConfig,
    };
    use crate::winkler_limb::{WinklerConfig, WinklerSupportMode};

    #[test]
    fn contact_cylindrical_liner_compression_against_rigid_sleeve() {
        // Cylindrical TPU 85A liner (R_in = 40 mm, thickness = 6 mm, height = 60 mm)
        // inside a rigid cylindrical outer sleeve with 0.35 mm radial clearance.
        let r_in = 40.0;
        let thickness = 6.0;
        let height = 60.0;
        let cyl = make_capped_cylinder_mesh(r_in, 0.0, height, 6, 20).unwrap();
        let iface = LinerSocketInterface {
            nominal_radial_clearance_mm: 0.35,
            ..Default::default()
        };
        let coupled = build_coupled_liner_socket_sdfs(&cyl, thickness, &iface).unwrap();

        let extrude_cfg = RadialExtrusionConfig {
            num_layers: 2,
            thickness_mm: Some(thickness),
            proximal_trim_z_mm: None,
            distal_trim_z_mm: None,
            skip_planar_caps: true,
        };
        let liner = extrude_coupled_liner(&coupled, &extrude_cfg).unwrap();

        // Near-incompressible TPU 85A (E = 12 MPa, nu = 0.48) with compliant inner Winkler limb.
        let mat = NeoHookeanMaterial::new(12.0, 0.48).unwrap();
        let winkler =
            WinklerFoundation::uniform(&liner, 0.12, 0.10, WinklerSupportMode::Bilateral).unwrap();

        // Axial compression of 7.5 mm (12.5% axial strain): Poisson expansion pushes the outer
        // wall radially by ~2.4 mm (> 0.35 mm clearance), engaging the rigid outer sleeve.
        let mut bcs = Vec::new();
        for (nid, p) in liner.fem_mesh.nodes.iter().enumerate() {
            if p.z.abs() <= 1e-6 {
                bcs.push(DirichletBc::new(nid, 2, 0.0).unwrap());
            } else if (p.z - height).abs() <= 1e-6 {
                bcs.push(DirichletBc::new(nid, 2, -7.5).unwrap());
            }
        }
        let forces = vec![0.0_f64; liner.fem_mesh.num_dofs()];
        let contact_cfg = ContactConfig {
            target_max_penetration_mm: 0.03,
            ..Default::default()
        };

        let sol = solve_uniform_liner_contact(
            &liner,
            mat,
            &winkler,
            Arc::new(coupled.socket_inner_sdf.clone()),
            &forces,
            &bcs,
            &contact_cfg,
        )
        .expect("cylindrical liner contact must converge cleanly");

        assert!(
            sol.min_jacobian > 0.0,
            "expected positive element Jacobians, got {}",
            sol.min_jacobian
        );
        assert!(
            !sol.has_negative_pivot && sol.min_tangent_pivot > 0.0,
            "expected SPD equilibrium tangent, got min_pivot={}",
            sol.min_tangent_pivot
        );
        assert!(
            sol.max_penetration_mm < 0.05,
            "expected penetration < 0.05 mm, got {:.5} mm",
            sol.max_penetration_mm
        );
        assert!(
            sol.active_contact_nodes >= 20,
            "expected substantial circumferential contact engagement, got {}",
            sol.active_contact_nodes
        );
        assert!(
            sol.max_contact_pressure_mpa > 0.05,
            "expected positive socket contact pressure, got {}",
            sol.max_contact_pressure_mpa
        );

        // Verify outer mid-height nodes actually stopped at the rigid sleeve radius (46.35 mm).
        let r_socket = r_in + thickness + iface.nominal_radial_clearance_mm;
        for &nid in &liner.outer_nodes {
            let p_ref = liner.fem_mesh.nodes[nid];
            if p_ref.z > 15.0 && p_ref.z < height - 15.0 {
                let u = sol.node_displacement(nid).unwrap();
                let r_def = (p_ref.x + u.x).hypot(p_ref.y + u.y);
                assert!(
                    r_def <= r_socket + 0.05,
                    "node {nid} expanded to r={r_def:.3} > r_socket={r_socket:.3}"
                );
            }
        }
    }

    #[test]
    fn contact_synthetic_tt_limb_pressure_spikes_at_bony_landmarks() {
        let tt = generate_transtibial_limb(160.0, 50.0, 32.0, 30.0, false, false, 12, 18, 7)
            .unwrap();
        let landmarks = op_lattice::ClinicalLandmarks::from_map(&tt.landmark_coords).unwrap();
        let iface = LinerSocketInterface::default();
        let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 5.0, &iface).unwrap();

        let liner = extrude_coupled_liner(
            &coupled,
            &RadialExtrusionConfig {
                num_layers: 2,
                proximal_trim_z_mm: Some(5.0),
                ..Default::default()
            },
        )
        .unwrap();

        let mat = rve_cell_to_neo_hookean(RveTopology::Gyroid, 0.35, TpuFilament::Tpu85A).unwrap();
        let mut winkler =
            WinklerFoundation::from_landmarks(&liner, &landmarks, &WinklerConfig::default())
                .unwrap();
        // Simulate 1.8 mm radial limb expansion pressing the liner into the rigid socket.
        winkler.set_uniform_radial_limb_shift(1.8).unwrap();

        let forces = vec![0.0_f64; liner.fem_mesh.num_dofs()];
        let sol = solve_uniform_liner_contact(
            &liner,
            mat,
            &winkler,
            Arc::new(coupled.socket_inner_sdf.clone()),
            &forces,
            &[],
            &ContactConfig::default(),
        )
        .expect("TT limb Winkler + socket contact solve must converge");

        assert!(sol.min_jacobian > 0.0);
        assert!(sol.max_penetration_mm < 0.05);
        assert!(sol.active_contact_nodes > 0);
        assert!(sol.max_contact_pressure_mpa > 0.0);

        // Verify bony landmarks experience higher inner-interface pressure than compliant calf belly.
        let mut crest_p = 0.0_f64;
        let mut calf_p = f64::INFINITY;
        for (idx, &nid) in liner.inner_nodes.iter().enumerate() {
            let p = liner.fem_mesh.nodes[nid];
            let p_val = sol.inner_pressures_mpa[idx];
            if (p - landmarks.tibial_crest).norm() < 22.0 {
                crest_p = crest_p.max(p_val);
            }
            if (p - landmarks.calf_belly).norm() < 28.0 {
                calf_p = calf_p.min(p_val);
            }
        }
        assert!(
            crest_p > 2.0 * calf_p,
            "expected tibial crest pressure ({crest_p:.4} MPa) >> calf belly ({calf_p:.4} MPa)"
        );
    }

    #[test]
    fn contact_rejects_excessive_penetration_without_silent_fallback() {
        let cyl = make_capped_cylinder_mesh(40.0, 0.0, 40.0, 5, 16).unwrap();
        let coupled =
            build_coupled_liner_socket_sdfs(&cyl, 6.0, &LinerSocketInterface::default()).unwrap();
        let liner = extrude_coupled_liner(
            &coupled,
            &RadialExtrusionConfig {
                num_layers: 2,
                skip_planar_caps: true,
                ..Default::default()
            },
        )
        .unwrap();
        let mat = NeoHookeanMaterial::new(12.0, 0.48).unwrap();
        let mut winkler =
            WinklerFoundation::uniform(&liner, 5.0, 0.1, WinklerSupportMode::Bilateral).unwrap();
        winkler.set_uniform_radial_limb_shift(2.0).unwrap();

        // Force pure penalty with tiny stiffness and strict target penetration -> must fail cleanly.
        let strict_cfg = ContactConfig {
            penalty_stiffness_mpa_per_mm: 0.5,
            use_augmented_lagrangian: false,
            target_max_penetration_mm: 0.001,
            smooth_grid_voxel_size_mm: None,
            ..Default::default()
        };
        let res = solve_uniform_liner_contact(
            &liner,
            mat,
            &winkler,
            Arc::new(coupled.socket_inner_sdf.clone()),
            &vec![0.0; liner.fem_mesh.num_dofs()],
            &[],
            &strict_cfg,
        );
        assert!(matches!(res, Err(OpError::SolverDidNotConverge { .. })));
    }
}
