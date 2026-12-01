//! Incremental load-stepping damped Newton-Raphson solver with backtracking line search
//! and `faer` sparse `LDL^T` inertia/negative-pivot diagnostics.

use faer::sparse::{SparseColMat, Triplet};
use nalgebra::Vector3;
use op_core::{OpError, OpResult};
use serde::{Deserialize, Serialize};

use crate::elements::ElementFormulation;
use crate::mesh::FemMesh;
use crate::neo_hookean::{
    recover_neo_hookean_element_states, NeoHookeanElementState, NeoHookeanMaterial,
    NeoHookeanScratch, PreparedNeoHookeanMesh,
};
use crate::solver::{map_creation_error, validate_and_collect_bcs, DirichletBc, SparseLdlt};

/// Configuration for incremental load-stepping damped Newton-Raphson.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NewtonConfig {
    /// Number of uniform initial load steps in `(0.0, 1.0]`.
    pub num_load_steps: usize,
    /// Maximum Newton iterations per load step.
    pub max_iterations: usize,
    /// Relative free-DOF residual tolerance `||r_F||_2 / ref_scale`.
    pub relative_tolerance: f64,
    /// Absolute free-DOF residual tolerance (`N`).
    pub absolute_tolerance: f64,
    /// Armijo sufficient-decrease parameter in `(0.0, 0.5)`.
    pub armijo_c1: f64,
    /// Backtracking step shrink factor in `(0.0, 1.0)`.
    pub line_search_shrink: f64,
    /// Maximum backtracking line-search trials per Newton iteration.
    pub max_line_search_steps: usize,
    /// Maximum adaptive load-step bisections on step divergence or element inversion.
    pub max_step_bisections: usize,
    /// If `true`, abort immediately with `OpError::SolverDidNotConverge` on a negative `LDL^T` pivot.
    pub abort_on_negative_pivot: bool,
}

impl Default for NewtonConfig {
    fn default() -> Self {
        Self {
            num_load_steps: 5,
            max_iterations: 30,
            relative_tolerance: 1e-9,
            absolute_tolerance: 1e-9,
            armijo_c1: 1e-4,
            line_search_shrink: 0.5,
            max_line_search_steps: 20,
            max_step_bisections: 4,
            abort_on_negative_pivot: false,
        }
    }
}

impl NewtonConfig {
    /// Validates all solver configuration parameters.
    pub fn validate(&self) -> OpResult<()> {
        if self.num_load_steps == 0 {
            return Err(OpError::invalid_parameter(
                "num_load_steps",
                "num_load_steps must be >= 1",
            ));
        }
        if self.max_iterations == 0 {
            return Err(OpError::invalid_parameter(
                "max_iterations",
                "max_iterations must be >= 1",
            ));
        }
        if !self.relative_tolerance.is_finite() || self.relative_tolerance <= 0.0 {
            return Err(OpError::invalid_parameter(
                "relative_tolerance",
                "relative_tolerance must be finite and > 0",
            ));
        }
        if !self.absolute_tolerance.is_finite() || self.absolute_tolerance <= 0.0 {
            return Err(OpError::invalid_parameter(
                "absolute_tolerance",
                "absolute_tolerance must be finite and > 0",
            ));
        }
        if !self.armijo_c1.is_finite() || self.armijo_c1 <= 0.0 || self.armijo_c1 >= 0.5 {
            return Err(OpError::invalid_parameter(
                "armijo_c1",
                "armijo_c1 must be strictly in (0.0, 0.5)",
            ));
        }
        if !self.line_search_shrink.is_finite()
            || self.line_search_shrink <= 0.0
            || self.line_search_shrink >= 1.0
        {
            return Err(OpError::invalid_parameter(
                "line_search_shrink",
                "line_search_shrink must be strictly in (0.0, 1.0)",
            ));
        }
        Ok(())
    }
}

/// Residual, potential energy, and optional tangent evaluation for a nonlinear system.
pub struct NonlinearEvaluation {
    /// Conservative total potential energy `Pi(u)` (`N*mm`) if defined.
    pub potential_energy: Option<f64>,
    /// Global residual vector `r(u) = f_int(u) - f_ext(u)` (`N`).
    pub residual: Vec<f64>,
    /// Global tangent stiffness `K_T(u) = dr/du` (`N/mm`), populated when `need_tangent` is `true`.
    pub tangent: Option<SparseColMat<usize, f64>>,
    /// Minimum element Jacobian determinant `min det(F) > 0`.
    pub min_jacobian: f64,
}

/// Trait implemented by nonlinear solid-mechanics problems solved via [`solve_newton_raphson`].
pub trait NonlinearSystem {
    /// Total number of global displacement DOFs.
    fn num_dofs(&self) -> usize;

    /// Evaluates residual (and tangent when `need_tangent` is `true`) at `displacements` and `load_factor`.
    fn evaluate(
        &mut self,
        displacements: &[f64],
        load_factor: f64,
        need_tangent: bool,
    ) -> OpResult<NonlinearEvaluation>;

    /// Reference free-DOF force scale at `load_factor` used for relative residual convergence.
    fn reference_force_scale(&self, _load_factor: f64) -> f64 {
        0.0
    }
}

/// Standard Neo-Hookean boundary-value problem on a [`FemMesh`] with fixed nodal external loads.
pub struct NeoHookeanSystem<'a> {
    prepared: PreparedNeoHookeanMesh,
    scratch: NeoHookeanScratch,
    materials: Vec<NeoHookeanMaterial>,
    nodal_forces: &'a [f64],
}

impl<'a> NeoHookeanSystem<'a> {
    /// Constructs a uniform-material Neo-Hookean system.
    pub fn new(
        mesh: &'a FemMesh,
        material: NeoHookeanMaterial,
        formulation: ElementFormulation,
        nodal_forces: &'a [f64],
    ) -> OpResult<Self> {
        let materials = vec![material; mesh.num_elements()];
        Self::new_per_element(mesh, materials, formulation, nodal_forces)
    }

    /// Constructs a per-element Neo-Hookean system.
    pub fn new_per_element(
        mesh: &'a FemMesh,
        materials: Vec<NeoHookeanMaterial>,
        formulation: ElementFormulation,
        nodal_forces: &'a [f64],
    ) -> OpResult<Self> {
        let prepared = PreparedNeoHookeanMesh::new(mesh, formulation)?;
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
                    "expected {} nodal forces, got {}",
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
        let scratch = prepared.new_scratch();
        Ok(Self {
            prepared,
            scratch,
            materials,
            nodal_forces,
        })
    }
}

impl NeoHookeanSystem<'_> {
    fn apply_external_loads(
        &self,
        displacements: &[f64],
        load_factor: f64,
        strain_energy: f64,
        mut residual: Vec<f64>,
        tangent: Option<SparseColMat<usize, f64>>,
        min_jacobian: f64,
    ) -> NonlinearEvaluation {
        let mut ext_work = 0.0;
        for (i, &f_ext) in self.nodal_forces.iter().enumerate() {
            let scaled_f = load_factor * f_ext;
            residual[i] -= scaled_f;
            ext_work += scaled_f * displacements[i];
        }
        NonlinearEvaluation {
            potential_energy: Some(strain_energy - ext_work),
            residual,
            tangent,
            min_jacobian,
        }
    }
}

impl NonlinearSystem for NeoHookeanSystem<'_> {
    fn num_dofs(&self) -> usize {
        self.prepared.num_dofs()
    }

    fn evaluate(
        &mut self,
        displacements: &[f64],
        load_factor: f64,
        need_tangent: bool,
    ) -> OpResult<NonlinearEvaluation> {
        if need_tangent {
            let (strain_energy, internal_forces, min_jacobian, vals) = self
                .prepared
                .assemble_values(&self.materials, displacements, &mut self.scratch)?;
            let tangent = self.prepared.build_tangent_mat(vals);
            Ok(self.apply_external_loads(
                displacements,
                load_factor,
                strain_energy,
                internal_forces,
                Some(tangent),
                min_jacobian,
            ))
        } else {
            let (strain_energy, internal_forces, min_jacobian) = self
                .prepared
                .evaluate_energy_and_forces(&self.materials, displacements, &mut self.scratch)?;
            Ok(self.apply_external_loads(
                displacements,
                load_factor,
                strain_energy,
                internal_forces,
                None,
                min_jacobian,
            ))
        }
    }

    fn reference_force_scale(&self, load_factor: f64) -> f64 {
        let sum_sq: f64 = self.nodal_forces.iter().map(|f| f * f).sum();
        load_factor.abs() * sum_sq.sqrt()
    }
}

/// Convergence and stability diagnostics for a single converged load step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoadStepReport {
    /// Applied load factor `t in (0, 1]`.
    pub load_factor: f64,
    /// Newton iterations required for convergence.
    pub iterations: usize,
    /// Free-DOF residual norm `||r_F||_2` (`N`).
    pub residual_norm: f64,
    /// Relative free-DOF residual.
    pub relative_residual: f64,
    /// Total potential energy (`N*mm`) at convergence (`0.0` if non-conservative).
    pub potential_energy: f64,
    /// Minimum element Jacobian determinant `det(F) > 0`.
    pub min_jacobian: f64,
    /// Minimum diagonal pivot of `faer` sparse `LDL^T` on `K_FF` at equilibrium.
    pub min_tangent_pivot: f64,
    /// `true` if `SparseLdlt` reported any pivot `<= 0` (buckling / bifurcation).
    pub has_negative_pivot: bool,
}

/// Solution of a nonlinear hyperelastic boundary-value problem.
#[derive(Debug, Clone, PartialEq)]
pub struct HyperelasticSolution {
    /// Converged global displacements `[ux_0, uy_0, uz_0, ...]` (`mm`).
    pub displacements: Vec<f64>,
    /// Global reaction forces `r(u) = f_int(u) - f_ext(u)` (`N`).
    pub reactions: Vec<f64>,
    /// Total potential energy (`N*mm`) at the final step.
    pub potential_energy: f64,
    /// Final free-DOF residual norm (`N`).
    pub residual_norm: f64,
    /// Final relative free-DOF residual.
    pub relative_residual: f64,
    /// Minimum element Jacobian determinant `det(F) > 0` at final state.
    pub min_jacobian: f64,
    /// Minimum `SparseLdlt` pivot of `K_FF` at final equilibrium.
    pub min_tangent_pivot: f64,
    /// `true` if final equilibrium tangent `K_FF` has a non-positive `LDL^T` pivot.
    pub has_negative_pivot: bool,
    /// Per-load-step convergence and stability history.
    pub step_reports: Vec<LoadStepReport>,
}

impl HyperelasticSolution {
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

    /// Recovers Neo-Hookean PK1 and Cauchy stresses per element for a uniform material.
    pub fn element_states(
        &self,
        mesh: &FemMesh,
        material: &NeoHookeanMaterial,
        formulation: ElementFormulation,
    ) -> OpResult<Vec<NeoHookeanElementState>> {
        let materials = vec![*material; mesh.num_elements()];
        self.element_states_per_element(mesh, &materials, formulation)
    }

    /// Recovers Neo-Hookean PK1 and Cauchy stresses per element with spatially varying materials.
    pub fn element_states_per_element(
        &self,
        mesh: &FemMesh,
        materials: &[NeoHookeanMaterial],
        formulation: ElementFormulation,
    ) -> OpResult<Vec<NeoHookeanElementState>> {
        recover_neo_hookean_element_states(mesh, materials, formulation, &self.displacements)
    }
}

/// Checks `faer` sparse `LDL^T` tangent stability `(min_pivot, has_negative_pivot)` after Dirichlet condensation.
pub fn check_tangent_stability(
    k_global: &SparseColMat<usize, f64>,
    bcs: &[DirichletBc],
) -> OpResult<(f64, bool)> {
    let n_dofs = k_global.nrows();
    if k_global.ncols() != n_dofs {
        return Err(OpError::invalid_parameter(
            "k_global",
            "tangent matrix must be square",
        ));
    }
    let dof_map = FreeDofMap::from_bcs(n_dofs, bcs)?;
    let n_free = dof_map.free_to_global.len();
    if n_free == 0 {
        return Ok((f64::INFINITY, false));
    }
    let k_ff = extract_free_submatrix(k_global, &dof_map.global_to_free, n_free)?;
    let ldlt = SparseLdlt::factorize(&k_ff)?;
    Ok((ldlt.min_pivot(), ldlt.has_negative_pivot()))
}

struct FreeDofMap {
    is_identity: bool,
    free_to_global: Vec<usize>,
    global_to_free: Vec<Option<usize>>,
    target_prescribed: Vec<(usize, f64)>,
}

impl FreeDofMap {
    fn from_bcs(total_dofs: usize, bcs: &[DirichletBc]) -> OpResult<Self> {
        let bc_map = validate_and_collect_bcs(total_dofs, bcs)?;
        if bc_map.is_empty() {
            return Ok(Self {
                is_identity: true,
                free_to_global: (0..total_dofs).collect(),
                global_to_free: (0..total_dofs).map(Some).collect(),
                target_prescribed: Vec::new(),
            });
        }
        let mut global_to_free = vec![None; total_dofs];
        let mut free_to_global = Vec::with_capacity(total_dofs.saturating_sub(bc_map.len()));
        for (dof, slot) in global_to_free.iter_mut().enumerate() {
            if !bc_map.contains_key(&dof) {
                *slot = Some(free_to_global.len());
                free_to_global.push(dof);
            }
        }
        let target_prescribed = bc_map.into_iter().collect();
        Ok(Self {
            is_identity: false,
            free_to_global,
            global_to_free,
            target_prescribed,
        })
    }

    fn apply_scaled_bcs(&self, u: &mut [f64], load_factor: f64) {
        for &(dof, val) in &self.target_prescribed {
            u[dof] = load_factor * val;
        }
    }

    fn free_norm(&self, v: &[f64]) -> f64 {
        let sum_sq: f64 = if self.is_identity {
            v.iter().map(|&x| x * x).sum()
        } else {
            self.free_to_global.iter().map(|&g| v[g] * v[g]).sum()
        };
        sum_sq.sqrt()
    }

    fn extract_free_vec(&self, v: &[f64]) -> Vec<f64> {
        if self.is_identity {
            v.to_vec()
        } else {
            self.free_to_global.iter().map(|&g| v[g]).collect()
        }
    }
}

fn extract_free_submatrix(
    k_global: &SparseColMat<usize, f64>,
    global_to_free: &[Option<usize>],
    n_free: usize,
) -> OpResult<SparseColMat<usize, f64>> {
    let total_dofs = k_global.nrows();
    let sym = k_global.symbolic();
    let mut triplets = Vec::new();
    for col in 0..total_dofs {
        if let Some(f_col) = global_to_free[col] {
            let rows = sym.row_idx_of_col(col);
            let vals = k_global.val_of_col(col);
            for (row, &val) in rows.zip(vals.iter()) {
                if let Some(f_row) = global_to_free[row] {
                    triplets.push(Triplet::new(f_row, f_col, val));
                }
            }
        }
    }
    SparseColMat::<usize, f64>::try_new_from_triplets(n_free, n_free, &triplets)
        .map_err(|e| map_creation_error("k_ff", e))
}

/// Solves a Neo-Hookean hyperelastic BVP on `mesh` with incremental damped Newton-Raphson.
pub fn solve_neo_hookean(
    mesh: &FemMesh,
    material: &NeoHookeanMaterial,
    formulation: ElementFormulation,
    nodal_forces: &[f64],
    bcs: &[DirichletBc],
    config: &NewtonConfig,
) -> OpResult<HyperelasticSolution> {
    let mut system = NeoHookeanSystem::new(mesh, *material, formulation, nodal_forces)?;
    solve_newton_raphson(&mut system, bcs, config)
}

/// Solves a per-element Neo-Hookean hyperelastic BVP on `mesh` with incremental damped Newton-Raphson.
pub fn solve_neo_hookean_per_element(
    mesh: &FemMesh,
    materials: &[NeoHookeanMaterial],
    formulation: ElementFormulation,
    nodal_forces: &[f64],
    bcs: &[DirichletBc],
    config: &NewtonConfig,
) -> OpResult<HyperelasticSolution> {
    let mut system =
        NeoHookeanSystem::new_per_element(mesh, materials.to_vec(), formulation, nodal_forces)?;
    solve_newton_raphson(&mut system, bcs, config)
}

/// Solves a general [`NonlinearSystem`] from zero initial displacement using incremental load stepping.
pub fn solve_newton_raphson(
    system: &mut dyn NonlinearSystem,
    bcs: &[DirichletBc],
    config: &NewtonConfig,
) -> OpResult<HyperelasticSolution> {
    let u0 = vec![0.0_f64; system.num_dofs()];
    solve_newton_raphson_from(system, &u0, bcs, config)
}

/// Solves a [`NonlinearSystem`] from `initial_displacements` over `load_factor in (0, 1]`.
pub fn solve_newton_raphson_from(
    system: &mut dyn NonlinearSystem,
    initial_displacements: &[f64],
    bcs: &[DirichletBc],
    config: &NewtonConfig,
) -> OpResult<HyperelasticSolution> {
    let mut ldlt_cache = None;
    solve_newton_raphson_with_cache(system, initial_displacements, bcs, config, &mut ldlt_cache)
}

/// Solves a [`NonlinearSystem`] from `initial_displacements` while reusing `ldlt_cache`
/// across load steps and outer solver invocations with matching tangent sparsity.
pub fn solve_newton_raphson_with_cache(
    system: &mut dyn NonlinearSystem,
    initial_displacements: &[f64],
    bcs: &[DirichletBc],
    config: &NewtonConfig,
    ldlt_cache: &mut Option<SparseLdlt>,
) -> OpResult<HyperelasticSolution> {
    config.validate()?;
    let n_dofs = system.num_dofs();
    if initial_displacements.len() != n_dofs {
        return Err(OpError::invalid_parameter(
            "initial_displacements",
            format!(
                "expected {} DOFs, got {}",
                n_dofs,
                initial_displacements.len()
            ),
        ));
    }
    if let Some((i, _)) = initial_displacements
        .iter()
        .enumerate()
        .find(|(_, v)| !v.is_finite())
    {
        return Err(OpError::invalid_parameter(
            "initial_displacements",
            format!("non-finite initial displacement at DOF {i}"),
        ));
    }

    let dof_map = FreeDofMap::from_bcs(n_dofs, bcs)?;

    // Validate the initial configuration before stepping.
    let _ = system.evaluate(initial_displacements, 0.0, false)?;

    // Build load-factor stack in reverse order so `.pop()` yields ascending steps up to `1.0`.
    let n_steps = config.num_load_steps;
    let mut pending_steps: Vec<(f64, usize)> = (1..=n_steps)
        .rev()
        .map(|k| ((k as f64) / (n_steps as f64), 0_usize))
        .collect();

    let mut u_prev = initial_displacements.to_vec();
    let mut prev_delta_u: Option<Vec<f64>> = None;
    let mut prev_dt = 0.0_f64;
    let mut t_prev = 0.0_f64;
    let mut step_reports = Vec::with_capacity(n_steps);
    let mut last_reactions = vec![0.0_f64; n_dofs];
    let mut last_energy = 0.0_f64;
    let mut last_min_j = 1.0_f64;
    let mut last_min_pivot = f64::INFINITY;
    let mut last_neg_pivot = false;
    let mut last_res_norm = 0.0_f64;
    let mut last_rel_res = 0.0_f64;

    while let Some((t_next, depth)) = pending_steps.pop() {
        let dt = t_next - t_prev;
        let mut u_init = u_prev.clone();
        if let Some(ref du_prev) = prev_delta_u {
            if prev_dt > 0.0 {
                let scale = dt / prev_dt;
                if dof_map.is_identity {
                    for (dst, &du) in u_init.iter_mut().zip(du_prev) {
                        *dst += scale * du;
                    }
                } else {
                    for &g in &dof_map.free_to_global {
                        u_init[g] += scale * du_prev[g];
                    }
                }
            }
        }
        dof_map.apply_scaled_bcs(&mut u_init, t_next);

        // If the secant predictor inverted an element, fall back to un-extrapolated free DOFs.
        if prev_delta_u.is_some() && system.evaluate(&u_init, t_next, false).is_err() {
            u_init = u_prev.clone();
            dof_map.apply_scaled_bcs(&mut u_init, t_next);
        }

        match solve_single_load_step(system, &dof_map, &u_init, t_next, config, ldlt_cache) {
            Ok((u_conv, reactions, report)) => {
                let mut delta_u = vec![0.0_f64; n_dofs];
                for i in 0..n_dofs {
                    delta_u[i] = u_conv[i] - u_prev[i];
                }
                prev_delta_u = Some(delta_u);
                prev_dt = dt;
                t_prev = t_next;
                u_prev = u_conv;

                last_reactions = reactions;
                last_energy = report.potential_energy;
                last_min_j = report.min_jacobian;
                last_min_pivot = report.min_tangent_pivot;
                last_neg_pivot = report.has_negative_pivot;
                last_res_norm = report.residual_norm;
                last_rel_res = report.relative_residual;
                step_reports.push(report);
            }
            Err(err) => {
                if depth < config.max_step_bisections {
                    let t_mid = 0.5 * (t_prev + t_next);
                    pending_steps.push((t_next, depth + 1));
                    pending_steps.push((t_mid, depth + 1));
                } else {
                    return Err(err);
                }
            }
        }
    }

    Ok(HyperelasticSolution {
        displacements: u_prev,
        reactions: last_reactions,
        potential_energy: last_energy,
        residual_norm: last_res_norm,
        relative_residual: last_rel_res,
        min_jacobian: last_min_j,
        min_tangent_pivot: last_min_pivot,
        has_negative_pivot: last_neg_pivot,
        step_reports,
    })
}

fn solve_single_load_step(
    system: &mut dyn NonlinearSystem,
    dof_map: &FreeDofMap,
    u_start: &[f64],
    load_factor: f64,
    config: &NewtonConfig,
    ldlt_cache: &mut Option<SparseLdlt>,
) -> OpResult<(Vec<f64>, Vec<f64>, LoadStepReport)> {
    let n_free = dof_map.free_to_global.len();
    let mut u = u_start.to_vec();
    let ext_scale = system.reference_force_scale(load_factor);
    let mut ref_scale = ext_scale;

    for iter in 0..=config.max_iterations {
        let eval = system.evaluate(&u, load_factor, true)?;
        let r_free_norm = dof_map.free_norm(&eval.residual);
        if iter == 0 {
            ref_scale = ref_scale.max(r_free_norm);
        }
        let rel_res = if ref_scale > 0.0 {
            r_free_norm / ref_scale
        } else {
            0.0
        };

        let (min_pivot, has_negative_pivot) = if n_free == 0 {
            (f64::INFINITY, false)
        } else {
            let k_global = eval.tangent.as_ref().ok_or_else(|| {
                OpError::solver_did_not_converge(
                    "newton_raphson",
                    iter,
                    r_free_norm,
                    "nonlinear system did not return tangent matrix",
                )
            })?;
            let k_ff_owned;
            let k_ff: &SparseColMat<usize, f64> = if dof_map.is_identity {
                k_global
            } else {
                k_ff_owned = extract_free_submatrix(k_global, &dof_map.global_to_free, n_free)?;
                &k_ff_owned
            };
            match ldlt_cache {
                Some(cached) => cached.refactorize(k_ff)?,
                None => *ldlt_cache = Some(SparseLdlt::factorize(k_ff)?),
            }
            let ldlt = ldlt_cache.as_ref().expect("ldlt cache populated");
            (ldlt.min_pivot(), ldlt.has_negative_pivot())
        };

        let converged = r_free_norm <= config.absolute_tolerance
            || (ref_scale > 0.0 && rel_res <= config.relative_tolerance);
        if converged {
            let report = LoadStepReport {
                load_factor,
                iterations: iter,
                residual_norm: r_free_norm,
                relative_residual: rel_res,
                potential_energy: eval.potential_energy.unwrap_or(0.0),
                min_jacobian: eval.min_jacobian,
                min_tangent_pivot: min_pivot,
                has_negative_pivot,
            };
            return Ok((u, eval.residual, report));
        }

        if config.abort_on_negative_pivot && has_negative_pivot {
            return Err(OpError::solver_did_not_converge(
                "newton_raphson",
                iter,
                r_free_norm,
                format!(
                    "tangent matrix became indefinite (min_pivot={min_pivot:.3e} <= 0) at load_factor={load_factor:.4}"
                ),
            ));
        }

        if iter == config.max_iterations {
            return Err(OpError::solver_did_not_converge(
                "newton_raphson",
                iter,
                r_free_norm,
                format!(
                    "exceeded max_iterations={} at load_factor={load_factor:.4} (rel_res={rel_res:.3e})",
                    config.max_iterations
                ),
            ));
        }

        let ldlt = ldlt_cache.as_mut().expect("n_free > 0 has LDLT factorization");
        let r_free = dof_map.extract_free_vec(&eval.residual);
        let neg_r_free: Vec<f64> = r_free.iter().map(|&v| -v).collect();
        let du_free = ldlt.solve_with_scratch(&neg_r_free)?;

        let slope_pi: f64 = r_free.iter().zip(&du_free).map(|(r, d)| r * d).sum();
        let can_use_energy_armijo =
            !has_negative_pivot && eval.potential_energy.is_some() && slope_pi < 0.0;

        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut last_inverted: Option<OpError> = None;
        let mut had_valid_trial = false;

        for _ls in 0..=config.max_line_search_steps {
            let mut u_trial = u.clone();
            if dof_map.is_identity {
                for (dst, &du) in u_trial.iter_mut().zip(&du_free) {
                    *dst += alpha * du;
                }
            } else {
                for (f_idx, &g_dof) in dof_map.free_to_global.iter().enumerate() {
                    u_trial[g_dof] += alpha * du_free[f_idx];
                }
            }

            match system.evaluate(&u_trial, load_factor, false) {
                Ok(trial_eval) => {
                    had_valid_trial = true;
                    let trial_r_norm = dof_map.free_norm(&trial_eval.residual);
                    let trial_rel = if ref_scale > 0.0 {
                        trial_r_norm / ref_scale
                    } else {
                        0.0
                    };

                    let is_converged_trial = trial_r_norm <= config.absolute_tolerance
                        || (ref_scale > 0.0 && trial_rel <= config.relative_tolerance);
                    let residual_decreased =
                        trial_r_norm <= (1.0 - config.armijo_c1 * alpha) * r_free_norm;

                    let energy_decreased = if can_use_energy_armijo {
                        if let (Some(e0), Some(e1)) =
                            (eval.potential_energy, trial_eval.potential_energy)
                        {
                            let roundoff = 1e-12 * e0.abs().max(1.0);
                            e1 <= e0 + config.armijo_c1 * alpha * slope_pi
                                || (e1 <= e0 + roundoff && trial_r_norm < r_free_norm)
                        } else {
                            false
                        }
                    } else {
                        false
                    };

                    if is_converged_trial || energy_decreased || residual_decreased {
                        u = u_trial;
                        accepted = true;
                        break;
                    }
                }
                Err(err @ OpError::InvertedElement { .. }) => {
                    last_inverted = Some(err);
                }
                Err(err) => return Err(err),
            }

            alpha *= config.line_search_shrink;
        }

        if !accepted {
            if !had_valid_trial {
                if let Some(inv_err) = last_inverted {
                    return Err(inv_err);
                }
            }
            return Err(OpError::solver_did_not_converge(
                "newton_raphson",
                iter + 1,
                r_free_norm,
                format!(
                    "backtracking line search stalled after {} trials at load_factor={load_factor:.4}",
                    config.max_line_search_steps
                ),
            ));
        }
    }

    unreachable!("loop always returns on convergence or max_iterations")
}
