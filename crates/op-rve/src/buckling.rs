//! Nonlinear Neo-Hookean Periodic Boundary Condition (PBC) compression and
//! `faer` sparse `LDL^T` buckling-onset detection on voxel RVE meshes.
//!
//! Drives incremental uniaxial compression along `+Z` (or a chosen axis) up to a target
//! macroscopic engineering strain (default `35%`), checking at every converged load step:
//! 1. Whether `faer` sparse `LDL^T` on the condensed equilibrium tangent reports a non-positive pivot.
//! 2. Whether the consistent macroscopic tangent modulus drops below `5%` of initial stiffness.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::ldlt::factor::LdltRegularization;
use faer::reborrow::*;
use faer::sparse::linalg::cholesky::{
    factorize_symbolic_cholesky, supernodal::SupernodalLdltRef, LdltRef, SymbolicCholesky,
    SymbolicCholeskyRaw,
};
use faer::sparse::{CreationError, SparseColMat, Triplet};
use faer::{Conj, Par, Side};
use nalgebra::{DMatrix, DVector, Matrix3, Point3, Vector3};
use op_core::{OpError, OpResult};
use op_fem_core::{
    hex8_gauss_points, hex8_jacobian_at, ElementFormulation, FemElement, FemMesh,
    NeoHookeanMaterial,
};
use serde::{Deserialize, Serialize};

use crate::pbc::{voigt_strain_to_tensor, PbcDofMap};
use crate::voxel_rve::PeriodicVoxelMesh;

/// Macroscopic lateral boundary mode during uniaxial PBC compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PbcCompressionMode {
    /// Macroscopic transverse normal stresses vanish (`P_xx = P_yy = 0`, symmetric shear = 0);
    /// macroscopic transverse stretches and shear strains are solved as coupled free DOFs.
    UniaxialStress,
    /// Macroscopic transverse cell dimensions remain fixed (`H_xx = H_yy = 0`, `H_xy = ... = 0`)
    /// while internal periodic fluctuations remain free.
    UniaxialStrain,
}

/// Criterion that triggered buckling onset during incremental compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BucklingCriterion {
    /// No buckling criterion triggered up to `max_reached_strain`.
    None,
    /// `faer` sparse `LDL^T` detected a non-positive pivot (`D_ii <= 0`) on `K_c`.
    NonPositiveLdltPivot,
    /// Macroscopic tangent modulus dropped below `tangent_drop_ratio * E_initial`.
    TangentModulusDrop,
    /// Both non-positive `LDL^T` pivot and tangent-modulus drop occurred on the same step.
    Both,
}

/// Configuration for incremental nonlinear Neo-Hookean PBC compression and buckling detection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PbcBucklingConfig {
    /// Loading axis (`0 = X`, `1 = Y`, `2 = Z`; default `2` = axial `+Z`).
    pub axis: usize,
    /// Target maximum macroscopic compressive engineering strain in `(0.0, 0.90]` (default `0.35`).
    pub max_strain: f64,
    /// Number of uniform nominal strain increments over `(0, max_strain]` (default `20`).
    pub num_steps: usize,
    /// Macroscopic lateral boundary condition (default `UniaxialStrain`:
    /// `u(x + L_i) - u(x) = E_macro * L_i` with `E_macro = diag(0, 0, -eps)`).
    pub compression_mode: PbcCompressionMode,
    /// Hexahedral element formulation (default `ElementFormulation::FBarSri`).
    pub formulation: ElementFormulation,
    /// Buckling threshold ratio `E_tan / E_initial < tangent_drop_ratio` (default `0.05`).
    pub tangent_drop_ratio: f64,
    /// Deterministic periodic imperfection amplitude as a fraction of min voxel edge (default `1e-4`).
    pub imperfection_amplitude_ratio: f64,
    /// Explicit deterministic `u64` seed for periodic geometric imperfection.
    pub seed: u64,
    /// Stop incremental loading immediately at the first detected buckling step (default `true`).
    pub stop_on_buckling: bool,
    /// Maximum Newton iterations per strain increment.
    pub max_iterations: usize,
    /// Relative free-DOF residual tolerance.
    pub relative_tolerance: f64,
    /// Absolute condensed residual tolerance (`N*mm` / `N`).
    pub absolute_tolerance: f64,
    /// Armijo sufficient-decrease constant in `(0.0, 0.5)`.
    pub armijo_c1: f64,
    /// Backtracking line-search shrink factor in `(0.0, 1.0)`.
    pub line_search_shrink: f64,
    /// Maximum backtracking line-search trials per Newton iteration.
    pub max_line_search_steps: usize,
    /// Maximum adaptive increment bisections on Newton stall or element inversion.
    pub max_step_bisections: usize,
}

impl Default for PbcBucklingConfig {
    fn default() -> Self {
        Self {
            axis: 2,
            max_strain: 0.35,
            num_steps: 20,
            compression_mode: PbcCompressionMode::UniaxialStrain,
            formulation: ElementFormulation::FBarSri,
            tangent_drop_ratio: 0.05,
            imperfection_amplitude_ratio: 1e-4,
            seed: 0x5256_4542_5543_4B31,
            stop_on_buckling: true,
            max_iterations: 25,
            relative_tolerance: 1e-7,
            absolute_tolerance: 1e-7,
            armijo_c1: 1e-4,
            line_search_shrink: 0.5,
            max_line_search_steps: 20,
            max_step_bisections: 4,
        }
    }
}

impl PbcBucklingConfig {
    /// Validates all buckling solver parameters without silent clamping.
    pub fn validate(&self) -> OpResult<()> {
        if self.axis >= 3 {
            return Err(OpError::invalid_parameter(
                "axis",
                format!("loading axis must be 0, 1, or 2 (got {})", self.axis),
            ));
        }
        if !self.max_strain.is_finite() || self.max_strain <= 0.0 || self.max_strain > 0.90 {
            return Err(OpError::invalid_parameter(
                "max_strain",
                format!(
                    "max_strain must be finite and in (0.0, 0.90] (got {})",
                    self.max_strain
                ),
            ));
        }
        if self.num_steps == 0 {
            return Err(OpError::invalid_parameter(
                "num_steps",
                "num_steps must be >= 1",
            ));
        }
        if !self.tangent_drop_ratio.is_finite()
            || self.tangent_drop_ratio <= 0.0
            || self.tangent_drop_ratio >= 1.0
        {
            return Err(OpError::invalid_parameter(
                "tangent_drop_ratio",
                "tangent_drop_ratio must be finite and strictly in (0.0, 1.0)",
            ));
        }
        if !self.imperfection_amplitude_ratio.is_finite()
            || self.imperfection_amplitude_ratio < 0.0
            || self.imperfection_amplitude_ratio >= 0.05
        {
            return Err(OpError::invalid_parameter(
                "imperfection_amplitude_ratio",
                "imperfection_amplitude_ratio must be finite and in [0.0, 0.05)",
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
                "armijo_c1 must be finite and strictly in (0.0, 0.5)",
            ));
        }
        if !self.line_search_shrink.is_finite()
            || self.line_search_shrink <= 0.0
            || self.line_search_shrink >= 1.0
        {
            return Err(OpError::invalid_parameter(
                "line_search_shrink",
                "line_search_shrink must be finite and strictly in (0.0, 1.0)",
            ));
        }
        Ok(())
    }
}

/// Convergence and stability diagnostics at a single converged compressive strain step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BucklingStepReport {
    /// Applied macroscopic compressive engineering strain along `config.axis` (`> 0`).
    pub applied_strain: f64,
    /// Volume-averaged compressive PK1 engineering stress `-P_{axis,axis}` (`MPa`, `> 0` in compression).
    pub macro_stress_mpa: f64,
    /// Consistent macroscopic tangent modulus `d(sigma_eng)/d(eps)` (`MPa`).
    pub tangent_modulus_mpa: f64,
    /// Macroscopic transverse normal displacement gradients `[h_t0, h_t1]`.
    pub lateral_strains: [f64; 2],
    /// Newton iterations required to converge this step.
    pub iterations: usize,
    /// Condensed equilibrium residual norm.
    pub residual_norm: f64,
    /// Relative condensed equilibrium residual.
    pub relative_residual: f64,
    /// Minimum element deformation-gradient determinant `min det(F) > 0`.
    pub min_jacobian: f64,
    /// Minimum diagonal pivot of `faer` sparse `LDL^T` on `K_c`.
    pub min_tangent_pivot: f64,
    /// `true` if `SparseLdlt` reported any pivot `<= 0`.
    pub has_negative_pivot: bool,
    /// `true` if buckling onset was detected on this step.
    pub buckled: bool,
}

/// Result of incremental nonlinear Neo-Hookean PBC compression and buckling detection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PbcBucklingResult {
    /// First compressive strain where non-positive `LDL^T` pivot or `< 5%` tangent drop occurred.
    pub buckling_onset_strain: Option<f64>,
    /// Criterion that triggered `buckling_onset_strain`.
    pub criterion: BucklingCriterion,
    /// Initial macroscopic tangent modulus at `strain = 0` (`MPa`).
    pub initial_tangent_modulus_mpa: f64,
    /// Largest converged compressive strain reached (`<= config.max_strain`).
    pub max_reached_strain: f64,
    /// Maximum compressive engineering stress (`MPa`) observed over converged steps.
    pub peak_stress_mpa: f64,
    /// Per-step stress-strain and `LDL^T` stability history.
    pub step_reports: Vec<BucklingStepReport>,
    /// Final converged full-mesh displacement vector (`mm`).
    pub final_displacements: Vec<f64>,
    /// Solid volume fraction of the meshed RVE.
    pub relative_density: f64,
}

impl PbcBucklingResult {
    /// Returns `buckling_onset_strain` if buckling occurred, otherwise `max_reached_strain`.
    #[inline]
    pub fn effective_buckling_strain(&self) -> f64 {
        self.buckling_onset_strain.unwrap_or(self.max_reached_strain)
    }
}

/// Runs incremental uniaxial Neo-Hookean PBC compression on `rve` with uniform `material`.
pub fn solve_pbc_buckling(
    rve: &PeriodicVoxelMesh,
    material: &NeoHookeanMaterial,
    config: &PbcBucklingConfig,
) -> OpResult<PbcBucklingResult> {
    let materials = vec![*material; rve.mesh.num_elements()];
    solve_pbc_buckling_per_element(rve, &materials, config)
}

/// Runs incremental uniaxial Neo-Hookean PBC compression on `rve` with per-element materials.
pub fn solve_pbc_buckling_per_element(
    rve: &PeriodicVoxelMesh,
    materials: &[NeoHookeanMaterial],
    config: &PbcBucklingConfig,
) -> OpResult<PbcBucklingResult> {
    config.validate()?;
    let dof_map = PbcDofMap::from_rve(rve)?;
    let n_elems = rve.mesh.num_elements();
    if n_elems == 0 {
        return Err(OpError::InvalidGeometry(
            "RVE mesh contains zero elements".to_string(),
        ));
    }
    if materials.len() != n_elems {
        return Err(OpError::invalid_parameter(
            "materials",
            format!(
                "expected {n_elems} element materials, got {}",
                materials.len()
            ),
        ));
    }

    let perturbed_mesh = build_periodic_perturbed_mesh(rve, config)?;
    let mut ctx = BucklingContext::new(rve, &perturbed_mesh, materials, &dof_map, config)?;

    // Evaluate exact initial stiffness & LDLT stability at strain = 0.
    let n_c = ctx.num_condensed_dofs();
    let q_zero = vec![0.0_f64; n_c];
    let eval0 = ctx.evaluate(&q_zero, 0.0, true)?;
    let tangent0 = eval0
        .tangent
        .as_ref()
        .expect("initial evaluation requested tangent");
    let solver0 = ctx.factorize_tangent(tangent0)?;
    if solver0.has_negative_pivot() {
        return Err(OpError::solver_did_not_converge(
            "pbc_buckling",
            0,
            0.0,
            format!(
                "initial undeformed RVE tangent has non-positive pivot (min_pivot={:.3e}, percolates={:?})",
                solver0.min_pivot(),
                rve.percolates
            ),
        ));
    }
    let initial_tangent_modulus_mpa = ctx.compute_tangent_modulus(tangent0, &solver0, 0.0)?;
    if !initial_tangent_modulus_mpa.is_finite() || initial_tangent_modulus_mpa <= 0.0 {
        return Err(OpError::solver_did_not_converge(
            "pbc_buckling",
            0,
            0.0,
            format!(
                "non-positive initial macroscopic tangent modulus {initial_tangent_modulus_mpa:.3e} MPa (percolates={:?})",
                rve.percolates
            ),
        ));
    }

    let n_steps = config.num_steps;
    let mut pending_steps: Vec<(f64, usize)> = (1..=n_steps)
        .rev()
        .map(|k| (config.max_strain * (k as f64) / (n_steps as f64), 0_usize))
        .collect();

    let mut q_prev = q_zero;
    let mut prev_dq: Option<Vec<f64>> = None;
    let mut prev_deps = 0.0_f64;
    let mut eps_prev = 0.0_f64;
    let mut stress_prev = 0.0_f64;

    let mut step_reports = Vec::with_capacity(n_steps);
    let mut buckling_onset_strain: Option<f64> = None;
    let mut criterion = BucklingCriterion::None;
    let mut peak_stress_mpa = 0.0_f64;

    while let Some((eps_next, depth)) = pending_steps.pop() {
        let deps = eps_next - eps_prev;
        let mut q_init = q_prev.clone();
        if let Some(ref dq) = prev_dq {
            if prev_deps > 0.0 {
                let scale = deps / prev_deps;
                for i in 0..n_c {
                    q_init[i] += scale * dq[i];
                }
            }
        }
        if prev_dq.is_some() && ctx.evaluate(&q_init, eps_next, false).is_err() {
            q_init = q_prev.clone();
        }

        match solve_single_strain_step(
            &mut ctx,
            &q_init,
            eps_next,
            eps_prev,
            stress_prev,
            initial_tangent_modulus_mpa,
            config,
        ) {
            Ok((q_conv, mut report)) => {
                let mut dq = vec![0.0_f64; n_c];
                for i in 0..n_c {
                    dq[i] = q_conv[i] - q_prev[i];
                }
                prev_dq = Some(dq);
                prev_deps = deps;
                eps_prev = eps_next;
                stress_prev = report.macro_stress_mpa;
                peak_stress_mpa = peak_stress_mpa.max(report.macro_stress_mpa);

                let pivot_triggered = report.has_negative_pivot;
                let modulus_triggered = report.tangent_modulus_mpa
                    < config.tangent_drop_ratio * initial_tangent_modulus_mpa;
                if pivot_triggered || modulus_triggered {
                    report.buckled = true;
                    if buckling_onset_strain.is_none() {
                        buckling_onset_strain = Some(eps_next);
                        criterion = match (pivot_triggered, modulus_triggered) {
                            (true, true) => BucklingCriterion::Both,
                            (true, false) => BucklingCriterion::NonPositiveLdltPivot,
                            (false, true) => BucklingCriterion::TangentModulusDrop,
                            (false, false) => unreachable!(),
                        };
                    }
                }

                step_reports.push(report);
                q_prev = q_conv;

                if buckling_onset_strain.is_some() && config.stop_on_buckling {
                    break;
                }
            }
            Err(err) => {
                if depth < config.max_step_bisections {
                    let eps_mid = 0.5 * (eps_prev + eps_next);
                    pending_steps.push((eps_next, depth + 1));
                    pending_steps.push((eps_mid, depth + 1));
                } else {
                    return Err(err);
                }
            }
        }
    }

    let final_displacements = ctx.expand_full_displacement(&q_prev, eps_prev)?;

    Ok(PbcBucklingResult {
        buckling_onset_strain,
        criterion,
        initial_tangent_modulus_mpa,
        max_reached_strain: eps_prev,
        peak_stress_mpa,
        step_reports,
        final_displacements,
        relative_density: rve.relative_density,
    })
}

fn build_periodic_perturbed_mesh(
    rve: &PeriodicVoxelMesh,
    config: &PbcBucklingConfig,
) -> OpResult<FemMesh> {
    if config.imperfection_amplitude_ratio == 0.0 {
        return Ok(rve.mesh.clone());
    }
    let min_vox = rve.voxel_dims_mm[0]
        .min(rve.voxel_dims_mm[1])
        .min(rve.voxel_dims_mm[2]);
    let amp = config.imperfection_amplitude_ratio * min_vox;
    let n_masters = rve.periodicity.master_nodes.len();
    let mut rng = SplitMix64::new(config.seed ^ 0x9E37_79B9_7F4A_7C15);

    let mut master_deltas = Vec::with_capacity(n_masters);
    for m_idx in 0..n_masters {
        if m_idx == 0 {
            master_deltas.push([0.0_f64; 3]);
        } else {
            master_deltas.push([
                amp * rng.next_signed_unit(),
                amp * rng.next_signed_unit(),
                amp * rng.next_signed_unit(),
            ]);
        }
    }

    let mut nodes = Vec::with_capacity(rve.mesh.num_nodes());
    for (nid, p) in rve.mesh.nodes.iter().enumerate() {
        let m_nid = rve.periodicity.node_master[nid];
        let dense_m = rve.periodicity.master_to_dense[m_nid].ok_or_else(|| {
            OpError::InvalidGeometry(format!("node {nid} maps to non-master node {m_nid}"))
        })?;
        let d = master_deltas[dense_m];
        nodes.push(Point3::new(p.x + d[0], p.y + d[1], p.z + d[2]));
    }
    FemMesh::try_new(nodes, rve.mesh.elements.clone())
}

#[derive(Clone)]
struct CachedHexElement {
    nodes: [usize; 8],
    red_bases: [Option<usize>; 8],
    gauss_weights: [f64; 8],
    gauss_ref_grads: [[Vector3<f64>; 8]; 8],
    vol_ref: f64,
    has_axis_shift: bool,
    g_axis_e: [f64; 24],
    g_macro_e: Vec<[f64; 24]>,
    mu: f64,
    lambda: f64,
    mat: NeoHookeanMaterial,
}

#[derive(Clone, Copy)]
struct PointKin8 {
    weight: f64,
    ref_grads: [Vector3<f64>; 8],
    f: Matrix3<f64>,
    j: f64,
    spatial_grads: [Vector3<f64>; 8],
    i1: f64,
    i1_iso: f64,
    f_ref_grads: [Vector3<f64>; 8],
}

struct CondensedTangent {
    k_rr: SparseColMat<usize, f64>,
    b_cols: Vec<Vec<f64>>,
    k_mm: DMatrix<f64>,
    c_r: Vec<f64>,
    c_m: Vec<f64>,
    g_axis_k_g_axis: f64,
}

struct CachedLdlt {
    symbolic: std::sync::Arc<SymbolicCholesky<usize>>,
    l_values: Vec<f64>,
    has_neg_pivot: bool,
    min_piv: f64,
}

impl CachedLdlt {
    fn factorize(
        mat: &SparseColMat<usize, f64>,
        symbolic_cache: &mut Option<std::sync::Arc<SymbolicCholesky<usize>>>,
    ) -> OpResult<Self> {
        let n = mat.nrows();
        let symbolic = if let Some(sym) = symbolic_cache.as_ref() {
            std::sync::Arc::clone(sym)
        } else {
            let sym = std::sync::Arc::new(
                factorize_symbolic_cholesky(
                    mat.symbolic(),
                    Side::Lower,
                    Default::default(),
                    Default::default(),
                )
                .map_err(|err| {
                    OpError::solver_did_not_converge(
                        "faer_sparse_ldlt",
                        1,
                        f64::NAN,
                        format!("symbolic Cholesky failed: {err:?}"),
                    )
                })?,
            );
            *symbolic_cache = Some(std::sync::Arc::clone(&sym));
            sym
        };

        let mut l_values = vec![0.0_f64; symbolic.len_val()];
        let scratch_req =
            symbolic.factorize_numeric_ldlt_scratch::<f64>(Par::Seq, Default::default());
        let mut mem = MemBuffer::try_new(scratch_req).map_err(|_| {
            OpError::solver_did_not_converge(
                "faer_sparse_ldlt",
                1,
                f64::NAN,
                "failed to allocate LDLT factorization scratch buffer",
            )
        })?;

        symbolic
            .factorize_numeric_ldlt(
                &mut l_values,
                mat.rb(),
                Side::Lower,
                LdltRegularization::default(),
                Par::Seq,
                MemStack::new(&mut mem),
                Default::default(),
            )
            .map_err(|err| {
                OpError::solver_did_not_converge(
                    "faer_sparse_ldlt",
                    1,
                    f64::NAN,
                    format!("numeric LDLT factorization failed: {err:?}"),
                )
            })?;

        let pivots = extract_ldlt_pivots(&symbolic, &l_values);
        let has_neg_pivot = pivots.iter().any(|&d| !d.is_finite() || d <= 0.0);
        let min_piv = pivots.iter().copied().fold(f64::INFINITY, f64::min);

        let _ = n;
        Ok(Self {
            symbolic,
            l_values,
            has_neg_pivot,
            min_piv,
        })
    }

    fn solve(&self, rhs: &[f64]) -> OpResult<Vec<f64>> {
        let n = self.symbolic.nrows();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut x = rhs.to_vec();
        let x_mat = faer::MatMut::from_column_major_slice_mut(&mut x, n, 1);
        let scratch_req = self.symbolic.solve_in_place_scratch::<f64>(1, Par::Seq);
        let mut mem = MemBuffer::try_new(scratch_req).map_err(|_| {
            OpError::solver_did_not_converge(
                "faer_sparse_ldlt",
                1,
                f64::NAN,
                "failed to allocate LDLT solve scratch buffer",
            )
        })?;
        let ldlt = LdltRef::new(&self.symbolic, &self.l_values);
        ldlt.solve_in_place_with_conj(Conj::No, x_mat, Par::Seq, MemStack::new(&mut mem));
        if let Some((i, _)) = x.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(OpError::solver_did_not_converge(
                "faer_sparse_ldlt",
                1,
                f64::NAN,
                format!("non-finite solution entry at DOF {i}"),
            ));
        }
        Ok(x)
    }
}

fn extract_ldlt_pivots(symbolic: &SymbolicCholesky<usize>, l_values: &[f64]) -> Vec<f64> {
    let n = symbolic.nrows();
    let mut pivots = Vec::with_capacity(n);
    match symbolic.raw() {
        SymbolicCholeskyRaw::Simplicial(sim) => {
            let col_ptr = sim.col_ptr();
            for j in 0..n {
                pivots.push(l_values[col_ptr[j]]);
            }
        }
        SymbolicCholeskyRaw::Supernodal(sup) => {
            let ldlt_sup = SupernodalLdltRef::new(sup, l_values);
            for s in 0..sup.n_supernodes() {
                let block = ldlt_sup.supernode(s).val();
                let diag = block.diagonal().column_vector();
                for j in 0..diag.nrows() {
                    pivots.push(diag[j]);
                }
            }
        }
    }
    pivots
}

struct CondensedTangentSolver {
    ldlt_rr: CachedLdlt,
    b_cols: Vec<Vec<f64>>,
    y_cols: Vec<Vec<f64>>,
    schur: DMatrix<f64>,
    min_schur_eig: f64,
    schur_has_non_pos_eig: bool,
}

impl CondensedTangentSolver {
    fn factorize(
        t: &CondensedTangent,
        symbolic_cache: &mut Option<std::sync::Arc<SymbolicCholesky<usize>>>,
    ) -> OpResult<Self> {
        let ldlt_rr = CachedLdlt::factorize(&t.k_rr, symbolic_cache)?;
        let m = t.b_cols.len();
        if m == 0 {
            return Ok(Self {
                ldlt_rr,
                b_cols: Vec::new(),
                y_cols: Vec::new(),
                schur: DMatrix::zeros(0, 0),
                min_schur_eig: f64::INFINITY,
                schur_has_non_pos_eig: false,
            });
        }

        let mut y_cols = Vec::with_capacity(m);
        for b in &t.b_cols {
            y_cols.push(ldlt_rr.solve(b)?);
        }

        let mut schur = t.k_mm.clone();
        for i in 0..m {
            for j in 0..=i {
                let s_ij = t.k_mm[(i, j)] - dot(&t.b_cols[i], &y_cols[j]);
                schur[(i, j)] = s_ij;
                schur[(j, i)] = s_ij;
            }
        }
        for i in 0..m {
            for j in (i + 1)..m {
                let avg = 0.5 * (schur[(i, j)] + schur[(j, i)]);
                schur[(i, j)] = avg;
                schur[(j, i)] = avg;
            }
        }

        let eig = schur.clone().symmetric_eigen();
        let min_schur_eig = eig
            .eigenvalues
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let schur_has_non_pos_eig = !min_schur_eig.is_finite() || min_schur_eig <= 0.0;

        Ok(Self {
            ldlt_rr,
            b_cols: t.b_cols.clone(),
            y_cols,
            schur,
            min_schur_eig,
            schur_has_non_pos_eig,
        })
    }

    #[inline]
    fn has_negative_pivot(&self) -> bool {
        self.ldlt_rr.has_neg_pivot || self.schur_has_non_pos_eig
    }

    #[inline]
    fn min_pivot(&self) -> f64 {
        self.ldlt_rr.min_piv.min(self.min_schur_eig)
    }

    fn solve(&self, rhs_r: &[f64], rhs_m: &[f64]) -> OpResult<(Vec<f64>, Vec<f64>)> {
        let z = self.ldlt_rr.solve(rhs_r)?;
        let m = self.b_cols.len();
        if m == 0 {
            return Ok((z, Vec::new()));
        }
        let mut rhs_s = DVector::zeros(m);
        for i in 0..m {
            rhs_s[i] = rhs_m[i] - dot(&self.b_cols[i], &z);
        }
        let sol_m = self.schur.clone().lu().solve(&rhs_s).ok_or_else(|| {
            OpError::solver_did_not_converge(
                "pbc_buckling_schur",
                1,
                f64::NAN,
                "singular macroscopic Schur complement",
            )
        })?;
        let mut sol_r = z;
        let mut h = Vec::with_capacity(m);
        for j in 0..m {
            let hj = sol_m[j];
            if !hj.is_finite() {
                return Err(OpError::solver_did_not_converge(
                    "pbc_buckling_schur",
                    1,
                    f64::NAN,
                    "non-finite macroscopic Schur solution",
                ));
            }
            h.push(hj);
            if hj != 0.0 {
                let yj = &self.y_cols[j];
                for (dst, &yv) in sol_r.iter_mut().zip(yj.iter()) {
                    *dst -= hj * yv;
                }
            }
        }
        Ok((sol_r, h))
    }
}

struct BucklingEval {
    potential_energy: f64,
    r_c: Vec<f64>,
    tangent: Option<CondensedTangent>,
    macro_stress_mpa: f64,
    min_jacobian: f64,
}

struct BucklingContext<'a> {
    elements: Vec<CachedHexElement>,
    dof_map: &'a PbcDofMap,
    formulation: ElementFormulation,
    v_rve: f64,
    g_axis: Vec<f64>,
    g_macro: Vec<Vec<f64>>,
    t_axes: [usize; 2],
    symbolic_cache: Option<std::sync::Arc<SymbolicCholesky<usize>>>,
}

impl<'a> BucklingContext<'a> {
    fn new(
        rve: &PeriodicVoxelMesh,
        mesh: &FemMesh,
        materials: &[NeoHookeanMaterial],
        dof_map: &'a PbcDofMap,
        config: &PbcBucklingConfig,
    ) -> OpResult<Self> {
        mesh.validate()?;
        let t_axes = match config.axis {
            0 => [1, 2],
            1 => [0, 2],
            2 => [0, 1],
            _ => unreachable!("validated axis < 3"),
        };

        let unit_jump = |voigt_idx: usize| -> Vec<f64> {
            let mut v = [0.0_f64; 6];
            v[voigt_idx] = 1.0;
            let eps = voigt_strain_to_tensor(&v);
            dof_map.macro_jump_vector(&eps)
        };

        let g_axis = unit_jump(config.axis);
        let g_macro = match config.compression_mode {
            PbcCompressionMode::UniaxialStress => {
                vec![
                    unit_jump(t_axes[0]),
                    unit_jump(t_axes[1]),
                    unit_jump(3),
                    unit_jump(4),
                    unit_jump(5),
                ]
            }
            PbcCompressionMode::UniaxialStrain => Vec::new(),
        };

        let gauss = hex8_gauss_points();
        let mut elements = Vec::with_capacity(mesh.num_elements());
        for (elem_id, elem) in mesh.elements.iter().enumerate() {
            let FemElement::Hex8(n) = elem else {
                return Err(OpError::InvalidGeometry(format!(
                    "PBC buckling solver requires Hex8 elements (found non-Hex8 at element {elem_id})"
                )));
            };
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
            let mut gauss_weights = [0.0_f64; 8];
            let mut gauss_ref_grads = [[Vector3::zeros(); 8]; 8];
            let mut vol_ref = 0.0_f64;
            for (q_idx, &(xi, eta, zeta)) in gauss.iter().enumerate() {
                let (jac, det_j0, ref_grads) = hex8_jacobian_at(&coords, xi, eta, zeta, elem_id)?;
                let inv_t = jac.transpose().try_inverse().ok_or(OpError::InvertedElement {
                    element_id: elem_id,
                    jacobian: det_j0,
                })?;
                let mut spatial = [Vector3::zeros(); 8];
                for a in 0..8 {
                    spatial[a] = inv_t * ref_grads[a];
                }
                gauss_weights[q_idx] = det_j0;
                gauss_ref_grads[q_idx] = spatial;
                vol_ref += det_j0;
            }
            let mut red_bases = [None; 8];
            let mut g_axis_e = [0.0_f64; 24];
            let mut has_axis_shift = false;
            let mut g_macro_e = vec![[0.0_f64; 24]; g_macro.len()];
            for (a, &nid) in n.iter().enumerate() {
                red_bases[a] = dof_map.node_to_reduced_base[nid];
                let gb = 3 * nid;
                let lb = 3 * a;
                g_axis_e[lb] = g_axis[gb];
                g_axis_e[lb + 1] = g_axis[gb + 1];
                g_axis_e[lb + 2] = g_axis[gb + 2];
                if g_axis[gb] != 0.0 || g_axis[gb + 1] != 0.0 || g_axis[gb + 2] != 0.0 {
                    has_axis_shift = true;
                }
                for (m_idx, gm) in g_macro.iter().enumerate() {
                    g_macro_e[m_idx][lb] = gm[gb];
                    g_macro_e[m_idx][lb + 1] = gm[gb + 1];
                    g_macro_e[m_idx][lb + 2] = gm[gb + 2];
                }
            }
            let mat = materials[elem_id];
            elements.push(CachedHexElement {
                nodes: *n,
                red_bases,
                gauss_weights,
                gauss_ref_grads,
                vol_ref,
                has_axis_shift,
                g_axis_e,
                g_macro_e,
                mu: mat.lame_mu(),
                lambda: mat.lame_lambda(),
                mat,
            });
        }

        Ok(Self {
            elements,
            dof_map,
            formulation: config.formulation,
            v_rve: rve.spec.total_volume_mm3(),
            g_axis,
            g_macro,
            t_axes,
            symbolic_cache: None,
        })
    }

    #[inline]
    fn num_macro_dofs(&self) -> usize {
        self.g_macro.len()
    }

    #[inline]
    fn num_condensed_dofs(&self) -> usize {
        self.dof_map.num_reduced_dofs + self.num_macro_dofs()
    }

    fn expand_full_displacement(&self, q: &[f64], eps_comp: f64) -> OpResult<Vec<f64>> {
        let n_red = self.dof_map.num_reduced_dofs;
        if q.len() != self.num_condensed_dofs() {
            return Err(OpError::invalid_parameter(
                "q",
                format!(
                    "expected {} condensed DOFs, got {}",
                    self.num_condensed_dofs(),
                    q.len()
                ),
            ));
        }
        let mut jump_total = vec![0.0_f64; self.dof_map.total_dofs];
        for (i, &ga) in self.g_axis.iter().enumerate() {
            jump_total[i] -= eps_comp * ga;
        }
        for (m_idx, g_m) in self.g_macro.iter().enumerate() {
            let h_m = q[n_red + m_idx];
            if h_m != 0.0 {
                for (i, &gm_i) in g_m.iter().enumerate() {
                    jump_total[i] += h_m * gm_i;
                }
            }
        }
        self.dof_map.expand_displacement(&q[..n_red], &jump_total)
    }

    fn factorize_tangent(&mut self, tangent: &CondensedTangent) -> OpResult<CondensedTangentSolver> {
        CondensedTangentSolver::factorize(tangent, &mut self.symbolic_cache)
    }

    fn evaluate(
        &self,
        q: &[f64],
        eps_comp: f64,
        need_tangent: bool,
    ) -> OpResult<BucklingEval> {
        let u_full = self.expand_full_displacement(q, eps_comp)?;
        let n_red = self.dof_map.num_reduced_dofs;
        let n_macro = self.num_macro_dofs();

        let mut total_energy = 0.0_f64;
        let mut r_c = vec![0.0_f64; n_red + n_macro];
        let mut macro_force_axis = 0.0_f64;
        let mut min_jacobian = f64::INFINITY;

        let mut triplets = if need_tangent {
            Vec::with_capacity(self.elements.len() * 300)
        } else {
            Vec::new()
        };
        let mut b_cols = if need_tangent {
            vec![vec![0.0_f64; n_red]; n_macro]
        } else {
            Vec::new()
        };
        let mut k_mm = if need_tangent {
            DMatrix::zeros(n_macro, n_macro)
        } else {
            DMatrix::zeros(0, 0)
        };
        let mut c_r = if need_tangent {
            vec![0.0_f64; n_red]
        } else {
            Vec::new()
        };
        let mut c_m = if need_tangent {
            vec![0.0_f64; n_macro]
        } else {
            Vec::new()
        };
        let mut g_axis_k_g_axis = 0.0_f64;

        for (elem_id, elem) in self.elements.iter().enumerate() {
            let mut u_e = [Vector3::zeros(); 8];
            for (a, &nid) in elem.nodes.iter().enumerate() {
                let base = 3 * nid;
                u_e[a] = Vector3::new(u_full[base], u_full[base + 1], u_full[base + 2]);
            }

            let mut q_kins = [PointKin8 {
                weight: 0.0,
                ref_grads: [Vector3::zeros(); 8],
                f: Matrix3::identity(),
                j: 1.0,
                spatial_grads: [Vector3::zeros(); 8],
                i1: 3.0,
                i1_iso: 3.0,
                f_ref_grads: [Vector3::zeros(); 8],
            }; 8];

            for q_idx in 0..8 {
                let ref_grads = &elem.gauss_ref_grads[q_idx];
                let mut f = Matrix3::identity();
                for a in 0..8 {
                    f += u_e[a] * ref_grads[a].transpose();
                }
                let j = f.determinant();
                if !j.is_finite() || j <= 0.0 {
                    return Err(OpError::InvertedElement {
                        element_id: elem_id,
                        jacobian: j,
                    });
                }
                min_jacobian = min_jacobian.min(j);
                let f_inv_t = f.transpose().try_inverse().ok_or(OpError::InvertedElement {
                    element_id: elem_id,
                    jacobian: j,
                })?;
                let mut spatial_grads = [Vector3::zeros(); 8];
                let mut f_ref_grads = [Vector3::zeros(); 8];
                for a in 0..8 {
                    spatial_grads[a] = f_inv_t * ref_grads[a];
                    f_ref_grads[a] = f * ref_grads[a];
                }
                let i1 = f.norm_squared();
                let i1_iso = j.powf(-2.0 / 3.0) * i1;
                q_kins[q_idx] = PointKin8 {
                    weight: elem.gauss_weights[q_idx],
                    ref_grads: *ref_grads,
                    f,
                    j,
                    spatial_grads,
                    i1,
                    i1_iso,
                    f_ref_grads,
                };
            }

            let mut f_e = [0.0_f64; 24];
            let mut k_e = [0.0_f64; 576];

            match self.formulation {
                ElementFormulation::StandardFullIntegration => {
                    for kin in &q_kins {
                        let st = elem.mat.evaluate(&kin.f, elem_id)?;
                        total_energy += kin.weight * st.energy_density;
                        for a in 0..8 {
                            let fa = (st.pk1_stress * kin.ref_grads[a]) * kin.weight;
                            let ca = 3 * a;
                            f_e[ca] += fa.x;
                            f_e[ca + 1] += fa.y;
                            f_e[ca + 2] += fa.z;
                        }
                        if need_tangent {
                            for a in 0..8 {
                                for b in 0..8 {
                                    let block = elem.mat.tangent_block(
                                        kin.j,
                                        &kin.ref_grads[a],
                                        &kin.ref_grads[b],
                                        &kin.spatial_grads[a],
                                        &kin.spatial_grads[b],
                                    ) * kin.weight;
                                    add_block_3x3_flat(&mut k_e, a, b, &block);
                                }
                            }
                        }
                    }
                }
                ElementFormulation::FBarSri => {
                    let mu = elem.mu;
                    let lambda = elem.lambda;
                    let vol_ref = elem.vol_ref;
                    let mut vol_def = 0.0_f64;
                    let mut s_iso = 0.0_f64;
                    let mut b_vec = [0.0_f64; 24];
                    let mut s_vec = [0.0_f64; 24];

                    for kin in &q_kins {
                        vol_def += kin.weight * kin.j;
                        s_iso += 0.5 * mu * kin.weight * kin.i1_iso;
                        let factor_s = mu * kin.weight * kin.j.powf(-2.0 / 3.0);
                        let third_i1 = kin.i1 / 3.0;
                        let wj = kin.weight * kin.j;
                        for a in 0..8 {
                            let c = 3 * a;
                            let sg = &kin.spatial_grads[a];
                            let frg = &kin.f_ref_grads[a];
                            b_vec[c] += sg.x * wj;
                            b_vec[c + 1] += sg.y * wj;
                            b_vec[c + 2] += sg.z * wj;

                            s_vec[c] += (frg.x - sg.x * third_i1) * factor_s;
                            s_vec[c + 1] += (frg.y - sg.y * third_i1) * factor_s;
                            s_vec[c + 2] += (frg.z - sg.z * third_i1) * factor_s;
                        }
                    }

                    if !vol_ref.is_finite()
                        || vol_ref <= 0.0
                        || !vol_def.is_finite()
                        || vol_def <= 0.0
                    {
                        return Err(OpError::InvertedElement {
                            element_id: elem_id,
                            jacobian: vol_def / vol_ref.max(1e-30),
                        });
                    }

                    let j_bar = vol_def / vol_ref;
                    let inv_vol_ref = 1.0 / vol_ref;
                    for v in &mut b_vec {
                        *v *= inv_vol_ref;
                    }
                    let ln_j_bar = j_bar.ln();
                    let phi = j_bar.powf(2.0 / 3.0);
                    let phi_p = (2.0 / 3.0) * j_bar.powf(-1.0 / 3.0);
                    let phi_pp = -(2.0 / 9.0) * j_bar.powf(-4.0 / 3.0);

                    let u_val = -1.5 * mu - mu * ln_j_bar + 0.5 * lambda * ln_j_bar * ln_j_bar;
                    let u_p = (-mu + lambda * ln_j_bar) / j_bar;
                    let u_pp = (lambda + mu - lambda * ln_j_bar) / (j_bar * j_bar);

                    total_energy += phi * s_iso + vol_ref * u_val;

                    let b_scale = phi_p * s_iso + vol_ref * u_p;
                    for i in 0..24 {
                        f_e[i] = b_vec[i] * b_scale + s_vec[i] * phi;
                    }

                    if need_tangent {
                        let bb_coeff = phi_pp * s_iso + vol_ref * u_pp;
                        for r in 0..24 {
                            let br = b_vec[r];
                            let sr = s_vec[r];
                            let row_off = r * 24;
                            for c in 0..=r {
                                let val = bb_coeff * br * b_vec[c]
                                    + phi_p * (br * s_vec[c] + sr * b_vec[c]);
                                k_e[row_off + c] += val;
                            }
                        }

                        let j_hess_scale = (phi_p * s_iso) / vol_ref + u_p;
                        for kin in &q_kins {
                            add_iso_point_hessian_lower(
                                &mut k_e,
                                kin,
                                0.5 * mu * kin.weight * phi,
                            );
                            add_vol_point_hessian_lower(&mut k_e, kin, j_hess_scale * kin.weight);
                        }

                        // Mirror lower triangle to upper triangle for symmetric element-vector products.
                        for r in 0..24 {
                            for c in (r + 1)..24 {
                                k_e[r * 24 + c] = k_e[c * 24 + r];
                            }
                        }
                    }
                }
            }

            // Scatter residual directly into condensed coordinates.
            for (a, &ra_opt) in elem.red_bases.iter().enumerate() {
                if let Some(ra_base) = ra_opt {
                    let ca = 3 * a;
                    r_c[ra_base] += f_e[ca];
                    r_c[ra_base + 1] += f_e[ca + 1];
                    r_c[ra_base + 2] += f_e[ca + 2];
                }
            }
            if elem.has_axis_shift {
                macro_force_axis += dot24(&elem.g_axis_e, &f_e);
            }
            for (m_idx, gm_e) in elem.g_macro_e.iter().enumerate() {
                r_c[n_red + m_idx] += dot24(gm_e, &f_e);
            }

            if need_tangent {
                // Scatter lower triangle of k_e into k_rr triplets.
                for (a, &ra_opt) in elem.red_bases.iter().enumerate() {
                    let Some(ra_base) = ra_opt else {
                        continue;
                    };
                    for ca in 0..3 {
                        let row = ra_base + ca;
                        let la = 3 * a + ca;
                        let row_off = la * 24;
                        for (b, &rb_opt) in elem.red_bases.iter().enumerate() {
                            let Some(rb_base) = rb_opt else {
                                continue;
                            };
                            for cb in 0..3 {
                                let col = rb_base + cb;
                                if row >= col {
                                    let val = k_e[row_off + 3 * b + cb];
                                    if val != 0.0 {
                                        triplets.push(Triplet::new(row, col, val));
                                    }
                                }
                            }
                        }
                    }
                }

                // Scatter macroscopic coupling columns B, K_mm, and axial tangent vector c.
                if n_macro > 0 {
                    let mut ke_gm = Vec::with_capacity(n_macro);
                    for (m_idx, gm_e) in elem.g_macro_e.iter().enumerate() {
                        let w = matvec24(&k_e, gm_e);
                        let b_col = &mut b_cols[m_idx];
                        for (a, &ra_opt) in elem.red_bases.iter().enumerate() {
                            if let Some(ra_base) = ra_opt {
                                let la = 3 * a;
                                b_col[ra_base] += w[la];
                                b_col[ra_base + 1] += w[la + 1];
                                b_col[ra_base + 2] += w[la + 2];
                            }
                        }
                        ke_gm.push(w);
                    }
                    for i in 0..n_macro {
                        for j in 0..=i {
                            let val = dot24(&elem.g_macro_e[i], &ke_gm[j]);
                            k_mm[(i, j)] += val;
                            if i != j {
                                k_mm[(j, i)] += val;
                            }
                        }
                    }
                }

                if elem.has_axis_shift {
                    let ke_g_axis = matvec24(&k_e, &elem.g_axis_e);
                    g_axis_k_g_axis += dot24(&elem.g_axis_e, &ke_g_axis);
                    for (a, &ra_opt) in elem.red_bases.iter().enumerate() {
                        if let Some(ra_base) = ra_opt {
                            let la = 3 * a;
                            c_r[ra_base] += ke_g_axis[la];
                            c_r[ra_base + 1] += ke_g_axis[la + 1];
                            c_r[ra_base + 2] += ke_g_axis[la + 2];
                        }
                    }
                    for (m_idx, gm_e) in elem.g_macro_e.iter().enumerate() {
                        c_m[m_idx] += dot24(gm_e, &ke_g_axis);
                    }
                }
            }
        }

        let macro_stress_mpa = -macro_force_axis / self.v_rve;
        let tangent = if need_tangent {
            let k_rr = SparseColMat::<usize, f64>::try_new_from_triplets(n_red, n_red, &triplets)
                .map_err(|e| map_creation_error("k_rr", e))?;
            Some(CondensedTangent {
                k_rr,
                b_cols,
                k_mm,
                c_r,
                c_m,
                g_axis_k_g_axis,
            })
        } else {
            None
        };

        Ok(BucklingEval {
            potential_energy: total_energy,
            r_c,
            tangent,
            macro_stress_mpa,
            min_jacobian,
        })
    }

    fn compute_tangent_modulus(
        &self,
        tangent: &CondensedTangent,
        solver: &CondensedTangentSolver,
        fallback_secant: f64,
    ) -> OpResult<f64> {
        let has_negative_pivot = solver.has_negative_pivot();
        match solver.solve(&tangent.c_r, &tangent.c_m) {
            Ok((v_r, v_m)) => {
                let quad = dot(&tangent.c_r, &v_r) + dot(&tangent.c_m, &v_m);
                let e_tan = (tangent.g_axis_k_g_axis - quad) / self.v_rve;
                if e_tan.is_finite() {
                    Ok(e_tan)
                } else if has_negative_pivot {
                    Ok(fallback_secant)
                } else {
                    Err(OpError::solver_did_not_converge(
                        "pbc_buckling",
                        1,
                        f64::NAN,
                        "non-finite macroscopic tangent modulus",
                    ))
                }
            }
            Err(err) => {
                if has_negative_pivot {
                    Ok(fallback_secant)
                } else {
                    Err(err)
                }
            }
        }
    }
}

#[inline]
fn dot24(a: &[f64; 24], b: &[f64; 24]) -> f64 {
    let mut s = 0.0_f64;
    for i in 0..24 {
        s += a[i] * b[i];
    }
    s
}

#[inline]
fn matvec24(k: &[f64; 576], x: &[f64; 24]) -> [f64; 24] {
    let mut y = [0.0_f64; 24];
    for r in 0..24 {
        let row_off = r * 24;
        let mut s = 0.0_f64;
        for c in 0..24 {
            s += k[row_off + c] * x[c];
        }
        y[r] = s;
    }
    y
}

#[inline]
fn add_block_3x3_flat(k_e: &mut [f64; 576], a: usize, b: usize, block: &Matrix3<f64>) {
    let ra = 3 * a;
    let cb = 3 * b;
    for r in 0..3 {
        let row_off = (ra + r) * 24 + cb;
        k_e[row_off] += block[(r, 0)];
        k_e[row_off + 1] += block[(r, 1)];
        k_e[row_off + 2] += block[(r, 2)];
    }
}

#[inline]
fn add_iso_point_hessian_lower(k_e: &mut [f64; 576], kin: &PointKin8, scale: f64) {
    let factor = 2.0 * scale * kin.j.powf(-2.0 / 3.0);
    let c_two_thirds = (2.0 / 3.0) * factor;
    let c_two_ninths_i1 = ((2.0 / 9.0) * kin.i1) * factor;
    let c_third_i1 = (kin.i1 / 3.0) * factor;

    for a in 0..8 {
        let ra = 3 * a;
        let rg_a = &kin.ref_grads[a];
        let sg_a = &kin.spatial_grads[a];
        let fg_a = &kin.f_ref_grads[a];
        for b in 0..=a {
            let cb = 3 * b;
            let rg_b = &kin.ref_grads[b];
            let sg_b = &kin.spatial_grads[b];
            let fg_b = &kin.f_ref_grads[b];

            let diag_term = factor * (rg_a.x * rg_b.x + rg_a.y * rg_b.y + rg_a.z * rg_b.z);
            let fg_ax = [fg_a.x, fg_a.y, fg_a.z];
            let sg_ax = [sg_a.x, sg_a.y, sg_a.z];
            let fg_bx = [fg_b.x, fg_b.y, fg_b.z];
            let sg_bx = [sg_b.x, sg_b.y, sg_b.z];

            for r in 0..3 {
                let row_off = (ra + r) * 24 + cb;
                let c_end = if a == b { r + 1 } else { 3 };
                for c in 0..c_end {
                    let mut val = c_two_ninths_i1 * sg_ax[r] * sg_bx[c]
                        + c_third_i1 * sg_bx[r] * sg_ax[c]
                        - c_two_thirds * (fg_ax[r] * sg_bx[c] + sg_ax[r] * fg_bx[c]);
                    if r == c {
                        val += diag_term;
                    }
                    k_e[row_off + c] += val;
                }
            }
        }
    }
}

#[inline]
fn add_vol_point_hessian_lower(k_e: &mut [f64; 576], kin: &PointKin8, scale: f64) {
    let factor = scale * kin.j;
    for a in 1..8 {
        let ra = 3 * a;
        let sg_a = &kin.spatial_grads[a];
        let sg_ax = [sg_a.x, sg_a.y, sg_a.z];
        for b in 0..a {
            let cb = 3 * b;
            let sg_b = &kin.spatial_grads[b];
            let sg_bx = [sg_b.x, sg_b.y, sg_b.z];
            for r in 0..3 {
                let row_off = (ra + r) * 24 + cb;
                for c in 0..3 {
                    k_e[row_off + c] += factor * (sg_ax[r] * sg_bx[c] - sg_bx[r] * sg_ax[c]);
                }
            }
        }
    }
}

fn solve_single_strain_step(
    ctx: &mut BucklingContext<'_>,
    q_start: &[f64],
    eps_next: f64,
    eps_prev: f64,
    stress_prev: f64,
    initial_e_tan: f64,
    config: &PbcBucklingConfig,
) -> OpResult<(Vec<f64>, BucklingStepReport)> {
    let n_c = ctx.num_condensed_dofs();
    let n_red = ctx.dof_map.num_reduced_dofs;
    let mut q = q_start.to_vec();
    let deps = (eps_next - eps_prev).max(1e-12);
    let baseline_scale = ctx.v_rve * initial_e_tan * deps;
    let mut ref_scale = baseline_scale;

    for iter in 0..=config.max_iterations {
        let eval = ctx.evaluate(&q, eps_next, true)?;
        let r_norm = norm2(&eval.r_c);
        if iter == 0 {
            ref_scale = ref_scale.max(r_norm);
        }
        let rel_res = if ref_scale > 0.0 {
            r_norm / ref_scale
        } else {
            0.0
        };

        let tangent = eval.tangent.as_ref().expect("tangent requested");
        let solver = ctx.factorize_tangent(tangent)?;
        let min_pivot = solver.min_pivot();
        let has_negative_pivot = solver.has_negative_pivot();

        let converged = r_norm <= config.absolute_tolerance
            || (ref_scale > 0.0 && rel_res <= config.relative_tolerance);
        if converged {
            let secant = (eval.macro_stress_mpa - stress_prev) / deps;
            let tangent_modulus_mpa = ctx.compute_tangent_modulus(tangent, &solver, secant)?;
            let lateral_strains = if ctx.num_macro_dofs() >= 2 {
                [q[n_red], q[n_red + 1]]
            } else {
                let _ = ctx.t_axes;
                [0.0, 0.0]
            };
            let report = BucklingStepReport {
                applied_strain: eps_next,
                macro_stress_mpa: eval.macro_stress_mpa,
                tangent_modulus_mpa,
                lateral_strains,
                iterations: iter,
                residual_norm: r_norm,
                relative_residual: rel_res,
                min_jacobian: eval.min_jacobian,
                min_tangent_pivot: min_pivot,
                has_negative_pivot,
                buckled: false,
            };
            return Ok((q, report));
        }

        if iter == config.max_iterations {
            return Err(OpError::solver_did_not_converge(
                "pbc_buckling",
                iter,
                r_norm,
                format!(
                    "exceeded max_iterations={} at strain={eps_next:.4} (rel_res={rel_res:.3e})",
                    config.max_iterations
                ),
            ));
        }

        let neg_r_r: Vec<f64> = eval.r_c[..n_red].iter().map(|&v| -v).collect();
        let neg_r_m: Vec<f64> = eval.r_c[n_red..].iter().map(|&v| -v).collect();
        let (dq_r, dq_m) = solver.solve(&neg_r_r, &neg_r_m)?;
        let mut dq = dq_r;
        dq.extend_from_slice(&dq_m);
        let slope_pi = dot(&eval.r_c, &dq);
        let can_use_energy_armijo = !has_negative_pivot && slope_pi < 0.0;

        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut last_inverted: Option<OpError> = None;
        let mut had_valid_trial = false;

        for _ls in 0..=config.max_line_search_steps {
            let mut q_trial = q.clone();
            for i in 0..n_c {
                q_trial[i] += alpha * dq[i];
            }

            match ctx.evaluate(&q_trial, eps_next, false) {
                Ok(trial_eval) => {
                    had_valid_trial = true;
                    let trial_r_norm = norm2(&trial_eval.r_c);
                    let trial_rel = if ref_scale > 0.0 {
                        trial_r_norm / ref_scale
                    } else {
                        0.0
                    };

                    let is_converged_trial = trial_r_norm <= config.absolute_tolerance
                        || (ref_scale > 0.0 && trial_rel <= config.relative_tolerance);
                    let residual_decreased =
                        trial_r_norm <= (1.0 - config.armijo_c1 * alpha) * r_norm;

                    let energy_decreased = if can_use_energy_armijo {
                        let e0 = eval.potential_energy;
                        let e1 = trial_eval.potential_energy;
                        let roundoff = 1e-12 * e0.abs().max(1.0);
                        e1 <= e0 + config.armijo_c1 * alpha * slope_pi
                            || (e1 <= e0 + roundoff && trial_r_norm < r_norm)
                    } else {
                        false
                    };

                    if is_converged_trial || energy_decreased || residual_decreased {
                        q = q_trial;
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
                "pbc_buckling",
                iter + 1,
                r_norm,
                format!(
                    "backtracking line search stalled after {} trials at strain={eps_next:.4}",
                    config.max_line_search_steps
                ),
            ));
        }
    }

    unreachable!("loop always returns on convergence or max_iterations")
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
fn norm2(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn map_creation_error(name: &str, err: CreationError) -> OpError {
    OpError::invalid_parameter(name, format!("sparse matrix construction failed: {err:?}"))
}

/// Deterministic 64-bit SplitMix PRNG (`u64`-seeded, zero OS entropy).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a deterministic float in `[-1.0, 1.0)`.
    fn next_signed_unit(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * u - 1.0
    }
}

#[cfg(test)]
mod tests {
    use op_fem_core::assemble_neo_hookean_per_element;
    use op_lattice::{TopologyKind, UnitCellSpec};

    use super::*;
    use crate::voxel_rve::VoxelGridSpec;

    #[test]
    fn buckling_fast_assembly_matches_op_fem_core() {
        let tpu = NeoHookeanMaterial::new(12.0, 0.48).unwrap();
        let cell = UnitCellSpec::new(TopologyKind::OffsetDiamond, 12.0, 0.25).unwrap();
        let rve = PeriodicVoxelMesh::from_unit_cell(&cell, [10, 10, 10]).unwrap();
        let dof_map = PbcDofMap::from_rve(&rve).unwrap();
        let mats = vec![tpu; rve.mesh.num_elements()];
        let config = PbcBucklingConfig::default();
        let mut ctx = BucklingContext::new(&rve, &rve.mesh, &mats, &dof_map, &config).unwrap();

        let mut rng = SplitMix64::new(0x1234_5678);
        let q: Vec<f64> = (0..ctx.num_condensed_dofs())
            .map(|_| 1e-4 * rng.next_signed_unit())
            .collect();
        let u_full = ctx.expand_full_displacement(&q, 0.05).unwrap();

        let eval = ctx.evaluate(&q, 0.05, true).unwrap();
        let asm = assemble_neo_hookean_per_element(
            &rve.mesh,
            &mats,
            ElementFormulation::FBarSri,
            &u_full,
        )
        .unwrap();
        assert!((eval.potential_energy - asm.strain_energy).abs() < 1e-11);
        assert!((eval.min_jacobian - asm.min_jacobian).abs() < 1e-12);

        let r_ref = dof_map.condense_vector(&asm.internal_forces).unwrap();
        for i in 0..dof_map.num_reduced_dofs {
            assert!((eval.r_c[i] - r_ref[i]).abs() < 1e-11);
        }
        let tangent = eval.tangent.as_ref().unwrap();
        let k_ref = dof_map.condense_matrix(&asm.tangent).unwrap();
        // Verify k_rr (lower triangle) matches lower triangle of k_ref entry-for-entry.
        let mut x = vec![0.0_f64; dof_map.num_reduced_dofs];
        for i in 0..x.len() {
            x[i] = rng.next_signed_unit();
        }
        let y_fast = sym_lower_matvec(&tangent.k_rr, &x);
        let x_col = faer::Col::from_fn(x.len(), |i| x[i]);
        let y_ref_col = &k_ref * &x_col;
        let mut max_diff = 0.0_f64;
        for i in 0..x.len() {
            max_diff = max_diff.max((y_fast[i] - y_ref_col[i]).abs());
        }
        assert!(max_diff < 1e-10, "k_rr matvec diff = {max_diff:.3e}");

        let solver = ctx.factorize_tangent(tangent).unwrap();
        let solver_ref = op_fem_core::SparseLdlt::factorize(&k_ref).unwrap();
        assert_eq!(solver.ldlt_rr.has_neg_pivot, solver_ref.has_negative_pivot());
    }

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

    #[test]
    fn buckling_solid_cube_matches_analytical_neohookean_compression() {
        let mat = NeoHookeanMaterial::new(26.0, 0.45).unwrap();
        let grid = VoxelGridSpec::new([4, 4, 4], [4.0, 4.0, 4.0]).unwrap();
        let rve = PeriodicVoxelMesh::solid_cube(grid).unwrap();

        // 1. Uniaxial Stress mode: matches analytical free-lateral Neo-Hookean compression.
        let config_stress = PbcBucklingConfig {
            max_strain: 0.20,
            num_steps: 4,
            compression_mode: PbcCompressionMode::UniaxialStress,
            imperfection_amplitude_ratio: 0.0,
            seed: 0xB0C4_0001,
            ..PbcBucklingConfig::default()
        };
        let res = solve_pbc_buckling(&rve, &mat, &config_stress).unwrap();
        assert_eq!(res.buckling_onset_strain, None);
        assert_eq!(res.criterion, BucklingCriterion::None);
        assert!((res.max_reached_strain - 0.20).abs() < 1e-12);
        assert!(
            (res.initial_tangent_modulus_mpa - mat.youngs_modulus_mpa).abs()
                / mat.youngs_modulus_mpa
                < 1e-3,
            "initial E_tan={:.6} vs E={:.6}",
            res.initial_tangent_modulus_mpa,
            mat.youngs_modulus_mpa
        );

        let lambda_3 = 0.80_f64;
        let mu = mat.lame_mu();
        let lambda = mat.lame_lambda();
        let mut x = lambda_3.powf(-2.0 * mat.poissons_ratio);
        for _ in 0..40 {
            let f = mu * (x - 1.0) + lambda * (x * lambda_3).ln();
            let df = mu + lambda / x;
            x = (x - f / df).max(1e-8);
        }
        let expected_comp_pk1 =
            -(mu * (lambda_3 - 1.0 / lambda_3) + lambda * (x * lambda_3).ln() / lambda_3);
        let expected_lat = x.sqrt() - 1.0;

        let last = res.step_reports.last().unwrap();
        assert!(!last.has_negative_pivot);
        assert!(last.min_tangent_pivot > 0.0);
        let stress_err = (last.macro_stress_mpa - expected_comp_pk1).abs() / expected_comp_pk1;
        assert!(
            stress_err < 1e-3,
            "compressive PK1 stress={:.6} vs analytical={expected_comp_pk1:.6} (err={stress_err:.3e})",
            last.macro_stress_mpa
        );
        for &lat in &last.lateral_strains {
            assert!(
                (lat - expected_lat).abs() < 1e-3,
                "lateral strain={lat:.6} vs analytical={expected_lat:.6}"
            );
        }

        // 2. Uniaxial Strain mode: matches analytical confined Neo-Hookean PK1 stress (J = lambda_3).
        let config_strain = PbcBucklingConfig {
            max_strain: 0.20,
            num_steps: 4,
            compression_mode: PbcCompressionMode::UniaxialStrain,
            imperfection_amplitude_ratio: 0.0,
            seed: 0xB0C4_0002,
            ..PbcBucklingConfig::default()
        };
        let res_strain = solve_pbc_buckling(&rve, &mat, &config_strain).unwrap();
        assert_eq!(res_strain.buckling_onset_strain, None);
        let expected_confined_mod = lambda + 2.0 * mu;
        assert!(
            (res_strain.initial_tangent_modulus_mpa - expected_confined_mod).abs()
                / expected_confined_mod
                < 1e-3
        );
        let expected_confined_pk1 = -(mu * (lambda_3 - 1.0 / lambda_3) + lambda * lambda_3.ln() / lambda_3);
        let last_s = res_strain.step_reports.last().unwrap();
        let err_s = (last_s.macro_stress_mpa - expected_confined_pk1).abs() / expected_confined_pk1;
        assert!(err_s < 1e-3, "confined PK1 err={err_s:.3e}");
    }

    #[test]
    fn buckling_offset_diamond_monotonic_with_relative_density() {
        let tpu_85a = NeoHookeanMaterial::new(12.0, 0.45).unwrap();
        let densities = [0.20, 0.30, 0.45];
        let mut onset_strains = Vec::with_capacity(densities.len());

        for &rho in &densities {
            let cell = UnitCellSpec::new(TopologyKind::OffsetDiamond, 12.0, rho).unwrap();
            let rve = PeriodicVoxelMesh::from_unit_cell(&cell, [12, 12, 12]).unwrap();
            assert_eq!(rve.percolates, [true, true, true]);

            let config = PbcBucklingConfig {
                max_strain: 0.35,
                num_steps: 14,
                compression_mode: PbcCompressionMode::UniaxialStrain,
                seed: 0x0F5E_D1A0_0001,
                ..PbcBucklingConfig::default()
            };
            let res = solve_pbc_buckling(&rve, &tpu_85a, &config).unwrap();
            let onset = res.buckling_onset_strain.unwrap_or_else(|| {
                panic!("expected OffsetDiamond at rho={rho:.2} to buckle within 35% strain")
            });
            assert!(onset > 0.0 && onset <= 0.35);
            assert_eq!(res.effective_buckling_strain(), onset);
            assert!(res.peak_stress_mpa > 0.0);
            onset_strains.push(onset);
        }

        assert!(
            onset_strains[0] < onset_strains[1] && onset_strains[1] < onset_strains[2],
            "expected strictly increasing buckling_onset_strain across [0.20, 0.30, 0.45], got {onset_strains:?}"
        );

        // Verify exact bit-for-bit determinism with the same seed.
        let cell_20 = UnitCellSpec::new(TopologyKind::OffsetDiamond, 12.0, 0.20).unwrap();
        let rve_20 = PeriodicVoxelMesh::from_unit_cell(&cell_20, [12, 12, 12]).unwrap();
        let res_repeat = solve_pbc_buckling(
            &rve_20,
            &tpu_85a,
            &PbcBucklingConfig {
                max_strain: 0.35,
                num_steps: 14,
                compression_mode: PbcCompressionMode::UniaxialStrain,
                seed: 0x0F5E_D1A0_0001,
                ..PbcBucklingConfig::default()
            },
        )
        .unwrap();
        assert_eq!(res_repeat.buckling_onset_strain, Some(onset_strains[0]));
    }

    #[test]
    fn buckling_per_element_and_full_integration_paths() {
        let grid = VoxelGridSpec::new([3, 3, 3], [3.0, 3.0, 3.0]).unwrap();
        let rve = PeriodicVoxelMesh::solid_cube(grid).unwrap();
        let n_elems = rve.mesh.num_elements();
        let mats: Vec<NeoHookeanMaterial> = (0..n_elems)
            .map(|i| NeoHookeanMaterial::new(10.0 + 0.1 * (i as f64), 0.40).unwrap())
            .collect();
        let config = PbcBucklingConfig {
            max_strain: 0.10,
            num_steps: 2,
            formulation: ElementFormulation::StandardFullIntegration,
            compression_mode: PbcCompressionMode::UniaxialStress,
            imperfection_amplitude_ratio: 0.0,
            ..PbcBucklingConfig::default()
        };
        let res = solve_pbc_buckling_per_element(&rve, &mats, &config).unwrap();
        assert_eq!(res.buckling_onset_strain, None);
        assert!((res.effective_buckling_strain() - 0.10).abs() < 1e-12);
        assert_eq!(res.step_reports.len(), 2);

        // Wrong per-element material slice length must return InvalidParameter.
        let bad = solve_pbc_buckling_per_element(&rve, &mats[..1], &config);
        assert!(matches!(bad, Err(OpError::InvalidParameter { .. })));
    }

    #[test]
    fn buckling_rejects_invalid_config_and_non_percolating_rve() {
        let grid = VoxelGridSpec::new([6, 6, 6], [6.0, 6.0, 6.0]).unwrap();
        let rve = PeriodicVoxelMesh::solid_cube(grid).unwrap();
        let mat = NeoHookeanMaterial::new(12.0, 0.45).unwrap();

        let bad_strain = PbcBucklingConfig {
            max_strain: 1.05,
            ..PbcBucklingConfig::default()
        };
        assert!(matches!(
            solve_pbc_buckling(&rve, &mat, &bad_strain),
            Err(OpError::InvalidParameter { .. })
        ));

        let bad_axis = PbcBucklingConfig {
            axis: 3,
            ..PbcBucklingConfig::default()
        };
        assert!(matches!(
            solve_pbc_buckling(&rve, &mat, &bad_axis),
            Err(OpError::InvalidParameter { .. })
        ));

        let mut slab = vec![false; 6 * 6 * 6];
        for y in 0..6 {
            for x in 0..6 {
                slab[(2 * 6 + y) * 6 + x] = true;
            }
        }
        let slab_rve = PeriodicVoxelMesh::from_voxel_mask(grid, &slab).unwrap();
        let res = solve_pbc_buckling(&slab_rve, &mat, &PbcBucklingConfig::default());
        assert!(matches!(res, Err(OpError::SolverDidNotConverge { .. })));
    }
}
