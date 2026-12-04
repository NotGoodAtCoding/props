//! Sparse symmetric linear solvers (`faer` sparse Cholesky LLT and LDLT) and
//! Dirichlet boundary-condition condensation.

use std::collections::BTreeMap;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::ldlt::factor::LdltRegularization;
use faer::linalg::solvers::Solve;
use faer::reborrow::Reborrow;
use faer::sparse::linalg::cholesky::supernodal::SupernodalLdltRef;
use faer::sparse::linalg::cholesky::{
    factorize_symbolic_cholesky, LdltRef, SymbolicCholesky, SymbolicCholeskyRaw,
};
use faer::sparse::{CreationError, SparseColMat, Triplet};
use faer::{Col, Conj, Par, Side};
use op_core::{OpError, OpResult};
use serde::{Deserialize, Serialize};

/// Prescribed Dirichlet displacement boundary condition on a single DOF.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DirichletBc {
    /// Target mesh node index.
    pub node: usize,
    /// Cartesian component (`0 = x`, `1 = y`, `2 = z`).
    pub component: usize,
    /// Prescribed displacement value in `mm`.
    pub value: f64,
}

impl DirichletBc {
    /// Creates and validates a single-component Dirichlet boundary condition.
    pub fn new(node: usize, component: usize, value: f64) -> OpResult<Self> {
        if component >= 3 {
            return Err(OpError::invalid_parameter(
                "component",
                format!("Dirichlet component must be 0, 1, or 2 (got {component})"),
            ));
        }
        if !value.is_finite() {
            return Err(OpError::invalid_parameter(
                "value",
                "Dirichlet boundary value must be finite",
            ));
        }
        Ok(Self {
            node,
            component,
            value,
        })
    }

    /// Returns zero-displacement Dirichlet BCs clamping all 3 components of `node`.
    pub fn fixed_node(node: usize) -> [Self; 3] {
        [
            Self {
                node,
                component: 0,
                value: 0.0,
            },
            Self {
                node,
                component: 1,
                value: 0.0,
            },
            Self {
                node,
                component: 2,
                value: 0.0,
            },
        ]
    }

    /// Global DOF index `3 * node + component`.
    #[inline]
    pub const fn dof(&self) -> usize {
        3 * self.node + self.component
    }
}

/// Result of solving a linear system `K u = f` subject to Dirichlet BCs.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseSolveOutput {
    /// Full global displacement vector `u` (`mm`).
    pub displacements: Vec<f64>,
    /// Global reaction vector `r = K * u - f` (`N`).
    pub reactions: Vec<f64>,
    /// Euclidean residual norm `||K_FF u_F - rhs_F||_2` on free DOFs.
    pub residual_norm: f64,
    /// Relative residual `||K_FF u_F - rhs_F||_2 / max(||rhs_F||_2, 1.0)`.
    pub relative_residual: f64,
}

/// Condensed free-DOF linear system `K_FF u_F = rhs_F` obtained by eliminating Dirichlet DOFs.
pub struct CondensedSystem {
    /// Total number of global DOFs.
    pub total_dofs: usize,
    /// Mapping from free-DOF index `0..n_free` to global DOF index.
    pub free_to_global: Vec<usize>,
    /// Mapping from global DOF index to `Some(free_idx)` or `None` if constrained.
    pub global_to_free: Vec<Option<usize>>,
    /// Global prescribed values indexed by global DOF (`0.0` for free DOFs).
    pub prescribed_values: Vec<f64>,
    /// Condensed symmetric positive-definite free stiffness matrix `K_FF`.
    pub k_ff: SparseColMat<usize, f64>,
    /// Condensed right-hand side `rhs_F = f_F - K_FD u_D`.
    pub rhs_f: Vec<f64>,
}

/// Validates and deduplicates Dirichlet BCs into a deterministic `BTreeMap<dof, value>`.
pub fn validate_and_collect_bcs(
    total_dofs: usize,
    bcs: &[DirichletBc],
) -> OpResult<BTreeMap<usize, f64>> {
    let mut map: BTreeMap<usize, f64> = BTreeMap::new();
    for bc in bcs {
        if bc.component >= 3 {
            return Err(OpError::invalid_parameter(
                "component",
                format!("Dirichlet component must be 0, 1, or 2 (got {})", bc.component),
            ));
        }
        if !bc.value.is_finite() {
            return Err(OpError::invalid_parameter(
                "value",
                "Dirichlet boundary value must be finite",
            ));
        }
        let dof = bc.dof();
        if dof >= total_dofs {
            return Err(OpError::invalid_parameter(
                "node",
                format!(
                    "Dirichlet DOF {dof} (node={}, comp={}) out of bounds (total_dofs={total_dofs})",
                    bc.node, bc.component
                ),
            ));
        }
        if let Some(&prev) = map.get(&dof) {
            if (prev - bc.value).abs() > 1e-12 {
                return Err(OpError::invalid_parameter(
                    "dirichlet_bcs",
                    format!(
                        "conflicting Dirichlet BCs on DOF {dof}: {prev} vs {}",
                        bc.value
                    ),
                ));
            }
        } else {
            map.insert(dof, bc.value);
        }
    }
    Ok(map)
}

/// Eliminates prescribed Dirichlet DOFs from `K u = f` via exact static condensation.
pub fn condense_dirichlet_system(
    k_global: &SparseColMat<usize, f64>,
    rhs_global: &[f64],
    bcs: &[DirichletBc],
) -> OpResult<CondensedSystem> {
    let total_dofs = k_global.nrows();
    if k_global.ncols() != total_dofs {
        return Err(OpError::invalid_parameter(
            "k_global",
            "global stiffness matrix must be square",
        ));
    }
    if rhs_global.len() != total_dofs {
        return Err(OpError::invalid_parameter(
            "rhs_global",
            format!(
                "RHS length {} does not match matrix dimension {total_dofs}",
                rhs_global.len()
            ),
        ));
    }
    if rhs_global.iter().any(|v| !v.is_finite()) {
        return Err(OpError::invalid_parameter(
            "rhs_global",
            "force vector contains non-finite entries",
        ));
    }

    let bc_map = validate_and_collect_bcs(total_dofs, bcs)?;

    let mut global_to_free = vec![None; total_dofs];
    let mut free_to_global = Vec::with_capacity(total_dofs.saturating_sub(bc_map.len()));
    let mut prescribed_values = vec![0.0; total_dofs];

    for dof in 0..total_dofs {
        if let Some(&val) = bc_map.get(&dof) {
            prescribed_values[dof] = val;
        } else {
            let free_idx = free_to_global.len();
            global_to_free[dof] = Some(free_idx);
            free_to_global.push(dof);
        }
    }

    let n_free = free_to_global.len();
    let mut rhs_f: Vec<f64> = free_to_global.iter().map(|&g| rhs_global[g]).collect();

    let sym = k_global.symbolic();
    let mut ff_triplets = Vec::new();
    for col in 0..total_dofs {
        let rows = sym.row_idx_of_col(col);
        let vals = k_global.val_of_col(col);
        if let Some(f_col) = global_to_free[col] {
            for (row, &val) in rows.zip(vals.iter()) {
                if let Some(f_row) = global_to_free[row] {
                    ff_triplets.push(Triplet::new(f_row, f_col, val));
                }
            }
        } else {
            let u_d = prescribed_values[col];
            if u_d != 0.0 {
                for (row, &val) in rows.zip(vals.iter()) {
                    if let Some(f_row) = global_to_free[row] {
                        rhs_f[f_row] -= val * u_d;
                    }
                }
            }
        }
    }

    let k_ff = SparseColMat::<usize, f64>::try_new_from_triplets(n_free, n_free, &ff_triplets)
        .map_err(|e| map_sparse_creation_error("k_ff", e))?;

    Ok(CondensedSystem {
        total_dofs,
        free_to_global,
        global_to_free,
        prescribed_values,
        k_ff,
        rhs_f,
    })
}

/// Solves a symmetric positive-definite sparse system `A x = rhs` via `faer` sparse Cholesky (`LL^T`).
pub fn solve_spd_cholesky(mat: &SparseColMat<usize, f64>, rhs: &[f64]) -> OpResult<Vec<f64>> {
    let n = mat.nrows();
    if mat.ncols() != n {
        return Err(OpError::invalid_parameter(
            "mat",
            "matrix must be square for Cholesky factorization",
        ));
    }
    if rhs.len() != n {
        return Err(OpError::invalid_parameter(
            "rhs",
            format!("RHS length {} does not match matrix dimension {n}", rhs.len()),
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    let llt = mat.sp_cholesky(Side::Lower).map_err(|err| {
        OpError::solver_did_not_converge(
            "faer_sp_cholesky",
            1,
            f64::NAN,
            format!("sparse Cholesky factorization failed: {err:?}"),
        )
    })?;

    let rhs_col = Col::from_fn(n, |i| rhs[i]);
    let sol_col = llt.solve(&rhs_col);
    let mut sol = Vec::with_capacity(n);
    for i in 0..n {
        let v = sol_col[i];
        if !v.is_finite() {
            return Err(OpError::solver_did_not_converge(
                "faer_sp_cholesky",
                1,
                f64::NAN,
                format!("non-finite solution entry at DOF {i}"),
            ));
        }
        sol.push(v);
    }
    Ok(sol)
}

/// Reusable `faer` sparse `L D L^T` factorization supporting indefinite detection and pivot queries.
pub struct SparseLdlt {
    symbolic: SymbolicCholesky<usize>,
    l_values: Vec<f64>,
    pivots: Vec<f64>,
    pattern_col_ptr: Vec<usize>,
    pattern_row_idx: Vec<usize>,
    factor_mem: MemBuffer,
    solve_mem: MemBuffer,
}

impl SparseLdlt {
    /// Factorizes symmetric matrix `mat` (reading lower triangle) via `faer` sparse `LDL^T`.
    pub fn factorize(mat: &SparseColMat<usize, f64>) -> OpResult<Self> {
        let n = mat.nrows();
        if mat.ncols() != n {
            return Err(OpError::invalid_parameter(
                "mat",
                "matrix must be square for LDLT factorization",
            ));
        }
        let mat_sym = mat.symbolic();
        let symbolic = factorize_symbolic_cholesky(
            mat_sym,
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
        })?;

        let (pattern_col_ptr, pattern_row_idx) = if mat_sym.col_nnz().is_none() {
            (mat_sym.col_ptr().to_vec(), mat_sym.row_idx().to_vec())
        } else {
            (Vec::new(), Vec::new())
        };

        let mut l_values = vec![0.0_f64; symbolic.len_val()];
        let factor_req = symbolic.factorize_numeric_ldlt_scratch::<f64>(Par::Seq, Default::default());
        let mut factor_mem = MemBuffer::try_new(factor_req).map_err(|_| {
            OpError::solver_did_not_converge(
                "faer_sparse_ldlt",
                1,
                f64::NAN,
                "failed to allocate LDLT factorization scratch buffer",
            )
        })?;
        let solve_req = symbolic.solve_in_place_scratch::<f64>(1, Par::Seq);
        let solve_mem = MemBuffer::try_new(solve_req).map_err(|_| {
            OpError::solver_did_not_converge(
                "faer_sparse_ldlt",
                1,
                f64::NAN,
                "failed to allocate LDLT solve scratch buffer",
            )
        })?;

        symbolic
            .factorize_numeric_ldlt(
                &mut l_values,
                mat.rb(),
                Side::Lower,
                LdltRegularization::default(),
                Par::Seq,
                MemStack::new(&mut factor_mem),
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

        let mut pivots = Vec::with_capacity(n);
        extract_ldlt_pivots_into(&symbolic, &l_values, &mut pivots);
        Ok(Self {
            symbolic,
            l_values,
            pivots,
            pattern_col_ptr,
            pattern_row_idx,
            factor_mem,
            solve_mem,
        })
    }

    /// Re-factorizes symmetric matrix `mat` in place, reusing the cached symbolic Cholesky
    /// structure and scratch buffers whenever the CSC sparsity pattern matches.
    pub fn refactorize(&mut self, mat: &SparseColMat<usize, f64>) -> OpResult<()> {
        let n = mat.nrows();
        if mat.ncols() != n {
            return Err(OpError::invalid_parameter(
                "mat",
                "matrix must be square for LDLT factorization",
            ));
        }
        let mat_sym = mat.symbolic();
        let same_pattern = !self.pattern_col_ptr.is_empty()
            && mat_sym.col_nnz().is_none()
            && mat_sym.nrows() == self.symbolic.nrows()
            && mat_sym.col_ptr() == self.pattern_col_ptr.as_slice()
            && mat_sym.row_idx() == self.pattern_row_idx.as_slice();

        if !same_pattern {
            *self = Self::factorize(mat)?;
            return Ok(());
        }

        self.symbolic
            .factorize_numeric_ldlt(
                &mut self.l_values,
                mat.rb(),
                Side::Lower,
                LdltRegularization::default(),
                Par::Seq,
                MemStack::new(&mut self.factor_mem),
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

        extract_ldlt_pivots_into(&self.symbolic, &self.l_values, &mut self.pivots);
        Ok(())
    }

    /// Returns `true` if any diagonal pivot in `D` is `<= 0.0` (bifurcation / instability).
    pub fn has_negative_pivot(&self) -> bool {
        self.pivots.iter().any(|&d| !d.is_finite() || d <= 0.0)
    }

    /// Returns the minimum diagonal pivot `min_i D_ii` (`+INFINITY` if `n == 0`).
    pub fn min_pivot(&self) -> f64 {
        self.pivots.iter().copied().fold(f64::INFINITY, f64::min)
    }

    fn solve_in_scratch(
        symbolic: &SymbolicCholesky<usize>,
        l_values: &[f64],
        rhs: &[f64],
        mem: &mut MemBuffer,
    ) -> OpResult<Vec<f64>> {
        let n = symbolic.nrows();
        if rhs.len() != n {
            return Err(OpError::invalid_parameter(
                "rhs",
                format!("RHS length {} does not match matrix dimension {n}", rhs.len()),
            ));
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut x = rhs.to_vec();
        let x_mat = faer::MatMut::from_column_major_slice_mut(&mut x, n, 1);
        let ldlt = LdltRef::new(symbolic, l_values);
        ldlt.solve_in_place_with_conj(Conj::No, x_mat, Par::Seq, MemStack::new(mem));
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

    /// Solves `A x = rhs` using the cached `LDL^T` factors.
    pub fn solve(&self, rhs: &[f64]) -> OpResult<Vec<f64>> {
        let n = self.symbolic.nrows();
        if rhs.len() != n {
            return Err(OpError::invalid_parameter(
                "rhs",
                format!("RHS length {} does not match matrix dimension {n}", rhs.len()),
            ));
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        let scratch_req = self.symbolic.solve_in_place_scratch::<f64>(1, Par::Seq);
        let mut mem = MemBuffer::try_new(scratch_req).map_err(|_| {
            OpError::solver_did_not_converge(
                "faer_sparse_ldlt",
                1,
                f64::NAN,
                "failed to allocate LDLT solve scratch buffer",
            )
        })?;
        Self::solve_in_scratch(&self.symbolic, &self.l_values, rhs, &mut mem)
    }

    /// Solves `A x = rhs` reusing the internal scratch buffer without per-solve heap allocation.
    pub fn solve_with_scratch(&mut self, rhs: &[f64]) -> OpResult<Vec<f64>> {
        Self::solve_in_scratch(&self.symbolic, &self.l_values, rhs, &mut self.solve_mem)
    }
}

fn extract_ldlt_pivots_into(
    symbolic: &SymbolicCholesky<usize>,
    l_values: &[f64],
    pivots: &mut Vec<f64>,
) {
    let n = symbolic.nrows();
    pivots.clear();
    pivots.reserve(n);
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
}

/// Solves `K u = f` subject to Dirichlet BCs using `faer` sparse Cholesky (`LL^T`) and checks residual.
pub fn solve_linear_system_with_bcs(
    k_global: &SparseColMat<usize, f64>,
    rhs_global: &[f64],
    bcs: &[DirichletBc],
) -> OpResult<SparseSolveOutput> {
    let condensed = condense_dirichlet_system(k_global, rhs_global, bcs)?;
    let n_free = condensed.free_to_global.len();

    let u_free = if n_free == 0 {
        Vec::new()
    } else {
        solve_spd_cholesky(&condensed.k_ff, &condensed.rhs_f)?
    };

    // Check free-system residual ||K_FF u_F - rhs_F||_2.
    let (residual_norm, relative_residual) = if n_free == 0 {
        (0.0, 0.0)
    } else {
        let u_col = Col::from_fn(n_free, |i| u_free[i]);
        let ku = &condensed.k_ff * &u_col;
        let mut r2 = 0.0;
        let mut b2 = 0.0;
        for i in 0..n_free {
            let diff = ku[i] - condensed.rhs_f[i];
            r2 += diff * diff;
            b2 += condensed.rhs_f[i] * condensed.rhs_f[i];
        }
        let r_norm = r2.sqrt();
        let rel = r_norm / b2.sqrt().max(1.0);
        if !r_norm.is_finite() || rel > 1e-7 {
            return Err(OpError::solver_did_not_converge(
                "faer_sp_cholesky",
                1,
                r_norm,
                format!("linear residual too large (relative={rel:.3e})"),
            ));
        }
        (r_norm, rel)
    };

    let mut displacements = condensed.prescribed_values;
    for (f_idx, &g_dof) in condensed.free_to_global.iter().enumerate() {
        displacements[g_dof] = u_free[f_idx];
    }

    let u_full = Col::from_fn(condensed.total_dofs, |i| displacements[i]);
    let ku_full = k_global * &u_full;
    let mut reactions = Vec::with_capacity(condensed.total_dofs);
    for i in 0..condensed.total_dofs {
        reactions.push(ku_full[i] - rhs_global[i]);
    }

    Ok(SparseSolveOutput {
        displacements,
        reactions,
        residual_norm,
        relative_residual,
    })
}

/// Maps a `faer` sparse matrix construction error to a structured [`OpError`].
pub fn map_sparse_creation_error(name: &str, err: CreationError) -> OpError {
    OpError::invalid_parameter(name, format!("sparse matrix construction failed: {err:?}"))
}

/// Computes `y = A x` where `mat` stores only the lower triangle (`Side::Lower`) of a symmetric matrix.
pub fn sym_lower_matvec(mat: &SparseColMat<usize, f64>, x: &[f64]) -> Vec<f64> {
    let n = mat.nrows();
    let mut y = vec![0.0_f64; n];
    let sym = mat.symbolic();
    let vals = mat.val();
    for (j, &xj) in x.iter().enumerate() {
        let rows = sym.row_idx_of_col_raw(j);
        let col_vals = &vals[sym.col_range(j)];
        for (&i, &a_ij) in rows.iter().zip(col_vals.iter()) {
            if i == j {
                y[i] += a_ij * xj;
            } else if i > j {
                y[i] += a_ij * xj;
                y[j] += a_ij * x[i];
            }
        }
    }
    y
}
