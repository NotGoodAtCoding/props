//! Typed, actionable error definitions for all O&P geometry, SDF, DFM, FEM, and I/O boundaries.

use thiserror::Error;

/// Convenience result alias returning [`OpError`].
pub type OpResult<T> = Result<T, OpError>;

/// Unified error type across the O&P CAD/CAM and biomechanical simulation workspace.
///
/// Every geometry, SDF, meshing, DFM, I/O, and solver boundary returns `Result<T, OpError>`
/// instead of silently clamping invalid geometry or swallowing solver divergence.
#[derive(Debug, Error)]
pub enum OpError {
    /// Invalid or non-finite numeric input or parameter outside physical/clinical bounds.
    #[error("invalid parameter `{name}`: {reason}")]
    InvalidParameter { name: String, reason: String },

    /// Geometry is empty, malformed, out-of-bounds, or contains non-finite coordinates.
    #[error("invalid geometry: {0}")]
    InvalidGeometry(String),

    /// Mesh fails manifoldness, watertightness, or winding consistency checks.
    #[error("non-manifold or non-watertight mesh: {0}")]
    NonManifoldMesh(String),

    /// Boolean or CSG operation failed or produced invalid topology.
    #[error("boolean operation failed: {0}")]
    BooleanFailed(String),

    /// Signed distance field construction, interval evaluation, or query error.
    #[error("SDF error: {0}")]
    SdfError(String),

    /// Design-for-manufacturing violation (FFF overhang, minimum strut/wall thickness, ISO 10328 distal wall).
    #[error("DFM violation ({rule}): {detail}")]
    DfmViolation { rule: String, detail: String },

    /// Washable liner drainage connectivity or trapped-cavity failure.
    #[error("drainage/washability violation: {0}")]
    DrainageViolation(String),

    /// Washable liner trapped blind-pocket void failure detected by 3D connectivity analysis.
    #[error(
        "trapped void detected ({trapped_voxels} voxels across {component_count} blind pocket(s) at {voxel_size_mm:.3} mm): {detail}"
    )]
    TrappedVoidDetected {
        trapped_voxels: usize,
        component_count: usize,
        voxel_size_mm: f64,
        detail: String,
    },

    /// Finite-element or optimization element has non-positive Jacobian (`det(J) <= 0`).
    #[error("inverted element {element_id}: Jacobian determinant {jacobian:.6e} <= 0")]
    InvertedElement { element_id: usize, jacobian: f64 },

    /// Linear or nonlinear solver failed to converge within tolerance or iteration budget.
    #[error(
        "solver `{solver}` did not converge after {iterations} iterations (residual={residual:.6e}): {reason}"
    )]
    SolverDidNotConverge {
        solver: String,
        iterations: usize,
        residual: f64,
        reason: String,
    },

    /// Recipe or project schema validation error.
    #[error("invalid recipe/schema: {0}")]
    InvalidRecipe(String),

    /// Mesh, 3MF, or JSON/RON serialization/deserialization error.
    #[error("serialization error: {0}")]
    Serialization(String),

    /// Filesystem or byte-stream I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl OpError {
    /// Constructs an [`OpError::InvalidParameter`] error.
    pub fn invalid_parameter(name: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::InvalidParameter {
            name: name.into(),
            reason: reason.into(),
        }
    }

    /// Constructs an [`OpError::DfmViolation`] error.
    pub fn dfm_violation(rule: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::DfmViolation {
            rule: rule.into(),
            detail: detail.into(),
        }
    }

    /// Constructs an [`OpError::TrappedVoidDetected`] error.
    pub fn trapped_void_detected(
        trapped_voxels: usize,
        component_count: usize,
        voxel_size_mm: f64,
        detail: impl Into<String>,
    ) -> Self {
        Self::TrappedVoidDetected {
            trapped_voxels,
            component_count,
            voxel_size_mm,
            detail: detail.into(),
        }
    }

    /// Constructs an [`OpError::SolverDidNotConverge`] error.
    pub fn solver_did_not_converge(
        solver: impl Into<String>,
        iterations: usize,
        residual: f64,
        reason: impl Into<String>,
    ) -> Self {
        Self::SolverDidNotConverge {
            solver: solver.into(),
            iterations,
            residual,
            reason: reason.into(),
        }
    }
}

impl From<serde_json::Error> for OpError {
    fn from(err: serde_json::Error) -> Self {
        Self::Serialization(err.to_string())
    }
}
