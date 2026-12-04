//! Shared contracts, physical units, typed errors, spatial fields, and mesh bridges for the O&P CAD/CAM suite.

pub mod annotations;
pub mod error;
pub mod field;
pub mod interface;
pub mod mesh;
pub mod stl;
pub mod units;

pub use annotations::{
    ClinicalAnnotation, ClinicalId, DensityOverrideTerm, FitHistoryEntry, ResolutionStatus,
    SymptomType,
};
pub use error::{OpError, OpResult};
pub use field::{
    band_interval, box_center_and_half_diag, eval_lipschitz_interval, lipschitz_interval,
    point3_serde, validate_aabb, CapsuleSdf, ConstantField, IntervalField, LandmarkRbfField,
    LandmarkRbfTerm, LipschitzIntervalField, RbfKernel, ScalarField, WeightedSumField,
};
pub use interface::{KeywaySpec, LinerSocketInterface, RetentionBrimSpec};
pub use mesh::{undirected_edge_key, EdgeTopology, SliceSummary, Tri, TriMesh};
pub use stl::{read_stl_bytes, try_write_binary_stl_bytes, write_binary_stl_bytes};
pub use units::{
    math3d, DeterministicRng, Megapascals, Millimeters, Newtons, Vec2, Vec3, COORDINATE_FRAME,
    PROXIMAL_AXIS, UNIT_FORCE, UNIT_LENGTH, UNIT_STRESS,
};
