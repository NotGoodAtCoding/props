//! Feature-gated (`sdf`) BVH-accelerated signed distance fields, 1-Lipschitz interval bounds,
//! pre-sampled trilinear mipmap grids, and coupled liner/socket SDF synthesis.

mod coupled;
mod grid;
mod mesh_sdf;

pub use coupled::{
    build_coupled_liner_socket_sdfs, measure_sdf_circumferences, measure_sdf_slice_z, CoupledSdfs,
};
pub use grid::SdfGrid;
pub(crate) use mesh_sdf::BvhSurfaceQuery;
pub use mesh_sdf::{MeshSdf, OffsetSdf};
