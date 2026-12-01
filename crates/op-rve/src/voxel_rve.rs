//! Periodic voxel-grid Q1 hexahedral RVE mesher with exact opposite-face node correspondence.
//!
//! Unit-cell SDFs from [`op_lattice`] are sampled on a regular `(nx, ny, nz)` voxel grid over
//! `[0, Lx] x [0, Ly] x [0, Lz]` (`mm`, right-handed Z-up), pruned deterministically to the
//! largest face-periodic connected solid component, and converted into a validated [`FemMesh`]
//! of `Hex8` elements with exact master-slave periodic node pairing.

use std::collections::VecDeque;

use nalgebra::Point3;
use op_core::{OpError, OpResult};
use op_fem_core::{FemElement, FemMesh};
use op_lattice::{build_unit_cell_tree, eval_tree_points, UnitCellSpec};
use serde::{Deserialize, Serialize};

/// Specification for a periodic voxel RVE grid over `[0, Lx] x [0, Ly] x [0, Lz]` (`mm`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VoxelGridSpec {
    /// Number of voxel subdivisions along `[X, Y, Z]`.
    pub grid_dims: [usize; 3],
    /// Physical periodic unit-cell dimensions `[Lx, Ly, Lz]` in millimeters (`mm`).
    pub cell_dims_mm: [f64; 3],
}

impl VoxelGridSpec {
    /// Creates and validates a [`VoxelGridSpec`].
    pub fn new(grid_dims: [usize; 3], cell_dims_mm: [f64; 3]) -> OpResult<Self> {
        for (axis, &n) in grid_dims.iter().enumerate() {
            if n < 2 {
                return Err(OpError::invalid_parameter(
                    "grid_dims",
                    format!("grid subdivision on axis {axis} must be >= 2 (got {n})"),
                ));
            }
        }
        for (axis, &len) in cell_dims_mm.iter().enumerate() {
            if !len.is_finite() || len <= 0.0 {
                return Err(OpError::invalid_parameter(
                    "cell_dims_mm",
                    format!("cell dimension on axis {axis} must be finite and > 0 mm (got {len})"),
                ));
            }
        }
        Ok(Self {
            grid_dims,
            cell_dims_mm,
        })
    }

    /// Creates a [`VoxelGridSpec`] matching an `op-lattice` [`UnitCellSpec`] with cubic grid count `grid_n^3`.
    pub fn from_unit_cell(spec: &UnitCellSpec, grid_n: usize) -> OpResult<Self> {
        Self::from_unit_cell_dims(spec, [grid_n, grid_n, grid_n])
    }

    /// Creates a [`VoxelGridSpec`] matching an `op-lattice` [`UnitCellSpec`] with custom `[nx, ny, nz]`.
    pub fn from_unit_cell_dims(spec: &UnitCellSpec, grid_dims: [usize; 3]) -> OpResult<Self> {
        spec.validate()?;
        Self::new(
            grid_dims,
            [spec.cell_size_mm, spec.cell_size_mm, spec.z_period_mm()],
        )
    }

    /// Total number of voxels `nx * ny * nz`.
    #[inline]
    pub fn total_voxels(&self) -> usize {
        self.grid_dims[0] * self.grid_dims[1] * self.grid_dims[2]
    }

    /// Total RVE bounding box volume `Lx * Ly * Lz` in `mm^3`.
    #[inline]
    pub fn total_volume_mm3(&self) -> f64 {
        self.cell_dims_mm[0] * self.cell_dims_mm[1] * self.cell_dims_mm[2]
    }

    /// Single voxel dimensions `[dx, dy, dz]` in `mm`.
    #[inline]
    pub fn voxel_dims_mm(&self) -> [f64; 3] {
        [
            self.cell_dims_mm[0] / self.grid_dims[0] as f64,
            self.cell_dims_mm[1] / self.grid_dims[1] as f64,
            self.cell_dims_mm[2] / self.grid_dims[2] as f64,
        ]
    }
}

/// Master-slave periodic node equivalence classes and 1-to-1 opposite-face node pairs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeriodicNodePair {
    /// For each mesh node `0..num_nodes`, its canonical periodic master node index.
    pub node_master: Vec<usize>,
    /// Integer periodic cell shift `[sx, sy, sz]` of each node relative to its master node.
    ///
    /// Physical displacement jump satisfies `u(node) - u(master) = E_macro * [sx * Lx, sy * Ly, sz * Lz]`.
    pub node_shift: Vec<[i32; 3]>,
    /// Sorted list of distinct canonical master node indices.
    pub master_nodes: Vec<usize>,
    /// Maps global mesh node index to `Some(dense_master_idx)` if it is a master, else `None`.
    pub master_to_dense: Vec<Option<usize>>,
    /// Explicit 1-to-1 `(negative_face_node, positive_face_node)` pairs for faces `0 = X`, `1 = Y`, `2 = Z`.
    pub opposite_face_pairs: [Vec<(usize, usize)>; 3],
}

/// Periodic Q1 hexahedral RVE mesh generated from a voxelized solid mask or unit-cell SDF.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeriodicVoxelMesh {
    /// Grid resolution and physical unit-cell dimensions (`mm`).
    pub spec: VoxelGridSpec,
    /// Validated `Hex8` solid mesh containing only voxels in the largest face-periodic component.
    pub mesh: FemMesh,
    /// Active solid voxel indices `[ix, iy, iz]` in deterministic `(iz, iy, ix)` order.
    pub active_voxels: Vec<[usize; 3]>,
    /// Single-voxel dimensions `[dx, dy, dz]` in `mm`.
    pub voxel_dims_mm: [f64; 3],
    /// Number of solid voxels in the raw mask before pruning disconnected islands.
    pub raw_solid_count: usize,
    /// Number of face-periodic connected solid components detected before pruning.
    pub component_count: usize,
    /// Measured solid volume fraction `active_voxels.len() / total_voxels`.
    pub relative_density: f64,
    /// Whether the largest periodic component wraps around each axis `[X, Y, Z]`.
    pub percolates: [bool; 3],
    /// Exact master-slave node mapping and opposite-face node correspondence.
    pub periodicity: PeriodicNodePair,
}

impl PeriodicVoxelMesh {
    /// Samples an `op-lattice` [`UnitCellSpec`] on `grid_dims` and builds a periodic voxel RVE mesh.
    pub fn from_unit_cell(spec: &UnitCellSpec, grid_dims: [usize; 3]) -> OpResult<Self> {
        let grid_spec = VoxelGridSpec::from_unit_cell_dims(spec, grid_dims)?;
        let tree = build_unit_cell_tree(spec)?;
        let [nx, ny, nz] = grid_spec.grid_dims;
        let [dx, dy, dz] = grid_spec.voxel_dims_mm();

        let mut centers = Vec::with_capacity(nx * ny * nz);
        for iz in 0..nz {
            let z = (iz as f64 + 0.5) * dz;
            for iy in 0..ny {
                let y = (iy as f64 + 0.5) * dy;
                for ix in 0..nx {
                    let x = (ix as f64 + 0.5) * dx;
                    centers.push(Point3::new(x, y, z));
                }
            }
        }

        let sdf_vals = eval_tree_points(&tree, &centers)?;
        let mask: Vec<bool> = sdf_vals.into_iter().map(|v| v <= 0.0).collect();
        Self::from_voxel_mask(grid_spec, &mask)
    }

    /// Generates a fully solid periodic voxel cube (for sanity checks against analytical continuum values).
    pub fn solid_cube(spec: VoxelGridSpec) -> OpResult<Self> {
        let mask = vec![true; spec.total_voxels()];
        Self::from_voxel_mask(spec, &mask)
    }

    /// Builds a periodic Q1 `Hex8` mesh from a row-major `(iz * ny + iy) * nx + ix` solid mask,
    /// pruning to the largest face-periodic connected component.
    pub fn from_voxel_mask(spec: VoxelGridSpec, solid_mask: &[bool]) -> OpResult<Self> {
        let [nx, ny, nz] = spec.grid_dims;
        let expected = spec.total_voxels();
        if solid_mask.len() != expected {
            return Err(OpError::invalid_parameter(
                "solid_mask",
                format!(
                    "expected {} voxel entries for {:?}, got {}",
                    expected, spec.grid_dims, solid_mask.len()
                ),
            ));
        }

        let raw_solid_count = solid_mask.iter().filter(|&&s| s).count();
        if raw_solid_count == 0 {
            return Err(OpError::InvalidGeometry(
                "voxel RVE mask contains zero solid voxels".to_string(),
            ));
        }

        let vox_idx = |ix: usize, iy: usize, iz: usize| (iz * ny + iy) * nx + ix;

        // Deterministic periodic 6-neighbor BFS to partition solid voxels into connected components.
        let mut comp_id = vec![usize::MAX; expected];
        let mut comp_sizes: Vec<usize> = Vec::new();
        let mut comp_percolates: Vec<[bool; 3]> = Vec::new();
        let mut disp = vec![[0i32; 3]; expected];

        for sz in 0..nz {
            for sy in 0..ny {
                for sx in 0..nx {
                    let start = vox_idx(sx, sy, sz);
                    if !solid_mask[start] || comp_id[start] != usize::MAX {
                        continue;
                    }
                    let cid = comp_sizes.len();
                    comp_id[start] = cid;
                    let mut queue = VecDeque::new();
                    queue.push_back((sx, sy, sz));
                    let mut size = 0usize;
                    let mut wraps = [false; 3];

                    while let Some((x, y, z)) = queue.pop_front() {
                        size += 1;
                        let cur = vox_idx(x, y, z);
                        let cur_d = disp[cur];

                        let neighbors = [
                            ((x + 1) % nx, y, z, [i32::from(x + 1 == nx), 0, 0]),
                            ((x + nx - 1) % nx, y, z, [-i32::from(x == 0), 0, 0]),
                            (x, (y + 1) % ny, z, [0, i32::from(y + 1 == ny), 0]),
                            (x, (y + ny - 1) % ny, z, [0, -i32::from(y == 0), 0]),
                            (x, y, (z + 1) % nz, [0, 0, i32::from(z + 1 == nz)]),
                            (x, y, (z + nz - 1) % nz, [0, 0, -i32::from(z == 0)]),
                        ];

                        for (nx_i, ny_i, nz_i, step_wrap) in neighbors {
                            let ni = vox_idx(nx_i, ny_i, nz_i);
                            if !solid_mask[ni] {
                                continue;
                            }
                            let next_d = [
                                cur_d[0] + step_wrap[0],
                                cur_d[1] + step_wrap[1],
                                cur_d[2] + step_wrap[2],
                            ];
                            if comp_id[ni] == usize::MAX {
                                comp_id[ni] = cid;
                                disp[ni] = next_d;
                                queue.push_back((nx_i, ny_i, nz_i));
                            } else if comp_id[ni] == cid {
                                for axis in 0..3 {
                                    if disp[ni][axis] != next_d[axis] {
                                        wraps[axis] = true;
                                    }
                                }
                            }
                        }
                    }

                    comp_sizes.push(size);
                    comp_percolates.push(wraps);
                }
            }
        }

        let component_count = comp_sizes.len();
        let (largest_cid, _) = comp_sizes
            .iter()
            .enumerate()
            .max_by(|(ia, sa), (ib, sb)| sa.cmp(sb).then_with(|| ib.cmp(ia)))
            .ok_or_else(|| OpError::InvalidGeometry("no solid voxel components found".into()))?;
        let percolates = comp_percolates[largest_cid];

        let mut kept_mask = vec![false; expected];
        let mut active_voxels = Vec::with_capacity(comp_sizes[largest_cid]);
        let gnx = nx + 1;
        let gny = ny + 1;
        let gnz = nz + 1;
        let mut active_grid_node = vec![false; gnx * gny * gnz];
        let grid_idx = |gx: usize, gy: usize, gz: usize| (gz * gny + gy) * gnx + gx;

        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let vid = vox_idx(ix, iy, iz);
                    if comp_id[vid] == largest_cid {
                        kept_mask[vid] = true;
                        active_voxels.push([ix, iy, iz]);
                        for oz in 0..=1 {
                            for oy in 0..=1 {
                                for ox in 0..=1 {
                                    active_grid_node[grid_idx(ix + ox, iy + oy, iz + oz)] = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        let voxel_dims_mm = spec.voxel_dims_mm();
        let [dx, dy, dz] = voxel_dims_mm;

        let mut grid_to_node = vec![None; gnx * gny * gnz];
        let mut nodes = Vec::new();
        let mut node_master = Vec::new();
        let mut node_shift = Vec::new();
        let mut master_nodes = Vec::new();
        let mut master_to_dense = Vec::new();

        // Canonical torus coordinates (tx, ty, tz) in [0..nx) x [0..ny) x [0..nz) -> (master_node, master_shift).
        let mut torus_rep: Vec<Option<(usize, [i32; 3])>> = vec![None; expected];

        for gz in 0..gnz {
            let tz = gz % nz;
            let sz = (gz / nz) as i32;
            for gy in 0..gny {
                let ty = gy % ny;
                let sy = (gy / ny) as i32;
                for gx in 0..gnx {
                    let g_flat = grid_idx(gx, gy, gz);
                    if !active_grid_node[g_flat] {
                        continue;
                    }
                    let nid = nodes.len();
                    nodes.push(Point3::new(
                        gx as f64 * dx,
                        gy as f64 * dy,
                        gz as f64 * dz,
                    ));
                    grid_to_node[g_flat] = Some(nid);

                    let tx = gx % nx;
                    let sx = (gx / nx) as i32;
                    let t_flat = vox_idx(tx, ty, tz);

                    if let Some((master_nid, master_shift)) = torus_rep[t_flat] {
                        node_master.push(master_nid);
                        node_shift.push([
                            sx - master_shift[0],
                            sy - master_shift[1],
                            sz - master_shift[2],
                        ]);
                    } else {
                        torus_rep[t_flat] = Some((nid, [sx, sy, sz]));
                        node_master.push(nid);
                        node_shift.push([0, 0, 0]);
                        master_nodes.push(nid);
                    }
                }
            }
        }

        master_to_dense.resize(nodes.len(), None);
        for (dense_idx, &m_nid) in master_nodes.iter().enumerate() {
            master_to_dense[m_nid] = Some(dense_idx);
        }

        // Record explicit 1-to-1 opposite-face node correspondence on X, Y, Z boundary planes.
        let mut pairs_x = Vec::new();
        for gz in 0..gnz {
            for gy in 0..gny {
                if let (Some(n0), Some(n1)) = (
                    grid_to_node[grid_idx(0, gy, gz)],
                    grid_to_node[grid_idx(nx, gy, gz)],
                ) {
                    pairs_x.push((n0, n1));
                }
            }
        }
        let mut pairs_y = Vec::new();
        for gz in 0..gnz {
            for gx in 0..gnx {
                if let (Some(n0), Some(n1)) = (
                    grid_to_node[grid_idx(gx, 0, gz)],
                    grid_to_node[grid_idx(gx, ny, gz)],
                ) {
                    pairs_y.push((n0, n1));
                }
            }
        }
        let mut pairs_z = Vec::new();
        for gy in 0..gny {
            for gx in 0..gnx {
                if let (Some(n0), Some(n1)) = (
                    grid_to_node[grid_idx(gx, gy, 0)],
                    grid_to_node[grid_idx(gx, gy, nz)],
                ) {
                    pairs_z.push((n0, n1));
                }
            }
        }

        let mut elements = Vec::with_capacity(active_voxels.len());
        for &[ix, iy, iz] in &active_voxels {
            let n0 = grid_to_node[grid_idx(ix, iy, iz)].expect("active voxel corner");
            let n1 = grid_to_node[grid_idx(ix + 1, iy, iz)].expect("active voxel corner");
            let n2 = grid_to_node[grid_idx(ix + 1, iy + 1, iz)].expect("active voxel corner");
            let n3 = grid_to_node[grid_idx(ix, iy + 1, iz)].expect("active voxel corner");
            let n4 = grid_to_node[grid_idx(ix, iy, iz + 1)].expect("active voxel corner");
            let n5 = grid_to_node[grid_idx(ix + 1, iy, iz + 1)].expect("active voxel corner");
            let n6 = grid_to_node[grid_idx(ix + 1, iy + 1, iz + 1)].expect("active voxel corner");
            let n7 = grid_to_node[grid_idx(ix, iy + 1, iz + 1)].expect("active voxel corner");
            elements.push(FemElement::Hex8([n0, n1, n2, n3, n4, n5, n6, n7]));
        }

        let mesh = FemMesh::try_new(nodes, elements)?;
        let relative_density = active_voxels.len() as f64 / expected as f64;

        Ok(Self {
            spec,
            mesh,
            active_voxels,
            voxel_dims_mm,
            raw_solid_count,
            component_count,
            relative_density,
            percolates,
            periodicity: PeriodicNodePair {
                node_master,
                node_shift,
                master_nodes,
                master_to_dense,
                opposite_face_pairs: [pairs_x, pairs_y, pairs_z],
            },
        })
    }

    /// Validates that opposite-face pairs and periodic master-slave mappings are consistent.
    pub fn verify_periodic_topology(&self) -> OpResult<()> {
        let n_nodes = self.mesh.num_nodes();
        if self.periodicity.node_master.len() != n_nodes
            || self.periodicity.node_shift.len() != n_nodes
            || self.periodicity.master_to_dense.len() != n_nodes
        {
            return Err(OpError::InvalidGeometry(
                "periodic node mapping length does not match mesh node count".to_string(),
            ));
        }

        for (axis, pairs) in self.periodicity.opposite_face_pairs.iter().enumerate() {
            let l_axis = self.spec.cell_dims_mm[axis];
            for &(n_neg, n_pos) in pairs {
                if self.periodicity.node_master[n_neg] != self.periodicity.node_master[n_pos] {
                    return Err(OpError::InvalidGeometry(format!(
                        "opposite-face pair ({n_neg}, {n_pos}) on axis {axis} does not share a master node"
                    )));
                }
                let p_neg = self.mesh.nodes[n_neg];
                let p_pos = self.mesh.nodes[n_pos];
                for c in 0..3 {
                    let expected_diff = if c == axis { l_axis } else { 0.0 };
                    let diff = (p_pos[c] - p_neg[c]) - expected_diff;
                    if diff.abs() > 1e-9 {
                        return Err(OpError::InvalidGeometry(format!(
                            "opposite-face nodes ({n_neg}, {n_pos}) misaligned on axis {axis} comp {c}"
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}
