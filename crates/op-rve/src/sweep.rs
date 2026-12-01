//! Native `rayon`-parallelized RVE parameter sweep across topologies, relative densities,
//! and TPU filament profiles (`TPU 85A` / `TPU 95A`).
//!
//! Combines linear periodic homogenization ([`solve_pbc_linear`]) with incremental nonlinear
//! Neo-Hookean compression and sparse `LDL^T` buckling-onset detection ([`solve_pbc_buckling`])
//! to produce [`RveTpuTable`] ready for serialization to `assets/rve_tpu_table.ron`.

use std::path::Path;

use op_core::{OpError, OpResult};
use op_fem_core::{ElementFormulation, IsotropicMaterial, NeoHookeanMaterial};
use op_lattice::{TopologyKind, UnitCellSpec};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::buckling::{solve_pbc_buckling, PbcBucklingConfig, PbcCompressionMode};
use crate::pbc::solve_pbc_linear;
use crate::table::{
    OrthotropicCellProps, RveCurve, RveSweepPoint, RveTopology, RveTpuTable, TpuFilament,
};
use crate::voxel_rve::PeriodicVoxelMesh;

/// Default 10-point relative density sweep covering the clinical `15%..=60%` lattice envelope.
pub const DEFAULT_SWEEP_DENSITIES: [f64; 10] =
    [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60];

/// Configuration for [`run_tpu_rve_sweep`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RveSweepConfig {
    /// Sorted target relative densities in `[0.15, 0.60]` (8–10 points recommended).
    pub densities: Vec<f64>,
    /// TPU filament profiles to evaluate (`[Tpu85A, Tpu95A]`).
    pub filaments: Vec<TpuFilament>,
    /// Unit cell topologies to evaluate (`[Gyroid, OffsetDiamond, ReEntrantAuxetic]`).
    pub topologies: Vec<RveTopology>,
    /// Voxel resolution for linear orthotropic PBC homogenization.
    pub linear_grid_dims: [usize; 3],
    /// Voxel resolution for nonlinear Neo-Hookean buckling compression.
    pub buckling_grid_dims: [usize; 3],
    /// Maximum compressive strain for buckling sweep.
    pub buckling_max_strain: f64,
    /// Number of strain increments up to `buckling_max_strain`.
    pub buckling_num_steps: usize,
    /// Hexahedral element formulation (`FBarSri` to avoid volumetric locking).
    pub formulation: ElementFormulation,
    /// Explicit deterministic `u64` seed for perturbation & sweep ordering.
    pub seed: u64,
    /// Unit cell pitch (`mm`) for Gyroid (30 mm guarantees `>= 1.2 mm` wall down to `15%`).
    pub gyroid_cell_size_mm: f64,
    /// Unit cell pitch (`mm`) for Offset Diamond.
    pub diamond_cell_size_mm: f64,
    /// Unit cell pitch (`mm`) for Re-Entrant Auxetic.
    pub auxetic_cell_size_mm: f64,
}

impl Default for RveSweepConfig {
    fn default() -> Self {
        Self {
            densities: DEFAULT_SWEEP_DENSITIES.to_vec(),
            filaments: TpuFilament::all().to_vec(),
            topologies: RveTopology::all().to_vec(),
            linear_grid_dims: [24, 24, 24],
            buckling_grid_dims: [12, 12, 12],
            buckling_max_strain: 0.35,
            buckling_num_steps: 14,
            formulation: ElementFormulation::FBarSri,
            seed: 0x5256_4554_5055_0016,
            gyroid_cell_size_mm: 30.0,
            diamond_cell_size_mm: 12.0,
            auxetic_cell_size_mm: 10.0,
        }
    }
}

impl RveSweepConfig {
    /// Validates sweep parameters without silent clamping.
    pub fn validate(&self) -> OpResult<()> {
        if self.densities.len() < 2 {
            return Err(OpError::invalid_parameter(
                "densities",
                "sweep requires at least 2 density points",
            ));
        }
        let mut prev = f64::NEG_INFINITY;
        for &rho in &self.densities {
            if !rho.is_finite()
                || !(UnitCellSpec::MIN_RELATIVE_DENSITY..=UnitCellSpec::MAX_RELATIVE_DENSITY)
                    .contains(&rho)
            {
                return Err(OpError::invalid_parameter(
                    "densities",
                    format!("density {rho} outside [0.15, 0.60]"),
                ));
            }
            if rho <= prev {
                return Err(OpError::invalid_parameter(
                    "densities",
                    "sweep densities must be strictly increasing",
                ));
            }
            prev = rho;
        }
        if self.filaments.is_empty() {
            return Err(OpError::invalid_parameter(
                "filaments",
                "sweep requires at least one filament",
            ));
        }
        if self.topologies.is_empty() {
            return Err(OpError::invalid_parameter(
                "topologies",
                "sweep requires at least one topology",
            ));
        }
        if self.linear_grid_dims.iter().any(|&n| n < 8)
            || self.buckling_grid_dims.iter().any(|&n| n < 8)
        {
            return Err(OpError::invalid_parameter(
                "grid_dims",
                "RVE sweep voxel grid dimensions must be >= 8 on all axes",
            ));
        }
        if !self.buckling_max_strain.is_finite()
            || self.buckling_max_strain <= 0.0
            || self.buckling_max_strain > 0.90
        {
            return Err(OpError::invalid_parameter(
                "buckling_max_strain",
                "buckling_max_strain must be finite and in (0.0, 0.90]",
            ));
        }
        if self.buckling_num_steps < 4 {
            return Err(OpError::invalid_parameter(
                "buckling_num_steps",
                "buckling_num_steps must be >= 4",
            ));
        }
        Ok(())
    }

    const fn cell_size_for(&self, topology: RveTopology) -> f64 {
        match topology {
            RveTopology::Gyroid => self.gyroid_cell_size_mm,
            RveTopology::OffsetDiamond => self.diamond_cell_size_mm,
            RveTopology::ReEntrantAuxetic => self.auxetic_cell_size_mm,
        }
    }
}

#[derive(Debug, Clone)]
struct SweepTask {
    fil_idx: usize,
    topo_idx: usize,
    dens_idx: usize,
    filament: TpuFilament,
    topology: RveTopology,
    target_rho: f64,
    task_seed: u64,
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn eval_single_rve_point(config: &RveSweepConfig, task: &SweepTask) -> OpResult<RveSweepPoint> {
    let lattice_topo: TopologyKind = task.topology.into();
    let cell_size = config.cell_size_for(task.topology);
    let cell_spec = UnitCellSpec::new(lattice_topo, cell_size, task.target_rho)?;

    let linear_rve = PeriodicVoxelMesh::from_unit_cell(&cell_spec, config.linear_grid_dims)?;
    if linear_rve.percolates != [true, true, true] {
        return Err(OpError::InvalidGeometry(format!(
            "linear RVE ({:?}, rho={:.2}) failed 3-axis percolation: {:?}",
            task.topology, task.target_rho, linear_rve.percolates
        )));
    }

    let lin_mat = IsotropicMaterial::new(
        task.filament.base_youngs_modulus_mpa(),
        task.filament.base_poissons_ratio(),
    )?;
    let lin_res = solve_pbc_linear(&linear_rve, &lin_mat, config.formulation)?;

    let buckling_rve = if config.buckling_grid_dims == config.linear_grid_dims {
        linear_rve.clone()
    } else {
        let mut candidate = PeriodicVoxelMesh::from_unit_cell(&cell_spec, config.buckling_grid_dims)?;
        if candidate.percolates != [true, true, true] {
            // Step up deterministically if a thin-walled low-density cell misses percolation on the coarse buckling grid.
            for &n in &[16usize, 20, 24] {
                if n <= config.buckling_grid_dims[0] {
                    continue;
                }
                let bumped = PeriodicVoxelMesh::from_unit_cell(&cell_spec, [n, n, n])?;
                if bumped.percolates == [true, true, true] {
                    candidate = bumped;
                    break;
                }
            }
        }
        if candidate.percolates != [true, true, true] {
            return Err(OpError::InvalidGeometry(format!(
                "buckling RVE ({:?}, rho={:.2}) failed 3-axis percolation: {:?}",
                task.topology, task.target_rho, candidate.percolates
            )));
        }
        candidate
    };

    let nl_mat = NeoHookeanMaterial::new(
        task.filament.base_youngs_modulus_mpa(),
        task.filament.base_poissons_ratio(),
    )?;
    let buckling_cfg = PbcBucklingConfig {
        max_strain: config.buckling_max_strain,
        num_steps: config.buckling_num_steps,
        compression_mode: PbcCompressionMode::UniaxialStrain,
        formulation: config.formulation,
        seed: task.task_seed,
        ..PbcBucklingConfig::default()
    };
    let buck_res = solve_pbc_buckling(&buckling_rve, &nl_mat, &buckling_cfg)?;

    let props = OrthotropicCellProps {
        e_axial: lin_res.properties.e_axial_mpa,
        e_radial: lin_res.properties.e_radial_mpa,
        nu_axial_radial: lin_res.properties.nu_axial_radial,
        buckling_onset_strain: buck_res.effective_buckling_strain(),
    };
    props.validate()?;

    Ok(RveSweepPoint {
        target_relative_density: task.target_rho,
        measured_relative_density: linear_rve.relative_density,
        props,
    })
}

/// Runs the full `rayon`-parallel TPU RVE sweep across `filaments x topologies x densities`
/// and returns a validated [`RveTpuTable`].
pub fn run_tpu_rve_sweep(config: &RveSweepConfig) -> OpResult<RveTpuTable> {
    config.validate()?;

    let mut tasks =
        Vec::with_capacity(config.filaments.len() * config.topologies.len() * config.densities.len());
    for (fil_idx, &filament) in config.filaments.iter().enumerate() {
        for (topo_idx, &topology) in config.topologies.iter().enumerate() {
            for (dens_idx, &target_rho) in config.densities.iter().enumerate() {
                let tag = ((fil_idx as u64) << 24)
                    | ((topo_idx as u64) << 12)
                    | (dens_idx as u64);
                let task_seed = splitmix64(config.seed ^ tag);
                tasks.push(SweepTask {
                    fil_idx,
                    topo_idx,
                    dens_idx,
                    filament,
                    topology,
                    target_rho,
                    task_seed,
                });
            }
        }
    }

    let results: Vec<(usize, usize, usize, OpResult<RveSweepPoint>)> = tasks
        .par_iter()
        .map(|task| {
            let point = eval_single_rve_point(config, task);
            (task.fil_idx, task.topo_idx, task.dens_idx, point)
        })
        .collect();

    let n_f = config.filaments.len();
    let n_t = config.topologies.len();
    let n_d = config.densities.len();
    let mut grid: Vec<Vec<Vec<Option<RveSweepPoint>>>> = vec![vec![vec![None; n_d]; n_t]; n_f];

    for (f, t, d, res) in results {
        grid[f][t][d] = Some(res?);
    }

    let mut curves = Vec::with_capacity(n_f * n_t);
    for (f_idx, &filament) in config.filaments.iter().enumerate() {
        for (t_idx, &topology) in config.topologies.iter().enumerate() {
            let mut points = Vec::with_capacity(n_d);
            for d_idx in 0..n_d {
                points.push(grid[f_idx][t_idx][d_idx].take().ok_or_else(|| {
                    OpError::InvalidRecipe("missing sweep task result".to_string())
                })?);
            }
            curves.push(RveCurve {
                filament,
                topology,
                base_youngs_modulus_mpa: filament.base_youngs_modulus_mpa(),
                base_poissons_ratio: filament.base_poissons_ratio(),
                points,
            });
        }
    }

    RveTpuTable::from_curves(
        1,
        config.seed,
        config.linear_grid_dims,
        config.buckling_grid_dims,
        curves,
    )
}

/// Runs [`run_tpu_rve_sweep`] and writes the serialized RON lookup table to `path`.
pub fn generate_and_write_ron_table(config: &RveSweepConfig, path: &Path) -> OpResult<RveTpuTable> {
    let table = run_tpu_rve_sweep(config)?;
    let ron_str = table.to_ron_string()?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, ron_str)?;
    Ok(table)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn sweep_mini_deterministic_and_parallel() {
        let cfg = RveSweepConfig {
            densities: vec![0.25, 0.45],
            filaments: vec![TpuFilament::Tpu85A, TpuFilament::Tpu95A],
            topologies: RveTopology::all().to_vec(),
            linear_grid_dims: [12, 12, 12],
            buckling_grid_dims: [10, 10, 10],
            buckling_max_strain: 0.25,
            buckling_num_steps: 6,
            ..RveSweepConfig::default()
        };
        let table_a = run_tpu_rve_sweep(&cfg).expect("mini sweep A");
        let table_b = run_tpu_rve_sweep(&cfg).expect("mini sweep B");
        assert_eq!(table_a.curves, table_b.curves, "sweep must be deterministic");
        assert_eq!(table_a.curves.len(), 6);
    }

    /// Run with `cargo test -p op-rve --release generate_rve_tpu_table_asset -- --ignored --nocapture`
    /// to regenerate `crates/op-rve/assets/rve_tpu_table.ron`.
    #[test]
    #[ignore]
    fn generate_rve_tpu_table_asset() {
        let out_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("assets")
            .join("rve_tpu_table.ron");
        let cfg = RveSweepConfig::default();
        let table = generate_and_write_ron_table(&cfg, &out_path).expect("full TPU RVE sweep");
        for curve in &table.curves {
            println!(
                "=== {:?} / {:?} (E={:.1} MPa, nu={:.2}) ===",
                curve.filament, curve.topology, curve.base_youngs_modulus_mpa, curve.base_poissons_ratio
            );
            for pt in &curve.points {
                println!(
                    "  rho={:.2} (meas={:.3}): E_ax={:.4} MPa, E_rad={:.4} MPa, nu={:.4}, eps_b={:.4}",
                    pt.target_relative_density,
                    pt.measured_relative_density,
                    pt.props.e_axial,
                    pt.props.e_radial,
                    pt.props.nu_axial_radial,
                    pt.props.buckling_onset_strain
                );
            }
        }
    }
}
