//! Asynchronous background meshing on native (`std::thread`) and non-blocking
//! time-sliced frame-budgeted meshing (`<= 8 ms/frame`) on WASM using `MesherJob::step_budget`.

use std::sync::Arc;

use nalgebra::Point3;
use op_core::{validate_aabb, DensityOverrideTerm, IntervalField, OpError, OpResult, ScalarField, TriMesh};
use op_lattice::{
    AfoLinerConfig, AfoLinerField, AfoRigidShellConfig, AfoRigidShellField, AfoTrimConfig,
    BlendedLatticeField, ClinicalHeuristicField, ConstantWeights, HygieneSkinConfig,
    HygieneSkinLiner, MatedLinerField, MatingFeatureConfig, MesherConfig, MesherJob, MesherStep,
    RigidSocketConfig, RigidSocketField, TopologyKind, TopologyWeightField,
};
use op_rectify::SdfGrid;
use web_time::Instant;

use crate::state::{DeviceKind, LatticeJobInput, LinerSkinOption};

type BlendedField = BlendedLatticeField<Arc<dyn TopologyWeightField>, Arc<dyn IntervalField>>;

enum LinerJobField {
    Prosthetic(Box<MatedLinerField<Arc<SdfGrid>, BlendedField>>),
    Afo(Box<AfoLinerField<Arc<SdfGrid>, BlendedField>>),
}

impl ScalarField for LinerJobField {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        match self {
            Self::Prosthetic(f) => f.eval(p),
            Self::Afo(f) => f.eval(p),
        }
    }
}

impl IntervalField for LinerJobField {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        match self {
            Self::Prosthetic(f) => f.eval_interval(min, max),
            Self::Afo(f) => f.eval_interval(min, max),
        }
    }
}

impl op_lattice::BatchIntervalField for LinerJobField {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        match self {
            Self::Prosthetic(f) => f.eval_batch_into(points, out),
            Self::Afo(f) => f.eval_batch_into(points, out),
        }
    }
}

enum SocketJobField {
    Prosthetic(Box<RigidSocketField<Arc<SdfGrid>>>),
    Afo(AfoRigidShellField<Arc<SdfGrid>>),
}

impl ScalarField for SocketJobField {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        match self {
            Self::Prosthetic(f) => f.eval(p),
            Self::Afo(f) => f.eval(p),
        }
    }
}

impl IntervalField for SocketJobField {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        match self {
            Self::Prosthetic(f) => f.eval_interval(min, max),
            Self::Afo(f) => f.eval_interval(min, max),
        }
    }
}

impl op_lattice::BatchIntervalField for SocketJobField {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        match self {
            Self::Prosthetic(f) => f.eval_batch_into(points, out),
            Self::Afo(f) => f.eval_batch_into(points, out),
        }
    }
}

/// Progress snapshot emitted by both native worker threads and WASM time-sliced jobs.
#[derive(Debug, Clone, PartialEq)]
pub struct JobProgress {
    pub phase: String,
    pub fraction: f32,
    pub detail: String,
}

/// Completed geometry meshes from a lattice + rigid socket synthesis job.
#[derive(Debug, Clone)]
pub struct LatticeJobOutput {
    pub liner_mesh: TriMesh,
    pub socket_mesh: Option<TriMesh>,
    pub total_slices: usize,
    pub elapsed_ms: f64,
}

/// Result of polling an active job during a UI frame.
#[derive(Debug, Clone)]
pub enum JobPoll {
    Idle,
    Running(JobProgress),
    Done(LatticeJobOutput),
    Failed(String),
}

struct OverriddenDensityField {
    base: Arc<dyn IntervalField>,
    overrides: Vec<DensityOverrideTerm>,
    min_density: f64,
    max_density: f64,
}

impl OverriddenDensityField {
    fn wrap(
        base: Arc<dyn IntervalField>,
        overrides: Vec<DensityOverrideTerm>,
        min_density: f64,
        max_density: f64,
    ) -> Arc<dyn IntervalField> {
        if overrides.is_empty() {
            return base;
        }
        Arc::new(Self {
            base,
            overrides,
            min_density,
            max_density,
        })
    }
}

impl ScalarField for OverriddenDensityField {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        let base_val = self.base.eval(p);
        if !base_val.is_finite() {
            return base_val;
        }
        let mut delta = 0.0;
        for term in &self.overrides {
            let d = term.eval(p);
            if !d.is_finite() {
                return f64::NAN;
            }
            delta += d;
        }
        (base_val + delta).clamp(self.min_density, self.max_density)
    }
}

impl IntervalField for OverriddenDensityField {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (b_lo, b_hi) = self.base.eval_interval(min, max);
        if !b_lo.is_finite() || !b_hi.is_finite() || b_lo > b_hi {
            return (f64::NAN, f64::NAN);
        }
        let mut d_lo = 0.0;
        let mut d_hi = 0.0;
        for term in &self.overrides {
            let (t_lo, t_hi) = term.eval_interval(min, max);
            if !t_lo.is_finite() || !t_hi.is_finite() || t_lo > t_hi {
                return (f64::NAN, f64::NAN);
            }
            d_lo += t_lo;
            d_hi += t_hi;
        }
        (
            (b_lo + d_lo).clamp(self.min_density, self.max_density),
            (b_hi + d_hi).clamp(self.min_density, self.max_density),
        )
    }
}

struct PreparedFields {
    bounds_min: Point3<f64>,
    bounds_max: Point3<f64>,
    liner_field: LinerJobField,
    socket_field: Option<(SocketJobField, Point3<f64>, Point3<f64>)>,
    mesher_cfg: MesherConfig,
    frame_budget_ms: f64,
    cells_per_slice: usize,
}

fn prepare_fields(input: &LatticeJobInput, is_preview: bool) -> OpResult<PreparedFields> {
    let voxel_mm = if is_preview {
        input.advanced.wasm_preview_voxel_mm
    } else {
        input.advanced.native_voxel_mm
    };
    let mesher_cfg = MesherConfig::with_voxel_size(voxel_mm)?;
    let (bmin, bmax) = input.coupled_sdfs.limb_sdf.bounds();
    let pad_xy = input.liner_thickness_mm
        + input.coupled_sdfs.interface.retention_brim.lip_protrusion_mm
        + 4.0;
    let bounds_min = Point3::new(bmin.x - pad_xy, bmin.y - pad_xy, input.z_min_mm);
    let bounds_max = Point3::new(bmax.x + pad_xy, bmax.y + pad_xy, input.z_max_mm);

    if input.device_kind == DeviceKind::Afo {
        let mut trim_cfg = AfoTrimConfig::from_foot_bounds(
            bmin,
            bmax,
            input.liner_thickness_mm,
            input.z_max_mm,
        )?;
        trim_cfg.z_min_mm = input.z_min_mm;
        trim_cfg.validate()?;

        let shell_extra =
            input.coupled_sdfs.interface.nominal_radial_clearance_mm + input.socket_wall_mm + 2.0;
        let afo_bounds_min = Point3::new(bmin.x - pad_xy, bmin.y - pad_xy, trim_cfg.z_min_mm);
        let afo_bounds_max = Point3::new(
            bmax.x + pad_xy,
            trim_cfg.footplate_max_y_mm + 2.0,
            input.z_max_mm,
        );
        validate_aabb(afo_bounds_min, afo_bounds_max)?;

        let grid_pad_xy = if input.include_rigid_socket {
            pad_xy + input.socket_wall_mm + 8.0
        } else {
            pad_xy + 4.0
        };
        let grid_min = Point3::new(
            bmin.x - grid_pad_xy,
            bmin.y - grid_pad_xy,
            trim_cfg.z_min_mm - shell_extra - 4.0,
        );
        let grid_max = Point3::new(
            bmax.x + grid_pad_xy,
            trim_cfg.footplate_max_y_mm + shell_extra + 4.0,
            input.z_max_mm + 4.0,
        );
        let limb_grid = Arc::new(SdfGrid::from_field(
            &*input.coupled_sdfs.limb_sdf,
            grid_min,
            grid_max,
            input.advanced.sdf_grid_pitch_mm,
        )?);

        // Density-graded sheet Gyroid TPMS eliminates multi-topology interference pockets and keeps
        // channels bi-continuous and freely draining across curved posterior-leaf AFO trimlines.
        let heuristic = ClinicalHeuristicField::new(
            input.landmarks.clone(),
            input.heuristic_config.clone(),
        )?;
        let mut afo_spec = input.heuristic_config.blend_spec;
        afo_spec.min_relative_density = input.heuristic_config.min_relative_density;
        afo_spec.max_relative_density = input.heuristic_config.max_relative_density;
        let weights: Arc<dyn TopologyWeightField> =
            Arc::new(ConstantWeights::pure(TopologyKind::Gyroid));
        let afo_density = OverriddenDensityField::wrap(
            Arc::new(heuristic.density_field().clone()),
            input.density_overrides.clone(),
            afo_spec.min_relative_density,
            afo_spec.max_relative_density,
        );
        let afo_lattice = BlendedLatticeField::new(afo_spec, weights, afo_density)?;

        let max_skin = (0.42 * (input.liner_thickness_mm - 0.6)).max(0.4);
        let base_skin = if is_preview {
            (1.2_f64).max(0.75 * voxel_mm).min(max_skin)
        } else {
            (1.2_f64).min(max_skin)
        };
        let core_gap = (input.liner_thickness_mm - 2.0 * base_skin).max(0.0);
        let skin_fillet_mm = 1.15_f64.min(0.5 * core_gap);

        let afo_cfg = match input.skin_mode {
            LinerSkinOption::SoftSkin => AfoLinerConfig::new(
                input.liner_thickness_mm,
                base_skin,
                base_skin,
                skin_fillet_mm,
                trim_cfg,
            )?
            .with_internal_flush_flutes(8.0, 1.2)?,
            LinerSkinOption::WashableOpenCell => {
                let center_x = 0.5 * (bmin.x + bmax.x);
                let pitch = 10.0;
                let half_w = 1.5;
                let max_interior = 0.62 * 0.5 * (bmax.x - bmin.x);
                let n = (max_interior / pitch).floor().max(1.0);
                let half_span = n * pitch + half_w + 0.25;
                AfoLinerConfig::new(
                    input.liner_thickness_mm,
                    base_skin,
                    base_skin,
                    skin_fillet_mm,
                    trim_cfg,
                )?
                .with_internal_flush_flutes(12.0, 1.0)?
                .with_outer_sagittal_wash_channels(center_x, half_span, pitch, half_w)?
            }
        };
        let liner_field = LinerJobField::Afo(Box::new(AfoLinerField::new(
            Arc::clone(&limb_grid),
            afo_lattice,
            afo_cfg,
        )?));

        let socket_field = if input.include_rigid_socket {
            let shell_cfg = AfoRigidShellConfig::new(
                input.liner_thickness_mm,
                input.coupled_sdfs.interface.nominal_radial_clearance_mm,
                input.socket_wall_mm,
                &trim_cfg,
            )?;
            let socket_pad = input.liner_thickness_mm
                + input.coupled_sdfs.interface.nominal_radial_clearance_mm
                + input.socket_wall_mm
                + 6.0;
            let sock_min = Point3::new(
                bmin.x - socket_pad,
                bmin.y - socket_pad,
                shell_cfg.trim.z_min_mm - 2.0,
            );
            let sock_max = Point3::new(
                bmax.x + socket_pad,
                shell_cfg.trim.footplate_max_y_mm + 2.0,
                input.z_max_mm + 2.0,
            );
            let field = SocketJobField::Afo(AfoRigidShellField::new(limb_grid, shell_cfg)?);
            Some((field, sock_min, sock_max))
        } else {
            None
        };

        return Ok(PreparedFields {
            bounds_min: afo_bounds_min,
            bounds_max: afo_bounds_max,
            liner_field,
            socket_field,
            mesher_cfg,
            frame_budget_ms: input.advanced.frame_budget_ms.min(8.0),
            cells_per_slice: input.advanced.wasm_cells_per_slice,
        });
    }

    let blended = {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref plan) = input.fea_plan {
            let mut spec = input.heuristic_config.blend_spec;
            spec.min_relative_density = plan.config.min_relative_density;
            spec.max_relative_density = plan.config.max_relative_density;
            let weights: Arc<dyn TopologyWeightField> = Arc::new(plan.weights_field().clone());
            let extra_overrides: Vec<DensityOverrideTerm> = if plan.density_overrides()
                == input.density_overrides.as_slice()
            {
                Vec::new()
            } else {
                input
                    .density_overrides
                    .iter()
                    .filter(|t| !plan.density_overrides().contains(t))
                    .copied()
                    .collect()
            };
            let density = OverriddenDensityField::wrap(
                Arc::new(plan.density_field().clone()),
                extra_overrides,
                spec.min_relative_density,
                spec.max_relative_density,
            );
            BlendedLatticeField::new(spec, weights, density)?
        } else {
            let heuristic = ClinicalHeuristicField::new(
                input.landmarks.clone(),
                input.heuristic_config.clone(),
            )?;
            let mut spec = input.heuristic_config.blend_spec;
            spec.min_relative_density = input.heuristic_config.min_relative_density;
            spec.max_relative_density = input.heuristic_config.max_relative_density;
            let weights: Arc<dyn TopologyWeightField> = Arc::new(heuristic.weights_field().clone());
            let density = OverriddenDensityField::wrap(
                Arc::new(heuristic.density_field().clone()),
                input.density_overrides.clone(),
                spec.min_relative_density,
                spec.max_relative_density,
            );
            BlendedLatticeField::new(spec, weights, density)?
        }
        #[cfg(target_arch = "wasm32")]
        {
            let heuristic = ClinicalHeuristicField::new(
                input.landmarks.clone(),
                input.heuristic_config.clone(),
            )?;
            let mut spec = input.heuristic_config.blend_spec;
            spec.min_relative_density = input.heuristic_config.min_relative_density;
            spec.max_relative_density = input.heuristic_config.max_relative_density;
            let weights: Arc<dyn TopologyWeightField> = Arc::new(heuristic.weights_field().clone());
            let density = OverriddenDensityField::wrap(
                Arc::new(heuristic.density_field().clone()),
                input.density_overrides.clone(),
                spec.min_relative_density,
                spec.max_relative_density,
            );
            BlendedLatticeField::new(spec, weights, density)?
        }
    };

    // Sample SdfGrid strictly over the active slab + socket margin (avoids wasted BVH queries).
    let grid_pad_xy = if input.include_rigid_socket {
        pad_xy + input.socket_wall_mm + 8.0
    } else {
        pad_xy + 4.0
    };
    let grid_min = Point3::new(bmin.x - grid_pad_xy, bmin.y - grid_pad_xy, input.z_min_mm - 8.0);
    let grid_max = Point3::new(bmax.x + grid_pad_xy, bmax.y + grid_pad_xy, input.z_max_mm + 6.0);
    let limb_grid = Arc::new(SdfGrid::from_field(
        &*input.coupled_sdfs.limb_sdf,
        grid_min,
        grid_max,
        input.advanced.sdf_grid_pitch_mm,
    )?);

    let distal_apex = input
        .landmarks
        .distal_end
        .unwrap_or_else(|| Point3::new(0.5 * (bmin.x + bmax.x), 0.5 * (bmin.y + bmax.y), bmin.z));

    let mut skin_cfg = match input.skin_mode {
        LinerSkinOption::WashableOpenCell => {
            HygieneSkinConfig::open_channel(input.liner_thickness_mm)?
                .with_drainage_ports(op_lattice::DrainagePort::distal_cluster(
                    distal_apex,
                    input.liner_thickness_mm,
                    3.5,
                )?)?
        }
        LinerSkinOption::SoftSkin => {
            HygieneSkinConfig::membrane_with_distal_ports(distal_apex, input.liner_thickness_mm)?
        }
    };
    skin_cfg = skin_cfg.with_z_bounds(input.z_min_mm, input.z_max_mm)?;

    let hygiene_liner = HygieneSkinLiner::new(Arc::clone(&limb_grid), blended, skin_cfg)?;
    let mating_cfg = MatingFeatureConfig::for_limb_bounds(
        input.coupled_sdfs.interface,
        input.liner_thickness_mm,
        distal_apex,
        input.z_max_mm,
    )?;
    let liner_field = LinerJobField::Prosthetic(Box::new(MatedLinerField::new(
        hygiene_liner,
        mating_cfg.clone(),
    )?));

    let socket_field = if input.include_rigid_socket {
        let socket_cfg = RigidSocketConfig::new(mating_cfg, input.z_max_mm)?
            .with_wall_thickness(input.socket_wall_mm)?;
        let z_mount_bot = socket_cfg.z_mount_bottom_mm();
        let socket_pad = input.liner_thickness_mm
            + input.coupled_sdfs.interface.nominal_radial_clearance_mm
            + input.socket_wall_mm
            + 6.0;
        let sock_min = Point3::new(
            (bmin.x - socket_pad).min(distal_apex.x - socket_cfg.pyramid_mount.boss_radius_mm - 4.0),
            (bmin.y - socket_pad).min(distal_apex.y - socket_cfg.pyramid_mount.boss_radius_mm - 4.0),
            z_mount_bot - 4.0,
        );
        let sock_max = Point3::new(
            (bmax.x + socket_pad).max(distal_apex.x + socket_cfg.pyramid_mount.boss_radius_mm + 4.0),
            (bmax.y + socket_pad).max(distal_apex.y + socket_cfg.pyramid_mount.boss_radius_mm + 4.0),
            input.z_max_mm + 2.0,
        );
        let field = SocketJobField::Prosthetic(Box::new(RigidSocketField::new(
            Arc::clone(&limb_grid),
            socket_cfg,
        )?));
        Some((field, sock_min, sock_max))
    } else {
        None
    };

    Ok(PreparedFields {
        bounds_min,
        bounds_max,
        liner_field,
        socket_field,
        mesher_cfg,
        frame_budget_ms: input.advanced.frame_budget_ms.min(8.0),
        cells_per_slice: input.advanced.wasm_cells_per_slice,
    })
}

type PendingSocket = (SocketJobField, Point3<f64>, Point3<f64>);

enum TimeSlicedStage {
    MeshingLiner {
        liner_job: Box<MesherJob<LinerJobField>>,
        pending_socket: Option<Box<PendingSocket>>,
    },
    MeshingSocket {
        liner_mesh: TriMesh,
        socket_job: Box<MesherJob<SocketJobField>>,
    },
    Finished,
}

/// Resumable, frame-budgeted (`<= 8 ms/frame`) meshing state machine for WASM and tests.
pub struct TimeSlicedRunner {
    stage: TimeSlicedStage,
    frame_budget_ms: f64,
    cells_per_slice: usize,
    total_slices: usize,
    has_socket: bool,
    max_fraction: f32,
    started_at: Instant,
}

impl TimeSlicedRunner {
    /// Initializes a time-sliced meshing job using `MesherJob::step_budget`.
    pub fn start(input: &LatticeJobInput, is_preview: bool) -> OpResult<Self> {
        let prep = prepare_fields(input, is_preview)?;
        let liner_job = Box::new(MesherJob::new(
            prep.liner_field,
            prep.bounds_min,
            prep.bounds_max,
            prep.mesher_cfg,
        )?);
        let has_socket = prep.socket_field.is_some();
        Ok(Self {
            stage: TimeSlicedStage::MeshingLiner {
                liner_job,
                pending_socket: prep.socket_field.map(Box::new),
            },
            frame_budget_ms: prep.frame_budget_ms,
            cells_per_slice: prep.cells_per_slice,
            total_slices: 0,
            has_socket,
            max_fraction: 0.0,
            started_at: Instant::now(),
        })
    }

    /// Executes at most `frame_budget_ms` (`<= 8 ms`) of work in a single UI frame.
    pub fn step_frame(&mut self, mesher_cfg: MesherConfig) -> OpResult<JobPoll> {
        let frame_start = Instant::now();
        self.total_slices += 1;

        loop {
            match std::mem::replace(&mut self.stage, TimeSlicedStage::Finished) {
                TimeSlicedStage::MeshingLiner {
                    mut liner_job,
                    mut pending_socket,
                } => match liner_job.step_budget(self.cells_per_slice)? {
                    MesherStep::InProgress(p) => {
                        let raw_frac = if self.has_socket {
                            (p.fraction_complete * 0.55) as f32
                        } else {
                            p.fraction_complete as f32
                        };
                        self.max_fraction = self.max_fraction.max(raw_frac).clamp(0.0, 0.99);
                        let progress = JobProgress {
                            phase: format!("Meshing TPU Liner ({:?})", p.phase),
                            fraction: self.max_fraction,
                            detail: format!(
                                "Bricks {}/{} | nodes {}",
                                p.active_bricks_done,
                                p.active_bricks_total,
                                p.octree_nodes_visited
                            ),
                        };
                        self.stage = TimeSlicedStage::MeshingLiner {
                            liner_job,
                            pending_socket,
                        };
                        if frame_start.elapsed().as_secs_f64() * 1000.0 >= self.frame_budget_ms {
                            return Ok(JobPoll::Running(progress));
                        }
                    }
                    MesherStep::Done(liner_mesh) => {
                        if let Some(boxed) = pending_socket.take() {
                            let (sock_field, smin, smax) = *boxed;
                            let socket_job = Box::new(MesherJob::new(
                                sock_field,
                                smin,
                                smax,
                                mesher_cfg,
                            )?);
                            self.stage = TimeSlicedStage::MeshingSocket {
                                liner_mesh,
                                socket_job,
                            };
                            if frame_start.elapsed().as_secs_f64() * 1000.0 >= self.frame_budget_ms
                            {
                                self.max_fraction = self.max_fraction.max(0.55);
                                return Ok(JobPoll::Running(JobProgress {
                                    phase: "Starting Rigid Socket".to_string(),
                                    fraction: self.max_fraction,
                                    detail: "Liner complete; initializing socket octree"
                                        .to_string(),
                                }));
                            }
                        } else {
                            let elapsed_ms = self.started_at.elapsed().as_secs_f64() * 1000.0;
                            return Ok(JobPoll::Done(LatticeJobOutput {
                                liner_mesh,
                                socket_mesh: None,
                                total_slices: self.total_slices,
                                elapsed_ms,
                            }));
                        }
                    }
                },
                TimeSlicedStage::MeshingSocket {
                    liner_mesh,
                    mut socket_job,
                } => match socket_job.step_budget(self.cells_per_slice)? {
                    MesherStep::InProgress(p) => {
                        let raw_frac = 0.55 + (p.fraction_complete * 0.45) as f32;
                        self.max_fraction = self.max_fraction.max(raw_frac).clamp(0.55, 0.99);
                        let progress = JobProgress {
                            phase: format!("Meshing Rigid Socket ({:?})", p.phase),
                            fraction: self.max_fraction,
                            detail: format!(
                                "Bricks {}/{} | nodes {}",
                                p.active_bricks_done,
                                p.active_bricks_total,
                                p.octree_nodes_visited
                            ),
                        };
                        self.stage = TimeSlicedStage::MeshingSocket {
                            liner_mesh,
                            socket_job,
                        };
                        if frame_start.elapsed().as_secs_f64() * 1000.0 >= self.frame_budget_ms {
                            return Ok(JobPoll::Running(progress));
                        }
                    }
                    MesherStep::Done(socket_mesh) => {
                        let elapsed_ms = self.started_at.elapsed().as_secs_f64() * 1000.0;
                        return Ok(JobPoll::Done(LatticeJobOutput {
                            liner_mesh,
                            socket_mesh: Some(socket_mesh),
                            total_slices: self.total_slices,
                            elapsed_ms,
                        }));
                    }
                },
                TimeSlicedStage::Finished => {
                    return Err(OpError::InvalidGeometry(
                        "TimeSlicedRunner polled after completion".to_string(),
                    ));
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native_worker {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex,
    };

    use op_core::{OpError, OpResult};
    use op_lattice::{mesh_field, MesherConfig};

    use super::{prepare_fields, Instant, JobPoll, JobProgress, LatticeJobInput, LatticeJobOutput};

    pub struct NativeWorkerHandle {
        progress: Arc<Mutex<JobProgress>>,
        cancel: Arc<AtomicBool>,
        rx: mpsc::Receiver<OpResult<LatticeJobOutput>>,
    }

    impl NativeWorkerHandle {
        pub fn spawn(input: LatticeJobInput) -> Self {
            let progress = Arc::new(Mutex::new(JobProgress {
                phase: "Preparing SdfGrid".to_string(),
                fraction: 0.05,
                detail: "Sampling coupled BVH onto trilinear mipmap grid".to_string(),
            }));
            let cancel = Arc::new(AtomicBool::new(false));
            let (tx, rx) = mpsc::channel();

            let prog_clone = Arc::clone(&progress);
            let cancel_clone = Arc::clone(&cancel);

            std::thread::spawn(move || {
                let res = run_native_job(&input, &prog_clone, &cancel_clone);
                let _ = tx.send(res);
            });

            Self {
                progress,
                cancel,
                rx,
            }
        }

        pub fn cancel(&self) {
            self.cancel.store(true, Ordering::Relaxed);
        }

        pub fn poll(&self) -> JobPoll {
            match self.rx.try_recv() {
                Ok(Ok(out)) => JobPoll::Done(out),
                Ok(Err(err)) => JobPoll::Failed(err.to_string()),
                Err(mpsc::TryRecvError::Empty) => {
                    let prog = self
                        .progress
                        .lock()
                        .map(|g| g.clone())
                        .unwrap_or_else(|_| JobProgress {
                            phase: "Running".to_string(),
                            fraction: 0.5,
                            detail: String::new(),
                        });
                    JobPoll::Running(prog)
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    JobPoll::Failed("Native meshing worker terminated unexpectedly".to_string())
                }
            }
        }
    }

    fn set_prog(prog: &Arc<Mutex<JobProgress>>, phase: &str, fraction: f32, detail: &str) {
        if let Ok(mut g) = prog.lock() {
            g.phase = phase.to_string();
            g.fraction = fraction;
            g.detail = detail.to_string();
        }
    }

    fn run_native_job(
        input: &LatticeJobInput,
        progress: &Arc<Mutex<JobProgress>>,
        cancel: &AtomicBool,
    ) -> OpResult<LatticeJobOutput> {
        let t0 = Instant::now();
        let prep = prepare_fields(input, false)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(OpError::InvalidGeometry("Meshing job cancelled".to_string()));
        }

        set_prog(
            progress,
            "Meshing TPU Liner (JIT + Rayon)",
            0.20,
            &format!("Resolution {:.2} mm", prep.mesher_cfg.voxel_size_mm),
        );
        let liner_mesh = mesh_field(
            &prep.liner_field,
            prep.bounds_min,
            prep.bounds_max,
            prep.mesher_cfg,
        )?;
        if cancel.load(Ordering::Relaxed) {
            return Err(OpError::InvalidGeometry("Meshing job cancelled".to_string()));
        }

        let socket_mesh = if let Some((sock_field, smin, smax)) = prep.socket_field {
            let socket_voxel_mm = prep.mesher_cfg.voxel_size_mm.max(1.5);
            let socket_cfg = MesherConfig::with_voxel_size(socket_voxel_mm)?;
            set_prog(
                progress,
                "Meshing Rigid Socket (JIT + Rayon)",
                0.65,
                &format!("Resolution {:.2} mm", socket_cfg.voxel_size_mm),
            );
            Some(mesh_field(&sock_field, smin, smax, socket_cfg)?)
        } else {
            None
        };

        if cancel.load(Ordering::Relaxed) {
            return Err(OpError::InvalidGeometry("Meshing job cancelled".to_string()));
        }

        set_prog(
            progress,
            "Verifying Watertight Topology",
            0.92,
            "Auditing 2-manifold edge consistency off UI thread",
        );
        liner_mesh.ensure_watertight_manifold()?;
        if let Some(ref sock) = socket_mesh {
            sock.ensure_watertight_manifold()?;
        }

        set_prog(progress, "Completed", 1.0, "Watertight meshes ready");
        Ok(LatticeJobOutput {
            liner_mesh,
            socket_mesh,
            total_slices: 1,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub mod native_fea {
    use std::f64::consts::TAU;
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex,
    };

    use nalgebra::Point3;
    use op_core::{OpError, OpResult, ScalarField, Tri, TriMesh, Vec3};
    use op_fem_core::NeoHookeanMaterial;
    use op_macro_fea::{
        extrude_coupled_liner, optimize_liner_from_load_cases, solve_baseline_uniform_cases,
        ClinicalLoadCasesConfig, OptimizerConfig, OptimizedLinerPlan, RadialExtrusionConfig,
        WinklerConfig, WinklerFoundation,
    };
    use op_mfg::LinerMaterialProfile;
    use op_rectify::build_coupled_liner_socket_sdfs;
    use op_rve::TpuFilament;
    use web_time::Instant;

    use crate::jobs::JobProgress;
    use crate::state::{FeaJobInput, FeaOptimizationSummary};

    /// Completed native 3D biomechanical FEA optimization output.
    #[derive(Debug, Clone)]
    pub struct FeaJobOutput {
        pub summary: FeaOptimizationSummary,
        pub plan: Arc<OptimizedLinerPlan>,
    }

    /// Poll result for the asynchronous native FEA runner.
    #[derive(Debug, Clone)]
    pub enum FeaJobPoll {
        Idle,
        Running(JobProgress),
        Done(FeaJobOutput),
        Failed(String),
    }

    /// Background thread coordinator for native `op-macro-fea` execution.
    #[derive(Default)]
    pub enum FeaJobRunner {
        #[default]
        Idle,
        Running {
            progress: Arc<Mutex<JobProgress>>,
            cancel: Arc<AtomicBool>,
            rx: mpsc::Receiver<OpResult<FeaJobOutput>>,
        },
    }

    impl FeaJobRunner {
        pub fn is_running(&self) -> bool {
            matches!(self, Self::Running { .. })
        }

        pub fn start(&mut self, input: FeaJobInput) -> OpResult<()> {
            if self.is_running() {
                return Err(OpError::invalid_parameter(
                    "fea_job_runner",
                    "a biomechanical FEA job is already active",
                ));
            }
            let progress = Arc::new(Mutex::new(JobProgress {
                phase: "Preparing Macro-FEA Mesh".to_string(),
                fraction: 0.08,
                detail: "Extruding radial Tet4 liner & Winkler limb springs".to_string(),
            }));
            let cancel = Arc::new(AtomicBool::new(false));
            let (tx, rx) = mpsc::channel();
            let prog_clone = Arc::clone(&progress);
            let cancel_clone = Arc::clone(&cancel);

            std::thread::spawn(move || {
                let res = run_fea_job_with_progress(&input, Some(&prog_clone), Some(&cancel_clone));
                let _ = tx.send(res);
            });

            *self = Self::Running {
                progress,
                cancel,
                rx,
            };
            Ok(())
        }

        pub fn cancel(&mut self) {
            if let Self::Running { cancel, .. } = self {
                cancel.store(true, Ordering::Relaxed);
            }
            *self = Self::Idle;
        }

        pub fn poll(&mut self) -> FeaJobPoll {
            let Self::Running { progress, rx, .. } = self else {
                return FeaJobPoll::Idle;
            };
            match rx.try_recv() {
                Ok(Ok(out)) => {
                    *self = Self::Idle;
                    FeaJobPoll::Done(out)
                }
                Ok(Err(err)) => {
                    *self = Self::Idle;
                    FeaJobPoll::Failed(err.to_string())
                }
                Err(mpsc::TryRecvError::Empty) => {
                    let prog = progress
                        .lock()
                        .map(|g| g.clone())
                        .unwrap_or_else(|_| JobProgress {
                            phase: "Solving Macro-FEA".to_string(),
                            fraction: 0.5,
                            detail: String::new(),
                        });
                    FeaJobPoll::Running(prog)
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    *self = Self::Idle;
                    FeaJobPoll::Failed("Native FEA worker terminated unexpectedly".to_string())
                }
            }
        }
    }

    fn update_prog(
        prog: Option<&Arc<Mutex<JobProgress>>>,
        phase: &str,
        fraction: f32,
        detail: &str,
    ) {
        if let Some(p) = prog {
            if let Ok(mut g) = p.lock() {
                g.phase = phase.to_string();
                g.fraction = fraction;
                g.detail = detail.to_string();
            }
        }
    }

    /// Runs the complete native 3D biomechanical FEA pipeline (extrude -> 3 load cases -> optimize).
    pub fn run_fea_job(input: &FeaJobInput) -> OpResult<FeaJobOutput> {
        run_fea_job_with_progress(input, None, None)
    }

    fn run_fea_job_with_progress(
        input: &FeaJobInput,
        progress: Option<&Arc<Mutex<JobProgress>>>,
        cancel: Option<&Arc<AtomicBool>>,
    ) -> OpResult<FeaJobOutput> {
        let t0 = Instant::now();
        let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));

        update_prog(
            progress,
            "Building Coarse FEA Mesh",
            0.12,
            "Sampling rectified limb & extruding radial Tet4 layers",
        );

        let fea_coupled = if input.limb_mesh.vertices.len() <= 350 {
            input.coupled_sdfs.clone()
        } else {
            let coarse_limb = resample_coarse_limb_mesh(
                &input.limb_mesh,
                &input.coupled_sdfs.limb_sdf,
            )?;
            build_coupled_liner_socket_sdfs(
                &coarse_limb,
                input.liner_thickness_mm,
                &input.coupled_sdfs.interface,
            )?
        };

        let (bmin, bmax) = fea_coupled.limb_sdf.bounds();
        let proximal_trim_z_mm = match input.device_kind {
            crate::state::DeviceKind::Transtibial => Some(5.0),
            _ if bmin.z < 5.0 && bmax.z > 10.0 => Some(5.0),
            _ => Some(bmin.z + 0.78 * (bmax.z - bmin.z)),
        };

        let liner = extrude_coupled_liner(
            &fea_coupled,
            &RadialExtrusionConfig {
                num_layers: 2,
                proximal_trim_z_mm,
                ..Default::default()
            },
        )?;
        if is_cancelled() {
            return Err(OpError::InvalidGeometry("Biomechanical FEA cancelled".to_string()));
        }

        let winkler_base =
            WinklerFoundation::from_landmarks(&liner, &input.landmarks, &WinklerConfig::default())?;

        let filament = match input.liner_material {
            LinerMaterialProfile::Tpu85A => TpuFilament::Tpu85A,
            LinerMaterialProfile::Tpu95A => TpuFilament::Tpu95A,
        };
        let baseline_mat = NeoHookeanMaterial::new(
            filament.base_youngs_modulus_mpa(),
            filament.base_poissons_ratio(),
        )?;

        let mut load_cfg = ClinicalLoadCasesConfig::default();
        load_cfg.stance.calibration_iterations = 6;

        update_prog(
            progress,
            "Solving Baseline Load Cases",
            0.35,
            "Running Stance, -5% Shrinkage, and +5% Swelling on uniform TPU",
        );
        let baseline = solve_baseline_uniform_cases(
            &liner,
            baseline_mat,
            &winkler_base,
            Arc::new(fea_coupled.socket_inner_sdf.clone()),
            &load_cfg,
            input.seed,
        )?;
        if is_cancelled() {
            return Err(OpError::InvalidGeometry("Biomechanical FEA cancelled".to_string()));
        }

        update_prog(
            progress,
            "Optimizing Multi-Topology Field",
            0.70,
            "Inverting P(x) & V(x) via op-rve and verifying stance pressure relief",
        );
        let opt_cfg = OptimizerConfig {
            filament,
            bony_relief_softness: input.bony_relief_softness,
            volume_swing_accommodation: input.volume_swing_accommodation,
            blend_spec: input.blend_spec,
            min_relative_density: input.blend_spec.min_relative_density,
            max_relative_density: input.blend_spec.max_relative_density,
            density_overrides: input.density_overrides.clone(),
            verify_volume_swing: false,
            ..OptimizerConfig::default()
        };
        let plan = optimize_liner_from_load_cases(
            &liner,
            &winkler_base,
            Arc::new(fea_coupled.socket_inner_sdf.clone()),
            baseline,
            &load_cfg,
            &opt_cfg,
            input.seed,
        )?;
        if is_cancelled() {
            return Err(OpError::InvalidGeometry("Biomechanical FEA cancelled".to_string()));
        }

        let (crest_base, crest_opt, crest_red) = plan
            .landmark_pressure_comparison(input.landmarks.tibial_crest, 35.0)
            .unwrap_or((
                plan.baseline_peak_pressure_mpa,
                plan.optimized_peak_pressure_mpa,
                plan.peak_pressure_reduction_fraction,
            ));
        let (gain_fib_base, gain_fib_opt) = if let Some(ref gain) = plan.optimized_volume_gain {
            (
                plan.baseline_load_cases
                    .volume_gain
                    .pressure_field
                    .eval(input.landmarks.fibular_head),
                gain.pressure_field.eval(input.landmarks.fibular_head),
            )
        } else {
            (0.0, 0.0)
        };

        let summary = FeaOptimizationSummary {
            source_label: format!("Native 3D Macro-FEA ({})", filament.label()),
            baseline_peak_pressure_mpa: plan.baseline_peak_pressure_mpa,
            optimized_peak_pressure_mpa: plan.optimized_peak_pressure_mpa,
            baseline_crest_pressure_mpa: crest_base,
            optimized_crest_pressure_mpa: crest_opt,
            baseline_gain_fibular_pressure_mpa: gain_fib_base,
            optimized_gain_fibular_pressure_mpa: gain_fib_opt,
            peak_pressure_reduction_pct: plan.peak_pressure_reduction_fraction * 100.0,
            crest_pressure_reduction_pct: crest_red * 100.0,
            solve_time_secs: t0.elapsed().as_secs_f64(),
            node_count: liner.fem_mesh.num_nodes(),
            element_count: liner.fem_mesh.num_elements(),
            is_precomputed_demo: false,
        };

        update_prog(progress, "FEA Complete", 1.0, "Optimized pressure & density fields ready");
        Ok(FeaJobOutput {
            summary,
            plan: Arc::new(plan),
        })
    }

    /// Resamples an arbitrary watertight limb mesh onto a coarse (`~254`-vertex) watertight
    /// surface grid via radial ray-bisection against `limb_sdf` for `< 15s` macro-FEA.
    fn resample_coarse_limb_mesh(mesh: &TriMesh, limb_sdf: &dyn ScalarField) -> OpResult<TriMesh> {
        let (bmin, bmax) = mesh.bounds();
        let dz = (bmax.z - bmin.z).max(10.0);
        let span_xy = (bmax.x - bmin.x).max(bmax.y - bmin.y).max(20.0);
        let n_rings = 12usize;
        let n_sectors = 16usize;

        let slice_center = |z: f64| -> (f64, f64) {
            let band = (dz / 8.0).max(8.0);
            let mut w_sum = 0.0_f64;
            let mut sx = 0.0_f64;
            let mut sy = 0.0_f64;
            for v in &mesh.vertices {
                let t = (v.z - z) / band;
                let w = (-0.5 * t * t).exp();
                w_sum += w;
                sx += w * v.x;
                sy += w * v.y;
            }
            if w_sum > 1e-12 {
                (sx / w_sum, sy / w_sum)
            } else {
                (0.5 * (bmin.x + bmax.x), 0.5 * (bmin.y + bmax.y))
            }
        };

        let find_z_cap = |cx: f64, cy: f64, z_inside: f64, z_outside: f64| -> f64 {
            let mut lo = z_inside;
            let mut hi = z_outside;
            for _ in 0..18 {
                let mid = 0.5 * (lo + hi);
                if limb_sdf.eval(Point3::new(cx, cy, mid)) <= 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        };

        let (cx_bot, cy_bot) = slice_center(bmin.z + 0.08 * dz);
        let (cx_top, cy_top) = slice_center(bmax.z - 0.08 * dz);
        let z_mid = 0.5 * (bmin.z + bmax.z);
        let z_bot = find_z_cap(cx_bot, cy_bot, z_mid, bmin.z - 8.0);
        let z_top = find_z_cap(cx_top, cy_top, z_mid, bmax.z + 8.0);
        let z_span = (z_top - z_bot).max(10.0);

        let mut vertices = Vec::with_capacity(n_rings * n_sectors + 2);
        let distal_idx = 0usize;
        vertices.push(Vec3::new(cx_bot, cy_bot, z_bot));

        for r_idx in 0..n_rings {
            let frac = (r_idx as f64 + 0.8) / (n_rings as f64 + 0.6);
            let z = z_bot + frac * z_span;
            let (cx, cy) = slice_center(z);
            for s_idx in 0..n_sectors {
                let theta = TAU * (s_idx as f64) / (n_sectors as f64);
                let dx = theta.cos();
                let dy = theta.sin();

                let mut r_in = 0.5_f64;
                let mut r_out = 2.0_f64;
                let r_max = span_xy * 1.15;
                while r_out < r_max {
                    let v = limb_sdf.eval(Point3::new(cx + r_out * dx, cy + r_out * dy, z));
                    if v <= 0.0 {
                        r_in = r_out;
                    } else if r_out > r_in + 1.0 && v > 0.0 {
                        break;
                    }
                    r_out += 3.5;
                }
                for _ in 0..16 {
                    let mid = 0.5 * (r_in + r_out);
                    if limb_sdf.eval(Point3::new(cx + mid * dx, cy + mid * dy, z)) <= 0.0 {
                        r_in = mid;
                    } else {
                        r_out = mid;
                    }
                }
                let r_surf = 0.5 * (r_in + r_out);
                vertices.push(Vec3::new(cx + r_surf * dx, cy + r_surf * dy, z));
            }
        }

        let proximal_idx = vertices.len();
        vertices.push(Vec3::new(cx_top, cy_top, z_top));

        let mut faces: Vec<Tri> = Vec::with_capacity(2 * n_rings * n_sectors);
        // Distal cap fan (normal pointing -Z).
        for s in 0..n_sectors {
            let s_next = (s + 1) % n_sectors;
            faces.push([distal_idx, 1 + s_next, 1 + s]);
        }
        // Cylindrical side strips (outward CCW).
        for r in 0..(n_rings - 1) {
            let row0 = 1 + r * n_sectors;
            let row1 = 1 + (r + 1) * n_sectors;
            for s in 0..n_sectors {
                let s_next = (s + 1) % n_sectors;
                let a = row0 + s;
                let b = row0 + s_next;
                let c = row1 + s_next;
                let d = row1 + s;
                faces.push([a, b, c]);
                faces.push([a, c, d]);
            }
        }
        // Proximal cap fan (normal pointing +Z).
        let top_row = 1 + (n_rings - 1) * n_sectors;
        for s in 0..n_sectors {
            let s_next = (s + 1) % n_sectors;
            faces.push([proximal_idx, top_row + s, top_row + s_next]);
        }

        let mut coarse = TriMesh::new(vertices, faces);
        if coarse.signed_volume() < 0.0 {
            for f in &mut coarse.faces {
                f.swap(1, 2);
            }
        }
        coarse.ensure_watertight_manifold()?;
        Ok(coarse)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native_fea::{run_fea_job, FeaJobOutput, FeaJobPoll, FeaJobRunner};

/// Platform-unified job coordinator: `std::thread` on native, time-sliced `<= 8 ms/frame` on WASM.
#[derive(Default)]
pub enum JobRunner {
    #[default]
    Idle,
    #[cfg(not(target_arch = "wasm32"))]
    Native(native_worker::NativeWorkerHandle),
    TimeSliced {
        runner: Box<TimeSlicedRunner>,
        mesher_cfg: MesherConfig,
    },
}

impl JobRunner {
    /// Returns `true` when a background or time-sliced meshing job is currently active.
    pub fn is_running(&self) -> bool {
        !matches!(self, Self::Idle)
    }

    /// Launches the platform-appropriate meshing pipeline (`std::thread` native, time-sliced WASM).
    pub fn start(&mut self, input: LatticeJobInput) -> OpResult<()> {
        if self.is_running() {
            return Err(OpError::InvalidParameter {
                name: "job_runner".to_string(),
                reason: "a meshing job is already active".to_string(),
            });
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            *self = Self::Native(native_worker::NativeWorkerHandle::spawn(input));
            Ok(())
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.start_time_sliced(&input, true)
        }
    }

    /// Explicitly launches the time-sliced `<= 8 ms/frame` runner (used on WASM and in tests).
    pub fn start_time_sliced(&mut self, input: &LatticeJobInput, is_preview: bool) -> OpResult<()> {
        if self.is_running() {
            return Err(OpError::InvalidParameter {
                name: "job_runner".to_string(),
                reason: "a meshing job is already active".to_string(),
            });
        }
        let voxel_mm = if is_preview {
            input.advanced.wasm_preview_voxel_mm
        } else {
            input.advanced.native_voxel_mm
        };
        let mesher_cfg = MesherConfig::with_voxel_size(voxel_mm)?;
        let runner = Box::new(TimeSlicedRunner::start(input, is_preview)?);
        *self = Self::TimeSliced { runner, mesher_cfg };
        Ok(())
    }

    /// Cancels an active job and resets the runner to `Idle`.
    pub fn cancel(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Self::Native(handle) = self {
            handle.cancel();
        }
        *self = Self::Idle;
    }

    /// Polls progress or advances one time-sliced frame budget (`<= 8 ms`).
    pub fn poll(&mut self) -> JobPoll {
        match self {
            Self::Idle => JobPoll::Idle,
            #[cfg(not(target_arch = "wasm32"))]
            Self::Native(handle) => {
                let res = handle.poll();
                if matches!(res, JobPoll::Done(_) | JobPoll::Failed(_)) {
                    *self = Self::Idle;
                }
                res
            }
            Self::TimeSliced { runner, mesher_cfg } => {
                let cfg = *mesher_cfg;
                match runner.step_frame(cfg) {
                    Ok(poll @ JobPoll::Running(_)) => poll,
                    Ok(poll @ JobPoll::Done(_)) => {
                        *self = Self::Idle;
                        poll
                    }
                    Ok(JobPoll::Idle) => {
                        *self = Self::Idle;
                        JobPoll::Idle
                    }
                    Ok(JobPoll::Failed(e)) => {
                        *self = Self::Idle;
                        JobPoll::Failed(e)
                    }
                    Err(err) => {
                        *self = Self::Idle;
                        JobPoll::Failed(err.to_string())
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::ClinicianState;

    #[test]
    fn time_sliced_mesher_job_completes_across_multiple_bounded_frames() {
        let mut state = ClinicianState::new();
        state.params.include_rigid_socket = false;
        state.params.liner_skin_mode = LinerSkinOption::WashableOpenCell;
        state.params.advanced.wasm_preview_voxel_mm = 3.0;
        state.params.advanced.sdf_grid_pitch_mm = 4.0;
        state.params.advanced.frame_budget_ms = 2.0;
        state.params.advanced.wasm_cells_per_slice = 2;

        // Use a lighter synthetic TT limb mesh (20x24) so debug-mode BVH sampling runs in seconds.
        let tt = op_rectify::generate_transtibial_limb(160.0, 52.0, 34.0, 35.0, false, false, 20, 24, 42)
            .unwrap();
        let stl = op_core::try_write_binary_stl_bytes(&tt.mesh, "tt test").unwrap();
        state.load_stl_bytes("tt_patch.stl", &stl).unwrap();
        state.apply_rectification().unwrap();
        let mut input = state.build_lattice_job_input().unwrap();
        // Keep axial span >= 40 mm so distal keyway + proximal retention brim clear cleanly.
        let distal_z = input.landmarks.distal_end.map(|p| p.z).unwrap_or(input.z_min_mm);
        input.z_min_mm = distal_z - 8.0;
        input.z_max_mm = distal_z + 36.0;

        let mut runner = JobRunner::Idle;
        runner.start_time_sliced(&input, true).unwrap();

        let mut frames = 0usize;
        let mut last_frac = -1.0_f32;
        let output = loop {
            frames += 1;
            let t0 = Instant::now();
            match runner.poll() {
                JobPoll::Running(prog) => {
                    let frame_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    assert!(
                        prog.fraction >= last_frac - 1e-6,
                        "progress went backwards: {} < {}",
                        prog.fraction,
                        last_frac
                    );
                    last_frac = prog.fraction;
                    assert!(frame_ms < 250.0, "single slice stalled for {frame_ms} ms");
                }
                JobPoll::Done(out) => break out,
                JobPoll::Failed(err) => panic!("time-sliced job failed: {err}"),
                JobPoll::Idle => panic!("runner became idle unexpectedly"),
            }
            assert!(frames < 5000, "time-sliced job exceeded safety slice cap");
        };

        assert!(frames > 1, "expected multi-frame slicing, got {frames} frame(s)");
        assert!(!runner.is_running());
        output.liner_mesh.ensure_watertight_manifold().unwrap();
        assert!(output.liner_mesh.signed_volume() > 0.0);
    }
}
