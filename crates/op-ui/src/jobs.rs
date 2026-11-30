//! Asynchronous background meshing on native (`std::thread`) and non-blocking
//! time-sliced frame-budgeted meshing (`<= 8 ms/frame`) on WASM using `MesherJob::step_budget`.

use std::sync::Arc;

use nalgebra::Point3;
use op_core::{OpError, OpResult, TriMesh};
use op_lattice::{
    BlendedLatticeField, ClinicalHeuristicField, HygieneSkinConfig, HygieneSkinLiner,
    MatedLinerField, MatingFeatureConfig, MesherConfig, MesherJob, MesherStep,
    RigidSocketConfig, RigidSocketField,
};
use op_rectify::SdfGrid;
use web_time::Instant;

use crate::state::{LatticeJobInput, LinerSkinOption};

type LinerGridField = MatedLinerField<
    Arc<SdfGrid>,
    BlendedLatticeField<
        op_lattice::ClinicalTopologyWeights,
        op_lattice::ClinicalDensityField,
    >,
>;
type SocketGridField = RigidSocketField<Arc<SdfGrid>>;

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

struct PreparedFields {
    bounds_min: Point3<f64>,
    bounds_max: Point3<f64>,
    liner_field: LinerGridField,
    socket_field: Option<(SocketGridField, Point3<f64>, Point3<f64>)>,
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

    let heuristic = ClinicalHeuristicField::new(
        input.landmarks.clone(),
        input.heuristic_config.clone(),
    )?;
    let blended = heuristic.build_blended_lattice()?;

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
    let liner_field = MatedLinerField::new(hygiene_liner, mating_cfg.clone())?;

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
        let field = RigidSocketField::new(Arc::clone(&limb_grid), socket_cfg)?;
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

type PendingSocket = (SocketGridField, Point3<f64>, Point3<f64>);

enum TimeSlicedStage {
    MeshingLiner {
        liner_job: Box<MesherJob<LinerGridField>>,
        pending_socket: Option<Box<PendingSocket>>,
    },
    MeshingSocket {
        liner_mesh: TriMesh,
        socket_job: Box<MesherJob<SocketGridField>>,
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

    use op_lattice::mesh_field;

    use super::*;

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
            set_prog(
                progress,
                "Meshing Rigid Socket (JIT + Rayon)",
                0.65,
                &format!("Resolution {:.2} mm", prep.mesher_cfg.voxel_size_mm),
            );
            Some(mesh_field(&sock_field, smin, smax, prep.mesher_cfg)?)
        } else {
            None
        };

        set_prog(progress, "Completed", 1.0, "Watertight meshes ready");
        Ok(LatticeJobOutput {
            liner_mesh,
            socket_mesh,
            total_slices: 1,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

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
