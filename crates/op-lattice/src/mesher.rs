//! Dual-target interval-pruned octree mesher supporting native parallel (`rayon` + `fidget::jit`)
//! high-resolution extraction (`0.4-0.5 mm`) and resumable chunked WASM VM preview extraction
//! (`MesherJob::step_budget` at `1.5-2.5 mm`).
//!
//! Uses brick-aligned conservative interval octree pruning paired with a consistent 6-tetrahedron
//! Kuhn Marching Tetrahedra decomposition, guaranteeing watertight 2-manifold triangle meshes
//! with deterministic vertex/face ordering and zero T-junction cracks.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::mem;
use std::sync::Arc;

use nalgebra::{Point3, Vector3};
use op_core::{validate_aabb, IntervalField, OpError, OpResult, ScalarField, Tri, TriMesh, Vec3};
use serde::{Deserialize, Serialize};

#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
use rayon::prelude::*;

use crate::blend::{BlendedLatticeField, TopologyWeightField};
use crate::bridge::{
    classify_interval, smooth_max, smooth_min, AxialZSlab, CellClass, FidgetIntervalField,
    IntervalDifference, IntervalIntersection, IntervalSmoothIntersection, IntervalSmoothUnion,
    IntervalUnion, LatticeBridge, ShellRegion, UniformShellRegion,
};
use crate::hygiene_skin::HygieneSkinLiner;

#[derive(Default, Clone)]
struct FxU64Hasher(u64);

impl Hasher for FxU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ (b as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FastU64Map<V> = HashMap<u64, V, BuildHasherDefault<FxU64Hasher>>;

/// Interval field supporting SIMD/chunked batch evaluation for fast octree brick extraction.
pub trait BatchIntervalField: IntervalField {
    /// Evaluates `points` in order, overwriting `out` with one scalar SDF value per point.
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()>;
}

/// Adapter exposing any [`IntervalField`] reference as a [`BatchIntervalField`].
#[derive(Debug, Clone, Copy)]
pub struct ScalarBatchAdapter<'a, F: ?Sized>(pub &'a F);

impl<F: ScalarField + ?Sized> ScalarField for ScalarBatchAdapter<'_, F> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.0.eval(p)
    }
}

impl<F: IntervalField + ?Sized> IntervalField for ScalarBatchAdapter<'_, F> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        self.0.eval_interval(min, max)
    }
}

impl<F: IntervalField + ?Sized> BatchIntervalField for ScalarBatchAdapter<'_, F> {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        out.clear();
        out.reserve(points.len());
        for (i, &p) in points.iter().enumerate() {
            let v = self.0.eval(p);
            if !v.is_finite() {
                return Err(OpError::SdfError(format!(
                    "non-finite SDF sample at batch index {i}: {v}"
                )));
            }
            out.push(v);
        }
        Ok(())
    }
}

/// Owned adapter exposing any [`IntervalField`] as a `'static` [`BatchIntervalField`] for [`MesherJob`].
#[derive(Debug, Clone)]
pub struct OwnedBatchAdapter<F>(pub F);

impl<F: ScalarField> ScalarField for OwnedBatchAdapter<F> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.0.eval(p)
    }
}

impl<F: IntervalField> IntervalField for OwnedBatchAdapter<F> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        self.0.eval_interval(min, max)
    }
}

impl<F: IntervalField> BatchIntervalField for OwnedBatchAdapter<F> {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        ScalarBatchAdapter(&self.0).eval_batch_into(points, out)
    }
}

impl<T: BatchIntervalField + ?Sized> BatchIntervalField for Arc<T> {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        (**self).eval_batch_into(points, out)
    }
}

impl<T: BatchIntervalField + ?Sized> BatchIntervalField for Box<T> {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        (**self).eval_batch_into(points, out)
    }
}

impl BatchIntervalField for FidgetIntervalField {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        *out = self.eval_batch(points)?;
        Ok(())
    }
}

impl<W: TopologyWeightField, D: IntervalField> BatchIntervalField for BlendedLatticeField<W, D> {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        *out = self.eval_batch(points)?;
        Ok(())
    }
}

impl<F: IntervalField> BatchIntervalField for UniformShellRegion<F> {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        ScalarBatchAdapter(self).eval_batch_into(points, out)
    }
}

impl<L: IntervalField, O: IntervalField> BatchIntervalField for ShellRegion<L, O> {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        ScalarBatchAdapter(self).eval_batch_into(points, out)
    }
}

impl BatchIntervalField for AxialZSlab {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        ScalarBatchAdapter(self).eval_batch_into(points, out)
    }
}

impl<A: BatchIntervalField, B: BatchIntervalField> BatchIntervalField
    for IntervalIntersection<A, B>
{
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        let mut b_vals = Vec::with_capacity(points.len());
        self.a.eval_batch_into(points, out)?;
        self.b.eval_batch_into(points, &mut b_vals)?;
        for (a, b) in out.iter_mut().zip(b_vals) {
            *a = (*a).max(b);
        }
        Ok(())
    }
}

impl<A: BatchIntervalField, B: BatchIntervalField> BatchIntervalField for IntervalUnion<A, B> {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        let mut b_vals = Vec::with_capacity(points.len());
        self.a.eval_batch_into(points, out)?;
        self.b.eval_batch_into(points, &mut b_vals)?;
        for (a, b) in out.iter_mut().zip(b_vals) {
            *a = (*a).min(b);
        }
        Ok(())
    }
}

impl<A: BatchIntervalField, B: BatchIntervalField> BatchIntervalField
    for IntervalDifference<A, B>
{
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        let mut b_vals = Vec::with_capacity(points.len());
        self.a.eval_batch_into(points, out)?;
        self.b.eval_batch_into(points, &mut b_vals)?;
        for (a, b) in out.iter_mut().zip(b_vals) {
            *a = (*a).max(-b);
        }
        Ok(())
    }
}

impl<A: BatchIntervalField, B: BatchIntervalField> BatchIntervalField
    for IntervalSmoothUnion<A, B>
{
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        let mut b_vals = Vec::with_capacity(points.len());
        self.a_field().eval_batch_into(points, out)?;
        self.b_field().eval_batch_into(points, &mut b_vals)?;
        let k = self.k_mm();
        for (a, b) in out.iter_mut().zip(b_vals) {
            *a = smooth_min(*a, b, k);
        }
        Ok(())
    }
}

impl<A: BatchIntervalField, B: BatchIntervalField> BatchIntervalField
    for IntervalSmoothIntersection<A, B>
{
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        let mut b_vals = Vec::with_capacity(points.len());
        self.a_field().eval_batch_into(points, out)?;
        self.b_field().eval_batch_into(points, &mut b_vals)?;
        let k = self.k_mm();
        for (a, b) in out.iter_mut().zip(b_vals) {
            *a = smooth_max(*a, b, k);
        }
        Ok(())
    }
}

trait SmoothPairExt<A, B> {
    fn a_field(&self) -> &A;
    fn b_field(&self) -> &B;
}

impl<A, B> SmoothPairExt<A, B> for IntervalSmoothUnion<A, B> {
    #[inline]
    fn a_field(&self) -> &A {
        self.a()
    }
    #[inline]
    fn b_field(&self) -> &B {
        self.b()
    }
}

impl<A, B> SmoothPairExt<A, B> for IntervalSmoothIntersection<A, B> {
    #[inline]
    fn a_field(&self) -> &A {
        self.a()
    }
    #[inline]
    fn b_field(&self) -> &B {
        self.b()
    }
}

impl<S: IntervalField, L: BatchIntervalField> BatchIntervalField for LatticeBridge<S, L> {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        out.clear();
        out.resize(points.len(), 0.0);

        let mut active_indices = Vec::new();
        let mut active_points = Vec::new();
        for (i, &p) in points.iter().enumerate() {
            let mut env = self.shell().eval(p);
            if let Some(slab) = self.z_slab() {
                env = env.max(slab.eval(p));
            }
            if !env.is_finite() {
                return Err(OpError::SdfError(format!(
                    "non-finite shell SDF in LatticeBridge at {p:?}"
                )));
            }
            out[i] = env;
            if env <= 0.0 {
                active_indices.push(i);
                active_points.push(p);
            }
        }

        if !active_points.is_empty() {
            let mut lat_vals = Vec::with_capacity(active_points.len());
            self.lattice().eval_batch_into(&active_points, &mut lat_vals)?;
            for (idx, lat) in active_indices.into_iter().zip(lat_vals) {
                out[idx] = out[idx].max(lat);
            }
        }
        Ok(())
    }
}

impl<S: IntervalField, L: BatchIntervalField> BatchIntervalField for HygieneSkinLiner<S, L> {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        out.clear();
        out.resize(points.len(), 0.0);

        let mut active_indices = Vec::new();
        let mut active_points = Vec::new();
        let mut active_limb_d = Vec::new();

        for (i, &p) in points.iter().enumerate() {
            let d = self.limb_sdf().eval(p);
            if !d.is_finite() {
                return Err(OpError::SdfError(format!(
                    "non-finite limb SDF in HygieneSkinLiner at {p:?}"
                )));
            }
            if let Some(outside) = self.quick_outside_bound(p, d) {
                out[i] = outside;
            } else {
                active_indices.push(i);
                active_points.push(p);
                active_limb_d.push(d);
            }
        }

        if !active_points.is_empty() {
            let mut lat_vals = Vec::with_capacity(active_points.len());
            self.lattice().eval_batch_into(&active_points, &mut lat_vals)?;
            for ((idx, d), lat) in active_indices
                .into_iter()
                .zip(active_limb_d)
                .zip(lat_vals)
            {
                out[idx] = self.combine_with_limb_and_lattice(points[idx], d, lat);
            }
        }
        Ok(())
    }
}

/// Configuration parameters for dual-target interval-pruned octree meshing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MesherConfig {
    /// Leaf voxel size in millimeters (`0.4-0.5 mm` native, `1.5-2.5 mm` WASM preview).
    pub voxel_size_mm: f64,
    /// Padding added outside `[bounds_min, bounds_max]` (`mm`) so boundary corners stay outside solid.
    pub bounds_padding_mm: f64,
    /// Leaf octree brick width in voxels (`2..=16`, default `4` -> `5x5x5 = 125` corner evaluations).
    pub brick_voxels: usize,
    /// Edge interpolation clamp margin `t in [min_edge_t, 1 - min_edge_t]` preventing zero-area triangles.
    pub min_edge_t: f64,
}

impl Default for MesherConfig {
    fn default() -> Self {
        Self::native_high_res()
    }
}

impl MesherConfig {
    /// High-resolution native FFF meshing configuration (`0.5 mm`).
    pub const fn native_high_res() -> Self {
        Self {
            voxel_size_mm: 0.5,
            bounds_padding_mm: 1.5,
            brick_voxels: 4,
            min_edge_t: 1e-4,
        }
    }

    /// Fast browser/WASM preview configuration (`2.0 mm`).
    pub const fn wasm_preview() -> Self {
        Self {
            voxel_size_mm: 2.0,
            bounds_padding_mm: 4.0,
            brick_voxels: 4,
            min_edge_t: 1e-4,
        }
    }

    /// Creates a custom configuration with automatic `2.5 * voxel_size_mm` bounds padding.
    pub fn with_voxel_size(voxel_size_mm: f64) -> OpResult<Self> {
        let cfg = Self {
            voxel_size_mm,
            bounds_padding_mm: 2.5 * voxel_size_mm,
            brick_voxels: 4,
            min_edge_t: 1e-4,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates voxel resolution, padding, brick size, and edge clamp parameters.
    pub fn validate(&self) -> OpResult<()> {
        if !self.voxel_size_mm.is_finite() || self.voxel_size_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "voxel_size_mm",
                "mesher voxel_size_mm must be finite and > 0 mm",
            ));
        }
        if !self.bounds_padding_mm.is_finite() || self.bounds_padding_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "bounds_padding_mm",
                "mesher bounds_padding_mm must be finite and >= 0 mm",
            ));
        }
        if !(2..=16).contains(&self.brick_voxels) {
            return Err(OpError::invalid_parameter(
                "brick_voxels",
                "mesher brick_voxels must be within [2, 16]",
            ));
        }
        if !self.min_edge_t.is_finite() || self.min_edge_t <= 0.0 || self.min_edge_t >= 0.25 {
            return Err(OpError::invalid_parameter(
                "min_edge_t",
                "mesher min_edge_t must be finite and within (0.0, 0.25)",
            ));
        }
        Ok(())
    }
}

/// Execution phase of a [`MesherJob`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MesherPhase {
    PruningOctree,
    ExtractingBricks,
    Completed,
}

/// Progress snapshot reported by [`MesherJob::progress`] and [`MesherStep::InProgress`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MesherProgress {
    pub phase: MesherPhase,
    pub octree_nodes_visited: usize,
    pub active_bricks_total: usize,
    pub active_bricks_done: usize,
    pub fraction_complete: f64,
}

/// Output of a single bounded [`MesherJob::step_budget`] increment.
#[derive(Debug, Clone)]
pub enum MesherStep {
    /// More work remains; call `step_budget` again on the next frame/tick.
    InProgress(MesherProgress),
    /// Meshing completed cleanly and produced a validated [`TriMesh`].
    Done(TriMesh),
}

#[derive(Debug, Clone, Copy)]
struct GridLayout {
    origin: Point3<f64>,
    h: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    brick: usize,
    bx_cnt: usize,
    by_cnt: usize,
    bz_cnt: usize,
    root_pow2: usize,
}

impl GridLayout {
    fn from_bounds(
        bounds_min: Point3<f64>,
        bounds_max: Point3<f64>,
        config: &MesherConfig,
    ) -> OpResult<Self> {
        validate_aabb(bounds_min, bounds_max)?;
        config.validate()?;

        let h = config.voxel_size_mm;
        let pad = config.bounds_padding_mm;
        let origin = bounds_min - Vector3::new(pad, pad, pad);
        let span = (bounds_max - bounds_min) + Vector3::new(2.0 * pad, 2.0 * pad, 2.0 * pad);

        let nx = ((span.x / h).ceil() as usize).max(4);
        let ny = ((span.y / h).ceil() as usize).max(4);
        let nz = ((span.z / h).ceil() as usize).max(4);

        const MAX_AXIS_VOXELS: usize = (1 << 20) - 2;
        if nx > MAX_AXIS_VOXELS || ny > MAX_AXIS_VOXELS || nz > MAX_AXIS_VOXELS {
            return Err(OpError::invalid_parameter(
                "voxel_size_mm",
                format!("grid dimensions ({nx}, {ny}, {nz}) exceed 20-bit edge key limit"),
            ));
        }

        let brick = config.brick_voxels;
        let bx_cnt = nx.div_ceil(brick);
        let by_cnt = ny.div_ceil(brick);
        let bz_cnt = nz.div_ceil(brick);
        let root_pow2 = bx_cnt.max(by_cnt).max(bz_cnt).next_power_of_two();

        Ok(Self {
            origin,
            h,
            nx,
            ny,
            nz,
            brick,
            bx_cnt,
            by_cnt,
            bz_cnt,
            root_pow2,
        })
    }

    #[inline]
    fn node_aabb(&self, bx0: usize, by0: usize, bz0: usize, size_bricks: usize) -> (Point3<f64>, Point3<f64>) {
        let vx0 = bx0 * self.brick;
        let vy0 = by0 * self.brick;
        let vz0 = bz0 * self.brick;
        let vx1 = ((bx0 + size_bricks) * self.brick).min(self.nx);
        let vy1 = ((by0 + size_bricks) * self.brick).min(self.ny);
        let vz1 = ((bz0 + size_bricks) * self.brick).min(self.nz);
        (
            Point3::new(
                self.origin.x + vx0 as f64 * self.h,
                self.origin.y + vy0 as f64 * self.h,
                self.origin.z + vz0 as f64 * self.h,
            ),
            Point3::new(
                self.origin.x + vx1 as f64 * self.h,
                self.origin.y + vy1 as f64 * self.h,
                self.origin.z + vz1 as f64 * self.h,
            ),
        )
    }
}

/// Resumable, frame-budgeted octree mesher job designed for non-blocking WASM preview
/// (`MesherJob::step_budget(max_cells)`) and sequential/parallel completion.
pub struct MesherJob<F> {
    field: F,
    config: MesherConfig,
    layout: GridLayout,
    octree_stack: Vec<(usize, usize, usize, usize)>,
    octree_nodes_visited: usize,
    pending_bricks: Vec<(usize, usize, usize)>,
    next_brick_idx: usize,
    edge_to_vertex: FastU64Map<usize>,
    vertices: Vec<Vec3>,
    faces: Vec<Tri>,
    scratch_pts: Vec<Point3<f64>>,
    scratch_vals: Vec<f64>,
    completed: bool,
}

impl<F: BatchIntervalField> MesherJob<F> {
    /// Initializes a new resumable octree meshing job over `[bounds_min, bounds_max]`.
    pub fn new(
        field: F,
        bounds_min: Point3<f64>,
        bounds_max: Point3<f64>,
        config: MesherConfig,
    ) -> OpResult<Self> {
        let layout = GridLayout::from_bounds(bounds_min, bounds_max, &config)?;
        Ok(Self {
            field,
            config,
            layout,
            octree_stack: vec![(0, 0, 0, layout.root_pow2)],
            octree_nodes_visited: 0,
            pending_bricks: Vec::new(),
            next_brick_idx: 0,
            edge_to_vertex: FastU64Map::default(),
            vertices: Vec::new(),
            faces: Vec::new(),
            scratch_pts: Vec::new(),
            scratch_vals: Vec::new(),
            completed: false,
        })
    }

    /// Returns current meshing progress (`fraction_complete` in `[0.0, 1.0]`).
    pub fn progress(&self) -> MesherProgress {
        if self.completed {
            return MesherProgress {
                phase: MesherPhase::Completed,
                octree_nodes_visited: self.octree_nodes_visited,
                active_bricks_total: self.pending_bricks.len(),
                active_bricks_done: self.pending_bricks.len(),
                fraction_complete: 1.0,
            };
        }
        if !self.octree_stack.is_empty() {
            // Pruning occupies the initial 0.0..0.15 progress band.
            let est_frac = (self.octree_nodes_visited as f64
                / (self.octree_nodes_visited as f64 + self.octree_stack.len() as f64 + 8.0))
                * 0.15;
            MesherProgress {
                phase: MesherPhase::PruningOctree,
                octree_nodes_visited: self.octree_nodes_visited,
                active_bricks_total: self.pending_bricks.len(),
                active_bricks_done: 0,
                fraction_complete: est_frac.clamp(0.0, 0.15),
            }
        } else {
            let total = self.pending_bricks.len().max(1);
            let frac = 0.15 + 0.85 * (self.next_brick_idx as f64 / total as f64);
            MesherProgress {
                phase: MesherPhase::ExtractingBricks,
                octree_nodes_visited: self.octree_nodes_visited,
                active_bricks_total: self.pending_bricks.len(),
                active_bricks_done: self.next_brick_idx,
                fraction_complete: frac.clamp(0.15, 0.999),
            }
        }
    }

    /// Returns `true` once [`MesherStep::Done`] has been emitted.
    pub const fn is_done(&self) -> bool {
        self.completed
    }

    /// Advances meshing by at most `max_cells` work units (octree node checks or active bricks)
    /// so browser WASM UIs can stay strictly within per-frame latency budgets.
    pub fn step_budget(&mut self, max_cells: usize) -> OpResult<MesherStep> {
        if max_cells == 0 {
            return Err(OpError::invalid_parameter(
                "max_cells",
                "MesherJob::step_budget requires max_cells >= 1",
            ));
        }
        if self.completed {
            return Err(OpError::InvalidGeometry(
                "MesherJob has already completed".to_string(),
            ));
        }

        let mut budget = max_cells;
        while budget > 0 {
            if let Some((bx0, by0, bz0, size_bricks)) = self.octree_stack.pop() {
                budget -= 1;
                self.octree_nodes_visited += 1;

                let (nmin, nmax) = self.layout.node_aabb(bx0, by0, bz0, size_bricks);
                let (lo, hi) = self.field.eval_interval(nmin, nmax);
                if classify_interval(lo, hi)? == CellClass::Straddling {
                    if size_bricks == 1 {
                        self.pending_bricks.push((bx0, by0, bz0));
                    } else {
                        push_children_desc(&self.layout, bx0, by0, bz0, size_bricks, &mut self.octree_stack);
                    }
                }

                if self.octree_stack.is_empty() {
                    if self.pending_bricks.is_empty() {
                        return Err(OpError::InvalidGeometry(
                            "octree interval pruning found zero straddling cells inside bounds"
                                .to_string(),
                        ));
                    }
                    self.pending_bricks
                        .sort_unstable_by_key(|&(bx, by, bz)| (bz, by, bx));
                }
                continue;
            }

            if self.next_brick_idx < self.pending_bricks.len() {
                let (bx, by, bz) = self.pending_bricks[self.next_brick_idx];
                self.next_brick_idx += 1;
                budget -= 1;
                extract_brick_into_global(
                    &self.field,
                    &self.layout,
                    self.config.min_edge_t,
                    (bx, by, bz),
                    &mut self.scratch_pts,
                    &mut self.scratch_vals,
                    &mut self.edge_to_vertex,
                    &mut self.vertices,
                    &mut self.faces,
                )?;
                continue;
            }

            break;
        }

        if self.octree_stack.is_empty() && self.next_brick_idx >= self.pending_bricks.len() {
            self.completed = true;
            let verts = mem::take(&mut self.vertices);
            let faces = mem::take(&mut self.faces);
            self.edge_to_vertex.clear();
            let mesh = TriMesh::try_new(verts, faces)?;
            return Ok(MesherStep::Done(mesh));
        }

        Ok(MesherStep::InProgress(self.progress()))
    }

    /// Runs the remaining meshing work to completion.
    pub fn finish(mut self) -> OpResult<TriMesh> {
        loop {
            match self.step_budget(4096)? {
                MesherStep::InProgress(_) => {}
                MesherStep::Done(mesh) => return Ok(mesh),
            }
        }
    }
}

impl<F: IntervalField> MesherJob<OwnedBatchAdapter<F>> {
    /// Initializes a [`MesherJob`] for any generic [`IntervalField`] without requiring [`BatchIntervalField`].
    pub fn from_interval_field(
        field: F,
        bounds_min: Point3<f64>,
        bounds_max: Point3<f64>,
        config: MesherConfig,
    ) -> OpResult<Self> {
        Self::new(OwnedBatchAdapter(field), bounds_min, bounds_max, config)
    }
}

/// Meshes any [`BatchIntervalField`] over `[bounds_min, bounds_max]`.
///
/// Uses `rayon` parallel octree pruning and parallel brick extraction on native builds,
/// and deterministic single-threaded execution under `--no-default-features` / `wasm32`.
pub fn mesh_field<F: BatchIntervalField>(
    field: &F,
    bounds_min: Point3<f64>,
    bounds_max: Point3<f64>,
    config: MesherConfig,
) -> OpResult<TriMesh> {
    #[cfg(all(feature = "native", not(target_arch = "wasm32")))]
    {
        mesh_field_parallel(field, bounds_min, bounds_max, config)
    }

    #[cfg(not(all(feature = "native", not(target_arch = "wasm32"))))]
    {
        mesh_field_sequential(field, bounds_min, bounds_max, config)
    }
}

/// Meshes any [`IntervalField`] (such as `MeshSdf`, `SdfGrid`, or `ConstantField`).
pub fn mesh_interval_field<F: IntervalField + ?Sized>(
    field: &F,
    bounds_min: Point3<f64>,
    bounds_max: Point3<f64>,
    config: MesherConfig,
) -> OpResult<TriMesh> {
    let adapter = ScalarBatchAdapter(field);
    mesh_field(&adapter, bounds_min, bounds_max, config)
}

#[cfg(not(all(feature = "native", not(target_arch = "wasm32"))))]
fn mesh_field_sequential<F: BatchIntervalField>(
    field: &F,
    bounds_min: Point3<f64>,
    bounds_max: Point3<f64>,
    config: MesherConfig,
) -> OpResult<TriMesh> {
    let layout = GridLayout::from_bounds(bounds_min, bounds_max, &config)?;
    let mut stack = vec![(0usize, 0usize, 0usize, layout.root_pow2)];
    let mut active_bricks = Vec::new();
    while let Some((bx0, by0, bz0, size_bricks)) = stack.pop() {
        let (nmin, nmax) = layout.node_aabb(bx0, by0, bz0, size_bricks);
        let (lo, hi) = field.eval_interval(nmin, nmax);
        if classify_interval(lo, hi)? == CellClass::Straddling {
            if size_bricks == 1 {
                active_bricks.push((bx0, by0, bz0));
            } else {
                push_children_desc(&layout, bx0, by0, bz0, size_bricks, &mut stack);
            }
        }
    }
    if active_bricks.is_empty() {
        return Err(OpError::InvalidGeometry(
            "octree interval pruning found zero straddling cells inside bounds".to_string(),
        ));
    }
    active_bricks.sort_unstable_by_key(|&(bx, by, bz)| (bz, by, bx));

    let mut edge_to_vertex = FastU64Map::default();
    let mut vertices = Vec::new();
    let mut faces = Vec::new();
    let mut scratch_pts = Vec::new();
    let mut scratch_vals = Vec::new();
    for brick in active_bricks {
        extract_brick_into_global(
            field,
            &layout,
            config.min_edge_t,
            brick,
            &mut scratch_pts,
            &mut scratch_vals,
            &mut edge_to_vertex,
            &mut vertices,
            &mut faces,
        )?;
    }
    TriMesh::try_new(vertices, faces)
}

#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
struct ChunkMesh {
    local_verts: Vec<(u64, Vec3)>,
    local_tris: Vec<[u32; 3]>,
}

#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
fn mesh_field_parallel<F: BatchIntervalField>(
    field: &F,
    bounds_min: Point3<f64>,
    bounds_max: Point3<f64>,
    config: MesherConfig,
) -> OpResult<TriMesh> {
    let layout = GridLayout::from_bounds(bounds_min, bounds_max, &config)?;

    // Expand top octree levels until we have enough subtrees for parallel pruning.
    let mut frontier = vec![(0usize, 0usize, 0usize, layout.root_pow2)];
    let mut active_bricks = Vec::new();
    while !frontier.is_empty() && frontier.len() < 64 {
        let mut next = Vec::with_capacity(frontier.len() * 8);
        for (bx0, by0, bz0, size_bricks) in frontier {
            let (nmin, nmax) = layout.node_aabb(bx0, by0, bz0, size_bricks);
            let (lo, hi) = field.eval_interval(nmin, nmax);
            if classify_interval(lo, hi)? == CellClass::Straddling {
                if size_bricks == 1 {
                    active_bricks.push((bx0, by0, bz0));
                } else {
                    push_children_asc(&layout, bx0, by0, bz0, size_bricks, &mut next);
                }
            }
        }
        frontier = next;
    }

    if !frontier.is_empty() {
        let subtree_bricks: Vec<Vec<(usize, usize, usize)>> = frontier
            .into_par_iter()
            .map(|root| -> OpResult<Vec<(usize, usize, usize)>> {
                let mut local_stack = vec![root];
                let mut local_active = Vec::new();
                while let Some((bx0, by0, bz0, size_bricks)) = local_stack.pop() {
                    let (nmin, nmax) = layout.node_aabb(bx0, by0, bz0, size_bricks);
                    let (lo, hi) = field.eval_interval(nmin, nmax);
                    if classify_interval(lo, hi)? == CellClass::Straddling {
                        if size_bricks == 1 {
                            local_active.push((bx0, by0, bz0));
                        } else {
                            push_children_desc(&layout, bx0, by0, bz0, size_bricks, &mut local_stack);
                        }
                    }
                }
                Ok(local_active)
            })
            .collect::<OpResult<Vec<_>>>()?;
        for list in subtree_bricks {
            active_bricks.extend(list);
        }
    }

    if active_bricks.is_empty() {
        return Err(OpError::InvalidGeometry(
            "octree interval pruning found zero straddling cells inside bounds".to_string(),
        ));
    }
    active_bricks.sort_unstable_by_key(|&(bx, by, bz)| (bz, by, bx));

    // Extract bricks in deterministic chunks in parallel, reusing per-worker scratch buffers.
    const CHUNK_BRICKS: usize = 16;
    let chunks: Vec<ChunkMesh> = active_bricks
        .par_chunks(CHUNK_BRICKS)
        .map_init(
            || (Vec::new(), Vec::new()),
            |(pts, vals), chunk| -> OpResult<ChunkMesh> {
                let mut local_edge_map: FastU64Map<u32> = FastU64Map::default();
                let mut local_verts: Vec<(u64, Vec3)> = Vec::new();
                let mut local_tris: Vec<[u32; 3]> = Vec::new();

                for &(bx, by, bz) in chunk {
                    extract_brick(
                        field,
                        &layout,
                        config.min_edge_t,
                        (bx, by, bz),
                        pts,
                        vals,
                        &mut |key, pos| {
                            if let Some(&vid) = local_edge_map.get(&key) {
                                vid
                            } else {
                                let vid = local_verts.len() as u32;
                                local_verts.push((key, pos));
                                local_edge_map.insert(key, vid);
                                vid
                            }
                        },
                        &mut |tri: [u32; 3]| {
                            local_tris.push(tri);
                        },
                    )?;
                }
                Ok(ChunkMesh {
                    local_verts,
                    local_tris,
                })
            },
        )
        .collect::<OpResult<Vec<_>>>()?;

    let est_verts: usize = chunks.iter().map(|c| c.local_verts.len()).sum();
    let est_tris: usize = chunks.iter().map(|c| c.local_tris.len()).sum();

    let mut global_edge_map: FastU64Map<usize> =
        HashMap::with_capacity_and_hasher(est_verts, Default::default());
    let mut vertices = Vec::with_capacity(est_verts);
    let mut faces = Vec::with_capacity(est_tris);
    let mut remap = Vec::new();

    for chunk in chunks {
        remap.clear();
        remap.reserve(chunk.local_verts.len());
        for (key, pos) in chunk.local_verts {
            let gid = match global_edge_map.get(&key) {
                Some(&existing) => existing,
                None => {
                    let id = vertices.len();
                    vertices.push(pos);
                    global_edge_map.insert(key, id);
                    id
                }
            };
            remap.push(gid);
        }
        for [a, b, c] in chunk.local_tris {
            let ga = remap[a as usize];
            let gb = remap[b as usize];
            let gc = remap[c as usize];
            if ga != gb && gb != gc && gc != ga {
                faces.push([ga, gb, gc]);
            }
        }
    }

    TriMesh::try_new(vertices, faces)
}

#[inline]
fn push_children_desc(
    layout: &GridLayout,
    bx0: usize,
    by0: usize,
    bz0: usize,
    size_bricks: usize,
    stack: &mut Vec<(usize, usize, usize, usize)>,
) {
    let half = size_bricks >> 1;
    for dz in (0..2).rev() {
        let cz = bz0 + dz * half;
        if cz >= layout.bz_cnt {
            continue;
        }
        for dy in (0..2).rev() {
            let cy = by0 + dy * half;
            if cy >= layout.by_cnt {
                continue;
            }
            for dx in (0..2).rev() {
                let cx = bx0 + dx * half;
                if cx >= layout.bx_cnt {
                    continue;
                }
                stack.push((cx, cy, cz, half));
            }
        }
    }
}

#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
#[inline]
fn push_children_asc(
    layout: &GridLayout,
    bx0: usize,
    by0: usize,
    bz0: usize,
    size_bricks: usize,
    out: &mut Vec<(usize, usize, usize, usize)>,
) {
    let half = size_bricks >> 1;
    for dz in 0..2 {
        let cz = bz0 + dz * half;
        if cz >= layout.bz_cnt {
            continue;
        }
        for dy in 0..2 {
            let cy = by0 + dy * half;
            if cy >= layout.by_cnt {
                continue;
            }
            for dx in 0..2 {
                let cx = bx0 + dx * half;
                if cx >= layout.bx_cnt {
                    continue;
                }
                out.push((cx, cy, cz, half));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_brick_into_global<F: BatchIntervalField>(
    field: &F,
    layout: &GridLayout,
    min_edge_t: f64,
    brick: (usize, usize, usize),
    pts: &mut Vec<Point3<f64>>,
    vals: &mut Vec<f64>,
    edge_to_vertex: &mut FastU64Map<usize>,
    vertices: &mut Vec<Vec3>,
    faces: &mut Vec<Tri>,
) -> OpResult<()> {
    extract_brick(
        field,
        layout,
        min_edge_t,
        brick,
        pts,
        vals,
        &mut |key, pos| {
            if let Some(&vid) = edge_to_vertex.get(&key) {
                vid
            } else {
                let vid = vertices.len();
                vertices.push(pos);
                edge_to_vertex.insert(key, vid);
                vid
            }
        },
        &mut |tri| faces.push(tri),
    )
}

/// 6 positively-oriented Kuhn tetrahedra partitioning a unit cube `[0, 1]^3` along `(0,0,0)->(1,1,1)`.
const KUHN_TETS: [[usize; 4]; 6] = [
    [0, 1, 3, 7],
    [0, 3, 2, 7],
    [0, 2, 6, 7],
    [0, 6, 4, 7],
    [0, 4, 5, 7],
    [0, 5, 1, 7],
];

const CORNER_OFFSETS: [[usize; 3]; 8] = [
    [0, 0, 0], // 0
    [1, 0, 0], // 1
    [0, 1, 0], // 2
    [1, 1, 0], // 3
    [0, 0, 1], // 4
    [1, 0, 1], // 5
    [0, 1, 1], // 6
    [1, 1, 1], // 7
];

/// Triangle edge pairs inside a positively-oriented tetrahedron `(0, 1, 2, 3)` indexed by 4-bit inside mask.
/// Winding is outward CCW (pointing from `<= 0` solid toward `> 0` void).
const TET_TRIS: [&[[usize; 2]]; 16] = [
    &[],                                                                   // 0000: all outside
    &[[0, 1], [0, 2], [0, 3]],                                             // 0001: 0 inside
    &[[1, 0], [1, 3], [1, 2]],                                             // 0010: 1 inside
    &[[0, 2], [1, 3], [1, 2], [0, 2], [0, 3], [1, 3]],                     // 0011: 0,1 inside
    &[[2, 0], [2, 1], [2, 3]],                                             // 0100: 2 inside
    &[[0, 3], [2, 1], [2, 3], [0, 3], [0, 1], [2, 1]],                     // 0101: 0,2 inside
    &[[1, 0], [2, 3], [2, 0], [1, 0], [1, 3], [2, 3]],                     // 0110: 1,2 inside
    &[[3, 0], [3, 1], [3, 2]],                                             // 0111: 3 outside
    &[[3, 0], [3, 2], [3, 1]],                                             // 1000: 3 inside
    &[[0, 1], [3, 2], [3, 1], [0, 1], [0, 2], [3, 2]],                     // 1001: 0,3 inside
    &[[1, 2], [3, 0], [3, 2], [1, 2], [1, 0], [3, 0]],                     // 1010: 1,3 inside
    &[[2, 0], [2, 3], [2, 1]],                                             // 1011: 2 outside
    &[[2, 0], [3, 1], [3, 0], [2, 0], [2, 1], [3, 1]],                     // 1100: 2,3 inside
    &[[1, 0], [1, 2], [1, 3]],                                             // 1101: 1 outside
    &[[0, 1], [0, 3], [0, 2]],                                             // 1110: 0 outside
    &[],                                                                   // 1111: all inside
];

#[inline]
fn canonical_edge_key(vx: usize, vy: usize, vz: usize, c0: usize, c1: usize) -> u64 {
    let (ca, cb) = if c0 < c1 { (c0, c1) } else { (c1, c0) };
    let oa = CORNER_OFFSETS[ca];
    let ob = CORNER_OFFSETS[cb];
    let dx = ob[0] - oa[0];
    let dy = ob[1] - oa[1];
    let dz = ob[2] - oa[2];
    let dir: u64 = match (dx, dy, dz) {
        (1, 0, 0) => 0,
        (0, 1, 0) => 1,
        (0, 0, 1) => 2,
        (1, 1, 0) => 3,
        (1, 0, 1) => 4,
        (0, 1, 1) => 5,
        (1, 1, 1) => 6,
        _ => unreachable!("invalid Kuhn tetrahedron edge delta ({dx}, {dy}, {dz})"),
    };
    let ix = (vx + oa[0]) as u64;
    let iy = (vy + oa[1]) as u64;
    let iz = (vz + oa[2]) as u64;
    (ix << 43) | (iy << 23) | (iz << 3) | dir
}

#[inline]
fn interp_edge_point(
    p0: Point3<f64>,
    f0: f64,
    p1: Point3<f64>,
    f1: f64,
    min_edge_t: f64,
) -> Vec3 {
    let s0 = if f0 == 0.0 { -1e-12 } else { f0 };
    let s1 = if f1 == 0.0 { -1e-12 } else { f1 };
    let denom = s1 - s0;
    let t = if denom.abs() > 1e-18 {
        (-s0 / denom).clamp(min_edge_t, 1.0 - min_edge_t)
    } else {
        0.5
    };
    Vec3::new(
        p0.x + t * (p1.x - p0.x),
        p0.y + t * (p1.y - p0.y),
        p0.z + t * (p1.z - p0.z),
    )
}

#[allow(clippy::too_many_arguments)]
fn extract_brick<F, V, GetVert, EmitTri>(
    field: &F,
    layout: &GridLayout,
    min_edge_t: f64,
    (bx, by, bz): (usize, usize, usize),
    pts: &mut Vec<Point3<f64>>,
    vals: &mut Vec<f64>,
    get_or_insert_vert: &mut GetVert,
    emit_tri: &mut EmitTri,
) -> OpResult<()>
where
    F: BatchIntervalField,
    V: Copy + Eq,
    GetVert: FnMut(u64, Vec3) -> V,
    EmitTri: FnMut([V; 3]),
{
    let vx0 = bx * layout.brick;
    let vy0 = by * layout.brick;
    let vz0 = bz * layout.brick;
    let dx = ((bx + 1) * layout.brick).min(layout.nx) - vx0;
    let dy = ((by + 1) * layout.brick).min(layout.ny) - vy0;
    let dz = ((bz + 1) * layout.brick).min(layout.nz) - vz0;
    if dx == 0 || dy == 0 || dz == 0 {
        return Ok(());
    }

    let cx_len = dx + 1;
    let cy_len = dy + 1;
    let cz_len = dz + 1;

    pts.clear();
    pts.reserve(cx_len * cy_len * cz_len);
    for kz in 0..cz_len {
        let z = layout.origin.z + (vz0 + kz) as f64 * layout.h;
        for jy in 0..cy_len {
            let y = layout.origin.y + (vy0 + jy) as f64 * layout.h;
            for ix in 0..cx_len {
                let x = layout.origin.x + (vx0 + ix) as f64 * layout.h;
                pts.push(Point3::new(x, y, z));
            }
        }
    }

    field.eval_batch_into(pts, vals)?;
    if vals.len() != pts.len() {
        return Err(OpError::SdfError(format!(
            "batch evaluator returned {} values for {} points",
            vals.len(),
            pts.len()
        )));
    }

    let mut any_in = false;
    let mut any_out = false;
    for (i, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            return Err(OpError::SdfError(format!(
                "non-finite SDF evaluation at {:?}: {v}",
                pts[i]
            )));
        }
        if v <= 0.0 {
            any_in = true;
        } else {
            any_out = true;
        }
    }
    if !any_in || !any_out {
        return Ok(());
    }

    let c_idx = |ix: usize, iy: usize, iz: usize| (iz * cy_len + iy) * cx_len + ix;

    for lz in 0..dz {
        let vz = vz0 + lz;
        for ly in 0..dy {
            let vy = vy0 + ly;
            for lx in 0..dx {
                let vx = vx0 + lx;
                let corner_ids = [
                    c_idx(lx, ly, lz),
                    c_idx(lx + 1, ly, lz),
                    c_idx(lx, ly + 1, lz),
                    c_idx(lx + 1, ly + 1, lz),
                    c_idx(lx, ly, lz + 1),
                    c_idx(lx + 1, ly, lz + 1),
                    c_idx(lx, ly + 1, lz + 1),
                    c_idx(lx + 1, ly + 1, lz + 1),
                ];

                let f = [
                    vals[corner_ids[0]],
                    vals[corner_ids[1]],
                    vals[corner_ids[2]],
                    vals[corner_ids[3]],
                    vals[corner_ids[4]],
                    vals[corner_ids[5]],
                    vals[corner_ids[6]],
                    vals[corner_ids[7]],
                ];
                let inside = [
                    f[0] <= 0.0,
                    f[1] <= 0.0,
                    f[2] <= 0.0,
                    f[3] <= 0.0,
                    f[4] <= 0.0,
                    f[5] <= 0.0,
                    f[6] <= 0.0,
                    f[7] <= 0.0,
                ];
                let first_in = inside[0];
                if inside.iter().all(|&b| b == first_in) {
                    continue;
                }

                for tet in KUHN_TETS {
                    let mask = (inside[tet[0]] as usize)
                        | ((inside[tet[1]] as usize) << 1)
                        | ((inside[tet[2]] as usize) << 2)
                        | ((inside[tet[3]] as usize) << 3);
                    let edges = TET_TRIS[mask];
                    if edges.is_empty() {
                        continue;
                    }

                    let mut t = 0;
                    while t < edges.len() {
                        let mut tri_verts = Vec::with_capacity(3);
                        for k in 0..3 {
                            let [lu, lv] = edges[t + k];
                            let cu = tet[lu];
                            let cv = tet[lv];
                            let (ca, cb) = if cu < cv { (cu, cv) } else { (cv, cu) };
                            let key = canonical_edge_key(vx, vy, vz, ca, cb);
                            let pos = interp_edge_point(
                                pts[corner_ids[ca]],
                                f[ca],
                                pts[corner_ids[cb]],
                                f[cb],
                                min_edge_t,
                            );
                            tri_verts.push(get_or_insert_vert(key, pos));
                        }
                        if tri_verts[0] != tri_verts[1]
                            && tri_verts[1] != tri_verts[2]
                            && tri_verts[2] != tri_verts[0]
                        {
                            emit_tri([tri_verts[0], tri_verts[1], tri_verts[2]]);
                        }
                        t += 3;
                    }
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use op_core::{eval_lipschitz_interval, LinerSocketInterface};
    use op_rectify::{build_coupled_liner_socket_sdfs, generate_transtibial_limb};

    use super::*;
    use crate::blend::{BlendLatticeSpec, BlendedLatticeField, ConstantWeights};
    use crate::heuristic_field::{ClinicalHeuristicField, ClinicalLandmarks};
    use crate::hygiene_skin::{verify_open_drainage, DrainagePort, HygieneSkinConfig, HygieneSkinLiner};
    use crate::unit_cells::TopologyKind;

    struct SphereSdf {
        center: Point3<f64>,
        radius: f64,
    }

    impl ScalarField for SphereSdf {
        fn eval(&self, p: Point3<f64>) -> f64 {
            (p - self.center).norm() - self.radius
        }
    }

    impl IntervalField for SphereSdf {
        fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
            eval_lipschitz_interval(self, min, max, 1.0)
        }
    }

    #[test]
    fn mesher_sphere_winding_watertightness_and_resumable_budget() {
        let sphere = SphereSdf {
            center: Point3::new(1.0, -2.0, 3.0),
            radius: 12.0,
        };
        let bmin = Point3::new(-12.0, -15.0, -10.0);
        let bmax = Point3::new(14.0, 11.0, 16.0);
        let cfg = MesherConfig::with_voxel_size(1.0).unwrap();

        let mesh_par = mesh_interval_field(&sphere, bmin, bmax, cfg).unwrap();
        mesh_par.ensure_watertight_manifold().unwrap();
        assert_eq!(mesh_par.connected_components().len(), 1);

        let expected_vol = (4.0 / 3.0) * PI * 12.0_f64.powi(3);
        let actual_vol = mesh_par.signed_volume();
        assert!(
            actual_vol > 0.0 && (actual_vol - expected_vol).abs() / expected_vol < 0.03,
            "sphere signed_volume {actual_vol} vs expected {expected_vol}"
        );

        // Resumable WASM-style chunked MesherJob::step_budget must produce identical topology & volume.
        let mut job = MesherJob::from_interval_field(sphere, bmin, bmax, cfg).unwrap();
        let mut steps = 0usize;
        let mut last_frac = -1.0;
        let mesh_seq = loop {
            steps += 1;
            match job.step_budget(32).unwrap() {
                MesherStep::InProgress(p) => {
                    assert!(p.fraction_complete >= last_frac - 1e-12);
                    last_frac = p.fraction_complete;
                }
                MesherStep::Done(m) => break m,
            }
        };
        assert!(steps > 2);
        assert!(job.is_done());
        assert_eq!(mesh_seq.vertices.len(), mesh_par.vertices.len());
        assert_eq!(mesh_seq.faces.len(), mesh_par.faces.len());
        mesh_seq.ensure_watertight_manifold().unwrap();
    }

    #[test]
    fn mesher_cropped_tt_limb_patch_watertight_single_component_and_open_drainage() {
        let tt = generate_transtibial_limb(160.0, 52.0, 34.0, 35.0, false, false, 24, 32, 42)
            .expect("synthetic TT limb");
        let iface = LinerSocketInterface::default();
        let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 6.0, &iface).expect("coupled SDFs");

        let distal_apex = tt.landmark_coords["distal_end"].to_point3();

        // Cropped distal TT limb patch [distal_apex.z - 12, distal_apex.z + 32] mm with Gyroid +
        // inner/outer hygiene skins (1.0 mm) and explicit distal drainage ports.
        let patch_z_min = distal_apex.z - 12.0;
        let patch_z_max = distal_apex.z + 32.0;
        let (bmin, bmax) = coupled.limb_sdf.bounds();
        let patch_min = Point3::new(bmin.x - 7.5, bmin.y - 7.5, patch_z_min);
        let patch_max = Point3::new(bmax.x + 7.5, bmax.y + 7.5, patch_z_max);
        let limb_grid = op_rectify::SdfGrid::from_field(
            &*coupled.limb_sdf,
            patch_min - Vector3::new(4.0, 4.0, 4.0),
            patch_max + Vector3::new(4.0, 4.0, 4.0),
            2.5,
        )
        .expect("patch SdfGrid");

        let skin_cfg = HygieneSkinConfig::membrane_with_distal_ports(distal_apex, 6.0)
            .unwrap()
            .with_z_bounds(patch_z_min, patch_z_max)
            .unwrap();

        let landmarks = ClinicalLandmarks::from_map(&tt.landmark_coords).unwrap();
        let heuristic = ClinicalHeuristicField::from_landmarks(landmarks).unwrap();
        let lattice = BlendedLatticeField::new(
            BlendLatticeSpec::default(),
            ConstantWeights::pure(TopologyKind::Gyroid),
            heuristic.density_field().clone(),
        )
        .unwrap();

        let liner = HygieneSkinLiner::new(limb_grid.clone(), lattice, skin_cfg.clone()).unwrap();

        // 1. Verify open drainage connectivity with zero blind trapped pockets.
        let drain_report = verify_open_drainage(
            &liner,
            &limb_grid,
            6.0,
            &skin_cfg.drainage_ports,
            patch_min,
            patch_max,
            0.7,
        )
        .expect("cropped TT liner patch must have open drainage path");
        assert!(drain_report.drained_void_voxels > 0);
        assert_eq!(drain_report.trapped_void_voxels, 0);
        assert_eq!(drain_report.open_port_paths, skin_cfg.drainage_ports.len());

        // 2. Mesh the cropped synthetic TT limb patch at 0.5 mm and verify watertightness & single component.
        let mesh_cfg = MesherConfig::native_high_res();
        let patch_mesh = mesh_field(&liner, patch_min, patch_max, mesh_cfg).expect("patch mesh");
        patch_mesh.ensure_watertight_manifold().unwrap();
        assert!(patch_mesh.signed_volume() > 0.0);
        assert_eq!(
            patch_mesh.connected_components().len(),
            1,
            "cropped TT liner patch must be a single connected solid component (zero floating islands & zero enclosed cavities)"
        );

        // 3. Also test OpenChannel mode on the same patch (drainage + resumable WASM preview job).
        let open_cfg = HygieneSkinConfig::open_channel(6.0)
            .unwrap()
            .with_drainage_ports(DrainagePort::distal_cluster(distal_apex, 6.0, 3.5).unwrap())
            .unwrap()
            .with_z_bounds(patch_z_min, patch_z_max)
            .unwrap();
        let open_liner = HygieneSkinLiner::new(
            limb_grid.clone(),
            heuristic.build_blended_lattice().unwrap(),
            open_cfg.clone(),
        )
        .unwrap();
        let open_drain = verify_open_drainage(
            &open_liner,
            &limb_grid,
            6.0,
            &open_cfg.drainage_ports,
            patch_min,
            patch_max,
            0.7,
        )
        .expect("open-channel patch drainage");
        assert_eq!(open_drain.trapped_void_voxels, 0);

        let mut job =
            MesherJob::new(open_liner, patch_min, patch_max, MesherConfig::wasm_preview()).unwrap();
        let preview_mesh = loop {
            match job.step_budget(64).unwrap() {
                MesherStep::InProgress(_) => {}
                MesherStep::Done(m) => break m,
            }
        };
        preview_mesh.ensure_watertight_manifold().unwrap();
        assert!(preview_mesh.signed_volume() > 0.0);
    }

    #[test]
    #[ignore = "Release performance benchmark: cargo test -p op-lattice --release -- --ignored bench_full_liner"]
    fn bench_full_liner() {
        let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 24, 32, 42)
            .expect("synthetic TT limb");
        let iface = LinerSocketInterface::default();
        let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 6.0, &iface).expect("coupled SDFs");
        let limb_grid = coupled.sample_limb_grid(10.0, 2.0).expect("limb SdfGrid");

        let distal_apex = tt.landmark_coords["distal_end"].to_point3();
        let skin_cfg = HygieneSkinConfig::membrane_with_distal_ports(distal_apex, 6.0)
            .unwrap()
            .with_z_bounds(distal_apex.z - 12.0, 15.0)
            .unwrap();
        let landmarks = ClinicalLandmarks::from_map(&tt.landmark_coords).unwrap();
        let heuristic = ClinicalHeuristicField::from_landmarks(landmarks).unwrap();
        let blended = heuristic.build_blended_lattice().unwrap();
        let liner = HygieneSkinLiner::new(limb_grid, blended, skin_cfg).unwrap();

        let (bmin, bmax) = coupled.limb_sdf.bounds();
        let full_min = Point3::new(bmin.x - 8.0, bmin.y - 8.0, distal_apex.z - 12.0);
        let full_max = Point3::new(bmax.x + 8.0, bmax.y + 8.0, 15.0);

        let cfg = MesherConfig::native_high_res();
        let t0 = std::time::Instant::now();
        let mesh = mesh_field(&liner, full_min, full_max, cfg).expect("full liner 0.5 mm mesh");
        let elapsed = t0.elapsed();

        eprintln!(
            "bench_full_liner (0.5 mm): {} vertices, {} faces in {:.3}s",
            mesh.vertices.len(),
            mesh.faces.len(),
            elapsed.as_secs_f64()
        );
        mesh.ensure_watertight_manifold().unwrap();
        assert!(
            elapsed.as_secs_f64() < 30.0,
            "full synthetic liner 0.5 mm meshing took {:.3}s >= 30s budget",
            elapsed.as_secs_f64()
        );
    }
}
