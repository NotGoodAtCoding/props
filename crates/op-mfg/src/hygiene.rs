//! Interval-pruned sparse `8x8x8` bit-packed brick SDF flushability & hydraulic pore validator.
//!
//! Designed to validate full prosthetic liners at `0.5 mm` resolution (`~40M-60M` total grid
//! voxels) using `< 5%` of dense memory by:
//! 1. Pruning uniform bricks via [`IntervalField::eval_interval`] (`AllSolid` or `ExteriorAir`).
//! 2. Packing mixed surface bricks into `8x8x8` (`64`-byte `[u64; 8]`) void bitmasks.
//! 3. Running a brick-accelerated 6-connected exterior void flood-fill (Jordan dual of
//!    26-connected solid struts) and rejecting blind cavities exceeding
//!    `max_isolated_speck_voxels` with [`OpError::TrappedVoidDetected`].
//! 4. Running a sparse 3D separable squared Euclidean Distance Transform (Felzenszwalb-Huttenlocher)
//!    and morphological opening check to enforce `min_hydraulic_pore_mm` (`>= 2.0 mm` default).
//!
//! Pure-Rust and generic over [`op_core::IntervalField`] with zero `fidget` or `op-lattice`
//! dependencies; `rayon` parallelism is gated to native builds with the `parallel` feature.

use std::collections::VecDeque;

use nalgebra::{Point3, Vector3};
use serde::{Deserialize, Serialize};

use op_core::{point3_serde, validate_aabb, IntervalField, OpError, OpResult};

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
use rayon::prelude::{IntoParallelIterator, IntoParallelRefIterator, ParallelIterator};

const BRICK_DIM: usize = 8;
const BRICK_VOXELS: usize = BRICK_DIM * BRICK_DIM * BRICK_DIM;
const MAX_BRICK_GRID_SLOTS: usize = 16_000_000;
const EDT_INF: u32 = 60_000;

const BRICK_ALL_VOID: u32 = u32::MAX;
const BRICK_EXTERIOR_AIR: u32 = u32::MAX - 1;
const BRICK_ALL_SOLID: u32 = u32::MAX - 2;

/// Configuration for [`validate_sdf_flushability`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct FlushabilityConfig {
    /// Target liner shell thickness (`mm`, e.g. `6.0 mm`).
    /// Voxels with `0 <= limb_sdf(p) <= liner_thickness_mm` belong to the shell envelope.
    pub liner_thickness_mm: f64,
    /// Voxel sampling pitch (`mm`; default `0.5 mm` native, `1.2-1.5 mm` coarse WASM).
    pub voxel_size_mm: f64,
    /// Minimum required effective hydraulic pore diameter (`mm`, default `2.0 mm`).
    pub min_hydraulic_pore_mm: f64,
    /// Minimum fraction (`[0.0, 1.0]`) of interior shell void reachable via channels of
    /// diameter `>= min_hydraulic_pore_mm` (default `0.85`).
    pub min_flushable_void_fraction: f64,
    /// Maximum isolated blind void component size ignored as sub-voxel surface staircase noise
    /// (default `2`; cavities strictly larger than this fail with [`OpError::TrappedVoidDetected`]).
    pub max_isolated_speck_voxels: usize,
    /// Minimum bounding box corner (`mm`).
    #[serde(with = "point3_serde")]
    #[cfg_attr(feature = "openapi", schema(value_type = Vec<f64>))]
    pub bounds_min: Point3<f64>,
    /// Maximum bounding box corner (`mm`).
    #[serde(with = "point3_serde")]
    #[cfg_attr(feature = "openapi", schema(value_type = Vec<f64>))]
    pub bounds_max: Point3<f64>,
}

impl FlushabilityConfig {
    /// Creates a `0.5 mm` native flushability validation config with `2.0 mm` minimum hydraulic pores.
    pub fn new(
        bounds_min: Point3<f64>,
        bounds_max: Point3<f64>,
        liner_thickness_mm: f64,
    ) -> OpResult<Self> {
        let cfg = Self {
            liner_thickness_mm,
            voxel_size_mm: 0.5,
            min_hydraulic_pore_mm: 2.0,
            min_flushable_void_fraction: 0.85,
            max_isolated_speck_voxels: 2,
            bounds_min,
            bounds_max,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Creates a `1.25 mm` coarse interactive WASM flushability validation config.
    pub fn coarse_wasm(
        bounds_min: Point3<f64>,
        bounds_max: Point3<f64>,
        liner_thickness_mm: f64,
    ) -> OpResult<Self> {
        let cfg = Self {
            voxel_size_mm: 1.25,
            ..Self::new(bounds_min, bounds_max, liner_thickness_mm)?
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Overrides the voxel sampling pitch (`mm`).
    pub fn with_voxel_size_mm(mut self, voxel_size_mm: f64) -> OpResult<Self> {
        self.voxel_size_mm = voxel_size_mm;
        self.validate()?;
        Ok(self)
    }

    /// Overrides the minimum required effective hydraulic pore diameter (`mm`).
    pub fn with_min_hydraulic_pore_mm(mut self, min_hydraulic_pore_mm: f64) -> OpResult<Self> {
        self.min_hydraulic_pore_mm = min_hydraulic_pore_mm;
        self.validate()?;
        Ok(self)
    }

    /// Overrides the minimum flushable interior void fraction (`[0.0, 1.0]`).
    pub fn with_min_flushable_void_fraction(
        mut self,
        min_flushable_void_fraction: f64,
    ) -> OpResult<Self> {
        self.min_flushable_void_fraction = min_flushable_void_fraction;
        self.validate()?;
        Ok(self)
    }

    /// Overrides the maximum isolated blind speck voxel count (`default = 2`).
    pub fn with_max_isolated_speck_voxels(mut self, max_isolated_speck_voxels: usize) -> Self {
        self.max_isolated_speck_voxels = max_isolated_speck_voxels;
        self
    }

    /// Validates all parameters and bounds, failing loudly with [`OpError::InvalidParameter`].
    pub fn validate(&self) -> OpResult<()> {
        validate_aabb(self.bounds_min, self.bounds_max)?;
        if !self.liner_thickness_mm.is_finite() || self.liner_thickness_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "liner_thickness_mm",
                "liner_thickness_mm must be finite and > 0.0 mm",
            ));
        }
        if !self.voxel_size_mm.is_finite() || !(0.1..=10.0).contains(&self.voxel_size_mm) {
            return Err(OpError::invalid_parameter(
                "voxel_size_mm",
                "voxel_size_mm must be finite and within [0.1, 10.0] mm",
            ));
        }
        if !self.min_hydraulic_pore_mm.is_finite() || self.min_hydraulic_pore_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "min_hydraulic_pore_mm",
                "min_hydraulic_pore_mm must be finite and >= 0.0 mm",
            ));
        }
        if !self.min_flushable_void_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.min_flushable_void_fraction)
        {
            return Err(OpError::invalid_parameter(
                "min_flushable_void_fraction",
                "min_flushable_void_fraction must be finite and within [0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

/// Quantitative flushability & hydraulic pore report returned by [`validate_sdf_flushability`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct FlushabilityReport {
    /// Trapped blind-pocket void voxels exceeding `max_isolated_speck_voxels`.
    pub trapped_void_voxels: usize,
    /// Number of disconnected blind trapped cavity components.
    pub trapped_components: usize,
    /// Minimum measured effective hydraulic pore/channel diameter (`mm`).
    pub min_channel_diameter_mm: f64,
    /// Fraction (`[0.0, 1.0]`) of interior shell void voxels reachable via `>= min_hydraulic_pore_mm` pathways.
    pub flushable_void_fraction: f64,
    /// Total void voxels inside the shell envelope (`0 <= limb_sdf <= liner_thickness_mm`).
    pub interior_void_voxels: usize,
    /// Interior shell void voxels reachable from the exterior (6-connected).
    pub drained_void_voxels: usize,
    /// Number of mixed `8x8x8` bit-packed bricks evaluated voxel-by-voxel.
    pub active_bricks: usize,
    /// Total `8x8x8` bricks spanning the padded grid.
    pub total_bricks: usize,
    /// Sampling voxel pitch (`mm`).
    pub voxel_size_mm: f64,
    /// Wall-clock validation elapsed time (`ms`, `0.0` on `wasm32`).
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BrickEvalPlan {
    ExteriorAir { in_shell_count: u16 },
    AllVoid { in_shell_count: u16 },
    AllSolid,
    Mixed,
}

#[derive(Debug, Clone)]
struct MixedBrick {
    brick_idx: usize,
    void_bits: [u64; BRICK_DIM],
    in_shell_bits: [u64; BRICK_DIM],
    ext_seed_bits: [u64; BRICK_DIM],
}

#[inline]
fn bit_index(lx: usize, ly: usize, lz: usize) -> (usize, u64) {
    (lz, 1u64 << (ly * BRICK_DIM + lx))
}

#[inline]
fn popcount_mask(bits: &[u64; BRICK_DIM]) -> usize {
    bits.iter().map(|w| w.count_ones() as usize).sum()
}

#[inline]
fn is_zero_mask(bits: &[u64; BRICK_DIM]) -> bool {
    bits.iter().all(|&w| w == 0)
}

#[inline]
fn is_full_mask(bits: &[u64; BRICK_DIM]) -> bool {
    bits.iter().all(|&w| w == u64::MAX)
}

#[inline]
fn first_set_voxel(bits: &[u64; BRICK_DIM]) -> Option<(usize, usize, usize)> {
    for (lz, &word) in bits.iter().enumerate() {
        if word != 0 {
            let bit = word.trailing_zeros() as usize;
            return Some((bit % BRICK_DIM, bit / BRICK_DIM, lz));
        }
    }
    None
}

struct SparseBrickGrid {
    g_min: Point3<f64>,
    voxel_mm: f64,
    bx: usize,
    by: usize,
    bz: usize,
    /// Per-brick slot: `BRICK_ALL_VOID`, `BRICK_EXTERIOR_AIR`, `BRICK_ALL_SOLID`, or index in `mixed`.
    slots: Vec<u32>,
    /// Per-brick count of void voxels with `0 <= limb_sdf <= liner_thickness_mm`.
    all_void_in_shell_counts: Vec<(usize, u16)>,
    mixed: Vec<MixedBrick>,
}

impl SparseBrickGrid {
    #[inline]
    fn total_bricks(&self) -> usize {
        self.bx * self.by * self.bz
    }

    #[inline]
    fn brick_coords(&self, b_idx: usize) -> (usize, usize, usize) {
        let ibz = b_idx / (self.bx * self.by);
        let rem = b_idx % (self.bx * self.by);
        let iby = rem / self.bx;
        let ibx = rem % self.bx;
        (ibx, iby, ibz)
    }

    #[inline]
    fn brick_index(&self, ibx: usize, iby: usize, ibz: usize) -> usize {
        (ibz * self.by + iby) * self.bx + ibx
    }

    #[inline]
    fn voxel_center(&self, b_idx: usize, lx: usize, ly: usize, lz: usize) -> Point3<f64> {
        let (ibx, iby, ibz) = self.brick_coords(b_idx);
        let gx = ibx * BRICK_DIM + lx;
        let gy = iby * BRICK_DIM + ly;
        let gz = ibz * BRICK_DIM + lz;
        Point3::new(
            self.g_min.x + (gx as f64 + 0.5) * self.voxel_mm,
            self.g_min.y + (gy as f64 + 0.5) * self.voxel_mm,
            self.g_min.z + (gz as f64 + 0.5) * self.voxel_mm,
        )
    }

    #[inline]
    fn void_mask_for_brick(&self, b_idx: usize) -> [u64; BRICK_DIM] {
        let slot = self.slots[b_idx];
        match slot {
            BRICK_ALL_VOID | BRICK_EXTERIOR_AIR => [u64::MAX; BRICK_DIM],
            BRICK_ALL_SOLID => [0; BRICK_DIM],
            idx => self.mixed[idx as usize].void_bits,
        }
    }
}

fn classify_brick<F: IntervalField + ?Sized, S: IntervalField + ?Sized>(
    liner_field: &F,
    limb_sdf: &S,
    g_min: Point3<f64>,
    voxel_mm: f64,
    bx: usize,
    by: usize,
    bz: usize,
    liner_thickness_mm: f64,
    b_idx: usize,
) -> OpResult<BrickEvalPlan> {
    let ibz = b_idx / (bx * by);
    let rem = b_idx % (bx * by);
    let iby = rem / bx;
    let ibx = rem % bx;
    let brick_span = BRICK_DIM as f64 * voxel_mm;
    let b_min = Point3::new(
        g_min.x + ibx as f64 * brick_span,
        g_min.y + iby as f64 * brick_span,
        g_min.z + ibz as f64 * brick_span,
    );
    let b_max = b_min + Vector3::new(brick_span, brick_span, brick_span);

    let (d_lo, d_hi) = limb_sdf.eval_interval(b_min, b_max);
    if !d_lo.is_finite() || !d_hi.is_finite() || d_lo > d_hi {
        return Err(OpError::SdfError(format!(
            "invalid limb_sdf interval ({d_lo}, {d_hi}) for brick ({ibx}, {iby}, {ibz})"
        )));
    }
    let (f_lo, f_hi) = liner_field.eval_interval(b_min, b_max);
    if !f_lo.is_finite() || !f_hi.is_finite() || f_lo > f_hi {
        return Err(OpError::SdfError(format!(
            "invalid liner_field interval ({f_lo}, {f_hi}) for brick ({ibx}, {iby}, {ibz})"
        )));
    }

    if f_hi <= 0.0 {
        return Ok(BrickEvalPlan::AllSolid);
    }

    if f_lo > 0.0 {
        let on_grid_boundary =
            ibx == 0 || ibx + 1 == bx || iby == 0 || iby + 1 == by || ibz == 0 || ibz + 1 == bz;
        let ext_cutoff = liner_thickness_mm + 0.25 * voxel_mm;

        let mut in_shell_count = 0u16;
        let mut any_exterior_seed = on_grid_boundary || d_lo > ext_cutoff;

        if d_lo >= 0.0 && d_hi <= liner_thickness_mm {
            in_shell_count = BRICK_VOXELS as u16;
        } else if !(d_hi < 0.0 || d_lo > liner_thickness_mm) || (!any_exterior_seed && d_hi > ext_cutoff) {
            for lz in 0..BRICK_DIM {
                let z = b_min.z + (lz as f64 + 0.5) * voxel_mm;
                for ly in 0..BRICK_DIM {
                    let y = b_min.y + (ly as f64 + 0.5) * voxel_mm;
                    for lx in 0..BRICK_DIM {
                        let x = b_min.x + (lx as f64 + 0.5) * voxel_mm;
                        let p = Point3::new(x, y, z);
                        let d = limb_sdf.eval(p);
                        if !d.is_finite() {
                            return Err(OpError::SdfError(format!(
                                "non-finite limb_sdf at {p:?}"
                            )));
                        }
                        if d >= 0.0 && d <= liner_thickness_mm {
                            in_shell_count += 1;
                        }
                        if d > ext_cutoff {
                            any_exterior_seed = true;
                        }
                    }
                }
            }
        }

        return Ok(if any_exterior_seed {
            BrickEvalPlan::ExteriorAir { in_shell_count }
        } else {
            BrickEvalPlan::AllVoid { in_shell_count }
        });
    }

    Ok(BrickEvalPlan::Mixed)
}

fn evaluate_mixed_brick<F: IntervalField + ?Sized, S: IntervalField + ?Sized>(
    liner_field: &F,
    limb_sdf: &S,
    g_min: Point3<f64>,
    voxel_mm: f64,
    bx: usize,
    by: usize,
    bz: usize,
    liner_thickness_mm: f64,
    b_idx: usize,
    pts: &mut Vec<Point3<f64>>,
    vals: &mut Vec<f64>,
    ds: &mut Vec<f64>,
) -> OpResult<MixedBrick> {
    let ibz = b_idx / (bx * by);
    let rem = b_idx % (bx * by);
    let iby = rem / bx;
    let ibx = rem % bx;
    let brick_span = BRICK_DIM as f64 * voxel_mm;
    let b_min = Point3::new(
        g_min.x + ibx as f64 * brick_span,
        g_min.y + iby as f64 * brick_span,
        g_min.z + ibz as f64 * brick_span,
    );
    let ext_cutoff = liner_thickness_mm + 0.25 * voxel_mm;

    pts.clear();
    pts.reserve(BRICK_VOXELS);
    for lz in 0..BRICK_DIM {
        let z = b_min.z + (lz as f64 + 0.5) * voxel_mm;
        for ly in 0..BRICK_DIM {
            let y = b_min.y + (ly as f64 + 0.5) * voxel_mm;
            for lx in 0..BRICK_DIM {
                let x = b_min.x + (lx as f64 + 0.5) * voxel_mm;
                pts.push(Point3::new(x, y, z));
            }
        }
    }

    liner_field.eval_slice_into(pts, vals);
    limb_sdf.eval_slice_into(pts, ds);
    if vals.len() != BRICK_VOXELS || ds.len() != BRICK_VOXELS {
        return Err(OpError::SdfError(format!(
            "batch SDF slice length mismatch in mixed brick ({}, {}, {}): vals={}, ds={}",
            ibx,
            iby,
            ibz,
            vals.len(),
            ds.len()
        )));
    }

    let mut void_bits = [0u64; BRICK_DIM];
    let mut in_shell_bits = [0u64; BRICK_DIM];
    let mut ext_seed_bits = [0u64; BRICK_DIM];

    let mut idx = 0usize;
    for lz in 0..BRICK_DIM {
        let gz = ibz * BRICK_DIM + lz;
        let on_z = gz == 0 || gz + 1 == bz * BRICK_DIM;
        for ly in 0..BRICK_DIM {
            let gy = iby * BRICK_DIM + ly;
            let on_y = gy == 0 || gy + 1 == by * BRICK_DIM;
            for lx in 0..BRICK_DIM {
                let gx = ibx * BRICK_DIM + lx;
                let val = vals[idx];
                let d = ds[idx];
                if !val.is_finite() || !d.is_finite() {
                    let p = pts[idx];
                    return Err(OpError::SdfError(format!(
                        "non-finite SDF during flushability check at {p:?}"
                    )));
                }
                if val > 0.0 {
                    let (word_idx, mask) = bit_index(lx, ly, lz);
                    void_bits[word_idx] |= mask;
                    if d >= 0.0 && d <= liner_thickness_mm {
                        in_shell_bits[word_idx] |= mask;
                    }
                    let on_x = gx == 0 || gx + 1 == bx * BRICK_DIM;
                    if d > ext_cutoff || on_x || on_y || on_z {
                        ext_seed_bits[word_idx] |= mask;
                    }
                }
                idx += 1;
            }
        }
    }

    Ok(MixedBrick {
        brick_idx: b_idx,
        void_bits,
        in_shell_bits,
        ext_seed_bits,
    })
}

fn build_sparse_brick_grid<F: IntervalField + ?Sized, S: IntervalField + ?Sized>(
    liner_field: &F,
    limb_sdf: &S,
    config: &FlushabilityConfig,
) -> OpResult<SparseBrickGrid> {
    let h = config.voxel_size_mm;
    let pad = 2.0 * h;
    let g_min = config.bounds_min - Vector3::new(pad, pad, pad);
    let g_max = config.bounds_max + Vector3::new(pad, pad, pad);

    let brick_span = BRICK_DIM as f64 * h;
    let bx = ((g_max.x - g_min.x) / brick_span).ceil().max(2.0) as usize;
    let by = ((g_max.y - g_min.y) / brick_span).ceil().max(2.0) as usize;
    let bz = ((g_max.z - g_min.z) / brick_span).ceil().max(2.0) as usize;

    let total_bricks = bx
        .checked_mul(by)
        .and_then(|v| v.checked_mul(bz))
        .ok_or_else(|| OpError::invalid_parameter("voxel_size_mm", "brick grid overflow"))?;
    if total_bricks > MAX_BRICK_GRID_SLOTS {
        return Err(OpError::invalid_parameter(
            "voxel_size_mm",
            format!(
                "sparse brick grid requires {total_bricks} slots (> {MAX_BRICK_GRID_SLOTS}); increase voxel_size_mm or tighten bounds"
            ),
        ));
    }

    let t = config.liner_thickness_mm;

    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    let plans: Vec<BrickEvalPlan> = (0..total_bricks)
        .into_par_iter()
        .map(|b_idx| classify_brick(liner_field, limb_sdf, g_min, h, bx, by, bz, t, b_idx))
        .collect::<OpResult<Vec<_>>>()?;

    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    let plans: Vec<BrickEvalPlan> = (0..total_bricks)
        .map(|b_idx| classify_brick(liner_field, limb_sdf, g_min, h, bx, by, bz, t, b_idx))
        .collect::<OpResult<Vec<_>>>()?;

    let mut mixed_indices = Vec::new();
    for (b_idx, plan) in plans.iter().enumerate() {
        if matches!(plan, BrickEvalPlan::Mixed) {
            mixed_indices.push(b_idx);
        }
    }

    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    let evaluated_mixed: Vec<MixedBrick> = mixed_indices
        .par_iter()
        .map_init(
            || {
                (
                    Vec::with_capacity(BRICK_VOXELS),
                    Vec::with_capacity(BRICK_VOXELS),
                    Vec::with_capacity(BRICK_VOXELS),
                )
            },
            |(pts, vals, ds), &b_idx| {
                evaluate_mixed_brick(
                    liner_field,
                    limb_sdf,
                    g_min,
                    h,
                    bx,
                    by,
                    bz,
                    t,
                    b_idx,
                    pts,
                    vals,
                    ds,
                )
            },
        )
        .collect::<OpResult<Vec<_>>>()?;

    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    let evaluated_mixed: Vec<MixedBrick> = {
        let mut pts = Vec::with_capacity(BRICK_VOXELS);
        let mut vals = Vec::with_capacity(BRICK_VOXELS);
        let mut ds = Vec::with_capacity(BRICK_VOXELS);
        mixed_indices
            .iter()
            .map(|&b_idx| {
                evaluate_mixed_brick(
                    liner_field,
                    limb_sdf,
                    g_min,
                    h,
                    bx,
                    by,
                    bz,
                    t,
                    b_idx,
                    &mut pts,
                    &mut vals,
                    &mut ds,
                )
            })
            .collect::<OpResult<Vec<_>>>()?
    };

    let mut slots = vec![BRICK_ALL_SOLID; total_bricks];
    let mut all_void_in_shell_counts = Vec::new();
    for (b_idx, &plan) in plans.iter().enumerate() {
        slots[b_idx] = match plan {
            BrickEvalPlan::ExteriorAir { in_shell_count } => {
                if in_shell_count > 0 {
                    all_void_in_shell_counts.push((b_idx, in_shell_count));
                }
                BRICK_EXTERIOR_AIR
            }
            BrickEvalPlan::AllVoid { in_shell_count } => {
                if in_shell_count > 0 {
                    all_void_in_shell_counts.push((b_idx, in_shell_count));
                }
                BRICK_ALL_VOID
            }
            BrickEvalPlan::AllSolid | BrickEvalPlan::Mixed => BRICK_ALL_SOLID,
        };
    }

    let mut mixed = Vec::with_capacity(evaluated_mixed.len());
    for brick in evaluated_mixed {
        let b_idx = brick.brick_idx;
        if is_zero_mask(&brick.void_bits) {
            slots[b_idx] = BRICK_ALL_SOLID;
        } else if is_full_mask(&brick.void_bits) && !is_zero_mask(&brick.ext_seed_bits) {
            let in_shell = popcount_mask(&brick.in_shell_bits) as u16;
            if in_shell > 0 {
                all_void_in_shell_counts.push((b_idx, in_shell));
            }
            slots[b_idx] = BRICK_EXTERIOR_AIR;
        } else if is_full_mask(&brick.void_bits) {
            let in_shell = popcount_mask(&brick.in_shell_bits) as u16;
            if in_shell > 0 {
                all_void_in_shell_counts.push((b_idx, in_shell));
            }
            slots[b_idx] = BRICK_ALL_VOID;
        } else {
            let slot_idx = mixed.len() as u32;
            slots[b_idx] = slot_idx;
            mixed.push(brick);
        }
    }

    Ok(SparseBrickGrid {
        g_min,
        voxel_mm: h,
        bx,
        by,
        bz,
        slots,
        all_void_in_shell_counts,
        mixed,
    })
}

#[inline]
fn propagate_intra_brick_6(reached: &mut [u64; BRICK_DIM], allowed: &[u64; BRICK_DIM]) {
    loop {
        let mut changed = false;
        for lz in 0..BRICK_DIM {
            let cur = reached[lz];
            let mut next = cur
                | ((cur & 0x7f7f_7f7f_7f7f_7f7f) << 1)
                | ((cur & 0xfefe_fefe_fefe_fefe) >> 1)
                | (cur << 8)
                | (cur >> 8);
            if lz > 0 {
                next |= reached[lz - 1];
            }
            if lz + 1 < BRICK_DIM {
                next |= reached[lz + 1];
            }
            next &= allowed[lz];
            if next != cur {
                reached[lz] = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

#[inline]
fn dilate_xy8(s: u64) -> u64 {
    let x = s | ((s & 0x7f7f_7f7f_7f7f_7f7f) << 1) | ((s & 0xfefe_fefe_fefe_fefe) >> 1);
    x | (x << 8) | (x >> 8)
}

#[inline]
fn propagate_intra_brick_26(reached: &mut [u64; BRICK_DIM], allowed: &[u64; BRICK_DIM]) {
    loop {
        let mut changed = false;
        for lz in 0..BRICK_DIM {
            let cur = reached[lz];
            let mut next = dilate_xy8(cur);
            if lz > 0 {
                next |= dilate_xy8(reached[lz - 1]);
            }
            if lz + 1 < BRICK_DIM {
                next |= dilate_xy8(reached[lz + 1]);
            }
            next &= allowed[lz];
            if next != cur {
                reached[lz] = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Transfers reached bits from `src` across a 6-connected face `(dx, dy, dz)` into a neighbor brick.
#[inline]
fn transfer_face_6(
    src: &[u64; BRICK_DIM],
    dx: isize,
    dy: isize,
    dz: isize,
) -> [u64; BRICK_DIM] {
    let mut dst = [0u64; BRICK_DIM];
    match (dx, dy, dz) {
        (1, 0, 0) => {
            for z in 0..BRICK_DIM {
                dst[z] = (src[z] & 0x8080_8080_8080_8080) >> 7;
            }
        }
        (-1, 0, 0) => {
            for z in 0..BRICK_DIM {
                dst[z] = (src[z] & 0x0101_0101_0101_0101) << 7;
            }
        }
        (0, 1, 0) => {
            for z in 0..BRICK_DIM {
                dst[z] = (src[z] & 0xff00_0000_0000_0000) >> 56;
            }
        }
        (0, -1, 0) => {
            for z in 0..BRICK_DIM {
                dst[z] = (src[z] & 0x0000_0000_0000_00ff) << 56;
            }
        }
        (0, 0, 1) => {
            dst[0] = src[BRICK_DIM - 1];
        }
        (0, 0, -1) => {
            dst[BRICK_DIM - 1] = src[0];
        }
        _ => {}
    }
    dst
}

/// Transfers reached bits from `src` across any 26-neighbor offset `(dx, dy, dz)` into neighbor.
#[inline]
fn transfer_neighbor_26(
    src: &[u64; BRICK_DIM],
    dx: isize,
    dy: isize,
    dz: isize,
) -> [u64; BRICK_DIM] {
    let project_xy = |s: u64| -> u64 {
        let mut x = match dx {
            1 => (s & 0x8080_8080_8080_8080) >> 7,
            -1 => (s & 0x0101_0101_0101_0101) << 7,
            _ => s,
        };
        if dx != 0 {
            x = x | (x << 8) | (x >> 8);
        }
        let mut y = match dy {
            1 => (s & 0xff00_0000_0000_0000) >> 56,
            -1 => (s & 0x0000_0000_0000_00ff) << 56,
            _ => x,
        };
        if dy != 0 {
            y = match dx {
                1 => {
                    let c = (s & 0x8080_8080_8080_8080) >> 7;
                    if dy == 1 {
                        (c & 0xff00_0000_0000_0000) >> 56
                    } else {
                        (c & 0x0000_0000_0000_00ff) << 56
                    }
                }
                -1 => {
                    let c = (s & 0x0101_0101_0101_0101) << 7;
                    if dy == 1 {
                        (c & 0xff00_0000_0000_0000) >> 56
                    } else {
                        (c & 0x0000_0000_0000_00ff) << 56
                    }
                }
                _ => y | ((y & 0x7f7f_7f7f_7f7f_7f7f) << 1) | ((y & 0xfefe_fefe_fefe_fefe) >> 1),
            };
        } else if dx == 0 {
            y = dilate_xy8(s);
        }
        y
    };

    let mut dst = [0u64; BRICK_DIM];
    match dz {
        1 => {
            dst[0] = project_xy(src[BRICK_DIM - 1]);
        }
        -1 => {
            dst[BRICK_DIM - 1] = project_xy(src[0]);
        }
        0 => {
            for z in 0..BRICK_DIM {
                let mut acc = project_xy(src[z]);
                if z > 0 {
                    acc |= project_xy(src[z - 1]);
                }
                if z + 1 < BRICK_DIM {
                    acc |= project_xy(src[z + 1]);
                }
                dst[z] = acc;
            }
        }
        _ => {}
    }
    dst
}

#[inline]
fn apply_incoming_to_brick(
    reached: &mut [u64; BRICK_DIM],
    allowed: &[u64; BRICK_DIM],
    incoming: &[u64; BRICK_DIM],
    connectivity_26: bool,
) -> bool {
    let mut added = false;
    for z in 0..BRICK_DIM {
        let bits = incoming[z] & allowed[z];
        if (bits & !reached[z]) != 0 {
            reached[z] |= bits;
            added = true;
        }
    }
    if added {
        if connectivity_26 {
            propagate_intra_brick_26(reached, allowed);
        } else {
            propagate_intra_brick_6(reached, allowed);
        }
    }
    added
}

/// Runs brick-accelerated 6-connected exterior void flood-fill over `grid`.
fn flood_fill_exterior_6(grid: &SparseBrickGrid) -> (Vec<bool>, Vec<[u64; BRICK_DIM]>) {
    let total = grid.total_bricks();
    let mut all_reached = vec![false; total];
    let mut mixed_reached = vec![[0u64; BRICK_DIM]; grid.mixed.len()];
    let mut in_queue = vec![false; total];
    let mut queue = VecDeque::new();

    for b_idx in 0..total {
        match grid.slots[b_idx] {
            BRICK_EXTERIOR_AIR => {
                all_reached[b_idx] = true;
                in_queue[b_idx] = true;
                queue.push_back(b_idx);
            }
            BRICK_ALL_VOID | BRICK_ALL_SOLID => {}
            idx => {
                let mb = &grid.mixed[idx as usize];
                if !is_zero_mask(&mb.ext_seed_bits) {
                    let r = &mut mixed_reached[idx as usize];
                    for z in 0..BRICK_DIM {
                        r[z] = mb.ext_seed_bits[z] & mb.void_bits[z];
                    }
                    propagate_intra_brick_6(r, &mb.void_bits);
                    if !is_zero_mask(r) {
                        in_queue[b_idx] = true;
                        queue.push_back(b_idx);
                    }
                }
            }
        }
    }

    const DIRS_6: [(isize, isize, isize); 6] = [
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
    ];

    while let Some(b_idx) = queue.pop_front() {
        in_queue[b_idx] = false;
        let src_bits: [u64; BRICK_DIM] = match grid.slots[b_idx] {
            BRICK_EXTERIOR_AIR | BRICK_ALL_VOID => [u64::MAX; BRICK_DIM],
            BRICK_ALL_SOLID => continue,
            idx => mixed_reached[idx as usize],
        };
        let (ibx, iby, ibz) = grid.brick_coords(b_idx);

        for (dx, dy, dz) in DIRS_6 {
            let nbx = ibx as isize + dx;
            let nby = iby as isize + dy;
            let nbz = ibz as isize + dz;
            if nbx < 0
                || nby < 0
                || nbz < 0
                || nbx >= grid.bx as isize
                || nby >= grid.by as isize
                || nbz >= grid.bz as isize
            {
                continue;
            }
            let nb_idx = grid.brick_index(nbx as usize, nby as usize, nbz as usize);
            match grid.slots[nb_idx] {
                BRICK_ALL_SOLID | BRICK_EXTERIOR_AIR => {}
                BRICK_ALL_VOID => {
                    if !all_reached[nb_idx] {
                        let incoming = transfer_face_6(&src_bits, dx, dy, dz);
                        if !is_zero_mask(&incoming) {
                            all_reached[nb_idx] = true;
                            if !in_queue[nb_idx] {
                                in_queue[nb_idx] = true;
                                queue.push_back(nb_idx);
                            }
                        }
                    }
                }
                n_idx => {
                    let incoming = transfer_face_6(&src_bits, dx, dy, dz);
                    let allowed = &grid.mixed[n_idx as usize].void_bits;
                    let target = &mut mixed_reached[n_idx as usize];
                    if apply_incoming_to_brick(target, allowed, &incoming, false)
                        && !in_queue[nb_idx]
                    {
                        in_queue[nb_idx] = true;
                        queue.push_back(nb_idx);
                    }
                }
            }
        }
    }

    (all_reached, mixed_reached)
}

/// Counts 6-connected blind trapped void components exceeding `max_speck_voxels`.
fn count_trapped_components(
    grid: &SparseBrickGrid,
    all_reached: &[bool],
    mixed_reached: &[[u64; BRICK_DIM]],
    max_speck_voxels: usize,
) -> (usize, usize, Option<Point3<f64>>) {
    let total = grid.total_bricks();
    let mut unreached_mixed = vec![[0u64; BRICK_DIM]; grid.mixed.len()];
    let mut any_unreached = false;
    for b_idx in 0..total {
        match grid.slots[b_idx] {
            BRICK_ALL_VOID if !all_reached[b_idx] => {
                any_unreached = true;
            }
            BRICK_ALL_VOID | BRICK_EXTERIOR_AIR | BRICK_ALL_SOLID => {}
            idx => {
                let i = idx as usize;
                let mb = &grid.mixed[i];
                let mr = &mixed_reached[i];
                for z in 0..BRICK_DIM {
                    let u = mb.void_bits[z] & !mr[z];
                    unreached_mixed[i][z] = u;
                    if u != 0 {
                        any_unreached = true;
                    }
                }
            }
        }
    }
    if !any_unreached {
        return (0, 0, None);
    }

    const DIRS_6: [(isize, isize, isize); 6] = [
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
    ];

    let mut visited_all = vec![false; total];
    let mut visited_mixed = vec![[0u64; BRICK_DIM]; grid.mixed.len()];
    let mut trapped_voxels = 0usize;
    let mut trapped_components = 0usize;
    let mut max_comp_size = 0usize;
    let mut sample_point = None;
    let mut queue = VecDeque::new();

    for start_b in 0..total {
        loop {
            let mut seed = [0u64; BRICK_DIM];
            match grid.slots[start_b] {
                BRICK_ALL_VOID if !all_reached[start_b] && !visited_all[start_b] => {
                    visited_all[start_b] = true;
                    seed = [u64::MAX; BRICK_DIM];
                }
                BRICK_ALL_VOID | BRICK_EXTERIOR_AIR | BRICK_ALL_SOLID => break,
                idx => {
                    let i = idx as usize;
                    let mut rem_mask = [0u64; BRICK_DIM];
                    for z in 0..BRICK_DIM {
                        rem_mask[z] = unreached_mixed[i][z] & !visited_mixed[i][z];
                    }
                    let Some((lx, ly, lz)) = first_set_voxel(&rem_mask) else {
                        break;
                    };
                    let (w, bit) = bit_index(lx, ly, lz);
                    seed[w] = bit;
                    visited_mixed[i][w] |= bit;
                    propagate_intra_brick_6(&mut seed, &unreached_mixed[i]);
                    for z in 0..BRICK_DIM {
                        visited_mixed[i][z] |= seed[z];
                    }
                }
            }

            // Track component delta per brick as we expand 6-connected across bricks.
            let mut comp_voxels = popcount_mask(&seed);
            let comp_first_pt = first_set_voxel(&seed)
                .map(|(lx, ly, lz)| grid.voxel_center(start_b, lx, ly, lz));
            queue.push_back((start_b, seed));

            while let Some((b_idx, frontier)) = queue.pop_front() {
                let (ibx, iby, ibz) = grid.brick_coords(b_idx);
                for (dx, dy, dz) in DIRS_6 {
                    let nbx = ibx as isize + dx;
                    let nby = iby as isize + dy;
                    let nbz = ibz as isize + dz;
                    if nbx < 0
                        || nby < 0
                        || nbz < 0
                        || nbx >= grid.bx as isize
                        || nby >= grid.by as isize
                        || nbz >= grid.bz as isize
                    {
                        continue;
                    }
                    let nb_idx = grid.brick_index(nbx as usize, nby as usize, nbz as usize);
                    match grid.slots[nb_idx] {
                        BRICK_ALL_VOID if !all_reached[nb_idx] && !visited_all[nb_idx] => {
                            let incoming = transfer_face_6(&frontier, dx, dy, dz);
                            if !is_zero_mask(&incoming) {
                                visited_all[nb_idx] = true;
                                comp_voxels += BRICK_VOXELS;
                                queue.push_back((nb_idx, [u64::MAX; BRICK_DIM]));
                            }
                        }
                        BRICK_ALL_VOID | BRICK_EXTERIOR_AIR | BRICK_ALL_SOLID => {}
                        n_idx => {
                            let ni = n_idx as usize;
                            let incoming = transfer_face_6(&frontier, dx, dy, dz);
                            let mut new_bits = [0u64; BRICK_DIM];
                            for z in 0..BRICK_DIM {
                                new_bits[z] =
                                    incoming[z] & unreached_mixed[ni][z] & !visited_mixed[ni][z];
                            }
                            if !is_zero_mask(&new_bits) {
                                let mut full_brick_vis = visited_mixed[ni];
                                for z in 0..BRICK_DIM {
                                    full_brick_vis[z] |= new_bits[z];
                                }
                                propagate_intra_brick_6(&mut full_brick_vis, &unreached_mixed[ni]);
                                let mut delta = [0u64; BRICK_DIM];
                                for z in 0..BRICK_DIM {
                                    delta[z] = full_brick_vis[z] & !visited_mixed[ni][z];
                                    visited_mixed[ni][z] = full_brick_vis[z];
                                }
                                let added = popcount_mask(&delta);
                                if added > 0 {
                                    comp_voxels += added;
                                    queue.push_back((nb_idx, delta));
                                }
                            }
                        }
                    }
                }
            }

            if comp_voxels > max_speck_voxels {
                trapped_components += 1;
                trapped_voxels += comp_voxels;
                if comp_voxels > max_comp_size {
                    max_comp_size = comp_voxels;
                    sample_point = comp_first_pt;
                }
            }
        }
    }

    (trapped_voxels, trapped_components, sample_point)
}

/// 1D Felzenszwalb-Huttenlocher exact squared Euclidean Distance Transform.
///
/// Computes `out[q] = min_p ((q - p)^2 + f[p])` in `O(n)` time.
fn edt_1d(f: &[u32], out: &mut [u32], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let Some(first_finite) = f.iter().position(|&val| val < EDT_INF) else {
        for slot in out.iter_mut() {
            *slot = EDT_INF;
        }
        return;
    };

    let mut k = 0usize;
    v[0] = first_finite;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for (q, &fq_u32) in f.iter().enumerate().skip(first_finite + 1) {
        if fq_u32 >= EDT_INF {
            continue;
        }
        let fq = fq_u32 as f64;
        let qf = q as f64;
        loop {
            let vk = v[k] as f64;
            let fvk = f[v[k]] as f64;
            let s = ((fq + qf * qf) - (fvk + vk * vk)) / (2.0 * (qf - vk));
            if s <= z[k] {
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
        }
    }

    let mut k_idx = 0usize;
    for (q, out_slot) in out.iter_mut().enumerate() {
        let qf = q as f64;
        while z[k_idx + 1] < qf {
            k_idx += 1;
        }
        let dx = q as i64 - v[k_idx] as i64;
        let val = (dx * dx) as u64 + f[v[k_idx]] as u64;
        *out_slot = val.min(EDT_INF as u64) as u32;
    }
}

/// Sparse storage for 3D squared-EDT values `[u16; 512]` over active + halo bricks.
struct SparseEdtBuffer {
    /// Per-brick index into `data` (`u32::MAX` if brick has no EDT storage).
    edt_slots: Vec<u32>,
    /// Inverse map from `data` slot index to brick index in `grid`.
    slot_to_brick: Vec<usize>,
    /// Starting index in `data` for each Z-slab `0..=bz` (for disjoint mutable Z-slab parallelization).
    z_slab_offsets: Vec<usize>,
    data: Vec<[u16; BRICK_VOXELS]>,
}

impl SparseEdtBuffer {
    fn allocate(grid: &SparseBrickGrid, halo_bricks: usize) -> Self {
        let total = grid.total_bricks();
        let mut needs_storage = vec![false; total];
        let h = halo_bricks as isize;

        for b_idx in 0..total {
            match grid.slots[b_idx] {
                BRICK_ALL_VOID => {
                    needs_storage[b_idx] = true;
                }
                BRICK_EXTERIOR_AIR | BRICK_ALL_SOLID => {}
                _ => {
                    needs_storage[b_idx] = true;
                    let (ibx, iby, ibz) = grid.brick_coords(b_idx);
                    for dz in -h..=h {
                        let nbz = ibz as isize + dz;
                        if nbz < 0 || nbz >= grid.bz as isize {
                            continue;
                        }
                        for dy in -h..=h {
                            let nby = iby as isize + dy;
                            if nby < 0 || nby >= grid.by as isize {
                                continue;
                            }
                            for dx in -h..=h {
                                let nbx = ibx as isize + dx;
                                if nbx < 0 || nbx >= grid.bx as isize {
                                    continue;
                                }
                                let nb_idx =
                                    grid.brick_index(nbx as usize, nby as usize, nbz as usize);
                                if grid.slots[nb_idx] == BRICK_EXTERIOR_AIR {
                                    needs_storage[nb_idx] = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut edt_slots = vec![u32::MAX; total];
        let mut slot_to_brick = Vec::new();
        let mut z_slab_offsets = Vec::with_capacity(grid.bz + 1);
        let mut count = 0u32;
        let slab_bricks = grid.bx * grid.by;
        for ibz in 0..grid.bz {
            z_slab_offsets.push(count as usize);
            let start = ibz * slab_bricks;
            for (offset, &need) in needs_storage[start..start + slab_bricks].iter().enumerate() {
                if need {
                    edt_slots[start + offset] = count;
                    slot_to_brick.push(start + offset);
                    count += 1;
                }
            }
        }
        z_slab_offsets.push(count as usize);
        let data = vec![[EDT_INF as u16; BRICK_VOXELS]; count as usize];
        Self {
            edt_slots,
            slot_to_brick,
            z_slab_offsets,
            data,
        }
    }
}

#[inline]
fn edt_voxel_idx(lx: usize, ly: usize, lz: usize) -> usize {
    (lz * BRICK_DIM + ly) * BRICK_DIM + lx
}

/// Runs separable 3D squared-EDT on `buf` where `feature_fn(b_idx)` returns `[u64; 8]` bitmask of
/// zero-distance seed voxels (`1` = distance 0, `0` = infinity).
fn compute_sparse_edt_3d<M: Fn(usize) -> [u64; BRICK_DIM] + Sync>(
    grid: &SparseBrickGrid,
    buf: &mut SparseEdtBuffer,
    feature_mask: M,
) {
    let bx = grid.bx;
    let by = grid.by;
    let bz = grid.bz;
    let nx = bx * BRICK_DIM;
    let ny = by * BRICK_DIM;
    let nz = bz * BRICK_DIM;

    let mut slabs: Vec<(usize, usize, &mut [[u16; BRICK_VOXELS]])> = Vec::with_capacity(bz);
    let mut rest = buf.data.as_mut_slice();
    for ibz in 0..bz {
        let z_base = buf.z_slab_offsets[ibz];
        let len = buf.z_slab_offsets[ibz + 1] - z_base;
        let (head, tail) = rest.split_at_mut(len);
        slabs.push((ibz, z_base, head));
        rest = tail;
    }

    let edt_slots = &buf.edt_slots;
    let process_z_slab = |(ibz, z_base, slab_data): (usize, usize, &mut [[u16; BRICK_VOXELS]])| {
        if slab_data.is_empty() {
            return;
        }
        let mut row_masks = vec![[0u64; BRICK_DIM]; bx];
        let mut f_x = vec![EDT_INF; nx];

        // Pass 1: X-axis exact 1D distance squared from binary feature bits within slab `ibz`.
        for iby in 0..by {
            let mut row_has_feature = false;
            let mut row_has_storage = false;
            for ibx in 0..bx {
                let b_idx = grid.brick_index(ibx, iby, ibz);
                if edt_slots[b_idx] != u32::MAX {
                    row_has_storage = true;
                }
                let mask = feature_mask(b_idx);
                row_masks[ibx] = mask;
                if !is_zero_mask(&mask) {
                    row_has_feature = true;
                }
            }
            if !row_has_storage {
                continue;
            }
            if !row_has_feature {
                for ibx in 0..bx {
                    let slot = edt_slots[grid.brick_index(ibx, iby, ibz)];
                    if slot != u32::MAX {
                        slab_data[(slot as usize) - z_base].fill(EDT_INF as u16);
                    }
                }
                continue;
            }

            for lz in 0..BRICK_DIM {
                for ly in 0..BRICK_DIM {
                    let mut dist = EDT_INF;
                    for (ibx, mask) in row_masks.iter().enumerate() {
                        let row_byte = ((mask[lz] >> (ly * BRICK_DIM)) & 0xff) as u8;
                        if row_byte == 0 {
                            for lx in 0..BRICK_DIM {
                                dist = (dist + 1).min(EDT_INF);
                                f_x[ibx * BRICK_DIM + lx] = dist;
                            }
                        } else if row_byte == 0xff {
                            dist = 0;
                            for lx in 0..BRICK_DIM {
                                f_x[ibx * BRICK_DIM + lx] = 0;
                            }
                        } else {
                            for lx in 0..BRICK_DIM {
                                if ((row_byte >> lx) & 1) != 0 {
                                    dist = 0;
                                } else {
                                    dist = (dist + 1).min(EDT_INF);
                                }
                                f_x[ibx * BRICK_DIM + lx] = dist;
                            }
                        }
                    }

                    let mut b_dist = EDT_INF;
                    for ibx in (0..bx).rev() {
                        let slot = edt_slots[grid.brick_index(ibx, iby, ibz)];
                        for lx in (0..BRICK_DIM).rev() {
                            let gx = ibx * BRICK_DIM + lx;
                            b_dist = if f_x[gx] == 0 {
                                0
                            } else {
                                (b_dist + 1).min(f_x[gx])
                            };
                            f_x[gx] = b_dist;
                        }
                        if slot != u32::MAX {
                            let brick_arr = &mut slab_data[(slot as usize) - z_base];
                            for lx in 0..BRICK_DIM {
                                let d = f_x[ibx * BRICK_DIM + lx];
                                let d2 = (d * d).min(EDT_INF);
                                brick_arr[edt_voxel_idx(lx, ly, lz)] = d2 as u16;
                            }
                        }
                    }
                }
            }
        }

        // Pass 2: Y-axis parabolic 1D EDT within slab `ibz`.
        let mut f_y = vec![EDT_INF; ny];
        let mut out_y = vec![EDT_INF; ny];
        let mut v_y = vec![0usize; ny];
        let mut z_y = vec![0.0f64; ny + 1];

        for ibx in 0..bx {
            let mut col_has_storage = false;
            for iby in 0..by {
                if edt_slots[grid.brick_index(ibx, iby, ibz)] != u32::MAX {
                    col_has_storage = true;
                    break;
                }
            }
            if !col_has_storage {
                continue;
            }

            for lz in 0..BRICK_DIM {
                for lx in 0..BRICK_DIM {
                    for iby in 0..by {
                        let b_idx = grid.brick_index(ibx, iby, ibz);
                        let slot = edt_slots[b_idx];
                        if slot != u32::MAX {
                            let brick_arr = &slab_data[(slot as usize) - z_base];
                            for ly in 0..BRICK_DIM {
                                f_y[iby * BRICK_DIM + ly] =
                                    brick_arr[edt_voxel_idx(lx, ly, lz)] as u32;
                            }
                        } else {
                            let mask = feature_mask(b_idx);
                            let word = mask[lz];
                            for ly in 0..BRICK_DIM {
                                let is_feat = ((word >> (ly * BRICK_DIM + lx)) & 1) != 0;
                                f_y[iby * BRICK_DIM + ly] = if is_feat { 0 } else { EDT_INF };
                            }
                        }
                    }

                    edt_1d(&f_y, &mut out_y, &mut v_y, &mut z_y);

                    for iby in 0..by {
                        let b_idx = grid.brick_index(ibx, iby, ibz);
                        let slot = edt_slots[b_idx];
                        if slot != u32::MAX {
                            let brick_arr = &mut slab_data[(slot as usize) - z_base];
                            for ly in 0..BRICK_DIM {
                                brick_arr[edt_voxel_idx(lx, ly, lz)] =
                                    out_y[iby * BRICK_DIM + ly].min(EDT_INF) as u16;
                            }
                        }
                    }
                }
            }
        }
    };

    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    slabs.into_par_iter().for_each(process_z_slab);

    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    slabs.into_iter().for_each(process_z_slab);

    // Pass 3: Z-axis parabolic 1D EDT.
    let mut f_z = vec![EDT_INF; nz];
    let mut out_z = vec![EDT_INF; nz];
    let mut v_z = vec![0usize; nz];
    let mut z_z = vec![0.0f64; nz + 1];

    for iby in 0..by {
        for ibx in 0..bx {
            let mut col_has_storage = false;
            for ibz in 0..bz {
                if buf.edt_slots[grid.brick_index(ibx, iby, ibz)] != u32::MAX {
                    col_has_storage = true;
                    break;
                }
            }
            if !col_has_storage {
                continue;
            }

            for ly in 0..BRICK_DIM {
                for lx in 0..BRICK_DIM {
                    for ibz in 0..bz {
                        let b_idx = grid.brick_index(ibx, iby, ibz);
                        let slot = buf.edt_slots[b_idx];
                        if slot != u32::MAX {
                            let brick_arr = &buf.data[slot as usize];
                            for lz in 0..BRICK_DIM {
                                f_z[ibz * BRICK_DIM + lz] =
                                    brick_arr[edt_voxel_idx(lx, ly, lz)] as u32;
                            }
                        } else {
                            let mask = feature_mask(b_idx);
                            for lz in 0..BRICK_DIM {
                                let is_feat = ((mask[lz] >> (ly * BRICK_DIM + lx)) & 1) != 0;
                                f_z[ibz * BRICK_DIM + lz] = if is_feat { 0 } else { EDT_INF };
                            }
                        }
                    }

                    edt_1d(&f_z, &mut out_z, &mut v_z, &mut z_z);

                    for ibz in 0..bz {
                        let b_idx = grid.brick_index(ibx, iby, ibz);
                        let slot = buf.edt_slots[b_idx];
                        if slot != u32::MAX {
                            let brick_arr = &mut buf.data[slot as usize];
                            for lz in 0..BRICK_DIM {
                                brick_arr[edt_voxel_idx(lx, ly, lz)] =
                                    out_z[ibz * BRICK_DIM + lz].min(EDT_INF) as u16;
                            }
                        }
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct OpeningEval {
    flushable_void_fraction: f64,
    isolated_core_voxels: usize,
}

#[inline]
fn pore_diameter_to_thresholds(diameter_mm: f64, voxel_mm: f64) -> (u32, u32) {
    if diameter_mm <= 0.0 {
        return (1, 1);
    }
    let r_mm = 0.5 * diameter_mm;
    let r_core_vox = ((r_mm / voxel_mm) - 0.6).max(0.5);
    let r_core_sq = (r_core_vox * r_core_vox).ceil().max(1.0) as u32;
    let r_dilate_vox = (r_mm / voxel_mm).ceil().max(1.0) as u32;
    let r_dilate_sq = r_dilate_vox * r_dilate_vox;
    (r_core_sq, r_dilate_sq)
}

#[inline]
fn diameter_from_core_sq(r_core_sq: u32, voxel_mm: f64) -> f64 {
    2.0 * ((r_core_sq as f64).sqrt() + 0.6) * voxel_mm
}

fn evaluate_opening(
    grid: &SparseBrickGrid,
    solid_edt: &SparseEdtBuffer,
    dilate_buf: &mut SparseEdtBuffer,
    interior_void_voxels: usize,
    r_core_sq: u32,
    r_dilate_sq: u32,
    max_speck_voxels: usize,
    skip_dilation_if_isolated: bool,
) -> OpeningEval {
    let total = grid.total_bricks();
    let compute_core_mask = |&b_idx: &usize| -> [u64; BRICK_DIM] {
        let e_slot = solid_edt.edt_slots[b_idx] as usize;
        let void_mask = grid.void_mask_for_brick(b_idx);
        let d2_arr = &solid_edt.data[e_slot];
        let mut c_mask = [0u64; BRICK_DIM];
        for lz in 0..BRICK_DIM {
            let vw = void_mask[lz];
            if vw == 0 {
                continue;
            }
            let z_off = lz * BRICK_DIM * BRICK_DIM;
            let mut cw = 0u64;
            for ly in 0..BRICK_DIM {
                let row_off = z_off + ly * BRICK_DIM;
                let row_bits = (vw >> (ly * BRICK_DIM)) & 0xff;
                if row_bits == 0 {
                    continue;
                }
                for lx in 0..BRICK_DIM {
                    if ((row_bits >> lx) & 1) != 0 && (d2_arr[row_off + lx] as u32) >= r_core_sq {
                        cw |= 1u64 << (ly * BRICK_DIM + lx);
                    }
                }
            }
            c_mask[lz] = cw;
        }
        c_mask
    };

    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    let core_masks: Vec<[u64; BRICK_DIM]> = solid_edt
        .slot_to_brick
        .par_iter()
        .map(compute_core_mask)
        .collect();

    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    let core_masks: Vec<[u64; BRICK_DIM]> = solid_edt
        .slot_to_brick
        .iter()
        .map(compute_core_mask)
        .collect();

    // Flood-fill 26-connected exterior core `C_ext` seeded from ExteriorAir bricks/voxels.
    let mut core_all_reached = vec![false; total];
    let mut core_stored_reached = vec![[0u64; BRICK_DIM]; solid_edt.data.len()];
    let mut in_queue = vec![false; total];
    let mut queue = VecDeque::new();

    for b_idx in 0..total {
        let e_slot = solid_edt.edt_slots[b_idx];
        match grid.slots[b_idx] {
            BRICK_EXTERIOR_AIR => {
                if e_slot == u32::MAX {
                    core_all_reached[b_idx] = true;
                    in_queue[b_idx] = true;
                    queue.push_back(b_idx);
                } else {
                    let cm = &core_masks[e_slot as usize];
                    core_stored_reached[e_slot as usize] = *cm;
                    if !is_zero_mask(cm) {
                        in_queue[b_idx] = true;
                        queue.push_back(b_idx);
                    }
                }
            }
            BRICK_ALL_SOLID | BRICK_ALL_VOID => {}
            idx => {
                if e_slot != u32::MAX {
                    let mb = &grid.mixed[idx as usize];
                    let cm = &core_masks[e_slot as usize];
                    let r = &mut core_stored_reached[e_slot as usize];
                    for z in 0..BRICK_DIM {
                        r[z] = mb.ext_seed_bits[z] & cm[z];
                    }
                    propagate_intra_brick_26(r, cm);
                    if !is_zero_mask(r) {
                        in_queue[b_idx] = true;
                        queue.push_back(b_idx);
                    }
                }
            }
        }
    }

    while let Some(b_idx) = queue.pop_front() {
        in_queue[b_idx] = false;
        let e_slot = solid_edt.edt_slots[b_idx];
        let src_bits: [u64; BRICK_DIM] = if e_slot == u32::MAX {
            if core_all_reached[b_idx] {
                [u64::MAX; BRICK_DIM]
            } else {
                continue;
            }
        } else {
            core_stored_reached[e_slot as usize]
        };
        let (ibx, iby, ibz) = grid.brick_coords(b_idx);

        for dz in -1isize..=1 {
            let nbz = ibz as isize + dz;
            if nbz < 0 || nbz >= grid.bz as isize {
                continue;
            }
            for dy in -1isize..=1 {
                let nby = iby as isize + dy;
                if nby < 0 || nby >= grid.by as isize {
                    continue;
                }
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let nbx = ibx as isize + dx;
                    if nbx < 0 || nbx >= grid.bx as isize {
                        continue;
                    }
                    let nb_idx = grid.brick_index(nbx as usize, nby as usize, nbz as usize);
                    if grid.slots[nb_idx] == BRICK_ALL_SOLID {
                        continue;
                    }
                    let n_eslot = solid_edt.edt_slots[nb_idx];
                    if n_eslot == u32::MAX {
                        if grid.slots[nb_idx] == BRICK_EXTERIOR_AIR && !core_all_reached[nb_idx] {
                            let incoming = transfer_neighbor_26(&src_bits, dx, dy, dz);
                            if !is_zero_mask(&incoming) {
                                core_all_reached[nb_idx] = true;
                                if !in_queue[nb_idx] {
                                    in_queue[nb_idx] = true;
                                    queue.push_back(nb_idx);
                                }
                            }
                        }
                    } else {
                        let incoming = transfer_neighbor_26(&src_bits, dx, dy, dz);
                        let allowed = &core_masks[n_eslot as usize];
                        let target = &mut core_stored_reached[n_eslot as usize];
                        if apply_incoming_to_brick(target, allowed, &incoming, true)
                            && !in_queue[nb_idx]
                        {
                            in_queue[nb_idx] = true;
                            queue.push_back(nb_idx);
                        }
                    }
                }
            }
        }
    }

    // Count isolated core pockets (`C \ C_ext`) exceeding `max_speck_voxels`.
    let mut isolated_core_voxels = 0usize;
    let mut unreached_core = vec![[0u64; BRICK_DIM]; solid_edt.data.len()];
    let mut any_isolated_core = false;
    for b_idx in 0..total {
        let e_slot = solid_edt.edt_slots[b_idx];
        if e_slot != u32::MAX {
            let ei = e_slot as usize;
            for z in 0..BRICK_DIM {
                let u = core_masks[ei][z] & !core_stored_reached[ei][z];
                unreached_core[ei][z] = u;
                if u != 0 {
                    any_isolated_core = true;
                }
            }
        }
    }
    if any_isolated_core {
        let mut vis = vec![[0u64; BRICK_DIM]; solid_edt.data.len()];
        let mut cqueue = VecDeque::new();
        for start_b in 0..total {
            let e_slot = solid_edt.edt_slots[start_b];
            if e_slot == u32::MAX {
                continue;
            }
            let ei = e_slot as usize;
            loop {
                let mut rem = [0u64; BRICK_DIM];
                for z in 0..BRICK_DIM {
                    rem[z] = unreached_core[ei][z] & !vis[ei][z];
                }
                let Some((lx, ly, lz)) = first_set_voxel(&rem) else {
                    break;
                };
                let mut seed = [0u64; BRICK_DIM];
                let (w, bit) = bit_index(lx, ly, lz);
                seed[w] = bit;
                vis[ei][w] |= bit;
                propagate_intra_brick_26(&mut seed, &unreached_core[ei]);
                for z in 0..BRICK_DIM {
                    vis[ei][z] |= seed[z];
                }
                let mut comp_sz = popcount_mask(&seed);
                cqueue.push_back((start_b, seed));
                while let Some((b_idx, frontier)) = cqueue.pop_front() {
                    let (ibx, iby, ibz) = grid.brick_coords(b_idx);
                    for dz in -1isize..=1 {
                        let nbz = ibz as isize + dz;
                        if nbz < 0 || nbz >= grid.bz as isize {
                            continue;
                        }
                        for dy in -1isize..=1 {
                            let nby = iby as isize + dy;
                            if nby < 0 || nby >= grid.by as isize {
                                continue;
                            }
                            for dx in -1isize..=1 {
                                if dx == 0 && dy == 0 && dz == 0 {
                                    continue;
                                }
                                let nbx = ibx as isize + dx;
                                if nbx < 0 || nbx >= grid.bx as isize {
                                    continue;
                                }
                                let nb_idx =
                                    grid.brick_index(nbx as usize, nby as usize, nbz as usize);
                                let nes = solid_edt.edt_slots[nb_idx];
                                if nes == u32::MAX {
                                    continue;
                                }
                                let nei = nes as usize;
                                let incoming = transfer_neighbor_26(&frontier, dx, dy, dz);
                                let mut full_vis = vis[nei];
                                let mut has_new = false;
                                for z in 0..BRICK_DIM {
                                    let add = incoming[z] & unreached_core[nei][z] & !vis[nei][z];
                                    if add != 0 {
                                        full_vis[z] |= add;
                                        has_new = true;
                                    }
                                }
                                if has_new {
                                    propagate_intra_brick_26(&mut full_vis, &unreached_core[nei]);
                                    let mut delta = [0u64; BRICK_DIM];
                                    for z in 0..BRICK_DIM {
                                        delta[z] = full_vis[z] & !vis[nei][z];
                                        vis[nei][z] = full_vis[z];
                                    }
                                    let added = popcount_mask(&delta);
                                    if added > 0 {
                                        comp_sz += added;
                                        cqueue.push_back((nb_idx, delta));
                                    }
                                }
                            }
                        }
                    }
                }
                if comp_sz > max_speck_voxels {
                    isolated_core_voxels += comp_sz;
                    if skip_dilation_if_isolated {
                        return OpeningEval {
                            flushable_void_fraction: 0.0,
                            isolated_core_voxels,
                        };
                    }
                }
            }
        }
    }

    // Dilate `C_ext` by `r_dilate_sq` via 3D squared-EDT from `C_ext`.
    compute_sparse_edt_3d(grid, dilate_buf, |b_idx| {
        let e_slot = solid_edt.edt_slots[b_idx];
        if e_slot != u32::MAX {
            core_stored_reached[e_slot as usize]
        } else if core_all_reached[b_idx] {
            [u64::MAX; BRICK_DIM]
        } else {
            [0; BRICK_DIM]
        }
    });

    let mut flushable_in_shell = 0usize;
    for &(b_idx, count) in &grid.all_void_in_shell_counts {
        if grid.slots[b_idx] == BRICK_EXTERIOR_AIR {
            flushable_in_shell += count as usize;
            continue;
        }
        let d_slot = dilate_buf.edt_slots[b_idx];
        if d_slot == u32::MAX {
            continue;
        }
        let d2_arr = &dilate_buf.data[d_slot as usize];
        let reached_count = d2_arr.iter().filter(|&&d2| (d2 as u32) <= r_dilate_sq).count();
        // Approximation when an AllVoid brick only partially overlaps [0, liner_thickness_mm]:
        // scale proportionally if all 512 voxels weren't inside the shell, or exact when full.
        if count as usize == BRICK_VOXELS {
            flushable_in_shell += reached_count;
        } else {
            let frac = reached_count as f64 / BRICK_VOXELS as f64;
            flushable_in_shell += (count as f64 * frac).round() as usize;
        }
    }

    for mb in &grid.mixed {
        let d_slot = dilate_buf.edt_slots[mb.brick_idx];
        if d_slot == u32::MAX {
            continue;
        }
        let d2_arr = &dilate_buf.data[d_slot as usize];
        for lz in 0..BRICK_DIM {
            let sw = mb.in_shell_bits[lz] & mb.void_bits[lz];
            if sw == 0 {
                continue;
            }
            for ly in 0..BRICK_DIM {
                for lx in 0..BRICK_DIM {
                    let bit = 1u64 << (ly * BRICK_DIM + lx);
                    if (sw & bit) != 0 && (d2_arr[edt_voxel_idx(lx, ly, lz)] as u32) <= r_dilate_sq
                    {
                        flushable_in_shell += 1;
                    }
                }
            }
        }
    }

    let flushable_void_fraction = if interior_void_voxels > 0 {
        (flushable_in_shell as f64 / interior_void_voxels as f64).min(1.0)
    } else {
        0.0
    };

    OpeningEval {
        flushable_void_fraction,
        isolated_core_voxels,
    }
}

/// Validates SDF flushability, blind-cavity connectivity, and hydraulic pore diameters using an
/// interval-pruned sparse `8x8x8` bit-packed brick grid.
///
/// - Uses 6-connected exterior void flood-fill (Jordan dual of 26-connected solid struts).
/// - Fails loudly with [`OpError::TrappedVoidDetected`] if any trapped cavity exceeds
///   `config.max_isolated_speck_voxels` (`2` by default).
/// - Fails loudly with [`OpError::DrainageViolation`] if open channels violate
///   `config.min_hydraulic_pore_mm` (`2.0 mm` by default).
pub fn validate_sdf_flushability<F: IntervalField + ?Sized, S: IntervalField + ?Sized>(
    liner_field: &F,
    limb_sdf: &S,
    config: &FlushabilityConfig,
) -> OpResult<FlushabilityReport> {
    config.validate()?;
    #[cfg(not(target_arch = "wasm32"))]
    let start_time = std::time::Instant::now();

    let grid = build_sparse_brick_grid(liner_field, limb_sdf, config)?;
    let (all_reached, mixed_reached) = flood_fill_exterior_6(&grid);

    let (trapped_void_voxels, trapped_components, sample_trap) = count_trapped_components(
        &grid,
        &all_reached,
        &mixed_reached,
        config.max_isolated_speck_voxels,
    );

    if trapped_void_voxels > 0 {
        let sample_desc = sample_trap
            .map(|p| format!("sample=({:.2}, {:.2}, {:.2}) mm", p.x, p.y, p.z))
            .unwrap_or_else(|| "no sample".to_string());
        return Err(OpError::trapped_void_detected(
            trapped_void_voxels,
            trapped_components,
            config.voxel_size_mm,
            format!("blind internal void pocket(s) unreachable from exterior ({sample_desc})"),
        ));
    }

    let mut interior_void_voxels = 0usize;
    let mut drained_void_voxels = 0usize;
    for &(b_idx, count) in &grid.all_void_in_shell_counts {
        interior_void_voxels += count as usize;
        if all_reached[b_idx] {
            drained_void_voxels += count as usize;
        }
    }
    for (i, mb) in grid.mixed.iter().enumerate() {
        let mut in_shell_void = [0u64; BRICK_DIM];
        let mut drained_shell = [0u64; BRICK_DIM];
        for z in 0..BRICK_DIM {
            let v = mb.void_bits[z] & mb.in_shell_bits[z];
            in_shell_void[z] = v;
            drained_shell[z] = v & mixed_reached[i][z];
        }
        interior_void_voxels += popcount_mask(&in_shell_void);
        drained_void_voxels += popcount_mask(&drained_shell);
    }

    if interior_void_voxels > 0 && drained_void_voxels == 0 {
        return Err(OpError::DrainageViolation(
            "no interior shell void voxels connect to exterior drainage".to_string(),
        ));
    }

    let h = config.voxel_size_mm;
    let max_probe_mm = config.min_hydraulic_pore_mm.max(6.0);
    let r_probe_vox = ((0.5 * max_probe_mm) / h).ceil() as usize;
    let halo_bricks = (r_probe_vox / BRICK_DIM).max(1);

    let (min_channel_diameter_mm, flushable_void_fraction) = if interior_void_voxels == 0
        || config.min_hydraulic_pore_mm == 0.0
    {
        (
            if interior_void_voxels == 0 { 0.0 } else { max_probe_mm },
            if interior_void_voxels == 0 { 0.0 } else { 1.0 },
        )
    } else {
        let mut solid_edt = SparseEdtBuffer::allocate(&grid, halo_bricks);
        compute_sparse_edt_3d(&grid, &mut solid_edt, |b_idx| match grid.slots[b_idx] {
            BRICK_ALL_SOLID => [u64::MAX; BRICK_DIM],
            BRICK_ALL_VOID | BRICK_EXTERIOR_AIR => [0; BRICK_DIM],
            idx => {
                let vb = &grid.mixed[idx as usize].void_bits;
                let mut sb = [0u64; BRICK_DIM];
                for z in 0..BRICK_DIM {
                    sb[z] = !vb[z];
                }
                sb
            }
        });

        let mut dilate_buf = SparseEdtBuffer::allocate(&grid, halo_bricks);

        let (req_core_sq, req_dilate_sq) =
            pore_diameter_to_thresholds(config.min_hydraulic_pore_mm, h);
        let req_eval = evaluate_opening(
            &grid,
            &solid_edt,
            &mut dilate_buf,
            interior_void_voxels,
            req_core_sq,
            req_dilate_sq,
            config.max_isolated_speck_voxels,
            false,
        );

        let passes_req = req_eval.isolated_core_voxels <= config.max_isolated_speck_voxels
            && req_eval.flushable_void_fraction >= config.min_flushable_void_fraction;

        // Measure minimum effective channel diameter via discrete core-threshold probing.
        let mut min_diam = 0.0;
        if passes_req {
            min_diam = config.min_hydraulic_pore_mm;
            let mut probe_d = config.min_hydraulic_pore_mm + h;
            let mut prev_core_sq = req_core_sq;
            let mut candidates = Vec::new();
            while probe_d <= 8.0 {
                let (c_sq, d_sq) = pore_diameter_to_thresholds(probe_d, h);
                if c_sq != prev_core_sq {
                    prev_core_sq = c_sq;
                    candidates.push((c_sq, d_sq));
                }
                probe_d += h;
            }
            let mut lo = 0usize;
            let mut hi = candidates.len();
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let (c_sq, d_sq) = candidates[mid];
                let ev = evaluate_opening(
                    &grid,
                    &solid_edt,
                    &mut dilate_buf,
                    interior_void_voxels,
                    c_sq,
                    d_sq,
                    config.max_isolated_speck_voxels,
                    true,
                );
                if ev.isolated_core_voxels <= config.max_isolated_speck_voxels
                    && ev.flushable_void_fraction >= config.min_flushable_void_fraction
                {
                    min_diam = min_diam.max(diameter_from_core_sq(c_sq, h));
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
        } else {
            let mut probe_d = h;
            let mut prev_core_sq = 0u32;
            while probe_d < config.min_hydraulic_pore_mm {
                let (c_sq, d_sq) = pore_diameter_to_thresholds(probe_d, h);
                if c_sq < req_core_sq && c_sq != prev_core_sq {
                    prev_core_sq = c_sq;
                    let ev = evaluate_opening(
                        &grid,
                        &solid_edt,
                        &mut dilate_buf,
                        interior_void_voxels,
                        c_sq,
                        d_sq,
                        config.max_isolated_speck_voxels,
                        true,
                    );
                    if ev.isolated_core_voxels <= config.max_isolated_speck_voxels
                        && ev.flushable_void_fraction >= config.min_flushable_void_fraction
                    {
                        min_diam = diameter_from_core_sq(c_sq, h);
                    } else {
                        break;
                    }
                }
                probe_d += 0.5 * h;
            }
            return Err(OpError::DrainageViolation(format!(
                "hydraulic pore check failed: measured min_channel_diameter={min_diam:.2} mm < required {:.2} mm (flushable_void_fraction={:.3}, isolated_core_voxels={})",
                config.min_hydraulic_pore_mm,
                req_eval.flushable_void_fraction,
                req_eval.isolated_core_voxels
            )));
        }

        (min_diam, req_eval.flushable_void_fraction)
    };

    #[cfg(not(target_arch = "wasm32"))]
    let elapsed_ms = start_time.elapsed().as_secs_f64() * 1000.0;
    #[cfg(target_arch = "wasm32")]
    let elapsed_ms = 0.0;

    Ok(FlushabilityReport {
        trapped_void_voxels,
        trapped_components,
        min_channel_diameter_mm,
        flushable_void_fraction,
        interior_void_voxels,
        drained_void_voxels,
        active_bricks: grid.mixed.len(),
        total_bricks: grid.total_bricks(),
        voxel_size_mm: config.voxel_size_mm,
        elapsed_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use op_core::{eval_lipschitz_interval, ScalarField};

    struct TestSphere(Point3<f64>, f64);
    impl ScalarField for TestSphere {
        fn eval(&self, p: Point3<f64>) -> f64 {
            (p - self.0).norm() - self.1
        }
    }
    impl IntervalField for TestSphere {
        fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
            eval_lipschitz_interval(self, min, max, 1.0)
        }
    }

    #[test]
    fn sparse_edt_matches_bruteforce_on_small_grid() {
        let mut f = vec![EDT_INF; 24];
        f[3] = 0;
        f[14] = 0;
        f[19] = 4;
        let mut out = vec![0u32; 24];
        let mut v = vec![0usize; 24];
        let mut z = vec![0.0f64; 25];
        edt_1d(&f, &mut out, &mut v, &mut z);

        for (q, &got) in out.iter().enumerate() {
            let mut expected = EDT_INF;
            for (p, &fp) in f.iter().enumerate() {
                if fp < EDT_INF {
                    let dx = q as i32 - p as i32;
                    expected = expected.min((dx * dx) as u32 + fp);
                }
            }
            assert_eq!(got, expected, "mismatch at q={q}");
        }
    }

    #[test]
    fn sparse_3d_edt_matches_bruteforce_across_multiple_bricks() {
        let field = TestSphere(Point3::new(0.0, 0.0, 0.0), 4.2);
        let limb = op_core::ConstantField::new(1.0).unwrap();
        let cfg = FlushabilityConfig::new(
            Point3::new(-6.0, -6.0, -6.0),
            Point3::new(6.0, 6.0, 6.0),
            6.0,
        )
        .unwrap()
        .with_voxel_size_mm(1.0)
        .unwrap();
        let grid = build_sparse_brick_grid(&field, &limb, &cfg).unwrap();
        let mut sparse_edt = SparseEdtBuffer::allocate(&grid, 1);
        compute_sparse_edt_3d(&grid, &mut sparse_edt, |b_idx| match grid.slots[b_idx] {
            BRICK_ALL_SOLID => [u64::MAX; BRICK_DIM],
            BRICK_ALL_VOID | BRICK_EXTERIOR_AIR => [0; BRICK_DIM],
            idx => {
                let vb = &grid.mixed[idx as usize].void_bits;
                let mut sb = [0u64; BRICK_DIM];
                for z in 0..BRICK_DIM {
                    sb[z] = !vb[z];
                }
                sb
            }
        });

        // Collect all solid voxel global coordinates.
        let mut solid_pts = Vec::new();
        for ibz in 0..grid.bz {
            for iby in 0..grid.by {
                for ibx in 0..grid.bx {
                    let b_idx = grid.brick_index(ibx, iby, ibz);
                    let vm = grid.void_mask_for_brick(b_idx);
                    for lz in 0..BRICK_DIM {
                        for ly in 0..BRICK_DIM {
                            for lx in 0..BRICK_DIM {
                                let (_, bit) = bit_index(lx, ly, lz);
                                if (vm[lz] & bit) == 0 {
                                    solid_pts.push((
                                        (ibx * BRICK_DIM + lx) as i32,
                                        (iby * BRICK_DIM + ly) as i32,
                                        (ibz * BRICK_DIM + lz) as i32,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(!solid_pts.is_empty());

        for b_idx in 0..grid.total_bricks() {
            let e_slot = sparse_edt.edt_slots[b_idx];
            if e_slot == u32::MAX {
                continue;
            }
            let (ibx, iby, ibz) = grid.brick_coords(b_idx);
            let arr = &sparse_edt.data[e_slot as usize];
            for lz in 0..BRICK_DIM {
                for ly in 0..BRICK_DIM {
                    for lx in 0..BRICK_DIM {
                        let gx = (ibx * BRICK_DIM + lx) as i32;
                        let gy = (iby * BRICK_DIM + ly) as i32;
                        let gz = (ibz * BRICK_DIM + lz) as i32;
                        let got = arr[edt_voxel_idx(lx, ly, lz)] as i32;
                        let mut expected = EDT_INF as i32;
                        for &(sx, sy, sz) in &solid_pts {
                            let d2 = (gx - sx).pow(2) + (gy - sy).pow(2) + (gz - sz).pow(2);
                            if d2 < expected {
                                expected = d2;
                            }
                        }
                        if expected <= 64 {
                            assert_eq!(got, expected, "3D EDT mismatch at ({gx}, {gy}, {gz})");
                        }
                    }
                }
            }
        }
    }
}
