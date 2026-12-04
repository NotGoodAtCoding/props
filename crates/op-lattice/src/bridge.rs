//! Conservative interval SDF bridge combining `op_core::IntervalField` shells (`limb_sdf`,
//! `socket_inner_sdf`, `SdfGrid`) with `fidget` lattice evaluators for octree pruning.
//!
//! Sign convention: `< 0` inside solid, `0` on surface, `> 0` outside/void. All coordinates
//! are strictly in millimeters (`mm`, right-handed Z-up).

use std::cell::RefCell;
use std::fmt;

use fidget::context::Tree;
use fidget::eval::{BulkEvaluator, Function, TracingEvaluator};
use fidget::shape::{EzShape, ShapeBulkEval, ShapeTape};
use fidget::types::Interval;
use fidget::vm::{VmFunction, VmShape};
use nalgebra::Point3;
use op_core::{band_interval, validate_aabb, IntervalField, OpError, OpResult, ScalarField};

#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
use fidget::jit::{JitFunction, JitShape};

#[cfg(not(all(feature = "native", not(target_arch = "wasm32"))))]
type VmFloatTape = ShapeTape<<<VmFunction as Function>::FloatSliceEval as BulkEvaluator>::Tape>;
type VmIntervalTape =
    ShapeTape<<<VmFunction as Function>::IntervalEval as TracingEvaluator>::Tape>;

#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
type JitFloatTape = ShapeTape<<<JitFunction as Function>::FloatSliceEval as BulkEvaluator>::Tape>;

/// Classification of an octree bounding box from conservative interval bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellClass {
    /// Strictly outside solid (`lo > 0.0`): safe to prune as empty void.
    EmptyOutside,
    /// Strictly inside solid (`hi < 0.0`): safe to prune as solid interior.
    FullInside,
    /// Interval straddles zero (`lo <= 0.0 && hi >= 0.0`): may contain isosurface.
    Straddling,
}

/// Classifies a `(lo, hi)` interval into [`CellClass`], rejecting non-finite or inverted bounds.
pub fn classify_interval(lo: f64, hi: f64) -> OpResult<CellClass> {
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Err(OpError::SdfError(format!(
            "invalid interval bounds ({lo}, {hi}) during cell classification"
        )));
    }
    if lo > 0.0 {
        Ok(CellClass::EmptyOutside)
    } else if hi < 0.0 {
        Ok(CellClass::FullInside)
    } else {
        Ok(CellClass::Straddling)
    }
}

#[inline]
fn f64_to_f32_down(v: f64) -> f32 {
    let f = v as f32;
    if !f.is_finite() {
        return f;
    }
    if (f as f64) > v {
        if f == 0.0 {
            -f32::MIN_POSITIVE
        } else if f > 0.0 {
            f32::from_bits(f.to_bits() - 1)
        } else {
            f32::from_bits(f.to_bits() + 1)
        }
    } else {
        f
    }
}

#[inline]
fn f64_to_f32_up(v: f64) -> f32 {
    let f = v as f32;
    if !f.is_finite() {
        return f;
    }
    if (f as f64) < v {
        if f == 0.0 {
            f32::MIN_POSITIVE
        } else if f > 0.0 {
            f32::from_bits(f.to_bits() + 1)
        } else {
            f32::from_bits(f.to_bits() - 1)
        }
    } else {
        f
    }
}

/// Precompiled dual-target `fidget` evaluator implementing [`ScalarField`] and [`IntervalField`].
///
/// Uses `fidget::jit` on native builds and `fidget::vm` under `--no-default-features` / `wasm32`,
/// while keeping conservative `f32`-to-`f64` interval bounds for octree pruning.
pub struct FidgetIntervalField {
    tree: Tree,
    #[cfg(not(all(feature = "native", not(target_arch = "wasm32"))))]
    vm_float_tape: VmFloatTape,
    vm_interval_tape: VmIntervalTape,
    #[cfg(all(feature = "native", not(target_arch = "wasm32")))]
    jit_float_tape: JitFloatTape,
}

impl fmt::Debug for FidgetIntervalField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FidgetIntervalField").finish_non_exhaustive()
    }
}

impl Clone for FidgetIntervalField {
    fn clone(&self) -> Self {
        Self::new(self.tree.clone())
    }
}

impl FidgetIntervalField {
    /// Compiles a `fidget::context::Tree` into reusable point and interval evaluation tapes.
    pub fn new(tree: Tree) -> Self {
        let vm_shape = VmShape::from(tree.clone());
        #[cfg(not(all(feature = "native", not(target_arch = "wasm32"))))]
        let vm_float_tape = vm_shape.ez_float_slice_tape();
        let vm_interval_tape = vm_shape.ez_interval_tape();

        #[cfg(all(feature = "native", not(target_arch = "wasm32")))]
        let jit_float_tape = {
            let jit_shape = JitShape::from(tree.clone());
            jit_shape.ez_float_slice_tape()
        };

        Self {
            tree,
            #[cfg(not(all(feature = "native", not(target_arch = "wasm32"))))]
            vm_float_tape,
            vm_interval_tape,
            #[cfg(all(feature = "native", not(target_arch = "wasm32")))]
            jit_float_tape,
        }
    }

    /// Returns a reference to the underlying `fidget::context::Tree`.
    pub fn tree(&self) -> &Tree {
        &self.tree
    }

    /// Evaluates a single point with explicit finite-coordinate and finite-result validation.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in FidgetIntervalField::try_eval: {p:?}"
            )));
        }
        let v = self.eval(p);
        if !v.is_finite() {
            return Err(OpError::SdfError(format!(
                "fidget evaluation produced non-finite value {v} at {p:?}"
            )));
        }
        Ok(v)
    }

    /// Evaluates conservative interval bounds over `[min, max]` with explicit validation.
    pub fn try_eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> OpResult<(f64, f64)> {
        validate_aabb(min, max)?;
        let (lo, hi) = self.eval_interval(min, max);
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(OpError::SdfError(format!(
                "fidget interval evaluation produced invalid bounds ({lo}, {hi}) on [{min:?}, {max:?}]"
            )));
        }
        Ok((lo, hi))
    }

    fn eval_slice_checked(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        out.clear();
        if points.is_empty() {
            return Ok(());
        }
        for (i, p) in points.iter().enumerate() {
            if !p.coords.iter().all(|v| v.is_finite()) {
                return Err(OpError::invalid_parameter(
                    "points",
                    format!("point {i} has non-finite coordinates"),
                ));
            }
        }

        let mut eval_with = |scratch: &mut FidgetSliceScratch| -> OpResult<()> {
            scratch.xs.clear();
            scratch.ys.clear();
            scratch.zs.clear();
            scratch.xs.reserve(points.len());
            scratch.ys.reserve(points.len());
            scratch.zs.reserve(points.len());
            for p in points {
                scratch.xs.push(p.x as f32);
                scratch.ys.push(p.y as f32);
                scratch.zs.push(p.z as f32);
            }

            #[cfg(all(feature = "native", not(target_arch = "wasm32")))]
            let slice = scratch
                .eval
                .eval(&self.jit_float_tape, &scratch.xs, &scratch.ys, &scratch.zs)
                .map_err(|err| OpError::SdfError(format!("fidget JIT eval failed: {err}")))?;

            #[cfg(not(all(feature = "native", not(target_arch = "wasm32"))))]
            let slice = scratch
                .eval
                .eval(&self.vm_float_tape, &scratch.xs, &scratch.ys, &scratch.zs)
                .map_err(|err| OpError::SdfError(format!("fidget VM eval failed: {err}")))?;

            let slice: &[f32] = &slice;
            out.reserve(slice.len());
            for (i, &v) in slice.iter().enumerate() {
                if !v.is_finite() {
                    return Err(OpError::SdfError(format!(
                        "fidget batch evaluation produced non-finite value {v} at sample {i}"
                    )));
                }
                out.push(v as f64);
            }
            Ok(())
        };

        FIDGET_SLICE_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                eval_with(&mut scratch)
            } else {
                let mut fallback = FidgetSliceScratch::new();
                eval_with(&mut fallback)
            }
        })
    }

    /// Evaluates a batch of points using SIMD slice evaluation (`JitShape` native, `VmShape` WASM).
    pub fn eval_batch(&self, points: &[Point3<f64>]) -> OpResult<Vec<f64>> {
        let mut out = Vec::with_capacity(points.len());
        self.eval_slice_checked(points, &mut out)?;
        Ok(out)
    }
}

struct FidgetSliceScratch {
    xs: Vec<f32>,
    ys: Vec<f32>,
    zs: Vec<f32>,
    #[cfg(all(feature = "native", not(target_arch = "wasm32")))]
    eval: ShapeBulkEval<<JitFunction as Function>::FloatSliceEval>,
    #[cfg(not(all(feature = "native", not(target_arch = "wasm32"))))]
    eval: ShapeBulkEval<<VmFunction as Function>::FloatSliceEval>,
}

impl FidgetSliceScratch {
    fn new() -> Self {
        Self {
            xs: Vec::new(),
            ys: Vec::new(),
            zs: Vec::new(),
            #[cfg(all(feature = "native", not(target_arch = "wasm32")))]
            eval: JitShape::new_float_slice_eval(),
            #[cfg(not(all(feature = "native", not(target_arch = "wasm32"))))]
            eval: VmShape::new_float_slice_eval(),
        }
    }
}

thread_local! {
    static FIDGET_SLICE_SCRATCH: RefCell<FidgetSliceScratch> =
        RefCell::new(FidgetSliceScratch::new());
}

impl ScalarField for FidgetIntervalField {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        let xs = [p.x as f32];
        let ys = [p.y as f32];
        let zs = [p.z as f32];

        FIDGET_SLICE_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                #[cfg(all(feature = "native", not(target_arch = "wasm32")))]
                let res = scratch.eval.eval(&self.jit_float_tape, &xs, &ys, &zs);
                #[cfg(not(all(feature = "native", not(target_arch = "wasm32"))))]
                let res = scratch.eval.eval(&self.vm_float_tape, &xs, &ys, &zs);
                match res {
                    Ok(slice) => slice[0] as f64,
                    Err(_) => f64::NAN,
                }
            } else {
                #[cfg(all(feature = "native", not(target_arch = "wasm32")))]
                {
                    let mut eval = JitShape::new_float_slice_eval();
                    match eval.eval(&self.jit_float_tape, &xs, &ys, &zs) {
                        Ok(slice) => slice[0] as f64,
                        Err(_) => f64::NAN,
                    }
                }
                #[cfg(not(all(feature = "native", not(target_arch = "wasm32"))))]
                {
                    let mut eval = VmShape::new_float_slice_eval();
                    match eval.eval(&self.vm_float_tape, &xs, &ys, &zs) {
                        Ok(slice) => slice[0] as f64,
                        Err(_) => f64::NAN,
                    }
                }
            }
        })
    }

    fn eval_slice_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) {
        if self.eval_slice_checked(points, out).is_err() {
            out.clear();
            out.reserve(points.len());
            for &p in points {
                out.push(self.eval(p));
            }
        }
    }
}

impl IntervalField for FidgetIntervalField {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if !min.coords.iter().all(|v| v.is_finite())
            || !max.coords.iter().all(|v| v.is_finite())
            || min.x > max.x
            || min.y > max.y
            || min.z > max.z
        {
            return (f64::NAN, f64::NAN);
        }

        let ix = Interval::new(f64_to_f32_down(min.x), f64_to_f32_up(max.x));
        let iy = Interval::new(f64_to_f32_down(min.y), f64_to_f32_up(max.y));
        let iz = Interval::new(f64_to_f32_down(min.z), f64_to_f32_up(max.z));

        let mut eval = VmShape::new_interval_eval();
        match eval.eval(&self.vm_interval_tape, ix, iy, iz) {
            Ok((out, _trace)) if !out.has_nan() => {
                let lo = out.lower() as f64;
                let hi = out.upper() as f64;
                // Small conservative margin covers f32 rounding between float slice eval and interval bounds.
                let eps = 1e-5 * (1.0 + lo.abs().max(hi.abs()));
                (lo - eps, hi + eps)
            }
            _ => (f64::NAN, f64::NAN),
        }
    }
}

/// Closed shell volume defined between an inner SDF (`inner <= 0` inside limb)
/// and an outer SDF (`outer <= 0` inside outer liner/socket wall).
///
/// Evaluates `max(-inner(p), outer(p))`, so points inside the shell wall have `<= 0`.
#[derive(Debug, Clone)]
pub struct ShellRegion<L, O> {
    inner: L,
    outer: O,
}

impl<L, O> ShellRegion<L, O> {
    /// Creates a shell region bounded internally by `inner` and externally by `outer`.
    pub fn new(inner: L, outer: O) -> Self {
        Self { inner, outer }
    }

    /// Returns a reference to the inner boundary field.
    pub fn inner(&self) -> &L {
        &self.inner
    }

    /// Returns a reference to the outer boundary field.
    pub fn outer(&self) -> &O {
        &self.outer
    }
}

impl<L: ScalarField, O: ScalarField> ScalarField for ShellRegion<L, O> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        (-self.inner.eval(p)).max(self.outer.eval(p))
    }
}

impl<L: IntervalField, O: IntervalField> IntervalField for ShellRegion<L, O> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (in_lo, in_hi) = self.inner.eval_interval(min, max);
        let (out_lo, out_hi) = self.outer.eval_interval(min, max);
        ((-in_hi).max(out_lo), (-in_lo).max(out_hi))
    }
}

/// Constant-thickness shell around an inner [`IntervalField`] (`outer(p) = inner(p) - thickness_mm`).
///
/// Uses the identity `max(-d, d - t) = |d - t/2| - t/2` for tighter interval bounds with a
/// single query to the underlying inner field.
#[derive(Debug, Clone)]
pub struct UniformShellRegion<F> {
    inner: F,
    thickness_mm: f64,
}

impl<F> UniformShellRegion<F> {
    /// Creates a uniform shell region of thickness `thickness_mm > 0`.
    pub fn new(inner: F, thickness_mm: f64) -> OpResult<Self> {
        if !thickness_mm.is_finite() || thickness_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "thickness_mm",
                "shell thickness must be finite and > 0 mm",
            ));
        }
        Ok(Self {
            inner,
            thickness_mm,
        })
    }

    /// Returns the underlying inner boundary field.
    pub fn inner(&self) -> &F {
        &self.inner
    }

    /// Returns the shell thickness in millimeters (`mm`).
    pub const fn thickness_mm(&self) -> f64 {
        self.thickness_mm
    }
}

impl<F: ScalarField> ScalarField for UniformShellRegion<F> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        let d = self.inner.eval(p);
        (-d).max(d - self.thickness_mm)
    }
}

impl<F: IntervalField> IntervalField for UniformShellRegion<F> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (d_lo, d_hi) = self.inner.eval_interval(min, max);
        let half_t = 0.5 * self.thickness_mm;
        band_interval(d_lo, d_hi, half_t, half_t)
    }
}

/// Axial Z-slab SDF (`<= 0` for `z_min_mm <= z <= z_max_mm`) with exact interval bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AxialZSlab {
    z_min_mm: f64,
    z_max_mm: f64,
}

impl AxialZSlab {
    /// Creates a validated axial Z-slab `[z_min_mm, z_max_mm]` (`mm`).
    pub fn new(z_min_mm: f64, z_max_mm: f64) -> OpResult<Self> {
        if !z_min_mm.is_finite() || !z_max_mm.is_finite() || z_min_mm >= z_max_mm {
            return Err(OpError::invalid_parameter(
                "z_bounds",
                "axial Z-slab requires finite z_min_mm < z_max_mm",
            ));
        }
        Ok(Self { z_min_mm, z_max_mm })
    }

    pub const fn z_min_mm(&self) -> f64 {
        self.z_min_mm
    }

    pub const fn z_max_mm(&self) -> f64 {
        self.z_max_mm
    }
}

impl ScalarField for AxialZSlab {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        (self.z_min_mm - p.z).max(p.z - self.z_max_mm)
    }
}

impl IntervalField for AxialZSlab {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let z0 = min.z.min(max.z);
        let z1 = min.z.max(max.z);
        let z_mid = 0.5 * (self.z_min_mm + self.z_max_mm);
        let half_h = 0.5 * (self.z_max_mm - self.z_min_mm);
        band_interval(z0, z1, z_mid, half_h)
    }
}

/// Conservative CSG intersection (`max(a, b)`) of two [`IntervalField`]s.
#[derive(Debug, Clone)]
pub struct IntervalIntersection<A, B> {
    pub a: A,
    pub b: B,
}

impl<A, B> IntervalIntersection<A, B> {
    pub fn new(a: A, b: B) -> Self {
        Self { a, b }
    }
}

impl<A: ScalarField, B: ScalarField> ScalarField for IntervalIntersection<A, B> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.a.eval(p).max(self.b.eval(p))
    }
}

impl<A: IntervalField, B: IntervalField> IntervalField for IntervalIntersection<A, B> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (a_lo, a_hi) = self.a.eval_interval(min, max);
        let (b_lo, b_hi) = self.b.eval_interval(min, max);
        (a_lo.max(b_lo), a_hi.max(b_hi))
    }
}

/// Conservative CSG union (`min(a, b)`) of two [`IntervalField`]s.
#[derive(Debug, Clone)]
pub struct IntervalUnion<A, B> {
    pub a: A,
    pub b: B,
}

impl<A, B> IntervalUnion<A, B> {
    pub fn new(a: A, b: B) -> Self {
        Self { a, b }
    }
}

impl<A: ScalarField, B: ScalarField> ScalarField for IntervalUnion<A, B> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.a.eval(p).min(self.b.eval(p))
    }
}

impl<A: IntervalField, B: IntervalField> IntervalField for IntervalUnion<A, B> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (a_lo, a_hi) = self.a.eval_interval(min, max);
        let (b_lo, b_hi) = self.b.eval_interval(min, max);
        (a_lo.min(b_lo), a_hi.min(b_hi))
    }
}

/// Conservative CSG difference (`max(a, -b)`) subtracting `b` from `a`.
#[derive(Debug, Clone)]
pub struct IntervalDifference<A, B> {
    pub a: A,
    pub b: B,
}

impl<A, B> IntervalDifference<A, B> {
    pub fn new(a: A, b: B) -> Self {
        Self { a, b }
    }
}

impl<A: ScalarField, B: ScalarField> ScalarField for IntervalDifference<A, B> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.a.eval(p).max(-self.b.eval(p))
    }
}

impl<A: IntervalField, B: IntervalField> IntervalField for IntervalDifference<A, B> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (a_lo, a_hi) = self.a.eval_interval(min, max);
        let (b_lo, b_hi) = self.b.eval_interval(min, max);
        (a_lo.max(-b_hi), a_hi.max(-b_lo))
    }
}

/// Polynomial smooth minimum `smin(a, b, k)` (monotonically non-decreasing in both `a` and `b`).
#[inline]
pub fn smooth_min(a: f64, b: f64, k_mm: f64) -> f64 {
    if k_mm <= 0.0 {
        return a.min(b);
    }
    let h = (0.5 + 0.5 * (b - a) / k_mm).clamp(0.0, 1.0);
    b + h * (a - b) - k_mm * h * (1.0 - h)
}

/// Polynomial smooth maximum `smax(a, b, k) = -smin(-a, -b, k)`.
#[inline]
pub fn smooth_max(a: f64, b: f64, k_mm: f64) -> f64 {
    -smooth_min(-a, -b, k_mm)
}

/// Conservative smooth CSG union (`smin(a, b, k_mm)`).
#[derive(Debug, Clone)]
pub struct IntervalSmoothUnion<A, B> {
    a: A,
    b: B,
    k_mm: f64,
}

impl<A, B> IntervalSmoothUnion<A, B> {
    /// Creates a smooth union with fillet radius `k_mm > 0`.
    pub fn new(a: A, b: B, k_mm: f64) -> OpResult<Self> {
        if !k_mm.is_finite() || k_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "k_mm",
                "smooth union radius k_mm must be finite and > 0 mm",
            ));
        }
        Ok(Self { a, b, k_mm })
    }

    pub const fn k_mm(&self) -> f64 {
        self.k_mm
    }

    pub fn a(&self) -> &A {
        &self.a
    }

    pub fn b(&self) -> &B {
        &self.b
    }
}

impl<A: ScalarField, B: ScalarField> ScalarField for IntervalSmoothUnion<A, B> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        smooth_min(self.a.eval(p), self.b.eval(p), self.k_mm)
    }
}

impl<A: IntervalField, B: IntervalField> IntervalField for IntervalSmoothUnion<A, B> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (a_lo, a_hi) = self.a.eval_interval(min, max);
        let (b_lo, b_hi) = self.b.eval_interval(min, max);
        (
            smooth_min(a_lo, b_lo, self.k_mm),
            smooth_min(a_hi, b_hi, self.k_mm),
        )
    }
}

/// Conservative smooth CSG intersection (`smax(a, b, k_mm)`).
#[derive(Debug, Clone)]
pub struct IntervalSmoothIntersection<A, B> {
    a: A,
    b: B,
    k_mm: f64,
}

impl<A, B> IntervalSmoothIntersection<A, B> {
    /// Creates a smooth intersection with fillet radius `k_mm > 0`.
    pub fn new(a: A, b: B, k_mm: f64) -> OpResult<Self> {
        if !k_mm.is_finite() || k_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "k_mm",
                "smooth intersection radius k_mm must be finite and > 0 mm",
            ));
        }
        Ok(Self { a, b, k_mm })
    }

    pub const fn k_mm(&self) -> f64 {
        self.k_mm
    }

    pub fn a(&self) -> &A {
        &self.a
    }

    pub fn b(&self) -> &B {
        &self.b
    }
}

impl<A: ScalarField, B: ScalarField> ScalarField for IntervalSmoothIntersection<A, B> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        smooth_max(self.a.eval(p), self.b.eval(p), self.k_mm)
    }
}

impl<A: IntervalField, B: IntervalField> IntervalField for IntervalSmoothIntersection<A, B> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (a_lo, a_hi) = self.a.eval_interval(min, max);
        let (b_lo, b_hi) = self.b.eval_interval(min, max);
        (
            smooth_max(a_lo, b_lo, self.k_mm),
            smooth_max(a_hi, b_hi, self.k_mm),
        )
    }
}

/// Bridges an anatomical shell [`IntervalField`] (`ShellRegion`, `SdfGrid`, `MeshSdf`, etc.)
/// with an implicit lattice [`IntervalField`] (`FidgetIntervalField`, `BlendedLatticeField`, etc.)
/// via exact interval-bounded CSG intersection `max(shell_sdf, lattice_sdf)` and optional axial clip.
#[derive(Debug, Clone)]
pub struct LatticeBridge<S, L> {
    shell: S,
    lattice: L,
    z_slab: Option<AxialZSlab>,
}

impl<S: IntervalField, L: IntervalField> LatticeBridge<S, L> {
    /// Creates a bridge intersecting `shell` and `lattice` (`max(shell_sdf, lattice_sdf)`).
    pub fn new(shell: S, lattice: L) -> Self {
        Self {
            shell,
            lattice,
            z_slab: None,
        }
    }

    /// Creates a bridge clipped axially to `[z_min_mm, z_max_mm]`.
    pub fn with_z_range(shell: S, lattice: L, z_min_mm: f64, z_max_mm: f64) -> OpResult<Self> {
        let slab = AxialZSlab::new(z_min_mm, z_max_mm)?;
        Ok(Self {
            shell,
            lattice,
            z_slab: Some(slab),
        })
    }

    pub fn shell(&self) -> &S {
        &self.shell
    }

    pub fn lattice(&self) -> &L {
        &self.lattice
    }

    pub fn z_slab(&self) -> Option<AxialZSlab> {
        self.z_slab
    }

    /// Evaluates at point `p` with finite checks.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in LatticeBridge::try_eval: {p:?}"
            )));
        }
        let v = self.eval(p);
        if !v.is_finite() {
            return Err(OpError::SdfError(format!(
                "LatticeBridge evaluation produced non-finite value {v} at {p:?}"
            )));
        }
        Ok(v)
    }

    /// Evaluates conservative interval bounds over `[min, max]` with AABB validation.
    pub fn try_eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> OpResult<(f64, f64)> {
        validate_aabb(min, max)?;
        let (lo, hi) = self.eval_interval(min, max);
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(OpError::SdfError(format!(
                "LatticeBridge interval evaluation produced invalid bounds ({lo}, {hi})"
            )));
        }
        Ok((lo, hi))
    }

    /// Classifies an octree bounding box `[min, max]` for pruning, short-circuiting lattice
    /// interval evaluation whenever the shell/axial bounds alone prove `EmptyOutside`.
    pub fn classify_box(&self, min: Point3<f64>, max: Point3<f64>) -> OpResult<CellClass> {
        validate_aabb(min, max)?;
        let (s_lo, s_hi) = self.shell.eval_interval(min, max);
        let (mut lo, mut hi) = if let Some(slab) = self.z_slab {
            let (z_lo, z_hi) = slab.eval_interval(min, max);
            (s_lo.max(z_lo), s_hi.max(z_hi))
        } else {
            (s_lo, s_hi)
        };
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(OpError::SdfError(format!(
                "LatticeBridge shell interval produced invalid bounds ({lo}, {hi})"
            )));
        }
        if lo > 0.0 {
            return Ok(CellClass::EmptyOutside);
        }
        let (l_lo, l_hi) = self.lattice.eval_interval(min, max);
        lo = lo.max(l_lo);
        hi = hi.max(l_hi);
        classify_interval(lo, hi)
    }
}

impl<S: ScalarField, L: ScalarField> ScalarField for LatticeBridge<S, L> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        let mut val = self.shell.eval(p).max(self.lattice.eval(p));
        if let Some(slab) = self.z_slab {
            val = val.max(slab.eval(p));
        }
        val
    }
}

impl<S: IntervalField, L: IntervalField> IntervalField for LatticeBridge<S, L> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (s_lo, s_hi) = self.shell.eval_interval(min, max);
        let (l_lo, l_hi) = self.lattice.eval_interval(min, max);
        let mut lo = s_lo.max(l_lo);
        let mut hi = s_hi.max(l_hi);
        if let Some(slab) = self.z_slab {
            let (z_lo, z_hi) = slab.eval_interval(min, max);
            lo = lo.max(z_lo);
            hi = hi.max(z_hi);
        }
        (lo, hi)
    }
}

#[cfg(test)]
mod tests {
    use op_core::{DeterministicRng, LinerSocketInterface};
    use op_rectify::{build_coupled_liner_socket_sdfs, generate_transtibial_limb};

    use super::*;
    use crate::unit_cells::gyroid_tree;

    fn assert_field_interval_soundness<F: IntervalField>(field: &F, min: Point3<f64>, max: Point3<f64>, seed: u64) {
        let mut rng = DeterministicRng::new(seed);
        for _ in 0..50 {
            let x0 = rng.range_f64(min.x, max.x - 1.0);
            let y0 = rng.range_f64(min.y, max.y - 1.0);
            let z0 = rng.range_f64(min.z, max.z - 1.0);
            let bmin = Point3::new(x0, y0, z0);
            let bmax = Point3::new(
                x0 + rng.range_f64(0.5, 12.0),
                y0 + rng.range_f64(0.5, 12.0),
                z0 + rng.range_f64(0.5, 12.0),
            );
            let (lo, hi) = field.eval_interval(bmin, bmax);
            assert!(lo.is_finite() && hi.is_finite() && lo <= hi, "bad interval ({lo}, {hi})");
            for _ in 0..16 {
                let p = Point3::new(
                    rng.range_f64(bmin.x, bmax.x),
                    rng.range_f64(bmin.y, bmax.y),
                    rng.range_f64(bmin.z, bmax.z),
                );
                let v = field.eval(p);
                assert!(v.is_finite(), "non-finite eval at {p:?}");
                assert!(
                    v >= lo - 1e-10 && v <= hi + 1e-10,
                    "interval [{lo}, {hi}] failed to bound {v} at {p:?}"
                );
            }
        }
    }

    #[test]
    fn bridge_csg_and_coupled_sdf_grid_interval_soundness() {
        let tt = generate_transtibial_limb(160.0, 52.0, 34.0, 35.0, false, false, 24, 32, 77)
            .expect("synthetic TT limb");
        let iface = LinerSocketInterface::default();
        let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 6.0, &iface).expect("coupled SDFs");

        let limb_grid = coupled.sample_limb_grid(8.0, 4.0).expect("limb SdfGrid");
        let shell = UniformShellRegion::new(limb_grid, 6.0).expect("uniform shell");
        let gyroid = FidgetIntervalField::new(gyroid_tree(24.0, 0.30).expect("gyroid"));
        let bridge = LatticeBridge::with_z_range(shell.clone(), gyroid.clone(), -120.0, 10.0)
            .expect("axial bridge");

        let (bmin, bmax) = coupled.limb_sdf.bounds();
        assert_field_interval_soundness(&gyroid, bmin, bmax, 0xB41D_6E01);
        assert_field_interval_soundness(&shell, bmin, bmax, 0xB41D_6E02);
        assert_field_interval_soundness(&bridge, bmin, bmax, 0xB41D_6E03);

        // Smooth CSG combinators preserve exact interval soundness.
        let sunion = IntervalSmoothUnion::new(shell.clone(), gyroid.clone(), 2.0).unwrap();
        let sinter = IntervalSmoothIntersection::new(shell, gyroid, 2.0).unwrap();
        assert_field_interval_soundness(&sunion, bmin, bmax, 0xB41D_6E04);
        assert_field_interval_soundness(&sinter, bmin, bmax, 0xB41D_6E05);

        // Far-outside box must classify as EmptyOutside for octree pruning.
        let far_min = Point3::new(bmax.x + 25.0, bmax.y + 25.0, -50.0);
        let far_max = Point3::new(bmax.x + 35.0, bmax.y + 35.0, -40.0);
        assert_eq!(
            bridge.classify_box(far_min, far_max).unwrap(),
            CellClass::EmptyOutside
        );

        // Deep-inside limb box must also classify as EmptyOutside for the liner shell,
        // and eval_interval must still conservatively bound eval(p) on outside boxes.
        let core_min = Point3::new(-4.0, -4.0, -60.0);
        let core_max = Point3::new(4.0, 4.0, -52.0);
        assert_eq!(
            bridge.classify_box(core_min, core_max).unwrap(),
            CellClass::EmptyOutside
        );
        let (far_lo, far_hi) = bridge.try_eval_interval(far_min, far_max).unwrap();
        let far_mid = nalgebra::center(&far_min, &far_max);
        let far_val = bridge.try_eval(far_mid).unwrap();
        assert!(far_val >= far_lo - 1e-10 && far_val <= far_hi + 1e-10);

        // Typed OpError checks (no silent clamping).
        assert!(UniformShellRegion::new(bridge.clone(), 0.0).is_err());
        assert!(AxialZSlab::new(10.0, 5.0).is_err());
        assert!(bridge.try_eval(Point3::new(f64::NAN, 0.0, 0.0)).is_err());
        assert!(bridge
            .try_eval_interval(Point3::new(5.0, 0.0, 0.0), Point3::new(1.0, 1.0, 1.0))
            .is_err());
        assert!(classify_interval(5.0, 1.0).is_err());
    }
}
