//! Continuous scalar and conservative interval field contracts and combinators.
//!
//! Coordinates are in millimeters (`mm`, right-handed Z-up).

use std::sync::Arc;

use nalgebra::Point3;
use serde::{Deserialize, Serialize};

use crate::error::{OpError, OpResult};

/// Pointwise continuous scalar field defined over 3D millimeter coordinates.
pub trait ScalarField: Send + Sync {
    /// Evaluates the field at point `p` (`mm`).
    fn eval(&self, p: Point3<f64>) -> f64;

    /// Evaluates the field at every point in `points`, overwriting `out`.
    ///
    /// Default implementation calls [`ScalarField::eval`] pointwise; fields backed by SIMD/JIT
    /// evaluators override this for high-throughput batch evaluation.
    fn eval_slice_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) {
        out.clear();
        out.reserve(points.len());
        for &p in points {
            out.push(self.eval(p));
        }
    }
}

/// Scalar field with conservative axis-aligned bounding-box interval evaluation.
///
/// Used by `fidget` and interval-pruned octree meshers to safely prune empty or solid cells.
pub trait IntervalField: ScalarField {
    /// Returns conservative `(min_val, max_val)` bounds over the AABB `[min, max]`.
    ///
    /// Soundness contract: for all `p` with `min <= p <= max` component-wise,
    /// `min_val <= self.eval(p) <= max_val`.
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64);

    /// Helper computing a conservative Lipschitz interval around `center_val`.
    #[inline]
    fn lipschitz_interval(center_val: f64, half_diag: f64, k: f64) -> (f64, f64)
    where
        Self: Sized,
    {
        lipschitz_interval(center_val, half_diag, k)
    }
}

/// Computes conservative interval bounds `(center_val - k * half_diag, center_val + k * half_diag)`
/// for a `k`-Lipschitz scalar field over an axis-aligned box with half-diagonal `half_diag`.
#[inline]
pub fn lipschitz_interval(center_val: f64, half_diag: f64, k: f64) -> (f64, f64) {
    let radius = k.abs() * half_diag.abs();
    (center_val - radius, center_val + radius)
}

/// Returns the center and Euclidean half-diagonal `0.5 * ||max - min||` of an AABB.
#[inline]
pub fn box_center_and_half_diag(min: Point3<f64>, max: Point3<f64>) -> (Point3<f64>, f64) {
    let center = nalgebra::center(&min, &max);
    let half_diag = 0.5 * (max - min).norm();
    (center, half_diag)
}

/// Exact bounds of `|x - mid| - half_width` over an interval `x in [lo, hi]`.
#[inline]
pub fn band_interval(lo: f64, hi: f64, mid: f64, half_width: f64) -> (f64, f64) {
    let min_abs = if lo <= mid && mid <= hi {
        0.0
    } else {
        (lo - mid).abs().min((hi - mid).abs())
    };
    let max_abs = (lo - mid).abs().max((hi - mid).abs());
    (min_abs - half_width, max_abs - half_width)
}

/// Evaluates conservative Lipschitz interval bounds for any `ScalarField` with constant `lipschitz_k`.
#[inline]
pub fn eval_lipschitz_interval<F: ScalarField + ?Sized>(
    field: &F,
    min: Point3<f64>,
    max: Point3<f64>,
    lipschitz_k: f64,
) -> (f64, f64) {
    let (center, half_diag) = box_center_and_half_diag(min, max);
    lipschitz_interval(field.eval(center), half_diag, lipschitz_k)
}

/// Validates that an AABB `[min, max]` has finite coordinates and `min <= max` on all axes.
pub fn validate_aabb(min: Point3<f64>, max: Point3<f64>) -> OpResult<()> {
    let all_finite = min.coords.iter().all(|v| v.is_finite())
        && max.coords.iter().all(|v| v.is_finite());
    if !all_finite {
        return Err(OpError::SdfError(
            "AABB bounds contain non-finite coordinates".to_string(),
        ));
    }
    if min.x > max.x || min.y > max.y || min.z > max.z {
        return Err(OpError::SdfError(format!(
            "inverted AABB bounds: min={min:?} > max={max:?}"
        )));
    }
    Ok(())
}

impl<T: ScalarField + ?Sized> ScalarField for Arc<T> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        (**self).eval(p)
    }

    #[inline]
    fn eval_slice_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) {
        (**self).eval_slice_into(points, out);
    }
}

impl<T: IntervalField + ?Sized> IntervalField for Arc<T> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        (**self).eval_interval(min, max)
    }
}

impl<T: ScalarField + ?Sized> ScalarField for Box<T> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        (**self).eval(p)
    }

    #[inline]
    fn eval_slice_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) {
        (**self).eval_slice_into(points, out);
    }
}

impl<T: IntervalField + ?Sized> IntervalField for Box<T> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        (**self).eval_interval(min, max)
    }
}

/// Wraps any `ScalarField` with a known Lipschitz constant `k >= 0` to provide `IntervalField`.
#[derive(Debug, Clone)]
pub struct LipschitzIntervalField<F> {
    field: F,
    lipschitz_k: f64,
}

impl<F: ScalarField> LipschitzIntervalField<F> {
    /// Creates a Lipschitz-bounded `IntervalField` wrapper.
    pub fn new(field: F, lipschitz_k: f64) -> OpResult<Self> {
        if !lipschitz_k.is_finite() || lipschitz_k < 0.0 {
            return Err(OpError::invalid_parameter(
                "lipschitz_k",
                "Lipschitz constant must be finite and >= 0",
            ));
        }
        Ok(Self { field, lipschitz_k })
    }

    /// Returns the inner field reference.
    pub fn inner(&self) -> &F {
        &self.field
    }

    /// Returns the Lipschitz constant.
    pub const fn lipschitz_k(&self) -> f64 {
        self.lipschitz_k
    }
}

impl<F: ScalarField> ScalarField for LipschitzIntervalField<F> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.field.eval(p)
    }

    #[inline]
    fn eval_slice_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) {
        self.inner().eval_slice_into(points, out);
    }
}

impl<F: ScalarField> IntervalField for LipschitzIntervalField<F> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        eval_lipschitz_interval(&self.field, min, max, self.lipschitz_k)
    }
}

/// Spatially constant scalar and interval field.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConstantField {
    pub value: f64,
}

impl ConstantField {
    /// Creates a new constant field, rejecting `NaN` or infinite values.
    pub fn new(value: f64) -> OpResult<Self> {
        if !value.is_finite() {
            return Err(OpError::invalid_parameter(
                "value",
                "ConstantField value must be finite",
            ));
        }
        Ok(Self { value })
    }
}

impl ScalarField for ConstantField {
    #[inline]
    fn eval(&self, _p: Point3<f64>) -> f64 {
        self.value
    }
}

impl IntervalField for ConstantField {
    #[inline]
    fn eval_interval(&self, _min: Point3<f64>, _max: Point3<f64>) -> (f64, f64) {
        (self.value, self.value)
    }
}

/// Weighted linear combination `sum_i w_i * f_i(p)` of scalar or interval fields.
#[derive(Debug, Clone)]
pub struct WeightedSumField<F = Arc<dyn ScalarField>> {
    terms: Vec<(F, f64)>,
}

impl<F> WeightedSumField<F> {
    /// Creates a weighted sum from `(field, weight)` pairs.
    pub fn new(terms: Vec<(F, f64)>) -> OpResult<Self> {
        if terms.is_empty() {
            return Err(OpError::invalid_parameter(
                "terms",
                "WeightedSumField requires at least one term",
            ));
        }
        for (i, (_, w)) in terms.iter().enumerate() {
            if !w.is_finite() {
                return Err(OpError::invalid_parameter(
                    "weight",
                    format!("term {i} has non-finite weight"),
                ));
            }
        }
        Ok(Self { terms })
    }

    /// Creates a convex combination by normalizing non-negative weights to sum to `1.0`.
    pub fn normalized(mut terms: Vec<(F, f64)>) -> OpResult<Self> {
        if terms.is_empty() {
            return Err(OpError::invalid_parameter(
                "terms",
                "WeightedSumField requires at least one term",
            ));
        }
        let mut sum = 0.0;
        for (i, (_, w)) in terms.iter().enumerate() {
            if !w.is_finite() || *w < 0.0 {
                return Err(OpError::invalid_parameter(
                    "weight",
                    format!("term {i} weight must be finite and >= 0 for normalization"),
                ));
            }
            sum += *w;
        }
        if sum <= 0.0 {
            return Err(OpError::invalid_parameter(
                "terms",
                "sum of weights must be > 0 for normalization",
            ));
        }
        for (_, w) in &mut terms {
            *w /= sum;
        }
        Ok(Self { terms })
    }

    /// Returns the underlying `(field, weight)` terms.
    pub fn terms(&self) -> &[(F, f64)] {
        &self.terms
    }
}

impl<F: ScalarField> ScalarField for WeightedSumField<F> {
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.terms.iter().map(|(f, w)| *w * f.eval(p)).sum()
    }
}

impl<F: IntervalField> IntervalField for WeightedSumField<F> {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let mut lo = 0.0;
        let mut hi = 0.0;
        for (f, w) in &self.terms {
            let (f_lo, f_hi) = f.eval_interval(min, max);
            if *w >= 0.0 {
                lo += *w * f_lo;
                hi += *w * f_hi;
            } else {
                lo += *w * f_hi;
                hi += *w * f_lo;
            }
        }
        (lo, hi)
    }
}

/// Radial basis kernel shape for anatomical landmark fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum RbfKernel {
    /// Smooth infinite-support Gaussian `exp(-r^2 / (2 * radius^2))`.
    Gaussian,
    /// C^2-continuous compactly supported Wendland kernel `(1 - r/R)_+^4 * (4*r/R + 1)`.
    CompactWendlandC2,
}

impl RbfKernel {
    /// Evaluates the monotonically non-increasing radial kernel at distance `r >= 0` (`mm`).
    #[inline]
    pub fn eval_distance(self, r: f64, radius_mm: f64) -> f64 {
        let r = r.max(0.0);
        match self {
            Self::Gaussian => {
                let u = r / radius_mm;
                (-0.5 * u * u).exp()
            }
            Self::CompactWendlandC2 => {
                if r >= radius_mm {
                    0.0
                } else {
                    let t = r / radius_mm;
                    let one_minus_t = 1.0 - t;
                    let s = one_minus_t * one_minus_t;
                    s * s * (4.0 * t + 1.0)
                }
            }
        }
    }
}

/// Serde helper serializing `nalgebra::Point3<f64>` as `[f64; 3]`.
pub mod point3_serde {
    use nalgebra::Point3;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(p: &Point3<f64>, serializer: S) -> Result<S::Ok, S::Error> {
        [p.x, p.y, p.z].serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Point3<f64>, D::Error> {
        let [x, y, z] = <[f64; 3]>::deserialize(deserializer)?;
        Ok(Point3::new(x, y, z))
    }
}

/// Exact 1-Lipschitz spherical capsule SDF (`distance_to_segment(p, start_mm, end_mm) - radius_mm`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CapsuleSdf {
    /// Capsule segment start point (`mm`).
    #[serde(with = "point3_serde")]
    pub start_mm: Point3<f64>,
    /// Capsule segment end point (`mm`).
    #[serde(with = "point3_serde")]
    pub end_mm: Point3<f64>,
    /// Capsule radius (`mm`, must be finite and `> 0`).
    pub radius_mm: f64,
}

impl CapsuleSdf {
    /// Validates and constructs a [`CapsuleSdf`].
    pub fn new(start_mm: Point3<f64>, end_mm: Point3<f64>, radius_mm: f64) -> OpResult<Self> {
        let cap = Self {
            start_mm,
            end_mm,
            radius_mm,
        };
        cap.validate()?;
        Ok(cap)
    }

    /// Validates endpoints and positive radius.
    pub fn validate(&self) -> OpResult<()> {
        if !self.start_mm.coords.iter().all(|v| v.is_finite())
            || !self.end_mm.coords.iter().all(|v| v.is_finite())
        {
            return Err(OpError::invalid_parameter(
                "capsule_endpoints",
                "capsule endpoints must be finite",
            ));
        }
        if !self.radius_mm.is_finite() || self.radius_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "radius_mm",
                format!("capsule radius_mm must be finite and > 0, got {}", self.radius_mm),
            ));
        }
        Ok(())
    }

    /// Computes unsigned Euclidean distance (`mm`) from `p` to the core line segment.
    #[inline]
    pub fn distance_to_segment(&self, p: Point3<f64>) -> f64 {
        let ab = self.end_mm - self.start_mm;
        let ap = p - self.start_mm;
        let ab2 = ab.norm_squared();
        let t = if ab2 > 0.0 {
            (ap.dot(&ab) / ab2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let closest = self.start_mm + ab * t;
        (p - closest).norm()
    }
}

impl ScalarField for CapsuleSdf {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        self.distance_to_segment(p) - self.radius_mm
    }
}

impl IntervalField for CapsuleSdf {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        eval_lipschitz_interval(self, min, max, 1.0)
    }
}

/// Single anatomical landmark influence center for [`LandmarkRbfField`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LandmarkRbfTerm {
    /// Landmark center coordinates in `mm`.
    #[serde(with = "point3_serde")]
    pub center: Point3<f64>,
    /// Characteristic influence radius (`sigma` for Gaussian, support radius `R` for Wendland) in `mm`.
    pub radius_mm: f64,
    /// Peak signed contribution at `center`.
    pub amplitude: f64,
}

impl LandmarkRbfTerm {
    /// Creates and validates an anatomical landmark RBF term.
    pub fn new(center: Point3<f64>, radius_mm: f64, amplitude: f64) -> OpResult<Self> {
        let term = Self {
            center,
            radius_mm,
            amplitude,
        };
        term.validate()?;
        Ok(term)
    }

    /// Validates center finiteness, positive finite radius, and finite amplitude.
    pub fn validate(&self) -> OpResult<()> {
        if !self.center.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::invalid_parameter(
                "center",
                "landmark center coordinates must be finite",
            ));
        }
        if !self.radius_mm.is_finite() || self.radius_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "radius_mm",
                "landmark radius_mm must be finite and > 0",
            ));
        }
        if !self.amplitude.is_finite() {
            return Err(OpError::invalid_parameter(
                "amplitude",
                "landmark amplitude must be finite",
            ));
        }
        Ok(())
    }
}

/// Anatomical landmark radial-basis scalar and interval field.
///
/// Evaluates `baseline + sum_i amplitude_i * kernel(||p - center_i||, radius_i)`.
/// Because both supported kernels are monotonically non-increasing in radius `r >= 0`,
/// `eval_interval` computes exact per-term bounds from minimum and maximum AABB distances.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LandmarkRbfField {
    baseline: f64,
    kernel: RbfKernel,
    landmarks: Vec<LandmarkRbfTerm>,
}

impl LandmarkRbfField {
    /// Constructs a validated [`LandmarkRbfField`].
    pub fn new(
        baseline: f64,
        kernel: RbfKernel,
        landmarks: Vec<LandmarkRbfTerm>,
    ) -> OpResult<Self> {
        let field = Self {
            baseline,
            kernel,
            landmarks,
        };
        field.validate()?;
        Ok(field)
    }

    /// Validates that baseline and all landmark terms are finite with `radius_mm > 0`.
    pub fn validate(&self) -> OpResult<()> {
        if !self.baseline.is_finite() {
            return Err(OpError::invalid_parameter(
                "baseline",
                "LandmarkRbfField baseline must be finite",
            ));
        }
        for (i, lm) in self.landmarks.iter().enumerate() {
            lm.validate().map_err(|err| {
                OpError::invalid_parameter(
                    "landmarks",
                    format!("invalid landmark RBF term at index {i}: {err}"),
                )
            })?;
        }
        Ok(())
    }

    pub const fn baseline(&self) -> f64 {
        self.baseline
    }

    pub const fn kernel(&self) -> RbfKernel {
        self.kernel
    }

    pub fn landmarks(&self) -> &[LandmarkRbfTerm] {
        &self.landmarks
    }
}

#[inline]
pub(crate) fn point_to_aabb_min_max_dist(
    c: Point3<f64>,
    min: Point3<f64>,
    max: Point3<f64>,
) -> (f64, f64) {
    let mut min_d2 = 0.0;
    let mut max_d2 = 0.0;
    for axis in 0..3 {
        let ca = c[axis];
        let lo = min[axis].min(max[axis]);
        let hi = min[axis].max(max[axis]);
        if ca < lo {
            let d = lo - ca;
            min_d2 += d * d;
        } else if ca > hi {
            let d = ca - hi;
            min_d2 += d * d;
        }
        let far = (ca - lo).abs().max((ca - hi).abs());
        max_d2 += far * far;
    }
    (min_d2.sqrt(), max_d2.sqrt())
}

impl ScalarField for LandmarkRbfField {
    fn eval(&self, p: Point3<f64>) -> f64 {
        let mut total = self.baseline;
        for lm in &self.landmarks {
            let r = (p - lm.center).norm();
            total += lm.amplitude * self.kernel.eval_distance(r, lm.radius_mm);
        }
        total
    }
}

impl IntervalField for LandmarkRbfField {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let mut lo = self.baseline;
        let mut hi = self.baseline;
        for lm in &self.landmarks {
            let (d_min, d_max) = point_to_aabb_min_max_dist(lm.center, min, max);
            // Kernels are monotonically non-increasing in r >= 0.
            let k_lo = self.kernel.eval_distance(d_max, lm.radius_mm);
            let k_hi = self.kernel.eval_distance(d_min, lm.radius_mm);
            if lm.amplitude >= 0.0 {
                lo += lm.amplitude * k_lo;
                hi += lm.amplitude * k_hi;
            } else {
                lo += lm.amplitude * k_hi;
                hi += lm.amplitude * k_lo;
            }
        }
        (lo, hi)
    }
}
