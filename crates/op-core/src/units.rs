//! Physical unit conventions (mm, N, MPa), right-handed Z-up coordinate helpers, and 3D math primitives.

use bytemuck::{Pod, Zeroable};
use nalgebra::{Point3, Vector3};
use serde::{Deserialize, Serialize};

use crate::error::{OpError, OpResult};

/// Canonical internal length unit symbol (`mm`).
pub const UNIT_LENGTH: &str = "mm";
/// Canonical internal force unit symbol (`N`).
pub const UNIT_FORCE: &str = "N";
/// Canonical internal stress/modulus unit symbol (`MPa` = `N/mm^2`).
pub const UNIT_STRESS: &str = "MPa";
/// Canonical coordinate system convention: right-handed Cartesian, `+Z` proximal along limb axis.
pub const COORDINATE_FRAME: &str = "right_handed_z_up";

/// Unit vector along the proximal (`+Z`) limb axis.
pub const PROXIMAL_AXIS: Vector3<f64> = Vector3::new(0.0, 0.0, 1.0);

/// Physical length in millimeters (`mm`).
#[derive(Debug, Clone, Copy, Default, PartialEq, PartialOrd, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[repr(transparent)]
pub struct Millimeters(pub f64);

impl Millimeters {
    /// Creates a finite length in millimeters.
    pub fn new(value: f64) -> OpResult<Self> {
        if !value.is_finite() {
            return Err(OpError::invalid_parameter(
                "millimeters",
                "length must be finite",
            ));
        }
        Ok(Self(value))
    }

    /// Creates a strictly positive finite length in millimeters.
    pub fn positive(value: f64, name: &str) -> OpResult<Self> {
        if !value.is_finite() || value <= 0.0 {
            return Err(OpError::invalid_parameter(
                name,
                "length in mm must be finite and > 0",
            ));
        }
        Ok(Self(value))
    }

    /// Returns the raw `f64` value in millimeters.
    #[inline]
    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Physical force in Newtons (`N`).
#[derive(Debug, Clone, Copy, Default, PartialEq, PartialOrd, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[repr(transparent)]
pub struct Newtons(pub f64);

impl Newtons {
    /// Creates a finite force in Newtons.
    pub fn new(value: f64) -> OpResult<Self> {
        if !value.is_finite() {
            return Err(OpError::invalid_parameter(
                "newtons",
                "force must be finite",
            ));
        }
        Ok(Self(value))
    }

    /// Returns the raw `f64` value in Newtons.
    #[inline]
    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Physical stress or elastic modulus in Megapascals (`MPa` = `N/mm^2`).
#[derive(Debug, Clone, Copy, Default, PartialEq, PartialOrd, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[repr(transparent)]
pub struct Megapascals(pub f64);

impl Megapascals {
    /// Creates a finite stress/modulus in Megapascals.
    pub fn new(value: f64) -> OpResult<Self> {
        if !value.is_finite() {
            return Err(OpError::invalid_parameter(
                "megapascals",
                "stress/modulus must be finite",
            ));
        }
        Ok(Self(value))
    }

    /// Creates a strictly positive finite modulus in Megapascals.
    pub fn positive(value: f64, name: &str) -> OpResult<Self> {
        if !value.is_finite() || value <= 0.0 {
            return Err(OpError::invalid_parameter(
                name,
                "stress/modulus in MPa must be finite and > 0",
            ));
        }
        Ok(Self(value))
    }

    /// Returns the raw `f64` value in Megapascals.
    #[inline]
    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Deterministic 64-bit PRNG (SplitMix64) seeded explicitly with a `u64` seed.
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    /// Creates a deterministic generator from an explicit `u64` seed.
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Returns the next deterministic `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Returns a uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Returns a uniform `f64` in `[min, max]`.
    #[inline]
    pub fn range_f64(&mut self, min: f64, max: f64) -> f64 {
        min + (max - min) * self.next_f64()
    }
}

/// 3D Cartesian point or vector in millimeters (`mm`, right-handed Z-up).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[repr(C)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    /// Creates a new 3D vector in millimeters.
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// Converts this vector into a `[x, y, z]` array.
    #[inline]
    pub const fn to_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }

    /// Creates a vector from a `[x, y, z]` array.
    #[inline]
    pub const fn from_array(arr: [f64; 3]) -> Self {
        Self {
            x: arr[0],
            y: arr[1],
            z: arr[2],
        }
    }

    /// Converts to a `nalgebra::Point3<f64>`.
    #[inline]
    pub const fn to_point3(self) -> Point3<f64> {
        Point3::new(self.x, self.y, self.z)
    }

    /// Converts to a `nalgebra::Vector3<f64>`.
    #[inline]
    pub const fn to_vector3(self) -> Vector3<f64> {
        Vector3::new(self.x, self.y, self.z)
    }

    /// Creates from a `nalgebra::Point3<f64>`.
    #[inline]
    pub fn from_point3(p: Point3<f64>) -> Self {
        Self::new(p.x, p.y, p.z)
    }

    /// Creates from a `nalgebra::Vector3<f64>`.
    #[inline]
    pub fn from_vector3(v: Vector3<f64>) -> Self {
        Self::new(v.x, v.y, v.z)
    }

    /// Returns `true` if all three coordinates are finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    /// Euclidean dot product.
    #[inline]
    pub fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    /// 3D cross product.
    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }

    /// Euclidean L2 norm.
    #[inline]
    pub fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }

    /// Euclidean distance to `rhs`.
    #[inline]
    pub fn dist(self, rhs: Self) -> f64 {
        (self - rhs).norm()
    }

    /// Unit vector along `self`, or `fallback` if `self.norm() <= 1e-15`.
    #[inline]
    pub fn unit(self, fallback: Self) -> Self {
        let n = self.norm();
        if n > 1e-15 {
            self * (1.0 / n)
        } else {
            fallback
        }
    }
}

impl std::ops::Add for Vec3 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl std::ops::Sub for Vec3 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl std::ops::Mul<f64> for Vec3 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl std::ops::Mul<Vec3> for f64 {
    type Output = Vec3;

    #[inline]
    fn mul(self, rhs: Vec3) -> Vec3 {
        Vec3::new(self * rhs.x, self * rhs.y, self * rhs.z)
    }
}

impl std::ops::Neg for Vec3 {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

impl From<Point3<f64>> for Vec3 {
    #[inline]
    fn from(p: Point3<f64>) -> Self {
        Self::from_point3(p)
    }
}

impl From<Vec3> for Point3<f64> {
    #[inline]
    fn from(v: Vec3) -> Self {
        v.to_point3()
    }
}

impl From<Vector3<f64>> for Vec3 {
    #[inline]
    fn from(v: Vector3<f64>) -> Self {
        Self::from_vector3(v)
    }
}

impl From<Vec3> for Vector3<f64> {
    #[inline]
    fn from(v: Vec3) -> Self {
        v.to_vector3()
    }
}

impl From<[f64; 3]> for Vec3 {
    #[inline]
    fn from(arr: [f64; 3]) -> Self {
        Self::from_array(arr)
    }
}

impl From<Vec3> for [f64; 3] {
    #[inline]
    fn from(v: Vec3) -> Self {
        v.to_array()
    }
}

/// 2D point in millimeters for cross-sectional convex hull and girth measurements.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
#[repr(C)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    /// Creates a new 2D point.
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// Lightweight 3D vector, rotation, Jacobi eigensolver, and 2D convex-hull primitives.
pub mod math3d {
    pub use super::{Vec2, Vec3};

    #[inline]
    pub fn v_add(a: Vec3, b: Vec3) -> Vec3 {
        Vec3::new(a.x + b.x, a.y + b.y, a.z + b.z)
    }

    #[inline]
    pub fn v_sub(a: Vec3, b: Vec3) -> Vec3 {
        Vec3::new(a.x - b.x, a.y - b.y, a.z - b.z)
    }

    #[inline]
    pub fn v_scale(a: Vec3, s: f64) -> Vec3 {
        Vec3::new(a.x * s, a.y * s, a.z * s)
    }

    #[inline]
    pub fn v_dot(a: Vec3, b: Vec3) -> f64 {
        a.x * b.x + a.y * b.y + a.z * b.z
    }

    #[inline]
    pub fn v_cross(a: Vec3, b: Vec3) -> Vec3 {
        Vec3::new(
            a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x,
        )
    }

    #[inline]
    pub fn v_norm(a: Vec3) -> f64 {
        (a.x * a.x + a.y * a.y + a.z * a.z).sqrt()
    }

    #[inline]
    pub fn v_dist(a: Vec3, b: Vec3) -> f64 {
        v_norm(v_sub(a, b))
    }

    #[inline]
    pub fn v_unit(a: Vec3, fallback: Vec3) -> Vec3 {
        let n = v_norm(a);
        if n < 1e-12 {
            return fallback;
        }
        let inv = 1.0 / n;
        Vec3::new(a.x * inv, a.y * inv, a.z * inv)
    }

    /// Rotates `v` around unit `axis` passing through `origin` by `angle_rad`.
    pub fn rodrigues_rotate(v: Vec3, axis: Vec3, angle_rad: f64, origin: Vec3) -> Vec3 {
        let k = v_unit(axis, Vec3::new(0.0, 0.0, 1.0));
        let p = v_sub(v, origin);
        let c = angle_rad.cos();
        let s = angle_rad.sin();
        let k_dot_p = v_dot(k, p);
        let k_cross_p = v_cross(k, p);
        let one_minus_c = 1.0 - c;
        let rotated = Vec3::new(
            p.x * c + k_cross_p.x * s + k.x * k_dot_p * one_minus_c,
            p.y * c + k_cross_p.y * s + k.y * k_dot_p * one_minus_c,
            p.z * c + k_cross_p.z * s + k.z * k_dot_p * one_minus_c,
        );
        v_add(rotated, origin)
    }

    /// Computes eigenvalues (descending) and unit eigenvectors of a 3x3 symmetric matrix via Jacobi.
    pub fn jacobi_eigen_3x3(cov: [[f64; 3]; 3], max_iter: usize) -> ([f64; 3], [Vec3; 3]) {
        let mut a = cov;
        let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

        for _ in 0..max_iter {
            let mut p = 0;
            let mut q = 1;
            let mut max_off = 0.0;
            for (i, row) in a.iter().enumerate() {
                for (j, &val) in row.iter().enumerate().skip(i + 1) {
                    if val.abs() > max_off {
                        max_off = val.abs();
                        p = i;
                        q = j;
                    }
                }
            }
            if max_off < 1e-12 {
                break;
            }

            let theta = if (a[p][p] - a[q][q]).abs() < 1e-15 {
                std::f64::consts::FRAC_PI_4
            } else {
                0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p])
            };
            let c = theta.cos();
            let s = theta.sin();

            let app = a[p][p];
            let aqq = a[q][q];
            let apq = a[p][q];
            a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
            a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;

            #[allow(clippy::needless_range_loop)]
            for r in 0..3 {
                if r != p && r != q {
                    let arp = a[r][p];
                    let arq = a[r][q];
                    let nrp = c * arp - s * arq;
                    let nrq = s * arp + c * arq;
                    a[r][p] = nrp;
                    a[p][r] = nrp;
                    a[r][q] = nrq;
                    a[q][r] = nrq;
                }
            }
            for row in &mut v {
                let vrp = row[p];
                let vrq = row[q];
                row[p] = c * vrp - s * vrq;
                row[q] = s * vrp + c * vrq;
            }
        }

        let mut pairs: [(f64, Vec3); 3] = [
            (
                a[0][0],
                v_unit(
                    Vec3::new(v[0][0], v[1][0], v[2][0]),
                    Vec3::new(1.0, 0.0, 0.0),
                ),
            ),
            (
                a[1][1],
                v_unit(
                    Vec3::new(v[0][1], v[1][1], v[2][1]),
                    Vec3::new(0.0, 1.0, 0.0),
                ),
            ),
            (
                a[2][2],
                v_unit(
                    Vec3::new(v[0][2], v[1][2], v[2][2]),
                    Vec3::new(0.0, 0.0, 1.0),
                ),
            ),
        ];
        pairs.sort_by(|lhs, rhs| rhs.0.total_cmp(&lhs.0));
        (
            [pairs[0].0, pairs[1].0, pairs[2].0],
            [pairs[0].1, pairs[1].1, pairs[2].1],
        )
    }

    /// C^2-continuous quintic smoothstep clamped to `[0.0, 1.0]`.
    #[inline]
    pub fn smoothstep5(t: f64) -> f64 {
        let c = t.clamp(0.0, 1.0);
        c * c * c * (c * (c * 6.0 - 15.0) + 10.0)
    }

    /// Returns the 2D convex hull in CCW order via Andrew's monotone chain.
    pub fn convex_hull_2d(points: &[Vec2]) -> Vec<Vec2> {
        let mut pts: Vec<(i64, i64)> = points
            .iter()
            .map(|p| ((p.x * 1e6).round() as i64, (p.y * 1e6).round() as i64))
            .collect();
        pts.sort_unstable();
        pts.dedup();

        let clean: Vec<Vec2> = pts
            .into_iter()
            .map(|(x, y)| Vec2::new(x as f64 * 1e-6, y as f64 * 1e-6))
            .collect();
        if clean.len() <= 2 {
            return clean;
        }

        let cross =
            |o: Vec2, a: Vec2, b: Vec2| (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);

        let mut lower: Vec<Vec2> = Vec::with_capacity(clean.len());
        for &p in &clean {
            while lower.len() >= 2
                && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0
            {
                lower.pop();
            }
            lower.push(p);
        }

        let mut upper: Vec<Vec2> = Vec::with_capacity(clean.len());
        for &p in clean.iter().rev() {
            while upper.len() >= 2
                && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0
            {
                upper.pop();
            }
            upper.push(p);
        }

        lower.pop();
        upper.pop();
        lower.extend(upper);
        lower
    }

    /// Computes the perimeter of a 2D polygon.
    pub fn polygon_perimeter_2d(poly: &[Vec2], closed: bool) -> f64 {
        if poly.len() < 2 {
            return 0.0;
        }
        let limit = if closed { poly.len() } else { poly.len() - 1 };
        let mut total = 0.0;
        for i in 0..limit {
            let p0 = poly[i];
            let p1 = poly[(i + 1) % poly.len()];
            total += (p1.x - p0.x).hypot(p1.y - p0.y);
        }
        total
    }

    /// Computes the unsigned area of a closed 2D polygon via the shoelace formula.
    pub fn polygon_area_2d(poly: &[Vec2]) -> f64 {
        if poly.len() < 3 {
            return 0.0;
        }
        let mut sum = 0.0;
        for i in 0..poly.len() {
            let p0 = poly[i];
            let p1 = poly[(i + 1) % poly.len()];
            sum += p0.x * p1.y - p1.x * p0.y;
        }
        0.5 * sum.abs()
    }
}
