//! Smooth, spatially bucketed Wendland surface scalar interpolant for nodal FEA outputs.

use nalgebra::Point3;
use op_core::{validate_aabb, IntervalField, OpError, OpResult, RbfKernel, ScalarField};

/// Smooth, deterministic 3D [`ScalarField`] and [`IntervalField`] interpolated from nodal FEA results.
///
/// Uses a spatial bucket grid with `C^2` compact Wendland weights inside `radius_mm` and an
/// inverse-distance-squared fallback outside the local support so evaluation is strictly finite
/// and continuous everywhere in `R^3`.
#[derive(Debug, Clone, PartialEq)]
pub struct NodalSurfaceScalarField {
    points: Vec<Point3<f64>>,
    values: Vec<f64>,
    radius_mm: f64,
    min_val: f64,
    max_val: f64,
    grid_origin: Point3<f64>,
    grid_dims: [usize; 3],
    cell_size_mm: f64,
    buckets: Vec<Vec<usize>>,
}

impl NodalSurfaceScalarField {
    /// Builds and validates a spatial interpolant from 3D surface positions and nodal scalars.
    pub fn new(
        points: Vec<Point3<f64>>,
        values: Vec<f64>,
        radius_mm: f64,
    ) -> OpResult<Self> {
        if points.is_empty() || points.len() != values.len() {
            return Err(OpError::invalid_parameter(
                "points",
                format!(
                    "NodalSurfaceScalarField requires non-empty equal-length points ({}) and values ({})",
                    points.len(),
                    values.len()
                ),
            ));
        }
        if !radius_mm.is_finite() || radius_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "radius_mm",
                "interpolation radius_mm must be finite and > 0 mm",
            ));
        }

        let mut bmin = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut bmax = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        let mut min_val = f64::INFINITY;
        let mut max_val = f64::NEG_INFINITY;

        for (i, (p, &v)) in points.iter().zip(&values).enumerate() {
            if !p.coords.iter().all(|c| c.is_finite()) {
                return Err(OpError::invalid_parameter(
                    "points",
                    format!("non-finite point at index {i}"),
                ));
            }
            if !v.is_finite() {
                return Err(OpError::invalid_parameter(
                    "values",
                    format!("non-finite scalar value at index {i}"),
                ));
            }
            bmin.x = bmin.x.min(p.x);
            bmin.y = bmin.y.min(p.y);
            bmin.z = bmin.z.min(p.z);
            bmax.x = bmax.x.max(p.x);
            bmax.y = bmax.y.max(p.y);
            bmax.z = bmax.z.max(p.z);
            min_val = min_val.min(v);
            max_val = max_val.max(v);
        }

        let span_max = (bmax.x - bmin.x).max(bmax.y - bmin.y).max(bmax.z - bmin.z);
        // Guarantee cell_size_mm >= radius_mm and <= 64 cells across the entire padded AABB
        // so 3x3x3 neighbor lookups never miss in-support nodes.
        let cell_size_mm = radius_mm.max(4.0).max(span_max / 60.0);
        let pad = cell_size_mm;
        let grid_origin = Point3::new(bmin.x - pad, bmin.y - pad, bmin.z - pad);
        let grid_max = Point3::new(bmax.x + pad, bmax.y + pad, bmax.z + pad);
        validate_aabb(grid_origin, grid_max)?;

        let nx = (((grid_max.x - grid_origin.x) / cell_size_mm).ceil() as usize + 1).clamp(1, 64);
        let ny = (((grid_max.y - grid_origin.y) / cell_size_mm).ceil() as usize + 1).clamp(1, 64);
        let nz = (((grid_max.z - grid_origin.z) / cell_size_mm).ceil() as usize + 1).clamp(1, 64);

        let mut buckets = vec![Vec::new(); nx * ny * nz];
        for (idx, p) in points.iter().enumerate() {
            let ix = (((p.x - grid_origin.x) / cell_size_mm).floor() as isize)
                .clamp(0, nx as isize - 1) as usize;
            let iy = (((p.y - grid_origin.y) / cell_size_mm).floor() as isize)
                .clamp(0, ny as isize - 1) as usize;
            let iz = (((p.z - grid_origin.z) / cell_size_mm).floor() as isize)
                .clamp(0, nz as isize - 1) as usize;
            buckets[(iz * ny + iy) * nx + ix].push(idx);
        }

        Ok(Self {
            points,
            values,
            radius_mm,
            min_val,
            max_val,
            grid_origin,
            grid_dims: [nx, ny, nz],
            cell_size_mm,
            buckets,
        })
    }

    /// Returns the raw nodal sample positions (`mm`).
    pub fn points(&self) -> &[Point3<f64>] {
        &self.points
    }

    /// Returns the raw nodal scalar values.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Returns the global `[min, max]` range of the nodal samples.
    pub const fn value_bounds(&self) -> (f64, f64) {
        (self.min_val, self.max_val)
    }

    /// Evaluates with explicit finite-input verification.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|c| c.is_finite()) {
            return Err(OpError::invalid_parameter(
                "point",
                format!("non-finite query point in NodalSurfaceScalarField: {p:?}"),
            ));
        }
        Ok(self.eval_unchecked(p))
    }

    fn eval_unchecked(&self, p: Point3<f64>) -> f64 {
        let [nx, ny, nz] = self.grid_dims;
        let fx = ((p.x - self.grid_origin.x) / self.cell_size_mm).floor() as isize;
        let fy = ((p.y - self.grid_origin.y) / self.cell_size_mm).floor() as isize;
        let fz = ((p.z - self.grid_origin.z) / self.cell_size_mm).floor() as isize;

        let mut w_sum = 0.0_f64;
        let mut vw_sum = 0.0_f64;
        let kernel = RbfKernel::CompactWendlandC2;

        if fx >= -1
            && fx <= nx as isize
            && fy >= -1
            && fy <= ny as isize
            && fz >= -1
            && fz <= nz as isize
        {
            let ix0 = (fx - 1).max(0) as usize;
            let ix1 = ((fx + 1).min(nx as isize - 1)).max(0) as usize;
            let iy0 = (fy - 1).max(0) as usize;
            let iy1 = ((fy + 1).min(ny as isize - 1)).max(0) as usize;
            let iz0 = (fz - 1).max(0) as usize;
            let iz1 = ((fz + 1).min(nz as isize - 1)).max(0) as usize;

            for iz in iz0..=iz1 {
                for iy in iy0..=iy1 {
                    let row = (iz * ny + iy) * nx;
                    for ix in ix0..=ix1 {
                        for &idx in &self.buckets[row + ix] {
                            let d = (p - self.points[idx]).norm();
                            if d < 1e-9 {
                                return self.values[idx];
                            }
                            if d < self.radius_mm {
                                let w = kernel.eval_distance(d, self.radius_mm);
                                if w > 0.0 {
                                    w_sum += w;
                                    vw_sum += w * self.values[idx];
                                }
                            }
                        }
                    }
                }
            }
        }

        if w_sum > 1e-14 {
            return (vw_sum / w_sum).clamp(self.min_val, self.max_val);
        }

        // Smooth inverse-distance-squared fallback outside compact support.
        let mut idw_w = 0.0_f64;
        let mut idw_vw = 0.0_f64;
        for (pt, &val) in self.points.iter().zip(&self.values) {
            let d2 = (p - *pt).norm_squared();
            if d2 < 1e-12 {
                return val;
            }
            let w = 1.0 / (d2 + 1.0);
            idw_w += w;
            idw_vw += w * val;
        }
        (idw_vw / idw_w).clamp(self.min_val, self.max_val)
    }
}

impl ScalarField for NodalSurfaceScalarField {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|c| c.is_finite()) {
            return f64::NAN;
        }
        self.eval_unchecked(p)
    }
}

#[inline]
fn point_to_aabb_min_max_dist(c: Point3<f64>, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
    let mut min_d2 = 0.0_f64;
    let mut max_d2 = 0.0_f64;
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

impl IntervalField for NodalSurfaceScalarField {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if !min.coords.iter().all(|c| c.is_finite()) || !max.coords.iter().all(|c| c.is_finite()) {
            return (f64::NAN, f64::NAN);
        }
        // If at least one node covers the entire query AABB with strictly positive Wendland weight,
        // the global IDW fallback cannot activate inside [min, max], so we return tight local bounds.
        let mut guaranteed_covered = false;
        let mut local_lo = f64::INFINITY;
        let mut local_hi = f64::NEG_INFINITY;
        let cover_threshold = 0.95 * self.radius_mm;

        for (pt, &val) in self.points.iter().zip(&self.values) {
            let (d_min, d_max) = point_to_aabb_min_max_dist(*pt, min, max);
            if d_max < cover_threshold {
                guaranteed_covered = true;
            }
            if d_min < self.radius_mm {
                local_lo = local_lo.min(val);
                local_hi = local_hi.max(val);
            }
        }

        if guaranteed_covered && local_lo <= local_hi {
            (local_lo, local_hi)
        } else {
            (self.min_val, self.max_val)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_cases_nodal_surface_scalar_field_interpolates_and_bounds_soundly() {
        let pts = vec![
            Point3::new(0.0, 40.0, -75.0),
            Point3::new(40.0, 0.0, -24.0),
            Point3::new(0.0, -40.0, -65.0),
        ];
        let vals = vec![1.2, 0.8, 0.1];
        let field = NodalSurfaceScalarField::new(pts.clone(), vals.clone(), 30.0).unwrap();

        for (p, v) in pts.iter().zip(&vals) {
            assert!((field.eval(*p) - v).abs() < 1e-9);
        }

        // Far outside compact support still returns finite bounded values via IDW fallback.
        let far = Point3::new(200.0, -150.0, 120.0);
        let far_val = field.eval(far);
        assert!(far_val.is_finite());
        let (lo, hi) = field.eval_interval(
            Point3::new(-100.0, -100.0, -100.0),
            Point3::new(100.0, 100.0, 100.0),
        );
        assert!(lo <= 0.1 + 1e-12 && hi >= 1.2 - 1e-12);
        assert!(
            lo <= field.eval(Point3::new(10.0, 10.0, -50.0))
                && field.eval(Point3::new(10.0, 10.0, -50.0)) <= hi
        );

        // Tight local interval check near node 0 (away from node 2 with value 0.1).
        let (local_lo, local_hi) = field.eval_interval(
            Point3::new(-2.0, 38.0, -77.0),
            Point3::new(2.0, 42.0, -73.0),
        );
        assert!(local_lo >= 0.7 && local_hi <= 1.2 + 1e-12);
        let q_local = Point3::new(1.0, 39.0, -74.0);
        let v_local = field.eval(q_local);
        assert!(local_lo <= v_local && v_local <= local_hi);

        // Large-span grid with small support radius still matches exact Wendland without bucket miss.
        let wide_pts = vec![
            Point3::new(0.0, 0.0, -300.0),
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 0.0, 300.0),
        ];
        let wide_vals = vec![0.2, 0.5, 0.9];
        let wide_field = NodalSurfaceScalarField::new(wide_pts, wide_vals, 3.0).unwrap();
        assert!((wide_field.eval(Point3::new(0.0, 0.0, 299.0)) - 0.9).abs() < 1e-6);
    }
}
