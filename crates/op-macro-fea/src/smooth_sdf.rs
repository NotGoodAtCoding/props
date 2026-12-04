//! Smooth SDF evaluators for unilateral rigid-socket contact (`TricubicSdfGrid` & `FdSmoothSdf`).

use std::sync::Arc;

use nalgebra::{Matrix3, Point3, Vector3};
use op_core::{validate_aabb, OpError, OpResult, ScalarField};

/// Signed distance field providing value, gradient (`grad_sdf`), and optional Hessian (`Hess(sdf)`).
pub trait SmoothSdfField: ScalarField {
    /// Evaluates `(sdf_value, grad_sdf)` at `p` (`mm`).
    fn eval_value_and_grad(&self, p: Point3<f64>) -> OpResult<(f64, Vector3<f64>)>;

    /// Evaluates `(sdf_value, grad_sdf, hess_sdf)` at `p` (`mm`).
    fn eval_value_grad_hess(
        &self,
        p: Point3<f64>,
    ) -> OpResult<(f64, Vector3<f64>, Matrix3<f64>)> {
        let (v, g) = self.eval_value_and_grad(p)?;
        Ok((v, g, Matrix3::zeros()))
    }
}

/// `C^2` prefiltered uniform tricubic B-spline SDF grid for fast, crease-free contact evaluation.
///
/// Interpolates sampled SDF values exactly at every grid node while providing continuous first
/// and second derivatives across cell boundaries.
#[derive(Debug, Clone)]
pub struct TricubicSdfGrid {
    origin: Point3<f64>,
    max_point: Point3<f64>,
    voxel_size_mm: f64,
    dims: [usize; 3],
    coeffs: Vec<f64>,
}

impl TricubicSdfGrid {
    /// Samples `field` on `[min, max]` with spacing `voxel_size_mm` and computes exact 3D
    /// separable cubic B-spline interpolation coefficients via Thomas tridiagonal sweeps.
    pub fn from_field(
        field: &dyn ScalarField,
        min: Point3<f64>,
        max: Point3<f64>,
        voxel_size_mm: f64,
    ) -> OpResult<Self> {
        validate_aabb(min, max)?;
        if !voxel_size_mm.is_finite() || voxel_size_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "voxel_size_mm",
                "TricubicSdfGrid voxel_size_mm must be finite and > 0 mm",
            ));
        }

        let nx = (((max.x - min.x) / voxel_size_mm).ceil() as usize + 1).max(4);
        let ny = (((max.y - min.y) / voxel_size_mm).ceil() as usize + 1).max(4);
        let nz = (((max.z - min.z) / voxel_size_mm).ceil() as usize + 1).max(4);

        let total = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| OpError::invalid_parameter("voxel_size_mm", "grid dimensions overflow"))?;
        if total > 16_000_000 {
            return Err(OpError::invalid_parameter(
                "voxel_size_mm",
                format!("TricubicSdfGrid node count {total} exceeds 16M limit"),
            ));
        }

        let max_point = Point3::new(
            min.x + (nx - 1) as f64 * voxel_size_mm,
            min.y + (ny - 1) as f64 * voxel_size_mm,
            min.z + (nz - 1) as f64 * voxel_size_mm,
        );

        let mut coeffs = Vec::with_capacity(total);
        for k in 0..nz {
            let z = min.z + k as f64 * voxel_size_mm;
            for j in 0..ny {
                let y = min.y + j as f64 * voxel_size_mm;
                for i in 0..nx {
                    let x = min.x + i as f64 * voxel_size_mm;
                    let v = field.eval(Point3::new(x, y, z));
                    if !v.is_finite() {
                        return Err(OpError::SdfError(format!(
                            "non-finite SDF sample at TricubicSdfGrid index ({i}, {j}, {k})"
                        )));
                    }
                    coeffs.push(v);
                }
            }
        }

        // Separable 1D cubic B-spline interpolation prefilter along X, Y, then Z.
        prefilter_x(&mut coeffs, nx, ny, nz);
        prefilter_y(&mut coeffs, nx, ny, nz);
        prefilter_z(&mut coeffs, nx, ny, nz);

        Ok(Self {
            origin: min,
            max_point,
            voxel_size_mm,
            dims: [nx, ny, nz],
            coeffs,
        })
    }

    #[inline]
    fn coeff_extrapolated(&self, i: isize, j: isize, k: isize) -> f64 {
        let [nx, ny, nz] = self.dims;
        let sample_yz = |ix: usize| -> f64 {
            if j < 0 {
                // Linear extrapolation in Y using valid/extrapolated Z columns.
                let c0 = sample_z_at(&self.coeffs, nx, ny, nz, ix, 0, k);
                let c1 = sample_z_at(&self.coeffs, nx, ny, nz, ix, 1, k);
                2.0 * c0 - c1
            } else if j >= ny as isize {
                let c_last = sample_z_at(&self.coeffs, nx, ny, nz, ix, ny - 1, k);
                let c_prev = sample_z_at(&self.coeffs, nx, ny, nz, ix, ny - 2, k);
                2.0 * c_last - c_prev
            } else {
                sample_z_at(&self.coeffs, nx, ny, nz, ix, j as usize, k)
            }
        };

        if i < 0 {
            2.0 * sample_yz(0) - sample_yz(1)
        } else if i >= nx as isize {
            2.0 * sample_yz(nx - 1) - sample_yz(nx - 2)
        } else {
            sample_yz(i as usize)
        }
    }

    #[inline]
    fn cell_params(&self, p: Point3<f64>) -> (Point3<f64>, [usize; 3], [f64; 3]) {
        let p_c = Point3::new(
            p.x.clamp(self.origin.x, self.max_point.x),
            p.y.clamp(self.origin.y, self.max_point.y),
            p.z.clamp(self.origin.z, self.max_point.z),
        );
        let [nx, ny, nz] = self.dims;
        let inv_h = 1.0 / self.voxel_size_mm;

        let fx = ((p_c.x - self.origin.x) * inv_h).clamp(0.0, (nx - 1) as f64);
        let fy = ((p_c.y - self.origin.y) * inv_h).clamp(0.0, (ny - 1) as f64);
        let fz = ((p_c.z - self.origin.z) * inv_h).clamp(0.0, (nz - 1) as f64);

        let ix = (fx.floor() as usize).min(nx - 2);
        let iy = (fy.floor() as usize).min(ny - 2);
        let iz = (fz.floor() as usize).min(nz - 2);

        (p_c, [ix, iy, iz], [fx - ix as f64, fy - iy as f64, fz - iz as f64])
    }

    /// Evaluates the value only at clamped interior coordinates plus smooth exterior extension.
    pub fn eval_spline_value(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in TricubicSdfGrid: {p:?}"
            )));
        }
        let (p_c, [ix, iy, iz], [tx, ty, tz]) = self.cell_params(p);
        let (wx, _, _) = bspline3_weights_derivs(tx);
        let (wy, _, _) = bspline3_weights_derivs(ty);
        let (wz, _, _) = bspline3_weights_derivs(tz);

        let mut val = 0.0_f64;
        for (ok, kz) in (-1isize..=2).enumerate() {
            let w_z = wz[ok];
            for (oj, jy) in (-1isize..=2).enumerate() {
                let w_yz = wy[oj] * w_z;
                for (oi, ix_off) in (-1isize..=2).enumerate() {
                    let c = self.coeff_extrapolated(
                        ix as isize + ix_off,
                        iy as isize + jy,
                        iz as isize + kz,
                    );
                    val += c * wx[oi] * w_yz;
                }
            }
        }
        Ok(val + (p - p_c).norm())
    }

    /// Evaluates `(value, grad_xyz, hess_xyz)` at clamped interior coordinates plus smooth exterior extension.
    pub fn eval_spline_grad_hess(
        &self,
        p: Point3<f64>,
    ) -> OpResult<(f64, Vector3<f64>, Matrix3<f64>)> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in TricubicSdfGrid: {p:?}"
            )));
        }

        let (p_c, [ix, iy, iz], [tx, ty, tz]) = self.cell_params(p);
        let inv_h = 1.0 / self.voxel_size_mm;
        let inv_h2 = inv_h * inv_h;

        let (wx, dwx, d2wx) = bspline3_weights_derivs(tx);
        let (wy, dwy, d2wy) = bspline3_weights_derivs(ty);
        let (wz, dwz, d2wz) = bspline3_weights_derivs(tz);

        let mut val = 0.0_f64;
        let mut gx = 0.0_f64;
        let mut gy = 0.0_f64;
        let mut gz = 0.0_f64;
        let mut hxx = 0.0_f64;
        let mut hyy = 0.0_f64;
        let mut hzz = 0.0_f64;
        let mut hxy = 0.0_f64;
        let mut hxz = 0.0_f64;
        let mut hyz = 0.0_f64;

        for (ok, kz) in (-1isize..=2).enumerate() {
            let w_z = wz[ok];
            let dw_z = dwz[ok];
            let d2w_z = d2wz[ok];
            for (oj, jy) in (-1isize..=2).enumerate() {
                let w_y = wy[oj];
                let dw_y = dwy[oj];
                let d2w_y = d2wy[oj];
                for (oi, ix_off) in (-1isize..=2).enumerate() {
                    let c = self.coeff_extrapolated(
                        ix as isize + ix_off,
                        iy as isize + jy,
                        iz as isize + kz,
                    );
                    let w_x = wx[oi];
                    let dw_x = dwx[oi];
                    let d2w_x = d2wx[oi];

                    val += c * w_x * w_y * w_z;
                    gx += c * dw_x * w_y * w_z;
                    gy += c * w_x * dw_y * w_z;
                    gz += c * w_x * w_y * dw_z;

                    hxx += c * d2w_x * w_y * w_z;
                    hyy += c * w_x * d2w_y * w_z;
                    hzz += c * w_x * w_y * d2w_z;
                    hxy += c * dw_x * dw_y * w_z;
                    hxz += c * dw_x * w_y * dw_z;
                    hyz += c * w_x * dw_y * dw_z;
                }
            }
        }

        let mut grad = Vector3::new(gx * inv_h, gy * inv_h, gz * inv_h);
        let mut hess = Matrix3::new(
            hxx * inv_h2,
            hxy * inv_h2,
            hxz * inv_h2,
            hxy * inv_h2,
            hyy * inv_h2,
            hyz * inv_h2,
            hxz * inv_h2,
            hyz * inv_h2,
            hzz * inv_h2,
        );
        let ext = p - p_c;
        let ext_norm = ext.norm();
        if ext_norm > 1e-12 {
            val += ext_norm;
            let e_hat = ext / ext_norm;
            grad += e_hat;
            hess += (Matrix3::identity() - e_hat * e_hat.transpose()) / ext_norm;
        }
        Ok((val, grad, hess))
    }

    /// Evaluates `(value, grad_xyz)` at clamped interior coordinates plus smooth exterior extension.
    pub fn eval_spline_and_grad(&self, p: Point3<f64>) -> OpResult<(f64, Vector3<f64>)> {
        let (v, g, _) = self.eval_spline_grad_hess(p)?;
        Ok((v, g))
    }
}

impl ScalarField for TricubicSdfGrid {
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.eval_spline_value(p).unwrap_or(f64::NAN)
    }
}

impl SmoothSdfField for TricubicSdfGrid {
    fn eval_value_and_grad(&self, p: Point3<f64>) -> OpResult<(f64, Vector3<f64>)> {
        self.eval_spline_and_grad(p)
    }

    fn eval_value_grad_hess(
        &self,
        p: Point3<f64>,
    ) -> OpResult<(f64, Vector3<f64>, Matrix3<f64>)> {
        self.eval_spline_grad_hess(p)
    }
}

pub(crate) struct FdSmoothSdf {
    inner: Arc<dyn ScalarField>,
    step_mm: f64,
}

impl FdSmoothSdf {
    pub(crate) fn new(inner: Arc<dyn ScalarField>, step_mm: f64) -> Self {
        Self { inner, step_mm }
    }
}

impl ScalarField for FdSmoothSdf {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.inner.eval(p)
    }
}

impl SmoothSdfField for FdSmoothSdf {
    fn eval_value_and_grad(&self, p: Point3<f64>) -> OpResult<(f64, Vector3<f64>)> {
        let g = self.inner.eval(p);
        if !g.is_finite() {
            return Err(OpError::SdfError(format!(
                "non-finite socket_inner_sdf value at {p:?}"
            )));
        }
        let h = self.step_mm;
        let inv_2h = 0.5 / h;
        let gx_p = self.inner.eval(Point3::new(p.x + h, p.y, p.z));
        let gx_m = self.inner.eval(Point3::new(p.x - h, p.y, p.z));
        let gy_p = self.inner.eval(Point3::new(p.x, p.y + h, p.z));
        let gy_m = self.inner.eval(Point3::new(p.x, p.y - h, p.z));
        let gz_p = self.inner.eval(Point3::new(p.x, p.y, p.z + h));
        let gz_m = self.inner.eval(Point3::new(p.x, p.y, p.z - h));
        let grad = Vector3::new(
            (gx_p - gx_m) * inv_2h,
            (gy_p - gy_m) * inv_2h,
            (gz_p - gz_m) * inv_2h,
        );
        if !grad.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite socket_inner_sdf gradient at {p:?}"
            )));
        }
        Ok((g, grad))
    }
}

#[inline]
fn sample_z_at(
    coeffs: &[f64],
    nx: usize,
    ny: usize,
    nz: usize,
    ix: usize,
    iy: usize,
    k: isize,
) -> f64 {
    let stride = nx * ny;
    let base = iy * nx + ix;
    if k < 0 {
        2.0 * coeffs[base] - coeffs[stride + base]
    } else if k >= nz as isize {
        2.0 * coeffs[(nz - 1) * stride + base] - coeffs[(nz - 2) * stride + base]
    } else {
        coeffs[(k as usize) * stride + base]
    }
}

#[inline]
fn bspline3_weights_derivs(t: f64) -> ([f64; 4], [f64; 4], [f64; 4]) {
    let u = 1.0 - t;
    let t2 = t * t;
    let t3 = t2 * t;
    let w = [
        (u * u * u) / 6.0,
        (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
        t3 / 6.0,
    ];
    let dw = [
        -0.5 * u * u,
        1.5 * t2 - 2.0 * t,
        -1.5 * t2 + t + 0.5,
        0.5 * t2,
    ];
    let d2w = [u, 3.0 * t - 2.0, -3.0 * t + 1.0, t];
    (w, dw, d2w)
}

/// Solves `d[0] = c[0]`, `d[n-1] = c[n-1]`, and `d[i-1] + 4*d[i] + d[i+1] = 6*c[i]` in place.
fn prefilter_1d_slice(line: &mut [f64], c_prime: &mut [f64], d_prime: &mut [f64]) {
    let n = line.len();
    if n <= 2 {
        return;
    }
    let m = n - 2;
    let d0 = line[0];
    let dn = line[n - 1];

    for j in 0..m {
        let mut rhs = 6.0 * line[j + 1];
        if j == 0 {
            rhs -= d0;
        }
        if j == m - 1 {
            rhs -= dn;
        }
        if j == 0 {
            c_prime[0] = 0.25;
            d_prime[0] = rhs * 0.25;
        } else {
            let denom = 4.0 - c_prime[j - 1];
            c_prime[j] = if j + 1 < m { 1.0 / denom } else { 0.0 };
            d_prime[j] = (rhs - d_prime[j - 1]) / denom;
        }
    }

    line[m] = d_prime[m - 1];
    for j in (0..m - 1).rev() {
        line[j + 1] = d_prime[j] - c_prime[j] * line[j + 2];
    }
}

fn prefilter_x(coeffs: &mut [f64], nx: usize, ny: usize, nz: usize) {
    let mut c_p = vec![0.0; nx];
    let mut d_p = vec![0.0; nx];
    for k in 0..nz {
        for j in 0..ny {
            let start = (k * ny + j) * nx;
            prefilter_1d_slice(&mut coeffs[start..start + nx], &mut c_p, &mut d_p);
        }
    }
}

fn prefilter_y(coeffs: &mut [f64], nx: usize, ny: usize, nz: usize) {
    let mut line = vec![0.0; ny];
    let mut c_p = vec![0.0; ny];
    let mut d_p = vec![0.0; ny];
    for k in 0..nz {
        for i in 0..nx {
            for j in 0..ny {
                line[j] = coeffs[(k * ny + j) * nx + i];
            }
            prefilter_1d_slice(&mut line, &mut c_p, &mut d_p);
            for j in 0..ny {
                coeffs[(k * ny + j) * nx + i] = line[j];
            }
        }
    }
}

fn prefilter_z(coeffs: &mut [f64], nx: usize, ny: usize, nz: usize) {
    let stride = nx * ny;
    let mut line = vec![0.0; nz];
    let mut c_p = vec![0.0; nz];
    let mut d_p = vec![0.0; nz];
    for j in 0..ny {
        for i in 0..nx {
            let base = j * nx + i;
            for k in 0..nz {
                line[k] = coeffs[k * stride + base];
            }
            prefilter_1d_slice(&mut line, &mut c_p, &mut d_p);
            for k in 0..nz {
                coeffs[k * stride + base] = line[k];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tricubic_sdf_grid_matches_exact_samples_and_analytic_gradient() {
        // Cylinder SDF g(x, y, z) = hypot(x, y) - 46.4.
        struct CylSdf;
        impl ScalarField for CylSdf {
            fn eval(&self, p: Point3<f64>) -> f64 {
                p.x.hypot(p.y) - 46.4
            }
        }
        let grid = TricubicSdfGrid::from_field(
            &CylSdf,
            Point3::new(-55.0, -55.0, -10.0),
            Point3::new(55.0, 55.0, 70.0),
            3.0,
        )
        .unwrap();

        for (x, y, z) in [(46.4, 0.0, 30.0), (32.8, 32.8, 15.0), (-20.0, 41.0, 48.0)] {
            let p = Point3::new(x, y, z);
            let exact = CylSdf.eval(p);
            let (val, grad) = grid.eval_value_and_grad(p).unwrap();
            assert!((val - exact).abs() < 1e-3, "val={val} vs exact={exact}");
            let r = x.hypot(y);
            let n_exact = Vector3::new(x / r, y / r, 0.0);
            assert!((grad - n_exact).norm() < 1e-3, "grad={grad:?} vs {n_exact:?}");
        }
    }
}
