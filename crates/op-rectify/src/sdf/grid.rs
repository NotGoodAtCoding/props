//! Uniform trilinear 3D SDF grid with min/max mipmap pyramid for conservative octree pruning.

use nalgebra::Point3;
use op_core::{validate_aabb, IntervalField, OpError, OpResult, ScalarField};

#[derive(Debug, Clone)]
struct MipLevel {
    dims: [usize; 3],
    bounds: Vec<(f64, f64)>,
}

/// Pre-sampled uniform 3D trilinear signed-distance grid with a min/max mipmap pyramid
/// for `O(1)` conservative octree interval pruning.
///
/// Outside the sampled bounding box `[origin, max_point]`, evaluation smoothly extends the
/// clamped boundary value via `trilinear(clamp(p)) + dist_to_box(p)` so interval bounds
/// remain strictly sound everywhere in `R^3`.
#[derive(Debug, Clone)]
pub struct SdfGrid {
    origin: Point3<f64>,
    max_point: Point3<f64>,
    voxel_size_mm: f64,
    dims: [usize; 3],
    values: Vec<f64>,
    mipmap: Vec<MipLevel>,
}

impl SdfGrid {
    /// Samples any [`ScalarField`] on a uniform 3D grid covering `[min, max]` with spacing `voxel_size_mm`
    /// and constructs its min/max mipmap pyramid.
    pub fn from_field<F: ScalarField + ?Sized>(
        field: &F,
        min: Point3<f64>,
        max: Point3<f64>,
        voxel_size_mm: f64,
    ) -> OpResult<Self> {
        validate_aabb(min, max)?;
        if !voxel_size_mm.is_finite() || voxel_size_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "voxel_size_mm",
                "SdfGrid voxel_size_mm must be finite and > 0 mm",
            ));
        }

        let nx = ((max.x - min.x) / voxel_size_mm).ceil().max(1.0) as usize + 1;
        let ny = ((max.y - min.y) / voxel_size_mm).ceil().max(1.0) as usize + 1;
        let nz = ((max.z - min.z) / voxel_size_mm).ceil().max(1.0) as usize + 1;

        let total_nodes = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| OpError::invalid_parameter("voxel_size_mm", "grid dimensions overflow"))?;
        if total_nodes > 32_000_000 {
            return Err(OpError::invalid_parameter(
                "voxel_size_mm",
                format!("SdfGrid node count {total_nodes} exceeds 32M node safety limit"),
            ));
        }

        let max_point = Point3::new(
            min.x + (nx - 1) as f64 * voxel_size_mm,
            min.y + (ny - 1) as f64 * voxel_size_mm,
            min.z + (nz - 1) as f64 * voxel_size_mm,
        );

        let values = {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let workers = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .min(nz);
                if workers > 1 && total_nodes >= 16_384 && nz > 1 {
                    let mut buf = vec![0.0_f64; total_nodes];
                    let slice_len = nx * ny;
                    let k_per_chunk = nz.div_ceil(workers);
                    let chunk_results = std::thread::scope(|scope| {
                        let mut handles = Vec::new();
                        for (chunk_idx, chunk) in buf.chunks_mut(k_per_chunk * slice_len).enumerate()
                        {
                            let k_start = chunk_idx * k_per_chunk;
                            handles.push(scope.spawn(move || -> OpResult<()> {
                                for (local_k, k_slice) in chunk.chunks_mut(slice_len).enumerate() {
                                    let k = k_start + local_k;
                                    let z = min.z + k as f64 * voxel_size_mm;
                                    for j in 0..ny {
                                        let y = min.y + j as f64 * voxel_size_mm;
                                        let row = &mut k_slice[j * nx..(j + 1) * nx];
                                        for (i, dst) in row.iter_mut().enumerate() {
                                            let x = min.x + i as f64 * voxel_size_mm;
                                            let v = field.eval(Point3::new(x, y, z));
                                            if !v.is_finite() {
                                                return Err(OpError::SdfError(format!(
                                                    "non-finite SDF sample at grid index ({i}, {j}, {k})"
                                                )));
                                            }
                                            *dst = v;
                                        }
                                    }
                                }
                                Ok(())
                            }));
                        }
                        handles
                            .into_iter()
                            .map(|h| match h.join() {
                                Ok(res) => res,
                                Err(_) => Err(OpError::SdfError(
                                    "SdfGrid parallel sampling worker panicked".to_string(),
                                )),
                            })
                            .collect::<Vec<_>>()
                    });
                    for res in chunk_results {
                        res?;
                    }
                    buf
                } else {
                    Self::sample_sequential(field, min, voxel_size_mm, [nx, ny, nz], total_nodes)?
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                Self::sample_sequential(field, min, voxel_size_mm, [nx, ny, nz], total_nodes)?
            }
        };

        let mipmap = build_minmax_mipmap([nx, ny, nz], &values);

        Ok(Self {
            origin: min,
            max_point,
            voxel_size_mm,
            dims: [nx, ny, nz],
            values,
            mipmap,
        })
    }

    fn sample_sequential<F: ScalarField + ?Sized>(
        field: &F,
        min: Point3<f64>,
        voxel_size_mm: f64,
        dims: [usize; 3],
        total_nodes: usize,
    ) -> OpResult<Vec<f64>> {
        let [nx, ny, nz] = dims;
        let mut values = Vec::with_capacity(total_nodes);
        for k in 0..nz {
            let z = min.z + k as f64 * voxel_size_mm;
            for j in 0..ny {
                let y = min.y + j as f64 * voxel_size_mm;
                for i in 0..nx {
                    let x = min.x + i as f64 * voxel_size_mm;
                    let v = field.eval(Point3::new(x, y, z));
                    if !v.is_finite() {
                        return Err(OpError::SdfError(format!(
                            "non-finite SDF sample at grid index ({i}, {j}, {k})"
                        )));
                    }
                    values.push(v);
                }
            }
        }
        Ok(values)
    }

    /// Returns the grid minimum corner (`mm`).
    pub const fn origin(&self) -> Point3<f64> {
        self.origin
    }

    /// Returns the grid maximum corner (`mm`).
    pub const fn max_point(&self) -> Point3<f64> {
        self.max_point
    }

    /// Returns the uniform voxel spacing (`mm`).
    pub const fn voxel_size_mm(&self) -> f64 {
        self.voxel_size_mm
    }

    /// Returns the grid sample dimensions `[nx, ny, nz]`.
    pub const fn dims(&self) -> [usize; 3] {
        self.dims
    }

    /// Returns the number of min/max mipmap levels.
    pub fn mipmap_levels(&self) -> usize {
        self.mipmap.len()
    }

    #[inline]
    fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.dims[1] + j) * self.dims[0] + i
    }

    /// Evaluates clamped trilinear interpolation without exterior distance extension.
    pub fn eval_trilinear_clamped(&self, p: Point3<f64>) -> f64 {
        let [nx, ny, nz] = self.dims;
        let fx = ((p.x - self.origin.x) / self.voxel_size_mm).clamp(0.0, (nx - 1) as f64);
        let fy = ((p.y - self.origin.y) / self.voxel_size_mm).clamp(0.0, (ny - 1) as f64);
        let fz = ((p.z - self.origin.z) / self.voxel_size_mm).clamp(0.0, (nz - 1) as f64);

        let i0 = (fx.floor() as usize).min(nx - 2);
        let j0 = (fy.floor() as usize).min(ny - 2);
        let k0 = (fz.floor() as usize).min(nz - 2);
        let i1 = i0 + 1;
        let j1 = j0 + 1;
        let k1 = k0 + 1;

        let tx = fx - i0 as f64;
        let ty = fy - j0 as f64;
        let tz = fz - k0 as f64;

        let c000 = self.values[self.idx(i0, j0, k0)];
        let c100 = self.values[self.idx(i1, j0, k0)];
        let c010 = self.values[self.idx(i0, j1, k0)];
        let c110 = self.values[self.idx(i1, j1, k0)];
        let c001 = self.values[self.idx(i0, j0, k1)];
        let c101 = self.values[self.idx(i1, j0, k1)];
        let c011 = self.values[self.idx(i0, j1, k1)];
        let c111 = self.values[self.idx(i1, j1, k1)];

        let c00 = c000 + tx * (c100 - c000);
        let c10 = c010 + tx * (c110 - c010);
        let c01 = c001 + tx * (c101 - c001);
        let c11 = c011 + tx * (c111 - c011);

        let c0 = c00 + ty * (c10 - c00);
        let c1 = c01 + ty * (c11 - c01);
        c0 + tz * (c1 - c0)
    }

    fn query_mipmap_cells(&self, c_min: Point3<f64>, c_max: Point3<f64>) -> (f64, f64) {
        let [cx_max_cell, cy_max_cell, cz_max_cell] =
            [self.dims[0] - 2, self.dims[1] - 2, self.dims[2] - 2];
        let x0 = ((c_min.x - self.origin.x) / self.voxel_size_mm)
            .floor()
            .clamp(0.0, cx_max_cell as f64) as usize;
        let x1 = ((c_max.x - self.origin.x) / self.voxel_size_mm)
            .floor()
            .clamp(0.0, cx_max_cell as f64) as usize;
        let y0 = ((c_min.y - self.origin.y) / self.voxel_size_mm)
            .floor()
            .clamp(0.0, cy_max_cell as f64) as usize;
        let y1 = ((c_max.y - self.origin.y) / self.voxel_size_mm)
            .floor()
            .clamp(0.0, cy_max_cell as f64) as usize;
        let z0 = ((c_min.z - self.origin.z) / self.voxel_size_mm)
            .floor()
            .clamp(0.0, cz_max_cell as f64) as usize;
        let z1 = ((c_max.z - self.origin.z) / self.voxel_size_mm)
            .floor()
            .clamp(0.0, cz_max_cell as f64) as usize;

        let mut level = 0usize;
        while level + 1 < self.mipmap.len()
            && (((x1 >> level) - (x0 >> level)) > 2
                || ((y1 >> level) - (y0 >> level)) > 2
                || ((z1 >> level) - (z0 >> level)) > 2)
        {
            level += 1;
        }

        let mip = &self.mipmap[level];
        let [mx, my, mz] = mip.dims;
        let bx0 = (x0 >> level).min(mx - 1);
        let bx1 = (x1 >> level).min(mx - 1);
        let by0 = (y0 >> level).min(my - 1);
        let by1 = (y1 >> level).min(my - 1);
        let bz0 = (z0 >> level).min(mz - 1);
        let bz1 = (z1 >> level).min(mz - 1);

        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for bz in bz0..=bz1 {
            for by in by0..=by1 {
                for bx in bx0..=bx1 {
                    let (b_lo, b_hi) = mip.bounds[(bz * my + by) * mx + bx];
                    lo = lo.min(b_lo);
                    hi = hi.max(b_hi);
                }
            }
        }
        (lo, hi)
    }
}

impl ScalarField for SdfGrid {
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        let p_clamped = Point3::new(
            p.x.clamp(self.origin.x, self.max_point.x),
            p.y.clamp(self.origin.y, self.max_point.y),
            p.z.clamp(self.origin.z, self.max_point.z),
        );
        let base = self.eval_trilinear_clamped(p_clamped);
        let ext = (p - p_clamped).norm();
        base + ext
    }
}

impl IntervalField for SdfGrid {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if !min.coords.iter().all(|v| v.is_finite()) || !max.coords.iter().all(|v| v.is_finite()) {
            return (f64::NAN, f64::NAN);
        }
        let bmin = Point3::new(min.x.min(max.x), min.y.min(max.y), min.z.min(max.z));
        let bmax = Point3::new(min.x.max(max.x), min.y.max(max.y), min.z.max(max.z));

        let c_min = Point3::new(
            bmin.x.clamp(self.origin.x, self.max_point.x),
            bmin.y.clamp(self.origin.y, self.max_point.y),
            bmin.z.clamp(self.origin.z, self.max_point.z),
        );
        let c_max = Point3::new(
            bmax.x.clamp(self.origin.x, self.max_point.x),
            bmax.y.clamp(self.origin.y, self.max_point.y),
            bmax.z.clamp(self.origin.z, self.max_point.z),
        );

        let (lo_grid, hi_grid) = self.query_mipmap_cells(c_min, c_max);

        let mut ext_min2 = 0.0;
        let mut ext_max2 = 0.0;
        for axis in 0..3 {
            let g_lo = self.origin[axis];
            let g_hi = self.max_point[axis];
            let a = bmin[axis];
            let b = bmax[axis];
            if b < g_lo {
                let d_near = g_lo - b;
                let d_far = g_lo - a;
                ext_min2 += d_near * d_near;
                ext_max2 += d_far * d_far;
            } else if a > g_hi {
                let d_near = a - g_hi;
                let d_far = b - g_hi;
                ext_min2 += d_near * d_near;
                ext_max2 += d_far * d_far;
            } else {
                let far = (g_lo - a).max(b - g_hi).max(0.0);
                ext_max2 += far * far;
            }
        }
        (lo_grid + ext_min2.sqrt(), hi_grid + ext_max2.sqrt())
    }
}

fn build_minmax_mipmap(dims: [usize; 3], values: &[f64]) -> Vec<MipLevel> {
    let [nx, ny, nz] = dims;
    let cx = nx - 1;
    let cy = ny - 1;
    let cz = nz - 1;
    let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;

    let mut level0 = Vec::with_capacity(cx * cy * cz);
    for k in 0..cz {
        for j in 0..cy {
            for i in 0..cx {
                let corners = [
                    values[idx(i, j, k)],
                    values[idx(i + 1, j, k)],
                    values[idx(i, j + 1, k)],
                    values[idx(i + 1, j + 1, k)],
                    values[idx(i, j, k + 1)],
                    values[idx(i + 1, j, k + 1)],
                    values[idx(i, j + 1, k + 1)],
                    values[idx(i + 1, j + 1, k + 1)],
                ];
                let lo = corners.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                level0.push((lo, hi));
            }
        }
    }

    let mut levels = vec![MipLevel {
        dims: [cx, cy, cz],
        bounds: level0,
    }];

    loop {
        let prev = levels.last().expect("at least level 0 exists");
        let [px, py, pz] = prev.dims;
        if px == 1 && py == 1 && pz == 1 {
            break;
        }
        let nx_l = px.div_ceil(2);
        let ny_l = py.div_ceil(2);
        let nz_l = pz.div_ceil(2);
        let mut next_bounds = Vec::with_capacity(nx_l * ny_l * nz_l);

        for kz in 0..nz_l {
            let z_start = kz * 2;
            let z_end = (z_start + 2).min(pz);
            for ky in 0..ny_l {
                let y_start = ky * 2;
                let y_end = (y_start + 2).min(py);
                for kx in 0..nx_l {
                    let x_start = kx * 2;
                    let x_end = (x_start + 2).min(px);
                    let mut lo = f64::INFINITY;
                    let mut hi = f64::NEG_INFINITY;
                    for sz in z_start..z_end {
                        for sy in y_start..y_end {
                            for sx in x_start..x_end {
                                let (c_lo, c_hi) = prev.bounds[(sz * py + sy) * px + sx];
                                lo = lo.min(c_lo);
                                hi = hi.max(c_hi);
                            }
                        }
                    }
                    next_bounds.push((lo, hi));
                }
            }
        }

        levels.push(MipLevel {
            dims: [nx_l, ny_l, nz_l],
            bounds: next_bounds,
        });
    }

    levels
}
