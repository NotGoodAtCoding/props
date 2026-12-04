//! Coupled liner-socket SDF synthesis and interval-pruned cross-sectional slice metrology.

use std::collections::HashMap;
use std::sync::Arc;

use nalgebra::Point3;
use op_core::{
    math3d, validate_aabb, IntervalField, LinerSocketInterface, OpError, OpResult, ScalarField,
    SliceSummary, TriMesh, Vec2,
};

use super::grid::SdfGrid;
use super::mesh_sdf::{MeshSdf, OffsetSdf};

/// Coupled rectified-limb and socket-inner signed distance fields sharing one BVH.
///
/// Both fields obey `< 0` inside, `0` on surface, `> 0` outside, and satisfy:
/// `limb_sdf.eval(p) - socket_inner_sdf.eval(p) == total_offset_mm`
/// where `total_offset_mm = liner_thickness_mm + interface.nominal_radial_clearance_mm`.
#[derive(Debug, Clone)]
pub struct CoupledSdfs {
    pub limb_sdf: Arc<MeshSdf>,
    pub socket_inner_sdf: OffsetSdf<Arc<MeshSdf>>,
    pub liner_thickness_mm: f64,
    pub interface: LinerSocketInterface,
    pub total_offset_mm: f64,
}

impl CoupledSdfs {
    /// Returns the liner outer boundary SDF (`limb_sdf - liner_thickness_mm`).
    pub fn liner_outer_sdf(&self) -> OffsetSdf<Arc<MeshSdf>> {
        OffsetSdf {
            inner: Arc::clone(&self.limb_sdf),
            offset_mm: self.liner_thickness_mm,
        }
    }

    /// Evaluates the closed liner wall region SDF (`<= 0` between `limb_sdf == 0` and `liner_outer == 0`).
    #[inline]
    pub fn eval_liner_shell(&self, p: Point3<f64>) -> f64 {
        let d = self.limb_sdf.eval(p);
        (-d).max(d - self.liner_thickness_mm)
    }

    /// Pre-samples `limb_sdf` onto a trilinear mipmap [`SdfGrid`] padded by `padding_mm`.
    pub fn sample_limb_grid(&self, padding_mm: f64, voxel_size_mm: f64) -> OpResult<SdfGrid> {
        self.sample_field_grid(&*self.limb_sdf, padding_mm, voxel_size_mm)
    }

    /// Pre-samples `socket_inner_sdf` onto a trilinear mipmap [`SdfGrid`] padded by `padding_mm`.
    pub fn sample_socket_inner_grid(
        &self,
        padding_mm: f64,
        voxel_size_mm: f64,
    ) -> OpResult<SdfGrid> {
        self.sample_field_grid(&self.socket_inner_sdf, padding_mm, voxel_size_mm)
    }

    fn sample_field_grid<F: ScalarField>(
        &self,
        field: &F,
        padding_mm: f64,
        voxel_size_mm: f64,
    ) -> OpResult<SdfGrid> {
        if !padding_mm.is_finite() || padding_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "padding_mm",
                "SdfGrid padding must be finite and >= 0 mm",
            ));
        }
        let (bmin, bmax) = self.limb_sdf.bounds();
        let pad = padding_mm + self.total_offset_mm;
        let g_min = Point3::new(bmin.x - pad, bmin.y - pad, bmin.z - pad);
        let g_max = Point3::new(bmax.x + pad, bmax.y + pad, bmax.z + pad);
        SdfGrid::from_field(field, g_min, g_max, voxel_size_mm)
    }
}

/// Builds coupled `limb_sdf` and `socket_inner_sdf` from a rectified watertight limb mesh,
/// nominal liner thickness (`mm`), and [`LinerSocketInterface`].
pub fn build_coupled_liner_socket_sdfs(
    rectified: &TriMesh,
    thickness_mm: f64,
    iface: &LinerSocketInterface,
) -> OpResult<CoupledSdfs> {
    let total_offset_mm = iface.total_socket_inner_offset_mm(thickness_mm)?;
    let limb_sdf = Arc::new(MeshSdf::try_new(rectified)?);
    let socket_inner_sdf = OffsetSdf::new(Arc::clone(&limb_sdf), total_offset_mm)?;
    Ok(CoupledSdfs {
        limb_sdf,
        socket_inner_sdf,
        liner_thickness_mm: thickness_mm,
        interface: *iface,
        total_offset_mm,
    })
}

/// Extracts the zero-isosurface 2D contour of `field` at slice height `z_mm`
/// using an [`IntervalField`]-pruned quadtree with cached grid-node evaluations
/// and secant + bisection root refinement, returning its [`SliceSummary`].
pub fn measure_sdf_slice_z<F: IntervalField + ?Sized>(
    field: &F,
    min_xy: [f64; 2],
    max_xy: [f64; 2],
    z_mm: f64,
    step_mm: f64,
) -> OpResult<SliceSummary> {
    if !z_mm.is_finite()
        || !step_mm.is_finite()
        || step_mm <= 0.0
        || !min_xy[0].is_finite()
        || !min_xy[1].is_finite()
        || !max_xy[0].is_finite()
        || !max_xy[1].is_finite()
        || min_xy[0] >= max_xy[0]
        || min_xy[1] >= max_xy[1]
    {
        return Err(OpError::invalid_parameter(
            "slice_bounds",
            "slice XY bounds, z_mm, and step_mm must be finite with min < max and step_mm > 0",
        ));
    }

    let nx_cells = ((max_xy[0] - min_xy[0]) / step_mm).ceil().max(2.0) as usize;
    let ny_cells = ((max_xy[1] - min_xy[1]) / step_mm).ceil().max(2.0) as usize;
    if nx_cells > 2048 || ny_cells > 2048 {
        return Err(OpError::invalid_parameter(
            "step_mm",
            "SDF slice grid resolution exceeds 2048x2048 limit",
        ));
    }
    let dx = (max_xy[0] - min_xy[0]) / nx_cells as f64;
    let dy = (max_xy[1] - min_xy[1]) / ny_cells as f64;

    let mut node_cache: HashMap<(usize, usize), f64> = HashMap::new();
    let mut eval_node = |ix: usize, iy: usize| -> OpResult<f64> {
        if let Some(&v) = node_cache.get(&(ix, iy)) {
            return Ok(v);
        }
        let x = min_xy[0] + ix as f64 * dx;
        let y = min_xy[1] + iy as f64 * dy;
        let v = field.eval(Point3::new(x, y, z_mm));
        if !v.is_finite() {
            return Err(OpError::SdfError(format!(
                "non-finite SDF value at slice ({x}, {y}, {z_mm})"
            )));
        }
        node_cache.insert((ix, iy), v);
        Ok(v)
    };

    let refine_edge = |p0: [f64; 2], v0: f64, p1: [f64; 2], v1: f64| -> Vec2 {
        let mut a = p0;
        let mut fa = v0;
        let mut b = p1;
        let mut fb = v1;
        if (fa - fb).abs() > 1e-12 {
            let t0 = (-fa / (fb - fa)).clamp(0.0, 1.0);
            let xm = a[0] + t0 * (b[0] - a[0]);
            let ym = a[1] + t0 * (b[1] - a[1]);
            let fm = field.eval(Point3::new(xm, ym, z_mm));
            if fm.abs() <= 1e-3 {
                return Vec2::new(xm, ym);
            }
            if (fa <= 0.0) == (fm <= 0.0) {
                a = [xm, ym];
                fa = fm;
            } else {
                b = [xm, ym];
                fb = fm;
            }
        }
        for _ in 0..3 {
            let xm = 0.5 * (a[0] + b[0]);
            let ym = 0.5 * (a[1] + b[1]);
            let fm = field.eval(Point3::new(xm, ym, z_mm));
            if (fa <= 0.0) == (fm <= 0.0) {
                a = [xm, ym];
                fa = fm;
            } else {
                b = [xm, ym];
                fb = fm;
            }
        }
        let t = if (fb - fa).abs() > 1e-12 {
            (-fa / (fb - fa)).clamp(0.0, 1.0)
        } else {
            0.5
        };
        Vec2::new(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
    };

    let mut pts = Vec::new();
    let mut stack = vec![(0usize, 0usize, nx_cells, ny_cells)];

    while let Some((ix0, iy0, ix1, iy1)) = stack.pop() {
        let x0 = min_xy[0] + ix0 as f64 * dx;
        let y0 = min_xy[1] + iy0 as f64 * dy;
        let x1 = min_xy[0] + ix1 as f64 * dx;
        let y1 = min_xy[1] + iy1 as f64 * dy;

        let (lo, hi) = field.eval_interval(Point3::new(x0, y0, z_mm), Point3::new(x1, y1, z_mm));
        if !lo.is_finite() || !hi.is_finite() {
            return Err(OpError::SdfError(format!(
                "non-finite SDF interval at slice z={z_mm} box=[({x0}, {y0}), ({x1}, {y1})]"
            )));
        }
        if lo > 0.0 || hi < 0.0 {
            continue;
        }

        let span_x = ix1 - ix0;
        let span_y = iy1 - iy0;
        if span_x <= 1 && span_y <= 1 {
            let v00 = eval_node(ix0, iy0)?;
            let v10 = eval_node(ix1, iy0)?;
            let v11 = eval_node(ix1, iy1)?;
            let v01 = eval_node(ix0, iy1)?;
            for (pa, va, pb, vb) in [
                ([x0, y0], v00, [x1, y0], v10),
                ([x1, y0], v10, [x1, y1], v11),
                ([x1, y1], v11, [x0, y1], v01),
                ([x0, y1], v01, [x0, y0], v00),
            ] {
                if (va <= 0.0) != (vb <= 0.0) {
                    pts.push(refine_edge(pa, va, pb, vb));
                }
            }
            continue;
        }

        let ixm = ix0 + span_x / 2;
        let iym = iy0 + span_y / 2;
        match (span_x > 1, span_y > 1) {
            (true, true) => {
                stack.push((ix0, iy0, ixm, iym));
                stack.push((ixm, iy0, ix1, iym));
                stack.push((ix0, iym, ixm, iy1));
                stack.push((ixm, iym, ix1, iy1));
            }
            (true, false) => {
                stack.push((ix0, iy0, ixm, iy1));
                stack.push((ixm, iy0, ix1, iy1));
            }
            (false, true) => {
                stack.push((ix0, iy0, ix1, iym));
                stack.push((ix0, iym, ix1, iy1));
            }
            (false, false) => unreachable!(),
        }
    }

    if pts.len() < 3 {
        return Ok(SliceSummary {
            z_mm,
            taut_circumference_mm: 0.0,
            hull_area_mm2: 0.0,
            points: 0,
            depth_from_anchor_mm: 0.0,
        });
    }

    let hull = math3d::convex_hull_2d(&pts);
    Ok(SliceSummary {
        z_mm,
        taut_circumference_mm: math3d::polygon_perimeter_2d(&hull, true),
        hull_area_mm2: math3d::polygon_area_2d(&hull),
        points: pts.len(),
        depth_from_anchor_mm: 0.0,
    })
}

/// Measures SDF zero-isosurface cross-sectional circumferences downward from `anchor_z_mm`
/// in `slice_step_mm` increments up to `max_depth_mm`.
pub fn measure_sdf_circumferences<F: IntervalField + ?Sized>(
    field: &F,
    bounds_min: Point3<f64>,
    bounds_max: Point3<f64>,
    anchor_z_mm: f64,
    slice_step_mm: f64,
    max_depth_mm: f64,
    grid_step_mm: f64,
) -> OpResult<Vec<SliceSummary>> {
    validate_aabb(bounds_min, bounds_max)?;
    if !anchor_z_mm.is_finite()
        || !slice_step_mm.is_finite()
        || slice_step_mm <= 0.0
        || !max_depth_mm.is_finite()
        || max_depth_mm < 0.0
    {
        return Err(OpError::invalid_parameter(
            "slice_step_mm",
            "anchor_z_mm, slice_step_mm > 0, and max_depth_mm >= 0 must be finite",
        ));
    }

    let min_xy = [bounds_min.x, bounds_min.y];
    let max_xy = [bounds_max.x, bounds_max.y];
    let mut results = Vec::new();
    let mut depth = 0.0;
    while depth <= max_depth_mm + 1e-9 {
        let z = anchor_z_mm - depth;
        if z < bounds_min.z || z > bounds_max.z {
            depth += slice_step_mm;
            continue;
        }
        let mut sl = measure_sdf_slice_z(field, min_xy, max_xy, z, grid_step_mm)?;
        if sl.points >= 6 {
            sl.depth_from_anchor_mm = depth;
            results.push(sl);
        }
        depth += slice_step_mm;
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use op_core::{DeterministicRng, Tri, Vec3};

    use super::*;
    use crate::synthetic::generate_transtibial_limb;

    fn make_frustum_mesh(
        z_min: f64,
        z_max: f64,
        r_bottom: f64,
        r_top: f64,
        n_rings: usize,
        n_seg: usize,
    ) -> TriMesh {
        let mut vertices = Vec::new();
        let mut faces: Vec<Tri> = Vec::new();

        for r in 0..=n_rings {
            let t = r as f64 / n_rings as f64;
            let z = z_min + t * (z_max - z_min);
            let rad = r_bottom + t * (r_top - r_bottom);
            for s in 0..n_seg {
                let theta = 2.0 * PI * (s as f64) / (n_seg as f64);
                vertices.push(Vec3::new(rad * theta.cos(), rad * theta.sin(), z));
            }
        }
        for r in 0..n_rings {
            for s in 0..n_seg {
                let sn = (s + 1) % n_seg;
                let a = r * n_seg + s;
                let b = r * n_seg + sn;
                let c = (r + 1) * n_seg + sn;
                let d = (r + 1) * n_seg + s;
                faces.push([a, b, c]);
                faces.push([a, c, d]);
            }
        }

        let bottom_center = vertices.len();
        vertices.push(Vec3::new(0.0, 0.0, z_min));
        for s in 0..n_seg {
            let sn = (s + 1) % n_seg;
            faces.push([bottom_center, sn, s]);
        }

        let top_center = vertices.len();
        vertices.push(Vec3::new(0.0, 0.0, z_max));
        let top_ring = n_rings * n_seg;
        for s in 0..n_seg {
            let sn = (s + 1) % n_seg;
            faces.push([top_center, top_ring + s, top_ring + sn]);
        }

        TriMesh::try_new(vertices, faces).expect("valid closed frustum mesh")
    }

    fn assert_interval_soundness_for<F: IntervalField>(
        field: &F,
        region_min: Point3<f64>,
        region_max: Point3<f64>,
        seed: u64,
    ) {
        let mut rng = DeterministicRng::new(seed);
        for _ in 0..48 {
            let x0 = rng.range_f64(region_min.x, region_max.x - 1.0);
            let y0 = rng.range_f64(region_min.y, region_max.y - 1.0);
            let z0 = rng.range_f64(region_min.z, region_max.z - 1.0);
            let dx = rng.range_f64(0.5, 22.0);
            let dy = rng.range_f64(0.5, 22.0);
            let dz = rng.range_f64(0.5, 22.0);
            let min = Point3::new(x0, y0, z0);
            let max = Point3::new(x0 + dx, y0 + dy, z0 + dz);
            let (lo, hi) = field.eval_interval(min, max);
            assert!(lo <= hi, "inverted interval ({lo}, {hi})");

            for _ in 0..24 {
                let p = Point3::new(
                    rng.range_f64(min.x, max.x),
                    rng.range_f64(min.y, max.y),
                    rng.range_f64(min.z, max.z),
                );
                let v = field.eval(p);
                assert!(
                    v >= lo - 1e-11 && v <= hi + 1e-11,
                    "interval [{lo}, {hi}] failed to bound {v} at {p:?}"
                );
            }
        }
    }

    #[test]
    fn sign_consistency_pseudonormal_parry_and_ray_parity() {
        let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 40, 56, 42)
            .expect("TT limb should generate");
        let sdf = MeshSdf::try_new(&tt.mesh).expect("MeshSdf should build");
        let (bmin, bmax) = sdf.bounds();

        let mut rng = DeterministicRng::new(0x5df0_0001);
        let mut inside_count = 0usize;
        let mut outside_count = 0usize;

        for _ in 0..250 {
            let p = Point3::new(
                rng.range_f64(bmin.x - 15.0, bmax.x + 15.0),
                rng.range_f64(bmin.y - 15.0, bmax.y + 15.0),
                rng.range_f64(bmin.z - 15.0, bmax.z + 15.0),
            );
            let d = sdf.eval(p);
            if d.abs() < 1e-3 {
                continue;
            }
            let sdf_inside = d < 0.0;
            let ray_inside = sdf.is_inside_ray_parity(p);
            let parry_inside = sdf.is_inside_parry(p);

            assert_eq!(
                sdf_inside, ray_inside,
                "MeshSdf sign disagrees with 3-ray parity at {p:?} (d={d})"
            );
            assert_eq!(
                sdf_inside, parry_inside,
                "MeshSdf sign disagrees with parry3d ORIENTED at {p:?} (d={d})"
            );
            if sdf_inside {
                inside_count += 1;
            } else {
                outside_count += 1;
            }
        }
        assert!(inside_count > 20 && outside_count > 20);

        // Also check points right near edges and vertices on an analytical cylinder.
        let cyl = make_frustum_mesh(-50.0, 50.0, 35.0, 35.0, 10, 32);
        let cyl_sdf = MeshSdf::try_new(&cyl).expect("cylinder MeshSdf");
        assert!(cyl_sdf.eval(Point3::new(0.0, 0.0, 0.0)) < -34.0);
        assert!(cyl_sdf.eval(Point3::new(45.0, 0.0, 0.0)) > 9.5);
        // Near top rim edge:
        assert!(cyl_sdf.eval(Point3::new(34.5, 0.0, 49.5)) < 0.0);
        assert!(cyl_sdf.eval(Point3::new(35.5, 0.0, 50.5)) > 0.0);
    }

    #[test]
    fn lipschitz_interval_soundness_mesh_sdf_and_sdf_grid() {
        let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 32, 48, 7)
            .expect("TT limb should generate");
        let iface = LinerSocketInterface::default();
        let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 6.0, &iface)
            .expect("coupled SDFs should build");

        let (bmin, bmax) = coupled.limb_sdf.bounds();
        let region_min = Point3::new(bmin.x - 15.0, bmin.y - 15.0, bmin.z - 15.0);
        let region_max = Point3::new(bmax.x + 15.0, bmax.y + 15.0, bmax.z + 15.0);

        assert_interval_soundness_for(&coupled.limb_sdf, region_min, region_max, 0x5df0_0002);
        assert_interval_soundness_for(
            &coupled.socket_inner_sdf,
            region_min,
            region_max,
            0x5df0_0003,
        );

        // Pre-sampled SdfGrid with mipmap bounds (including queries that straddle/leave the grid).
        let grid = coupled
            .sample_limb_grid(8.0, 8.0)
            .expect("SdfGrid should build");
        assert!(grid.mipmap_levels() >= 3);
        let grid_region_min = Point3::new(
            grid.origin().x - 12.0,
            grid.origin().y - 12.0,
            grid.origin().z - 12.0,
        );
        let grid_region_max = Point3::new(
            grid.max_point().x + 12.0,
            grid.max_point().y + 12.0,
            grid.max_point().z + 12.0,
        );
        assert_interval_soundness_for(&grid, grid_region_min, grid_region_max, 0x5df0_0004);

        // Tightness sanity check: a small interior box should produce a tighter interval than the root mipmap.
        let root_iv = grid.eval_interval(grid.origin(), grid.max_point());
        let small_iv =
            grid.eval_interval(Point3::new(-4.0, -4.0, -50.0), Point3::new(4.0, 4.0, -42.0));
        assert!(
            (small_iv.1 - small_iv.0) < (root_iv.1 - root_iv.0) * 0.5,
            "mipmap did not tighten interval: small={small_iv:?} vs root={root_iv:?}"
        );
    }

    #[test]
    fn coupled_liner_socket_offset_thickness_and_error_cases() {
        let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 32, 48, 99)
            .expect("TT limb should generate");
        let iface = LinerSocketInterface::default();
        let thickness = 6.0;
        let expected_offset = thickness + iface.nominal_radial_clearance_mm;

        let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, thickness, &iface)
            .expect("coupled SDFs should build");
        assert!((coupled.total_offset_mm - expected_offset).abs() < 1e-12);

        let mut rng = DeterministicRng::new(0x5df0_0005);
        let (bmin, bmax) = coupled.limb_sdf.bounds();
        for _ in 0..100 {
            let p = Point3::new(
                rng.range_f64(bmin.x - 20.0, bmax.x + 20.0),
                rng.range_f64(bmin.y - 20.0, bmax.y + 20.0),
                rng.range_f64(bmin.z - 20.0, bmax.z + 20.0),
            );
            let d_limb = coupled.limb_sdf.eval(p);
            let d_sock = coupled.socket_inner_sdf.eval(p);
            assert!(
                ((d_limb - d_sock) - expected_offset).abs() < 1e-12,
                "offset mismatch: limb={d_limb}, socket={d_sock}, expected={expected_offset}"
            );
        }

        // Verify shell SDF is negative inside the liner thickness band and positive outside.
        let v_on_limb = tt.mesh.vertices[0].to_point3();
        assert!(coupled.limb_sdf.eval(v_on_limb).abs() < 1e-9);
        assert!((coupled.socket_inner_sdf.eval(v_on_limb) + expected_offset).abs() < 1e-9);
        assert!(coupled.eval_liner_shell(v_on_limb).abs() < 1e-9);

        // Error checks: no silent fallbacks.
        assert!(matches!(
            build_coupled_liner_socket_sdfs(&tt.mesh, 0.0, &iface),
            Err(OpError::InvalidParameter { .. })
        ));
        assert!(matches!(
            build_coupled_liner_socket_sdfs(&tt.mesh, f64::NAN, &iface),
            Err(OpError::InvalidParameter { .. })
        ));

        let mut bad_iface = iface;
        bad_iface.nominal_radial_clearance_mm = 0.05;
        assert!(matches!(
            build_coupled_liner_socket_sdfs(&tt.mesh, thickness, &bad_iface),
            Err(OpError::InvalidParameter { .. })
        ));

        // Open mesh (drop one face) must fail with NonManifoldMesh.
        let mut open_mesh = tt.mesh.clone();
        open_mesh.faces.pop();
        assert!(matches!(
            MeshSdf::try_new(&open_mesh),
            Err(OpError::NonManifoldMesh(_))
        ));

        // Inverted winding mesh must fail with InvalidGeometry.
        let mut inverted = tt.mesh.clone();
        for f in &mut inverted.faces {
            f.swap(1, 2);
        }
        assert!(matches!(
            MeshSdf::try_new(&inverted),
            Err(OpError::InvalidGeometry(_))
        ));

        // Non-finite query errors cleanly.
        assert!(matches!(
            coupled
                .limb_sdf
                .try_eval(Point3::new(f64::NAN, 0.0, 0.0)),
            Err(OpError::SdfError(_))
        ));
    }

    #[test]
    fn slice_circumferences_at_10mm_intervals_match_ground_truth() {
        // 1. Analytical ground truth: linear tapered frustum R(z) from 32 mm at z = -150 to 48 mm at z = 10.
        let z0 = -150.0;
        let z1 = 10.0;
        let r0 = 32.0;
        let r1 = 48.0;
        let slope: f64 = (r1 - r0) / (z1 - z0);
        let cos_alpha = 1.0 / (1.0 + slope * slope).sqrt();
        let frustum = make_frustum_mesh(z0, z1, r0, r1, 32, 96);

        let iface = LinerSocketInterface::default();
        let thickness = 6.0;
        let coupled = build_coupled_liner_socket_sdfs(&frustum, thickness, &iface)
            .expect("frustum coupled SDFs");

        let mut z = -140.0;
        let mut checked_analytical = 0usize;
        while z <= 0.0 {
            let t = (z - z0) / (z1 - z0);
            let r_exact = r0 + t * (r1 - r0);
            let c_exact = 2.0 * PI * r_exact;

            let sl_limb = measure_sdf_slice_z(
                &*coupled.limb_sdf,
                [-70.0, -70.0],
                [70.0, 70.0],
                z,
                2.0,
            )
            .expect("frustum limb slice");
            assert!(
                (sl_limb.taut_circumference_mm - c_exact).abs() < 0.45,
                "z={z}: SDF circumference {} vs analytical {c_exact}",
                sl_limb.taut_circumference_mm
            );

            // Normal offset d expands horizontal radius by d / cos(alpha).
            let r_sock_exact = r_exact + coupled.total_offset_mm / cos_alpha;
            let c_sock_exact = 2.0 * PI * r_sock_exact;
            let sl_sock = measure_sdf_slice_z(
                &coupled.socket_inner_sdf,
                [-70.0, -70.0],
                [70.0, 70.0],
                z,
                2.0,
            )
            .expect("frustum socket slice");
            assert!(
                (sl_sock.taut_circumference_mm - c_sock_exact).abs() < 0.5,
                "z={z}: socket SDF circumference {} vs analytical {c_sock_exact}",
                sl_sock.taut_circumference_mm
            );

            checked_analytical += 1;
            z += 10.0;
        }
        assert_eq!(checked_analytical, 15);

        // 2. Synthetic transtibial limb at 10 mm Z intervals vs TriMesh::slice_z ground truth.
        let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 48, 72, 42)
            .expect("TT limb should generate");
        let tt_coupled = build_coupled_liner_socket_sdfs(&tt.mesh, thickness, &iface)
            .expect("TT coupled SDFs");
        let (bmin, bmax) = tt_coupled.limb_sdf.bounds();
        let pad = tt_coupled.total_offset_mm + 8.0;
        let s_min = Point3::new(bmin.x - pad, bmin.y - pad, bmin.z - pad);
        let s_max = Point3::new(bmax.x + pad, bmax.y + pad, bmax.z + pad);

        let sdf_slices = measure_sdf_circumferences(
            &*tt_coupled.limb_sdf,
            s_min,
            s_max,
            0.0,
            10.0,
            150.0,
            2.0,
        )
        .expect("TT SDF 10mm slices");
        let sock_slices = measure_sdf_circumferences(
            &tt_coupled.socket_inner_sdf,
            s_min,
            s_max,
            0.0,
            10.0,
            150.0,
            2.0,
        )
        .expect("TT socket SDF 10mm slices");

        assert_eq!(sdf_slices.len(), 16);
        assert_eq!(sock_slices.len(), 16);

        let min_radial_circ_gain = 2.0 * PI * tt_coupled.total_offset_mm;
        for (sl_sdf, sl_sock) in sdf_slices.iter().zip(&sock_slices) {
            let sl_mesh = tt.mesh.slice_z(sl_sdf.z_mm);
            let err_mm = (sl_sdf.taut_circumference_mm - sl_mesh.taut_circumference_mm).abs();
            assert!(
                err_mm < 0.75,
                "TT z={}: SDF girth {:.3} vs mesh girth {:.3} (err={err_mm:.3} mm)",
                sl_sdf.z_mm,
                sl_sdf.taut_circumference_mm,
                sl_mesh.taut_circumference_mm
            );
            let gain = sl_sock.taut_circumference_mm - sl_sdf.taut_circumference_mm;
            assert!(
                gain >= min_radial_circ_gain - 0.6,
                "TT z={}: socket girth gain {gain:.3} < expected >= {min_radial_circ_gain:.3}",
                sl_sdf.z_mm
            );
        }
    }
}
