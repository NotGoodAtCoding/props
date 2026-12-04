//! Integration tests wiring `op-lattice` synthetic TT liners into `op-mfg`
//! sparse `0.5 mm` brick flushability & hydraulic pore validation (`< 5 s` native release).

use nalgebra::Point3;
use op_core::{
    band_interval, validate_aabb, ConstantField, IntervalField, LinerSocketInterface, OpError,
    ScalarField,
};
use op_lattice::{
    BlendLatticeSpec, BlendedLatticeField, ConstantWeights, HygieneSkinConfig, HygieneSkinLiner,
    TopologyKind,
};
use op_mfg::{validate_sdf_flushability, FlushabilityConfig};
use op_rectify::{build_coupled_liner_socket_sdfs, generate_transtibial_limb, SdfGrid};

/// Closed-cell synthetic spherical shell (`r in [12, 18] mm`) with zero ports.
struct ClosedSyntheticSphereShell {
    r_inner_mm: f64,
    r_outer_mm: f64,
}

impl ScalarField for ClosedSyntheticSphereShell {
    fn eval(&self, p: Point3<f64>) -> f64 {
        let r = p.coords.norm();
        let mid = 0.5 * (self.r_inner_mm + self.r_outer_mm);
        let half_t = 0.5 * (self.r_outer_mm - self.r_inner_mm);
        (r - mid).abs() - half_t
    }
}

impl IntervalField for ClosedSyntheticSphereShell {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        let mut min_r2 = 0.0;
        let mut max_r2 = 0.0;
        for axis in 0..3 {
            let lo = min[axis];
            let hi = max[axis];
            let nearest = if lo <= 0.0 && 0.0 <= hi {
                0.0
            } else {
                lo.abs().min(hi.abs())
            };
            let farthest = lo.abs().max(hi.abs());
            min_r2 += nearest * nearest;
            max_r2 += farthest * farthest;
        }
        let mid = 0.5 * (self.r_inner_mm + self.r_outer_mm);
        let half_t = 0.5 * (self.r_outer_mm - self.r_inner_mm);
        band_interval(min_r2.sqrt(), max_r2.sqrt(), mid, half_t)
    }
}

struct OriginSphereLimb {
    radius_mm: f64,
}

impl ScalarField for OriginSphereLimb {
    fn eval(&self, p: Point3<f64>) -> f64 {
        p.coords.norm() - self.radius_mm
    }
}

impl IntervalField for OriginSphereLimb {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        op_core::eval_lipschitz_interval(self, min, max, 1.0)
    }
}

fn build_synthetic_tt_fixture() -> (SdfGrid, Point3<f64>, Point3<f64>, Point3<f64>) {
    let tt = generate_transtibial_limb(160.0, 52.0, 34.0, 35.0, false, false, 24, 32, 42)
        .expect("synthetic TT limb");
    let iface = LinerSocketInterface::default();
    let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 6.0, &iface).expect("coupled SDFs");
    let limb_grid = coupled
        .sample_limb_grid(10.0, 2.0)
        .expect("sampled TT limb SdfGrid");
    let distal_apex = tt.landmark_coords["distal_end"].to_point3();
    let (bmin, bmax) = coupled.limb_sdf.bounds();
    let z_min = distal_apex.z - 12.0;
    let z_max = 15.0;
    let bounds_min = Point3::new(bmin.x - 8.0, bmin.y - 8.0, z_min);
    let bounds_max = Point3::new(bmax.x + 8.0, bmax.y + 8.0, z_max);
    (limb_grid, distal_apex, bounds_min, bounds_max)
}

#[test]
fn closed_cell_synthetic_sphere_fails_with_trapped_void_detected() {
    let shell = ClosedSyntheticSphereShell {
        r_inner_mm: 12.0,
        r_outer_mm: 18.0,
    };
    let limb = OriginSphereLimb { radius_mm: 12.0 };
    let cfg = FlushabilityConfig::new(
        Point3::new(-22.0, -22.0, -22.0),
        Point3::new(22.0, 22.0, 22.0),
        6.0,
    )
    .expect("valid flushability config");

    let err = validate_sdf_flushability(&shell, &limb, &cfg)
        .expect_err("closed-cell sphere must fail sparse hygiene gatekeeper");
    match err {
        OpError::TrappedVoidDetected {
            trapped_voxels,
            component_count,
            voxel_size_mm,
            ..
        } => {
            assert_eq!(component_count, 1);
            assert!(trapped_voxels > 50_000);
            assert!((voxel_size_mm - 0.5).abs() < 1e-12);
        }
        other => panic!("expected OpError::TrappedVoidDetected, got {other:?}"),
    }
}

fn verify_tt_liner_sparse_hygiene(
    topology: TopologyKind,
    use_open_channel: bool,
    relative_density: f64,
) {
    let (limb_grid, distal_apex, bounds_min, bounds_max) = build_synthetic_tt_fixture();
    let liner_thickness_mm = 6.0;

    let skin_cfg = if use_open_channel {
        HygieneSkinConfig::open_channel_with_distal_ports(distal_apex, liner_thickness_mm)
            .expect("open_channel_with_distal_ports")
    } else {
        HygieneSkinConfig::membrane_with_distal_ports(distal_apex, liner_thickness_mm)
            .expect("membrane_with_distal_ports")
    }
    .with_z_bounds(bounds_min.z, bounds_max.z)
    .expect("valid z bounds");

    let lattice = BlendedLatticeField::new(
        BlendLatticeSpec::default(),
        ConstantWeights::pure(topology),
        ConstantField::new(relative_density).expect("valid density"),
    )
    .expect("blended lattice");

    let liner = HygieneSkinLiner::new(limb_grid.clone(), lattice, skin_cfg).expect("hygiene liner");
    let flush_cfg =
        FlushabilityConfig::new(bounds_min, bounds_max, liner_thickness_mm).expect("flush cfg");

    let report = validate_sdf_flushability(&liner, &limb_grid, &flush_cfg).unwrap_or_else(|e| {
        panic!("sparse 0.5 mm flushability failed for {topology:?} (open_channel={use_open_channel}): {e:?}")
    });

    eprintln!(
        "[{topology:?} open_channel={use_open_channel}] elapsed={:.1} ms, active_bricks={}/{}, min_pore={:.2} mm, flushable_frac={:.3}",
        report.elapsed_ms,
        report.active_bricks,
        report.total_bricks,
        report.min_channel_diameter_mm,
        report.flushable_void_fraction,
    );

    assert_eq!(report.trapped_void_voxels, 0);
    assert_eq!(report.trapped_components, 0);
    assert!(report.interior_void_voxels > 0);
    assert!(report.drained_void_voxels > 0);
    assert!(
        report.interior_void_voxels - report.drained_void_voxels <= 32,
        "unexpectedly many ignored sub-speck void voxels: interior={}, drained={}",
        report.interior_void_voxels,
        report.drained_void_voxels
    );
    assert!(
        report.min_channel_diameter_mm >= 2.0,
        "expected >= 2.0 mm hydraulic pore diameter, got {}",
        report.min_channel_diameter_mm
    );
    assert!(
        report.flushable_void_fraction >= 0.85,
        "expected flushable fraction >= 0.85, got {}",
        report.flushable_void_fraction
    );
    if !cfg!(debug_assertions) {
        assert!(
            report.elapsed_ms < 5000.0,
            "{topology:?} (open_channel={use_open_channel}) took {:.1} ms (>= 5000 ms release budget)",
            report.elapsed_ms
        );
    }
}

#[test]
fn gyroid_membrane_and_open_channel_tt_liners_pass_half_mm_sparse_hygiene_under_5s() {
    verify_tt_liner_sparse_hygiene(TopologyKind::Gyroid, false, 0.30);
    verify_tt_liner_sparse_hygiene(TopologyKind::Gyroid, true, 0.30);
}

#[test]
fn offset_diamond_membrane_and_open_channel_tt_liners_pass_half_mm_sparse_hygiene_under_5s() {
    verify_tt_liner_sparse_hygiene(TopologyKind::OffsetDiamond, false, 0.30);
    verify_tt_liner_sparse_hygiene(TopologyKind::OffsetDiamond, true, 0.30);
}
