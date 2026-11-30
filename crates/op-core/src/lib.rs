//! Shared contracts, physical units, typed errors, spatial fields, and mesh bridges for the O&P CAD/CAM suite.

pub mod error;
pub mod field;
pub mod interface;
pub mod mesh;
pub mod units;

pub use error::{OpError, OpResult};
pub use field::{
    box_center_and_half_diag, eval_lipschitz_interval, lipschitz_interval, validate_aabb,
    ConstantField, IntervalField, LandmarkRbfField, LandmarkRbfTerm, LipschitzIntervalField,
    RbfKernel, ScalarField, WeightedSumField,
};
pub use interface::{KeywaySpec, LinerSocketInterface, RetentionBrimSpec};
pub use mesh::{
    read_stl_bytes, try_write_binary_stl_bytes, write_binary_stl_bytes, EdgeTopology,
    SliceSummary, Tri, TriMesh,
};
pub use units::{
    math3d, DeterministicRng, Megapascals, Millimeters, Newtons, Vec2, Vec3, COORDINATE_FRAME,
    PROXIMAL_AXIS, UNIT_FORCE, UNIT_LENGTH, UNIT_STRESS,
};

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use nalgebra::Point3;

    use super::*;

    struct LinearAxisField {
        slope: [f64; 3],
        offset: f64,
    }

    impl ScalarField for LinearAxisField {
        fn eval(&self, p: Point3<f64>) -> f64 {
            self.offset + self.slope[0] * p.x + self.slope[1] * p.y + self.slope[2] * p.z
        }
    }

    fn unit_cube_mesh(side_mm: f64) -> TriMesh {
        let s = side_mm;
        let pts = [
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(s, 0.0, 0.0),
            Point3::new(s, s, 0.0),
            Point3::new(0.0, s, 0.0),
            Point3::new(0.0, 0.0, s),
            Point3::new(s, 0.0, s),
            Point3::new(s, s, s),
            Point3::new(0.0, s, s),
        ];
        // Outward CCW winding
        let faces = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ];
        TriMesh::from_nalgebra_points(&pts, faces).expect("valid cube mesh")
    }

    fn assert_interval_soundness<F: IntervalField>(field: &F, seed: u64) {
        let mut rng = DeterministicRng::new(seed);
        for _ in 0..40 {
            let x0 = rng.range_f64(-60.0, 60.0);
            let y0 = rng.range_f64(-60.0, 60.0);
            let z0 = rng.range_f64(0.0, 180.0);
            let dx = rng.range_f64(0.5, 25.0);
            let dy = rng.range_f64(0.5, 25.0);
            let dz = rng.range_f64(0.5, 25.0);
            let min = Point3::new(x0, y0, z0);
            let max = Point3::new(x0 + dx, y0 + dy, z0 + dz);
            let (lo, hi) = field.eval_interval(min, max);
            assert!(lo <= hi, "inverted interval: ({lo}, {hi})");

            for _ in 0..32 {
                let p = Point3::new(
                    rng.range_f64(min.x, max.x),
                    rng.range_f64(min.y, max.y),
                    rng.range_f64(min.z, max.z),
                );
                let v = field.eval(p);
                assert!(
                    v >= lo - 1e-12 && v <= hi + 1e-12,
                    "interval [{lo}, {hi}] failed to bound value {v} at {p:?}"
                );
            }
        }
    }

    #[test]
    fn scalar_and_interval_fields_are_sound() {
        let c = ConstantField::new(3.25).expect("finite constant");
        assert_eq!(c.eval(Point3::new(1.0, 2.0, 3.0)), 3.25);
        assert_eq!(
            c.eval_interval(Point3::origin(), Point3::new(10.0, 10.0, 10.0)),
            (3.25, 3.25)
        );
        assert!(ConstantField::new(f64::NAN).is_err());

        // Linear field f(p) = 2x - y + 0.5z + 1 has Lipschitz constant ||(2, -1, 0.5)||.
        let k = (2.0_f64 * 2.0 + 1.0 + 0.25).sqrt();
        let lip = LipschitzIntervalField::new(
            LinearAxisField {
                slope: [2.0, -1.0, 0.5],
                offset: 1.0,
            },
            k,
        )
        .expect("valid Lipschitz constant");
        assert_interval_soundness(&lip, 0xA11C_E001);

        let lm_gauss = LandmarkRbfField::new(
            0.2,
            RbfKernel::Gaussian,
            vec![
                LandmarkRbfTerm::new(Point3::new(0.0, 32.0, 95.0), 14.0, 0.8).unwrap(),
                LandmarkRbfTerm::new(Point3::new(26.0, -4.0, 110.0), 10.0, -0.35).unwrap(),
            ],
        )
        .expect("valid Gaussian RBF");
        assert_interval_soundness(&lm_gauss, 0xA11C_E002);

        let lm_wendland = LandmarkRbfField::new(
            0.5,
            RbfKernel::CompactWendlandC2,
            vec![
                LandmarkRbfTerm::new(Point3::new(-10.0, 15.0, 60.0), 18.0, 0.6).unwrap(),
                LandmarkRbfTerm::new(Point3::new(5.0, -18.0, 80.0), 12.0, -0.25).unwrap(),
            ],
        )
        .expect("valid Wendland RBF");
        assert_interval_soundness(&lm_wendland, 0xA11C_E003);

        // WeightedSumField combining IntervalFields preserves soundness (including negative weight).
        let weighted: WeightedSumField<Arc<dyn IntervalField>> = WeightedSumField::new(vec![
            (Arc::new(lm_gauss) as Arc<dyn IntervalField>, 0.7),
            (Arc::new(lm_wendland) as Arc<dyn IntervalField>, -0.3),
            (Arc::new(c) as Arc<dyn IntervalField>, 1.0),
        ])
        .expect("valid weighted sum");
        assert_interval_soundness(&weighted, 0xA11C_E004);

        let norm = WeightedSumField::normalized(vec![(c, 2.0), (c, 6.0)]).unwrap();
        assert!((norm.eval(Point3::origin()) - 3.25).abs() < 1e-12);
        assert!(WeightedSumField::<ConstantField>::normalized(vec![(c, -1.0)]).is_err());
    }

    #[test]
    fn liner_socket_interface_serde_and_validation() {
        let iface = LinerSocketInterface::default();
        iface.validate().expect("default interface must validate");

        let json = serde_json::to_string_pretty(&iface).expect("serialize interface");
        let decoded: LinerSocketInterface =
            serde_json::from_str(&json).expect("deserialize interface");
        assert_eq!(iface, decoded);

        let offset = iface.total_socket_inner_offset_mm(6.0).unwrap();
        assert!((offset - 6.4).abs() < 1e-12);

        let mut bad = iface;
        bad.nominal_radial_clearance_mm = 0.1;
        assert!(matches!(
            bad.validate(),
            Err(OpError::InvalidParameter { .. })
        ));

        let mut bad_keyway = iface;
        bad_keyway.keyway.radial_clearance_mm = 0.15;
        assert!(matches!(
            bad_keyway.validate(),
            Err(OpError::InvalidParameter { .. })
        ));
    }

    #[test]
    fn trimesh_nalgebra_bridges_stl_and_topology() {
        let cube = unit_cube_mesh(10.0);
        assert!(cube.is_watertight_manifold());
        cube.ensure_watertight_manifold().unwrap();
        assert!((cube.signed_volume() - 1000.0).abs() < 1e-9);

        let arrays = cube.vertices_as_arrays();
        assert_eq!(arrays.len(), 8);
        assert_eq!(arrays[6], [10.0, 10.0, 10.0]);
        assert_eq!(cube.to_nalgebra_points().len(), 8);
        assert_eq!(cube.point(6).unwrap(), Point3::new(10.0, 10.0, 10.0));
        assert!(cube.point(99).is_err());

        let slice = cube.slice_z(5.0);
        assert!((slice.taut_circumference_mm - 40.0).abs() < 1e-6);
        assert!((slice.hull_area_mm2 - 100.0).abs() < 1e-6);

        let stl_bytes = try_write_binary_stl_bytes(&cube, "op-core-test").unwrap();
        let reloaded = read_stl_bytes(&stl_bytes, 1e-4).unwrap();
        assert!(reloaded.is_watertight_manifold());
        assert!((reloaded.signed_volume() - 1000.0).abs() < 1e-4);

        // Error checks: no silent fallbacks.
        assert!(TriMesh::try_new(vec![], vec![]).is_err());
        assert!(TriMesh::try_new(vec![Vec3::new(0.0, 0.0, f64::NAN)], vec![[0, 0, 0]]).is_err());
        assert!(TriMesh::try_new(vec![Vec3::default()], vec![[0, 1, 2]]).is_err());
        assert!(read_stl_bytes(&[0u8; 16], 1e-3).is_err());
        assert!(read_stl_bytes(&stl_bytes, -0.1).is_err());
    }

    #[test]
    fn units_and_math3d_primitives() {
        assert_eq!(Millimeters::positive(4.5, "wall").unwrap().get(), 4.5);
        assert!(Millimeters::positive(0.0, "wall").is_err());
        assert!(Newtons::new(f64::INFINITY).is_err());
        assert_eq!(Megapascals::positive(12.0, "e").unwrap().get(), 12.0);
        assert!(Megapascals::positive(-1.0, "e").is_err());

        let mut rng_a = DeterministicRng::new(42);
        let mut rng_b = DeterministicRng::new(42);
        for _ in 0..8 {
            assert_eq!(rng_a.next_u64(), rng_b.next_u64());
        }

        let rotated = math3d::rodrigues_rotate(
            Vec3::new(1.0, 0.0, 0.0),
            PROXIMAL_AXIS.into(),
            std::f64::consts::FRAC_PI_2,
            Vec3::default(),
        );
        assert!((rotated.x).abs() < 1e-12);
        assert!((rotated.y - 1.0).abs() < 1e-12);
        assert!((rotated.z).abs() < 1e-12);

        let cov = [[5.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 9.0]];
        let (evals, _evecs) = math3d::jacobi_eigen_3x3(cov, 32);
        assert!((evals[0] - 9.0).abs() < 1e-12);
        assert!((evals[1] - 5.0).abs() < 1e-12);
        assert!((evals[2] - 2.0).abs() < 1e-12);
    }
}
