use std::sync::Arc;

use nalgebra::Point3;
use op_core::{
    math3d, read_stl_bytes, try_write_binary_stl_bytes, ClinicalAnnotation, ClinicalId,
    ConstantField, DensityOverrideTerm, DeterministicRng, FitHistoryEntry, IntervalField,
    LandmarkRbfField, LandmarkRbfTerm, LinerSocketInterface, LipschitzIntervalField, Megapascals,
    Millimeters, Newtons, OpError, RbfKernel, ResolutionStatus, ScalarField, SymptomType, TriMesh,
    Vec3, WeightedSumField, PROXIMAL_AXIS,
};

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

    let k = (2.0_f64 * 2.0 + 1.0 + 0.25).sqrt();
    let lip = LipschitzIntervalField::new(
        LinearAxisField {
            slope: [2.0, -1.0, 0.5],
            offset: 1.0,
        },
        k,
    )
    .expect("valid Lipschitz constant");
    assert_interval_soundness(&lip, 0xa11c_e001);

    let lm_gauss = LandmarkRbfField::new(
        0.2,
        RbfKernel::Gaussian,
        vec![
            LandmarkRbfTerm::new(Point3::new(0.0, 32.0, 95.0), 14.0, 0.8).unwrap(),
            LandmarkRbfTerm::new(Point3::new(26.0, -4.0, 110.0), 10.0, -0.35).unwrap(),
        ],
    )
    .expect("valid Gaussian RBF");
    assert_interval_soundness(&lm_gauss, 0xa11c_e002);

    let lm_wendland = LandmarkRbfField::new(
        0.5,
        RbfKernel::CompactWendlandC2,
        vec![
            LandmarkRbfTerm::new(Point3::new(-10.0, 15.0, 60.0), 18.0, 0.6).unwrap(),
            LandmarkRbfTerm::new(Point3::new(5.0, -18.0, 80.0), 12.0, -0.25).unwrap(),
        ],
    )
    .expect("valid Wendland RBF");
    assert_interval_soundness(&lm_wendland, 0xa11c_e003);

    let weighted: WeightedSumField<Arc<dyn IntervalField>> = WeightedSumField::new(vec![
        (Arc::new(lm_gauss) as Arc<dyn IntervalField>, 0.7),
        (Arc::new(lm_wendland) as Arc<dyn IntervalField>, -0.3),
        (Arc::new(c) as Arc<dyn IntervalField>, 1.0),
    ])
    .expect("valid weighted sum");
    assert_interval_soundness(&weighted, 0xa11c_e004);

    let norm = WeightedSumField::normalized(vec![(c, 2.0), (c, 6.0)]).unwrap();
    assert!((norm.eval(Point3::origin()) - 3.25).abs() < 1e-12);
    assert!(WeightedSumField::<ConstantField>::normalized(vec![(c, -1.0)]).is_err());
}

#[test]
fn liner_socket_interface_serde_and_validation() {
    let iface = LinerSocketInterface::default();
    iface.validate().expect("default interface must validate");

    let json = serde_json::to_string_pretty(&iface).expect("serialize interface");
    let decoded: LinerSocketInterface = serde_json::from_str(&json).expect("deserialize interface");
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

#[test]
fn trapped_void_error_formatting_and_variants() {
    let err = OpError::trapped_void_detected(128, 3, 0.5, "sealed interior gyroid pockets");
    assert!(matches!(
        err,
        OpError::TrappedVoidDetected {
            trapped_voxels: 128,
            component_count: 3,
            voxel_size_mm,
            ..
        } if (voxel_size_mm - 0.5).abs() < 1e-12
    ));
    let msg = err.to_string();
    assert!(msg.contains("128 voxels"));
    assert!(msg.contains("3 blind pocket(s)"));
    assert!(msg.contains("0.500 mm"));
    assert!(msg.contains("sealed interior gyroid pockets"));

    let legacy = OpError::DrainageViolation("legacy drainage error".to_string());
    assert!(legacy.to_string().contains("legacy drainage error"));
}

#[test]
fn clinical_id_deterministic_rfc4122_uuid_json_roundtrip() {
    let mut rng_a = DeterministicRng::new(0x1234_5678_9abc_def0);
    let mut rng_b = DeterministicRng::new(0x1234_5678_9abc_def0);
    let id_a = ClinicalId::from_rng(&mut rng_a);
    let id_b = ClinicalId::from_rng(&mut rng_b);
    assert_eq!(id_a, id_b);
    assert_eq!(id_a, ClinicalId::from_seed(0x1234_5678_9abc_def0));
    assert_ne!(id_a, ClinicalId::from_seed(0x1234_5678_9abc_def1));

    let s = id_a.to_string();
    assert_eq!(s.len(), 36);
    let parts: Vec<&str> = s.split('-').collect();
    assert_eq!(parts.len(), 5);
    assert_eq!(
        parts.iter().map(|p| p.len()).collect::<Vec<_>>(),
        vec![8, 4, 4, 4, 12]
    );
    // RFC 4122 version 4 and variant 1 bits.
    assert!(parts[2].starts_with('4'));
    assert!(matches!(
        parts[3].chars().next(),
        Some('8' | '9' | 'a' | 'b')
    ));
    assert!(s
        .chars()
        .all(|c| c == '-' || matches!(c, '0'..='9' | 'a'..='f')));

    let json = serde_json::to_string(&id_a).expect("serialize ClinicalId");
    assert_eq!(json, format!("\"{s}\""));
    let decoded: ClinicalId = serde_json::from_str(&json).expect("deserialize ClinicalId");
    assert_eq!(decoded, id_a);
    assert_eq!(s.to_uppercase().parse::<ClinicalId>().unwrap(), id_a);

    assert!(matches!(
        ClinicalId::parse_str("not-a-uuid"),
        Err(OpError::InvalidParameter { .. })
    ));
    assert!(matches!(
        ClinicalId::parse_str("550e8400e29b41d4a7164466554400001234"),
        Err(OpError::InvalidParameter { .. })
    ));
    assert!(matches!(
        ClinicalId::parse_str("550e8400-e29b-41d4-a716-44665544000g"),
        Err(OpError::InvalidParameter { .. })
    ));
}

#[test]
fn clinical_annotation_and_fit_history_validation_and_serde() {
    let mut rng = DeterministicRng::new(0xfeed_cafe_0001);
    let ann_id = ClinicalId::from_rng(&mut rng);
    let mod_id = ClinicalId::from_rng(&mut rng);
    let hist_id = ClinicalId::from_rng(&mut rng);

    let ann = ClinicalAnnotation::new(
        ann_id,
        "2026-12-03T21:00:00Z",
        Point3::new(0.0, 28.5, 92.0),
        12.0,
        SymptomType::BonyPain,
        4,
        Some(mod_id),
        Some("liner-v2".to_string()),
        ResolutionStatus::Improved,
        "Distal tibial crest tenderness",
    )
    .expect("valid ClinicalAnnotation");

    let json = serde_json::to_string_pretty(&ann).expect("serialize ClinicalAnnotation");
    let decoded: ClinicalAnnotation =
        serde_json::from_str(&json).expect("deserialize ClinicalAnnotation");
    assert_eq!(decoded, ann);

    for symptom in [
        SymptomType::Redness,
        SymptomType::Blister,
        SymptomType::BonyPain,
        SymptomType::Pinching,
        SymptomType::Slippage,
    ] {
        let mut s_ann = ann.clone();
        s_ann.symptom = symptom;
        s_ann.validate().unwrap();
        let rt: ClinicalAnnotation =
            serde_json::from_str(&serde_json::to_string(&s_ann).unwrap()).unwrap();
        assert_eq!(rt.symptom, symptom);
    }

    // Invalid severities (0 and 6) must fail with OpError::InvalidParameter.
    for bad_sev in [0u8, 6u8] {
        let mut bad = ann.clone();
        bad.severity = bad_sev;
        assert!(
            matches!(bad.validate(), Err(OpError::InvalidParameter { .. })),
            "severity {bad_sev} should be rejected"
        );
    }

    // Non-finite coordinates must fail with OpError::InvalidParameter.
    for bad_pos in [
        Point3::new(f64::NAN, 0.0, 50.0),
        Point3::new(0.0, f64::INFINITY, 50.0),
        Point3::new(0.0, 0.0, f64::NEG_INFINITY),
    ] {
        let mut bad = ann.clone();
        bad.position_mm = bad_pos;
        assert!(matches!(
            bad.validate(),
            Err(OpError::InvalidParameter { .. })
        ));
    }

    // Non-positive or non-finite radius must fail.
    for bad_r in [0.0, -5.0, f64::NAN] {
        let mut bad = ann.clone();
        bad.radius_mm = bad_r;
        assert!(matches!(
            bad.validate(),
            Err(OpError::InvalidParameter { .. })
        ));
    }

    let history = FitHistoryEntry::new(
        hist_id,
        "liner-v2",
        "2026-12-03T21:05:00Z",
        Some("sha256:abc123".to_string()),
        vec![ann_id],
        "Added 2.4 mm crest relief",
    )
    .expect("valid FitHistoryEntry");
    let h_json = serde_json::to_string(&history).expect("serialize FitHistoryEntry");
    let h_decoded: FitHistoryEntry =
        serde_json::from_str(&h_json).expect("deserialize FitHistoryEntry");
    assert_eq!(h_decoded, history);

    assert!(matches!(
        FitHistoryEntry::new(hist_id, "   ", "2026-12-03T21:05:00Z", None, vec![], ""),
        Err(OpError::InvalidParameter { .. })
    ));
}

#[test]
fn density_override_term_interval_soundness_and_validation() {
    let ann_id = ClinicalId::from_seed(77);
    let center = Point3::new(5.0, 24.0, 88.0);

    let gauss_soft =
        DensityOverrideTerm::new(Some(ann_id), center, 15.0, -0.15, RbfKernel::Gaussian)
            .expect("valid Gaussian override");
    assert!((gauss_soft.eval(center) - (-0.15)).abs() < 1e-12);
    assert_interval_soundness(&gauss_soft, 0x9988_0001);

    let wendland_stiff =
        DensityOverrideTerm::new(None, center, 18.0, 0.20, RbfKernel::CompactWendlandC2)
            .expect("valid Wendland override");
    assert!((wendland_stiff.eval(center) - 0.20).abs() < 1e-12);
    assert_eq!(wendland_stiff.eval(center + nalgebra::Vector3::new(18.0, 0.0, 0.0)), 0.0);
    assert_interval_soundness(&wendland_stiff, 0x9988_0002);

    let json = serde_json::to_string(&gauss_soft).unwrap();
    let decoded: DensityOverrideTerm = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, gauss_soft);

    assert!(matches!(
        DensityOverrideTerm::new(None, Point3::new(f64::NAN, 0.0, 0.0), 10.0, -0.1, RbfKernel::Gaussian),
        Err(OpError::InvalidParameter { .. })
    ));
    assert!(matches!(
        DensityOverrideTerm::new(None, center, 0.0, -0.1, RbfKernel::Gaussian),
        Err(OpError::InvalidParameter { .. })
    ));
    assert!(matches!(
        DensityOverrideTerm::new(None, center, 10.0, -1.5, RbfKernel::Gaussian),
        Err(OpError::InvalidParameter { .. })
    ));
}

#[test]
fn edge_topology_csr_matches_exact_manifold_boundary_winding_and_degenerate_counts() {
    let cube = unit_cube_mesh(10.0);
    let cube_topo = cube.edge_topology();
    assert_eq!(cube_topo.boundary_edges, 0);
    assert_eq!(cube_topo.non_manifold_edges, 0);
    assert_eq!(cube_topo.winding_mismatches, 0);
    assert_eq!(cube_topo.degenerate_faces, 0);

    // Single open triangle has 3 boundary edges.
    let single_tri = TriMesh::try_new(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(0.0, 10.0, 0.0),
        ],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let single_topo = single_tri.edge_topology();
    assert_eq!(single_topo.boundary_edges, 3);
    assert_eq!(single_topo.non_manifold_edges, 0);
    assert_eq!(single_topo.winding_mismatches, 0);
    assert_eq!(single_topo.degenerate_faces, 0);

    // Two triangles sharing an edge with opposite orientation -> manifold open quad (4 boundary edges).
    let quad_verts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(10.0, 0.0, 0.0),
        Vec3::new(10.0, 10.0, 0.0),
        Vec3::new(0.0, 10.0, 0.0),
    ];
    let quad_consistent = TriMesh::try_new(quad_verts.clone(), vec![[0, 1, 2], [0, 2, 3]]).unwrap();
    let qc_topo = quad_consistent.edge_topology();
    assert_eq!(qc_topo.boundary_edges, 4);
    assert_eq!(qc_topo.non_manifold_edges, 0);
    assert_eq!(qc_topo.winding_mismatches, 0);
    assert_eq!(qc_topo.degenerate_faces, 0);

    // Same winding on shared edge (0 -> 2 in both faces) -> 1 winding mismatch, 4 boundary edges.
    let quad_flipped = TriMesh::try_new(quad_verts.clone(), vec![[0, 1, 2], [0, 3, 2]]).unwrap();
    let qf_topo = quad_flipped.edge_topology();
    assert_eq!(qf_topo.boundary_edges, 4);
    assert_eq!(qf_topo.non_manifold_edges, 0);
    assert_eq!(qf_topo.winding_mismatches, 1);
    assert_eq!(qf_topo.degenerate_faces, 0);

    // Three triangles sharing edge (0, 1) -> 1 non-manifold edge.
    let fan_verts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(10.0, 0.0, 0.0),
        Vec3::new(0.0, 10.0, 0.0),
        Vec3::new(0.0, -10.0, 0.0),
        Vec3::new(0.0, 0.0, 10.0),
    ];
    let fan = TriMesh::try_new(fan_verts, vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]]).unwrap();
    let fan_topo = fan.edge_topology();
    assert_eq!(fan_topo.non_manifold_edges, 1);

    // Degenerate zero-area & repeated-vertex triangles.
    let degen = TriMesh::try_new(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(5.0, 0.0, 0.0),
            Vec3::new(10.0, 0.0, 0.0),
        ],
        vec![[0, 1, 2], [0, 0, 1]],
    )
    .unwrap();
    let degen_topo = degen.edge_topology();
    assert_eq!(degen_topo.degenerate_faces, 2);
}
