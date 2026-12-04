use nalgebra::{Point3, Vector3};
use op_core::{
    ConstantField, DeterministicRng, IntervalField, LinerSocketInterface, OpError, ScalarField,
    Vec3,
};
use op_lattice::emboss::{
    format_shim_thickness_label, is_supported_emboss_char, layout_vector_label,
    verify_embossed_shim, EmbossLabelConfig, EmbossedLabelField, DEFAULT_EMBOSS_RELIEF_MM,
    MIN_EMBOSS_CHAR_HEIGHT_MM, MIN_EMBOSS_STROKE_WIDTH_MM,
};
use op_lattice::mesher::{mesh_field, BatchIntervalField, MesherConfig};
use op_lattice::shims::{
    build_embossed_volume_shim_kit, build_volume_shim_kit, verify_shim_conformance,
    VolumeShimConfig, MIN_KEY_CLEARANCE_MM,
};
use op_rectify::{
    build_coupled_liner_socket_sdfs, extract_pressure_tolerant_patch, generate_transtibial_limb,
    PatchSelection,
};

fn assert_interval_sound<F: IntervalField>(
    field: &F,
    name: &str,
    bmin: Point3<f64>,
    bmax: Point3<f64>,
    num_boxes: usize,
    seed: u64,
) {
    let mut rng = DeterministicRng::new(seed);
    for box_idx in 0..num_boxes {
        let (min, max) = if box_idx % 4 == 0 {
            let p = Point3::new(
                rng.range_f64(bmin.x, bmax.x),
                rng.range_f64(bmin.y, bmax.y),
                rng.range_f64(bmin.z, bmax.z),
            );
            (p, p)
        } else {
            let x0 = rng.range_f64(bmin.x, bmax.x - 0.5);
            let y0 = rng.range_f64(bmin.y, bmax.y - 0.5);
            let z0 = rng.range_f64(bmin.z, bmax.z - 0.5);
            let span = if box_idx % 4 == 1 { 2.0 } else { 14.0 };
            (
                Point3::new(x0, y0, z0),
                Point3::new(
                    (x0 + rng.range_f64(0.2, span)).min(bmax.x),
                    (y0 + rng.range_f64(0.2, span)).min(bmax.y),
                    (z0 + rng.range_f64(0.2, span)).min(bmax.z),
                ),
            )
        };

        let (lo, hi) = field.eval_interval(min, max);
        assert!(
            lo.is_finite() && hi.is_finite() && lo <= hi,
            "{name}: invalid interval ({lo}, {hi}) at box {box_idx}"
        );
        for _ in 0..5 {
            let p = Point3::new(
                rng.range_f64(min.x, max.x),
                rng.range_f64(min.y, max.y),
                rng.range_f64(min.z, max.z),
            );
            let v = field.eval(p);
            assert!(
                v.is_finite() && v >= lo - 1e-9 && v <= hi + 1e-9,
                "{name}: sample {p:?} eval={v} outside [{lo}, {hi}] at box {box_idx}"
            );
        }
    }
}

#[test]
fn emboss_config_and_glyph_set_validation() {
    let mut cfg = EmbossLabelConfig::default();
    assert!(cfg.validate().is_ok());
    assert!(cfg.char_height_mm >= MIN_EMBOSS_CHAR_HEIGHT_MM);
    assert!(cfg.stroke_width_mm >= MIN_EMBOSS_STROKE_WIDTH_MM);
    assert!((cfg.relief_mm - DEFAULT_EMBOSS_RELIEF_MM).abs() < 1e-12);

    // Reject sub-7.0 mm character height.
    cfg.char_height_mm = 6.5;
    assert!(matches!(cfg.validate(), Err(OpError::InvalidParameter { .. })));
    cfg = EmbossLabelConfig::default();

    // Reject sub-0.9 mm stroke width.
    cfg.stroke_width_mm = 0.85;
    assert!(matches!(cfg.validate(), Err(OpError::InvalidParameter { .. })));
    cfg = EmbossLabelConfig::default();

    // Reject excessive or too-small relief.
    cfg.relief_mm = 0.20;
    assert!(matches!(cfg.validate(), Err(OpError::InvalidParameter { .. })));
    cfg.relief_mm = 0.90;
    assert!(matches!(cfg.validate(), Err(OpError::InvalidParameter { .. })));
    cfg = EmbossLabelConfig::default();

    // Reject non-finite config values.
    assert!(EmbossLabelConfig::new(f64::NAN, 1.0, 0.5).is_err());

    // Canonical thickness label formatting.
    assert_eq!(format_shim_thickness_label(1.0).unwrap(), "1mm");
    assert_eq!(format_shim_thickness_label(2.0).unwrap(), "2mm");
    assert_eq!(format_shim_thickness_label(3.0).unwrap(), "3mm");
    assert_eq!(format_shim_thickness_label(1.5).unwrap(), "1.5mm");
    assert!(format_shim_thickness_label(0.0).is_err());

    // Supported glyph coverage: 0-9, m, L, R, .
    for ch in "0123456789mLR. ".chars() {
        assert!(is_supported_emboss_char(ch), "missing glyph '{ch}'");
    }
    assert!(!is_supported_emboss_char('X'));

    for label in ["1mm", "2mm", "3mm", "0456789", "1.5mm L", "2.0mm R"] {
        let layout = layout_vector_label(label, &cfg).expect("valid label layout");
        assert!(!layout.segments_2d.is_empty());
        assert!(layout.min_inter_glyph_gap_mm >= 0.8);
    }

    // Reject empty/whitespace/unsupported text.
    assert!(matches!(
        layout_vector_label("", &cfg),
        Err(OpError::InvalidParameter { .. })
    ));
    assert!(matches!(
        layout_vector_label("   ", &cfg),
        Err(OpError::InvalidParameter { .. })
    ));
    assert!(matches!(
        layout_vector_label("1mm!", &cfg),
        Err(OpError::InvalidParameter { .. })
    ));

    // Reject non-finite planar origins or zero vectors.
    assert!(EmbossedLabelField::new_planar(
        Point3::new(f64::NAN, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        "1mm",
        cfg,
    )
    .is_err());
    assert!(EmbossedLabelField::new_planar(
        Point3::origin(),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        "1mm",
        cfg,
    )
    .is_err());
}

#[test]
fn embossed_label_interval_soundness_and_batch_equivalence() {
    let label_cfg = EmbossLabelConfig::default();
    let planar = EmbossedLabelField::new_planar(
        Point3::new(0.0, 0.0, 2.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        "0123456789mLR.",
        label_cfg,
    )
    .unwrap();
    let (pmin, pmax) = planar.bounds();
    assert_interval_sound(
        &planar,
        "EmbossedLabelField_planar",
        pmin - Vector3::repeat(6.0),
        pmax + Vector3::repeat(6.0),
        300,
        0xE120,
    );
    assert!(planar.try_eval(Point3::new(f64::NAN, 0.0, 0.0)).is_err());
    assert!(planar
        .try_eval_interval(Point3::new(1.0, 0.0, 0.0), Point3::new(0.0, 1.0, 1.0))
        .is_err());

    // Surface-mapped embossed kit on synthetic transtibial limb.
    let tt = generate_transtibial_limb(175.0, 54.0, 34.0, 35.0, false, true, 24, 32, 41).unwrap();
    let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 6.0, &LinerSocketInterface::default()).unwrap();

    // Small patch (< label footprint) must return Err(OpError::InvalidGeometry).
    let tiny_center = tt.mesh.vertices[tt.mesh.nearest_vertex(Vec3::new(0.0, -45.0, -75.0))];
    let tiny_patch = extract_pressure_tolerant_patch(
        &tt.mesh,
        &PatchSelection::LandmarkRegion {
            center_mm: tiny_center,
            radius_mm: 7.0,
            z_bounds: None,
        },
    )
    .unwrap();
    assert!(matches!(
        EmbossedLabelField::from_surface_and_patch(
            &coupled.liner_outer_sdf(),
            &tiny_patch.mask_sdf().unwrap(),
            &tiny_patch,
            &VolumeShimConfig::default(),
            "1mm",
            label_cfg,
        ),
        Err(OpError::InvalidGeometry(_))
    ));

    let patch = extract_pressure_tolerant_patch(
        &tt.mesh,
        &PatchSelection::LandmarkRegion {
            center_mm: Vec3::new(0.0, -45.0, -75.0),
            radius_mm: 24.0,
            z_bounds: Some([-100.0, -50.0]),
        },
    )
    .unwrap();
    let kit_a = build_embossed_volume_shim_kit(
        coupled.liner_outer_sdf(),
        &patch,
        VolumeShimConfig::default(),
        label_cfg,
    )
    .unwrap();
    let kit_b = build_embossed_volume_shim_kit(
        coupled.liner_outer_sdf(),
        &patch,
        VolumeShimConfig::default(),
        label_cfg,
    )
    .unwrap();

    assert_eq!(kit_a.shim_1mm().emboss().unwrap().text(), "1mm");
    assert_eq!(kit_a.shim_2mm().emboss().unwrap().text(), "2mm");
    assert_eq!(kit_a.shim_3mm().emboss().unwrap().text(), "3mm");
    assert_eq!(
        kit_a.shim_2mm().emboss().unwrap().capsules(),
        kit_b.shim_2mm().emboss().unwrap().capsules(),
        "embossed capsule projection must be deterministic"
    );

    let (bmin, bmax) = kit_a.shim_3mm().suggested_bounds().unwrap();
    for (idx, shim) in kit_a.shims.iter().enumerate() {
        assert_interval_sound(
            shim,
            &format!("EmbossedVolumeShimField_{}mm", idx + 1),
            bmin,
            bmax,
            300,
            0xE200 + idx as u64,
        );
        assert_interval_sound(
            shim.emboss().unwrap(),
            &format!("EmbossedLabelField_{}mm", idx + 1),
            bmin,
            bmax,
            200,
            0xE300 + idx as u64,
        );
    }

    // Verify BatchIntervalField matches scalar eval on both label and embossed shim.
    let mut rng = DeterministicRng::new(0xE400);
    let sample_pts: Vec<Point3<f64>> = (0..96)
        .map(|_| {
            Point3::new(
                rng.range_f64(bmin.x, bmax.x),
                rng.range_f64(bmin.y, bmax.y),
                rng.range_f64(bmin.z, bmax.z),
            )
        })
        .collect();
    let shim2 = kit_a.shim_2mm();
    let label2 = shim2.emboss().unwrap();
    let mut batch_shim = Vec::new();
    let mut batch_label = Vec::new();
    shim2.eval_batch_into(&sample_pts, &mut batch_shim).unwrap();
    label2.eval_batch_into(&sample_pts, &mut batch_label).unwrap();
    for (i, &p) in sample_pts.iter().enumerate() {
        assert!((batch_shim[i] - shim2.eval(p)).abs() < 1e-12);
        assert!((batch_label[i] - label2.eval(p)).abs() < 1e-12);
    }
}

#[test]
fn embossed_planar_slab_04mm_nozzle_readability_for_multi_glyph_labels() {
    #[derive(Clone, Copy)]
    struct SlabBox {
        half_x: f64,
        half_y: f64,
        thickness: f64,
    }
    impl ScalarField for SlabBox {
        fn eval(&self, p: Point3<f64>) -> f64 {
            let dx = p.x.abs() - self.half_x;
            let dy = p.y.abs() - self.half_y;
            let dz = (-p.z).max(p.z - self.thickness);
            let ox = dx.max(0.0);
            let oy = dy.max(0.0);
            let oz = dz.max(0.0);
            let out = (ox * ox + oy * oy + oz * oz).sqrt();
            let inside = dx.max(dy).max(dz).min(0.0);
            out + inside
        }
    }
    impl IntervalField for SlabBox {
        fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
            op_core::eval_lipschitz_interval(self, min, max, 1.0)
        }
    }

    struct EmbossedSlab {
        slab: SlabBox,
        label: EmbossedLabelField,
    }
    impl ScalarField for EmbossedSlab {
        fn eval(&self, p: Point3<f64>) -> f64 {
            let d_slab = self.slab.eval(p);
            let d_lbl = self.label.eval(p).max(-p.z);
            d_slab.min(d_lbl)
        }
    }
    impl IntervalField for EmbossedSlab {
        fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
            let (s_lo, s_hi) = self.slab.eval_interval(min, max);
            let (l_lo, l_hi) = self.label.eval_interval(min, max);
            (s_lo.min(l_lo.max(-max.z)), s_hi.min(l_hi.max(-min.z)))
        }
    }
    impl BatchIntervalField for EmbossedSlab {}

    let cfg = EmbossLabelConfig::default();
    let label = EmbossedLabelField::new_planar(
        Point3::new(0.0, 0.0, 2.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        "8R.L",
        cfg,
    )
    .unwrap();
    let slab = SlabBox {
        half_x: 15.0,
        half_y: 8.0,
        thickness: 2.0,
    };
    let field = EmbossedSlab { slab, label };
    let mesh = mesh_field(
        &field,
        Point3::new(-16.5, -9.5, -1.5),
        Point3::new(16.5, 9.5, 4.0),
        MesherConfig::with_voxel_size(0.30).unwrap(),
    )
    .unwrap();
    mesh.ensure_watertight_manifold().unwrap();
    assert_eq!(mesh.connected_components().len(), 1);
    assert!(mesh.signed_volume() > 0.0);

    // Check crest vertices reach 0.4..0.6 mm above z=2.0 mm slab top.
    let max_z = mesh
        .vertices
        .iter()
        .map(|v| v.z)
        .fold(f64::NEG_INFINITY, f64::max);
    let relief = max_z - 2.0;
    assert!(
        (0.4..=0.6).contains(&relief),
        "expected planar relief in [0.4, 0.6] mm, got {relief:.4} mm"
    );

    // Check open counters inside '8' and 'R' stay near z=2.0 mm (not bridged at 0.30 mm / 0.4 mm nozzle).
    let b8 = field.label.layout().glyph_bounds_2d[0];
    let upper_8_counter = [
        0.5 * (b8.1[0] + b8.2[0]),
        b8.1[1] + 0.75 * (b8.2[1] - b8.1[1]),
    ];
    let mut nearest_z = 2.0_f64;
    let mut best_d2 = f64::INFINITY;
    for v in &mesh.vertices {
        if v.z > 1.8 {
            let d2 = (v.x - upper_8_counter[0]).powi(2) + (v.y - upper_8_counter[1]).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                nearest_z = v.z;
            }
        }
    }
    assert!(
        (nearest_z - 2.0).abs() <= 0.12,
        "upper counter of '8' must remain open at base slab surface, got z={nearest_z:.4}"
    );
}

#[test]
fn embossed_1_2_3mm_shim_kit_meshes_watertight_with_positive_relief_and_04mm_readability() {
    let tt = generate_transtibial_limb(175.0, 54.0, 34.0, 35.0, false, true, 16, 24, 77).unwrap();
    let iface = LinerSocketInterface::default();
    let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 6.0, &iface).unwrap();

    let patch = extract_pressure_tolerant_patch(
        &tt.mesh,
        &PatchSelection::LandmarkRegion {
            center_mm: Vec3::new(0.0, -45.0, -75.0),
            radius_mm: 17.5,
            z_bounds: Some([-91.0, -59.0]),
        },
    )
    .unwrap();

    let label_cfg = EmbossLabelConfig::default();
    let plain_kit = build_volume_shim_kit(
        coupled.liner_outer_sdf(),
        &patch,
        VolumeShimConfig::default(),
    )
    .unwrap();
    let embossed_kit = build_embossed_volume_shim_kit(
        coupled.liner_outer_sdf(),
        &patch,
        VolumeShimConfig::default(),
        label_cfg,
    )
    .unwrap();

    let mesh_cfg = embossed_kit.shim_1mm().suggested_mesher_config().unwrap();
    assert!(mesh_cfg.voxel_size_mm <= 0.305);

    let (bmin_plain, bmax_plain) = plain_kit.shim_2mm().suggested_bounds().unwrap();
    let coarse_cfg = MesherConfig::with_voxel_size(0.45).unwrap();
    let plain_2mm_vol = mesh_field(plain_kit.shim_2mm(), bmin_plain, bmax_plain, coarse_cfg)
        .unwrap()
        .signed_volume();
    let embossed_2mm_coarse_vol =
        mesh_field(embossed_kit.shim_2mm(), bmin_plain, bmax_plain, coarse_cfg)
            .unwrap()
            .signed_volume();
    assert!(
        embossed_2mm_coarse_vol > plain_2mm_vol,
        "embossed 2mm shim volume ({embossed_2mm_coarse_vol:.2}) must exceed un-embossed 2mm volume ({plain_2mm_vol:.2})"
    );

    let expected_labels = ["1mm", "2mm", "3mm"];
    let mut embossed_vols = [0.0_f64; 3];

    for (idx, (shim, expected_label)) in embossed_kit
        .shims
        .iter()
        .zip(expected_labels.iter())
        .enumerate()
    {
        let (bmin, bmax) = shim.suggested_bounds().unwrap();
        let mesh = mesh_field(shim, bmin, bmax, mesh_cfg).expect("embossed shim mesh");

        let conf = verify_shim_conformance::<_, ConstantField>(
            &mesh,
            shim,
            None,
            0.10,
            MIN_KEY_CLEARANCE_MM,
        )
        .expect("liner conformance and keying clearance preserved with emboss");
        assert_eq!(conf.connected_components, 1);
        assert!(conf.max_liner_gap_error_mm <= 0.10);
        assert!(conf.max_outer_thickness_error_mm <= 0.10);

        let emboss_report = verify_embossed_shim(&mesh, shim, 0.4, [0.4, 0.6])
            .expect("embossed label relief and 0.4mm nozzle readability");
        assert_eq!(emboss_report.label, *expected_label);
        assert_eq!(emboss_report.connected_components, 1);
        assert!(emboss_report.max_relief_mm >= 0.4 && emboss_report.max_relief_mm <= 0.6);
        assert!(emboss_report.stroke_width_mm >= 0.8);
        assert!(emboss_report.min_inter_glyph_gap_mm >= 0.8);
        assert!(emboss_report.stroke_probes_checked >= 5);
        assert!(emboss_report.gap_probes_checked >= 2);
        assert!(emboss_report.min_stroke_probe_relief_mm >= 0.28);
        assert!(emboss_report.max_gap_probe_deviation_mm <= 0.16);

        embossed_vols[idx] = mesh.signed_volume();
        assert!(embossed_vols[idx] > 0.0);
    }

    assert!(
        embossed_vols[0] < embossed_vols[1] && embossed_vols[1] < embossed_vols[2],
        "expected monotonically increasing embossed shim kit volumes: {embossed_vols:?}"
    );
}
