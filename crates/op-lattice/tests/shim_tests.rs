use std::sync::Arc;

use nalgebra::{Point3, Vector3};
use op_core::{
    ConstantField, DeterministicRng, IntervalField, LinerSocketInterface, OpError, ScalarField,
    Vec3,
};
use op_lattice::heuristic_field::{ClinicalHeuristicField, ClinicalLandmarks};
use op_lattice::hygiene_skin::{HygieneSkinConfig, HygieneSkinLiner};
use op_lattice::mating::{MatedLinerField, MatingFeatureConfig};
use op_lattice::mesher::{
    mesh_field, BatchIntervalField, MesherConfig, MesherJob, MesherStep, OwnedBatchAdapter,
};
use op_lattice::shims::{
    build_volume_shim_kit, verify_shim_conformance, ShimDetentField, VolumeShimConfig,
    VolumeShimField, MIN_KEY_CLEARANCE_MM,
};
use op_rectify::{
    build_coupled_liner_socket_sdfs, compare_scans_longitudinal, extract_pressure_tolerant_patch,
    extract_pressure_tolerant_patches, generate_transtibial_limb, AtrophyDiffConfig, MeshSdf,
    PatchSelection, DEFAULT_FEATHER_BORDER_MM,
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
fn volume_shim_config_and_detent_validation_rejects_invalid_inputs() {
    let mut cfg = VolumeShimConfig::default();
    assert!(cfg.validate().is_ok());

    // Reject thickness below feather_edge_mm.
    cfg.thickness_mm = 0.4;
    assert!(matches!(cfg.validate(), Err(OpError::InvalidParameter { .. })));
    cfg = VolumeShimConfig::default();

    // Reject sub-0.4 mm feather edge.
    cfg.feather_edge_mm = 0.25;
    assert!(matches!(cfg.validate(), Err(OpError::InvalidParameter { .. })));
    cfg = VolumeShimConfig::default();

    // Reject sub-0.25 mm FFF key clearance.
    cfg.key_clearance_mm = 0.20;
    assert!(matches!(cfg.validate(), Err(OpError::InvalidParameter { .. })));
    cfg = VolumeShimConfig::default();

    // Reject excessive nub height that shrinks 45-deg tip below 0.8 mm.
    cfg.key_nub_height_mm = 2.3;
    assert!(matches!(cfg.validate(), Err(OpError::InvalidParameter { .. })));
    cfg = VolumeShimConfig::default();

    // Reject zero nub count and NaN thickness.
    cfg.key_nub_count = 0;
    assert!(matches!(cfg.validate(), Err(OpError::InvalidParameter { .. })));
    assert!(matches!(
        VolumeShimConfig::with_thickness(f64::NAN),
        Err(OpError::InvalidParameter { .. })
    ));

    // Reject tiny patch unable to fit 2 non-overlapping nubs, and reject detents deeper than liner.
    let tt = generate_transtibial_limb(160.0, 52.0, 34.0, 35.0, false, true, 32, 44, 11).unwrap();
    let iface = LinerSocketInterface::default();
    let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 6.0, &iface).unwrap();

    let tiny_center = tt.mesh.vertices[tt.mesh.nearest_vertex(Vec3::new(0.0, -45.0, -70.0))];
    let tiny_patch = extract_pressure_tolerant_patch(
        &tt.mesh,
        &PatchSelection::LandmarkRegion {
            center_mm: tiny_center,
            radius_mm: 9.0,
            z_bounds: None,
        },
    )
    .unwrap();
    assert!(matches!(
        ShimDetentField::from_patch(&coupled.liner_outer_sdf(), &tiny_patch, &VolumeShimConfig::default()),
        Err(OpError::InvalidGeometry(_))
    ));

    let good_patch = extract_pressure_tolerant_patch(
        &tt.mesh,
        &PatchSelection::LandmarkRegion {
            center_mm: Vec3::new(0.0, -45.0, -75.0),
            radius_mm: 32.0,
            z_bounds: None,
        },
    )
    .unwrap();
    let detents = ShimDetentField::from_patch(
        &coupled.liner_outer_sdf(),
        &good_patch,
        &VolumeShimConfig::default(),
    )
    .unwrap();

    // Non-finite query errors cleanly.
    assert!(detents.try_eval(Point3::new(f64::NAN, 0.0, 0.0)).is_err());

    // Reject attaching 1.5 mm deep detent pocket into a 1.6 mm thin liner (< 0.4 mm remaining wall).
    let distal_apex = tt.landmark_coords["distal_end"].to_point3();
    let thin_skin = HygieneSkinConfig {
        mode: op_lattice::HygieneSkinMode::OpenChannel,
        liner_thickness_mm: 1.6,
        inner_skin_mm: 0.6,
        outer_skin_mm: 0.0,
        skin_fillet_mm: 0.5,
        z_bounds_mm: Some((distal_apex.z - 5.0, 10.0)),
        drainage_ports: vec![],
        flush_flute_count: 0,
        flush_flute_radius_mm: 1.0,
        flush_axis_xy: [distal_apex.x, distal_apex.y],
    };
    let thin_hygiene = HygieneSkinLiner::new(
        Arc::clone(&coupled.limb_sdf),
        ConstantField::new(-1.0).unwrap(),
        thin_skin,
    )
    .unwrap();
    let thin_mating =
        MatingFeatureConfig::for_limb_bounds(iface, 1.6, distal_apex, 10.0).unwrap();
    let thin_liner = MatedLinerField::new(thin_hygiene, thin_mating).unwrap();
    assert!(matches!(
        thin_liner.with_shim_detent(detents),
        Err(OpError::InvalidParameter { .. })
    ));
}

#[test]
fn smoothstep5_feathering_45deg_nub_geometry_and_interval_soundness() {
    let tt = generate_transtibial_limb(175.0, 54.0, 34.0, 35.0, false, true, 36, 48, 29).unwrap();
    let iface = LinerSocketInterface::default();
    let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 6.0, &iface).unwrap();

    let patch = extract_pressure_tolerant_patch(
        &tt.mesh,
        &PatchSelection::LandmarkRegion {
            center_mm: Vec3::new(0.0, -45.0, -75.0),
            radius_mm: 34.0,
            z_bounds: Some([-115.0, -35.0]),
        },
    )
    .unwrap();
    assert_eq!(patch.feather_border_mm, DEFAULT_FEATHER_BORDER_MM);

    let kit_a = build_volume_shim_kit(
        coupled.liner_outer_sdf(),
        &patch,
        VolumeShimConfig::default(),
    )
    .unwrap();
    let kit_b = build_volume_shim_kit(
        coupled.liner_outer_sdf(),
        &patch,
        VolumeShimConfig::default(),
    )
    .unwrap();
    assert_eq!(kit_a.detents, kit_b.detents, "nub placement must be deterministic");
    assert_eq!(kit_a.detents.nubs().len(), 2);

    // Check 45-degree bevel geometry and +0.30 mm female clearance on every nub.
    for nub in kit_a.detents.nubs() {
        let n = Vector3::new(nub.outward_normal.x, nub.outward_normal.y, nub.outward_normal.z);
        // Any orthogonal radial unit vector.
        let ortho_seed = if n.z.abs() < 0.9 {
            Vector3::z()
        } else {
            Vector3::x()
        };
        let radial = n.cross(&ortho_seed).normalize();

        // Anchor center sits directly on liner_outer_sdf == 0.
        assert!(coupled.liner_outer_sdf().eval(nub.center_mm).abs() < 1e-5);
        // Base rim at h = 0, r = 2.5 mm has eval_male == 0.
        let base_rim = nub.center_mm + radial * (0.5 * nub.diameter_mm);
        assert!(nub.eval_male(base_rim).abs() < 1e-10);
        // Half-height bevel wall at h = -0.6 mm, r = 2.5 - 0.6 = 1.9 mm has eval_male == 0.
        let mid_bevel = nub.center_mm - n * 0.6 + radial * (0.5 * nub.diameter_mm - 0.6);
        assert!(nub.eval_male(mid_bevel).abs() < 1e-10);
        // Flat tip at h = -1.2 mm, r = 1.3 mm has eval_male == 0 and female pocket == -0.30 mm.
        let tip = nub.tip_center_mm();
        assert!(nub.eval_male(tip).abs() < 1e-10);
        assert!(
            (kit_a.detents.eval(tip) + 0.30).abs() < 1e-10,
            "female pocket at male tip must be -0.30 mm"
        );
    }

    // Check smoothstep5 thickness profile from boundary inward.
    let shim_3 = kit_a.shim_3mm();
    assert!((shim_3.local_thickness_from_mask_dist(0.0) - 0.6).abs() < 1e-12);
    assert!((shim_3.local_thickness_from_mask_dist(-5.0) - 1.8).abs() < 1e-12);
    assert!((shim_3.local_thickness_from_mask_dist(-10.0) - 3.0).abs() < 1e-12);
    assert!((shim_3.local_thickness_from_mask_dist(-18.0) - 3.0).abs() < 1e-12);

    // Check center surface point attains full nominal thickness and boundary point tapers to 0.6 mm.
    let center_on_outer = kit_a.detents.nubs()[0].center_mm;
    let t_near_center = shim_3.local_thickness_at(center_on_outer);
    assert!(
        t_near_center > 1.2 && t_near_center <= 3.0 + 1e-12,
        "unexpected local thickness near interior nub: {t_near_center}"
    );
    let boundary_pt = patch.boundary_loop_mm[0].to_point3();
    assert!((shim_3.local_thickness_at(boundary_pt) - 0.6).abs() < 1e-4);

    // Conservative IntervalField soundness across detents, shims (1/2/3 mm), and mated liner.
    let (bmin, bmax) = shim_3.suggested_bounds().unwrap();
    assert_interval_sound(&kit_a.detents, "ShimDetentField", bmin, bmax, 250, 0x1101);
    for (idx, shim) in kit_a.shims.iter().enumerate() {
        assert_interval_sound(
            shim,
            &format!("VolumeShimField_{}mm", idx + 1),
            bmin,
            bmax,
            250,
            0x1110 + idx as u64,
        );
        assert!(shim.try_eval(Point3::new(f64::NAN, 0.0, 0.0)).is_err());
        assert!(shim
            .try_eval_interval(Point3::new(10.0, 0.0, 0.0), Point3::new(0.0, 1.0, 1.0))
            .is_err());
    }

    let distal_apex = tt.landmark_coords["distal_end"].to_point3();
    let skin_cfg = HygieneSkinConfig::membrane_with_distal_ports(distal_apex, 6.0)
        .unwrap()
        .with_z_bounds(distal_apex.z - 12.0, 15.0)
        .unwrap();
    let landmarks = ClinicalLandmarks::from_map(&tt.landmark_coords).unwrap();
    let heuristic = ClinicalHeuristicField::from_landmarks(landmarks).unwrap();
    let lattice = heuristic.build_blended_lattice().unwrap();
    let hygiene_liner =
        HygieneSkinLiner::new(Arc::clone(&coupled.limb_sdf), lattice, skin_cfg).unwrap();
    let mating_cfg = MatingFeatureConfig::for_limb_bounds(iface, 6.0, distal_apex, 15.0).unwrap();
    let mated_liner = MatedLinerField::new(hygiene_liner, mating_cfg)
        .unwrap()
        .with_shim_detent(kit_a.detents.clone())
        .unwrap();
    assert_interval_sound(
        &mated_liner,
        "MatedLinerWithDetents",
        bmin,
        bmax,
        200,
        0x1120,
    );

    // Verify BatchIntervalField eval_batch_into matches scalar eval on MatedLinerField and VolumeShimField.
    let mut rng = DeterministicRng::new(0x1130);
    let sample_pts: Vec<Point3<f64>> = (0..64)
        .map(|_| {
            Point3::new(
                rng.range_f64(bmin.x, bmax.x),
                rng.range_f64(bmin.y, bmax.y),
                rng.range_f64(bmin.z, bmax.z),
            )
        })
        .collect();
    let mut batch_shim = Vec::new();
    shim_3.eval_batch_into(&sample_pts, &mut batch_shim).unwrap();
    let mut batch_liner = Vec::new();
    mated_liner.eval_batch_into(&sample_pts, &mut batch_liner).unwrap();
    for (i, &p) in sample_pts.iter().enumerate() {
        assert!((batch_shim[i] - shim_3.eval(p)).abs() < 1e-12);
        assert!((batch_liner[i] - mated_liner.eval(p)).abs() < 1e-12);
    }
}

#[test]
fn meshed_1_2_3mm_shim_kit_conforms_within_0_1mm_and_mates_with_liner_detents() {
    let tt = generate_transtibial_limb(175.0, 54.0, 34.0, 35.0, false, true, 16, 24, 77).unwrap();
    let iface = LinerSocketInterface::default();
    let liner_thickness = 6.0;
    let proximal_trim_z = 15.0;
    let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, liner_thickness, &iface).unwrap();

    let patch = extract_pressure_tolerant_patch(
        &tt.mesh,
        &PatchSelection::LandmarkRegion {
            center_mm: Vec3::new(0.0, -45.0, -75.0),
            radius_mm: 17.5,
            z_bounds: Some([-91.0, -59.0]),
        },
    )
    .unwrap();

    let kit = build_volume_shim_kit(
        coupled.liner_outer_sdf(),
        &patch,
        VolumeShimConfig::default(),
    )
    .unwrap();

    let distal_apex = tt.landmark_coords["distal_end"].to_point3();
    let skin_cfg = HygieneSkinConfig::membrane_with_distal_ports(distal_apex, liner_thickness)
        .unwrap()
        .with_z_bounds(distal_apex.z - 12.0, proximal_trim_z)
        .unwrap();
    let landmarks = ClinicalLandmarks::from_map(&tt.landmark_coords).unwrap();
    let heuristic = ClinicalHeuristicField::from_landmarks(landmarks).unwrap();
    let lattice = heuristic.build_blended_lattice().unwrap();
    let hygiene_liner =
        HygieneSkinLiner::new(Arc::clone(&coupled.limb_sdf), lattice, skin_cfg).unwrap();
    let mating_cfg =
        MatingFeatureConfig::for_limb_bounds(iface, liner_thickness, distal_apex, proximal_trim_z)
            .unwrap();
    let mated_liner = MatedLinerField::new(hygiene_liner, mating_cfg)
        .unwrap()
        .with_shim_detent(kit.detents.clone())
        .unwrap();
    assert_eq!(mated_liner.shim_detents().len(), 1);

    // Mesh all three 1.0 / 2.0 / 3.0 mm shims using suggested_mesher_config (~0.30 mm, diagonal < 0.6 mm feather edge).
    let mesh_cfg = kit.shim_1mm().suggested_mesher_config().unwrap();
    let mut volumes = [0.0_f64; 3];
    let mut meshed_2mm = None;

    for (idx, shim) in kit.shims.iter().enumerate() {
        let (bmin, bmax) = shim.suggested_bounds().unwrap();
        let mesh = mesh_field(shim, bmin, bmax, mesh_cfg).expect("shim mesh");
        let report = verify_shim_conformance(
            &mesh,
            shim,
            Some(&mated_liner),
            0.10,
            MIN_KEY_CLEARANCE_MM,
        )
        .expect("shim conformance and nub clearance");

        assert_eq!(report.connected_components, 1);
        assert!(report.max_liner_gap_error_mm <= 0.10);
        assert!(report.max_outer_thickness_error_mm <= 0.10);
        assert!(report.min_detent_clearance_mm >= MIN_KEY_CLEARANCE_MM);
        assert!(report.min_liner_nub_clearance_mm >= MIN_KEY_CLEARANCE_MM);
        volumes[idx] = mesh.signed_volume();
        assert!(volumes[idx] > 0.0);

        if idx == 1 {
            meshed_2mm = Some(mesh);
        }
    }

    assert!(
        volumes[0] < volumes[1] && volumes[1] < volumes[2],
        "expected monotonically increasing kit volumes: {volumes:?}"
    );

    // Direct TriMesh-to-TriMesh mating check between meshed 2 mm shim nubs and cropped meshed liner pocket.
    let shim_2mm_mesh = meshed_2mm.unwrap();
    let (limb_min, limb_max) = coupled.limb_sdf.bounds();
    let nub_z_min = kit
        .detents
        .nubs()
        .iter()
        .map(|n| n.center_mm.z)
        .fold(f64::INFINITY, f64::min);
    let nub_z_max = kit
        .detents
        .nubs()
        .iter()
        .map(|n| n.center_mm.z)
        .fold(f64::NEG_INFINITY, f64::max);
    let crop_z0 = nub_z_min - 7.0;
    let crop_z1 = nub_z_max + 7.0;
    let crop_min = Point3::new(limb_min.x - 10.0, limb_min.y - 10.0, crop_z0 - 1.5);
    let crop_max = Point3::new(limb_max.x + 10.0, limb_max.y + 10.0, crop_z1 + 1.5);
    // Keep solid membrane/liner in cropped Z-slab (full XY limb girth) using exact MeshSdf.
    let solid_cfg = HygieneSkinConfig {
        z_bounds_mm: Some((crop_z0, crop_z1)),
        ..mated_liner.hygiene_liner().config().clone()
    };
    let solid_liner = MatedLinerField::new(
        HygieneSkinLiner::new(
            Arc::clone(&coupled.limb_sdf),
            OwnedBatchAdapter(ConstantField::new(-1.0).unwrap()),
            solid_cfg,
        )
        .unwrap(),
        mated_liner.mating_config().clone(),
    )
    .unwrap()
    .with_shim_detent(kit.detents.clone())
    .unwrap();

    let liner_patch_mesh =
        mesh_field(&solid_liner, crop_min, crop_max, MesherConfig::with_voxel_size(0.45).unwrap())
            .unwrap();
    liner_patch_mesh.ensure_watertight_manifold().unwrap();
    let liner_patch_sdf = MeshSdf::try_new(&liner_patch_mesh).unwrap();

    let mut min_mesh_to_mesh_nub_clear = f64::INFINITY;
    let mut nub_verts = 0usize;
    for v in &shim_2mm_mesh.vertices {
        let p = v.to_point3();
        if kit.detents.eval_male_nubs(p) <= 0.04 && coupled.liner_outer_sdf().eval(p) < -0.35 {
            nub_verts += 1;
            let d = liner_patch_sdf.eval(p);
            min_mesh_to_mesh_nub_clear = min_mesh_to_mesh_nub_clear.min(d);
            assert!(
                d >= MIN_KEY_CLEARANCE_MM - 0.04,
                "TriMesh-to-TriMesh nub clearance violation at {p:?}: {d:.4} mm"
            );
        }
    }
    assert!(nub_verts > 0);
    assert!(min_mesh_to_mesh_nub_clear >= MIN_KEY_CLEARANCE_MM - 0.04);
}

#[test]
fn atrophy_diff_patch_generates_watertight_shim_and_supports_resumable_job() {
    let baseline =
        generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 16, 24, 55).unwrap();
    let mut followup_mesh = baseline.mesh.clone();
    // Apply localized posterior gastrocnemius atrophy (-3.0 mm) to produce a clean compensating patch.
    for v in &mut followup_mesh.vertices {
        if v.y < -25.0 && (-100.0..=-60.0).contains(&v.z) {
            let r = v.x.hypot(v.y);
            if r > 1.0 {
                let w_y = ((-v.y - 25.0) / 22.0).clamp(0.0, 1.0);
                let w_z = (1.0 - ((v.z + 80.0).abs() / 20.0)).clamp(0.0, 1.0);
                let shrink = 3.0 * w_y * w_z;
                v.x -= shrink * (v.x / r);
                v.y -= shrink * (v.y / r);
            }
        }
    }
    let diff = compare_scans_longitudinal(
        &baseline.mesh,
        &followup_mesh,
        &AtrophyDiffConfig::default(),
    )
    .unwrap();
    let patches = extract_pressure_tolerant_patches(
        &followup_mesh,
        &PatchSelection::from_atrophy_diff(&diff, -1.5),
        DEFAULT_FEATHER_BORDER_MM,
    )
    .unwrap();
    assert!(!patches.is_empty());

    let coupled = build_coupled_liner_socket_sdfs(
        &followup_mesh,
        6.0,
        &LinerSocketInterface::default(),
    )
    .unwrap();
    let shim = VolumeShimField::new(
        coupled.liner_outer_sdf(),
        &patches[0],
        VolumeShimConfig::with_thickness(2.0).unwrap(),
    )
    .unwrap();

    let (bmin, bmax) = shim.suggested_bounds().unwrap();
    // Verify parallel mesh conforms within <= 0.1 mm.
    let mesh = mesh_field(&shim, bmin, bmax, shim.suggested_mesher_config().unwrap()).unwrap();
    let report = verify_shim_conformance::<_, ConstantField>(&mesh, &shim, None, 0.10, 0.25)
        .expect("atrophy-driven shim must conform within 0.1 mm");
    assert_eq!(report.connected_components, 1);
    assert!(report.max_liner_gap_error_mm <= 0.10);

    // Also verify resumable MesherJob::step_budget completes cleanly.
    let mut job =
        MesherJob::new(shim, bmin, bmax, MesherConfig::with_voxel_size(0.9).unwrap()).unwrap();
    let mut steps = 0usize;
    let job_mesh = loop {
        steps += 1;
        match job.step_budget(64).unwrap() {
            MesherStep::InProgress(_) => {}
            MesherStep::Done(m) => break m,
        }
    };
    assert!(steps > 1);
    job_mesh.ensure_watertight_manifold().unwrap();
}
