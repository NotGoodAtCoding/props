use nalgebra::Point3;
use op_core::{
    ConstantField, DeterministicRng, IntervalField, LinerSocketInterface, OpError, ScalarField,
};
use op_lattice::comfort_brim::{
    build_comfort_brim_lattice, ComfortBrimDensityField, ComfortBrimEnvelope,
    ComfortBrimTopologyWeights, MAX_BRIM_FLARE_ANGLE_DEG,
};
use op_lattice::heuristic_field::{ClinicalHeuristicField, ClinicalLandmarks};
use op_lattice::hygiene_skin::{HygieneSkinConfig, HygieneSkinLiner};
use op_lattice::mating::{
    verify_liner_socket_clearance, MatedEnvelope, MatedLinerField, MatingFeatureConfig,
};
use op_lattice::mesher::{mesh_field, BatchIntervalField, MesherConfig};
use op_lattice::unit_cells::TopologyKind;
use op_lattice::weights::{ConstantWeights, TopologyWeightField};
use op_lattice::BlendLatticeSpec;
use op_mfg::dfm::{validate_fff_part, FffDfmConfig};
use op_rectify::{
    build_coupled_liner_socket_sdfs, default_recipe_for_device, generate_transfemoral_limb,
    generate_transtibial_limb, BrimDistanceField, BrimTargetTopology, ComfortBrimSpec,
    FlexionSectorTag, TrimlineCurve,
};

fn assert_interval_sound<F: IntervalField>(
    field: &F,
    name: &str,
    cx: f64,
    cy: f64,
    z_mid: f64,
    num_boxes: usize,
    seed: u64,
) {
    let mut rng = DeterministicRng::new(seed);
    for box_idx in 0..num_boxes {
        let (min, max) = match box_idx % 4 {
            0 => {
                let hx = rng.range_f64(0.5, 22.0);
                let hy = rng.range_f64(0.5, 22.0);
                let cz = z_mid + rng.range_f64(-35.0, 20.0);
                let hz = rng.range_f64(0.5, 16.0);
                (
                    Point3::new(cx - hx, cy - hy, cz - hz),
                    Point3::new(cx + hx * 0.8 + 0.1, cy + hy * 0.9 + 0.1, cz + hz),
                )
            }
            1 => {
                let x0 = cx - rng.range_f64(18.0, 58.0);
                let hx = rng.range_f64(1.0, 14.0);
                let hy = rng.range_f64(1.0, 14.0);
                let cz = z_mid + rng.range_f64(-35.0, 20.0);
                let hz = rng.range_f64(0.5, 14.0);
                (
                    Point3::new(x0 - hx, cy - hy, cz - hz),
                    Point3::new(x0 + hx, cy + hy * 1.1 + 0.1, cz + hz),
                )
            }
            2 => {
                let p = Point3::new(
                    cx + rng.range_f64(-60.0, 60.0),
                    cy + rng.range_f64(-60.0, 60.0),
                    z_mid + rng.range_f64(-40.0, 20.0),
                );
                (p, p)
            }
            _ => {
                let x0 = cx + rng.range_f64(-62.0, 50.0);
                let y0 = cy + rng.range_f64(-62.0, 50.0);
                let z0 = z_mid + rng.range_f64(-40.0, 16.0);
                (
                    Point3::new(x0, y0, z0),
                    Point3::new(
                        x0 + rng.range_f64(0.5, 14.0),
                        y0 + rng.range_f64(0.5, 14.0),
                        z0 + rng.range_f64(0.5, 14.0),
                    ),
                )
            }
        };

        let (lo, hi) = field.eval_interval(min, max);
        assert!(
            lo.is_finite() && hi.is_finite() && lo <= hi,
            "{name} invalid interval ({lo}, {hi}) on box {box_idx}"
        );
        for _ in 0..4 {
            let p = Point3::new(
                rng.range_f64(min.x, max.x),
                rng.range_f64(min.y, max.y),
                rng.range_f64(min.z, max.z),
            );
            let val = field.eval(p);
            assert!(
                val.is_finite() && val >= lo - 1e-8 && val <= hi + 1e-8,
                "{name} sample {p:?} eval={val} outside [{lo}, {hi}] on box {box_idx}"
            );
        }
    }
}

#[test]
fn comfort_brim_density_gradient_matches_analytical_c2_smoothstep5_bound() {
    let curve = TrimlineCurve::from_quadrants((0.0, 0.0), 30.0, 0.0, 22.0, 22.0).unwrap();
    let spec = ComfortBrimSpec::new(
        25.0,
        0.18,
        2.2,
        BrimTargetTopology::ReEntrantAuxetic,
        vec![FlexionSectorTag::PosteriorPopliteal],
        0.35,
    )
    .unwrap();
    let brim = BrimDistanceField::new(curve, spec).unwrap();

    let base_rho = 0.48;
    let density = ComfortBrimDensityField::new(ConstantField::new(base_rho).unwrap(), brim.clone())
        .unwrap();
    let analytical_max_grad = density.max_smoothstep_axial_gradient_bound(base_rho);

    // Sample across every quadrant at 0.25 mm axial spacing.
    let step_z = 0.25;
    let mut max_observed_grad = 0.0_f64;
    let mut max_second_diff_jump = 0.0_f64;
    for (x, y) in [(50.0, 0.0), (0.0, 50.0), (-50.0, 0.0), (0.0, -50.0)] {
        let z_trim = brim.trimline().eval_xy(x, y);
        let z_start = z_trim - brim.spec().transition_band_mm - 5.0;
        let z_end = z_trim + 5.0;

        let rho_below = density.try_eval(Point3::new(x, y, z_start)).unwrap();
        let rho_top = density.try_eval(Point3::new(x, y, z_end)).unwrap();
        let rho_mid = density
            .try_eval(Point3::new(x, y, z_trim - 0.5 * brim.spec().transition_band_mm))
            .unwrap();
        assert!((rho_below - base_rho).abs() < 1e-12);
        assert!((rho_top - 0.18).abs() < 1e-12);
        assert!((rho_mid - 0.5 * (base_rho + 0.18)).abs() < 1e-12);

        let mut vals = Vec::new();
        let mut z = z_start;
        while z <= z_end + 1e-9 {
            vals.push(density.eval(Point3::new(x, y, z)));
            z += step_z;
        }
        for w in vals.windows(2) {
            let dz_grad = ((w[1] - w[0]) / step_z).abs();
            max_observed_grad = max_observed_grad.max(dz_grad);
            assert!(
                dz_grad <= analytical_max_grad + 1e-6,
                "axial gradient {dz_grad:.6} exceeded analytical smoothstep5 bound {analytical_max_grad:.6}"
            );
        }
        // C^2 smoothstep5 has bounded continuous derivative: adjacent slopes vary smoothly.
        for w in vals.windows(3) {
            let d1_a = (w[1] - w[0]) / step_z;
            let d1_b = (w[2] - w[1]) / step_z;
            max_second_diff_jump = max_second_diff_jump.max((d1_b - d1_a).abs());
        }
    }

    assert!(
        max_observed_grad > 0.85 * analytical_max_grad,
        "expected peak gradient near analytical bound {analytical_max_grad:.5}, got {max_observed_grad:.5}"
    );
    // Max d^2/dz^2 of smoothstep5 is 5.7735 * delta / band^2; step jump over 0.25 mm must stay small.
    let max_d2_bound = 5.8 * (base_rho - 0.18) / (25.0 * 25.0) * step_z;
    assert!(
        max_second_diff_jump <= max_d2_bound + 1e-4,
        "slope jump {max_second_diff_jump:.6} indicates non-C2 discontinuity (bound {max_d2_bound:.6})"
    );

    // Base density already softer than min_density (e.g. 0.16 < 0.18) must not be stiffened.
    let soft_density =
        ComfortBrimDensityField::new(ConstantField::new(0.16).unwrap(), brim).unwrap();
    assert!((soft_density.eval(Point3::new(0.0, 50.0, 30.0)) - 0.16).abs() < 1e-12);
}

#[test]
fn comfort_brim_topology_weights_shift_and_flexion_sector_boost() {
    let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 32, 48, 42)
        .expect("synthetic TT limb");
    let recipe = default_recipe_for_device("tt", &tt.landmark_coords);
    let tt_brim = BrimDistanceField::from_recipe_and_mesh(&recipe, &tt.mesh, None).unwrap();
    let [cx, cy] = tt_brim.trimline().center_xy();

    let landmarks = ClinicalLandmarks::from_map(&tt.landmark_coords).unwrap();
    let heuristic = ClinicalHeuristicField::from_landmarks(landmarks).unwrap();

    // 1. ReEntrantAuxetic comfort brim target on TT (posterior popliteal boosted).
    let weights_aux =
        ComfortBrimTopologyWeights::new(heuristic.weights_field().clone(), tt_brim.clone())
            .unwrap();
    let r = 48.0;
    let p_post_top = Point3::new(cx, cy - r, tt_brim.trimline().eval_xy(cx, cy - r));
    let w_post_top = weights_aux.try_eval_weights(p_post_top).unwrap();
    assert!((w_post_top[0]).abs() < 1e-12);
    assert!((w_post_top[1]).abs() < 1e-12);
    assert!((w_post_top[2] - 1.0).abs() < 1e-12);

    // Mid-band comparison: posterior popliteal (-Y) gets stronger Auxetic shift than anterior (+Y).
    let half_band = 0.5 * tt_brim.spec().transition_band_mm;
    let p_post_mid = Point3::new(
        cx,
        cy - r,
        tt_brim.trimline().eval_xy(cx, cy - r) - half_band,
    );
    let p_ant_mid = Point3::new(
        cx,
        cy + r,
        tt_brim.trimline().eval_xy(cx, cy + r) - half_band,
    );
    let base_post = ConstantWeights::pure(TopologyKind::OffsetDiamond);
    let weights_const = ComfortBrimTopologyWeights::new(base_post, tt_brim.clone()).unwrap();
    let w_post_mid = weights_const.eval_weights(p_post_mid);
    let w_ant_mid = weights_const.eval_weights(p_ant_mid);
    assert!(
        w_post_mid[2] > w_ant_mid[2] + 0.15,
        "posterior popliteal sector should shift further to Auxetic ({:.3}) than anterior ({:.3})",
        w_post_mid[2],
        w_ant_mid[2]
    );

    // Below transition band: identical to base weights.
    let p_below = Point3::new(cx + r, cy, tt_brim.trimline().eval_xy(cx + r, cy) - 40.0);
    let w_below = weights_aux.eval_weights(p_below);
    let w_base = heuristic.eval_weights(p_below);
    for i in 0..3 {
        assert!((w_below[i] - w_base[i]).abs() < 1e-12);
    }

    // 2. Gyroid comfort brim target on TF (anterior-medial groin boosted).
    let tf = generate_transfemoral_limb(240.0, 58.0, 42.0, false, 32, 48, 77).unwrap();
    let mut tf_spec = ComfortBrimSpec::transfemoral();
    tf_spec.target_topology = BrimTargetTopology::Gyroid;
    let tf_recipe = default_recipe_for_device("tf", &tf.landmark_coords);
    let tf_brim =
        BrimDistanceField::from_recipe_and_mesh(&tf_recipe, &tf.mesh, Some(tf_spec)).unwrap();
    let [tf_cx, tf_cy] = tf_brim.trimline().center_xy();
    let tf_weights =
        ComfortBrimTopologyWeights::new(ConstantWeights::pure(TopologyKind::OffsetDiamond), tf_brim.clone())
            .unwrap();

    let z_groin = tf_brim.trimline().eval_xy(tf_cx - 38.0, tf_cy + 38.0);
    let w_groin_top = tf_weights
        .try_eval_weights(Point3::new(tf_cx - 38.0, tf_cy + 38.0, z_groin))
        .unwrap();
    assert!((w_groin_top[0] - 1.0).abs() < 1e-12);

    let w_groin_mid = tf_weights.eval_weights(Point3::new(
        tf_cx - 38.0,
        tf_cy + 38.0,
        z_groin - 0.5 * tf_brim.spec().transition_band_mm,
    ));
    let z_lat = tf_brim.trimline().eval_xy(tf_cx + 54.0, tf_cy);
    let w_lat_mid = tf_weights.eval_weights(Point3::new(
        tf_cx + 54.0,
        tf_cy,
        z_lat - 0.5 * tf_brim.spec().transition_band_mm,
    ));
    assert!(w_groin_mid[0] > w_lat_mid[0] + 0.15);
}

#[test]
fn comfort_brim_fields_pass_1000_box_interval_soundness_tests() {
    let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 32, 48, 17).unwrap();
    let iface = LinerSocketInterface::default();
    let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 6.0, &iface).unwrap();
    let limb_grid = coupled.sample_limb_grid(14.0, 3.0).unwrap();
    let distal_apex = tt.landmark_coords["distal_end"].to_point3();

    let recipe = default_recipe_for_device("tt", &tt.landmark_coords);
    let mut brim_spec = ComfortBrimSpec::transtibial();
    brim_spec.flare_mm = 2.6;
    brim_spec.transition_band_mm = 24.0;
    let brim =
        BrimDistanceField::from_recipe_and_mesh(&recipe, &tt.mesh, Some(brim_spec)).unwrap();
    let [cx, cy] = brim.trimline().center_xy();

    let landmarks = ClinicalLandmarks::from_map(&tt.landmark_coords).unwrap();
    let heuristic = ClinicalHeuristicField::from_landmarks(landmarks).unwrap();

    let density =
        ComfortBrimDensityField::new(heuristic.density_field().clone(), brim.clone()).unwrap();
    assert_interval_sound(&density, "ComfortBrimDensityField", cx, cy, 10.0, 1000, 0x2001);

    let weights =
        ComfortBrimTopologyWeights::new(heuristic.weights_field().clone(), brim.clone()).unwrap();
    let mut rng = DeterministicRng::new(0x2002);
    for box_idx in 0..1000 {
        let min = Point3::new(
            cx + rng.range_f64(-60.0, 40.0),
            cy + rng.range_f64(-60.0, 40.0),
            rng.range_f64(-30.0, 25.0),
        );
        let max = Point3::new(
            min.x + rng.range_f64(0.5, 18.0),
            min.y + rng.range_f64(0.5, 18.0),
            min.z + rng.range_f64(0.5, 16.0),
        );
        let w_ivs = weights.eval_weights_interval(min, max);
        for &(lo, hi) in &w_ivs {
            assert!(lo.is_finite() && hi.is_finite() && lo <= hi && lo >= -1e-12 && hi <= 1.0 + 1e-12);
        }
        for _ in 0..4 {
            let p = Point3::new(
                rng.range_f64(min.x, max.x),
                rng.range_f64(min.y, max.y),
                rng.range_f64(min.z, max.z),
            );
            let w = weights.eval_weights(p);
            assert!((w[0] + w[1] + w[2] - 1.0).abs() < 1e-12);
            for i in 0..3 {
                assert!(
                    w[i] >= w_ivs[i].0 - 1e-12 && w[i] <= w_ivs[i].1 + 1e-12,
                    "weight {i} out of bounds on box {box_idx}"
                );
            }
        }
    }

    let env = ComfortBrimEnvelope::new(limb_grid.clone(), brim.clone(), 6.0).unwrap();
    assert!(env.max_flare_slope_deg() <= MAX_BRIM_FLARE_ANGLE_DEG);
    assert_interval_sound(&env, "ComfortBrimEnvelope", cx, cy, 10.0, 1000, 0x2003);

    let lattice = build_comfort_brim_lattice(
        BlendLatticeSpec::default(),
        heuristic.weights_field().clone(),
        heuristic.density_field().clone(),
        brim.clone(),
    )
    .unwrap();
    assert_interval_sound(&lattice, "ComfortBrimBlendedLattice", cx, cy, 10.0, 400, 0x2004);

    let mating_cfg = MatingFeatureConfig::for_comfort_brim(iface, 6.0, distal_apex, &brim).unwrap();
    let skin_cfg = HygieneSkinConfig::membrane_with_distal_ports(distal_apex, 6.0)
        .unwrap()
        .with_z_bounds(distal_apex.z - 12.0, brim.trimline().global_max_z_mm + 4.0)
        .unwrap();
    let hygiene = HygieneSkinLiner::new(limb_grid, lattice, skin_cfg).unwrap();
    let mated = MatedLinerField::new_with_comfort_brim(hygiene, mating_cfg, brim).unwrap();
    assert_interval_sound(&mated, "MatedLinerWithComfortBrim", cx, cy, 0.0, 400, 0x2005);
}

#[test]
fn comfort_brim_envelope_passes_op_mfg_overhang_check_below_45_deg() {
    let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 36, 56, 99).unwrap();
    let iface = LinerSocketInterface::default();
    let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 6.0, &iface).unwrap();
    let limb_grid = coupled.sample_limb_grid(14.0, 2.5).unwrap();

    let curve = TrimlineCurve::from_quadrants((0.0, 0.0), 26.0, 4.0, 18.0, 18.0).unwrap();
    let spec = ComfortBrimSpec::new(
        22.0,
        0.18,
        2.5,
        BrimTargetTopology::ReEntrantAuxetic,
        vec![FlexionSectorTag::PosteriorPopliteal],
        0.35,
    )
    .unwrap();
    let brim = BrimDistanceField::new(curve, spec).unwrap();
    let env = ComfortBrimEnvelope::new(limb_grid.clone(), brim.clone(), 6.0).unwrap();
    assert!(
        env.max_flare_slope_deg() <= MAX_BRIM_FLARE_ANGLE_DEG,
        "flare slope {:.2} deg exceeds {MAX_BRIM_FLARE_ANGLE_DEG} deg",
        env.max_flare_slope_deg()
    );

    // Crop the comfort brim band cleanly with a flat Z-bed bottom so op_mfg overhang checks
    // measure the flared outer wall and rounded proximal edge without synthetic bottom cutoffs.
    let z_bot = brim.trimline().global_min_z_mm - 26.0;
    let z_top = brim.trimline().global_max_z_mm + 4.0;
    let cropped = op_lattice::bridge::IntervalIntersection::new(
        env.clone(),
        op_lattice::bridge::AxialZSlab::new(z_bot, z_top).unwrap(),
    );

    let (bmin, bmax) = coupled.limb_sdf.bounds();
    let min = Point3::new(bmin.x - 14.0, bmin.y - 14.0, z_bot - 1.5);
    let max = Point3::new(bmax.x + 14.0, bmax.y + 14.0, z_top);
    let mesh = mesh_field(&cropped, min, max, MesherConfig::with_voxel_size(0.9).unwrap()).unwrap();
    mesh.ensure_watertight_manifold().unwrap();

    // Verify outward flare excursion at proximal rim vs below the band.
    let measure_outer_d = |z: f64| {
        let mut r = 20.0;
        while r < 110.0 && cropped.eval(Point3::new(0.0, r, z)) > 0.0 {
            r += 0.25;
        }
        while r < 110.0 && cropped.eval(Point3::new(0.0, r, z)) <= 0.0 {
            r += 0.25;
        }
        limb_grid.eval(Point3::new(0.0, r - 0.25, z))
    };
    let d_below = measure_outer_d(z_bot + 2.0);
    let d_near_top = measure_outer_d(26.0 - 3.0);
    assert!(
        d_near_top - d_below > 1.8,
        "expected outward flare ~2.5 mm, got d_below={d_below:.2}, d_near_top={d_near_top:.2}"
    );

    // Run op-mfg FFF DFM overhang validator with strict <= 45 deg threshold.
    let mut dfm_cfg = FffDfmConfig::for_tpu_liner(0.4);
    dfm_cfg.check_open_drainage = false;
    dfm_cfg.max_overhang_deg = 45.0;
    dfm_cfg.max_overhang_fraction = 0.005;
    dfm_cfg.bed_contact_tol_mm = 1.0;
    let report = validate_fff_part(&mesh, &dfm_cfg)
        .expect("comfort brim envelope must pass op-mfg <= 45 deg overhang check");
    assert_eq!(
        report.overhang_triangle_count, 0,
        "expected 0 overhang triangles > 45 deg on comfort brim (max_overhang_deg={:.2})",
        report.max_overhang_deg
    );
    assert!(
        report.max_overhang_deg <= 45.0,
        "observed max brim overhang {:.2} deg > 45.0 deg",
        report.max_overhang_deg
    );

    // Also verify every individual non-bed triangle in the comfort brim zone (z >= z_bot + 1.5)
    // stays strictly <= 45 deg overhang.
    let mut brim_max_deg = 0.0_f64;
    for &[ia, ib, ic] in &mesh.faces {
        let va = mesh.vertices[ia];
        let vb = mesh.vertices[ib];
        let vc = mesh.vertices[ic];
        let cz = (va.z + vb.z + vc.z) / 3.0;
        if cz < z_bot + 1.5 {
            continue;
        }
        let n = (vb - va).cross(vc - va);
        let norm = n.norm();
        if norm > 1e-12 && n.z < 0.0 {
            let deg = (-n.z / norm).clamp(0.0, 1.0).asin().to_degrees();
            brim_max_deg = brim_max_deg.max(deg);
        }
    }
    assert!(
        brim_max_deg <= 45.0,
        "comfort brim non-bed max triangle overhang {brim_max_deg:.2} deg > 45.0 deg"
    );
}

#[test]
fn mated_liner_with_comfort_brim_preserves_socket_clearance_and_validates_bounds() {
    let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 32, 48, 2026).unwrap();
    let iface = LinerSocketInterface::default();
    let liner_thickness = 6.0;
    let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, liner_thickness, &iface).unwrap();
    let limb_grid = coupled.sample_limb_grid(14.0, 2.5).unwrap();
    let distal_apex = tt.landmark_coords["distal_end"].to_point3();

    let curve = TrimlineCurve::from_quadrants((0.0, 0.0), 28.0, 2.0, 20.0, 20.0).unwrap();
    let brim_spec = ComfortBrimSpec::new(
        24.0,
        0.18,
        2.0,
        BrimTargetTopology::ReEntrantAuxetic,
        vec![FlexionSectorTag::PosteriorPopliteal],
        0.35,
    )
    .unwrap();
    let brim = BrimDistanceField::new(curve.clone(), brim_spec.clone()).unwrap();

    // Reject retention brim placed too close to proximal comfort brim (< 8.0 mm below z_trim_min).
    let bad_mating_cfg = MatingFeatureConfig::new(iface, liner_thickness, distal_apex, -5.0).unwrap();
    let landmarks = ClinicalLandmarks::from_map(&tt.landmark_coords).unwrap();
    let heuristic = ClinicalHeuristicField::from_landmarks(landmarks).unwrap();
    let lattice = build_comfort_brim_lattice(
        BlendLatticeSpec::default(),
        heuristic.weights_field().clone(),
        heuristic.density_field().clone(),
        brim.clone(),
    )
    .unwrap();
    let skin_cfg = HygieneSkinConfig::membrane_with_distal_ports(distal_apex, liner_thickness)
        .unwrap()
        .with_z_bounds(distal_apex.z - 12.0, curve.global_max_z_mm + 4.0)
        .unwrap();
    let hygiene = HygieneSkinLiner::new(limb_grid.clone(), lattice, skin_cfg).unwrap();
    assert!(matches!(
        MatedLinerField::new_with_comfort_brim(hygiene.clone(), bad_mating_cfg, brim.clone()),
        Err(OpError::InvalidParameter { .. })
    ));

    // Valid MatingFeatureConfig::for_comfort_brim places retention lip safely below comfort flare.
    let mating_cfg =
        MatingFeatureConfig::for_comfort_brim(iface, liner_thickness, distal_apex, &brim).unwrap();
    assert!(mating_cfg.brim_z_mm <= curve.global_min_z_mm - 8.0);
    let mated = MatedLinerField::new(hygiene, mating_cfg.clone())
        .unwrap()
        .with_comfort_brim_spec(curve.clone(), brim_spec)
        .unwrap();
    assert!(mated.comfort_brim().is_some());

    // Verify batch evaluation parity against pointwise ScalarField::eval across brim + retention zone.
    let mut rng = DeterministicRng::new(0x7777);
    let mut pts = Vec::with_capacity(128);
    for _ in 0..128 {
        let theta = rng.range_f64(-std::f64::consts::PI, std::f64::consts::PI);
        let r = rng.range_f64(36.0, 68.0);
        let z = rng.range_f64(mating_cfg.brim_z_mm - 6.0, curve.global_max_z_mm + 2.0);
        pts.push(Point3::new(r * theta.cos(), r * theta.sin(), z));
    }
    let mut batch_out = Vec::new();
    mated.eval_batch_into(&pts, &mut batch_out).unwrap();
    for (i, (&p, &bv)) in pts.iter().zip(&batch_out).enumerate() {
        let sv = mated.try_eval(p).unwrap();
        assert!(
            (sv - bv).abs() < 1e-10,
            "batch parity mismatch at {i} ({p:?}): {sv} vs {bv}"
        );
    }

    // Mesh cropped proximal assembly covering retention brim + comfort brim flare and verify
    // rigid socket clearance is strictly preserved below the retention brim top.
    let (br_z0, br_z1) = mating_cfg.brim_z_range();
    let (bmin, bmax) = coupled.limb_sdf.bounds();
    let patch_min = Point3::new(bmin.x - 14.0, bmin.y - 14.0, br_z0 - 5.0);
    let patch_max = Point3::new(bmax.x + 14.0, bmax.y + 14.0, curve.global_max_z_mm + 4.0);
    let patch_field = op_lattice::bridge::IntervalIntersection::new(
        mated.clone(),
        op_lattice::bridge::AxialZSlab::new(br_z0 - 3.0, curve.global_max_z_mm + 4.0).unwrap(),
    );
    let liner_patch =
        mesh_field(&patch_field, patch_min, patch_max, MesherConfig::with_voxel_size(1.0).unwrap())
            .unwrap();
    liner_patch.ensure_watertight_manifold().unwrap();

    // Mesh the socket-mated zone (z <= br_z1) at 0.8 mm and verify strict >= 0.25 mm clearance.
    let socket_inner = MatedEnvelope::socket_inner(limb_grid, &mating_cfg).unwrap();
    let socket_zone_field = op_lattice::bridge::IntervalIntersection::new(
        mated,
        op_lattice::bridge::AxialZSlab::new(br_z0 - 3.0, br_z1).unwrap(),
    );
    let zone_mesh = mesh_field(
        &socket_zone_field,
        patch_min,
        Point3::new(patch_max.x, patch_max.y, br_z1 + 1.5),
        MesherConfig::with_voxel_size(0.8).unwrap(),
    )
    .unwrap();
    zone_mesh.ensure_watertight_manifold().unwrap();
    let clear_report = verify_liner_socket_clearance(
        &zone_mesh,
        &socket_inner,
        &mating_cfg,
        MatingFeatureConfig::MIN_CLEARANCE_MM,
    )
    .expect("retention brim + body inside rigid socket must maintain >= 0.25 mm clearance");
    assert!(clear_report.brim_vertices_checked > 0);
}
