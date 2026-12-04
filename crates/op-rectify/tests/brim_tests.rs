use std::f64::consts::TAU;

use nalgebra::Point3;
use op_core::{DeterministicRng, IntervalField, OpError, ScalarField};
use op_rectify::{
    default_recipe_for_device, estimate_trimline_center_xy, generate_transfemoral_limb,
    generate_transtibial_limb, BrimDistanceField, BrimTargetTopology, ComfortBrimSpec,
    FlexionSectorTag, TrimlineCurve,
};

fn assert_interval_sound<F: IntervalField>(
    field: &F,
    name: &str,
    trim_cx: f64,
    trim_cy: f64,
    z_center: f64,
    seed: u64,
) {
    let mut rng = DeterministicRng::new(seed);
    for box_idx in 0..1000 {
        let (min, max) = match box_idx % 5 {
            // Boxes deliberately straddling the (cx, cy) axis singularity.
            0 => {
                let hx = rng.range_f64(0.5, 25.0);
                let hy = rng.range_f64(0.5, 25.0);
                let cz = z_center + rng.range_f64(-40.0, 20.0);
                let hz = rng.range_f64(0.5, 20.0);
                (
                    Point3::new(trim_cx - hx, trim_cy - hy, cz - hz),
                    Point3::new(trim_cx + hx * 0.7 + 0.1, trim_cy + hy * 0.8 + 0.1, cz + hz),
                )
            }
            // Boxes straddling the -X (theta = +/-pi) branch cut.
            1 => {
                let cx = trim_cx - rng.range_f64(20.0, 60.0);
                let hx = rng.range_f64(1.0, 15.0);
                let hy = rng.range_f64(1.0, 15.0);
                let cz = z_center + rng.range_f64(-35.0, 15.0);
                let hz = rng.range_f64(0.5, 15.0);
                (
                    Point3::new(cx - hx, trim_cy - hy, cz - hz),
                    Point3::new(cx + hx, trim_cy + hy * 1.2 + 0.1, cz + hz),
                )
            }
            // Boxes very close to (cx, cy) without touching it.
            2 => {
                let side_x = rng.range_f64(0.05, 8.0);
                let sx = if box_idx % 2 == 0 { 1.0 } else { -1.0 };
                let x0 = trim_cx + sx * side_x;
                let x1 = x0 + sx * rng.range_f64(0.2, 12.0);
                let y0 = trim_cy + rng.range_f64(-15.0, 15.0);
                let y1 = y0 + rng.range_f64(0.2, 15.0);
                let z0 = z_center + rng.range_f64(-35.0, 15.0);
                let z1 = z0 + rng.range_f64(0.1, 15.0);
                (
                    Point3::new(x0.min(x1), y0.min(y1), z0),
                    Point3::new(x0.max(x1), y0.max(y1), z1),
                )
            }
            // Degenerate zero-size point boxes.
            3 => {
                let p = Point3::new(
                    trim_cx + rng.range_f64(-70.0, 70.0),
                    trim_cy + rng.range_f64(-70.0, 70.0),
                    z_center + rng.range_f64(-50.0, 30.0),
                );
                (p, p)
            }
            // General 3D boxes across the limb / brim region.
            _ => {
                let cx = trim_cx + rng.range_f64(-75.0, 75.0);
                let cy = trim_cy + rng.range_f64(-75.0, 75.0);
                let cz = z_center + rng.range_f64(-55.0, 25.0);
                let hx = rng.range_f64(0.25, 22.0);
                let hy = rng.range_f64(0.25, 22.0);
                let hz = rng.range_f64(0.25, 22.0);
                (
                    Point3::new(cx - hx, cy - hy, cz - hz),
                    Point3::new(cx + hx, cy + hy, cz + hz),
                )
            }
        };

        let (lo, hi) = field.eval_interval(min, max);
        assert!(
            lo.is_finite() && hi.is_finite() && lo <= hi,
            "{name} invalid interval ({lo}, {hi}) on box {box_idx}: min={min:?} max={max:?}"
        );

        let corners = [
            Point3::new(min.x, min.y, min.z),
            Point3::new(max.x, min.y, min.z),
            Point3::new(min.x, max.y, min.z),
            Point3::new(max.x, max.y, min.z),
            Point3::new(min.x, min.y, max.z),
            Point3::new(max.x, min.y, max.z),
            Point3::new(min.x, max.y, max.z),
            Point3::new(max.x, max.y, max.z),
        ];
        for p in corners {
            let val = field.eval(p);
            assert!(
                val.is_finite() && val >= lo - 1e-11 && val <= hi + 1e-11,
                "{name} corner {p:?} eval={val} outside [{lo}, {hi}] on box {box_idx}"
            );
        }
        for _ in 0..5 {
            let p = Point3::new(
                rng.range_f64(min.x, max.x),
                rng.range_f64(min.y, max.y),
                rng.range_f64(min.z, max.z),
            );
            let val = field.eval(p);
            assert!(
                val.is_finite() && val >= lo - 1e-11 && val <= hi + 1e-11,
                "{name} sample {p:?} eval={val} outside [{lo}, {hi}] on box {box_idx}"
            );
        }
        let clamped_axis = Point3::new(
            trim_cx.clamp(min.x, max.x),
            trim_cy.clamp(min.y, max.y),
            0.5 * (min.z + max.z),
        );
        let val_axis = field.eval(clamped_axis);
        assert!(
            val_axis.is_finite() && val_axis >= lo - 1e-11 && val_axis <= hi + 1e-11,
            "{name} axis probe {clamped_axis:?} eval={val_axis} outside [{lo}, {hi}] on box {box_idx}"
        );
    }
}

#[test]
fn trimline_curve_from_recipe_and_control_points_is_smooth_and_periodic() {
    let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 40, 56, 42)
        .expect("synthetic TT limb");
    let tt_recipe = default_recipe_for_device("tt", &tt.landmark_coords);
    let tt_curve =
        TrimlineCurve::from_recipe_and_mesh(&tt_recipe, &tt.mesh).expect("TT trimline curve");

    // Periodicity and algebraic XY consistency.
    for j in 0..32 {
        let theta = TAU * (j as f64) / 32.0;
        let z0 = tt_curve.eval_theta(theta);
        let z1 = tt_curve.eval_theta(theta + TAU);
        let z_neg = tt_curve.eval_theta(theta - TAU);
        assert!((z0 - z1).abs() < 1e-12);
        assert!((z0 - z_neg).abs() < 1e-12);

        let [cx, cy] = tt_curve.center_xy();
        let r = 45.0;
        let z_xy = tt_curve.eval_xy(cx + r * theta.cos(), cy + r * theta.sin());
        assert!(
            (z0 - z_xy).abs() < 1e-11,
            "eval_xy mismatch at theta={theta}: z_theta={z0}, z_xy={z_xy}"
        );
    }

    // PTB contour: anterior (+Y, pi/2) > medial/lateral > posterior (-Y, -pi/2).
    let z_ant = tt_curve.eval_theta(std::f64::consts::FRAC_PI_2);
    let z_post = tt_curve.eval_theta(-std::f64::consts::FRAC_PI_2);
    let z_lat = tt_curve.eval_theta(0.0);
    let z_med = tt_curve.eval_theta(std::f64::consts::PI);
    assert!((z_ant - 30.0).abs() < 0.5, "anterior={z_ant}");
    assert!((z_post - 0.0).abs() < 0.5, "posterior={z_post}");
    assert!((z_lat - 24.0).abs() < 0.5, "lateral={z_lat}");
    assert!((z_med - 24.0).abs() < 0.5, "medial={z_med}");
    assert!(z_ant > z_lat && z_lat > z_post);

    let k = tt_curve
        .lipschitz_k_for_min_radius(15.0)
        .expect("valid annulus Lipschitz bound");
    assert!(k.is_finite() && k > 1.0);

    // Transfemoral recipe contour: lateral (+X) > anterior (+Y) > posterior (-Y) > medial (-X).
    let tf = generate_transfemoral_limb(240.0, 58.0, 42.0, false, 40, 56, 77)
        .expect("synthetic TF limb");
    let tf_recipe = default_recipe_for_device("tf", &tf.landmark_coords);
    let tf_curve =
        TrimlineCurve::from_recipe_and_mesh(&tf_recipe, &tf.mesh).expect("TF trimline curve");
    assert!(tf_curve.eval_theta(0.0) > tf_curve.eval_theta(std::f64::consts::FRAC_PI_2));
    assert!(
        tf_curve.eval_theta(std::f64::consts::FRAC_PI_2)
            > tf_curve.eval_theta(-std::f64::consts::FRAC_PI_2)
    );
    assert!(tf_curve.eval_theta(-std::f64::consts::FRAC_PI_2) > tf_curve.eval_theta(std::f64::consts::PI));

    // Custom control points via OpRecipe shell["trimline"]["points"].
    let pts = [
        Point3::new(50.0, 0.0, 26.0),
        Point3::new(0.0, 50.0, 34.0),
        Point3::new(-50.0, 0.0, 22.0),
        Point3::new(0.0, -50.0, 4.0),
    ];
    let pts_curve = TrimlineCurve::from_control_points(&pts, (0.0, 0.0)).expect("custom points");
    assert!((pts_curve.eval_xy(50.0, 0.0) - 26.0).abs() < 1e-6);
    assert!((pts_curve.eval_xy(0.0, 50.0) - 34.0).abs() < 1e-6);
    assert!((pts_curve.eval_xy(-50.0, 0.0) - 22.0).abs() < 1e-6);
    assert!((pts_curve.eval_xy(0.0, -50.0) - 4.0).abs() < 1e-6);

    let flat = TrimlineCurve::constant(28.0, (1.5, -2.5)).expect("constant trimline");
    assert!((flat.eval_xy(1.5, -2.5) - 28.0).abs() < 1e-12);
    assert!((flat.eval_xy(-30.0, 40.0) - 28.0).abs() < 1e-12);
}

#[test]
fn brim_distance_and_weight_fields_pass_1000_box_interval_soundness_tests() {
    let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 40, 56, 99)
        .expect("synthetic TT limb");
    let recipe = default_recipe_for_device("tt", &tt.landmark_coords);
    let brim = BrimDistanceField::from_recipe_and_mesh(&recipe, &tt.mesh, None)
        .expect("TT BrimDistanceField");

    let [cx, cy] = brim.trimline().center_xy();
    assert_interval_sound(&brim, "BrimDistanceField(TT)", cx, cy, 15.0, 0xA11CE_0001);

    let weight_field = brim.weight_field();
    assert_interval_sound(
        &weight_field,
        "BrimWeightField(TT)",
        cx,
        cy,
        15.0,
        0xA11CE_0002,
    );

    let sector_field = brim.flexion_sector_field();
    assert_interval_sound(
        &sector_field,
        "FlexionSectorField(TT)",
        cx,
        cy,
        15.0,
        0xA11CE_0003,
    );

    // Also test a multi-sector TF BrimDistanceField with offset center_xy across 1,000 boxes.
    let tf_trimline = TrimlineCurve::from_quadrants((4.2, -3.1), 32.0, 18.0, 10.0, 50.0)
        .expect("offset TF trimline");
    let tf_spec = ComfortBrimSpec::new(
        28.0,
        0.16,
        2.5,
        BrimTargetTopology::Gyroid,
        vec![
            FlexionSectorTag::AnteriorMedialGroin,
            FlexionSectorTag::Custom {
                center_azimuth_deg: 175.0,
                half_width_deg: 25.0,
                weight: 0.6,
            },
        ],
        0.5,
    )
    .expect("valid TF ComfortBrimSpec");
    let tf_brim = BrimDistanceField::new(tf_trimline, tf_spec).expect("TF BrimDistanceField");
    assert_interval_sound(
        &tf_brim,
        "BrimDistanceField(TF)",
        4.2,
        -3.1,
        25.0,
        0xB0B0_0004,
    );
    assert_interval_sound(
        &tf_brim.weight_field(),
        "BrimWeightField(TF)",
        4.2,
        -3.1,
        25.0,
        0xB0B0_0005,
    );
    assert_interval_sound(
        &tf_brim.flexion_sector_field(),
        "FlexionSectorField(TF)",
        4.2,
        -3.1,
        25.0,
        0xB0B0_0006,
    );

    // Verify boosted_brim_weight_interval soundness directly as well.
    let mut rng = DeterministicRng::new(0xC0DE_0007);
    for _ in 0..1000 {
        let min = Point3::new(
            rng.range_f64(-60.0, 30.0),
            rng.range_f64(-60.0, 30.0),
            rng.range_f64(-30.0, 40.0),
        );
        let max = Point3::new(
            min.x + rng.range_f64(0.1, 30.0),
            min.y + rng.range_f64(0.1, 30.0),
            min.z + rng.range_f64(0.1, 30.0),
        );
        let (lo, hi) = tf_brim.boosted_brim_weight_interval(min, max);
        assert!(lo.is_finite() && hi.is_finite() && lo <= hi);
        for _ in 0..4 {
            let p = Point3::new(
                rng.range_f64(min.x, max.x),
                rng.range_f64(min.y, max.y),
                rng.range_f64(min.z, max.z),
            );
            let val = tf_brim.boosted_brim_weight(p);
            assert!(val >= lo - 1e-11 && val <= hi + 1e-11);
        }
    }

    // Invalid AABB and non-finite point must return NaN rather than panic or fabricate bounds.
    let (bad_lo, bad_hi) = brim.eval_interval(Point3::new(5.0, 0.0, 0.0), Point3::new(1.0, 2.0, 3.0));
    assert!(bad_lo.is_nan() && bad_hi.is_nan());
    assert!(brim.eval(Point3::new(f64::NAN, 0.0, 0.0)).is_nan());
}

#[test]
fn high_flexion_sector_weighting_peaks_over_popliteal_tt_and_groin_tf() {
    // TT: Posterior popliteal (-Y) must peak at 1.0 and taper cleanly to 0.0 anteriorly/laterally.
    let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 32, 48, 123)
        .expect("synthetic TT limb");
    let tt_recipe = default_recipe_for_device("tt", &tt.landmark_coords);
    let tt_brim = BrimDistanceField::from_recipe_and_mesh(&tt_recipe, &tt.mesh, None)
        .expect("TT BrimDistanceField");
    let [cx, cy] = tt_brim.trimline().center_xy();

    let w_post = tt_brim.flexion_sector_weight(Point3::new(cx, cy - 54.0, 0.0));
    let w_ant = tt_brim.flexion_sector_weight(Point3::new(cx, cy + 54.0, 0.0));
    let w_lat = tt_brim.flexion_sector_weight(Point3::new(cx + 54.0, cy, 0.0));
    let w_med = tt_brim.flexion_sector_weight(Point3::new(cx - 54.0, cy, 0.0));
    assert!(
        (w_post - 1.0).abs() < 1e-12,
        "expected peak 1.0 at posterior popliteal (-Y), got {w_post}"
    );
    assert!(w_ant.abs() < 1e-12);
    assert!(w_lat.abs() < 1e-12);
    assert!(w_med.abs() < 1e-12);

    // Monotonic drop away from -Y within the 45-deg half-width.
    let w_20 = tt_brim.flexion_sector_weight(Point3::new(
        cx + 50.0 * (-70.0_f64.to_radians()).cos(),
        cy + 50.0 * (-70.0_f64.to_radians()).sin(),
        0.0,
    ));
    assert!(w_20 > 0.2 && w_20 < 1.0);

    // TF: Anterior-medial groin (-X, +Y, centered at +135 deg) peaks at 1.0 and drops to 0.0 posteriorly/laterally.
    let tf = generate_transfemoral_limb(240.0, 58.0, 42.0, false, 32, 48, 456)
        .expect("synthetic TF limb");
    let tf_recipe = default_recipe_for_device("tf", &tf.landmark_coords);
    let tf_brim = BrimDistanceField::from_recipe_and_mesh(&tf_recipe, &tf.mesh, None)
        .expect("TF BrimDistanceField");
    let [tf_cx, tf_cy] = tf_brim.trimline().center_xy();

    let w_groin_peak = tf_brim.flexion_sector_weight(Point3::new(tf_cx - 40.0, tf_cy + 40.0, 10.0));
    let scarpa = tf.landmark_coords["scarpas_triangle"];
    let w_scarpa = tf_brim.flexion_sector_weight(Point3::new(scarpa.x, scarpa.y, scarpa.z));
    let w_post_lat = tf_brim.flexion_sector_weight(Point3::new(tf_cx + 40.0, tf_cy - 40.0, 10.0));
    assert!(
        (w_groin_peak - 1.0).abs() < 1e-12,
        "expected peak 1.0 at anterior-medial groin (-X, +Y), got {w_groin_peak}"
    );
    assert!(
        w_scarpa > 0.15,
        "expected positive groin sector weight at scarpas_triangle, got {w_scarpa}"
    );
    assert!(w_post_lat.abs() < 1e-12);

    // Axial C^2 smoothstep5 brim weight profile along -Y.
    let z_trim_post = tt_brim.trimline().eval_xy(cx, cy - 54.0);
    let band = tt_brim.spec().transition_band_mm;
    assert!((tt_brim.brim_weight(Point3::new(cx, cy - 54.0, z_trim_post + 2.0)) - 1.0).abs() < 1e-12);
    assert!((tt_brim.brim_weight(Point3::new(cx, cy - 54.0, z_trim_post)) - 1.0).abs() < 1e-12);
    assert!(
        (tt_brim.brim_weight(Point3::new(cx, cy - 54.0, z_trim_post - 0.5 * band)) - 0.5).abs()
            < 1e-12
    );
    assert!((tt_brim.brim_weight(Point3::new(cx, cy - 54.0, z_trim_post - band))).abs() < 1e-12);
    assert!(
        (tt_brim.brim_weight(Point3::new(cx, cy - 54.0, z_trim_post - band - 10.0))).abs() < 1e-12
    );
}

#[test]
fn mesh_geodesic_distances_is_deterministic_and_monotonic_from_trimline() {
    let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 40, 56, 2026)
        .expect("synthetic TT limb");
    let recipe = default_recipe_for_device("tt", &tt.landmark_coords);
    let brim = BrimDistanceField::from_recipe_and_mesh(&recipe, &tt.mesh, None)
        .expect("TT BrimDistanceField");

    let run1 = brim
        .mesh_geodesic_distances(&tt.mesh)
        .expect("first geodesic run");
    let run2 = brim
        .mesh_geodesic_distances(&tt.mesh)
        .expect("second geodesic run");
    assert_eq!(run1, run2, "mesh_geodesic_distances must be deterministic");

    assert!(!run1.seed_vertices.is_empty());
    assert!(run1.seed_vertices.windows(2).all(|w| w[0] < w[1]));
    for &seed_idx in &run1.seed_vertices {
        assert!((run1.geodesic_distances_mm[seed_idx]).abs() < 1e-12);
        assert!(run1.axial_distances_mm[seed_idx].abs() < 10.0);
    }

    let distal_idx = tt.landmarks["distal_end"];
    assert!(
        run1.geodesic_distances_mm[distal_idx] > 120.0,
        "distal geodesic distance too small: {}",
        run1.geodesic_distances_mm[distal_idx]
    );
    assert!((run1.brim_weights[distal_idx]).abs() < 1e-12);

    // Open-cuff mesh trimmed near trimline also succeeds using proximal boundary loop.
    let open_cuff = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, true, true, 36, 48, 2026)
        .expect("open-cuff TT limb");
    let (_, bmax) = open_cuff.mesh.bounds();
    let cuff_curve = TrimlineCurve::constant(
        bmax.z + 1.0,
        estimate_trimline_center_xy(&open_cuff.mesh).expect("center"),
    )
    .expect("constant cuff curve");
    let cuff_brim =
        BrimDistanceField::new(cuff_curve, ComfortBrimSpec::transtibial()).expect("cuff brim");
    let cuff_dist = cuff_brim
        .mesh_geodesic_distances(&open_cuff.mesh)
        .expect("open cuff boundary seeds");
    assert!(!cuff_dist.seed_vertices.is_empty());
    assert!(cuff_dist.geodesic_distances_mm[open_cuff.landmarks["distal_end"]] > 100.0);

    // Closed mesh where trimline does not intersect any edge fails loudly with InvalidGeometry.
    let (_, closed_bmax) = tt.mesh.bounds();
    let above_curve = TrimlineCurve::constant(closed_bmax.z + 50.0, (0.0, 0.0)).expect("above");
    let above_brim =
        BrimDistanceField::new(above_curve, ComfortBrimSpec::transtibial()).expect("above brim");
    assert!(matches!(
        above_brim.mesh_geodesic_distances(&tt.mesh),
        Err(OpError::InvalidGeometry(_))
    ));
}

#[test]
fn comfort_brim_validation_and_serialization_rejects_invalid_inputs_loudly() {
    let spec = ComfortBrimSpec::transtibial();
    spec.validate().expect("default TT spec valid");

    for bad_band in [19.99, 30.01, f64::NAN, f64::INFINITY] {
        let mut s = spec.clone();
        s.transition_band_mm = bad_band;
        assert!(matches!(s.validate(), Err(OpError::InvalidParameter { .. })));
    }
    for bad_density in [0.149, 0.351, f64::NAN] {
        let mut s = spec.clone();
        s.min_density = bad_density;
        assert!(matches!(s.validate(), Err(OpError::InvalidParameter { .. })));
    }
    for bad_flare in [1.49, 3.01, f64::NEG_INFINITY] {
        let mut s = spec.clone();
        s.flare_mm = bad_flare;
        assert!(matches!(s.validate(), Err(OpError::InvalidParameter { .. })));
    }
    for bad_boost in [-0.01, 1.01, f64::NAN] {
        let mut s = spec.clone();
        s.sector_boost = bad_boost;
        assert!(matches!(s.validate(), Err(OpError::InvalidParameter { .. })));
    }
    for bad_tag in [
        FlexionSectorTag::Custom {
            center_azimuth_deg: f64::NAN,
            half_width_deg: 30.0,
            weight: 1.0,
        },
        FlexionSectorTag::Custom {
            center_azimuth_deg: 0.0,
            half_width_deg: 0.0,
            weight: 1.0,
        },
        FlexionSectorTag::Custom {
            center_azimuth_deg: 0.0,
            half_width_deg: 181.0,
            weight: 1.0,
        },
        FlexionSectorTag::Custom {
            center_azimuth_deg: 0.0,
            half_width_deg: 30.0,
            weight: 1.2,
        },
    ] {
        assert!(matches!(
            bad_tag.validate(),
            Err(OpError::InvalidParameter { .. })
        ));
    }

    assert!(matches!(
        ComfortBrimSpec::for_device("afo"),
        Err(OpError::InvalidParameter { .. })
    ));

    // Invalid TrimlineCurve inputs fail loudly.
    assert!(matches!(
        TrimlineCurve::from_control_points(
            &[Point3::new(10.0, 0.0, 5.0), Point3::new(-10.0, 0.0, 5.0)],
            (0.0, 0.0)
        ),
        Err(OpError::InvalidParameter { .. })
    ));
    assert!(matches!(
        TrimlineCurve::from_control_points(
            &[
                Point3::new(0.0, 0.0, 5.0),
                Point3::new(10.0, 0.0, 5.0),
                Point3::new(0.0, 10.0, 5.0),
            ],
            (0.0, 0.0)
        ),
        Err(OpError::InvalidParameter { .. })
    ));
    assert!(matches!(
        TrimlineCurve::from_trimline_value(
            &serde_json::json!({ "preset": "nonexistent_preset" }),
            (0.0, 0.0),
            25.0
        ),
        Err(OpError::InvalidRecipe(_))
    ));

    // JSON round-trip preserves ComfortBrimSpec and BrimDistanceField losslessly.
    let curve = TrimlineCurve::from_quadrants((1.0, -2.0), 30.0, 2.0, 22.0, 25.0).expect("quadrants");
    let field = BrimDistanceField::new(curve, spec).expect("field");
    let json = serde_json::to_string_pretty(&field).expect("serialize BrimDistanceField");
    let decoded: BrimDistanceField = serde_json::from_str(&json).expect("deserialize BrimDistanceField");
    assert_eq!(field.spec(), decoded.spec());
    assert_eq!(field.trimline().center_xy(), decoded.trimline().center_xy());
    assert!((field.trimline().a0 - decoded.trimline().a0).abs() < 1e-12);
    for (lhs, rhs) in field
        .trimline()
        .harmonics
        .iter()
        .zip(decoded.trimline().harmonics.iter())
    {
        assert!((lhs[0] - rhs[0]).abs() < 1e-12);
        assert!((lhs[1] - rhs[1]).abs() < 1e-12);
    }
    assert!((field.eval(Point3::new(30.0, -20.0, 12.0)) - decoded.eval(Point3::new(30.0, -20.0, 12.0))).abs() < 1e-12);
    let re_json = serde_json::to_string_pretty(&decoded).expect("re-serialize");
    let decoded2: BrimDistanceField = serde_json::from_str(&re_json).expect("second deserialize");
    assert_eq!(decoded, decoded2);
}
