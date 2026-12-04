use std::sync::Arc;
use std::time::Instant;

use nalgebra::{Point3, Vector3};
use op_core::{DeterministicRng, IntervalField, OpError, ScalarField};
use op_lattice::{BatchIntervalField, MesherConfig, MesherJob, MesherStep};
use op_mfg::{validate_fff_part, SlicerTarget};
use op_orthotics::{
    auto_place_dorsal_ulnar_strap_slots, build_splint_from_forearm_case, export_splint_3mf_bytes,
    generate_forearm_wrist_hand, splint_dfm_config, DiamondVoronoiField, ForearmConfig,
    ForearmSide, OpenLatticeSplintField, SplintMaterial, SplintPattern, SplintShellConfig,
    SplintTrimConfig, VelcroStrapSlot, ZStretchedGyroidField, DEFAULT_SPLINT_NATIVE_VOXEL_MM,
    DEFAULT_SPLINT_RIM_WIDTH_MM, DEFAULT_STRAP_BOSS_PROTRUSION_MM, DEFAULT_STRAP_SLOT_LENGTH_MM,
    DEFAULT_STRAP_SLOT_WIDTH_MM,
};
use op_rectify::{MeshSdf, SdfGrid};

struct IntervalProbeDomain<'a> {
    name: &'a str,
    cx: f64,
    cy: f64,
    z_min: f64,
    z_max: f64,
    extra_focus_pts: &'a [Point3<f64>],
}

fn assert_field_interval_sound<F: IntervalField>(
    field: &F,
    domain: &IntervalProbeDomain<'_>,
    num_boxes: usize,
    seed: u64,
) {
    let IntervalProbeDomain {
        name,
        cx,
        cy,
        z_min,
        z_max,
        extra_focus_pts,
    } = *domain;
    let mut rng = DeterministicRng::new(seed);
    let z_mid = 0.5 * (z_min + z_max);
    let z_half = 0.5 * (z_max - z_min);

    for box_idx in 0..num_boxes {
        let (min, max) = match box_idx % 5 {
            // Straddling centerline (cx, cy) -> tests r_min == 0 branch.
            0 => {
                let hx = rng.range_f64(0.4, 18.0);
                let hy = rng.range_f64(0.4, 18.0);
                let cz = z_mid + rng.range_f64(-z_half, z_half);
                let hz = rng.range_f64(0.5, 14.0);
                (
                    Point3::new(cx - hx, cy - hy, cz - hz),
                    Point3::new(cx + hx * 0.8 + 0.1, cy + hy * 0.9 + 0.1, cz + hz),
                )
            }
            // Straddling -X branch cut / ulnar shell wall.
            1 => {
                let x0 = cx - rng.range_f64(18.0, 48.0);
                let hx = rng.range_f64(0.8, 12.0);
                let hy = rng.range_f64(0.8, 12.0);
                let cz = z_mid + rng.range_f64(-z_half, z_half);
                let hz = rng.range_f64(0.5, 14.0);
                (
                    Point3::new(x0 - hx, cy - hy, cz - hz),
                    Point3::new(x0 + hx, cy + hy * 1.1 + 0.1, cz + hz),
                )
            }
            // Focused around strap slots / thumb aperture / proximal rim ramp.
            2 if !extra_focus_pts.is_empty() => {
                let fp = extra_focus_pts[box_idx % extra_focus_pts.len()];
                let hx = rng.range_f64(0.5, 10.0);
                let hy = rng.range_f64(0.5, 10.0);
                let hz = rng.range_f64(0.5, 12.0);
                (
                    Point3::new(fp.x - hx, fp.y - hy, fp.z - hz),
                    Point3::new(fp.x + hx, fp.y + hy, fp.z + hz),
                )
            }
            // Zero-volume point boxes.
            3 => {
                let p = Point3::new(
                    cx + rng.range_f64(-55.0, 55.0),
                    cy + rng.range_f64(-45.0, 45.0),
                    z_mid + rng.range_f64(-z_half - 4.0, z_half + 4.0),
                );
                (p, p)
            }
            // General 3D boxes across the splint AABB.
            _ => {
                let x0 = cx + rng.range_f64(-52.0, 42.0);
                let y0 = cy + rng.range_f64(-42.0, 34.0);
                let z0 = z_min + rng.range_f64(-4.0, (z_max - z_min).max(10.0));
                (
                    Point3::new(x0, y0, z0),
                    Point3::new(
                        x0 + rng.range_f64(0.4, 14.0),
                        y0 + rng.range_f64(0.4, 14.0),
                        z0 + rng.range_f64(0.4, 14.0),
                    ),
                )
            }
        };

        let (lo, hi) = field.eval_interval(min, max);
        assert!(
            lo.is_finite() && hi.is_finite() && lo <= hi,
            "{name} invalid interval ({lo}, {hi}) on box {box_idx} [{min:?}, {max:?}]"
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
            let v = field.eval(p);
            assert!(
                v.is_finite() && v >= lo - 1e-8 && v <= hi + 1e-8,
                "{name} corner {p:?} eval={v} outside [{lo}, {hi}] on box {box_idx}"
            );
        }
        for _ in 0..4 {
            let p = Point3::new(
                rng.range_f64(min.x, max.x),
                rng.range_f64(min.y, max.y),
                rng.range_f64(min.z, max.z),
            );
            let v = field.eval(p);
            assert!(
                v.is_finite() && v >= lo - 1e-8 && v <= hi + 1e-8,
                "{name} sample {p:?} eval={v} outside [{lo}, {hi}] on box {box_idx}"
            );
        }
    }
}

#[test]
fn splint_fields_and_strap_slots_satisfy_interval_soundness_and_validation() {
    let case = generate_forearm_wrist_hand(&ForearmConfig::default(), 42).unwrap();
    let mesh_sdf = MeshSdf::try_new(&case.mesh).unwrap();
    let (bmin, bmax) = mesh_sdf.bounds();
    let trim = SplintTrimConfig::from_forearm_case(&case).unwrap();
    let limb_grid = Arc::new(
        SdfGrid::from_field(
            &mesh_sdf,
            Point3::new(bmin.x - 12.0, bmin.y - 12.0, trim.z_distal_mm - 4.0),
            Point3::new(bmax.x + 12.0, bmax.y + 12.0, trim.z_proximal_mm + 4.0),
            1.25,
        )
        .unwrap(),
    );

    let cfg_vor = SplintShellConfig::from_forearm_case(
        &case,
        limb_grid.as_ref(),
        SplintMaterial::Petg,
        SplintPattern::DiamondVoronoi,
        42,
    )
    .unwrap();
    assert_eq!(cfg_vor.strap_slots.len(), 4);
    for slot in &cfg_vor.strap_slots {
        assert!((slot.axial_length_mm - DEFAULT_STRAP_SLOT_LENGTH_MM).abs() < 1e-9);
        assert!((slot.slot_width_mm - DEFAULT_STRAP_SLOT_WIDTH_MM).abs() < 1e-9);
        assert!((slot.boss_protrusion_mm - DEFAULT_STRAP_BOSS_PROTRUSION_MM).abs() < 1e-9);
        assert!(slot.peak_overhang_deg <= 45.0);
    }

    let mut focus_pts: Vec<Point3<f64>> = cfg_vor
        .strap_slots
        .iter()
        .map(|s| Point3::from(s.center_mm))
        .collect();
    focus_pts.push(Point3::from(trim.thumb_center_mm));
    focus_pts.push(Point3::new(
        trim.centerline_xy[0],
        trim.centerline_xy[1] + 35.0,
        trim.z_proximal_mm - 6.0,
    ));

    let domain = |name| IntervalProbeDomain {
        name,
        cx: trim.centerline_xy[0],
        cy: trim.centerline_xy[1],
        z_min: trim.z_distal_mm,
        z_max: trim.z_proximal_mm,
        extra_focus_pts: &focus_pts,
    };

    // Strap slot cutout intervals.
    assert_field_interval_sound(&cfg_vor.strap_slots[0], &domain("VelcroStrapSlot"), 500, 1001);

    // DiamondVoronoiField standalone intervals.
    let vor = DiamondVoronoiField::new(
        trim.centerline_xy,
        cfg_vor.reference_radius_mm,
        cfg_vor.cell_size_mm,
        cfg_vor.relative_density,
        cfg_vor.min_strut_mm,
        cfg_vor.max_overhang_deg,
        42,
    )
    .unwrap();
    assert_field_interval_sound(&vor, &domain("DiamondVoronoiField"), 800, 1002);

    // ZStretchedGyroidField standalone intervals.
    let gyr = ZStretchedGyroidField::new(
        trim.centerline_xy,
        cfg_vor.reference_radius_mm,
        14.0,
        2.0,
        0.48,
    )
    .unwrap();
    assert_field_interval_sound(&gyr, &domain("ZStretchedGyroidField"), 600, 1003);

    // Full OpenLatticeSplintField (DiamondVoronoi + Gyroid) intervals & batch parity.
    let field_vor = OpenLatticeSplintField::new(Arc::clone(&limb_grid), cfg_vor.clone()).unwrap();
    assert_field_interval_sound(
        &field_vor,
        &domain("OpenLatticeSplintField(DiamondVoronoi)"),
        900,
        1004,
    );

    let mut cfg_gyr = cfg_vor.clone();
    cfg_gyr.pattern = SplintPattern::Gyroid;
    cfg_gyr.material = SplintMaterial::Tpu95A;
    cfg_gyr.relative_density = 0.48;
    let field_gyr = OpenLatticeSplintField::new(Arc::clone(&limb_grid), cfg_gyr).unwrap();
    assert_field_interval_sound(
        &field_gyr,
        &domain("OpenLatticeSplintField(Gyroid)"),
        900,
        1005,
    );

    // Verify BatchIntervalField parity and error checks.
    let mut batch_pts = Vec::new();
    let mut rng = DeterministicRng::new(2025);
    for _ in 0..64 {
        batch_pts.push(Point3::new(
            rng.range_f64(-48.0, 48.0),
            rng.range_f64(-42.0, 42.0),
            rng.range_f64(trim.z_distal_mm, trim.z_proximal_mm),
        ));
    }
    let mut batch_vals = Vec::new();
    field_vor.eval_batch_into(&batch_pts, &mut batch_vals).unwrap();
    for (p, bv) in batch_pts.iter().zip(&batch_vals) {
        assert!((field_vor.try_eval(*p).unwrap() - bv).abs() < 1e-12);
    }
    assert!(field_vor
        .try_eval(Point3::new(f64::NAN, 0.0, -50.0))
        .is_err());
    assert!(field_vor
        .try_eval_interval(Point3::new(5.0, 0.0, 0.0), Point3::new(1.0, 2.0, 2.0))
        .is_err());

    // Parameter validation checks (never silent clamping).
    let mut bad = cfg_vor.clone();
    bad.wall_thickness_mm = 2.5;
    assert!(matches!(bad.validate(), Err(OpError::InvalidParameter { .. })));

    let mut bad = cfg_vor.clone();
    bad.max_overhang_deg = 48.0;
    assert!(matches!(bad.validate(), Err(OpError::InvalidParameter { .. })));

    let mut bad = cfg_vor.clone();
    bad.min_strut_mm = 0.5;
    assert!(matches!(bad.validate(), Err(OpError::DfmViolation { .. })));

    let bad_slot = VelcroStrapSlot {
        peak_overhang_deg: 48.0,
        ..cfg_vor.strap_slots[0]
    };
    assert!(matches!(
        bad_slot.validate(),
        Err(OpError::InvalidParameter { .. })
    ));
}

#[test]
fn solid_rim_and_strap_slot_geometry_are_preserved_and_mesher_job_works() {
    let case = generate_forearm_wrist_hand(&ForearmConfig::default(), 42).unwrap();
    let mesh_sdf = MeshSdf::try_new(&case.mesh).unwrap();
    let (bmin, bmax) = mesh_sdf.bounds();
    let trim = SplintTrimConfig::from_forearm_case(&case).unwrap();
    let limb_grid = Arc::new(
        SdfGrid::from_field(
            &mesh_sdf,
            Point3::new(bmin.x - 12.0, bmin.y - 12.0, trim.z_distal_mm - 4.0),
            Point3::new(bmax.x + 12.0, bmax.y + 12.0, trim.z_proximal_mm + 4.0),
            1.25,
        )
        .unwrap(),
    );

    let cfg = SplintShellConfig::from_forearm_case(
        &case,
        limb_grid.as_ref(),
        SplintMaterial::Petg,
        SplintPattern::DiamondVoronoi,
        42,
    )
    .unwrap();
    let field = OpenLatticeSplintField::new(Arc::clone(&limb_grid), cfg.clone()).unwrap();

    // Verify 6.0 mm solid rim preserves solid shell along distal, proximal, opening, and slot borders
    // at points strictly inside the mid-wall (`d_limb ≈ inner_clearance + 0.5 * wall_thickness`).
    let mid_offset = cfg.inner_clearance_mm + 0.5 * cfg.wall_thickness_mm;
    let probe_palmar_distal = find_wall_point(limb_grid.as_ref(), trim.centerline_xy, 90.0, trim.z_distal_mm + 3.0, mid_offset);
    assert!(
        field.eval(probe_palmar_distal) < -0.5,
        "distal 6.0 mm rim must be solid, got {}",
        field.eval(probe_palmar_distal)
    );
    let probe_palmar_prox = find_wall_point(limb_grid.as_ref(), trim.centerline_xy, 90.0, trim.z_proximal_mm - 3.0, mid_offset);
    assert!(
        field.eval(probe_palmar_prox) < -0.5,
        "proximal 6.0 mm rim must be solid, got {}",
        field.eval(probe_palmar_prox)
    );
    let border_inside_deg = trim.opening_center_azimuth_deg + trim.opening_half_angle_deg + 4.0;
    let probe_border = find_wall_point(
        limb_grid.as_ref(),
        trim.centerline_xy,
        border_inside_deg,
        0.5 * (trim.z_distal_mm + trim.z_proximal_mm),
        mid_offset,
    );
    assert!(
        field.eval(probe_border) < -0.5,
        "dorsal/ulnar 6.0 mm border rim must be solid, got {}",
        field.eval(probe_border)
    );

    // Verify strap slot center is open (> 0) and reinforced boss collar just outside the slot is solid (< 0)
    // and thicker than the nominal shell wall on the outer side without encroaching on the skin side.
    let slot = &cfg.strap_slots[0];
    let slot_pt = Point3::from(slot.center_mm);
    assert!(
        field.eval(slot_pt) > 0.5,
        "Velcro strap slot center must be open void, got {}",
        field.eval(slot_pt)
    );
    let tan_v = slot.tangent_dir();
    let rad_v = slot.radial_dir();
    let tan_na = Vector3::new(tan_v.x, tan_v.y, tan_v.z);
    let rad_na = Vector3::new(rad_v.x, rad_v.y, rad_v.z);
    let boss_outer_pt = slot_pt
        + tan_na * (0.5 * slot.slot_width_mm + 1.8)
        + rad_na * (0.5 * cfg.wall_thickness_mm + 1.0);
    assert!(
        field.eval(boss_outer_pt) < -0.2,
        "reinforced boss collar outside shell must be solid, got {}",
        field.eval(boss_outer_pt)
    );
    let skin_inside_pt = find_wall_point(
        limb_grid.as_ref(),
        trim.centerline_xy,
        slot.azimuth_deg + 4.0,
        slot.center_mm[2],
        -0.6,
    );
    assert!(limb_grid.eval(skin_inside_pt) < 0.0);
    assert!(
        field.eval(skin_inside_pt) > 0.0,
        "reinforced boss must not protrude inward into limb space, got {}",
        field.eval(skin_inside_pt)
    );

    // Confirm MesherJob chunked stepping (WASM-compatible preview workflow) completes cleanly.
    let margin = cfg.mesh_radial_margin_mm();
    let mesh_min = Point3::new(bmin.x - margin, bmin.y - margin, cfg.trim.z_distal_mm - 1.5);
    let mesh_max = Point3::new(bmax.x + margin, bmax.y + margin, cfg.trim.z_proximal_mm + 1.5);
    let mut job = MesherJob::new(
        field.clone(),
        mesh_min,
        mesh_max,
        MesherConfig::with_voxel_size(2.0).unwrap(),
    )
    .unwrap();
    let mut preview_mesh = None;
    let mut steps = 0usize;
    while preview_mesh.is_none() {
        steps += 1;
        match job.step_budget(64).unwrap() {
            MesherStep::InProgress(p) => {
                assert!(p.fraction_complete >= 0.0 && p.fraction_complete <= 1.0);
            }
            MesherStep::Done(m) => preview_mesh = Some(m),
        }
        assert!(steps < 10_000);
    }
    let preview_mesh = preview_mesh.unwrap();
    preview_mesh.ensure_watertight_manifold().unwrap();
    assert!(preview_mesh.signed_volume() > 10_000.0);

    // MesherJob must match op_lattice::mesh_field bit-for-bit on the exact same field.
    let direct_mesh = op_lattice::mesh_field(
        &field,
        mesh_min,
        mesh_max,
        MesherConfig::with_voxel_size(2.0).unwrap(),
    )
    .unwrap();
    assert_eq!(preview_mesh.vertices, direct_mesh.vertices);
    assert_eq!(preview_mesh.faces, direct_mesh.faces);

    // Verify deterministic repeatability of end-to-end build_splint_from_forearm_case at identical seed.
    let preview_a = build_splint_from_forearm_case(
        &case,
        SplintMaterial::Petg,
        SplintPattern::DiamondVoronoi,
        2.0,
        false,
        42,
    )
    .unwrap();
    let preview_b = build_splint_from_forearm_case(
        &case,
        SplintMaterial::Petg,
        SplintPattern::DiamondVoronoi,
        2.0,
        false,
        42,
    )
    .unwrap();
    assert_eq!(preview_a.mesh.vertices, preview_b.mesh.vertices);
    assert_eq!(preview_a.mesh.faces, preview_b.mesh.faces);

    // Also verify Right-side forearm auto-places 4 strap slots cleanly.
    let right_case = generate_forearm_wrist_hand(
        &ForearmConfig {
            side: ForearmSide::Right,
            ..ForearmConfig::default()
        },
        42,
    )
    .unwrap();
    let right_sdf = MeshSdf::try_new(&right_case.mesh).unwrap();
    let right_trim = SplintTrimConfig::from_forearm_case(&right_case).unwrap();
    let right_slots =
        auto_place_dorsal_ulnar_strap_slots(&right_sdf, &right_trim, 3.5, 0.4, 2).unwrap();
    assert_eq!(right_slots.len(), 4);
    let _ = DEFAULT_SPLINT_RIM_WIDTH_MM;
}

fn find_wall_point<F: ScalarField + ?Sized>(
    limb_sdf: &F,
    center_xy: [f64; 2],
    azimuth_deg: f64,
    z: f64,
    radial_offset_mm: f64,
) -> Point3<f64> {
    let rad = azimuth_deg.to_radians();
    let (sa, ca) = rad.sin_cos();
    let mut lo = 0.0;
    let mut hi = 90.0;
    for _ in 0..28 {
        let mid = 0.5 * (lo + hi);
        let v = limb_sdf.eval(Point3::new(center_xy[0] + mid * ca, center_xy[1] + mid * sa, z));
        if v <= 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let r = 0.5 * (lo + hi) + radial_offset_mm;
    Point3::new(center_xy[0] + r * ca, center_xy[1] + r * sa, z)
}

#[test]
fn diamond_voronoi_petg_splint_builds_under_20s_and_passes_zero_support_dfm_and_3mf() {
    let t_total = Instant::now();
    let case = generate_forearm_wrist_hand(&ForearmConfig::default(), 42).unwrap();
    let out = build_splint_from_forearm_case(
        &case,
        SplintMaterial::Petg,
        SplintPattern::DiamondVoronoi,
        DEFAULT_SPLINT_NATIVE_VOXEL_MM,
        true,
        42,
    )
    .expect("DiamondVoronoi PETG splint build + DFM must succeed");

    let total_s = t_total.elapsed().as_secs_f64();
    let report = out.dfm_report.as_ref().expect("DFM report present");
    eprintln!(
        "[DiamondVoronoi PETG] total={total_s:.2} s (build={:.2} s), faces={}, vol={:.1} mm^3, comps={}, overhang_frac={:.4}, max_oh={:.2} deg, min_wall={:.2} mm, thin_frac={:.4}, trapped={}",
        out.elapsed_ms / 1000.0,
        out.mesh.faces.len(),
        report.signed_volume_mm3,
        report.connected_components,
        report.overhang_area_fraction,
        report.max_overhang_deg,
        report.min_wall_thickness_mm,
        report.thin_wall_area_fraction,
        report.trapped_void_voxels,
    );

    assert!(report.passed);
    assert!(report.is_watertight_manifold);
    assert_eq!(report.connected_components, 1);
    assert_eq!(report.trapped_void_voxels, 0);
    assert!(
        report.overhang_area_fraction <= 0.08,
        "DiamondVoronoi overhang > 45 deg fraction {:.4} too high",
        report.overhang_area_fraction
    );

    // Verify explicit strict DFM config with max_overhang_deg = 45.0 passes directly.
    let dfm_cfg = splint_dfm_config(&out.mesh, SplintMaterial::Petg);
    assert!((dfm_cfg.max_overhang_deg - 45.0).abs() < 1e-12);
    validate_fff_part(&out.mesh, &dfm_cfg).expect("strict 45-deg DFM gate");

    // Export .3mf (OrcaSlicer & PrusaSlicer) and verify archive + ISO 10993 / zero-support tags.
    let orca_3mf = export_splint_3mf_bytes(&out.mesh, &out.config, SlicerTarget::OrcaSlicer).unwrap();
    let prusa_3mf =
        export_splint_3mf_bytes(&out.mesh, &out.config, SlicerTarget::PrusaSlicer).unwrap();
    assert!(orca_3mf.starts_with(b"PK\x03\x04"));
    assert!(prusa_3mf.starts_with(b"PK\x03\x04"));
    let orca_text = String::from_utf8_lossy(&orca_3mf);
    assert!(orca_text.contains("op:colorant\">undyed_natural"));
    assert!(orca_text.contains("ISO 10993"));
    assert!(orca_text.contains("PETG"));
    assert!(orca_text.contains("enable_support\" value=\"0\""));

    if !cfg!(debug_assertions) {
        assert!(
            total_s < 20.0,
            "DiamondVoronoi end-to-end splint build + DFM + 3MF took {total_s:.2} s (>= 20 s budget)"
        );
    }
    let _ = Vector3::<f64>::zeros();
}

#[test]
fn gyroid_tpu95a_splint_builds_under_20s_and_passes_zero_support_dfm_and_3mf() {
    let t_total = Instant::now();
    let case = generate_forearm_wrist_hand(
        &ForearmConfig {
            side: ForearmSide::Right,
            ..ForearmConfig::default()
        },
        77,
    )
    .unwrap();
    let out = build_splint_from_forearm_case(
        &case,
        SplintMaterial::Tpu95A,
        SplintPattern::Gyroid,
        DEFAULT_SPLINT_NATIVE_VOXEL_MM,
        true,
        77,
    )
    .expect("Gyroid TPU 95A splint build + DFM must succeed");

    let total_s = t_total.elapsed().as_secs_f64();
    let report = out.dfm_report.as_ref().expect("DFM report present");
    eprintln!(
        "[Gyroid TPU95A Right] total={total_s:.2} s (build={:.2} s), faces={}, vol={:.1} mm^3, comps={}, overhang_frac={:.4}, max_oh={:.2} deg, min_wall={:.2} mm, thin_frac={:.4}, trapped={}",
        out.elapsed_ms / 1000.0,
        out.mesh.faces.len(),
        report.signed_volume_mm3,
        report.connected_components,
        report.overhang_area_fraction,
        report.max_overhang_deg,
        report.min_wall_thickness_mm,
        report.thin_wall_area_fraction,
        report.trapped_void_voxels,
    );

    assert!(report.passed);
    assert!(report.is_watertight_manifold);
    assert_eq!(report.connected_components, 1);
    assert_eq!(report.trapped_void_voxels, 0);

    let tpu_3mf = export_splint_3mf_bytes(&out.mesh, &out.config, SlicerTarget::PrusaSlicer).unwrap();
    assert!(tpu_3mf.starts_with(b"PK\x03\x04"));
    let tpu_text = String::from_utf8_lossy(&tpu_3mf);
    assert!(tpu_text.contains("TPU 95A"));
    assert!(tpu_text.contains("undyed_natural"));
    assert!(tpu_text.contains("support_material\" value=\"0\""));

    if !cfg!(debug_assertions) {
        assert!(
            total_s < 20.0,
            "Gyroid end-to-end splint build + DFM + 3MF took {total_s:.2} s (>= 20 s budget)"
        );
    }
}
