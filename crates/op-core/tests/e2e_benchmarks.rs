#![cfg(not(target_arch = "wasm32"))]
//! Deterministic end-to-end pipeline regression and benchmark suite on `fixtures/synthetic_tt_limb.stl`.
//!
//! Exercises the full clinical O&P pipeline with a fixed `u64` seed:
//! `Load STL -> Scan QA -> Non-Destructive Rectify -> Coupled SDFs -> Macro-FEA Optimize/Blend ->`
//! `0.5 mm Meshing + Rigid Socket -> FFF DFM + Open Drainage + ISO 10328 Gate -> Dual-Part 3MF Export`.

use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use nalgebra::Point3;
use op_core::{
    math3d, read_stl_bytes, IntervalField, LinerSocketInterface, OpResult, ScalarField, Tri,
    TriMesh, Vec3,
};
use op_fem_core::NeoHookeanMaterial;
use op_lattice::{
    generate_gyroid_aligned_vents, mesh_field, verify_liner_socket_clearance, verify_open_drainage,
    BlendedLatticeField, ClinicalLandmarks, ConstantWeights, DrainagePort, HygieneSkinConfig,
    HygieneSkinLiner, MatedEnvelope, MatedLinerField, MatingFeatureConfig, MesherConfig,
    RigidSocketConfig, RigidSocketField, TopologyKind, TopologyWeightField, VentilationConfig,
};
use op_macro_fea::{
    extrude_coupled_liner, optimize_liner_from_load_cases, solve_baseline_uniform_cases,
    ClinicalLoadCasesConfig, OptimizerConfig, OptimizedLinerPlan, RadialExtrusionConfig,
    WinklerConfig, WinklerFoundation,
};
use op_mfg::{
    export_dual_part_3mf, validate_fff_part, FffDfmConfig, LinerMaterialProfile, SlicerTarget,
    SocketMaterialProfile,
};
use op_rectify::{
    apply_recipe, build_coupled_liner_socket_sdfs, default_recipe_for_device,
    generate_transtibial_limb, measure_sdf_circumferences, run_scan_qa, OpRecipe, SdfGrid,
};
use op_rve::{RveTopology, RveTpuTable, TpuFilament};

const E2E_SEED: u64 = 42;
const LINER_THICKNESS_MM: f64 = 6.0;
const SOCKET_WALL_MM: f64 = 4.2;
const NOZZLE_MM: f64 = 0.4;

/// Serializes heavy `rayon`-parallelized release timing benchmarks so libtest's parallel test
/// runner does not oversubscribe CPU cores and skew wall-clock budget assertions.
#[cfg(not(debug_assertions))]
fn acquire_release_bench_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn fixture_stl_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/synthetic_tt_limb.stl")
}

/// Infers canonical transtibial landmarks from an aligned limb mesh's geometry and bounding box.
fn infer_tt_landmarks(mesh: &TriMesh) -> OpResult<(ClinicalLandmarks, BTreeMap<String, Vec3>)> {
    let (bmin, bmax) = mesh.bounds();
    let cx = 0.5 * (bmin.x + bmax.x);
    let cy = 0.5 * (bmin.y + bmax.y);
    let span_x = (bmax.x - bmin.x).max(20.0);
    let span_y = (bmax.y - bmin.y).max(20.0);
    let span_z = (bmax.z - bmin.z).max(40.0);

    let distal_v = mesh
        .vertices
        .iter()
        .copied()
        .min_by(|a, b| a.z.total_cmp(&b.z))
        .unwrap_or(Vec3::new(cx, cy, bmin.z));

    let landmarks = ClinicalLandmarks {
        tibial_crest: Point3::new(cx, bmax.y - 0.12 * span_y, bmin.z + 0.45 * span_z),
        fibular_head: Point3::new(
            bmax.x - 0.14 * span_x,
            cy - 0.05 * span_y,
            bmin.z + 0.72 * span_z,
        ),
        patellar_tendon_bar: Point3::new(cx, bmax.y - 0.10 * span_y, bmin.z + 0.76 * span_z),
        calf_belly: Point3::new(cx, bmin.y + 0.15 * span_y, bmin.z + 0.55 * span_z),
        popliteal: Some(Point3::new(cx, bmin.y + 0.12 * span_y, bmin.z + 0.78 * span_z)),
        distal_end: Some(distal_v.to_point3()),
        patella: Some(Point3::new(cx, bmax.y - 0.08 * span_y, bmin.z + 0.88 * span_z)),
    };
    landmarks.validate()?;

    let mut map = BTreeMap::new();
    map.insert("mpt".to_string(), Vec3::from_point3(landmarks.patellar_tendon_bar));
    map.insert("pt_bar".to_string(), Vec3::from_point3(landmarks.patellar_tendon_bar));
    map.insert("tibial_crest".to_string(), Vec3::from_point3(landmarks.tibial_crest));
    map.insert("fibular_head".to_string(), Vec3::from_point3(landmarks.fibular_head));
    map.insert("calf_belly".to_string(), Vec3::from_point3(landmarks.calf_belly));
    if let Some(p) = landmarks.popliteal {
        map.insert("popliteal".to_string(), Vec3::from_point3(p));
    }
    if let Some(d) = landmarks.distal_end {
        map.insert("distal_end".to_string(), Vec3::from_point3(d));
    }
    Ok((landmarks, map))
}

/// Resamples a watertight limb surface onto a structured 12x16 grid for fast macro-FEA.
fn resample_coarse_limb_mesh(mesh: &TriMesh, limb_sdf: &dyn ScalarField) -> OpResult<TriMesh> {
    let (bmin, bmax) = mesh.bounds();
    let dz = (bmax.z - bmin.z).max(10.0);
    let span_xy = (bmax.x - bmin.x).max(bmax.y - bmin.y).max(20.0);
    let n_rings = 12usize;
    let n_sectors = 16usize;

    let slice_center = |z: f64| -> (f64, f64) {
        let band = (dz / 8.0).max(8.0);
        let mut w_sum = 0.0_f64;
        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        for v in &mesh.vertices {
            let t = (v.z - z) / band;
            let w = (-0.5 * t * t).exp();
            w_sum += w;
            sx += w * v.x;
            sy += w * v.y;
        }
        if w_sum > 1e-12 {
            (sx / w_sum, sy / w_sum)
        } else {
            (0.5 * (bmin.x + bmax.x), 0.5 * (bmin.y + bmax.y))
        }
    };

    let find_z_cap = |cx: f64, cy: f64, z_inside: f64, z_outside: f64| -> f64 {
        let mut lo = z_inside;
        let mut hi = z_outside;
        for _ in 0..18 {
            let mid = 0.5 * (lo + hi);
            if limb_sdf.eval(Point3::new(cx, cy, mid)) <= 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };

    let (cx_bot, cy_bot) = slice_center(bmin.z + 0.08 * dz);
    let (cx_top, cy_top) = slice_center(bmax.z - 0.08 * dz);
    let z_mid = 0.5 * (bmin.z + bmax.z);
    let z_bot = find_z_cap(cx_bot, cy_bot, z_mid, bmin.z - 8.0);
    let z_top = find_z_cap(cx_top, cy_top, z_mid, bmax.z + 8.0);
    let z_span = (z_top - z_bot).max(10.0);

    let mut vertices = Vec::with_capacity(n_rings * n_sectors + 2);
    let distal_idx = 0usize;
    vertices.push(Vec3::new(cx_bot, cy_bot, z_bot));

    for r_idx in 0..n_rings {
        let frac = (r_idx as f64 + 0.8) / (n_rings as f64 + 0.6);
        let z = z_bot + frac * z_span;
        let (cx, cy) = slice_center(z);
        for s_idx in 0..n_sectors {
            let theta = TAU * (s_idx as f64) / (n_sectors as f64);
            let dx = theta.cos();
            let dy = theta.sin();

            let mut r_in = 0.5_f64;
            let mut r_out = 2.0_f64;
            let r_max = span_xy * 1.15;
            while r_out < r_max {
                let v = limb_sdf.eval(Point3::new(cx + r_out * dx, cy + r_out * dy, z));
                if v <= 0.0 {
                    r_in = r_out;
                } else if r_out > r_in + 1.0 && v > 0.0 {
                    break;
                }
                r_out += 3.5;
            }
            for _ in 0..16 {
                let mid = 0.5 * (r_in + r_out);
                if limb_sdf.eval(Point3::new(cx + mid * dx, cy + mid * dy, z)) <= 0.0 {
                    r_in = mid;
                } else {
                    r_out = mid;
                }
            }
            let r_surf = 0.5 * (r_in + r_out);
            vertices.push(Vec3::new(cx + r_surf * dx, cy + r_surf * dy, z));
        }
    }

    let proximal_idx = vertices.len();
    vertices.push(Vec3::new(cx_top, cy_top, z_top));

    let mut faces: Vec<Tri> = Vec::with_capacity(n_rings * n_sectors * 2);
    for s in 0..n_sectors {
        let sn = (s + 1) % n_sectors;
        faces.push([distal_idx, 1 + sn, 1 + s]);
    }
    for r in 0..(n_rings - 1) {
        let row0 = 1 + r * n_sectors;
        let row1 = 1 + (r + 1) * n_sectors;
        for s in 0..n_sectors {
            let sn = (s + 1) % n_sectors;
            faces.push([row0 + s, row0 + sn, row1 + sn]);
            faces.push([row0 + s, row1 + sn, row1 + s]);
        }
    }
    let last_row = 1 + (n_rings - 1) * n_sectors;
    for s in 0..n_sectors {
        let sn = (s + 1) % n_sectors;
        faces.push([last_row + s, last_row + sn, proximal_idx]);
    }

    let coarse = TriMesh::try_new(vertices, faces)?;
    coarse.ensure_watertight_manifold()?;
    Ok(coarse)
}

/// Validates ZIP stored structure and CRC32/filenames for a `.3mf` archive.
fn assert_valid_3mf_zip(bytes: &[u8], expected_config_entry: &str) {
    assert!(bytes.len() >= 22, "3MF ZIP too short");
    assert!(bytes.starts_with(b"PK\x03\x04"), "missing ZIP local header");
    let eocd_off = bytes.len() - 22;
    assert_eq!(
        &bytes[eocd_off..eocd_off + 4],
        b"PK\x05\x06",
        "missing ZIP EOCD"
    );
    let text = String::from_utf8_lossy(bytes);
    assert!(text.contains("[Content_Types].xml"));
    assert!(text.contains("3D/3dmodel.model"));
    assert!(text.contains(expected_config_entry));
    assert!(text.contains("<mesh>"));
}

/// Runs the macro-FEA optimization pass on a coarse radial-extruded Tet4 liner mesh.
fn run_macro_fea_optimization(
    rectified_mesh: &TriMesh,
    limb_sdf: &dyn ScalarField,
    landmarks: &ClinicalLandmarks,
    iface: &LinerSocketInterface,
    seed: u64,
) -> OpResult<(OptimizedLinerPlan, f64)> {
    let coarse_limb = resample_coarse_limb_mesh(rectified_mesh, limb_sdf)?;
    let fea_coupled = build_coupled_liner_socket_sdfs(&coarse_limb, LINER_THICKNESS_MM, iface)?;
    let liner_fem = extrude_coupled_liner(
        &fea_coupled,
        &RadialExtrusionConfig {
            num_layers: 2,
            proximal_trim_z_mm: Some(5.0),
            ..Default::default()
        },
    )?;

    let winkler = WinklerFoundation::from_landmarks(&liner_fem, landmarks, &WinklerConfig::default())?;
    let baseline_mat = NeoHookeanMaterial::new(
        TpuFilament::Tpu85A.base_youngs_modulus_mpa(),
        TpuFilament::Tpu85A.base_poissons_ratio(),
    )?;

    let mut load_cfg = ClinicalLoadCasesConfig::default();
    load_cfg.stance.calibration_iterations = 6;
    let baseline = solve_baseline_uniform_cases(
        &liner_fem,
        baseline_mat,
        &winkler,
        Arc::new(fea_coupled.socket_inner_sdf.clone()),
        &load_cfg,
        seed,
    )?;
    let load_cases_secs = baseline.total_solve_time_secs;

    let mut opt_cfg = OptimizerConfig::default();
    opt_cfg.filament = TpuFilament::Tpu85A;
    opt_cfg.min_relative_density = 0.28;
    opt_cfg.blend_spec.min_relative_density = 0.28;
    opt_cfg.verify_volume_swing = true;

    let plan = optimize_liner_from_load_cases(
        &liner_fem,
        &winkler,
        Arc::new(fea_coupled.socket_inner_sdf.clone()),
        baseline,
        &load_cfg,
        &opt_cfg,
        seed,
    )?;
    Ok((plan, load_cases_secs))
}

#[test]
fn e2e_synthetic_tt_limb_pipeline_and_determinism() {
    #[cfg(not(debug_assertions))]
    let _bench_guard = acquire_release_bench_lock();
    // 1. Load deterministic synthetic_tt_limb.stl fixture and verify parity with seed=42 generator.
    let stl_path = fixture_stl_path();
    let stl_bytes = std::fs::read(&stl_path).unwrap_or_else(|e| {
        panic!("missing fixture {}: {e}", stl_path.display());
    });
    let raw_mesh = read_stl_bytes(&stl_bytes, 1e-4).expect("valid binary STL fixture");
    raw_mesh
        .ensure_watertight_manifold()
        .expect("fixture STL must be watertight manifold");

    let expected =
        generate_transtibial_limb(160.0, 52.0, 34.0, 35.0, false, false, 24, 32, E2E_SEED)
            .expect("seed=42 synthetic TT limb");
    assert_eq!(raw_mesh.vertices.len(), expected.mesh.vertices.len());
    assert_eq!(raw_mesh.faces.len(), expected.mesh.faces.len());
    let vol_diff = (raw_mesh.signed_volume() - expected.mesh.signed_volume()).abs();
    assert!(
        vol_diff < 1.0,
        "STL fixture volume diverged from seed={E2E_SEED} generator by {vol_diff:.4} mm^3"
    );
    let max_stl_err = raw_mesh
        .vertices
        .iter()
        .map(|&v| {
            let idx = expected.mesh.nearest_vertex(v);
            math3d::v_dist(v, expected.mesh.vertices[idx])
        })
        .fold(0.0_f64, f64::max);
    assert!(
        max_stl_err < 1e-3,
        "STL fixture diverged from seed={E2E_SEED} generator by {max_stl_err:.6} mm"
    );

    // 2. Stage 1 Scan QA on the raw STL.
    let (aligned, qa) = run_scan_qa(&raw_mesh, None, None).expect("Scan QA succeeds");
    assert_eq!(qa.status, "PASS", "Scan QA errors: {:?}", qa.errors);
    assert!(qa.errors.is_empty());
    assert!(qa.slices.len() >= 5, "expected >= 5 circumference slices");
    aligned.ensure_watertight_manifold().unwrap();

    // 3. Non-destructive rectification + JSON round-trip + < 1e-5 mm modifier reversibility check.
    let (landmarks, lm_map) = infer_tt_landmarks(&aligned).expect("infer landmarks");
    let mut recipe = default_recipe_for_device("tt", &lm_map);
    recipe.liner_thickness_mm = 0.0;

    let recipe_json = recipe.to_json_pretty().expect("serialize recipe");
    let decoded_recipe = OpRecipe::from_json(&recipe_json).expect("deserialize recipe");
    let rectified = apply_recipe(&aligned, &decoded_recipe).expect("apply TT recipe");
    rectified.rectified_mesh.ensure_watertight_manifold().unwrap();

    let mut reverted_recipe = decoded_recipe.clone();
    reverted_recipe.operations.clear();
    let baseline_rect = apply_recipe(&aligned, &reverted_recipe).expect("baseline recipe");
    let rt_err = baseline_rect
        .rectified_mesh
        .vertices
        .iter()
        .zip(&aligned.vertices)
        .map(|(&a, &b)| math3d::v_dist(a, b))
        .fold(0.0_f64, f64::max);
    assert!(
        rt_err < 1e-5,
        "rectification modifier round-trip error {rt_err} mm >= 1e-5 mm"
    );

    // 4. Coupled 1-Lipschitz SDFs & 10 mm circumference slice validation.
    let iface = LinerSocketInterface::default();
    iface.validate().expect("default interface validates");
    let coupled = build_coupled_liner_socket_sdfs(
        &rectified.rectified_mesh,
        LINER_THICKNESS_MM,
        &iface,
    )
    .expect("coupled liner/socket SDFs");
    let (bmin, bmax) = coupled.limb_sdf.bounds();
    let sdf_slices = measure_sdf_circumferences(
        &*coupled.limb_sdf,
        bmin,
        bmax,
        bmax.z - 15.0,
        10.0,
        120.0,
        2.0,
    )
    .expect("10 mm SDF circumferences");
    assert!(sdf_slices.len() >= 8);
    assert!(sdf_slices.iter().all(|s| s.taut_circumference_mm > 60.0));

    // 5. Verify pre-baked RVE lookup latency (< 1 us/query) and run Macro-FEA optimizer.
    let rve_table = RveTpuTable::embedded().expect("embedded RVE lookup table");
    let t_rve = Instant::now();
    let mut rve_acc = 0.0_f64;
    for i in 0..2000usize {
        let rho = 0.15 + 0.45 * ((i % 100) as f64 / 99.0);
        let q = rve_table
            .query(RveTopology::Gyroid, rho, TpuFilament::Tpu85A)
            .expect("RVE lookup");
        rve_acc += q.e_axial;
    }
    let ns_per_query = t_rve.elapsed().as_nanos() as f64 / 2000.0;
    assert!(rve_acc.is_finite() && ns_per_query < 1000.0, "RVE query took {ns_per_query:.1} ns >= 1000 ns");

    let (fea_plan, load_cases_secs) = run_macro_fea_optimization(
        &rectified.rectified_mesh,
        &*coupled.limb_sdf,
        &landmarks,
        &iface,
        E2E_SEED,
    )
    .expect("macro-FEA optimization succeeds");
    println!(
        "[E2E macro-FEA] load_cases={load_cases_secs:.2}s, peak_reduction={:.1}%",
        fea_plan.peak_pressure_reduction_fraction * 100.0
    );
    if !cfg!(debug_assertions) {
        assert!(
            load_cases_secs < 15.0,
            "clinical load cases exceeded 15 s budget: {load_cases_secs:.2}s"
        );
    }
    assert!(
        fea_plan.peak_pressure_reduction_fraction >= 0.20,
        "expected >= 20% peak contact pressure reduction, got {:.1}%",
        fea_plan.peak_pressure_reduction_fraction * 100.0
    );
    let opt_gain = fea_plan
        .optimized_volume_gain
        .as_ref()
        .expect("post-optimization +5% volume-gain verification");
    assert!(opt_gain.solution.min_jacobian > 0.0);
    assert!(!opt_gain.solution.has_negative_pivot && opt_gain.solution.min_tangent_pivot > 0.0);

    // 6. Verify FEA-driven multi-topology BlendedLatticeField across all clinical zones,
    //    then build & mesh the washable Gyroid-core liner (driven by FEA-optimized density)
    //    + MatedLinerField + RigidSocketField.
    let blended_multi = fea_plan
        .build_blended_lattice()
        .expect("multi-topology FEA blended lattice");
    for probe in [
        landmarks.tibial_crest,
        landmarks.fibular_head,
        landmarks.patellar_tendon_bar,
        landmarks.calf_belly,
    ] {
        let probe_val = blended_multi.try_eval(probe).expect("blended try_eval");
        let (probe_lo, probe_hi) = blended_multi
            .try_eval_interval(
                probe - nalgebra::Vector3::new(3.0, 3.0, 3.0),
                probe + nalgebra::Vector3::new(3.0, 3.0, 3.0),
            )
            .expect("blended try_eval_interval");
        assert!(probe_lo <= probe_val + 1e-9 && probe_val <= probe_hi + 1e-9);
    }

    let mut blend_spec = fea_plan.config.blend_spec;
    blend_spec.min_relative_density = fea_plan.config.min_relative_density;
    blend_spec.max_relative_density = fea_plan.config.max_relative_density;
    let gyroid_weights: Arc<dyn TopologyWeightField> =
        Arc::new(ConstantWeights::pure(TopologyKind::Gyroid));
    let density: Arc<dyn IntervalField> = Arc::new(fea_plan.density_field().clone());
    let liner_lattice =
        BlendedLatticeField::new(blend_spec, gyroid_weights, density).expect("FEA density gyroid");

    let distal_apex = landmarks.distal_end.unwrap();
    let proximal_trim_z = 15.0_f64.min(bmax.z - 8.0);
    let patch_z_min = distal_apex.z - 12.0;
    let patch_z_max = distal_apex.z + 31.7;
    let patch_min = Point3::new(bmin.x - 8.0, bmin.y - 8.0, patch_z_min);
    let patch_max = Point3::new(bmax.x + 8.0, bmax.y + 8.0, patch_z_max);
    let patch_grid = Arc::new(
        SdfGrid::from_field(
            &*coupled.limb_sdf,
            Point3::new(patch_min.x - 4.0, patch_min.y - 4.0, patch_min.z - 4.0),
            Point3::new(patch_max.x + 4.0, patch_max.y + 4.0, patch_max.z + 4.0),
            2.0,
        )
        .expect("patch SdfGrid"),
    );

    let central_drain = DrainagePort::new(
        Point3::new(distal_apex.x, distal_apex.y, distal_apex.z + LINER_THICKNESS_MM + 8.0),
        Point3::new(distal_apex.x, distal_apex.y, distal_apex.z - LINER_THICKNESS_MM - 10.0),
        3.5,
    )
    .expect("central distal drain");
    let mut skin_cfg = HygieneSkinConfig::membrane_with_distal_ports(distal_apex, LINER_THICKNESS_MM)
        .unwrap()
        .with_drainage_ports(vec![central_drain])
        .unwrap()
        .with_skin_thicknesses(1.2, 1.2)
        .unwrap()
        .with_z_bounds(patch_z_min, patch_z_max)
        .unwrap();
    skin_cfg.skin_fillet_mm = 1.15;
    let hygiene = HygieneSkinLiner::new(
        Arc::clone(&patch_grid),
        liner_lattice,
        skin_cfg.clone(),
    )
    .expect("hygiene liner");

    // Verify open drainage on the FEA-blended washable liner.
    let drain_report = verify_open_drainage(
        &hygiene,
        &*patch_grid,
        LINER_THICKNESS_MM,
        &skin_cfg.drainage_ports,
        patch_min,
        patch_max,
        0.7,
    )
    .expect("open drainage check");
    assert_eq!(drain_report.trapped_void_voxels, 0);

    let mating_cfg = MatingFeatureConfig::for_limb_bounds(
        iface,
        LINER_THICKNESS_MM,
        distal_apex,
        proximal_trim_z,
    )
    .unwrap();
    let mated_liner = MatedLinerField::new(hygiene, mating_cfg.clone()).expect("mated liner");

    // 0.5 mm native high-res meshing of the FEA-optimized TPU liner patch.
    let t_mesh = Instant::now();
    let liner_mesh = mesh_field(
        &mated_liner,
        patch_min,
        patch_max,
        MesherConfig::native_high_res(),
    )
    .expect("0.5 mm liner meshing succeeds");
    let mesh_secs = t_mesh.elapsed().as_secs_f64();
    println!(
        "[E2E 0.5mm liner mesh] {} verts, {} tris in {:.2}s",
        liner_mesh.vertices.len(),
        liner_mesh.faces.len(),
        mesh_secs
    );
    if !cfg!(debug_assertions) {
        assert!(
            mesh_secs < 30.0,
            "0.5 mm liner meshing took {mesh_secs:.2}s >= 30s budget"
        );
    }
    liner_mesh.ensure_watertight_manifold().unwrap();
    assert!(liner_mesh.signed_volume() > 0.0);
    assert_eq!(liner_mesh.connected_components().len(), 1);

    // Rigid outer socket with ISO 4-hole European pyramid mount & Gyroid-aligned vents.
    let limb_grid = Arc::new(coupled.sample_limb_grid(18.0, 2.5).expect("full limb grid"));
    let socket_inner =
        MatedEnvelope::socket_inner(Arc::clone(&limb_grid), &mating_cfg).expect("socket_inner");
    let vents = generate_gyroid_aligned_vents(
        &socket_inner,
        fea_plan.weights_field(),
        SOCKET_WALL_MM,
        &mating_cfg,
        &VentilationConfig::default(),
        proximal_trim_z,
    )
    .expect("gyroid-aligned vents");
    let socket_cfg = RigidSocketConfig::new(mating_cfg.clone(), proximal_trim_z)
        .unwrap()
        .with_wall_thickness(SOCKET_WALL_MM)
        .unwrap()
        .with_vent_ports(vents)
        .unwrap();
    let boss_pad = socket_cfg.pyramid_mount.boss_radius_mm + 4.0;
    let socket_pad = LINER_THICKNESS_MM
        + iface.nominal_radial_clearance_mm
        + SOCKET_WALL_MM
        + 6.0;
    let socket_field = RigidSocketField::new(Arc::clone(&limb_grid), socket_cfg).unwrap();
    let sock_min = Point3::new(
        (bmin.x - socket_pad).min(distal_apex.x - boss_pad),
        (bmin.y - socket_pad).min(distal_apex.y - boss_pad),
        socket_field.z_mount_bottom_mm() - 4.0,
    );
    let sock_max = Point3::new(
        (bmax.x + socket_pad).max(distal_apex.x + boss_pad),
        (bmax.y + socket_pad).max(distal_apex.y + boss_pad),
        proximal_trim_z + 2.0,
    );
    let socket_mesh = mesh_field(
        &socket_field,
        sock_min,
        sock_max,
        MesherConfig::with_voxel_size(1.8).unwrap(),
    )
    .expect("rigid socket mesh");
    socket_mesh.ensure_watertight_manifold().unwrap();
    assert_eq!(socket_mesh.connected_components().len(), 1);

    verify_liner_socket_clearance(
        &liner_mesh,
        &socket_inner,
        &mating_cfg,
        MatingFeatureConfig::MIN_CLEARANCE_MM - 0.10,
    )
    .expect("liner-socket mating clearance");

    // 7. FFF DFM + Open Drainage + ISO 10328 Distal Wall Gatekeeper.
    let liner_dfm = validate_fff_part(&liner_mesh, &FffDfmConfig::for_tpu_liner(NOZZLE_MM))
        .expect("TPU liner passes FFF DFM");
    assert!(liner_dfm.passed);
    assert_eq!(liner_dfm.trapped_void_voxels, 0);

    let socket_dfm = validate_fff_part(&socket_mesh, &FffDfmConfig::for_rigid_socket(NOZZLE_MM))
        .expect("Rigid socket passes FFF DFM + ISO 10328");
    assert!(socket_dfm.passed);
    assert!(socket_dfm.min_distal_wall_mm.unwrap_or(0.0) >= 3.5);

    // 8. Dual-Part Slicer-Ready 3MF Export & Determinism Check.
    let bundle_a = export_dual_part_3mf(
        &liner_mesh,
        &socket_mesh,
        SlicerTarget::OrcaSlicer,
        LinerMaterialProfile::Tpu85A,
        SocketMaterialProfile::Petg,
        NOZZLE_MM,
    )
    .expect("dual-part OrcaSlicer 3MF export");
    assert_eq!(bundle_a.liner_filename, "patient_liner_tpu.3mf");
    assert_eq!(bundle_a.socket_filename, "patient_socket_rigid.3mf");
    assert_valid_3mf_zip(&bundle_a.liner_3mf_bytes, "Metadata/model_settings.config");
    assert_valid_3mf_zip(&bundle_a.socket_3mf_bytes, "Metadata/model_settings.config");

    // Re-run deterministic meshing + DFM + 3MF export with the same inputs and verify identical bytes.
    let liner_mesh_repeat = mesh_field(
        &mated_liner,
        patch_min,
        patch_max,
        MesherConfig::native_high_res(),
    )
    .expect("repeat 0.5 mm liner mesh");
    assert_eq!(liner_mesh, liner_mesh_repeat);

    let bundle_b = export_dual_part_3mf(
        &liner_mesh_repeat,
        &socket_mesh,
        SlicerTarget::OrcaSlicer,
        LinerMaterialProfile::Tpu85A,
        SocketMaterialProfile::Petg,
        NOZZLE_MM,
    )
    .expect("repeat dual-part 3MF");
    assert_eq!(bundle_a, bundle_b);
}

#[test]
#[ignore = "Full-limb 0.5 mm meshing timing benchmark: cargo test -p op-core --test e2e_benchmarks --release -- --ignored --nocapture"]
fn bench_e2e_full_synthetic_tt_limb_05mm_meshing() {
    let stl_bytes = std::fs::read(fixture_stl_path()).expect("read synthetic_tt_limb.stl");
    let raw_mesh = read_stl_bytes(&stl_bytes, 1e-4).expect("parse STL");
    let (aligned, qa) = run_scan_qa(&raw_mesh, None, None).expect("Scan QA");
    assert_eq!(qa.status, "PASS");

    let (landmarks, lm_map) = infer_tt_landmarks(&aligned).expect("landmarks");
    let recipe = default_recipe_for_device("tt", &lm_map);
    let rectified = apply_recipe(&aligned, &recipe).expect("rectify");

    let iface = LinerSocketInterface::default();
    let coupled =
        build_coupled_liner_socket_sdfs(&rectified.rectified_mesh, LINER_THICKNESS_MM, &iface)
            .expect("coupled SDFs");
    let limb_grid = Arc::new(coupled.sample_limb_grid(10.0, 2.0).expect("limb SdfGrid"));
    let distal_apex = landmarks.distal_end.unwrap();
    let (bmin, bmax) = coupled.limb_sdf.bounds();
    let z_max = 15.0_f64.min(bmax.z - 5.0);

    let skin_cfg = HygieneSkinConfig::membrane_with_distal_ports(distal_apex, LINER_THICKNESS_MM)
        .unwrap()
        .with_z_bounds(distal_apex.z - 12.0, z_max)
        .unwrap();
    let heuristic = op_lattice::ClinicalHeuristicField::from_landmarks(landmarks).unwrap();
    let blended = heuristic.build_blended_lattice().unwrap();
    let liner = HygieneSkinLiner::new(limb_grid, blended, skin_cfg).unwrap();

    let full_min = Point3::new(bmin.x - 8.0, bmin.y - 8.0, distal_apex.z - 12.0);
    let full_max = Point3::new(bmax.x + 8.0, bmax.y + 8.0, z_max);

    let t0 = Instant::now();
    let full_mesh = mesh_field(&liner, full_min, full_max, MesherConfig::native_high_res())
        .expect("full limb 0.5 mm liner mesh");
    let elapsed_secs = t0.elapsed().as_secs_f64();
    println!(
        "[E2E full-limb 0.5 mm benchmark] {} verts, {} faces in {:.3}s",
        full_mesh.vertices.len(),
        full_mesh.faces.len(),
        elapsed_secs
    );
    assert!(
        elapsed_secs < 30.0,
        "full synthetic TT liner 0.5 mm meshing took {elapsed_secs:.3}s >= 30s budget"
    );
    full_mesh.ensure_watertight_manifold().unwrap();
}

// ============================================================================
// Iteration 2 Acceptance & Regression Gates (M1 - M6)
// ============================================================================

/// M1: Closed hollow sphere fails with `OpError::TrappedVoidDetected`, while Gyroid and
/// OffsetDiamond TT liners pass `0.5 mm` sparse flood-fill + hydraulic pore (`>= 2.0 mm`) in `< 5 s`
/// release, and undyed ISO 10993 profile metadata is embedded into `.3mf`.
#[test]
fn e2e_m1_sparse_flushability_and_iso10993_profiles() {
    #[cfg(not(debug_assertions))]
    let _bench_guard = acquire_release_bench_lock();
    use op_core::{band_interval, eval_lipschitz_interval, validate_aabb, ConstantField, OpError};
    use op_lattice::BlendLatticeSpec;
    use op_mfg::{validate_sdf_flushability, FlushabilityConfig, PigmentPolicy, PrintProfileMetadata};

    struct ClosedHollowSphere {
        r_inner_mm: f64,
        r_outer_mm: f64,
    }
    impl ScalarField for ClosedHollowSphere {
        fn eval(&self, p: Point3<f64>) -> f64 {
            let r = p.coords.norm();
            let mid = 0.5 * (self.r_inner_mm + self.r_outer_mm);
            let half_t = 0.5 * (self.r_outer_mm - self.r_inner_mm);
            (r - mid).abs() - half_t
        }
    }
    impl IntervalField for ClosedHollowSphere {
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
            eval_lipschitz_interval(self, min, max, 1.0)
        }
    }

    // 1. Closed hollow sphere must trigger OpError::TrappedVoidDetected.
    let hollow = ClosedHollowSphere {
        r_inner_mm: 12.0,
        r_outer_mm: 18.0,
    };
    let sphere_limb = OriginSphereLimb { radius_mm: 12.0 };
    let sphere_cfg = FlushabilityConfig::new(
        Point3::new(-22.0, -22.0, -22.0),
        Point3::new(22.0, 22.0, 22.0),
        LINER_THICKNESS_MM,
    )
    .expect("sphere flushability config");
    let err = validate_sdf_flushability(&hollow, &sphere_limb, &sphere_cfg)
        .expect_err("closed hollow sphere must fail sparse hygiene gate");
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

    // 2. Standard Gyroid & OffsetDiamond TT liners pass 0.5 mm sparse validation in < 5 s release.
    let tt = generate_transtibial_limb(160.0, 52.0, 34.0, 35.0, false, false, 24, 32, E2E_SEED)
        .expect("seed=42 TT limb");
    let iface = LinerSocketInterface::default();
    let coupled =
        build_coupled_liner_socket_sdfs(&tt.mesh, LINER_THICKNESS_MM, &iface).expect("coupled");
    let limb_grid = coupled.sample_limb_grid(10.0, 2.0).expect("sampled TT grid");
    let distal_apex = tt.landmark_coords["distal_end"].to_point3();
    let (bmin, bmax) = coupled.limb_sdf.bounds();
    let bounds_min = Point3::new(bmin.x - 8.0, bmin.y - 8.0, distal_apex.z - 12.0);
    let bounds_max = Point3::new(bmax.x + 8.0, bmax.y + 8.0, 15.0);
    let flush_cfg =
        FlushabilityConfig::new(bounds_min, bounds_max, LINER_THICKNESS_MM).expect("flush cfg");

    for (topology, open_channel) in [
        (TopologyKind::Gyroid, false),
        (TopologyKind::Gyroid, true),
        (TopologyKind::OffsetDiamond, false),
        (TopologyKind::OffsetDiamond, true),
    ] {
        let skin_cfg = if open_channel {
            HygieneSkinConfig::open_channel_with_distal_ports(distal_apex, LINER_THICKNESS_MM)
                .unwrap()
        } else {
            HygieneSkinConfig::membrane_with_distal_ports(distal_apex, LINER_THICKNESS_MM).unwrap()
        }
        .with_z_bounds(bounds_min.z, bounds_max.z)
        .unwrap();

        let lattice = BlendedLatticeField::new(
            BlendLatticeSpec::default(),
            ConstantWeights::pure(topology),
            ConstantField::new(0.30).unwrap(),
        )
        .unwrap();
        let liner = HygieneSkinLiner::new(limb_grid.clone(), lattice, skin_cfg).unwrap();

        let report = validate_sdf_flushability(&liner, &limb_grid, &flush_cfg)
            .expect("TT liner sparse 0.5 mm flushability must pass");
        println!(
            "[E2E M1 {topology:?} open_channel={open_channel}] {:.1} ms, min_pore={:.2} mm, flushable={:.3}",
            report.elapsed_ms, report.min_channel_diameter_mm, report.flushable_void_fraction
        );
        assert_eq!(report.trapped_void_voxels, 0);
        assert_eq!(report.trapped_components, 0);
        assert!(report.min_channel_diameter_mm >= 2.0);
        assert!(report.flushable_void_fraction >= 0.85);
        if !cfg!(debug_assertions) {
            assert!(
                report.elapsed_ms < 5000.0,
                "M1 {topology:?} (open_channel={open_channel}) took {:.1} ms >= 5000 ms",
                report.elapsed_ms
            );
        }
    }

    // 3. Undyed ISO 10993 skin-safe TPU profile metadata & .3mf embedding.
    let profile = PrintProfileMetadata::for_tpu_liner(LinerMaterialProfile::Tpu85A, NOZZLE_MM)
        .expect("skin-safe TPU profile");
    assert_eq!(profile.pigment_policy, PigmentPolicy::UndyedNatural);
    assert!(profile
        .biocompatibility_standard
        .as_deref()
        .unwrap_or("")
        .contains("ISO 10993"));
    let liner_3mf =
        op_mfg::export_part_3mf_bytes(&tt.mesh, None, SlicerTarget::OrcaSlicer, &profile)
            .expect("export skin-safe TPU 3MF");
    assert_valid_3mf_zip(&liner_3mf, "Metadata/model_settings.config");
    let liner_3mf_text = String::from_utf8_lossy(&liner_3mf);
    assert!(liner_3mf_text.contains("op:colorant\">undyed_natural<"));
    assert!(liner_3mf_text.contains("op:biocompatibility\">ISO 10993"));
}

/// M2: Comfort brim exhibits C2-continuous smoothstep5 density gradient, boosts flexion-sector
/// compliance, and passes `op-mfg` overhang DFM strictly `<= 45°`.
#[test]
fn e2e_m2_comfort_brim_gradient_and_overhang_dfm() {
    #[cfg(not(debug_assertions))]
    let _bench_guard = acquire_release_bench_lock();
    use op_core::ConstantField;
    use op_lattice::bridge::{AxialZSlab, IntervalIntersection};
    use op_lattice::comfort_brim::{
        ComfortBrimDensityField, ComfortBrimEnvelope, ComfortBrimTopologyWeights,
        MAX_BRIM_FLARE_ANGLE_DEG,
    };
    use op_rectify::{BrimDistanceField, BrimTargetTopology, ComfortBrimSpec, FlexionSectorTag, TrimlineCurve};

    let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 36, 56, 99)
        .expect("synthetic TT limb");
    let iface = LinerSocketInterface::default();
    let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, LINER_THICKNESS_MM, &iface).unwrap();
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

    // 1. C2 smoothstep5 gradient bound check along Z across all quadrants.
    let base_rho = 0.48;
    let density =
        ComfortBrimDensityField::new(ConstantField::new(base_rho).unwrap(), brim.clone()).unwrap();
    let max_grad_bound = density.max_smoothstep_axial_gradient_bound(base_rho);
    let step_z = 0.25;
    let max_d2_bound = 5.8 * (base_rho - 0.18) / (22.0 * 22.0) * step_z;
    for (x, y) in [(50.0, 0.0), (0.0, 50.0), (-50.0, 0.0), (0.0, -50.0)] {
        let z_trim = brim.trimline().eval_xy(x, y);
        let mut vals = Vec::new();
        let mut z = z_trim - 27.0;
        while z <= z_trim + 5.0 + 1e-9 {
            vals.push(density.eval(Point3::new(x, y, z)));
            z += step_z;
        }
        for w in vals.windows(2) {
            let grad = ((w[1] - w[0]) / step_z).abs();
            assert!(
                grad <= max_grad_bound + 1e-6,
                "brim axial gradient {grad:.6} > {max_grad_bound:.6}"
            );
        }
        for w in vals.windows(3) {
            let d1_a = (w[1] - w[0]) / step_z;
            let d1_b = (w[2] - w[1]) / step_z;
            assert!(
                (d1_b - d1_a).abs() <= max_d2_bound + 1e-4,
                "non-C2 slope jump {}",
                (d1_b - d1_a).abs()
            );
        }
    }

    // 2. Flexion sector compliance boost (posterior popliteal > anterior at mid-band).
    let weights =
        ComfortBrimTopologyWeights::new(ConstantWeights::pure(TopologyKind::OffsetDiamond), brim.clone())
            .unwrap();
    let z_post = brim.trimline().eval_xy(0.0, -48.0) - 11.0;
    let z_ant = brim.trimline().eval_xy(0.0, 48.0) - 11.0;
    let w_post = weights.eval_weights(Point3::new(0.0, -48.0, z_post));
    let w_ant = weights.eval_weights(Point3::new(0.0, 48.0, z_ant));
    assert!(w_post[2] > w_ant[2] + 0.15);

    // 3. Outward flare <= 42 deg and op-mfg FFF DFM overhang <= 45 deg.
    let env = ComfortBrimEnvelope::new(limb_grid, brim.clone(), LINER_THICKNESS_MM).unwrap();
    assert!(env.max_flare_slope_deg() <= MAX_BRIM_FLARE_ANGLE_DEG);
    let z_bot = brim.trimline().global_min_z_mm - 26.0;
    let z_top = brim.trimline().global_max_z_mm + 4.0;
    let cropped = IntervalIntersection::new(env, AxialZSlab::new(z_bot, z_top).unwrap());
    let (bmin, bmax) = coupled.limb_sdf.bounds();
    let brim_mesh = mesh_field(
        &cropped,
        Point3::new(bmin.x - 14.0, bmin.y - 14.0, z_bot - 1.5),
        Point3::new(bmax.x + 14.0, bmax.y + 14.0, z_top),
        MesherConfig::with_voxel_size(0.9).unwrap(),
    )
    .expect("mesh comfort brim envelope");
    brim_mesh.ensure_watertight_manifold().unwrap();

    let mut dfm_cfg = FffDfmConfig::for_tpu_liner(NOZZLE_MM);
    dfm_cfg.check_open_drainage = false;
    dfm_cfg.max_overhang_deg = 45.0;
    dfm_cfg.max_overhang_fraction = 0.005;
    dfm_cfg.bed_contact_tol_mm = 1.0;
    let report = validate_fff_part(&brim_mesh, &dfm_cfg).expect("comfort brim passes DFM");
    assert!(report.passed);
    assert_eq!(report.overhang_triangle_count, 0);
    assert!(report.max_overhang_deg <= 45.0);
}

/// M3: Targeted `1 / 2 / 3 mm` embossed snap-in volume shims conform within `<= 0.1 mm`, pass
/// `0.4 mm`-nozzle label readability and `PartRole::VolumeShim` DFM, and export a deterministic
/// single-plate `.3mf` archive.
#[test]
fn e2e_m3_volume_shim_kit_emboss_and_batch_plate_3mf() {
    #[cfg(not(debug_assertions))]
    let _bench_guard = acquire_release_bench_lock();
    use op_lattice::emboss::{verify_embossed_shim, EmbossLabelConfig};
    use op_lattice::shims::{
        build_embossed_volume_shim_kit, verify_shim_conformance, VolumeShimConfig,
        MIN_KEY_CLEARANCE_MM,
    };
    use op_mfg::{
        export_batch_plate_3mf_bytes, orient_shim_for_print_plate, pack_parts_on_plate,
        BatchPlatePart, PartRole, PrintProfileMetadata,
    };
    use op_rectify::{extract_pressure_tolerant_patch, PatchSelection};

    let tt = generate_transtibial_limb(175.0, 54.0, 34.0, 35.0, false, true, 16, 24, 77).unwrap();
    let iface = LinerSocketInterface::default();
    let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, LINER_THICKNESS_MM, &iface).unwrap();

    let patch = extract_pressure_tolerant_patch(
        &tt.mesh,
        &PatchSelection::LandmarkRegion {
            center_mm: Vec3::new(0.0, -45.0, -75.0),
            radius_mm: 17.5,
            z_bounds: Some([-91.0, -59.0]),
        },
    )
    .unwrap();

    let kit = build_embossed_volume_shim_kit(
        coupled.liner_outer_sdf(),
        &patch,
        VolumeShimConfig::default(),
        EmbossLabelConfig::default(),
    )
    .unwrap();
    let mesh_cfg = kit.shim_1mm().suggested_mesher_config().unwrap();
    let dfm_cfg = FffDfmConfig::for_volume_shim(NOZZLE_MM, 0.2);
    assert_eq!(dfm_cfg.role, PartRole::VolumeShim);

    let expected_labels = ["1mm", "2mm", "3mm"];
    let mut batch_parts = Vec::with_capacity(3);
    let mut prev_vol = 0.0_f64;

    for (shim, label) in kit.shims.iter().zip(expected_labels.iter()) {
        let (bmin, bmax) = shim.suggested_bounds().unwrap();
        let mesh = mesh_field(shim, bmin, bmax, mesh_cfg).expect("mesh embossed shim");
        let conf = verify_shim_conformance::<_, op_core::ConstantField>(
            &mesh,
            shim,
            None,
            0.10,
            MIN_KEY_CLEARANCE_MM,
        )
        .expect("shim conformance <= 0.1 mm");
        assert_eq!(conf.connected_components, 1);
        assert!(conf.max_liner_gap_error_mm <= 0.10);
        assert!(conf.max_outer_thickness_error_mm <= 0.10);

        let emboss_rep = verify_embossed_shim(&mesh, shim, NOZZLE_MM, [0.4, 0.6])
            .expect("0.4 mm nozzle embossed label readability");
        assert_eq!(emboss_rep.label, *label);
        assert!(emboss_rep.stroke_width_mm >= 0.8);
        assert!(emboss_rep.max_relief_mm >= 0.4 && emboss_rep.max_relief_mm <= 0.6);

        let vol = mesh.signed_volume();
        assert!(vol > prev_vol);
        prev_vol = vol;

        let oriented = orient_shim_for_print_plate(&mesh, &patch).expect("orient shim");
        let dfm = validate_fff_part(&oriented, &dfm_cfg).expect("oriented shim passes VolumeShim DFM");
        assert!(dfm.passed);
        batch_parts.push(BatchPlatePart::new(format!("shim_{label}"), oriented).unwrap());
    }

    let plate_size = [220.0, 220.0];
    let gap_mm = 6.0;
    let packed = pack_parts_on_plate(&batch_parts, plate_size, gap_mm).expect("pack 3 shims");
    assert_eq!(packed.len(), 3);
    for p in &packed {
        assert!(p.bbox_min_mm[2].abs() < 1e-12);
        assert!(p.bbox_max_mm[0] <= plate_size[0] + 1e-9);
        assert!(p.bbox_max_mm[1] <= plate_size[1] + 1e-9);
    }

    let profile = PrintProfileMetadata::for_volume_shim(LinerMaterialProfile::Tpu95A, NOZZLE_MM, 0.2)
        .expect("volume shim profile");
    let zip_a = export_batch_plate_3mf_bytes(
        &batch_parts,
        plate_size,
        gap_mm,
        SlicerTarget::OrcaSlicer,
        &profile,
    )
    .expect("single-plate batch 3mf");
    let zip_b = export_batch_plate_3mf_bytes(
        &batch_parts,
        plate_size,
        gap_mm,
        SlicerTarget::OrcaSlicer,
        &profile,
    )
    .expect("deterministic batch 3mf");
    assert_eq!(zip_a, zip_b);
    assert_valid_3mf_zip(&zip_a, "Metadata/model_settings.config");
    let text = String::from_utf8_lossy(&zip_a);
    assert!(text.contains("op:batch_plate_count\">3<"));
    assert!(text.contains("op:colorant\">undyed_natural<"));
}

/// M4: Deterministic synthetic forearm splint synthesizes end-to-end in `< 20 s` release,
/// passes vertical zero-support `op-mfg` FFF DFM (`max_overhang_deg = 45.0`), and exports `.3mf`.
#[test]
fn e2e_m4_upper_limb_splint_under_20s_and_zero_support_dfm() {
    #[cfg(not(debug_assertions))]
    let _bench_guard = acquire_release_bench_lock();
    use op_orthotics::{
        build_splint_from_forearm_case, export_splint_3mf_bytes, generate_forearm_wrist_hand,
        splint_dfm_config, ForearmConfig, SplintMaterial, SplintPattern,
        DEFAULT_SPLINT_NATIVE_VOXEL_MM,
    };

    let case = generate_forearm_wrist_hand(&ForearmConfig::default(), E2E_SEED)
        .expect("synthetic forearm case");

    // In debug builds, DiamondVoronoi runs end-to-end at 1.2 mm pitch (matching op-cli integration
    // tests) to avoid sub-voxel Gyroid TPMS pinching and multi-minute unoptimized meshing; in
    // release builds both DiamondVoronoi and Gyroid run full 0.65 mm synthesis + DFM in < 20 s.
    let cases: &[(SplintMaterial, SplintPattern, f64)] = if cfg!(debug_assertions) {
        &[(SplintMaterial::Petg, SplintPattern::DiamondVoronoi, 1.2)]
    } else {
        &[
            (
                SplintMaterial::Petg,
                SplintPattern::DiamondVoronoi,
                DEFAULT_SPLINT_NATIVE_VOXEL_MM,
            ),
            (
                SplintMaterial::Tpu95A,
                SplintPattern::Gyroid,
                DEFAULT_SPLINT_NATIVE_VOXEL_MM,
            ),
        ]
    };

    for &(material, pattern, voxel_mm) in cases {
        let t0 = Instant::now();
        let out =
            build_splint_from_forearm_case(&case, material, pattern, voxel_mm, true, E2E_SEED)
                .expect("upper-limb splint synthesis + DFM");
        let elapsed_s = t0.elapsed().as_secs_f64();
        out.mesh.ensure_watertight_manifold().unwrap();
        assert_eq!(out.mesh.connected_components().len(), 1);
        assert!(out.mesh.signed_volume() > 0.0);

        let report = out.dfm_report.as_ref().expect("DFM report");
        println!(
            "[E2E M4 {pattern:?} {material:?}] voxel={voxel_mm:.2}mm in {elapsed_s:.2}s, tris={}, comps={}, trapped={}",
            out.mesh.faces.len(),
            report.connected_components,
            report.trapped_void_voxels
        );
        assert!(report.passed);
        assert!(report.is_watertight_manifold);
        assert_eq!(report.connected_components, 1);
        assert_eq!(report.trapped_void_voxels, 0);

        let strict_cfg = splint_dfm_config(&out.mesh, material);
        assert!((strict_cfg.max_overhang_deg - 45.0).abs() < 1e-12);
        validate_fff_part(&out.mesh, &strict_cfg).expect("vertical zero-support DFM pass");

        let orca_3mf =
            export_splint_3mf_bytes(&out.mesh, &out.config, SlicerTarget::OrcaSlicer).unwrap();
        assert_valid_3mf_zip(&orca_3mf, "Metadata/model_settings.config");
        let text = String::from_utf8_lossy(&orca_3mf);
        assert!(text.contains("enable_support\" value=\"0\""));
        assert!(text.contains("undyed_natural"));

        if !cfg!(debug_assertions) {
            assert!(
                elapsed_s < 20.0,
                "M4 {pattern:?} splint took {elapsed_s:.2}s >= 20s budget"
            );
        }
    }
}

/// M5: Longitudinal atrophy diffing recovers a `-5%` radially scaled + randomly rotated/translated
/// TT limb within `< 0.2 mm` rigid RMSE, `< 0.5%` analytical volume delta error, and 10 mm
/// circumference delta rows (both landmark-weighted and PCA multi-start).
#[test]
fn e2e_m5_longitudinal_atrophy_icp_and_volume_accuracy() {
    #[cfg(not(debug_assertions))]
    let _bench_guard = acquire_release_bench_lock();
    use op_core::DeterministicRng;
    use op_rectify::{compare_scans_longitudinal, AtrophyDiffConfig};

    let base_case = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 40, 56, E2E_SEED)
        .expect("baseline TT limb");
    let base = &base_case.mesh;
    let c = base.centroid();
    let shrunk = base.transformed(|v| Vec3::new(c.x + (v.x - c.x) * 0.95, c.y + (v.y - c.y) * 0.95, v.z));
    let expected_delta_pct = (0.95_f64 * 0.95 - 1.0) * 100.0; // -9.75%

    let mut rng = DeterministicRng::new(0xE2E5_0001);
    let axis = math3d::v_unit(
        Vec3::new(
            rng.range_f64(-1.0, 1.0),
            rng.range_f64(-1.0, 1.0),
            rng.range_f64(-1.0, 1.0),
        ),
        Vec3::new(0.2, 0.6, 0.77),
    );
    let angle_rad = rng.range_f64(40.0, 170.0).to_radians();
    let trans = Vec3::new(
        rng.range_f64(-80.0, 80.0),
        rng.range_f64(-80.0, 80.0),
        rng.range_f64(-80.0, 80.0),
    );
    let transform_pt = |p: Vec3| math3d::v_add(math3d::rodrigues_rotate(p, axis, angle_rad, Vec3::default()), trans);

    let moved = shrunk.transformed(transform_pt);
    let moved_landmarks: BTreeMap<String, Vec3> = base_case
        .landmark_coords
        .iter()
        .map(|(k, &v)| (k.clone(), transform_pt(v)))
        .collect();

    let compute_rmse = |aligned: &TriMesh| -> f64 {
        let sum_d2: f64 = aligned
            .vertices
            .iter()
            .zip(&shrunk.vertices)
            .map(|(&a, &b)| {
                let d = math3d::v_sub(a, b);
                math3d::v_dot(d, d)
            })
            .sum();
        (sum_d2 / shrunk.vertices.len() as f64).sqrt()
    };

    // 1. Landmark-weighted ICP
    let lm_cfg =
        AtrophyDiffConfig::default().with_landmarks(base_case.landmark_coords.clone(), moved_landmarks);
    let lm_res = compare_scans_longitudinal(base, &moved, &lm_cfg).expect("landmark atrophy diff");
    assert!(lm_res.used_landmark_init);
    let lm_rmse = compute_rmse(&lm_res.aligned_followup);
    assert!(lm_rmse < 0.2, "landmark ICP RMSE {lm_rmse:.4} mm >= 0.2 mm");
    assert!(
        (lm_res.volume_change_pct - expected_delta_pct).abs() < 0.5,
        "Delta V {}% diverged from {expected_delta_pct}%",
        lm_res.volume_change_pct
    );
    assert!(lm_res.circumference_deltas.len() >= 20);
    for row in &lm_res.circumference_deltas {
        assert!((row.delta_circumference_pct - (-5.0)).abs() < 1.0);
    }

    // 2. Landmark-free PCA multi-start ICP
    let pca_res = compare_scans_longitudinal(base, &moved, &AtrophyDiffConfig::default())
        .expect("PCA multi-start atrophy diff");
    assert!(!pca_res.used_landmark_init);
    let pca_rmse = compute_rmse(&pca_res.aligned_followup);
    assert!(pca_rmse < 0.2, "PCA multi-start RMSE {pca_rmse:.4} mm >= 0.2 mm");
    assert!((pca_res.volume_change_pct - expected_delta_pct).abs() < 0.5);
}

/// M6: Lossless `.opproj` directory + WASM `ProjectSnapshot` annotation & fit history round-trip
/// and non-destructive one-click "Suggest Relief" field update without mutating `canonical_mesh`.
#[test]
fn e2e_m6_opproj_annotations_and_non_destructive_suggest_relief() {
    #[cfg(not(debug_assertions))]
    let _bench_guard = acquire_release_bench_lock();
    use op_core::{ResolutionStatus, SymptomType};
    use op_rectify::{mesh_sha256_hex, SuggestedAdjustment};
    use op_ui::project_io::{
        from_snapshot, native::{load_opproj_dir, save_opproj_dir}, to_snapshot, ProjectSnapshot,
    };
    use op_ui::{ClinicianState, DeviceKind, WizardStep};

    let mut state = ClinicianState::new();
    state.load_sample(DeviceKind::Transtibial).unwrap();
    state.apply_rectification().unwrap();
    state.go_to_step(WizardStep::LinerAndLattice).unwrap();

    let canonical_before = state.canonical_mesh.as_ref().unwrap().clone();
    let canonical_hash = mesh_sha256_hex(&canonical_before);
    let baseline_rectified = state.rectification.as_ref().unwrap().rectified_mesh.clone();

    let (lms, _) = state.resolve_clinical_landmarks().unwrap();
    let pain_id = state
        .add_annotation(
            lms.tibial_crest,
            18.0,
            SymptomType::BonyPain,
            4,
            "Tibial crest focal pressure",
        )
        .unwrap();
    let adj = state
        .suggest_relief_for_annotation(pain_id)
        .expect("Suggest Relief succeeds");
    assert!(matches!(adj, SuggestedAdjustment::LocalRelief { .. }));

    // Canonical mesh untouched; rectified mesh moved outward; density override active.
    assert_eq!(
        mesh_sha256_hex(state.canonical_mesh.as_ref().unwrap()),
        canonical_hash
    );
    let edited_rectified = &state.rectification.as_ref().unwrap().rectified_mesh;
    let max_relief_disp = edited_rectified
        .vertices
        .iter()
        .zip(&baseline_rectified.vertices)
        .map(|(&a, &b)| math3d::v_dist(a, b))
        .fold(0.0_f64, f64::max);
    assert!(
        max_relief_disp > 1.5,
        "expected > 1.5 mm relief displacement, got {max_relief_disp:.3} mm"
    );
    let overrides = state.active_density_overrides().unwrap();
    assert_eq!(overrides.len(), 1);
    assert!(overrides[0].density_delta < 0.0);

    // Slippage pin queues a shim region without mutating recipe operations.
    let slip_id = state
        .add_annotation(
            lms.calf_belly,
            24.0,
            SymptomType::Slippage,
            3,
            "Distal calf volume loss",
        )
        .unwrap();
    let slip_adj = state.suggest_relief_for_annotation(slip_id).unwrap();
    assert!(matches!(slip_adj, SuggestedAdjustment::VolumeShimPatch { .. }));
    assert!(!state.pending_shim_regions.is_empty());

    state
        .update_annotation(
            slip_id,
            SymptomType::Slippage,
            3,
            24.0,
            ResolutionStatus::Improved,
            "Queued 1/2/3mm shim kit".to_string(),
        )
        .unwrap();
    let hist = state
        .record_fit_history_entry("v2.0-e2e", "E2E M6 annotation & relief check")
        .unwrap();

    // 1. Native .opproj directory lossless round-trip.
    let dir = std::env::temp_dir().join("op_core_e2e_m6_annotations_opproj");
    let _ = std::fs::remove_dir_all(&dir);
    save_opproj_dir(&dir, &state).unwrap();
    let loaded = load_opproj_dir(&dir).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let assert_annotations_match =
        |got_list: &[op_core::ClinicalAnnotation], exp_list: &[op_core::ClinicalAnnotation]| {
            assert_eq!(got_list.len(), exp_list.len());
            for (got, exp) in got_list.iter().zip(exp_list) {
                assert_eq!(got.id, exp.id);
                assert_eq!(got.timestamp, exp.timestamp);
                assert!((got.position_mm - exp.position_mm).norm() < 1e-12);
                assert!((got.radius_mm - exp.radius_mm).abs() < 1e-12);
                assert_eq!(got.symptom, exp.symptom);
                assert_eq!(got.severity, exp.severity);
                assert_eq!(got.linked_modifier_id, exp.linked_modifier_id);
                assert_eq!(got.linked_export_version, exp.linked_export_version);
                assert_eq!(got.status, exp.status);
                assert_eq!(got.notes, exp.notes);
            }
        };
    let assert_pending_shims_match = |got_list: &[op_ui::PendingShimRegion],
                                      exp_list: &[op_ui::PendingShimRegion]| {
        assert_eq!(got_list.len(), exp_list.len());
        for (got, exp) in got_list.iter().zip(exp_list) {
            assert_eq!(got.label, exp.label);
            assert_eq!(got.vertex_indices, exp.vertex_indices);
            assert!(math3d::v_dist(got.center_mm, exp.center_mm) < 1e-12);
            assert!((got.radius_mm - exp.radius_mm).abs() < 1e-12);
            assert!((got.threshold_mm - exp.threshold_mm).abs() < 1e-12);
            assert!((got.min_dev_mm - exp.min_dev_mm).abs() < 1e-12);
            assert!((got.mean_dev_mm - exp.mean_dev_mm).abs() < 1e-12);
            assert!((got.z_bounds_mm[0] - exp.z_bounds_mm[0]).abs() < 1e-12);
            assert!((got.z_bounds_mm[1] - exp.z_bounds_mm[1]).abs() < 1e-12);
        }
    };

    assert_annotations_match(&loaded.annotations, &state.annotations);
    assert_eq!(loaded.fit_history, vec![hist.clone()]);
    assert_pending_shims_match(&loaded.pending_shim_regions, &state.pending_shim_regions);
    assert_eq!(
        loaded.recipe.as_ref().unwrap().operations,
        state.recipe.as_ref().unwrap().operations
    );

    // 2. WASM ProjectSnapshot JSON lossless round-trip.
    let snap = to_snapshot(&state).unwrap();
    let bytes = serde_json::to_vec(&snap).unwrap();
    let decoded: ProjectSnapshot = serde_json::from_slice(&bytes).unwrap();
    let restored = from_snapshot(decoded).unwrap();
    assert_annotations_match(&restored.annotations, &state.annotations);
    assert_eq!(restored.fit_history, state.fit_history);
    assert_pending_shims_match(&restored.pending_shim_regions, &state.pending_shim_regions);

    // 3. Removing relief restores baseline rectified mesh within < 1e-5 mm.
    assert!(state.remove_relief_for_annotation(pain_id).unwrap());
    let restored_rectified = &state.rectification.as_ref().unwrap().rectified_mesh;
    let revert_err = restored_rectified
        .vertices
        .iter()
        .zip(&baseline_rectified.vertices)
        .map(|(&a, &b)| math3d::v_dist(a, b))
        .fold(0.0_f64, f64::max);
    assert!(
        revert_err < 1e-5,
        "relief removal round-trip error {revert_err} mm >= 1e-5 mm"
    );
    assert_eq!(
        mesh_sha256_hex(state.canonical_mesh.as_ref().unwrap()),
        canonical_hash
    );
}
