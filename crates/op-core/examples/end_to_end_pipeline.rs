//! Full end-to-end Rust O&P pipeline demo:
//!   Scan QA -> Non-destructive Rectify -> Coupled SDFs -> Macro-FEA Optimizer ->
//!   Dual Lattice Liner & Rigid Socket Meshing -> FFF DFM + ISO 10328 Gate -> Dual-Part .3MF & PDF Dossier.
//!
//! Run:
//!   cargo run -p op-core --release --example end_to_end_pipeline
//!   cargo run -p op-core --release --example end_to_end_pipeline -- --out-dir ./demo_rust_e2e

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::collections::BTreeMap;
    use std::f64::consts::TAU;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Instant;

    use nalgebra::Point3;
    use op_core::{
        read_stl_bytes, try_write_binary_stl_bytes, LinerSocketInterface, OpError, OpResult,
        ScalarField, Tri, TriMesh, Vec3,
    };
    use op_fem_core::NeoHookeanMaterial;
    use op_lattice::{
        generate_gyroid_aligned_vents, mesh_field, verify_liner_socket_clearance,
        verify_open_drainage, BlendedLatticeField, ClinicalLandmarks, ConstantWeights,
        DrainagePort, HygieneSkinConfig, HygieneSkinLiner, MatedEnvelope, MatedLinerField,
        MatingFeatureConfig, MesherConfig, RigidSocketConfig, RigidSocketField, TopologyKind,
        TopologyWeightField, VentilationConfig,
    };
    use op_macro_fea::{
        extrude_coupled_liner, optimize_liner_from_load_cases, solve_baseline_uniform_cases,
        ClinicalLoadCasesConfig, OptimizerConfig, RadialExtrusionConfig, WinklerConfig,
        WinklerFoundation,
    };
    use op_mfg::{
        export_dual_part_3mf, export_fabrication_dossier_bundle, lint_device, validate_fff_part,
        FffDfmConfig, LinerMaterialProfile, SlicerTarget, SocketMaterialProfile,
    };
    use op_rectify::{
        apply_recipe, build_coupled_liner_socket_sdfs, default_recipe_for_device,
        generate_transtibial_limb, run_scan_qa, SdfGrid,
    };
    use op_rve::TpuFilament;

    const SEED: u64 = 42;
    const LINER_THICKNESS_MM: f64 = 6.0;
    const SOCKET_WALL_MM: f64 = 4.2;
    const NOZZLE_MM: f64 = 0.4;

    fn parse_out_dir() -> OpResult<Option<PathBuf>> {
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            if arg == "--out-dir" {
                let dir = args.next().ok_or_else(|| {
                    OpError::invalid_parameter(
                        "--out-dir",
                        "expected directory path after --out-dir",
                    )
                })?;
                return Ok(Some(PathBuf::from(dir)));
            }
        }
        Ok(None)
    }

    fn load_input_scan() -> OpResult<TriMesh> {
        let fixture =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/synthetic_tt_limb.stl");
        if fixture.is_file() {
            let bytes = std::fs::read(&fixture)?;
            return read_stl_bytes(&bytes, 1e-4);
        }
        let generated =
            generate_transtibial_limb(160.0, 52.0, 34.0, 35.0, false, false, 24, 32, SEED)?;
        Ok(generated.mesh)
    }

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
                    if limb_sdf.eval(Point3::new(cx + r_out * dx, cy + r_out * dy, z)) > 0.0 {
                        break;
                    }
                    r_in = r_out;
                    r_out *= 1.5;
                }
                for _ in 0..16 {
                    let mid = 0.5 * (r_in + r_out);
                    if limb_sdf.eval(Point3::new(cx + mid * dx, cy + mid * dy, z)) <= 0.0 {
                        r_in = mid;
                    } else {
                        r_out = mid;
                    }
                }
                let r = 0.5 * (r_in + r_out);
                vertices.push(Vec3::new(cx + r * dx, cy + r * dy, z));
            }
        }

        let proximal_idx = vertices.len();
        vertices.push(Vec3::new(cx_top, cy_top, z_top));

        let mut faces: Vec<Tri> = Vec::with_capacity(2 * n_rings * n_sectors);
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

    pub fn run() -> OpResult<()> {
        let t_total = Instant::now();
        let out_dir = parse_out_dir()?;

        // 1. Scan QA & non-destructive rectification.
        let raw_mesh = load_input_scan()?;
        let (aligned, qa) = run_scan_qa(&raw_mesh, None, None)?;
        let (landmarks, lm_map) = infer_tt_landmarks(&aligned)?;
        let mut recipe = default_recipe_for_device("tt", &lm_map);
        recipe.liner_thickness_mm = 0.0;
        let rectified = apply_recipe(&aligned, &recipe)?;
        println!(
            "[1/6] Scan QA={} ({} slices) & M_0 rectified ({} verts)",
            qa.status,
            qa.slices.len(),
            rectified.rectified_mesh.vertices.len()
        );

        // 2. Coupled 1-Lipschitz SDFs.
        let iface = LinerSocketInterface::default();
        let coupled = build_coupled_liner_socket_sdfs(
            &rectified.rectified_mesh,
            LINER_THICKNESS_MM,
            &iface,
        )?;
        println!("[2/6] Built coupled 1-Lipschitz liner/socket SDFs (liner={LINER_THICKNESS_MM:.1} mm)");

        // 3. Macro-FEA clinical load cases + field-driven multi-topology optimizer.
        let coarse_limb = resample_coarse_limb_mesh(&rectified.rectified_mesh, &*coupled.limb_sdf)?;
        let fea_coupled = build_coupled_liner_socket_sdfs(&coarse_limb, LINER_THICKNESS_MM, &iface)?;
        let liner_fem = extrude_coupled_liner(
            &fea_coupled,
            &RadialExtrusionConfig {
                num_layers: 2,
                proximal_trim_z_mm: Some(5.0),
                ..Default::default()
            },
        )?;
        let winkler = WinklerFoundation::from_landmarks(&liner_fem, &landmarks, &WinklerConfig::default())?;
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
            SEED,
        )?;
        let mut opt_cfg = OptimizerConfig::default();
        opt_cfg.filament = TpuFilament::Tpu85A;
        opt_cfg.min_relative_density = 0.28;
        opt_cfg.blend_spec.min_relative_density = 0.28;
        opt_cfg.verify_volume_swing = true;
        let fea_plan = optimize_liner_from_load_cases(
            &liner_fem,
            &winkler,
            Arc::new(fea_coupled.socket_inner_sdf.clone()),
            baseline,
            &load_cfg,
            &opt_cfg,
            SEED,
        )?;
        println!(
            "[3/6] Macro-FEA optimization complete: peak bony pressure reduction = {:.1}%",
            fea_plan.peak_pressure_reduction_fraction * 100.0
        );

        // 4. Synthesize & mesh FEA-driven washable TPU liner patch (0.5 mm) + rigid socket.
        let (bmin, bmax) = coupled.limb_sdf.bounds();
        let distal_apex = landmarks
            .distal_end
            .ok_or_else(|| OpError::InvalidGeometry("missing distal_end landmark".to_string()))?;
        let proximal_trim_z = 15.0_f64.min(bmax.z - 8.0);
        let patch_z_min = distal_apex.z - 12.0;
        let patch_z_max = distal_apex.z + 31.7;
        let patch_min = Point3::new(bmin.x - 8.0, bmin.y - 8.0, patch_z_min);
        let patch_max = Point3::new(bmax.x + 8.0, bmax.y + 8.0, patch_z_max);
        let patch_grid = Arc::new(SdfGrid::from_field(
            &*coupled.limb_sdf,
            Point3::new(patch_min.x - 4.0, patch_min.y - 4.0, patch_min.z - 4.0),
            Point3::new(patch_max.x + 4.0, patch_max.y + 4.0, patch_max.z + 4.0),
            2.0,
        )?);

        let mut blend_spec = fea_plan.config.blend_spec;
        blend_spec.min_relative_density = fea_plan.config.min_relative_density;
        blend_spec.max_relative_density = fea_plan.config.max_relative_density;
        let gyroid_weights: Arc<dyn TopologyWeightField> =
            Arc::new(ConstantWeights::pure(TopologyKind::Gyroid));
        let liner_lattice = BlendedLatticeField::new(
            blend_spec,
            gyroid_weights,
            Arc::new(fea_plan.density_field().clone()),
        )?;

        let central_drain = DrainagePort::new(
            Point3::new(
                distal_apex.x,
                distal_apex.y,
                distal_apex.z + LINER_THICKNESS_MM + 8.0,
            ),
            Point3::new(
                distal_apex.x,
                distal_apex.y,
                distal_apex.z - LINER_THICKNESS_MM - 10.0,
            ),
            3.5,
        )?;
        let mut skin_cfg =
            HygieneSkinConfig::membrane_with_distal_ports(distal_apex, LINER_THICKNESS_MM)?
                .with_drainage_ports(vec![central_drain])?
                .with_skin_thicknesses(1.2, 1.2)?
                .with_z_bounds(patch_z_min, patch_z_max)?;
        skin_cfg.skin_fillet_mm = 1.15;
        let hygiene = HygieneSkinLiner::new(Arc::clone(&patch_grid), liner_lattice, skin_cfg.clone())?;
        let drain_rep = verify_open_drainage(
            &hygiene,
            &*patch_grid,
            LINER_THICKNESS_MM,
            &skin_cfg.drainage_ports,
            patch_min,
            patch_max,
            0.7,
        )?;

        let mating_cfg = MatingFeatureConfig::for_limb_bounds(
            iface,
            LINER_THICKNESS_MM,
            distal_apex,
            proximal_trim_z,
        )?;
        let mated_liner = MatedLinerField::new(hygiene, mating_cfg.clone())?;
        let liner_mesh =
            mesh_field(&mated_liner, patch_min, patch_max, MesherConfig::native_high_res())?;
        liner_mesh.ensure_watertight_manifold()?;

        let limb_grid = Arc::new(coupled.sample_limb_grid(18.0, 2.5)?);
        let socket_inner = MatedEnvelope::socket_inner(Arc::clone(&limb_grid), &mating_cfg)?;
        let vents = generate_gyroid_aligned_vents(
            &socket_inner,
            fea_plan.weights_field(),
            SOCKET_WALL_MM,
            &mating_cfg,
            &VentilationConfig::default(),
            proximal_trim_z,
        )?;
        let socket_cfg = RigidSocketConfig::new(mating_cfg.clone(), proximal_trim_z)?
            .with_wall_thickness(SOCKET_WALL_MM)?
            .with_vent_ports(vents)?;
        let boss_pad = socket_cfg.pyramid_mount.boss_radius_mm + 4.0;
        let socket_pad = LINER_THICKNESS_MM
            + iface.nominal_radial_clearance_mm
            + SOCKET_WALL_MM
            + 6.0;
        let socket_field = RigidSocketField::new(Arc::clone(&limb_grid), socket_cfg)?;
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
            MesherConfig::with_voxel_size(1.8)?,
        )?;
        socket_mesh.ensure_watertight_manifold()?;

        verify_liner_socket_clearance(
            &liner_mesh,
            &socket_inner,
            &mating_cfg,
            MatingFeatureConfig::MIN_CLEARANCE_MM - 0.10,
        )?;
        println!(
            "[4/6] Meshed liner ({} tris, trapped_voids={}) & rigid socket ({} tris)",
            liner_mesh.faces.len(),
            drain_rep.trapped_void_voxels,
            socket_mesh.faces.len()
        );

        // 5. FFF DFM Gatekeeper & ISO 10328 distal wall verification.
        let liner_dfm = validate_fff_part(&liner_mesh, &FffDfmConfig::for_tpu_liner(NOZZLE_MM))?;
        let socket_dfm =
            validate_fff_part(&socket_mesh, &FffDfmConfig::for_rigid_socket(NOZZLE_MM))?;
        println!(
            "[5/6] FFF DFM passed: liner_min_wall={:.2} mm | socket_distal_wall={:.2} mm (ISO 10328)",
            liner_dfm.min_wall_thickness_mm,
            socket_dfm.min_distal_wall_mm.unwrap_or(0.0)
        );

        // 6. Dual-part .3MF export & pure-Rust PDF/MD/JSON fabrication dossier.
        let bundle = export_dual_part_3mf(
            &liner_mesh,
            &socket_mesh,
            SlicerTarget::OrcaSlicer,
            LinerMaterialProfile::Tpu85A,
            SocketMaterialProfile::Petg,
            NOZZLE_MM,
        )?;
        let lint = lint_device(&socket_mesh, 2.5, 8.0, None, Some(SOCKET_WALL_MM));
        let (dossier_json, dossier_md, dossier_pdf) =
            export_fabrication_dossier_bundle(&recipe, &qa, &lint);
        println!(
            "[6/6] Exported {} ({} bytes), {} ({} bytes), PDF dossier ({} bytes) in {:.2}s",
            bundle.liner_filename,
            bundle.liner_3mf_bytes.len(),
            bundle.socket_filename,
            bundle.socket_3mf_bytes.len(),
            dossier_pdf.len(),
            t_total.elapsed().as_secs_f64()
        );

        if let Some(dir) = out_dir {
            std::fs::create_dir_all(&dir)?;
            std::fs::write(dir.join(&bundle.liner_filename), &bundle.liner_3mf_bytes)?;
            std::fs::write(dir.join(&bundle.socket_filename), &bundle.socket_3mf_bytes)?;
            std::fs::write(
                dir.join("liner.stl"),
                try_write_binary_stl_bytes(&liner_mesh, "op-core optimized liner")?,
            )?;
            std::fs::write(
                dir.join("socket.stl"),
                try_write_binary_stl_bytes(&socket_mesh, "op-core rigid socket")?,
            )?;
            std::fs::write(dir.join("device_dossier.pdf"), &dossier_pdf)?;
            std::fs::write(dir.join("device_dossier.md"), dossier_md.as_bytes())?;
            std::fs::write(dir.join("device_dossier.json"), dossier_json.as_bytes())?;
            std::fs::write(
                dir.join("recipe.oprecipe.json"),
                recipe.to_json_pretty()? + "\n",
            )?;
            println!("Saved all pipeline artifacts to {}", dir.display());
        }

        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    if let Err(err) = native::run() {
        eprintln!("end_to_end_pipeline error: {err}");
        std::process::exit(1);
    }
}

#[cfg(target_arch = "wasm32")]
fn main() {}
