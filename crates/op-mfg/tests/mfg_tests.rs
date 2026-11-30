//! Integration tests for op-mfg: FFF DFM gatekeeper, drainage, ISO 10328 distal wall,
//! dual-part slicer-ready 3MF ZIP validation, linter, and 4-axis carver CAM.

use std::collections::BTreeMap;

use nalgebra::Point3;
use op_core::{LinerSocketInterface, OpError, TriMesh, Vec3};
use op_lattice::{
    generate_gyroid_aligned_vents, mesh_field, BlendLatticeSpec, BlendedLatticeField,
    ClinicalHeuristicField, ClinicalLandmarks, ConstantWeights, HygieneSkinConfig,
    HygieneSkinLiner, MatedEnvelope, MatingFeatureConfig, MesherConfig, RigidSocketConfig,
    RigidSocketField, TopologyKind, VentilationConfig,
};
use op_mfg::carver_cam;
use op_mfg::dfm::{validate_fff_part, FffDfmConfig};
use op_mfg::export_3mf::{
    export_3mf_bytes, export_dual_part_3mf, LinerMaterialProfile, SlicerTarget,
    SocketMaterialProfile,
};
use op_mfg::linter;
use op_rectify::{build_coupled_liner_socket_sdfs, generate_transtibial_limb, recipe, scan_qa, shell};

fn box_mesh(min: [f64; 3], max: [f64; 3], invert: bool) -> TriMesh {
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    let vertices = vec![
        Vec3::new(x0, y0, z0),
        Vec3::new(x1, y0, z0),
        Vec3::new(x1, y1, z0),
        Vec3::new(x0, y1, z0),
        Vec3::new(x0, y0, z1),
        Vec3::new(x1, y0, z1),
        Vec3::new(x1, y1, z1),
        Vec3::new(x0, y1, z1),
    ];
    let mut faces = vec![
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
    if invert {
        for f in &mut faces {
            f.swap(1, 2);
        }
    }
    TriMesh::try_new(vertices, faces).expect("valid box mesh")
}

fn concat_meshes(a: &TriMesh, b: &TriMesh) -> TriMesh {
    let off = a.vertices.len();
    let mut vertices = a.vertices.clone();
    vertices.extend_from_slice(&b.vertices);
    let mut faces = a.faces.clone();
    for &[i, j, k] in &b.faces {
        faces.push([i + off, j + off, k + off]);
    }
    TriMesh::try_new(vertices, faces).expect("valid concatenated mesh")
}

fn crc32_ref(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn parse_stored_zip(zip: &[u8]) -> BTreeMap<String, String> {
    assert!(zip.len() >= 22, "ZIP shorter than EOCD");
    assert!(zip.starts_with(b"PK\x03\x04"), "missing local file header");

    let eocd_off = zip.len() - 22;
    assert_eq!(&zip[eocd_off..eocd_off + 4], b"PK\x05\x06", "missing EOCD");
    let total_entries = u16::from_le_bytes([zip[eocd_off + 10], zip[eocd_off + 11]]) as usize;
    let cd_size = u32::from_le_bytes([
        zip[eocd_off + 12],
        zip[eocd_off + 13],
        zip[eocd_off + 14],
        zip[eocd_off + 15],
    ]) as usize;
    let cd_offset = u32::from_le_bytes([
        zip[eocd_off + 16],
        zip[eocd_off + 17],
        zip[eocd_off + 18],
        zip[eocd_off + 19],
    ]) as usize;
    assert_eq!(cd_offset + cd_size, eocd_off);

    let mut entries = BTreeMap::new();
    let mut off = 0usize;
    for _ in 0..total_entries {
        assert_eq!(&zip[off..off + 4], b"PK\x03\x04");
        let comp_method = u16::from_le_bytes([zip[off + 8], zip[off + 9]]);
        assert_eq!(comp_method, 0, "expected STORED ZIP entry");
        let crc = u32::from_le_bytes([zip[off + 14], zip[off + 15], zip[off + 16], zip[off + 17]]);
        let comp_sz =
            u32::from_le_bytes([zip[off + 18], zip[off + 19], zip[off + 20], zip[off + 21]])
                as usize;
        let uncomp_sz =
            u32::from_le_bytes([zip[off + 22], zip[off + 23], zip[off + 24], zip[off + 25]])
                as usize;
        assert_eq!(comp_sz, uncomp_sz);
        let name_len = u16::from_le_bytes([zip[off + 26], zip[off + 27]]) as usize;
        let extra_len = u16::from_le_bytes([zip[off + 28], zip[off + 29]]) as usize;
        let name_start = off + 30;
        let data_start = name_start + name_len + extra_len;
        let data_end = data_start + comp_sz;
        let name = std::str::from_utf8(&zip[name_start..name_start + name_len]).unwrap().to_string();
        let data = &zip[data_start..data_end];
        assert_eq!(crc32_ref(data), crc, "CRC mismatch on entry {name}");
        entries.insert(name, String::from_utf8(data.to_vec()).unwrap());
        off = data_end;
    }
    assert_eq!(off, cd_offset);

    let mut cd_cursor = cd_offset;
    for _ in 0..total_entries {
        assert_eq!(&zip[cd_cursor..cd_cursor + 4], b"PK\x01\x02");
        let name_len = u16::from_le_bytes([zip[cd_cursor + 28], zip[cd_cursor + 29]]) as usize;
        let extra_len = u16::from_le_bytes([zip[cd_cursor + 30], zip[cd_cursor + 31]]) as usize;
        let comment_len = u16::from_le_bytes([zip[cd_cursor + 32], zip[cd_cursor + 33]]) as usize;
        cd_cursor += 46 + name_len + extra_len + comment_len;
    }
    assert_eq!(cd_cursor, eocd_off);

    entries
}

/// Builds a synthetic washable TPU liner mesh and full mated rigid outer socket mesh on a TT limb (seed=42).
fn build_synthetic_liner_and_socket_pair() -> (TriMesh, TriMesh) {
    let tt = generate_transtibial_limb(160.0, 52.0, 34.0, 35.0, false, false, 24, 32, 42)
        .expect("TT limb");
    let iface = LinerSocketInterface::default();
    let liner_thickness = 6.0;
    let proximal_trim_z = 15.0;
    let coupled =
        build_coupled_liner_socket_sdfs(&tt.mesh, liner_thickness, &iface).expect("coupled SDFs");
    let distal_apex = tt.landmark_coords["distal_end"].to_point3();
    let (bmin, bmax) = coupled.limb_sdf.bounds();

    // Patch SdfGrid at 2.5 mm for the 0.5 mm washable TPU liner distal patch.
    let patch_z_min = distal_apex.z - 12.0;
    let patch_z_max = distal_apex.z + 32.0;
    let patch_min = Point3::new(bmin.x - 7.5, bmin.y - 7.5, patch_z_min);
    let patch_max = Point3::new(bmax.x + 7.5, bmax.y + 7.5, patch_z_max);
    let patch_grid = op_rectify::SdfGrid::from_field(
        &*coupled.limb_sdf,
        Point3::new(patch_min.x - 4.0, patch_min.y - 4.0, patch_min.z - 4.0),
        Point3::new(patch_max.x + 4.0, patch_max.y + 4.0, patch_max.z + 4.0),
        2.5,
    )
    .expect("patch SdfGrid");

    let skin_cfg = HygieneSkinConfig::membrane_with_distal_ports(distal_apex, liner_thickness)
        .unwrap()
        .with_z_bounds(patch_z_min, patch_z_max)
        .unwrap();
    let landmarks = ClinicalLandmarks::from_map(&tt.landmark_coords).unwrap();
    let heuristic = ClinicalHeuristicField::from_landmarks(landmarks).unwrap();
    let lattice = BlendedLatticeField::new(
        BlendLatticeSpec::default(),
        ConstantWeights::pure(TopologyKind::Gyroid),
        heuristic.density_field().clone(),
    )
    .unwrap();
    let hygiene_liner = HygieneSkinLiner::new(patch_grid, lattice, skin_cfg).unwrap();
    let liner_mesh = mesh_field(
        &hygiene_liner,
        patch_min,
        patch_max,
        MesherConfig::native_high_res(),
    )
    .expect("washable liner patch mesh");

    // Full-limb coarse SdfGrid (4.5 mm) for the 1.8 mm rigid outer socket + pyramid mount.
    let limb_grid = coupled.sample_limb_grid(14.0, 4.5).expect("limb SdfGrid");
    let mating_cfg =
        MatingFeatureConfig::for_limb_bounds(iface, liner_thickness, distal_apex, proximal_trim_z)
            .unwrap();
    let socket_inner = MatedEnvelope::socket_inner(limb_grid.clone(), &mating_cfg).unwrap();
    let vents = generate_gyroid_aligned_vents(
        &socket_inner,
        heuristic.weights_field(),
        4.2,
        &mating_cfg,
        &VentilationConfig::default(),
        proximal_trim_z,
    )
    .unwrap();
    let socket_cfg = RigidSocketConfig::new(mating_cfg, proximal_trim_z)
        .unwrap()
        .with_wall_thickness(4.2)
        .unwrap()
        .with_vent_ports(vents)
        .unwrap();
    let socket_field = RigidSocketField::new(limb_grid, socket_cfg).unwrap();

    let full_min = Point3::new(
        bmin.x - 14.0,
        bmin.y - 14.0,
        socket_field.z_mount_bottom_mm() - 2.0,
    );
    let full_max = Point3::new(bmax.x + 14.0, bmax.y + 14.0, proximal_trim_z + 2.0);
    let socket_mesh = mesh_field(
        &socket_field,
        full_min,
        full_max,
        MesherConfig::with_voxel_size(1.8).unwrap(),
    )
    .expect("socket mesh");
    (liner_mesh, socket_mesh)
}

#[test]
fn dfm_passes_on_synthetic_liner_and_rigid_socket_and_emits_dual_3mf() {
    let (liner_mesh, socket_mesh) = build_synthetic_liner_and_socket_pair();

    let liner_cfg = FffDfmConfig::for_tpu_liner(0.4);
    let liner_rep = validate_fff_part(&liner_mesh, &liner_cfg).expect("liner must pass FFF DFM");
    assert!(liner_rep.passed);
    assert!(liner_rep.is_watertight_manifold);
    assert_eq!(liner_rep.connected_components, 1);
    assert_eq!(liner_rep.trapped_void_voxels, 0);
    assert!(liner_rep.thin_wall_area_fraction <= liner_cfg.max_thin_area_fraction);

    // Determinism check on rigid socket DFM (fast) and dual-part 3MF ZIP output
    let socket_cfg = FffDfmConfig::for_rigid_socket(0.4);
    let socket_rep =
        validate_fff_part(&socket_mesh, &socket_cfg).expect("socket must pass FFF DFM + ISO 10328");
    let socket_rep_2 = validate_fff_part(&socket_mesh, &socket_cfg).unwrap();
    assert_eq!(socket_rep, socket_rep_2);
    assert!(socket_rep.passed);
    assert!(socket_rep.is_watertight_manifold);
    assert_eq!(socket_rep.connected_components, 1);
    assert_eq!(socket_rep.trapped_void_voxels, 0);
    assert!(
        socket_rep.min_distal_wall_mm.unwrap() >= 3.5,
        "ISO 10328 distal wall must be >= 3.5 mm, got {:?}",
        socket_rep.min_distal_wall_mm
    );

    // Dual-part 3MF export: OrcaSlicer (TPU 85A + PETG)
    let orca_bundle = export_dual_part_3mf(
        &liner_mesh,
        &socket_mesh,
        SlicerTarget::OrcaSlicer,
        LinerMaterialProfile::Tpu85A,
        SocketMaterialProfile::Petg,
        0.4,
    )
    .expect("dual OrcaSlicer 3MF");
    assert_eq!(orca_bundle.liner_filename, "patient_liner_tpu.3mf");
    assert_eq!(orca_bundle.socket_filename, "patient_socket_rigid.3mf");

    let liner_entries = parse_stored_zip(&orca_bundle.liner_3mf_bytes);
    assert!(liner_entries.contains_key("[Content_Types].xml"));
    assert!(liner_entries.contains_key("_rels/.rels"));
    assert!(liner_entries.contains_key("3D/3dmodel.model"));
    assert!(liner_entries.contains_key("Metadata/model_settings.config"));
    let liner_cfg_xml = &liner_entries["Metadata/model_settings.config"];
    assert!(liner_cfg_xml.contains("TPU 85A"));
    assert!(liner_cfg_xml.contains("0.40"));
    assert!(liner_cfg_xml.contains("aligned"));

    let socket_entries = parse_stored_zip(&orca_bundle.socket_3mf_bytes);
    assert!(socket_entries.contains_key("Metadata/model_settings.config"));
    let socket_cfg_xml = &socket_entries["Metadata/model_settings.config"];
    assert!(socket_cfg_xml.contains("PETG"));
    assert!(socket_cfg_xml.contains("back"));
    assert!(socket_cfg_xml.contains("wall_loops"));

    // Dual-part 3MF export: PrusaSlicer (TPU 95A + PA-CF)
    let prusa_bundle = export_dual_part_3mf(
        &liner_mesh,
        &socket_mesh,
        SlicerTarget::PrusaSlicer,
        LinerMaterialProfile::Tpu95A,
        SocketMaterialProfile::PaCf,
        0.4,
    )
    .expect("dual PrusaSlicer 3MF");
    let prusa_liner = parse_stored_zip(&prusa_bundle.liner_3mf_bytes);
    assert!(prusa_liner["Metadata/Slic3r_PE_model.config"].contains("TPU 95A"));
    let prusa_socket = parse_stored_zip(&prusa_bundle.socket_3mf_bytes);
    let prusa_sock_cfg = &prusa_socket["Metadata/Slic3r_PE_model.config"];
    assert!(prusa_sock_cfg.contains("PA-CF"));
    assert!(prusa_sock_cfg.contains("0.60"));
    assert!(prusa_sock_cfg.contains("perimeters"));

    // Byte-for-byte determinism check on 3MF archive generation
    let prusa_sock_2 = op_mfg::export_part_3mf_bytes(
        &socket_mesh,
        None,
        SlicerTarget::PrusaSlicer,
        &op_mfg::PrintProfileMetadata::for_rigid_socket(SocketMaterialProfile::PaCf, 0.6).unwrap(),
    )
    .unwrap();
    assert_eq!(prusa_bundle.socket_3mf_bytes, prusa_sock_2);
}

#[test]
fn dfm_rejects_defective_meshes_with_typed_op_errors() {
    let cfg = FffDfmConfig::for_tpu_liner(0.4);

    // 1. Non-manifold / open boundary mesh -> OpError::NonManifoldMesh
    let mut open_box = box_mesh([0.0, 0.0, 0.0], [10.0, 10.0, 10.0], false);
    open_box.faces.pop();
    let err = validate_fff_part(&open_box, &cfg).expect_err("open mesh must fail");
    assert!(
        matches!(err, OpError::NonManifoldMesh(_)),
        "expected NonManifoldMesh, got {err:?}"
    );

    // 2. Floating island mesh -> OpError::DfmViolation (single_connected_component)
    let island_a = box_mesh([0.0, 0.0, 0.0], [10.0, 10.0, 10.0], false);
    let island_b = box_mesh([20.0, 0.0, 0.0], [26.0, 6.0, 6.0], false);
    let islands = concat_meshes(&island_a, &island_b);
    let err = validate_fff_part(&islands, &cfg).expect_err("floating island must fail");
    assert!(
        matches!(err, OpError::DfmViolation { ref rule, .. } if rule == "single_connected_component"),
        "expected single_connected_component DfmViolation, got {err:?}"
    );

    // 3a. Trapped-cavity mesh (hollow box with inward inner wall) -> OpError::DrainageViolation
    let outer = box_mesh([0.0, 0.0, 0.0], [20.0, 20.0, 20.0], false);
    let inner_cavity = box_mesh([4.0, 4.0, 4.0], [16.0, 16.0, 16.0], true);
    let hollow = concat_meshes(&outer, &inner_cavity);
    let err = validate_fff_part(&hollow, &cfg).expect_err("trapped cavity must fail");
    assert!(
        matches!(err, OpError::DrainageViolation(_)),
        "expected DrainageViolation, got {err:?}"
    );

    // 3b. Trapped-cavity in a single-component sealed shell (hollow torus-connected chamber
    // constructed via an SDF with internal pocket and 0 drainage ports) -> OpError::DrainageViolation
    let sealed_chamber = op_lattice::mesh_interval_field(
        &SealedHollowSdf,
        Point3::new(-16.0, -16.0, -16.0),
        Point3::new(16.0, 16.0, 16.0),
        MesherConfig::with_voxel_size(1.5).unwrap(),
    )
    .unwrap();
    let err = validate_fff_part(&sealed_chamber, &cfg).expect_err("sealed chamber must fail");
    assert!(
        matches!(err, OpError::DrainageViolation(_)),
        "expected DrainageViolation, got {err:?}"
    );

    // 4. Too-thin wall (< 2.0 * nozzle_mm = 0.8 mm) -> OpError::DfmViolation (min_wall_thickness)
    let thin_plate = box_mesh([0.0, 0.0, 0.0], [20.0, 20.0, 0.5], false);
    let err = validate_fff_part(&thin_plate, &cfg).expect_err("thin plate must fail");
    assert!(
        matches!(err, OpError::DfmViolation { ref rule, .. } if rule == "min_wall_thickness"),
        "expected min_wall_thickness DfmViolation, got {err:?}"
    );

    // 5. Overhang limit violation (inverted L/T overhang well above bed) -> OpError::DfmViolation
    let overhang_part = op_lattice::mesh_interval_field(
        &OverhangTBeamSdf,
        Point3::new(-22.0, -10.0, -1.0),
        Point3::new(22.0, 10.0, 22.0),
        MesherConfig::with_voxel_size(1.5).unwrap(),
    )
    .unwrap();
    let strict_oh = FffDfmConfig {
        max_overhang_fraction: 0.08,
        ..FffDfmConfig::for_generic(0.4)
    };
    let err = validate_fff_part(&overhang_part, &strict_oh).expect_err("overhang must fail");
    assert!(
        matches!(err, OpError::DfmViolation { ref rule, .. } if rule == "fff_overhang_limit"),
        "expected fff_overhang_limit DfmViolation, got {err:?}"
    );

    // 6. ISO 10328 distal wall thickness check failure -> OpError::DfmViolation (iso_10328_distal_wall)
    let thin_distal_cup = op_lattice::mesh_interval_field(
        &ThinDistalCupSdf { distal_wall_mm: 2.2 },
        Point3::new(-22.0, -22.0, -1.0),
        Point3::new(22.0, 22.0, 42.0),
        MesherConfig::with_voxel_size(1.25).unwrap(),
    )
    .unwrap();
    let socket_cfg = FffDfmConfig::for_rigid_socket(0.4);
    let err = validate_fff_part(&thin_distal_cup, &socket_cfg)
        .expect_err("thin distal wall cup must fail ISO 10328 check");
    assert!(
        matches!(err, OpError::DfmViolation { ref rule, .. } if rule == "iso_10328_distal_wall"),
        "expected iso_10328_distal_wall DfmViolation, got {err:?}"
    );

    // 7. Inverted winding mesh -> OpError::NonManifoldMesh
    let inverted = box_mesh([0.0, 0.0, 0.0], [10.0, 10.0, 10.0], true);
    let err = validate_fff_part(&inverted, &cfg).expect_err("inverted mesh must fail");
    assert!(
        matches!(err, OpError::NonManifoldMesh(_)),
        "expected NonManifoldMesh, got {err:?}"
    );

    // 8. Invalid DFM config -> OpError::InvalidParameter (no silent clamping)
    let mut bad_cfg = FffDfmConfig::for_tpu_liner(0.4);
    bad_cfg.min_wall_mm = 0.5; // < 2 * 0.4
    let err = validate_fff_part(&box_mesh([0.0, 0.0, 0.0], [10.0, 10.0, 10.0], false), &bad_cfg)
        .expect_err("invalid min_wall_mm must fail");
    assert!(matches!(err, OpError::InvalidParameter { .. }));
}

#[test]
fn stage1_shell_3mf_linter_and_carver_cam_work_in_op_mfg() {
    let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 44, 64, 7)
        .expect("TT limb");
    let (aligned, qa) = scan_qa::run_scan_qa(
        &tt.mesh,
        tt.landmark_coords.get("mpt").copied(),
        tt.landmark_coords.get("distal_end").copied(),
    )
    .expect("QA");
    let rec = recipe::default_recipe_for_device("tt", &tt.landmark_coords);
    let sh = shell::build_tt_socket_shell(&aligned, 4.5, 2.5, 5.0, 5.0, Some(38.0), None)
        .expect("Stage 1 shell");

    let z = export_3mf_bytes(&sh.shell_mesh, &sh.modifier_mesh, "orcaslicer", 100, 6)
        .expect("Stage 1 3MF");
    let entries = parse_stored_zip(&z);
    assert!(entries.contains_key("Metadata/model_settings.config"));

    let lint = linter::lint_device(&sh.shell_mesh, 2.5, 8.0, None, Some(2.5));
    assert!(lint.passed);
    let (_json, md, pdf) = linter::export_fabrication_dossier_bundle(&rec, &qa, &lint);
    assert!(md.contains("Custom O&P Device Fabrication Dossier"));
    assert!(pdf.starts_with(b"%PDF-1.4"));

    let carver = shell::export_carver_positive(&aligned, 12.0, 40.0, 12.7, 95.0, Some(38.0), None)
        .expect("carver positive");
    let cam = carver_cam::try_generate_4axis_gcode_and_simulate(&carver.positive_mesh, 4.0, 2.5, 48)
        .expect("carver CAM");
    assert!(cam.max_gouge_mm < 1e-3);
    assert_eq!(cam.mandrel_collisions, 0);

    // Invalid parameters must emit OpError instead of silently falling back.
    assert!(matches!(
        export_3mf_bytes(&sh.shell_mesh, &sh.modifier_mesh, "unknown", 100, 6),
        Err(OpError::InvalidParameter { .. })
    ));
    assert!(matches!(
        carver_cam::try_generate_4axis_gcode_and_simulate(&carver.positive_mesh, -1.0, 2.5, 48),
        Err(OpError::InvalidParameter { .. })
    ));
}

#[derive(Clone, Copy)]
struct SealedHollowSdf;
impl op_core::ScalarField for SealedHollowSdf {
    fn eval(&self, p: Point3<f64>) -> f64 {
        let r = p.coords.norm();
        // Outer solid ball r <= 14 with sealed inner cavity r < 8, connected by a solid strut
        // along +Z? Even simpler: two disjoint shells? No, make a single connected mesh by
        // adding a solid post across the inner cavity so outer+inner are 1 connected component?
        // Actually a solid post through the center leaves a single toroidal blind cavity inside!
        let shell = (8.0 - r).max(r - 14.0);
        let post = p.x.hypot(p.y) - 2.5;
        let post_clipped = post.max(r - 14.0);
        shell.min(post_clipped)
    }
}
impl op_core::IntervalField for SealedHollowSdf {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        op_core::eval_lipschitz_interval(self, min, max, 1.0)
    }
}

#[derive(Clone, Copy)]
struct OverhangTBeamSdf;
impl op_core::ScalarField for OverhangTBeamSdf {
    fn eval(&self, p: Point3<f64>) -> f64 {
        let stem = (p.x.abs() - 4.0).max(p.y.abs() - 4.0).max(-p.z).max(p.z - 16.0);
        let cap = (p.x.abs() - 18.0)
            .max(p.y.abs() - 7.0)
            .max(12.0 - p.z)
            .max(p.z - 18.0);
        stem.min(cap)
    }
}
impl op_core::IntervalField for OverhangTBeamSdf {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        op_core::eval_lipschitz_interval(self, min, max, 1.0)
    }
}

#[derive(Clone, Copy)]
struct ThinDistalCupSdf {
    distal_wall_mm: f64,
}
impl op_core::ScalarField for ThinDistalCupSdf {
    fn eval(&self, p: Point3<f64>) -> f64 {
        let r_xy = p.x.hypot(p.y);
        let outer = (r_xy - 18.0).max(-p.z).max(p.z - 38.0);
        let inner_cavity = (r_xy - 13.0).max(self.distal_wall_mm - p.z);
        outer.max(-inner_cavity)
    }
}
impl op_core::IntervalField for ThinDistalCupSdf {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        op_core::eval_lipschitz_interval(self, min, max, 1.0)
    }
}
