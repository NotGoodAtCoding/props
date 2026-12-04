//! Integration tests for `I2-013`: `PartRole::VolumeShim` DFM policy,
//! `orient_shim_for_print_plate`, and deterministic single-plate batch `.3mf` export.

use std::collections::BTreeMap;

use op_core::{LinerSocketInterface, OpError, TriMesh, Vec3};
use op_lattice::emboss::EmbossLabelConfig;
use op_lattice::mesher::mesh_field;
use op_lattice::shims::{build_embossed_volume_shim_kit, VolumeShimConfig};
use op_mfg::{
    export_batch_plate_3mf_bytes, orient_shim_for_print_plate, orient_shim_with_normal,
    pack_parts_on_plate, validate_fff_part, BatchPlatePart, FffDfmConfig, LinerMaterialProfile,
    PartRole, PrintProfileMetadata, SlicerTarget, SUBTENDED_ARC_CONVEX_DOWN_MAX_DEG,
};
use op_rectify::{
    build_coupled_liner_socket_sdfs, extract_pressure_tolerant_patch, generate_transtibial_limb,
    PatchSelection,
};

fn box_mesh(min: [f64; 3], max: [f64; 3]) -> TriMesh {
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
    TriMesh::try_new(vertices, faces).expect("valid box mesh")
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
        let name = std::str::from_utf8(&zip[name_start..name_start + name_len])
            .unwrap()
            .to_string();
        let data = &zip[data_start..data_end];
        assert_eq!(crc32_ref(data), crc, "CRC mismatch on entry {name}");
        entries.insert(name, String::from_utf8(data.to_vec()).unwrap());
        off = data_end;
    }
    assert_eq!(off, cd_offset);
    entries
}

#[test]
fn volume_shim_dfm_policy_enforces_z_layered_feather_vs_upright_walls() {
    let cfg = FffDfmConfig::for_volume_shim(0.4, 0.2);
    assert_eq!(cfg.role, PartRole::VolumeShim);
    assert!((cfg.min_wall_mm - 0.8).abs() < 1e-12);
    assert!((cfg.min_feather_edge_mm.unwrap() - 0.6).abs() < 1e-12);
    assert!(cfg.validate().is_ok());

    // Flat bed-parallel slab at 0.6 mm (== 3 * 0.2 mm layer height) MUST pass.
    let flat_06 = box_mesh([0.0, 0.0, 0.0], [28.0, 28.0, 0.6]);
    let rep_flat = validate_fff_part(&flat_06, &cfg).expect("0.6 mm Z-layered flat face passes");
    assert!(rep_flat.passed);
    assert_eq!(rep_flat.role, PartRole::VolumeShim);

    // Flat bed-parallel slab at 0.45 mm (< 3 * 0.2 mm) MUST fail min_wall_thickness.
    let flat_too_thin = box_mesh([0.0, 0.0, 0.0], [28.0, 28.0, 0.45]);
    let err = validate_fff_part(&flat_too_thin, &cfg).expect_err("0.45 mm flat slab must fail");
    assert!(matches!(
        err,
        OpError::DfmViolation { ref rule, .. } if rule == "min_wall_thickness"
    ));

    // Upright wall at 0.6 mm (< 2 * 0.4 mm nozzle) MUST fail min_wall_thickness.
    let upright_06 = box_mesh([0.0, 0.0, 0.0], [0.6, 28.0, 28.0]);
    let err = validate_fff_part(&upright_06, &cfg).expect_err("0.6 mm upright wall must fail");
    assert!(matches!(
        err,
        OpError::DfmViolation { ref rule, .. } if rule == "min_wall_thickness"
    ));

    // Upright wall at 0.85 mm (>= 2 * 0.4 mm nozzle) MUST pass.
    let upright_085 = box_mesh([0.0, 0.0, 0.0], [0.85, 28.0, 28.0]);
    assert!(validate_fff_part(&upright_085, &cfg).is_ok());

    // Larger 0.25 mm layer height requires >= 0.75 mm flat feather, so 0.6 mm fails.
    let cfg_025 = FffDfmConfig::for_volume_shim(0.4, 0.25);
    assert!(matches!(
        validate_fff_part(&flat_06, &cfg_025),
        Err(OpError::DfmViolation { ref rule, .. }) if rule == "min_wall_thickness"
    ));

    // Invalid parameters must fail loudly with OpError::InvalidParameter.
    let bad_layer = FffDfmConfig::for_volume_shim(0.4, 0.38);
    assert!(matches!(
        validate_fff_part(&flat_06, &bad_layer),
        Err(OpError::InvalidParameter { .. })
    ));
    let mut bad_feather = cfg.clone();
    bad_feather.min_feather_edge_mm = Some(0.45);
    assert!(matches!(
        validate_fff_part(&flat_06, &bad_feather),
        Err(OpError::InvalidParameter { .. })
    ));
}

#[test]
fn orient_shim_and_batch_plate_3mf_1_2_3mm_embossed_kit() {
    let tt = generate_transtibial_limb(175.0, 54.0, 34.0, 35.0, false, true, 16, 24, 77).unwrap();
    let iface = LinerSocketInterface::default();
    let coupled = build_coupled_liner_socket_sdfs(&tt.mesh, 6.0, &iface).unwrap();

    // Compact patch (subtended_arc_deg <= 75 deg) -> convex-side-down bowl-up orientation.
    let patch = extract_pressure_tolerant_patch(
        &tt.mesh,
        &PatchSelection::LandmarkRegion {
            center_mm: Vec3::new(0.0, -45.0, -75.0),
            radius_mm: 17.5,
            z_bounds: Some([-91.0, -59.0]),
        },
    )
    .unwrap();
    assert!(
        patch.subtended_arc_deg <= SUBTENDED_ARC_CONVEX_DOWN_MAX_DEG,
        "expected subtended_arc_deg <= 75 deg for bowl-up test, got {:.2}",
        patch.subtended_arc_deg
    );

    let kit = build_embossed_volume_shim_kit(
        coupled.liner_outer_sdf(),
        &patch,
        VolumeShimConfig::default(),
        EmbossLabelConfig::default(),
    )
    .unwrap();
    let mesh_cfg = kit.shim_1mm().suggested_mesher_config().unwrap();
    let dfm_cfg = FffDfmConfig::for_volume_shim(0.4, 0.2);

    let names = ["shim_1mm", "shim_2mm", "shim_3mm"];
    let mut batch_parts = Vec::with_capacity(3);
    for (shim, name) in kit.shims.iter().zip(names.iter()) {
        let (bmin, bmax) = shim.suggested_bounds().unwrap();
        let raw_mesh = mesh_field(shim, bmin, bmax, mesh_cfg).expect("shim mesh");
        let oriented = orient_shim_for_print_plate(&raw_mesh, &patch).expect("orient shim");
        let (omin, omax) = oriented.bounds();
        assert!(
            omin.z.abs() < 1e-12,
            "{name} z_min must be 0.0, got {}",
            omin.z
        );
        assert!(omax.z > 0.0);
        // Bowl-up orientation keeps Z height compact compared to upright height (~32 mm).
        assert!(
            omax.z < 18.0,
            "{name} expected compact convex-down Z height, got {:.2} mm",
            omax.z
        );
        let rep = validate_fff_part(&oriented, &dfm_cfg)
            .unwrap_or_else(|e| panic!("{name} failed VolumeShim DFM: {e}"));
        assert!(rep.passed);
        assert!(rep.is_watertight_manifold);
        assert_eq!(rep.connected_components, 1);
        assert_eq!(rep.trapped_void_voxels, 0);
        batch_parts.push(BatchPlatePart::new(*name, oriented).unwrap());
    }

    let plate_size = [220.0, 220.0];
    let gap_mm = 6.0;
    let packed = pack_parts_on_plate(&batch_parts, plate_size, gap_mm).expect("pack 3 shims");
    assert_eq!(packed.len(), 3);

    // Check plate bounds, z_min == 0.0, non-overlapping AABBs with gap_mm, and DFM after packing.
    for (i, p) in packed.iter().enumerate() {
        assert!(
            p.bbox_min_mm[0] >= -1e-9 && p.bbox_max_mm[0] <= plate_size[0] + 1e-9,
            "{} X bounds out of plate: [{}, {}]",
            p.part_name,
            p.bbox_min_mm[0],
            p.bbox_max_mm[0]
        );
        assert!(
            p.bbox_min_mm[1] >= -1e-9 && p.bbox_max_mm[1] <= plate_size[1] + 1e-9,
            "{} Y bounds out of plate: [{}, {}]",
            p.part_name,
            p.bbox_min_mm[1],
            p.bbox_max_mm[1]
        );
        assert!(
            p.bbox_min_mm[2].abs() < 1e-12,
            "{} z_min must equal 0.0, got {}",
            p.part_name,
            p.bbox_min_mm[2]
        );
        let rep = validate_fff_part(&p.mesh, &dfm_cfg).expect("packed shim passes DFM");
        assert!(rep.passed);

        for j in (i + 1)..packed.len() {
            let q = &packed[j];
            let sep_x = (p.bbox_min_mm[0] - q.bbox_max_mm[0])
                .max(q.bbox_min_mm[0] - p.bbox_max_mm[0]);
            let sep_y = (p.bbox_min_mm[1] - q.bbox_max_mm[1])
                .max(q.bbox_min_mm[1] - p.bbox_max_mm[1]);
            assert!(
                sep_x.max(sep_y) >= gap_mm - 1e-6,
                "parts {} and {} overlap or violate gap ({gap_mm} mm): sep_x={sep_x:.3}, sep_y={sep_y:.3}",
                p.part_name,
                q.part_name
            );
        }
    }

    // Export OrcaSlicer & PrusaSlicer batch .3mf archives and verify deterministic contents.
    let profile = PrintProfileMetadata::for_volume_shim(LinerMaterialProfile::Tpu95A, 0.4, 0.2)
        .expect("volume shim profile");
    let orca_zip_a =
        export_batch_plate_3mf_bytes(&batch_parts, plate_size, gap_mm, SlicerTarget::OrcaSlicer, &profile)
            .expect("OrcaSlicer batch 3mf");
    let orca_zip_b =
        export_batch_plate_3mf_bytes(&batch_parts, plate_size, gap_mm, SlicerTarget::OrcaSlicer, &profile)
            .expect("OrcaSlicer batch 3mf deterministic");
    assert_eq!(orca_zip_a, orca_zip_b);

    let orca_entries = parse_stored_zip(&orca_zip_a);
    assert!(orca_entries.contains_key("[Content_Types].xml"));
    assert!(orca_entries.contains_key("_rels/.rels"));
    let model_xml = &orca_entries["3D/3dmodel.model"];
    assert!(model_xml.contains("<object id=\"1\" name=\"shim_1mm\" type=\"model\">"));
    assert!(model_xml.contains("<object id=\"2\" name=\"shim_2mm\" type=\"model\">"));
    assert!(model_xml.contains("<object id=\"3\" name=\"shim_3mm\" type=\"model\">"));
    assert!(model_xml.contains("<item objectid=\"1\" />"));
    assert!(model_xml.contains("<item objectid=\"2\" />"));
    assert!(model_xml.contains("<item objectid=\"3\" />"));
    assert!(model_xml.contains("op:batch_plate_count\">3<"));
    assert!(model_xml.contains("op:colorant\">undyed_natural<"));
    assert!(model_xml.contains("ISO 10993-5 / ISO 10993-10"));
    let orca_cfg = &orca_entries["Metadata/model_settings.config"];
    assert!(orca_cfg.contains("shim_1mm"));
    assert!(orca_cfg.contains("shim_2mm"));
    assert!(orca_cfg.contains("shim_3mm"));
    assert!(orca_cfg.contains("TPU 95A"));

    let prusa_zip = export_batch_plate_3mf_bytes(
        &batch_parts,
        plate_size,
        gap_mm,
        SlicerTarget::PrusaSlicer,
        &profile,
    )
    .expect("PrusaSlicer batch 3mf");
    let prusa_entries = parse_stored_zip(&prusa_zip);
    let prusa_cfg = &prusa_entries["Metadata/Slic3r_PE_model.config"];
    assert!(prusa_cfg.contains("shim_1mm"));
    assert!(prusa_cfg.contains("shim_2mm"));
    assert!(prusa_cfg.contains("shim_3mm"));
    assert!(prusa_cfg.contains("TPU 95A"));

    // Wide arc (> 75 deg) selects upright-on-distal-edge orientation seated at Z = 0.
    let wide_patch = extract_pressure_tolerant_patch(
        &tt.mesh,
        &PatchSelection::LandmarkRegion {
            center_mm: Vec3::new(0.0, -45.0, -75.0),
            radius_mm: 36.0,
            z_bounds: Some([-110.0, -40.0]),
        },
    )
    .unwrap();
    assert!(
        wide_patch.subtended_arc_deg > SUBTENDED_ARC_CONVEX_DOWN_MAX_DEG,
        "expected wide patch > 75 deg, got {:.2}",
        wide_patch.subtended_arc_deg
    );
    let upright_box = box_mesh([-10.0, -10.0, -110.0], [10.0, 10.0, -40.0]);
    let oriented_wide =
        orient_shim_for_print_plate(&upright_box, &wide_patch).expect("upright wide orient");
    let (wmin, wmax) = oriented_wide.bounds();
    assert!(wmin.z.abs() < 1e-12);
    // Upright orientation preserves axial height (~70 mm) along +Z.
    assert!((wmax.z - 70.0).abs() < 1e-6);

    // Reject undersized build plate with typed DfmViolation(build_plate_overflow).
    let overflow_err =
        export_batch_plate_3mf_bytes(&batch_parts, [40.0, 40.0], gap_mm, SlicerTarget::OrcaSlicer, &profile)
            .expect_err("undersized plate must fail");
    assert!(matches!(
        overflow_err,
        OpError::DfmViolation { ref rule, .. } if rule == "build_plate_overflow"
    ));

    // Reject invalid orientation arguments cleanly.
    assert!(matches!(
        orient_shim_with_normal(&upright_box, Vec3::new(0.0, 0.0, 0.0), 45.0),
        Err(OpError::InvalidParameter { .. })
    ));
    assert!(matches!(
        orient_shim_with_normal(&upright_box, Vec3::new(0.0, -1.0, 0.0), 400.0),
        Err(OpError::InvalidParameter { .. })
    ));
}
