//! Tests for sparse 0.5 mm SDF flushability, 3D EDT hydraulic pore checks, and
//! undyed ISO 10993 skin-safe TPU 3MF profile metadata.

use std::collections::BTreeMap;

use nalgebra::Point3;
use op_core::{
    band_interval, eval_lipschitz_interval, validate_aabb, CapsuleSdf, ConstantField,
    IntervalField, OpError, ScalarField, TriMesh, Vec3,
};

fn aabb_radial_bounds(c: Point3<f64>, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
    let mut min_d2 = 0.0;
    let mut max_d2 = 0.0;
    for axis in 0..3 {
        let ca = c[axis];
        let lo = min[axis].min(max[axis]);
        let hi = min[axis].max(max[axis]);
        if ca < lo {
            let d = lo - ca;
            min_d2 += d * d;
        } else if ca > hi {
            let d = ca - hi;
            min_d2 += d * d;
        }
        let far = (ca - lo).abs().max((ca - hi).abs());
        max_d2 += far * far;
    }
    (min_d2.sqrt(), max_d2.sqrt())
}
use op_mfg::{
    export_dual_part_3mf, export_part_3mf_bytes, validate_sdf_flushability, FlushabilityConfig,
    LinerMaterialProfile, PigmentPolicy, PrintProfileMetadata, SlicerTarget, SocketMaterialProfile,
    DEFAULT_SKIN_SAFE_BIOCOMPATIBILITY_STANDARD,
};

#[derive(Debug, Clone, Copy)]
struct SphereSdf {
    center: Point3<f64>,
    radius_mm: f64,
}

impl ScalarField for SphereSdf {
    fn eval(&self, p: Point3<f64>) -> f64 {
        (p - self.center).norm() - self.radius_mm
    }
}

impl IntervalField for SphereSdf {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        eval_lipschitz_interval(self, min, max, 1.0)
    }
}

/// Hollow spherical shell `r_inner <= ||p - c|| <= r_outer` (solid `< 0`, void `> 0`),
/// optionally punched by cylindrical/capsule drainage ports.
#[derive(Debug, Clone)]
struct HollowSphereField {
    center: Point3<f64>,
    r_inner_mm: f64,
    r_outer_mm: f64,
    ports: Vec<CapsuleSdf>,
}

impl HollowSphereField {
    fn shell_sdf(&self, p: Point3<f64>) -> f64 {
        let r = (p - self.center).norm();
        let mid = 0.5 * (self.r_inner_mm + self.r_outer_mm);
        let half_t = 0.5 * (self.r_outer_mm - self.r_inner_mm);
        (r - mid).abs() - half_t
    }
}

impl ScalarField for HollowSphereField {
    fn eval(&self, p: Point3<f64>) -> f64 {
        let mut d = self.shell_sdf(p);
        for port in &self.ports {
            // Subtract port: solid is max(shell, -port).
            d = d.max(-port.eval(p));
        }
        d
    }
}

impl IntervalField for HollowSphereField {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        let (r_min, r_max) = aabb_radial_bounds(self.center, min, max);
        let mid = 0.5 * (self.r_inner_mm + self.r_outer_mm);
        let half_t = 0.5 * (self.r_outer_mm - self.r_inner_mm);
        let (mut lo, mut hi) = band_interval(r_min, r_max, mid, half_t);
        for port in &self.ports {
            let (p_lo, p_hi) = port.eval_interval(min, max);
            lo = lo.max(-p_hi);
            hi = hi.max(-p_lo);
        }
        (lo, hi)
    }
}

/// Two disjoint closed hollow spheres for multi-component trapped cavity testing.
struct DualHollowSpheresField {
    a: HollowSphereField,
    b: HollowSphereField,
}

impl ScalarField for DualHollowSpheresField {
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.a.eval(p).min(self.b.eval(p))
    }
}

impl IntervalField for DualHollowSpheresField {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (a_lo, a_hi) = self.a.eval_interval(min, max);
        let (b_lo, b_hi) = self.b.eval_interval(min, max);
        (a_lo.min(b_lo), a_hi.min(b_hi))
    }
}

/// Open-top cylindrical liner shell with explicit distal + radial drainage channels.
struct OpenCylindricalLinerField {
    r_inner_mm: f64,
    thickness_mm: f64,
    z_min_mm: f64,
    z_max_mm: f64,
    ports: Vec<CapsuleSdf>,
}

impl ScalarField for OpenCylindricalLinerField {
    fn eval(&self, p: Point3<f64>) -> f64 {
        let r_xy = (p.x * p.x + p.y * p.y).sqrt();
        let radial_mid = self.r_inner_mm + 0.5 * self.thickness_mm;
        let radial_half = 0.5 * self.thickness_mm;
        let d_wall = (r_xy - radial_mid).abs() - radial_half;
        let z_mid = 0.5 * (self.z_min_mm + self.z_max_mm);
        let z_half = 0.5 * (self.z_max_mm - self.z_min_mm);
        let d_z = (p.z - z_mid).abs() - z_half;
        let mut d = d_wall.max(d_z);
        for port in &self.ports {
            d = d.max(-port.eval(p));
        }
        d
    }
}

impl IntervalField for OpenCylindricalLinerField {
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        // Compute exact radial XY distance bounds to Z axis.
        let min_x = if min.x <= 0.0 && 0.0 <= max.x {
            0.0
        } else {
            min.x.abs().min(max.x.abs())
        };
        let min_y = if min.y <= 0.0 && 0.0 <= max.y {
            0.0
        } else {
            min.y.abs().min(max.y.abs())
        };
        let max_x = min.x.abs().max(max.x.abs());
        let max_y = min.y.abs().max(max.y.abs());
        let r_lo = (min_x * min_x + min_y * min_y).sqrt();
        let r_hi = (max_x * max_x + max_y * max_y).sqrt();

        let radial_mid = self.r_inner_mm + 0.5 * self.thickness_mm;
        let radial_half = 0.5 * self.thickness_mm;
        let (w_lo, w_hi) = band_interval(r_lo, r_hi, radial_mid, radial_half);

        let z_mid = 0.5 * (self.z_min_mm + self.z_max_mm);
        let z_half = 0.5 * (self.z_max_mm - self.z_min_mm);
        let (z_lo, z_hi) = band_interval(min.z, max.z, z_mid, z_half);

        let mut lo = w_lo.max(z_lo);
        let mut hi = w_hi.max(z_hi);
        for port in &self.ports {
            let (p_lo, p_hi) = port.eval_interval(min, max);
            lo = lo.max(-p_hi);
            hi = hi.max(-p_lo);
        }
        (lo, hi)
    }
}

fn make_orthogonal_ports(center: Point3<f64>, r_inner: f64, r_outer: f64, port_radius: f64) -> Vec<CapsuleSdf> {
    let span_in = (r_inner - 2.0).max(0.0);
    let span_out = r_outer + 4.0;
    let mut ports = Vec::with_capacity(6);
    for axis in 0..3 {
        for sign in [-1.0, 1.0] {
            let mut a = center;
            let mut b = center;
            a[axis] += sign * span_in;
            b[axis] += sign * span_out;
            ports.push(CapsuleSdf::new(a, b, port_radius).expect("valid port capsule"));
        }
    }
    ports
}

fn unit_box_mesh() -> TriMesh {
    let vertices = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(10.0, 0.0, 0.0),
        Vec3::new(10.0, 10.0, 0.0),
        Vec3::new(0.0, 10.0, 0.0),
        Vec3::new(0.0, 0.0, 10.0),
        Vec3::new(10.0, 0.0, 10.0),
        Vec3::new(10.0, 10.0, 10.0),
        Vec3::new(0.0, 10.0, 10.0),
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

fn parse_stored_zip_utf8(zip: &[u8]) -> BTreeMap<String, String> {
    let eocd_off = zip.len() - 22;
    assert_eq!(&zip[eocd_off..eocd_off + 4], b"PK\x05\x06");
    let total_entries = u16::from_le_bytes([zip[eocd_off + 10], zip[eocd_off + 11]]) as usize;
    let mut entries = BTreeMap::new();
    let mut off = 0usize;
    for _ in 0..total_entries {
        assert_eq!(&zip[off..off + 4], b"PK\x03\x04");
        let comp_sz =
            u32::from_le_bytes([zip[off + 18], zip[off + 19], zip[off + 20], zip[off + 21]])
                as usize;
        let name_len = u16::from_le_bytes([zip[off + 26], zip[off + 27]]) as usize;
        let extra_len = u16::from_le_bytes([zip[off + 28], zip[off + 29]]) as usize;
        let name_start = off + 30;
        let data_start = name_start + name_len + extra_len;
        let data_end = data_start + comp_sz;
        let name = std::str::from_utf8(&zip[name_start..name_start + name_len])
            .unwrap()
            .to_string();
        let data = String::from_utf8(zip[data_start..data_end].to_vec()).unwrap();
        entries.insert(name, data);
        off = data_end;
    }
    entries
}

#[test]
fn hygiene_closed_hollow_sphere_fails_with_trapped_void_detected_at_half_mm() {
    let center = Point3::new(0.0, 0.0, 0.0);
    let r_inner = 15.0;
    let r_outer = 23.0;
    let sphere = HollowSphereField {
        center,
        r_inner_mm: r_inner,
        r_outer_mm: r_outer,
        ports: Vec::new(),
    };
    let limb = SphereSdf {
        center,
        radius_mm: r_inner,
    };
    let cfg = FlushabilityConfig::new(
        Point3::new(-28.0, -28.0, -28.0),
        Point3::new(28.0, 28.0, 28.0),
        r_outer - r_inner,
    )
    .expect("valid flushability config");

    let err = validate_sdf_flushability(&sphere, &limb, &cfg)
        .expect_err("closed hollow sphere must fail flushability");
    match err {
        OpError::TrappedVoidDetected {
            trapped_voxels,
            component_count,
            voxel_size_mm,
            ..
        } => {
            assert_eq!(component_count, 1, "expected 1 trapped inner cavity");
            assert!(
                trapped_voxels > 100_000,
                "expected ~113k trapped voxels inside R=15 mm sphere at 0.5 mm, got {trapped_voxels}"
            );
            assert!((voxel_size_mm - 0.5).abs() < 1e-12);
        }
        other => panic!("expected TrappedVoidDetected, got {other:?}"),
    }
}

#[test]
fn hygiene_multiple_closed_hollow_spheres_report_all_trapped_components() {
    let sphere_a = HollowSphereField {
        center: Point3::new(-18.0, 0.0, 0.0),
        r_inner_mm: 8.0,
        r_outer_mm: 14.0,
        ports: Vec::new(),
    };
    let sphere_b = HollowSphereField {
        center: Point3::new(18.0, 0.0, 0.0),
        r_inner_mm: 8.0,
        r_outer_mm: 14.0,
        ports: Vec::new(),
    };
    let dual = DualHollowSpheresField {
        a: sphere_a,
        b: sphere_b,
    };
    let limb = ConstantField::new(3.0).unwrap();
    let cfg = FlushabilityConfig::new(
        Point3::new(-36.0, -18.0, -18.0),
        Point3::new(36.0, 18.0, 18.0),
        6.0,
    )
    .unwrap();

    let err = validate_sdf_flushability(&dual, &limb, &cfg).expect_err("must detect 2 cavities");
    match err {
        OpError::TrappedVoidDetected {
            component_count,
            trapped_voxels,
            ..
        } => {
            assert_eq!(component_count, 2);
            assert!(trapped_voxels > 25_000);
        }
        other => panic!("expected TrappedVoidDetected, got {other:?}"),
    }
}

#[test]
fn hygiene_perforated_hollow_sphere_with_ge_2mm_ports_passes_and_prunes_bricks() {
    let center = Point3::new(0.0, 0.0, 0.0);
    let r_inner = 15.0;
    let r_outer = 23.0;
    let sphere = HollowSphereField {
        center,
        r_inner_mm: r_inner,
        r_outer_mm: r_outer,
        // 3.0 mm diameter ports (>= 2.0 mm hydraulic requirement).
        ports: make_orthogonal_ports(center, r_inner, r_outer, 1.5),
    };
    let limb = SphereSdf {
        center,
        radius_mm: r_inner,
    };
    let cfg = FlushabilityConfig::new(
        Point3::new(-28.0, -28.0, -28.0),
        Point3::new(28.0, 28.0, 28.0),
        r_outer - r_inner,
    )
    .unwrap();

    let report_a =
        validate_sdf_flushability(&sphere, &limb, &cfg).expect("3mm perforated sphere must pass");
    let report_b = validate_sdf_flushability(&sphere, &limb, &cfg).unwrap();

    assert_eq!(report_a.trapped_void_voxels, 0);
    assert_eq!(report_a.trapped_components, 0);
    assert!(
        report_a.min_channel_diameter_mm >= 2.0,
        "expected >= 2.0 mm channel diameter, got {}",
        report_a.min_channel_diameter_mm
    );
    assert!(
        report_a.flushable_void_fraction >= 0.85,
        "expected high flushable fraction, got {}",
        report_a.flushable_void_fraction
    );
    assert!(report_a.interior_void_voxels > 0);
    assert_eq!(report_a.drained_void_voxels, report_a.interior_void_voxels);
    assert!(
        report_a.active_bricks < report_a.total_bricks,
        "interval pruning should prune uniform bricks: active={} total={}",
        report_a.active_bricks,
        report_a.total_bricks
    );

    // Deterministic results across runs (ignoring wall-clock elapsed_ms).
    assert_eq!(report_a.trapped_void_voxels, report_b.trapped_void_voxels);
    assert_eq!(report_a.active_bricks, report_b.active_bricks);
    assert_eq!(report_a.total_bricks, report_b.total_bricks);
    assert_eq!(
        report_a.min_channel_diameter_mm,
        report_b.min_channel_diameter_mm
    );
    assert_eq!(
        report_a.flushable_void_fraction,
        report_b.flushable_void_fraction
    );
}

#[test]
fn hygiene_perforated_hollow_sphere_with_exact_2mm_ports_passes() {
    let center = Point3::new(0.0, 0.0, 0.0);
    let r_inner = 12.0;
    let r_outer = 18.0;
    let sphere = HollowSphereField {
        center,
        r_inner_mm: r_inner,
        r_outer_mm: r_outer,
        // Exact 2.0 mm diameter ports (radius = 1.0 mm) centered on origin.
        ports: make_orthogonal_ports(center, r_inner, r_outer, 1.0),
    };
    let limb = SphereSdf {
        center,
        radius_mm: r_inner,
    };
    let cfg = FlushabilityConfig::new(
        Point3::new(-22.0, -22.0, -22.0),
        Point3::new(22.0, 22.0, 22.0),
        r_outer - r_inner,
    )
    .unwrap();

    let report =
        validate_sdf_flushability(&sphere, &limb, &cfg).expect("2.0 mm ports must satisfy 2.0 mm threshold");
    assert_eq!(report.trapped_void_voxels, 0);
    assert!(report.min_channel_diameter_mm >= 2.0);
}

#[test]
fn hygiene_pinhole_bottleneck_below_2mm_fails_hydraulic_pore_check() {
    let center = Point3::new(0.0, 0.0, 0.0);
    let r_inner = 14.0;
    let r_outer = 22.0;
    let sphere = HollowSphereField {
        center,
        r_inner_mm: r_inner,
        r_outer_mm: r_outer,
        // 1.0 mm diameter pinholes (< 2.0 mm hydraulic pore requirement).
        ports: make_orthogonal_ports(center, r_inner, r_outer, 0.5),
    };
    let limb = SphereSdf {
        center,
        radius_mm: r_inner,
    };
    let cfg = FlushabilityConfig::new(
        Point3::new(-26.0, -26.0, -26.0),
        Point3::new(26.0, 26.0, 26.0),
        r_outer - r_inner,
    )
    .unwrap();

    let err = validate_sdf_flushability(&sphere, &limb, &cfg)
        .expect_err("1.0 mm pinhole bottleneck must fail 2.0 mm hydraulic pore check");
    assert!(
        matches!(err, OpError::DrainageViolation(_)),
        "expected DrainageViolation for narrow pore bottleneck, got {err:?}"
    );
}

#[test]
fn hygiene_open_top_cylindrical_liner_with_radial_ports_passes() {
    let r_inner = 30.0;
    let thickness = 6.0;
    let mut ports = Vec::new();
    for i in 0..8 {
        let theta = (i as f64) * std::f64::consts::FRAC_PI_4;
        let (s, c) = theta.sin_cos();
        ports.push(
            CapsuleSdf::new(
                Point3::new((r_inner - 2.0) * c, (r_inner - 2.0) * s, 20.0),
                Point3::new((r_inner + thickness + 3.0) * c, (r_inner + thickness + 3.0) * s, 20.0),
                2.0,
            )
            .unwrap(),
        );
    }

    let liner = OpenCylindricalLinerField {
        r_inner_mm: r_inner,
        thickness_mm: thickness,
        z_min_mm: 0.0,
        z_max_mm: 40.0,
        ports,
    };

    // Limb cylinder SDF `r_xy - r_inner` inside [z_min, z_max] approximated via Lipschitz wrapper.
    struct CylLimb {
        r_inner: f64,
    }
    impl ScalarField for CylLimb {
        fn eval(&self, p: Point3<f64>) -> f64 {
            (p.x * p.x + p.y * p.y).sqrt() - self.r_inner
        }
    }
    let limb = op_core::LipschitzIntervalField::new(CylLimb { r_inner }, 1.0).unwrap();

    let cfg = FlushabilityConfig::new(
        Point3::new(-40.0, -40.0, -4.0),
        Point3::new(40.0, 40.0, 44.0),
        thickness,
    )
    .unwrap();

    let report = validate_sdf_flushability(&liner, &limb, &cfg)
        .expect("open cylindrical liner with 4mm ports must pass");
    assert_eq!(report.trapped_void_voxels, 0);
    assert!(report.min_channel_diameter_mm >= 2.0);
    assert!(report.flushable_void_fraction >= 0.85);
}

#[test]
fn hygiene_invalid_flushability_configs_and_nan_fields_fail_loudly() {
    let err = FlushabilityConfig::new(
        Point3::new(10.0, 0.0, 0.0),
        Point3::new(0.0, 10.0, 10.0),
        6.0,
    )
    .expect_err("inverted AABB must fail");
    assert!(matches!(err, OpError::SdfError(_)));

    let valid = FlushabilityConfig::new(
        Point3::new(-10.0, -10.0, -10.0),
        Point3::new(10.0, 10.0, 10.0),
        6.0,
    )
    .unwrap();
    assert!(matches!(
        valid.clone().with_voxel_size_mm(0.0),
        Err(OpError::InvalidParameter { .. })
    ));
    assert!(matches!(
        valid.clone().with_min_hydraulic_pore_mm(-1.0),
        Err(OpError::InvalidParameter { .. })
    ));

    let nan_field = ConstantField { value: f64::NAN };
    let ok_limb = ConstantField::new(1.0).unwrap();
    let sdf_err = validate_sdf_flushability(&nan_field, &ok_limb, &valid)
        .expect_err("NaN SDF must fail loudly");
    assert!(matches!(sdf_err, OpError::SdfError(_)));
}

#[test]
fn hygiene_undyed_iso10993_tpu_profiles_embed_3mf_metadata_and_remain_serde_compatible() {
    let liner_profile =
        PrintProfileMetadata::for_tpu_liner(LinerMaterialProfile::Tpu85A, 0.4).unwrap();
    assert_eq!(liner_profile.pigment_policy, PigmentPolicy::UndyedNatural);
    assert_eq!(
        liner_profile.biocompatibility_standard.as_deref(),
        Some(DEFAULT_SKIN_SAFE_BIOCOMPATIBILITY_STANDARD)
    );

    let skin_safe_95 =
        PrintProfileMetadata::for_skin_safe_tpu_liner(LinerMaterialProfile::Tpu95A, 0.4).unwrap();
    assert_eq!(skin_safe_95.pigment_policy, PigmentPolicy::UndyedNatural);
    assert_eq!(
        skin_safe_95.biocompatibility_standard.as_deref(),
        Some("ISO 10993-5 / ISO 10993-10")
    );

    let mesh = unit_box_mesh();
    let bytes = export_part_3mf_bytes(&mesh, None, SlicerTarget::OrcaSlicer, &liner_profile)
        .expect("3mf export");
    let entries = parse_stored_zip_utf8(&bytes);
    let model_xml = &entries["3D/3dmodel.model"];
    assert!(
        model_xml.contains("<metadata name=\"op:colorant\">undyed_natural</metadata>"),
        "missing op:colorant metadata in model XML: {model_xml}"
    );
    assert!(
        model_xml.contains(
            "<metadata name=\"op:biocompatibility\">ISO 10993-5 / ISO 10993-10</metadata>"
        ),
        "missing op:biocompatibility metadata in model XML: {model_xml}"
    );

    // Dual-part bundle embeds ISO 10993 undyed tags on liner and leaves socket un-tagged for bio.
    let bundle = export_dual_part_3mf(
        &mesh,
        &mesh,
        SlicerTarget::PrusaSlicer,
        LinerMaterialProfile::Tpu85A,
        SocketMaterialProfile::Petg,
        0.4,
    )
    .unwrap();
    let liner_model = &parse_stored_zip_utf8(&bundle.liner_3mf_bytes)["3D/3dmodel.model"];
    assert!(liner_model.contains("undyed_natural"));
    assert!(liner_model.contains("ISO 10993-5 / ISO 10993-10"));

    // Legacy JSON without `pigment_policy` or `biocompatibility_standard` deserializes cleanly.
    let legacy_json = r#"{
        "part_name": "patient_liner_tpu",
        "material_tag": "TPU 85A",
        "nozzle_mm": 0.4,
        "perimeters": 2,
        "infill_pct": 100,
        "seam_position": "Aligned",
        "layer_height_mm": 0.2,
        "support_enabled": false
    }"#;
    let parsed: PrintProfileMetadata =
        serde_json::from_str(legacy_json).expect("legacy PrintProfileMetadata JSON must parse");
    assert_eq!(parsed.pigment_policy, PigmentPolicy::UndyedNatural);
    assert_eq!(parsed.biocompatibility_standard, None);
}
