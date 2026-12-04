//! Dual-schema `.3mf` archive exporter (`orcaslicer` | `prusaslicer`) using pure-Rust ZIP.
//!
//! Supports both legacy Stage 1 shell+modifier exports and dual-part modular prosthetic exports
//! (`patient_liner_tpu.3mf` and `patient_socket_rigid.3mf`) with slicer profile metadata.

use std::collections::BTreeSet;
use std::fmt::Write;

use serde::{Deserialize, Serialize};

use op_core::{math3d, OpError, OpResult, TriMesh, Vec3};
use op_rectify::AnatomicalPatch;

/// Target desktop FFF slicer schema for `.3mf` metadata generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum SlicerTarget {
    OrcaSlicer,
    PrusaSlicer,
}

impl SlicerTarget {
    /// Parses `"orcaslicer"` or `"prusaslicer"` (case-insensitive).
    pub fn from_str_name(name: &str) -> OpResult<Self> {
        if name.eq_ignore_ascii_case("orcaslicer") {
            Ok(Self::OrcaSlicer)
        } else if name.eq_ignore_ascii_case("prusaslicer") {
            Ok(Self::PrusaSlicer)
        } else {
            Err(OpError::invalid_parameter(
                "target",
                format!("Unsupported slicer target {name:?}; choose prusaslicer or orcaslicer"),
            ))
        }
    }

    /// Canonical lowercase identifier string.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::OrcaSlicer => "orcaslicer",
            Self::PrusaSlicer => "prusaslicer",
        }
    }
}

/// Filament pigment / colorant policy for skin-contact O&P devices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum PigmentPolicy {
    /// Natural / undyed virgin polymer (default for skin-contact TPU liners to prevent dye leaching).
    #[default]
    UndyedNatural,
    /// Pigmented / dyed filament (suitable for outer structural components without prolonged skin contact).
    Pigmented,
}

impl PigmentPolicy {
    /// Canonical metadata token (`"undyed_natural"` or `"pigmented"`).
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::UndyedNatural => "undyed_natural",
            Self::Pigmented => "pigmented",
        }
    }
}

/// Default skin-contact biocompatibility standard tag for undyed virgin TPU liners.
pub const DEFAULT_SKIN_SAFE_BIOCOMPATIBILITY_STANDARD: &str = "ISO 10993-5 / ISO 10993-10";

/// Compliant liner TPU filament profile tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum LinerMaterialProfile {
    Tpu85A,
    Tpu95A,
}

impl LinerMaterialProfile {
    /// Canonical slicer material tag (`"TPU 85A"` or `"TPU 95A"`).
    pub const fn tag(&self) -> &'static str {
        match self {
            Self::Tpu85A => "TPU 85A",
            Self::Tpu95A => "TPU 95A",
        }
    }

    /// Recommended nozzle diameter (`mm`).
    pub const fn recommended_nozzle_mm(&self) -> f64 {
        0.4
    }

    /// Default filament pigment policy for skin-contact TPU liners (`UndyedNatural`).
    pub const fn default_pigment_policy(&self) -> PigmentPolicy {
        PigmentPolicy::UndyedNatural
    }

    /// Default biocompatibility standard for skin-contact TPU liners (`ISO 10993-5 / ISO 10993-10`).
    pub const fn biocompatibility_standard(&self) -> &'static str {
        DEFAULT_SKIN_SAFE_BIOCOMPATIBILITY_STANDARD
    }
}

/// Structural rigid outer socket filament profile tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum SocketMaterialProfile {
    Petg,
    PaCf,
}

impl SocketMaterialProfile {
    /// Canonical slicer material tag (`"PETG"` or `"PA-CF"`).
    pub const fn tag(&self) -> &'static str {
        match self {
            Self::Petg => "PETG",
            Self::PaCf => "PA-CF",
        }
    }

    /// Recommended nozzle diameter (`mm`, `0.6 mm` hardened nozzle for fiber-filled `PA-CF`).
    pub const fn recommended_nozzle_mm(&self) -> f64 {
        match self {
            Self::Petg => 0.4,
            Self::PaCf => 0.6,
        }
    }
}

/// Slicer Z-seam placement policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum SeamPosition {
    Aligned,
    Back,
    Nearest,
    Random,
}

impl SeamPosition {
    /// Lowercase slicer config token.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Aligned => "aligned",
            Self::Back => "back",
            Self::Nearest => "nearest",
            Self::Random => "random",
        }
    }
}

/// Slicer print profile metadata embedded into exported `.3mf` archives.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct PrintProfileMetadata {
    /// Logical object/part name inside the `.3mf` assembly.
    pub part_name: String,
    /// Material profile tag (`"TPU 85A"`, `"TPU 95A"`, `"PETG"`, `"PA-CF"`).
    pub material_tag: String,
    /// Recommended nozzle diameter (`mm`).
    pub nozzle_mm: f64,
    /// Wall perimeters / loops count.
    pub perimeters: u32,
    /// Sparse infill percentage (`0..=100`).
    pub infill_pct: u32,
    /// Z-seam placement policy.
    pub seam_position: SeamPosition,
    /// Recommended layer height (`mm`).
    pub layer_height_mm: f64,
    /// Whether slicer auto-supports are enabled (default `false` for self-supporting FFF).
    pub support_enabled: bool,
    /// Filament pigment policy (`UndyedNatural` by default for skin-contact TPU).
    #[serde(default)]
    pub pigment_policy: PigmentPolicy,
    /// Optional biocompatibility standard identifier (e.g. `"ISO 10993-5 / ISO 10993-10"`).
    #[serde(default)]
    pub biocompatibility_standard: Option<String>,
}

impl PrintProfileMetadata {
    /// Default undyed, ISO 10993-compatible slicer profile for a compliant skin-safe TPU liner
    /// (`patient_liner_tpu.3mf`).
    pub fn for_tpu_liner(material: LinerMaterialProfile, nozzle_mm: f64) -> OpResult<Self> {
        let profile = Self {
            part_name: "patient_liner_tpu".to_string(),
            material_tag: material.tag().to_string(),
            nozzle_mm,
            perimeters: 2,
            infill_pct: 100,
            seam_position: SeamPosition::Aligned,
            layer_height_mm: (nozzle_mm * 0.5).clamp(0.16, 0.28),
            support_enabled: false,
            pigment_policy: material.default_pigment_policy(),
            biocompatibility_standard: Some(material.biocompatibility_standard().to_string()),
        };
        profile.validate()?;
        Ok(profile)
    }

    /// Explicit skin-safe undyed ISO 10993 TPU liner profile constructor.
    pub fn for_skin_safe_tpu_liner(
        material: LinerMaterialProfile,
        nozzle_mm: f64,
    ) -> OpResult<Self> {
        Self::for_tpu_liner(material, nozzle_mm)
    }

    /// Undyed, ISO 10993-compatible slicer profile for a snap-in TPU volume shim kit (`1/2/3 mm`).
    pub fn for_volume_shim(
        material: LinerMaterialProfile,
        nozzle_mm: f64,
        layer_height_mm: f64,
    ) -> OpResult<Self> {
        let profile = Self {
            part_name: "patient_volume_shim_kit".to_string(),
            material_tag: material.tag().to_string(),
            nozzle_mm,
            perimeters: 2,
            infill_pct: 100,
            seam_position: SeamPosition::Aligned,
            layer_height_mm,
            support_enabled: false,
            pigment_policy: material.default_pigment_policy(),
            biocompatibility_standard: Some(material.biocompatibility_standard().to_string()),
        };
        profile.validate()?;
        Ok(profile)
    }

    /// Default slicer profile for a rigid outer prosthetic socket (`patient_socket_rigid.3mf`).
    pub fn for_rigid_socket(material: SocketMaterialProfile, nozzle_mm: f64) -> OpResult<Self> {
        let profile = Self {
            part_name: "patient_socket_rigid".to_string(),
            material_tag: material.tag().to_string(),
            nozzle_mm,
            perimeters: 5,
            infill_pct: 100,
            seam_position: SeamPosition::Back,
            layer_height_mm: (nozzle_mm * 0.5).clamp(0.16, 0.30),
            support_enabled: false,
            pigment_policy: PigmentPolicy::UndyedNatural,
            biocompatibility_standard: None,
        };
        profile.validate()?;
        Ok(profile)
    }

    /// Overrides the pigment policy (`UndyedNatural` vs `Pigmented`).
    pub fn with_pigment_policy(mut self, pigment_policy: PigmentPolicy) -> Self {
        self.pigment_policy = pigment_policy;
        self
    }

    /// Overrides the optional biocompatibility standard metadata tag.
    pub fn with_biocompatibility_standard(
        mut self,
        standard: Option<impl Into<String>>,
    ) -> OpResult<Self> {
        self.biocompatibility_standard = standard.map(Into::into);
        self.validate()?;
        Ok(self)
    }

    /// Validates profile parameters so no invalid slicer metadata is emitted.
    pub fn validate(&self) -> OpResult<()> {
        if self.part_name.trim().is_empty() {
            return Err(OpError::invalid_parameter(
                "part_name",
                "part_name must be non-empty",
            ));
        }
        if self.material_tag.trim().is_empty() {
            return Err(OpError::invalid_parameter(
                "material_tag",
                "material_tag must be non-empty",
            ));
        }
        if !self.nozzle_mm.is_finite() || !(0.15..=2.0).contains(&self.nozzle_mm) {
            return Err(OpError::invalid_parameter(
                "nozzle_mm",
                "nozzle_mm must be finite and within [0.15, 2.0] mm",
            ));
        }
        if self.perimeters == 0 {
            return Err(OpError::invalid_parameter(
                "perimeters",
                "perimeters must be >= 1",
            ));
        }
        if self.infill_pct > 100 {
            return Err(OpError::invalid_parameter(
                "infill_pct",
                "infill_pct must be within 0..=100",
            ));
        }
        if !self.layer_height_mm.is_finite()
            || self.layer_height_mm <= 0.0
            || self.layer_height_mm > self.nozzle_mm * 0.85
        {
            return Err(OpError::invalid_parameter(
                "layer_height_mm",
                "layer_height_mm must be finite within (0, 0.85 * nozzle_mm]",
            ));
        }
        if let Some(std_tag) = &self.biocompatibility_standard {
            if std_tag.trim().is_empty() {
                return Err(OpError::invalid_parameter(
                    "biocompatibility_standard",
                    "biocompatibility_standard must be non-empty when specified",
                ));
            }
        }
        Ok(())
    }
}

/// Dual-part slicer-ready `.3mf` bundle for modular TPU liner + rigid outer socket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DualPart3mfBundle {
    pub liner_filename: String,
    pub liner_3mf_bytes: Vec<u8>,
    pub socket_filename: String,
    pub socket_3mf_bytes: Vec<u8>,
}

fn xml_escape(input: &str) -> String {
    input
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn mesh_xml(obj_id: usize, name: &str, mesh: &TriMesh) -> String {
    let mut s = String::with_capacity(mesh.vertices.len() * 48 + mesh.faces.len() * 38 + 256);
    let _ = writeln!(
        s,
        "    <object id=\"{obj_id}\" name=\"{}\" type=\"model\">",
        xml_escape(name)
    );
    s.push_str("      <mesh>\n        <vertices>\n");
    for v in &mesh.vertices {
        let _ = writeln!(
            s,
            "          <vertex x=\"{:.4}\" y=\"{:.4}\" z=\"{:.4}\" />",
            v.x, v.y, v.z
        );
    }
    s.push_str("        </vertices>\n        <triangles>\n");
    for &[a, b, c] in &mesh.faces {
        let _ = writeln!(s, "          <triangle v1=\"{a}\" v2=\"{b}\" v3=\"{c}\" />");
    }
    s.push_str("        </triangles>\n      </mesh>\n    </object>");
    s
}

fn prusaslicer_config(infill_pct: u32, wall_loops: u32) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<config>\n\
  <object id=\"1\" instances_count=\"1\">\n\
    <metadata type=\"object\" key=\"name\" value=\"op_device_assembly\"/>\n\
    <volume firstid=\"0\" lastid=\"0\">\n\
      <metadata type=\"volume\" key=\"name\" value=\"device_shell\"/>\n\
    </volume>\n\
    <volume firstid=\"1\" lastid=\"1\">\n\
      <metadata type=\"volume\" key=\"name\" value=\"distal_reinforcement_modifier\"/>\n\
      <metadata type=\"volume\" key=\"modifier\" value=\"1\"/>\n\
      <metadata type=\"volume\" key=\"fill_density\" value=\"{infill_pct}%\"/>\n\
      <metadata type=\"volume\" key=\"perimeters\" value=\"{wall_loops}\"/>\n\
    </volume>\n\
  </object>\n\
</config>\n"
    )
}

fn orcaslicer_config(infill_pct: u32, wall_loops: u32) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<config>\n\
  <object id=\"1\">\n\
    <metadata key=\"name\" value=\"op_device_assembly\"/>\n\
    <part id=\"1\" subtype=\"normal_part\">\n\
      <metadata key=\"name\" value=\"device_shell\"/>\n\
      <metadata key=\"matrix\" value=\"1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\"/>\n\
    </part>\n\
    <part id=\"2\" subtype=\"modifier_part\">\n\
      <metadata key=\"name\" value=\"distal_reinforcement_modifier\"/>\n\
      <metadata key=\"sparse_infill_density\" value=\"{infill_pct}%\"/>\n\
      <metadata key=\"wall_loops\" value=\"{wall_loops}\"/>\n\
      <metadata key=\"matrix\" value=\"1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\"/>\n\
    </part>\n\
  </object>\n\
</config>\n"
    )
}

fn prusaslicer_part_config(profile: &PrintProfileMetadata, has_modifier: bool) -> String {
    let name = xml_escape(&profile.part_name);
    let mat = xml_escape(&profile.material_tag);
    let seam = profile.seam_position.as_str();
    let support_val = if profile.support_enabled { "1" } else { "0" };
    let modifier_block = if has_modifier {
        format!(
            "    <volume firstid=\"1\" lastid=\"1\">\n\
      <metadata type=\"volume\" key=\"name\" value=\"distal_reinforcement_modifier\"/>\n\
      <metadata type=\"volume\" key=\"modifier\" value=\"1\"/>\n\
      <metadata type=\"volume\" key=\"fill_density\" value=\"{}%\"/>\n\
      <metadata type=\"volume\" key=\"perimeters\" value=\"{}\"/>\n\
    </volume>\n",
            profile.infill_pct, profile.perimeters
        )
    } else {
        String::new()
    };

    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<config>\n\
  <object id=\"1\" instances_count=\"1\">\n\
    <metadata type=\"object\" key=\"name\" value=\"{name}\"/>\n\
    <metadata type=\"object\" key=\"filament_type\" value=\"{mat}\"/>\n\
    <metadata type=\"object\" key=\"nozzle_diameter\" value=\"{:.2}\"/>\n\
    <metadata type=\"object\" key=\"perimeters\" value=\"{}\"/>\n\
    <metadata type=\"object\" key=\"fill_density\" value=\"{}%\"/>\n\
    <metadata type=\"object\" key=\"seam_position\" value=\"{seam}\"/>\n\
    <metadata type=\"object\" key=\"layer_height\" value=\"{:.2}\"/>\n\
    <metadata type=\"object\" key=\"support_material\" value=\"{support_val}\"/>\n\
    <volume firstid=\"0\" lastid=\"0\">\n\
      <metadata type=\"volume\" key=\"name\" value=\"{name}\"/>\n\
      <metadata type=\"volume\" key=\"perimeters\" value=\"{}\"/>\n\
      <metadata type=\"volume\" key=\"fill_density\" value=\"{}%\"/>\n\
      <metadata type=\"volume\" key=\"seam_position\" value=\"{seam}\"/>\n\
    </volume>\n\
{modifier_block}\
  </object>\n\
</config>\n",
        profile.nozzle_mm,
        profile.perimeters,
        profile.infill_pct,
        profile.layer_height_mm,
        profile.perimeters,
        profile.infill_pct,
    )
}

fn orcaslicer_part_config(profile: &PrintProfileMetadata, has_modifier: bool) -> String {
    let name = xml_escape(&profile.part_name);
    let mat = xml_escape(&profile.material_tag);
    let seam = profile.seam_position.as_str();
    let support_val = if profile.support_enabled { "1" } else { "0" };
    let modifier_block = if has_modifier {
        format!(
            "    <part id=\"2\" subtype=\"modifier_part\">\n\
      <metadata key=\"name\" value=\"distal_reinforcement_modifier\"/>\n\
      <metadata key=\"sparse_infill_density\" value=\"{}%\"/>\n\
      <metadata key=\"wall_loops\" value=\"{}\"/>\n\
      <metadata key=\"matrix\" value=\"1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\"/>\n\
    </part>\n",
            profile.infill_pct, profile.perimeters
        )
    } else {
        String::new()
    };

    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<config>\n\
  <object id=\"1\">\n\
    <metadata key=\"name\" value=\"{name}\"/>\n\
    <metadata key=\"filament_type\" value=\"{mat}\"/>\n\
    <metadata key=\"nozzle_diameter\" value=\"{:.2}\"/>\n\
    <metadata key=\"wall_loops\" value=\"{}\"/>\n\
    <metadata key=\"sparse_infill_density\" value=\"{}%\"/>\n\
    <metadata key=\"seam_position\" value=\"{seam}\"/>\n\
    <metadata key=\"layer_height\" value=\"{:.2}\"/>\n\
    <metadata key=\"enable_support\" value=\"{support_val}\"/>\n\
    <part id=\"1\" subtype=\"normal_part\">\n\
      <metadata key=\"name\" value=\"{name}\"/>\n\
      <metadata key=\"filament_type\" value=\"{mat}\"/>\n\
      <metadata key=\"wall_loops\" value=\"{}\"/>\n\
      <metadata key=\"sparse_infill_density\" value=\"{}%\"/>\n\
      <metadata key=\"seam_position\" value=\"{seam}\"/>\n\
      <metadata key=\"matrix\" value=\"1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\"/>\n\
    </part>\n\
{modifier_block}\
  </object>\n\
</config>\n",
        profile.nozzle_mm,
        profile.perimeters,
        profile.infill_pct,
        profile.layer_height_mm,
        profile.perimeters,
        profile.infill_pct,
    )
}

fn crc32(data: &[u8]) -> u32 {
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

/// Builds a valid uncompressed (STORED) ZIP archive from `(name, bytes)` entries.
fn build_stored_zip(entries: &[(&str, &[u8])]) -> OpResult<Vec<u8>> {
    let mut out = Vec::new();
    let mut central = Vec::new();

    if entries.len() > u16::MAX as usize {
        return Err(OpError::Serialization(
            "too many ZIP entries for standard 3MF archive".to_string(),
        ));
    }

    for &(name, data) in entries {
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len()).map_err(|_| {
            OpError::Serialization(format!("ZIP entry name too long: {name}"))
        })?;
        let offset = u32::try_from(out.len()).map_err(|_| {
            OpError::Serialization("3MF ZIP archive exceeds 4 GiB limit".to_string())
        })?;
        let size = u32::try_from(data.len()).map_err(|_| {
            OpError::Serialization(format!("ZIP entry `{name}` exceeds 4 GiB limit"))
        })?;
        let checksum = crc32(data);

        // Local file header (PK\x03\x04)
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // method: stored
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        // Central directory header (PK\x01\x02)
        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central.extend_from_slice(&0u16.to_le_bytes()); // flags
        central.extend_from_slice(&0u16.to_le_bytes()); // method: stored
        central.extend_from_slice(&0u16.to_le_bytes()); // mod time
        central.extend_from_slice(&0u16.to_le_bytes()); // mod date
        central.extend_from_slice(&checksum.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&name_len.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // extra len
        central.extend_from_slice(&0u16.to_le_bytes()); // comment len
        central.extend_from_slice(&0u16.to_le_bytes()); // disk number
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attr
        central.extend_from_slice(&0u32.to_le_bytes()); // external attr
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }

    let cd_offset = u32::try_from(out.len()).map_err(|_| {
        OpError::Serialization("3MF ZIP central directory offset exceeds 4 GiB".to_string())
    })?;
    let cd_size = u32::try_from(central.len()).map_err(|_| {
        OpError::Serialization("3MF ZIP central directory size exceeds 4 GiB".to_string())
    })?;
    out.extend_from_slice(&central);

    let entry_count = entries.len() as u16;
    // End of central directory (PK\x05\x06)
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // disk num
    out.extend_from_slice(&0u16.to_le_bytes()); // cd start disk
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len
    Ok(out)
}

const CONTENT_TYPES_XML: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\n\
  <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\n\
  <Default Extension=\"model\" ContentType=\"application/vnd.ms-package.3dmanufacturing-3dmodel+xml\"/>\n\
  <Default Extension=\"config\" ContentType=\"text/xml\"/>\n\
</Types>\n";

const RELS_XML: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n\
  <Relationship Target=\"/3D/3dmodel.model\" Id=\"rel0\" Type=\"http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel\"/>\n\
</Relationships>\n";

fn build_3mf_archive(model_xml: &str, target: SlicerTarget, cfg_xml: &str) -> OpResult<Vec<u8>> {
    let cfg_path = match target {
        SlicerTarget::PrusaSlicer => "Metadata/Slic3r_PE_model.config",
        SlicerTarget::OrcaSlicer => "Metadata/model_settings.config",
    };
    build_stored_zip(&[
        ("[Content_Types].xml", CONTENT_TYPES_XML.as_bytes()),
        ("_rels/.rels", RELS_XML.as_bytes()),
        ("3D/3dmodel.model", model_xml.as_bytes()),
        (cfg_path, cfg_xml.as_bytes()),
    ])
}

/// Builds slicer-targeted `.3mf` archive bytes containing device shell + modifier volume.
pub fn export_3mf_bytes(
    shell_mesh: &TriMesh,
    modifier_mesh: &TriMesh,
    target: &str,
    infill_pct: u32,
    wall_loops: u32,
) -> OpResult<Vec<u8>> {
    shell_mesh.validate()?;
    modifier_mesh.validate()?;
    let target_enum = SlicerTarget::from_str_name(target)?;
    if infill_pct > 100 {
        return Err(OpError::invalid_parameter(
            "infill_pct",
            "infill_pct must be within 0..=100",
        ));
    }
    if wall_loops == 0 {
        return Err(OpError::invalid_parameter(
            "wall_loops",
            "wall_loops must be >= 1",
        ));
    }

    let obj_shell = mesh_xml(1, "device_shell", shell_mesh);
    let obj_mod = mesh_xml(2, "distal_reinforcement_modifier", modifier_mesh);
    let model_xml = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<model unit=\"millimeter\" xml:lang=\"en-US\" xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\">\n\
  <resources>\n\
{obj_shell}\n\
{obj_mod}\n\
  </resources>\n\
  <build>\n\
    <item objectid=\"1\" />\n\
    <item objectid=\"2\" />\n\
  </build>\n\
</model>\n"
    );

    let cfg_xml = match target_enum {
        SlicerTarget::PrusaSlicer => prusaslicer_config(infill_pct, wall_loops),
        SlicerTarget::OrcaSlicer => orcaslicer_config(infill_pct, wall_loops),
    };

    build_3mf_archive(&model_xml, target_enum, &cfg_xml)
}

/// Builds a slicer-ready `.3mf` archive for a single prosthetic part (with optional modifier mesh)
/// embedding recommended nozzle, perimeters, seam placement, and material profile metadata.
pub fn export_part_3mf_bytes(
    mesh: &TriMesh,
    modifier_mesh: Option<&TriMesh>,
    target: SlicerTarget,
    profile: &PrintProfileMetadata,
) -> OpResult<Vec<u8>> {
    mesh.validate()?;
    if let Some(m) = modifier_mesh {
        m.validate()?;
    }
    profile.validate()?;

    let obj_main = mesh_xml(1, &profile.part_name, mesh);
    let mut resources_xml = obj_main;
    let mut build_items = String::from("    <item objectid=\"1\" />\n");
    if let Some(m) = modifier_mesh {
        resources_xml.push('\n');
        resources_xml.push_str(&mesh_xml(2, "distal_reinforcement_modifier", m));
        build_items.push_str("    <item objectid=\"2\" />\n");
    }

    let colorant = profile.pigment_policy.as_str();
    let bio_meta = profile
        .biocompatibility_standard
        .as_deref()
        .map(|s| format!("\n  <metadata name=\"op:biocompatibility\">{}</metadata>", xml_escape(s)))
        .unwrap_or_default();

    let model_xml = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<model unit=\"millimeter\" xml:lang=\"en-US\" xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\">\n\
  <metadata name=\"Title\">{}</metadata>\n\
  <metadata name=\"Designer\">op-mfg</metadata>\n\
  <metadata name=\"op:slicer_target\">{}</metadata>\n\
  <metadata name=\"op:material\">{}</metadata>\n\
  <metadata name=\"op:colorant\">{colorant}</metadata>{bio_meta}\n\
  <metadata name=\"op:recommended_nozzle_mm\">{:.2}</metadata>\n\
  <metadata name=\"op:perimeters\">{}</metadata>\n\
  <metadata name=\"op:seam_position\">{}</metadata>\n\
  <resources>\n\
{resources_xml}\n\
  </resources>\n\
  <build>\n\
{build_items}\
  </build>\n\
</model>\n",
        xml_escape(&profile.part_name),
        target.as_str(),
        xml_escape(&profile.material_tag),
        profile.nozzle_mm,
        profile.perimeters,
        profile.seam_position.as_str(),
    );

    let has_modifier = modifier_mesh.is_some();
    let cfg_xml = match target {
        SlicerTarget::PrusaSlicer => prusaslicer_part_config(profile, has_modifier),
        SlicerTarget::OrcaSlicer => orcaslicer_part_config(profile, has_modifier),
    };

    build_3mf_archive(&model_xml, target, &cfg_xml)
}

/// Emits separate slicer-ready `.3mf` files for a modular TPU liner (`patient_liner_tpu.3mf`)
/// and rigid outer socket (`patient_socket_rigid.3mf`).
pub fn export_dual_part_3mf(
    liner_mesh: &TriMesh,
    socket_mesh: &TriMesh,
    target: SlicerTarget,
    liner_material: LinerMaterialProfile,
    socket_material: SocketMaterialProfile,
    nozzle_mm: f64,
) -> OpResult<DualPart3mfBundle> {
    let liner_profile = PrintProfileMetadata::for_tpu_liner(liner_material, nozzle_mm)?;
    let socket_nozzle = if matches!(socket_material, SocketMaterialProfile::PaCf) {
        nozzle_mm.max(SocketMaterialProfile::PaCf.recommended_nozzle_mm())
    } else {
        nozzle_mm
    };
    let socket_profile = PrintProfileMetadata::for_rigid_socket(socket_material, socket_nozzle)?;

    let liner_3mf_bytes = export_part_3mf_bytes(liner_mesh, None, target, &liner_profile)?;
    let socket_3mf_bytes = export_part_3mf_bytes(socket_mesh, None, target, &socket_profile)?;

    Ok(DualPart3mfBundle {
        liner_filename: "patient_liner_tpu.3mf".to_string(),
        liner_3mf_bytes,
        socket_filename: "patient_socket_rigid.3mf".to_string(),
        socket_3mf_bytes,
    })
}

/// Maximum patch azimuthal arc (`deg`) oriented convex-side-down (bowl-up) on the FFF bed.
pub const SUBTENDED_ARC_CONVEX_DOWN_MAX_DEG: f64 = 75.0;

/// Single mesh item to be shelf-packed onto a shared FFF build plate in a batch `.3mf` archive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct BatchPlatePart {
    /// Unique object/part name inside the `.3mf` assembly (e.g. `"shim_1mm"`).
    pub part_name: String,
    /// Oriented watertight solid mesh (`mm`, seated or seatable at `z_min = 0.0`).
    pub mesh: TriMesh,
}

impl BatchPlatePart {
    /// Creates and validates a [`BatchPlatePart`].
    pub fn new(part_name: impl Into<String>, mesh: TriMesh) -> OpResult<Self> {
        let part_name = part_name.into();
        if part_name.trim().is_empty() {
            return Err(OpError::invalid_parameter(
                "part_name",
                "BatchPlatePart part_name must be non-empty",
            ));
        }
        mesh.validate()?;
        Ok(Self { part_name, mesh })
    }
}

/// Deterministically shelf-packed part placement on `[0, plate_x] x [0, plate_y]` at `z_min = 0.0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct PackedPlatePart {
    /// Object/part name inside the `.3mf` assembly.
    pub part_name: String,
    /// Mesh translated (and optionally rotated `+90 deg` around `+Z`) onto the build plate.
    pub mesh: TriMesh,
    /// Axis-aligned minimum corner `[x_min, y_min, z_min]` (`mm`, `z_min == 0.0`).
    pub bbox_min_mm: [f64; 3],
    /// Axis-aligned maximum corner `[x_max, y_max, z_max]` (`mm`).
    pub bbox_max_mm: [f64; 3],
    /// Whether the part was rotated `+90 deg` around `+Z` to minimize shelf depth.
    pub rotated_90_deg: bool,
}

/// Orients a volume shim mesh for support-free / minimal-bed-contact FFF printing and seats it at `Z = 0`.
///
/// - When `patch.subtended_arc_deg <= 75.0`, rotates the shim **convex-side-down, bowl-up**
///   (`patch.mean_normal` mapped to `-Z`, limb proximal tangent mapped to `+Y`) so the concave
///   interior and 45°-beveled keying nubs face `+Z`.
/// - Otherwise (`subtended_arc_deg > 75.0`), keeps the shim **upright on its distal edge** (`+Z`
///   proximal) while aligning the horizontal projection of `patch.mean_normal` to `-Y`.
///
/// Always applies a proper rigid rotation (`det = +1`) and translates so `z_min == 0.0`.
pub fn orient_shim_for_print_plate(mesh: &TriMesh, patch: &AnatomicalPatch) -> OpResult<TriMesh> {
    orient_shim_with_normal(mesh, patch.mean_normal, patch.subtended_arc_deg)
}

/// Orients a volume shim mesh using explicit `(mean_normal, subtended_arc_deg)` and seats it at `Z = 0`.
pub fn orient_shim_with_normal(
    mesh: &TriMesh,
    mean_normal: Vec3,
    subtended_arc_deg: f64,
) -> OpResult<TriMesh> {
    mesh.validate()?;
    if !subtended_arc_deg.is_finite() || !(0.0..=360.0 + 1e-6).contains(&subtended_arc_deg) {
        return Err(OpError::invalid_parameter(
            "subtended_arc_deg",
            format!("subtended_arc_deg must be finite within [0, 360], got {subtended_arc_deg}"),
        ));
    }
    let n_norm = math3d::v_norm(mean_normal);
    if !mean_normal.is_finite() || n_norm <= 1e-6 {
        return Err(OpError::invalid_parameter(
            "mean_normal",
            "mean_normal must be a finite non-zero vector",
        ));
    }
    let n = math3d::v_scale(mean_normal, 1.0 / n_norm);

    let (basis_x, basis_y, basis_z) = if subtended_arc_deg <= SUBTENDED_ARC_CONVEX_DOWN_MAX_DEG {
        // Convex-side-down, bowl-up: map outward `n` -> -Z, so `-n` maps to +Z.
        let b_z = math3d::v_scale(n, -1.0);
        let z_limb = Vec3::new(0.0, 0.0, 1.0);
        let proj = math3d::v_sub(z_limb, math3d::v_scale(n, math3d::v_dot(z_limb, n)));
        let b_y = if math3d::v_norm(proj) > 1e-6 {
            math3d::v_unit(proj, Vec3::new(0.0, 1.0, 0.0))
        } else {
            let fallback = if n.x.abs() < 0.9 {
                Vec3::new(1.0, 0.0, 0.0)
            } else {
                Vec3::new(0.0, 1.0, 0.0)
            };
            let p_fb = math3d::v_sub(fallback, math3d::v_scale(n, math3d::v_dot(fallback, n)));
            math3d::v_unit(p_fb, Vec3::new(0.0, 1.0, 0.0))
        };
        let b_x = math3d::v_unit(math3d::v_cross(b_y, b_z), Vec3::new(1.0, 0.0, 0.0));
        // Re-orthogonalize b_y so (b_x, b_y, b_z) is strictly orthonormal right-handed (det = +1).
        let b_y = math3d::v_unit(math3d::v_cross(b_z, b_x), b_y);
        (b_x, b_y, b_z)
    } else {
        // Upright on distal edge: preserve +Z proximal upward and align radial XY normal to -Y.
        let b_z = Vec3::new(0.0, 0.0, 1.0);
        let h_len = n.x.hypot(n.y);
        if h_len > 1e-6 {
            let hx = n.x / h_len;
            let hy = n.y / h_len;
            let b_y = Vec3::new(-hx, -hy, 0.0);
            let b_x = Vec3::new(-hy, hx, 0.0);
            (b_x, b_y, b_z)
        } else {
            (
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                b_z,
            )
        }
    };

    let rotated = mesh.transformed(|p| {
        Vec3::new(
            math3d::v_dot(basis_x, p),
            math3d::v_dot(basis_y, p),
            math3d::v_dot(basis_z, p),
        )
    });
    let (bmin, bmax) = rotated.bounds();
    let cx = 0.5 * (bmin.x + bmax.x);
    let cy = 0.5 * (bmin.y + bmax.y);
    Ok(rotated.transformed(|p| Vec3::new(p.x - cx, p.y - cy, p.z - bmin.z)))
}

fn rotate_mesh_z_90(mesh: &TriMesh) -> TriMesh {
    mesh.transformed(|p| Vec3::new(-p.y, p.x, p.z))
}

fn seat_mesh_at_origin_slot(mesh: &TriMesh, place_x: f64, place_y: f64) -> TriMesh {
    let (bmin, _) = mesh.bounds();
    let dx = place_x - bmin.x;
    let dy = place_y - bmin.y;
    let dz = -bmin.z;
    mesh.transformed(|p| Vec3::new(p.x + dx, p.y + dy, p.z + dz))
}

/// Deterministically shelf-packs `parts` onto `[0, plate_size_mm[0]] x [0, plate_size_mm[1]]`
/// with minimum spacing `gap_mm` and `z_min == 0.0`.
///
/// Fails loudly with [`OpError::DfmViolation`] (`build_plate_overflow`) if any part cannot fit
/// within the build plate envelope.
pub fn pack_parts_on_plate(
    parts: &[BatchPlatePart],
    plate_size_mm: [f64; 2],
    gap_mm: f64,
) -> OpResult<Vec<PackedPlatePart>> {
    if parts.is_empty() {
        return Err(OpError::invalid_parameter(
            "parts",
            "pack_parts_on_plate requires at least one part",
        ));
    }
    let [plate_x, plate_y] = plate_size_mm;
    if !plate_x.is_finite() || !plate_y.is_finite() || plate_x <= 0.0 || plate_y <= 0.0 {
        return Err(OpError::invalid_parameter(
            "plate_size_mm",
            format!("plate_size_mm must be finite and > 0 mm, got [{plate_x}, {plate_y}]"),
        ));
    }
    if !gap_mm.is_finite() || gap_mm < 0.0 {
        return Err(OpError::invalid_parameter(
            "gap_mm",
            format!("gap_mm must be finite and >= 0 mm, got {gap_mm}"),
        ));
    }

    let mut seen_names = BTreeSet::new();
    struct Candidate {
        orig_idx: usize,
        width: f64,
        depth: f64,
        rotated_90: bool,
        oriented_mesh: TriMesh,
    }
    let mut candidates = Vec::with_capacity(parts.len());

    for (orig_idx, part) in parts.iter().enumerate() {
        if part.part_name.trim().is_empty() {
            return Err(OpError::invalid_parameter(
                "part_name",
                format!("part at index {orig_idx} has an empty part_name"),
            ));
        }
        if !seen_names.insert(part.part_name.clone()) {
            return Err(OpError::invalid_parameter(
                "part_name",
                format!("duplicate part_name `{}` in batch plate", part.part_name),
            ));
        }
        part.mesh.validate()?;

        let (bmin, bmax) = part.mesh.bounds();
        let dx = bmax.x - bmin.x;
        let dy = bmax.y - bmin.y;
        let fits_0 = dx <= plate_x + 1e-9 && dy <= plate_y + 1e-9;
        let fits_90 = dy <= plate_x + 1e-9 && dx <= plate_y + 1e-9;

        if !fits_0 && !fits_90 {
            return Err(OpError::dfm_violation(
                "build_plate_overflow",
                format!(
                    "part `{}` ({dx:.2} x {dy:.2} mm) exceeds build plate [{plate_x:.1} x {plate_y:.1}] mm",
                    part.part_name
                ),
            ));
        }

        // Choose orientation minimizing shelf depth `d`, preferring 0 deg on ties.
        let rotate_90 = if fits_0 && fits_90 {
            dx + 1e-9 < dy
        } else {
            !fits_0 && fits_90
        };

        let (width, depth, oriented_mesh) = if rotate_90 {
            (dy, dx, rotate_mesh_z_90(&part.mesh))
        } else {
            (dx, dy, part.mesh.clone())
        };

        candidates.push(Candidate {
            orig_idx,
            width,
            depth,
            rotated_90: rotate_90,
            oriented_mesh,
        });
    }

    // First-Fit Decreasing Height deterministic shelf packing.
    candidates.sort_by(|a, b| {
        b.depth
            .total_cmp(&a.depth)
            .then_with(|| b.width.total_cmp(&a.width))
            .then_with(|| a.orig_idx.cmp(&b.orig_idx))
    });

    struct Shelf {
        y_start: f64,
        height: f64,
        x_cursor: f64,
    }
    let mut shelves: Vec<Shelf> = Vec::new();
    let mut next_shelf_y = 0.0_f64;
    let mut placed_by_orig: Vec<Option<PackedPlatePart>> = vec![None; parts.len()];

    for cand in candidates {
        let mut chosen_slot = None;
        for shelf in &mut shelves {
            if cand.depth <= shelf.height + 1e-9 {
                let x_place = shelf.x_cursor + gap_mm;
                if x_place + cand.width <= plate_x + 1e-9 {
                    shelf.x_cursor = x_place + cand.width;
                    chosen_slot = Some((x_place, shelf.y_start));
                    break;
                }
            }
        }

        let (place_x, place_y) = match chosen_slot {
            Some(pos) => pos,
            None => {
                let y_start = if shelves.is_empty() {
                    0.0
                } else {
                    next_shelf_y + gap_mm
                };
                if y_start + cand.depth > plate_y + 1e-9 || cand.width > plate_x + 1e-9 {
                    return Err(OpError::dfm_violation(
                        "build_plate_overflow",
                        format!(
                            "part `{}` ({:.2} x {:.2} mm) cannot fit onto [{plate_x:.1} x {plate_y:.1}] mm plate with {gap_mm:.1} mm gap",
                            parts[cand.orig_idx].part_name, cand.width, cand.depth
                        ),
                    ));
                }
                shelves.push(Shelf {
                    y_start,
                    height: cand.depth,
                    x_cursor: cand.width,
                });
                next_shelf_y = y_start + cand.depth;
                (0.0, y_start)
            }
        };

        let placed_mesh = seat_mesh_at_origin_slot(&cand.oriented_mesh, place_x, place_y);
        let (pmin, pmax) = placed_mesh.bounds();
        placed_by_orig[cand.orig_idx] = Some(PackedPlatePart {
            part_name: parts[cand.orig_idx].part_name.clone(),
            mesh: placed_mesh,
            bbox_min_mm: [pmin.x, pmin.y, pmin.z],
            bbox_max_mm: [pmax.x, pmax.y, pmax.z],
            rotated_90_deg: cand.rotated_90,
        });
    }

    placed_by_orig
        .into_iter()
        .enumerate()
        .map(|(i, slot)| {
            slot.ok_or_else(|| {
                OpError::InvalidGeometry(format!("internal packing error for part index {i}"))
            })
        })
        .collect()
}

fn prusaslicer_batch_config(packed: &[PackedPlatePart], profile: &PrintProfileMetadata) -> String {
    let mat = xml_escape(&profile.material_tag);
    let seam = profile.seam_position.as_str();
    let support_val = if profile.support_enabled { "1" } else { "0" };
    let mut out = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<config>\n");
    for (idx, part) in packed.iter().enumerate() {
        let obj_id = idx + 1;
        let name = xml_escape(&part.part_name);
        let _ = write!(
            out,
            "  <object id=\"{obj_id}\" instances_count=\"1\">\n\
             \x20   <metadata type=\"object\" key=\"name\" value=\"{name}\"/>\n\
             \x20   <metadata type=\"object\" key=\"filament_type\" value=\"{mat}\"/>\n\
             \x20   <metadata type=\"object\" key=\"nozzle_diameter\" value=\"{:.2}\"/>\n\
             \x20   <metadata type=\"object\" key=\"perimeters\" value=\"{}\"/>\n\
             \x20   <metadata type=\"object\" key=\"fill_density\" value=\"{}%\"/>\n\
             \x20   <metadata type=\"object\" key=\"seam_position\" value=\"{seam}\"/>\n\
             \x20   <metadata type=\"object\" key=\"layer_height\" value=\"{:.2}\"/>\n\
             \x20   <metadata type=\"object\" key=\"support_material\" value=\"{support_val}\"/>\n\
             \x20   <volume firstid=\"0\" lastid=\"0\">\n\
             \x20     <metadata type=\"volume\" key=\"name\" value=\"{name}\"/>\n\
             \x20     <metadata type=\"volume\" key=\"perimeters\" value=\"{}\"/>\n\
             \x20     <metadata type=\"volume\" key=\"fill_density\" value=\"{}%\"/>\n\
             \x20     <metadata type=\"volume\" key=\"seam_position\" value=\"{seam}\"/>\n\
             \x20   </volume>\n\
             \x20 </object>\n",
            profile.nozzle_mm,
            profile.perimeters,
            profile.infill_pct,
            profile.layer_height_mm,
            profile.perimeters,
            profile.infill_pct,
        );
    }
    out.push_str("</config>\n");
    out
}

fn orcaslicer_batch_config(packed: &[PackedPlatePart], profile: &PrintProfileMetadata) -> String {
    let mat = xml_escape(&profile.material_tag);
    let seam = profile.seam_position.as_str();
    let support_val = if profile.support_enabled { "1" } else { "0" };
    let mut out = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<config>\n");
    for (idx, part) in packed.iter().enumerate() {
        let obj_id = idx + 1;
        let name = xml_escape(&part.part_name);
        let _ = write!(
            out,
            "  <object id=\"{obj_id}\">\n\
             \x20   <metadata key=\"name\" value=\"{name}\"/>\n\
             \x20   <metadata key=\"filament_type\" value=\"{mat}\"/>\n\
             \x20   <metadata key=\"nozzle_diameter\" value=\"{:.2}\"/>\n\
             \x20   <metadata key=\"wall_loops\" value=\"{}\"/>\n\
             \x20   <metadata key=\"sparse_infill_density\" value=\"{}%\"/>\n\
             \x20   <metadata key=\"seam_position\" value=\"{seam}\"/>\n\
             \x20   <metadata key=\"layer_height\" value=\"{:.2}\"/>\n\
             \x20   <metadata key=\"enable_support\" value=\"{support_val}\"/>\n\
             \x20   <part id=\"1\" subtype=\"normal_part\">\n\
             \x20     <metadata key=\"name\" value=\"{name}\"/>\n\
             \x20     <metadata key=\"filament_type\" value=\"{mat}\"/>\n\
             \x20     <metadata key=\"wall_loops\" value=\"{}\"/>\n\
             \x20     <metadata key=\"sparse_infill_density\" value=\"{}%\"/>\n\
             \x20     <metadata key=\"seam_position\" value=\"{seam}\"/>\n\
             \x20     <metadata key=\"matrix\" value=\"1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\"/>\n\
             \x20   </part>\n\
             \x20 </object>\n",
            profile.nozzle_mm,
            profile.perimeters,
            profile.infill_pct,
            profile.layer_height_mm,
            profile.perimeters,
            profile.infill_pct,
        );
    }
    out.push_str("</config>\n");
    out
}

/// Shelf-packs `parts` onto a single `[0, plate_size_mm[0]] x [0, plate_size_mm[1]]` FFF build
/// plate at `z_min == 0.0` and exports all objects inside one valid multi-object `.3mf` archive.
pub fn export_batch_plate_3mf_bytes(
    parts: &[BatchPlatePart],
    plate_size_mm: [f64; 2],
    gap_mm: f64,
    target: SlicerTarget,
    profile: &PrintProfileMetadata,
) -> OpResult<Vec<u8>> {
    profile.validate()?;
    let packed = pack_parts_on_plate(parts, plate_size_mm, gap_mm)?;

    let mut resources_xml = String::new();
    let mut build_items = String::new();
    for (idx, part) in packed.iter().enumerate() {
        let obj_id = idx + 1;
        if idx > 0 {
            resources_xml.push('\n');
        }
        resources_xml.push_str(&mesh_xml(obj_id, &part.part_name, &part.mesh));
        let _ = writeln!(build_items, "    <item objectid=\"{obj_id}\" />");
    }

    let colorant = profile.pigment_policy.as_str();
    let bio_meta = profile
        .biocompatibility_standard
        .as_deref()
        .map(|s| format!("\n  <metadata name=\"op:biocompatibility\">{}</metadata>", xml_escape(s)))
        .unwrap_or_default();

    let model_xml = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<model unit=\"millimeter\" xml:lang=\"en-US\" xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\">\n\
  <metadata name=\"Title\">{}</metadata>\n\
  <metadata name=\"Designer\">op-mfg</metadata>\n\
  <metadata name=\"op:slicer_target\">{}</metadata>\n\
  <metadata name=\"op:material\">{}</metadata>\n\
  <metadata name=\"op:colorant\">{colorant}</metadata>{bio_meta}\n\
  <metadata name=\"op:recommended_nozzle_mm\">{:.2}</metadata>\n\
  <metadata name=\"op:perimeters\">{}</metadata>\n\
  <metadata name=\"op:seam_position\">{}</metadata>\n\
  <metadata name=\"op:batch_plate_count\">{}</metadata>\n\
  <metadata name=\"op:plate_size_mm\">{:.2}x{:.2}</metadata>\n\
  <resources>\n\
{resources_xml}\n\
  </resources>\n\
  <build>\n\
{build_items}\
  </build>\n\
</model>\n",
        xml_escape(&profile.part_name),
        target.as_str(),
        xml_escape(&profile.material_tag),
        profile.nozzle_mm,
        profile.perimeters,
        profile.seam_position.as_str(),
        packed.len(),
        plate_size_mm[0],
        plate_size_mm[1],
    );

    let cfg_xml = match target {
        SlicerTarget::PrusaSlicer => prusaslicer_batch_config(&packed, profile),
        SlicerTarget::OrcaSlicer => orcaslicer_batch_config(&packed, profile),
    };

    build_3mf_archive(&model_xml, target, &cfg_xml)
}
