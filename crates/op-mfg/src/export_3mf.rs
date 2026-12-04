//! Dual-schema `.3mf` archive exporter (`orcaslicer` | `prusaslicer`) using pure-Rust ZIP.
//!
//! Supports both legacy Stage 1 shell+modifier exports and dual-part modular prosthetic exports
//! (`patient_liner_tpu.3mf` and `patient_socket_rigid.3mf`) with slicer profile metadata.

use std::fmt::Write;

use serde::{Deserialize, Serialize};

use op_core::{OpError, OpResult, TriMesh};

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
