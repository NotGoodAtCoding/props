//! Clinical annotation, deterministic ID, fit-history, and density-override contracts.
//!
//! All spatial coordinates are in right-handed Z-up millimeters (`mm`).

use std::fmt;
use std::str::FromStr;

use nalgebra::Point3;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::error::{OpError, OpResult};
use crate::field::{
    point3_serde, point_to_aabb_min_max_dist, validate_aabb, IntervalField, RbfKernel, ScalarField,
};
use crate::units::DeterministicRng;

/// Pure-Rust deterministic 128-bit clinical identifier serialized as an RFC 4122 UUID string.
///
/// Generated deterministically from [`DeterministicRng`] without OS entropy or `uuid`/`getrandom`
/// dependencies so tests, benchmarks, and `wasm32-unknown-unknown` builds remain reproducible.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(
    feature = "openapi",
    schema(
        value_type = String,
        format = "uuid",
        example = "550e8400-e29b-41d4-a716-446655440000"
    )
)]
pub struct ClinicalId([u8; 16]);

impl ClinicalId {
    /// Generates a deterministic RFC 4122 v4-formatted identifier from `rng`.
    pub fn from_rng(rng: &mut DeterministicRng) -> Self {
        let hi = rng.next_u64().to_be_bytes();
        let lo = rng.next_u64().to_be_bytes();
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&hi);
        bytes[8..].copy_from_slice(&lo);
        // Set RFC 4122 version (4) and variant (10xx).
        bytes[6] = (bytes[6] & 0x0f) | 0x40;
        bytes[8] = (bytes[8] & 0x3f) | 0x80;
        Self(bytes)
    }

    /// Generates a deterministic identifier directly from an explicit `u64` seed.
    pub fn from_seed(seed: u64) -> Self {
        let mut rng = DeterministicRng::new(seed);
        Self::from_rng(&mut rng)
    }

    /// Constructs a [`ClinicalId`] from raw 16-byte representation.
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    /// Returns the raw 16-byte representation.
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    /// Parses a standard 36-character hyphenated RFC 4122 UUID string (`8-4-4-4-12` hex).
    pub fn parse_str(s: &str) -> OpResult<Self> {
        let raw = s.as_bytes();
        if raw.len() != 36 {
            return Err(OpError::invalid_parameter(
                "clinical_id",
                format!(
                    "expected 36-character hyphenated UUID string, got {} bytes",
                    raw.len()
                ),
            ));
        }
        for idx in [8usize, 13, 18, 23] {
            if raw[idx] != b'-' {
                return Err(OpError::invalid_parameter(
                    "clinical_id",
                    format!("missing '-' separator at byte index {idx}"),
                ));
            }
        }

        let mut bytes = [0u8; 16];
        let mut out_idx = 0usize;
        let mut i = 0usize;
        while i < 36 {
            if raw[i] == b'-' {
                i += 1;
                continue;
            }
            let hi = decode_hex_nibble(raw[i]).ok_or_else(|| {
                OpError::invalid_parameter(
                    "clinical_id",
                    format!("invalid hex digit at byte index {i}"),
                )
            })?;
            let lo = decode_hex_nibble(raw[i + 1]).ok_or_else(|| {
                OpError::invalid_parameter(
                    "clinical_id",
                    format!("invalid hex digit at byte index {}", i + 1),
                )
            })?;
            bytes[out_idx] = (hi << 4) | lo;
            out_idx += 1;
            i += 2;
        }
        Ok(Self(bytes))
    }
}

#[inline]
fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

impl fmt::Display for ClinicalId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let b = &self.0;
        write!(
            f,
            "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], b[15]
        )
    }
}

impl FromStr for ClinicalId {
    type Err = OpError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_str(s)
    }
}

impl Serialize for ClinicalId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for ClinicalId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::parse_str(&s).map_err(serde::de::Error::custom)
    }
}

/// Patient-reported or clinician-observed socket/liner fit symptom category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum SymptomType {
    /// Erythema / localized skin redness.
    Redness,
    /// Friction or shear blistering.
    Blister,
    /// Localized bony prominence pressure pain.
    BonyPain,
    /// Soft-tissue pinching or skin fold entrapment.
    Pinching,
    /// Axial pistoning or rotational slippage indicating volume loss.
    Slippage,
}

impl SymptomType {
    /// Returns a human-readable label for UI and reporting.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Redness => "Redness",
            Self::Blister => "Blister",
            Self::BonyPain => "BonyPain",
            Self::Pinching => "Pinching",
            Self::Slippage => "Slippage",
        }
    }
}

impl fmt::Display for SymptomType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Resolution lifecycle status for a [`ClinicalAnnotation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum ResolutionStatus {
    /// Active unresolved fit issue.
    #[default]
    Open,
    /// Symptom improved after a rectification/liner revision, monitoring ongoing.
    Improved,
    /// Symptom confirmed resolved at follow-up.
    Resolved,
}

impl ResolutionStatus {
    /// Returns a human-readable status label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Open => "Open",
            Self::Improved => "Improved",
            Self::Resolved => "Resolved",
        }
    }
}

impl fmt::Display for ResolutionStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Clinician-pinned 3D anatomical symptom annotation mapped onto the limb/liner surface.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ClinicalAnnotation {
    /// Unique deterministic annotation identifier.
    pub id: ClinicalId,
    /// ISO-8601 timestamp string recording when the symptom was logged.
    pub timestamp: String,
    /// 3D anatomical surface coordinate (`mm`, right-handed Z-up).
    #[serde(with = "point3_serde")]
    #[cfg_attr(feature = "openapi", schema(value_type = Vec<f64>))]
    pub position_mm: Point3<f64>,
    /// Affected influence radius around `position_mm` (`mm`, strictly `> 0`).
    pub radius_mm: f64,
    /// Clinical symptom classification.
    pub symptom: SymptomType,
    /// Subjective/clinical severity score in `1..=5`.
    pub severity: u8,
    /// Optional linked non-destructive recipe modifier identifier generated for this pin.
    #[serde(default)]
    pub linked_modifier_id: Option<ClinicalId>,
    /// Optional liner/socket export version tag associated with this pin.
    #[serde(default)]
    pub linked_export_version: Option<String>,
    /// Follow-up symptom resolution tracking status.
    #[serde(default)]
    pub status: ResolutionStatus,
    /// Free-text clinical notes.
    #[serde(default)]
    pub notes: String,
}

impl ClinicalAnnotation {
    /// Constructs and validates a new [`ClinicalAnnotation`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: ClinicalId,
        timestamp: impl Into<String>,
        position_mm: Point3<f64>,
        radius_mm: f64,
        symptom: SymptomType,
        severity: u8,
        linked_modifier_id: Option<ClinicalId>,
        linked_export_version: Option<String>,
        status: ResolutionStatus,
        notes: impl Into<String>,
    ) -> OpResult<Self> {
        let ann = Self {
            id,
            timestamp: timestamp.into(),
            position_mm,
            radius_mm,
            symptom,
            severity,
            linked_modifier_id,
            linked_export_version,
            status,
            notes: notes.into(),
        };
        ann.validate()?;
        Ok(ann)
    }

    /// Validates finite coordinates, positive radius, and severity in `1..=5`.
    pub fn validate(&self) -> OpResult<()> {
        if !self.position_mm.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::invalid_parameter(
                "position_mm",
                "annotation coordinates must be finite",
            ));
        }
        if !self.radius_mm.is_finite() || self.radius_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "radius_mm",
                format!(
                    "annotation radius_mm must be finite and > 0, got {}",
                    self.radius_mm
                ),
            ));
        }
        if !(1..=5).contains(&self.severity) {
            return Err(OpError::invalid_parameter(
                "severity",
                format!("annotation severity must be in 1..=5, got {}", self.severity),
            ));
        }
        Ok(())
    }
}

/// Versioned liner/socket export record linking exported revisions to clinical annotations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct FitHistoryEntry {
    /// Unique deterministic fit-history entry identifier.
    pub id: ClinicalId,
    /// Human-readable export version label (e.g., `"v1.0"`, `"liner-r2"`).
    pub export_version: String,
    /// ISO-8601 timestamp string when the export/fit iteration was recorded.
    pub timestamp: String,
    /// Optional deterministic recipe hash or revision digest for traceability.
    #[serde(default)]
    pub recipe_hash: Option<String>,
    /// Annotations addressed or observed during this fit iteration.
    #[serde(default)]
    pub annotation_ids: Vec<ClinicalId>,
    /// Summary clinical notes for this revision.
    #[serde(default)]
    pub notes: String,
}

impl FitHistoryEntry {
    /// Constructs and validates a [`FitHistoryEntry`].
    pub fn new(
        id: ClinicalId,
        export_version: impl Into<String>,
        timestamp: impl Into<String>,
        recipe_hash: Option<String>,
        annotation_ids: Vec<ClinicalId>,
        notes: impl Into<String>,
    ) -> OpResult<Self> {
        let entry = Self {
            id,
            export_version: export_version.into(),
            timestamp: timestamp.into(),
            recipe_hash,
            annotation_ids,
            notes: notes.into(),
        };
        entry.validate()?;
        Ok(entry)
    }

    /// Validates that `export_version` is non-empty.
    pub fn validate(&self) -> OpResult<()> {
        if self.export_version.trim().is_empty() {
            return Err(OpError::invalid_parameter(
                "export_version",
                "fit history export_version must be non-empty",
            ));
        }
        Ok(())
    }
}

fn default_override_kernel() -> RbfKernel {
    RbfKernel::Gaussian
}

/// Localized radial relative-density override term (`IntervalField`-sound) driven by a clinical pin.
///
/// Evaluates `density_delta * kernel(||p - center_mm||, radius_mm)` so negative `density_delta`
/// softens the liner locally (e.g., `-0.15` over a `BonyPain` pin) while preserving conservative
/// interval bounds for `fidget` and FEA density queries.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct DensityOverrideTerm {
    /// Optional originating clinical annotation ID.
    #[serde(default)]
    pub annotation_id: Option<ClinicalId>,
    /// Override center in millimeters (`mm`, right-handed Z-up).
    #[serde(with = "point3_serde")]
    #[cfg_attr(feature = "openapi", schema(value_type = Vec<f64>))]
    pub center_mm: Point3<f64>,
    /// Characteristic influence radius (`mm`, strictly `> 0`).
    pub radius_mm: f64,
    /// Relative lattice density delta in `[-1.0, 1.0]` (e.g., `-0.15` for `-15%` local density).
    pub density_delta: f64,
    /// Monotonically non-increasing radial falloff kernel.
    #[serde(default = "default_override_kernel")]
    pub kernel: RbfKernel,
}

impl DensityOverrideTerm {
    /// Constructs and validates a [`DensityOverrideTerm`].
    pub fn new(
        annotation_id: Option<ClinicalId>,
        center_mm: Point3<f64>,
        radius_mm: f64,
        density_delta: f64,
        kernel: RbfKernel,
    ) -> OpResult<Self> {
        let term = Self {
            annotation_id,
            center_mm,
            radius_mm,
            density_delta,
            kernel,
        };
        term.validate()?;
        Ok(term)
    }

    /// Validates center coordinates, positive finite radius, and bounded finite `density_delta`.
    pub fn validate(&self) -> OpResult<()> {
        if !self.center_mm.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::invalid_parameter(
                "center_mm",
                "density override center_mm must be finite",
            ));
        }
        if !self.radius_mm.is_finite() || self.radius_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "radius_mm",
                format!(
                    "density override radius_mm must be finite and > 0, got {}",
                    self.radius_mm
                ),
            ));
        }
        if !self.density_delta.is_finite() || !(-1.0..=1.0).contains(&self.density_delta) {
            return Err(OpError::invalid_parameter(
                "density_delta",
                format!(
                    "density override density_delta must be finite and within [-1.0, 1.0], got {}",
                    self.density_delta
                ),
            ));
        }
        Ok(())
    }
}

impl ScalarField for DensityOverrideTerm {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        let r = (p - self.center_mm).norm();
        self.density_delta * self.kernel.eval_distance(r, self.radius_mm)
    }
}

impl IntervalField for DensityOverrideTerm {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        let (d_min, d_max) = point_to_aabb_min_max_dist(self.center_mm, min, max);
        // Both RbfKernel variants are monotonically non-increasing in r >= 0.
        let k_lo = self.kernel.eval_distance(d_max, self.radius_mm);
        let k_hi = self.kernel.eval_distance(d_min, self.radius_mm);
        if self.density_delta >= 0.0 {
            (self.density_delta * k_lo, self.density_delta * k_hi)
        } else {
            (self.density_delta * k_hi, self.density_delta * k_lo)
        }
    }
}
