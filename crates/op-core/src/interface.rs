//! Mechanical interface contract coupling the modular TPU liner and rigid outer socket.
//!
//! Right-handed Z-up (`+Z` proximal along the limb axis). All dimensions are strictly in `mm`.

use serde::{Deserialize, Serialize};

use crate::error::{OpError, OpResult};

/// Distal anti-rotation keyway geometry (male liner lug / female socket slot with clearance).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct KeywaySpec {
    /// Circumferential width of the male keyway lug (`mm`).
    pub width_mm: f64,
    /// Radial engagement depth of the keyway (`mm`).
    pub depth_mm: f64,
    /// Axial length along `+Z` from the distal apex (`mm`).
    pub length_mm: f64,
    /// Positive radial/lateral mating clearance between male liner lug and female socket slot (`mm`).
    pub radial_clearance_mm: f64,
    /// Angular orientation of the primary keyway around `+Z` (`deg`, 0 = `+X` lateral/medial per limb frame).
    pub azimuth_deg: f64,
    /// Number of evenly spaced keyway lobes around the distal circumference (`1` or `2` typical).
    pub count: u8,
}

impl Default for KeywaySpec {
    fn default() -> Self {
        Self {
            width_mm: 8.0,
            depth_mm: 2.5,
            length_mm: 18.0,
            radial_clearance_mm: 0.35,
            azimuth_deg: 0.0,
            count: 2,
        }
    }
}

impl KeywaySpec {
    /// Validates physical and printability constraints for the distal keyway.
    pub fn validate(&self) -> OpResult<()> {
        for (name, val) in [
            ("keyway.width_mm", self.width_mm),
            ("keyway.depth_mm", self.depth_mm),
            ("keyway.length_mm", self.length_mm),
            ("keyway.radial_clearance_mm", self.radial_clearance_mm),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(OpError::invalid_parameter(
                    name,
                    "must be finite and > 0 mm",
                ));
            }
        }
        if !self.azimuth_deg.is_finite() {
            return Err(OpError::invalid_parameter(
                "keyway.azimuth_deg",
                "must be finite",
            ));
        }
        if self.count == 0 {
            return Err(OpError::invalid_parameter(
                "keyway.count",
                "must be >= 1",
            ));
        }
        if self.radial_clearance_mm < 0.25 {
            return Err(OpError::invalid_parameter(
                "keyway.radial_clearance_mm",
                "FFF mating clearance must be >= 0.25 mm to prevent binding",
            ));
        }
        Ok(())
    }
}

/// Proximal circumferential retention brim lip geometry preventing pistoning.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct RetentionBrimSpec {
    /// Axial height of the proximal retention lip along `+Z` (`mm`).
    pub lip_height_mm: f64,
    /// Radial outward engagement protrusion of the retention lip (`mm`).
    pub lip_protrusion_mm: f64,
    /// Axial/radial snap clearance between liner lip and socket undercut (`mm`).
    pub axial_clearance_mm: f64,
    /// Smooth transition fillet radius (`mm`).
    pub fillet_radius_mm: f64,
}

impl Default for RetentionBrimSpec {
    fn default() -> Self {
        Self {
            lip_height_mm: 6.0,
            lip_protrusion_mm: 1.8,
            axial_clearance_mm: 0.35,
            fillet_radius_mm: 2.0,
        }
    }
}

impl RetentionBrimSpec {
    /// Validates retention brim dimensions.
    pub fn validate(&self) -> OpResult<()> {
        for (name, val) in [
            ("retention_brim.lip_height_mm", self.lip_height_mm),
            ("retention_brim.lip_protrusion_mm", self.lip_protrusion_mm),
            ("retention_brim.axial_clearance_mm", self.axial_clearance_mm),
            ("retention_brim.fillet_radius_mm", self.fillet_radius_mm),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(OpError::invalid_parameter(
                    name,
                    "must be finite and > 0 mm",
                ));
            }
        }
        if self.axial_clearance_mm < 0.25 {
            return Err(OpError::invalid_parameter(
                "retention_brim.axial_clearance_mm",
                "mating clearance must be >= 0.25 mm",
            ));
        }
        Ok(())
    }
}

/// Shared coupling specification between the compliant TPU liner and rigid outer socket.
///
/// Coordinate frame: right-handed Z-up (`+Z` proximal along limb axis), units strictly `mm`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct LinerSocketInterface {
    /// Nominal radial air/sliding clearance between liner outer surface and socket inner wall (`0.3–0.5 mm`).
    pub nominal_radial_clearance_mm: f64,
    /// Distal anti-rotation keyway feature dimensions.
    pub keyway: KeywaySpec,
    /// Proximal retention brim lip feature dimensions.
    pub retention_brim: RetentionBrimSpec,
}

impl Default for LinerSocketInterface {
    fn default() -> Self {
        Self {
            nominal_radial_clearance_mm: 0.4,
            keyway: KeywaySpec::default(),
            retention_brim: RetentionBrimSpec::default(),
        }
    }
}

impl LinerSocketInterface {
    /// Validates all interface clearances and feature dimensions.
    pub fn validate(&self) -> OpResult<()> {
        if !self.nominal_radial_clearance_mm.is_finite()
            || !(0.25..=2.0).contains(&self.nominal_radial_clearance_mm)
        {
            return Err(OpError::invalid_parameter(
                "nominal_radial_clearance_mm",
                "must be finite and within [0.25, 2.0] mm (nominal 0.3-0.5 mm)",
            ));
        }
        self.keyway.validate()?;
        self.retention_brim.validate()?;
        Ok(())
    }

    /// Computes total outward offset from rectified limb surface to rigid socket inner wall (`mm`).
    pub fn total_socket_inner_offset_mm(&self, liner_thickness_mm: f64) -> OpResult<f64> {
        self.validate()?;
        if !liner_thickness_mm.is_finite() || liner_thickness_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "liner_thickness_mm",
                "liner thickness must be finite and > 0 mm",
            ));
        }
        Ok(liner_thickness_mm + self.nominal_radial_clearance_mm)
    }
}
