//! Clinical annotation "Suggest Relief" engine generating non-destructive [`OpRecipe`]
//! modifiers, [`DensityOverrideTerm`] softening fields, and targeted shim patch flags.
//!
//! Coordinates are strictly right-handed Z-up millimeters (`mm`).

use nalgebra::Point3;
use op_core::{
    point3_serde, ClinicalAnnotation, ClinicalId, DensityOverrideTerm, DeterministicRng, OpResult,
    RbfKernel, ResolutionStatus, SymptomType,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::recipe::OpRecipe;

/// Standardized snap-in volume shim thicknesses (`mm`) recommended for [`SymptomType::Slippage`].
pub const RECOMMENDED_SHIM_THICKNESSES_MM: [f64; 3] = [1.0, 2.0, 3.0];

/// Non-destructive CAD/CAM adjustment suggested for a [`ClinicalAnnotation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum SuggestedAdjustment {
    /// Localized outward Gaussian relief (`+1.5..+3.0 mm`) paired with a local lattice
    /// density softening term (`-0.10..=-0.20`).
    LocalRelief {
        /// Deterministic modifier identifier linked to [`ClinicalAnnotation::linked_modifier_id`].
        modifier_id: ClinicalId,
        /// Operation `"id"` string (`"ann_<annotation_id>"`) inside [`OpRecipe::operations`].
        operation_id: String,
        /// Linked `"sculpt_stroke"` operation ready for [`OpRecipe::upsert_operation`].
        #[cfg_attr(feature = "openapi", schema(value_type = Object))]
        recipe_operation: Value,
        /// Outward Gaussian relief amplitude (`mm`, in `[1.5, 3.0]`).
        relief_offset_mm: f64,
        /// `IntervalField`-sound localized density softening term (`-0.10..=-0.20`).
        density_override: DensityOverrideTerm,
    },
    /// Pistoning / volume-loss slippage flag recommending targeted snap-in volume shims.
    VolumeShimPatch {
        /// Originating clinical annotation identifier.
        annotation_id: ClinicalId,
        /// Anatomical patch center (`mm`, right-handed Z-up).
        #[serde(with = "point3_serde")]
        #[cfg_attr(feature = "openapi", schema(value_type = Vec<f64>))]
        center_mm: Point3<f64>,
        /// Patch influence radius (`mm`).
        radius_mm: f64,
        /// Standardized snap-in shim thicknesses (`mm`).
        recommended_thicknesses_mm: [f64; 3],
    },
}

/// Returns the deterministic [`OpRecipe`] operation `"id"` associated with `annotation_id`.
pub fn annotation_operation_id(annotation_id: ClinicalId) -> String {
    format!("ann_{annotation_id}")
}

/// Deterministically derives a modifier [`ClinicalId`] from an annotation's [`ClinicalId`].
pub fn deterministic_modifier_id(annotation_id: ClinicalId) -> ClinicalId {
    let bytes = annotation_id.as_bytes();
    let lo = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
    let hi = u64::from_le_bytes(bytes[8..].try_into().expect("8 bytes"));
    let seed = lo ^ hi.rotate_left(17) ^ 0x6f70_5f6d_6f64_6966;
    let mut rng = DeterministicRng::new(seed);
    let mixed = rng.next_u64() ^ hi.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut mod_rng = DeterministicRng::new(mixed);
    ClinicalId::from_rng(&mut mod_rng)
}

/// Maps a validated [`ClinicalAnnotation`] to a deterministic [`SuggestedAdjustment`].
///
/// - [`SymptomType::BonyPain`], [`SymptomType::Redness`], [`SymptomType::Blister`], and
///   [`SymptomType::Pinching`] map to a linked `"sculpt_stroke"` Gaussian outward relief
///   (`+1.5..+3.0 mm` scaled linearly by `severity` `1..=5`) and a [`DensityOverrideTerm`]
///   (`-0.10..=-0.20`, with median severity `3` at `-0.15`).
/// - [`SymptomType::Slippage`] maps to [`SuggestedAdjustment::VolumeShimPatch`] with
///   `[1.0, 2.0, 3.0] mm` recommended snap-in shim thicknesses.
pub fn suggest_action_for_annotation(ann: &ClinicalAnnotation) -> OpResult<SuggestedAdjustment> {
    ann.validate()?;

    if ann.symptom == SymptomType::Slippage {
        return Ok(SuggestedAdjustment::VolumeShimPatch {
            annotation_id: ann.id,
            center_mm: ann.position_mm,
            radius_mm: ann.radius_mm,
            recommended_thicknesses_mm: RECOMMENDED_SHIM_THICKNESSES_MM,
        });
    }

    let t = f64::from(ann.severity - 1) / 4.0;
    let relief_offset_mm = 1.5 + 1.5 * t;
    let density_delta = -(0.10 + 0.10 * t);
    let modifier_id = deterministic_modifier_id(ann.id);
    let operation_id = annotation_operation_id(ann.id);

    let recipe_operation = serde_json::json!({
        "op": "sculpt_stroke",
        "id": operation_id,
        "mode": "add",
        "xyz": [ann.position_mm.x, ann.position_mm.y, ann.position_mm.z],
        "offset_mm": relief_offset_mm,
        "radius_mm": ann.radius_mm,
        "falloff": "gaussian",
        "annotation_id": ann.id.to_string(),
        "modifier_id": modifier_id.to_string(),
        "symptom": ann.symptom.as_str(),
    });

    let density_override = DensityOverrideTerm::new(
        Some(ann.id),
        ann.position_mm,
        ann.radius_mm,
        density_delta,
        RbfKernel::Gaussian,
    )?;

    Ok(SuggestedAdjustment::LocalRelief {
        modifier_id,
        operation_id,
        recipe_operation,
        relief_offset_mm,
        density_override,
    })
}

/// Applies the suggested adjustment for `ann` non-destructively onto `recipe`.
///
/// For local relief symptoms, upserts the linked `"sculpt_stroke"` operation into `recipe`
/// and records `ann.linked_modifier_id = Some(modifier_id)`. For [`SymptomType::Slippage`],
/// removes any stale relief operation for `ann.id`, clears `ann.linked_modifier_id`, and returns
/// [`SuggestedAdjustment::VolumeShimPatch`] without mutating any scan mesh.
pub fn apply_annotation_suggestion(
    recipe: &mut OpRecipe,
    ann: &mut ClinicalAnnotation,
) -> OpResult<SuggestedAdjustment> {
    recipe.validate()?;
    let suggestion = suggest_action_for_annotation(ann)?;

    match &suggestion {
        SuggestedAdjustment::LocalRelief {
            modifier_id,
            recipe_operation,
            ..
        } => {
            let mut candidate = recipe.clone();
            candidate.upsert_operation(recipe_operation.clone())?;
            candidate.validate()?;
            *recipe = candidate;
            ann.linked_modifier_id = Some(*modifier_id);
        }
        SuggestedAdjustment::VolumeShimPatch { .. } => {
            let op_id = annotation_operation_id(ann.id);
            recipe.remove_operation_by_id(&op_id);
            ann.linked_modifier_id = None;
        }
    }

    Ok(suggestion)
}

/// Removes any linked relief operation for `ann` from `recipe` and clears `ann.linked_modifier_id`.
///
/// Returns `true` if a recipe operation was removed.
pub fn remove_annotation_suggestion(recipe: &mut OpRecipe, ann: &mut ClinicalAnnotation) -> bool {
    let op_id = annotation_operation_id(ann.id);
    let removed = recipe.remove_operation_by_id(&op_id);
    ann.linked_modifier_id = None;
    removed
}

/// Collects [`DensityOverrideTerm`]s for all active (non-[`ResolutionStatus::Resolved`])
/// relief annotations, validating every annotation in the slice.
pub fn collect_density_overrides(
    annotations: &[ClinicalAnnotation],
) -> OpResult<Vec<DensityOverrideTerm>> {
    let mut overrides = Vec::new();
    for ann in annotations {
        let suggestion = suggest_action_for_annotation(ann)?;
        if ann.status == ResolutionStatus::Resolved {
            continue;
        }
        if let SuggestedAdjustment::LocalRelief {
            density_override, ..
        } = suggestion
        {
            overrides.push(density_override);
        }
    }
    Ok(overrides)
}
