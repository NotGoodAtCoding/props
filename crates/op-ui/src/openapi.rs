//! Auto-generated OpenAPI 3.1 schema registry for `op-ui` project persistence,
//! clinician wizard state, FFF DFM reports, and dual-part `.3mf` profiles.

use op_core::{
    ClinicalAnnotation, ClinicalId, DensityOverrideTerm, EdgeTopology, FitHistoryEntry,
    KeywaySpec, LinerSocketInterface, Megapascals, Millimeters, Newtons, ResolutionStatus,
    RetentionBrimSpec, SliceSummary, SymptomType, TriMesh, Vec3,
};
use op_mfg::{
    CarverCamResult, DfmReport, FffDfmConfig, FlushabilityConfig, FlushabilityReport,
    LinerMaterialProfile, LintReport, PartRole, PigmentPolicy, PrintProfileMetadata, SeamPosition,
    SlicerTarget, SocketMaterialProfile,
};
use op_rectify::{
    BrimTargetTopology, ComfortBrimSpec, FlexionSectorTag, OpRecipe, RepairReport, ScanQaReport,
    SuggestedAdjustment,
};
use utoipa::OpenApi;

use crate::project_io::{ProjectManifest, ProjectSnapshot};
use crate::state::{
    AdvancedParams, ClinicalParams, ComfortBrimSectorPreset, DeviceKind, FeaOptimizationSummary,
    GeneratedShimKitSummary, LinerSkinOption, PendingShimRegion, SplintMaterialOption, SplintParams,
    SplintPatternOption, SplintSideOption, WizardStep,
};

/// OpenAPI 3.1 schema registry for `op-ui`, `op-mfg`, `op-rectify`, and `op-core` public DTOs.
#[derive(OpenApi)]
#[openapi(
    components(schemas(
        ProjectManifest,
        ProjectSnapshot,
        WizardStep,
        DeviceKind,
        LinerSkinOption,
        ComfortBrimSectorPreset,
        SplintSideOption,
        SplintMaterialOption,
        SplintPatternOption,
        SplintParams,
        AdvancedParams,
        ClinicalParams,
        FeaOptimizationSummary,
        PendingShimRegion,
        GeneratedShimKitSummary,
        ComfortBrimSpec,
        BrimTargetTopology,
        FlexionSectorTag,
        ClinicalId,
        SymptomType,
        ResolutionStatus,
        ClinicalAnnotation,
        FitHistoryEntry,
        DensityOverrideTerm,
        SuggestedAdjustment,
        LinerSocketInterface,
        KeywaySpec,
        RetentionBrimSpec,
        Millimeters,
        Newtons,
        Megapascals,
        Vec3,
        EdgeTopology,
        SliceSummary,
        TriMesh,
        OpRecipe,
        ScanQaReport,
        RepairReport,
        PartRole,
        FffDfmConfig,
        DfmReport,
        FlushabilityConfig,
        FlushabilityReport,
        PigmentPolicy,
        SlicerTarget,
        LinerMaterialProfile,
        SocketMaterialProfile,
        SeamPosition,
        PrintProfileMetadata,
        LintReport,
        CarverCamResult
    )),
    info(
        title = "op-ui Clinician Workstation & Manufacturing Schema Registry",
        version = "0.1.0",
        description = "Auto-generated OpenAPI 3.1 component schemas for .opproj manifests, clinician wizard parameters, liner/socket interface specs, FFF DFM validation reports, and dual-part .3mf print profiles (units: mm, N, MPa; right-handed +Z proximal)."
    )
)]
pub struct OpUiApiDoc;

/// Serializes [`OpUiApiDoc`] as pretty-printed OpenAPI JSON.
pub fn openapi_json() -> Result<String, serde_json::Error> {
    OpUiApiDoc::openapi().to_pretty_json()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn op_ui_openapi_schemas_serialize() {
        let json = openapi_json().expect("OpenAPI JSON generation should succeed");
        let val: serde_json::Value = serde_json::from_str(&json).expect("valid OpenAPI JSON");
        let schemas = val["components"]["schemas"]
            .as_object()
            .expect("components.schemas object");
        for name in [
            "ProjectManifest",
            "ProjectSnapshot",
            "ClinicalParams",
            "DeviceKind",
            "ComfortBrimSectorPreset",
            "ComfortBrimSpec",
            "BrimTargetTopology",
            "FlexionSectorTag",
            "SplintParams",
            "PendingShimRegion",
            "GeneratedShimKitSummary",
            "FlushabilityConfig",
            "FlushabilityReport",
            "PigmentPolicy",
            "ClinicalId",
            "SymptomType",
            "ResolutionStatus",
            "ClinicalAnnotation",
            "FitHistoryEntry",
            "DensityOverrideTerm",
            "SuggestedAdjustment",
            "LinerSocketInterface",
            "FffDfmConfig",
            "DfmReport",
            "PrintProfileMetadata",
        ] {
            assert!(schemas.contains_key(name), "missing schema {name}");
        }
    }
}
