//! Auto-generated OpenAPI 3.1 schema and endpoint specification for the Stage 1 O&P kernel
//! (`op-core-wasm` / `OpCoreWasm` JS bridge & compatible REST payload schemas).

use std::collections::BTreeMap;

use op_core::{EdgeTopology, SliceSummary, TriMesh, Vec3};
use op_mfg::{CarverCamResult, LintReport};
use op_rectify::{OpRecipe, RepairReport, ScanQaReport};
use serde::{Deserialize, Serialize};
use utoipa::{OpenApi, ToSchema};

use crate::session::{MeshBoundsPayload, MeshPayload};

/// Service health check payload (`GET /api/health`, `OpCoreWasm::version`).
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct HealthResponse {
    pub status: String,
    pub version: String,
}

/// Session initialization payload returned by `OpCoreWasm::load_sample`, `OpCoreWasm::upload_stl`,
/// `GET /api/sample`, and `POST /api/upload`.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct SessionInitResponse {
    pub session_id: String,
    pub mesh: MeshPayload,
    pub qa: ScanQaReport,
    pub recipe: OpRecipe,
}

/// Request payload for `POST /api/upload` (in `OpCoreWasm::upload_stl`, raw STL bytes are passed directly).
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct UploadStlRequest {
    /// Base64-encoded binary or ASCII STL file bytes.
    pub stl_base64: String,
}

/// Request payload for `POST /api/rectify` and `OpCoreWasm::rectify`.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct RectifyRequest {
    #[serde(default)]
    pub session_id: String,
    pub recipe: OpRecipe,
}

/// Response payload for `POST /api/rectify` and `OpCoreWasm::rectify`.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct RectifyResponse {
    pub rectified: MeshPayload,
}

/// Request payload for `POST /api/diff` and `OpCoreWasm::diff_recipe`.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct DiffRequest {
    #[serde(default)]
    pub session_id: String,
    pub recipe: OpRecipe,
}

/// Response payload for `POST /api/diff` and `OpCoreWasm::diff_recipe`.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct DiffResponse {
    #[schema(value_type = Object)]
    pub diff: serde_json::Map<String, serde_json::Value>,
}

/// Request payload for `POST /api/build` and `OpCoreWasm::build`.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct BuildRequest {
    #[serde(default)]
    pub session_id: String,
    pub recipe: OpRecipe,
    /// Target slicer schema (`"orcaslicer"` or `"prusaslicer"`).
    pub target: Option<String>,
}

/// Response payload for `POST /api/build` and `OpCoreWasm::build`.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct BuildResponse {
    pub rectified: MeshPayload,
    pub shell: MeshPayload,
    pub lint: LintReport,
    #[schema(value_type = Object)]
    pub hardware_metrics: serde_json::Map<String, serde_json::Value>,
    pub downloads: BTreeMap<String, String>,
}

/// Structured error response emitted on invalid parameters, geometry, or recipes.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct ErrorResponse {
    pub error: String,
}

/// Service health check and kernel version (`OpCoreWasm::version`).
#[utoipa::path(
    get,
    path = "/api/health",
    tag = "Stage 1 Workstation",
    responses(
        (status = 200, description = "Kernel version and health status (mirrors OpCoreWasm::version).", body = HealthResponse)
    )
)]
#[allow(dead_code)]
fn health() {}

/// Load procedural TT, TF, or AFO sample scan (`OpCoreWasm::load_sample`).
#[utoipa::path(
    get,
    path = "/api/sample",
    tag = "Stage 1 Workstation",
    params(
        ("device" = Option<String>, Query, description = "Procedural sample archetype: 'tt' (transtibial), 'tf' (transfemoral), or 'afo'. Mirrors OpCoreWasm::load_sample(device).")
    ),
    responses(
        (status = 200, description = "Aligned sample mesh, Scan QA report, and default .oprecipe.json.", body = SessionInitResponse),
        (status = 400, description = "Invalid device or geometry error.", body = ErrorResponse)
    )
)]
#[allow(dead_code)]
fn load_sample() {}

/// Upload STL scan and run chairside Scan QA (`OpCoreWasm::upload_stl`).
#[utoipa::path(
    post,
    path = "/api/upload",
    tag = "Stage 1 Workstation",
    request_body = UploadStlRequest,
    responses(
        (status = 200, description = "Uploaded STL parsed, repaired/aligned, and evaluated for Scan QA (mirrors OpCoreWasm::upload_stl).", body = SessionInitResponse),
        (status = 400, description = "Invalid STL bytes or Scan QA failure.", body = ErrorResponse)
    )
)]
#[allow(dead_code)]
fn upload_stl() {}

/// Evaluate `.oprecipe.json` non-destructively against M_0 (`OpCoreWasm::rectify`).
#[utoipa::path(
    post,
    path = "/api/rectify",
    tag = "Stage 1 Workstation",
    request_body = RectifyRequest,
    responses(
        (status = 200, description = "Non-destructive M_0 rectification mesh and radial delta heatmap (mirrors OpCoreWasm::rectify).", body = RectifyResponse),
        (status = 400, description = "Invalid recipe or rectification failure.", body = ErrorResponse)
    )
)]
#[allow(dead_code)]
fn rectify() {}

/// Diff current recipe against intake baseline (`OpCoreWasm::diff_recipe`).
#[utoipa::path(
    post,
    path = "/api/diff",
    tag = "Stage 1 Workstation",
    request_body = DiffRequest,
    responses(
        (status = 200, description = "Structured revision diff vs. baseline recipe (mirrors OpCoreWasm::diff_recipe).", body = DiffResponse),
        (status = 400, description = "Invalid recipe diff request.", body = ErrorResponse)
    )
)]
#[allow(dead_code)]
fn diff_recipe() {}

/// Compile watertight shell, slicer `.3mf`, carver CAM, safety lint, and PDF dossier (`OpCoreWasm::build`).
#[utoipa::path(
    post,
    path = "/api/build",
    tag = "Stage 1 Workstation",
    request_body = BuildRequest,
    responses(
        (status = 200, description = "Watertight shell, slicer .3mf, carver CAM, safety lint, and PDF dossier (mirrors OpCoreWasm::build).", body = BuildResponse),
        (status = 400, description = "Invalid recipe or build failure.", body = ErrorResponse)
    )
)]
#[allow(dead_code)]
fn build() {}

/// Fetch generated session artifact bytes (`OpCoreWasm::get_artifact_bytes`).
#[utoipa::path(
    get,
    path = "/api/download/{session_id}/{filename}",
    tag = "Stage 1 Workstation",
    params(
        ("session_id" = String, Path, description = "Active session identifier."),
        ("filename" = String, Path, description = "Generated artifact filename, e.g. 'device_shell.stl', 'device_orcaslicer.3mf', 'device_dossier.pdf', 'carver_4axis.gcode' (mirrors OpCoreWasm::get_artifact_bytes).")
    ),
    responses(
        (status = 200, description = "Raw binary or text artifact bytes.", content_type = "application/octet-stream"),
        (status = 404, description = "Unknown session or artifact not yet built.", body = ErrorResponse)
    )
)]
#[allow(dead_code)]
fn download_artifact() {}

/// OpenAPI 3.1 specification for `op-core-wasm` (`OpCoreWasm`) and Stage 1 workstation schemas.
#[derive(OpenApi)]
#[openapi(
    paths(
        health,
        load_sample,
        upload_stl,
        rectify,
        diff_recipe,
        build,
        download_artifact
    ),
    components(schemas(
        HealthResponse,
        SessionInitResponse,
        UploadStlRequest,
        RectifyRequest,
        RectifyResponse,
        DiffRequest,
        DiffResponse,
        BuildRequest,
        BuildResponse,
        ErrorResponse,
        MeshBoundsPayload,
        MeshPayload,
        OpRecipe,
        ScanQaReport,
        RepairReport,
        SliceSummary,
        EdgeTopology,
        TriMesh,
        Vec3,
        LintReport,
        CarverCamResult
    )),
    info(
        title = "op-core-wasm Stage 1 Clinical O&P Kernel API",
        version = "0.1.0",
        description = "Auto-generated OpenAPI 3.1 schema for the OpCoreWasm JavaScript/WASM facade and shared Stage 1 clinical CAD/CAM contracts (units: mm, N, MPa; right-handed +Z proximal)."
    )
)]
pub struct OpCoreWasmApiDoc;

/// Serializes [`OpCoreWasmApiDoc`] as pretty-printed OpenAPI JSON.
pub fn openapi_json() -> Result<String, serde_json::Error> {
    OpCoreWasmApiDoc::openapi().to_pretty_json()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openapi_spec_contains_all_routes_and_schemas() {
        let json = openapi_json().expect("OpenAPI JSON generation should succeed");
        let val: serde_json::Value = serde_json::from_str(&json).expect("valid OpenAPI JSON");
        let paths = val["paths"].as_object().expect("paths object");
        for expected in [
            "/api/health",
            "/api/sample",
            "/api/upload",
            "/api/rectify",
            "/api/diff",
            "/api/build",
            "/api/download/{session_id}/{filename}",
        ] {
            assert!(paths.contains_key(expected), "missing path {expected}");
        }
        let schemas = val["components"]["schemas"]
            .as_object()
            .expect("components.schemas object");
        for schema_name in [
            "OpRecipe",
            "ScanQaReport",
            "LintReport",
            "MeshPayload",
            "SessionInitResponse",
            "BuildResponse",
        ] {
            assert!(
                schemas.contains_key(schema_name),
                "missing schema {schema_name}"
            );
        }
    }
}
