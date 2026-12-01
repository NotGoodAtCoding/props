//! Auto-generated OpenAPI 3.1 schema registry for `op-rve`'s pre-baked orthotropic TPU lookup table.

use utoipa::OpenApi;

use crate::table::{
    OrthotropicCellProps, RveCurve, RveSweepPoint, RveTopology, RveTpuTable, TpuFilament,
};

/// OpenAPI 3.1 schema registry for `op-rve` material lookup tables and homogenized properties.
#[derive(OpenApi)]
#[openapi(
    components(schemas(
        RveTpuTable,
        RveCurve,
        RveSweepPoint,
        OrthotropicCellProps,
        RveTopology,
        TpuFilament
    )),
    info(
        title = "op-rve Orthotropic TPU Lookup Schema Registry",
        version = "0.1.0",
        description = "Auto-generated OpenAPI 3.1 component schemas for pre-baked orthotropic TPU RVE homogenization curves and buckling-onset lookup tables (units: mm, MPa)."
    )
)]
pub struct OpRveApiDoc;

/// Serializes [`OpRveApiDoc`] as pretty-printed OpenAPI JSON.
pub fn openapi_json() -> op_core::OpResult<String> {
    OpRveApiDoc::openapi()
        .to_pretty_json()
        .map_err(|e| op_core::OpError::Serialization(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn op_rve_openapi_schemas_serialize() {
        let json = openapi_json().expect("OpenAPI JSON generation should succeed");
        let val: serde_json::Value = serde_json::from_str(&json).expect("valid OpenAPI JSON");
        let schemas = val["components"]["schemas"]
            .as_object()
            .expect("components.schemas object");
        for name in [
            "RveTpuTable",
            "RveCurve",
            "RveSweepPoint",
            "OrthotropicCellProps",
            "RveTopology",
            "TpuFilament",
        ] {
            assert!(schemas.contains_key(name), "missing schema {name}");
        }
    }
}
