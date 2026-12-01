"""Zero-dependency Python stdlib OpenAPI 3.1.0 schema & REST specification generator.

Reflects over `op_core` / `op_fea` `@dataclass` models using `dataclasses` and
`typing.get_type_hints` so `src/op_core/ui_server.py` serves a live `GET /api/openapi.json`
endpoint and `scripts/generate_api_docs.py` can emit offline API references without external
dependencies (preserving `pyproject.toml` `dependencies = []`).
"""

from __future__ import annotations

import dataclasses
import json
import sys
import types
import typing
from typing import Any, get_args, get_origin, get_type_hints

from .accel import BackendStatus
from .carver_cam import CarverCamResult
from .gait_bridge import GaitClinicalSummary, GaitTable
from .linter import LintReport
from .mesh import TriMesh
from .metrology import ScanComparisonResult
from .recipe import LandmarkRef, OpRecipe
from .repair import RepairReport
from .scan_qa import ScanQAReport


@dataclasses.dataclass
class MeshBoundsPayload:
    """Axis-aligned 3D mesh bounding box in millimeters (`mm`)."""

    min: list[float]
    max: list[float]


@dataclasses.dataclass
class MeshPayload:
    """WebGL-ready flat vertex/normal/triangle mesh payload returned by `ui_server.py`."""

    vertices: list[float]
    normals: list[float]
    indices: list[int]
    vertex_count: int
    face_count: int
    center: list[float]
    bounds: MeshBoundsPayload
    deltas: list[float] | None = None


@dataclasses.dataclass
class HealthResponse:
    """Response payload for `GET /api/health`."""

    status: str
    version: str


@dataclasses.dataclass
class SessionInitResponse:
    """Response payload for `GET /api/sample` and `POST /api/upload`."""

    session_id: str
    mesh: MeshPayload
    qa: ScanQAReport
    recipe: OpRecipe


@dataclasses.dataclass
class UploadStlRequest:
    """Request payload for `POST /api/upload`."""

    stl_base64: str


@dataclasses.dataclass
class RectifyRequest:
    """Request payload for `POST /api/rectify`."""

    session_id: str
    recipe: OpRecipe


@dataclasses.dataclass
class RectifyResponse:
    """Response payload for `POST /api/rectify`."""

    rectified: MeshPayload


@dataclasses.dataclass
class DiffRequest:
    """Request payload for `POST /api/diff`."""

    session_id: str
    recipe: OpRecipe


@dataclasses.dataclass
class DiffResponse:
    """Response payload for `POST /api/diff`."""

    diff: dict[str, Any]


@dataclasses.dataclass
class BuildRequest:
    """Request payload for `POST /api/build`."""

    session_id: str
    recipe: OpRecipe
    target: str = "orcaslicer"


@dataclasses.dataclass
class BuildResponse:
    """Response payload for `POST /api/build`."""

    rectified: MeshPayload
    shell: MeshPayload
    lint: LintReport
    hardware_metrics: dict[str, Any]
    downloads: dict[str, str]


@dataclasses.dataclass
class ErrorResponse:
    """Structured error response emitted by `ui_server.py`."""

    error: str


def _annotation_to_schema(ann: Any, seen_dataclasses: set[type[Any]]) -> dict[str, Any]:
    if ann is Any or ann is object:
        return {}
    if ann is str:
        return {"type": "string"}
    if ann is int:
        return {"type": "integer"}
    if ann is float:
        return {"type": "number", "format": "double"}
    if ann is bool:
        return {"type": "boolean"}
    if ann is type(None):
        return {"type": "null"}

    if dataclasses.is_dataclass(ann) and isinstance(ann, type):
        seen_dataclasses.add(ann)
        return {"$ref": f"#/components/schemas/{ann.__name__}"}

    origin = get_origin(ann)
    args = get_args(ann)

    if origin is typing.Union or origin is types.UnionType:
        non_none = [a for a in args if a is not type(None)]
        has_none = len(non_none) != len(args)
        if len(non_none) == 1:
            inner = _annotation_to_schema(non_none[0], seen_dataclasses)
            if has_none:
                if "$ref" in inner:
                    return {"oneOf": [inner, {"type": "null"}]}
                inner_type = inner.get("type")
                if isinstance(inner_type, str):
                    return {**inner, "type": [inner_type, "null"]}
                return {"oneOf": [inner, {"type": "null"}]}
            return inner
        variants = [_annotation_to_schema(a, seen_dataclasses) for a in args]
        return {"oneOf": variants}

    if origin in (list, set, frozenset):
        item_schema = _annotation_to_schema(args[0], seen_dataclasses) if args else {}
        return {"type": "array", "items": item_schema}

    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return {"type": "array", "items": _annotation_to_schema(args[0], seen_dataclasses)}
        if args:
            # Uniform numeric/index tuple (e.g. Vec3 / Tri) -> typed array with minItems/maxItems.
            first = args[0]
            if all(a == first for a in args):
                return {
                    "type": "array",
                    "items": _annotation_to_schema(first, seen_dataclasses),
                    "minItems": len(args),
                    "maxItems": len(args),
                }
            return {
                "type": "array",
                "prefixItems": [_annotation_to_schema(a, seen_dataclasses) for a in args],
                "minItems": len(args),
                "maxItems": len(args),
            }
        return {"type": "array"}

    if origin is dict:
        val_schema = _annotation_to_schema(args[1], seen_dataclasses) if len(args) == 2 else {}
        if val_schema:
            return {"type": "object", "additionalProperties": val_schema}
        return {"type": "object"}

    return {}


def _dataclass_to_schema(cls: type[Any], seen_dataclasses: set[type[Any]]) -> dict[str, Any]:
    mod = sys.modules.get(cls.__module__)
    globalns = dict(vars(mod)) if mod is not None else {}
    globalns.setdefault("Vec3", tuple[float, float, float])
    globalns.setdefault("Tri", tuple[int, int, int])
    hints = get_type_hints(cls, globalns=globalns, localns=globalns)

    properties: dict[str, Any] = {}
    required: list[str] = []
    for f in dataclasses.fields(cls):
        ann = hints.get(f.name, Any)
        properties[f.name] = _annotation_to_schema(ann, seen_dataclasses)
        has_default = (
            f.default is not dataclasses.MISSING
            or f.default_factory is not dataclasses.MISSING
        )
        if not has_default:
            required.append(f.name)

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    doc = (cls.__doc__ or "").strip()
    if doc:
        schema["description"] = " ".join(doc.split())
    if required:
        schema["required"] = required
    return schema


def _json_response(schema_name: str, description: str) -> dict[str, Any]:
    return {
        "description": description,
        "content": {
            "application/json": {
                "schema": {"$ref": f"#/components/schemas/{schema_name}"},
            }
        },
    }


def _json_request(schema_name: str) -> dict[str, Any]:
    return {
        "required": True,
        "content": {
            "application/json": {
                "schema": {"$ref": f"#/components/schemas/{schema_name}"},
            }
        },
    }


def build_openapi_spec() -> dict[str, Any]:
    """Build an OpenAPI 3.1.0 specification for `op_core.ui_server` and core Python dataclasses."""
    root_models: list[type[Any]] = [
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
        LandmarkRef,
        ScanQAReport,
        RepairReport,
        LintReport,
        CarverCamResult,
        GaitTable,
        GaitClinicalSummary,
        ScanComparisonResult,
        BackendStatus,
        TriMesh,
    ]
    # Include op_fea dataclasses if importable without introducing hard runtime coupling.
    try:
        from op_fea.calculix import FeaCheckResult, OrthotropicPrintMaterial

        root_models.extend([OrthotropicPrintMaterial, FeaCheckResult])
    except Exception:
        pass

    schemas: dict[str, Any] = {}
    queue: list[type[Any]] = list(root_models)
    processed: set[type[Any]] = set()
    while queue:
        cls = queue.pop(0)
        if cls in processed:
            continue
        processed.add(cls)
        discovered: set[type[Any]] = set()
        schemas[cls.__name__] = _dataclass_to_schema(cls, discovered)
        for dep in sorted(discovered, key=lambda c: c.__name__):
            if dep not in processed:
                queue.append(dep)

    ordered_schemas = {k: schemas[k] for k in sorted(schemas)}

    return {
        "openapi": "3.1.0",
        "info": {
            "title": "op-core Python Clinical O&P Workstation API",
            "version": "0.1.0",
            "description": (
                "Auto-generated zero-dependency OpenAPI 3.1 specification reflected from "
                "op_core.ui_server routes and op_core / op_fea dataclass schemas "
                "(units: mm, N, MPa; right-handed +Z proximal)."
            ),
        },
        "paths": {
            "/api/health": {
                "get": {
                    "tags": ["Workstation"],
                    "summary": "Service health check",
                    "operationId": "health",
                    "responses": {
                        "200": _json_response("HealthResponse", "Server health status and version.")
                    },
                }
            },
            "/api/openapi.json": {
                "get": {
                    "tags": ["Workstation"],
                    "summary": "OpenAPI 3.1 specification document",
                    "operationId": "getOpenApiSpec",
                    "responses": {
                        "200": {
                            "description": "OpenAPI 3.1 JSON specification.",
                            "content": {"application/json": {"schema": {"type": "object"}}},
                        }
                    },
                }
            },
            "/api/sample": {
                "get": {
                    "tags": ["Workstation"],
                    "summary": "Load procedural TT, TF, or AFO sample scan",
                    "operationId": "loadSample",
                    "parameters": [
                        {
                            "name": "device",
                            "in": "query",
                            "required": False,
                            "description": "Procedural archetype: 'tt', 'tf', or 'afo'.",
                            "schema": {"type": "string", "enum": ["tt", "tf", "afo"], "default": "tt"},
                        }
                    ],
                    "responses": {
                        "200": _json_response(
                            "SessionInitResponse",
                            "Aligned sample mesh, Scan QA report, and default .oprecipe.json.",
                        )
                    },
                }
            },
            "/api/upload": {
                "post": {
                    "tags": ["Workstation"],
                    "summary": "Upload base64 STL scan and run chairside Scan QA",
                    "operationId": "uploadStl",
                    "requestBody": _json_request("UploadStlRequest"),
                    "responses": {
                        "200": _json_response(
                            "SessionInitResponse",
                            "Aligned scan mesh, Scan QA report, and default .oprecipe.json.",
                        ),
                        "400": _json_response("ErrorResponse", "Invalid STL payload or Scan QA error."),
                    },
                }
            },
            "/api/rectify": {
                "post": {
                    "tags": ["Workstation"],
                    "summary": "Evaluate .oprecipe.json non-destructively against M_0",
                    "operationId": "rectify",
                    "requestBody": _json_request("RectifyRequest"),
                    "responses": {
                        "200": _json_response(
                            "RectifyResponse",
                            "Rectified mesh with per-vertex radial delta heatmap (mm).",
                        ),
                        "400": _json_response("ErrorResponse", "Invalid recipe or rectification failure."),
                        "404": _json_response("ErrorResponse", "Unknown session_id."),
                    },
                }
            },
            "/api/diff": {
                "post": {
                    "tags": ["Workstation"],
                    "summary": "Diff current recipe against intake baseline",
                    "operationId": "diffRecipe",
                    "requestBody": _json_request("DiffRequest"),
                    "responses": {
                        "200": _json_response("DiffResponse", "Structured JSON diff."),
                        "400": _json_response("ErrorResponse", "Invalid recipe payload."),
                        "404": _json_response("ErrorResponse", "Unknown session_id."),
                    },
                }
            },
            "/api/build": {
                "post": {
                    "tags": ["Workstation"],
                    "summary": "Compile watertight shell, slicer .3mf, carver G-code, lint, and dossier",
                    "operationId": "build",
                    "requestBody": _json_request("BuildRequest"),
                    "responses": {
                        "200": _json_response(
                            "BuildResponse",
                            "Compiled shell mesh, safety lint report, hardware metrics, and download URLs.",
                        ),
                        "400": _json_response("ErrorResponse", "Invalid recipe or build failure."),
                        "404": _json_response("ErrorResponse", "Unknown session_id."),
                    },
                }
            },
            "/api/download/{session_id}/{filename}": {
                "get": {
                    "tags": ["Workstation"],
                    "summary": "Download compiled session artifact",
                    "operationId": "downloadArtifact",
                    "parameters": [
                        {
                            "name": "session_id",
                            "in": "path",
                            "required": True,
                            "description": "Active session identifier.",
                            "schema": {"type": "string"},
                        },
                        {
                            "name": "filename",
                            "in": "path",
                            "required": True,
                            "description": "Artifact filename (e.g. device_shell.stl, device_orcaslicer.3mf, device_dossier.pdf).",
                            "schema": {"type": "string"},
                        },
                    ],
                    "responses": {
                        "200": {
                            "description": "Raw artifact file bytes.",
                            "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
                        },
                        "400": _json_response("ErrorResponse", "Unsafe filename."),
                        "404": _json_response("ErrorResponse", "Unknown session or missing artifact."),
                    },
                }
            },
        },
        "components": {"schemas": ordered_schemas},
    }


def openapi_json(indent: int = 2) -> str:
    """Serialize [`build_openapi_spec`] as deterministic pretty-printed JSON."""
    return json.dumps(build_openapi_spec(), indent=indent) + "\n"


__all__ = [
    "BuildRequest",
    "BuildResponse",
    "DiffRequest",
    "DiffResponse",
    "ErrorResponse",
    "HealthResponse",
    "MeshBoundsPayload",
    "MeshPayload",
    "RectifyRequest",
    "RectifyResponse",
    "SessionInitResponse",
    "UploadStlRequest",
    "build_openapi_spec",
    "openapi_json",
]
