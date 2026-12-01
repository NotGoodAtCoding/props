[Home (README)](../../README.md) | **Auto-Generated API Index** | [Rust OpenAPI Reference](./rust_openapi_reference.md) | [Python API Reference](./python_api_reference.md)

---

# Auto-Generated API Reference (`docs/api/`)

This directory contains machine-readable **OpenAPI 3.1.0** specifications and synchronized Markdown
references generated directly from the Rust (`utoipa`) and Python (`dataclasses` + `inspect`) codebases.

## Files in This Directory

| File | Generator | Scope |
| :--- | :--- | :--- |
| [`op_core_wasm.openapi.json`](./op_core_wasm.openapi.json) | `utoipa` (`op-core-wasm --features openapi`) | `OpCoreWasm` Stage 1 routes & payloads (`/api/health`, `/api/sample`, `/api/upload`, `/api/rectify`, `/api/diff`, `/api/build`, `/api/download/...`) |
| [`op_ui_schemas.openapi.json`](./op_ui_schemas.openapi.json) | `utoipa` (`op-ui --features openapi`) | `.opproj` manifests/snapshots, `ClinicalParams`, `LinerSocketInterface`, `FffDfmConfig`, `DfmReport`, `PrintProfileMetadata`, `LintReport`, `CarverCamResult` |
| [`op_rve.openapi.json`](./op_rve.openapi.json) | `utoipa` (`op-rve --no-default-features --features openapi`) | Pre-baked orthotropic TPU RVE table schemas (`RveTpuTable`, `RveCurve`, `OrthotropicCellProps`, `RveTopology`, `TpuFilament`) |
| [`python_ui_server.openapi.json`](./python_ui_server.openapi.json) | `op_core.openapi` (stdlib reflection) | `op_core.ui_server` HTTP REST endpoints (also served live at `GET /api/openapi.json`) and Python dataclass schemas |
| [`rust_openapi_reference.md`](./rust_openapi_reference.md) | `scripts/generate_api_docs.py` | Rendered Markdown reference of all Rust `utoipa` specs |
| [`python_api_reference.md`](./python_api_reference.md) | `scripts/generate_api_docs.py` | Rendered Markdown reference of `ui_server` routes and `op_core` / `op_fea` public exports |

## Why Two Generators? (Rust `utoipa` vs. Python Stdlib Reflection)

- **Rust (`utoipa`)**: Public-facing crates (`op-core`, `op-rectify`, `op-mfg`, `op-rve`, `op-core-wasm`, `op-ui`) derive `utoipa::ToSchema` and `utoipa::OpenApi` behind an opt-in `openapi` Cargo feature (`default` off), keeping default native builds and `< 1.2 MB` / `< 2.5 MiB` WASM bundle budgets completely unaffected. Internal solver crates (`op-fem-core`, `op-macro-fea`, `op-lattice`) are documented via crate `README.md`, `docs/`, and rustdoc.
- **Python (`op_core.openapi`)**: `pyproject.toml` mandates `dependencies = []` (zero third-party runtime dependencies). Adding FastAPI, Pydantic, or Sphinx would break zero-dependency execution, so `src/op_core/openapi.py` reflects over `@dataclass` type hints and `ui_server.py` routes using only the Python standard library.

## Regenerating & Drift Checking

```bash
# Regenerate all OpenAPI JSON and Markdown references
python3 scripts/generate_api_docs.py

# Verify docs/api/ matches current Rust and Python source (CI-safe)
python3 scripts/generate_api_docs.py --check
```
