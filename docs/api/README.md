[Home (README)](../../README.md) | **Auto-Generated API Index** | [Rust OpenAPI Reference](./rust_openapi_reference.md)

---

# Auto-Generated API Reference (`docs/api/`)

This directory contains machine-readable **OpenAPI 3.1.0** specifications and a synchronized Markdown
reference generated directly from the Rust crates via `utoipa`.

## Files in This Directory

| File | Generator | Scope |
| :--- | :--- | :--- |
| [`op_core_wasm.openapi.json`](./op_core_wasm.openapi.json) | `utoipa` (`op-core-wasm --features openapi`) | `OpCoreWasm` Stage 1 routes & payloads (`/api/health`, `/api/sample`, `/api/upload`, `/api/rectify`, `/api/diff`, `/api/build`, `/api/download/...`) |
| [`op_ui_schemas.openapi.json`](./op_ui_schemas.openapi.json) | `utoipa` (`op-ui --features openapi`) | `.opproj` manifests/snapshots, `ClinicalParams`, `LinerSocketInterface`, `FffDfmConfig`, `DfmReport`, `PrintProfileMetadata`, `LintReport`, `CarverCamResult` |
| [`op_rve.openapi.json`](./op_rve.openapi.json) | `utoipa` (`op-rve --no-default-features --features openapi`) | Pre-baked orthotropic TPU RVE table schemas (`RveTpuTable`, `RveCurve`, `OrthotropicCellProps`, `RveTopology`, `TpuFilament`) |
| [`rust_openapi_reference.md`](./rust_openapi_reference.md) | `scripts/generate_api_docs.py` | Rendered Markdown reference of all Rust `utoipa` specs |

## Architecture Note (`utoipa` Feature Gate)

Public-facing crates (`op-core`, `op-rectify`, `op-mfg`, `op-rve`, `op-core-wasm`, `op-ui`) derive
`utoipa::ToSchema` and `utoipa::OpenApi` behind an opt-in `openapi` Cargo feature (`default` off),
keeping default native builds and `< 1.2 MB` / `< 2.5 MiB` WASM bundle budgets completely unaffected.
Internal solver crates (`op-fem-core`, `op-macro-fea`, `op-lattice`) and the headless CLI (`op-cli`)
are documented via crate `README.md`, `docs/`, and rustdoc.

## Regenerating & Drift Checking

```bash
# Regenerate all OpenAPI JSON and Markdown references
python3 scripts/generate_api_docs.py

# Verify docs/api/ matches current Rust source (CI-safe)
python3 scripts/generate_api_docs.py --check
```
