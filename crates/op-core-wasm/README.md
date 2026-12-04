# `op-core-wasm`

Preserved thin `wasm-bindgen` Stage 1 clinical O&P geometry, rectification, shelling, and dual-CAM WebAssembly facade (`OpCoreWasm`), compiling to `< 1.2 MB` raw `.wasm` for zero-backend browser execution.

## Architectural Points

- **Thin JS Facade (`wasm_api.rs`, `session.rs`, `index.html`)**: Wraps `WorkstationKernel` in `OpCoreWasm` with 7 stable JS exports (`version`, `load_sample`, `upload_stl`, `rectify`, `diff_recipe`, `build`, `get_artifact_bytes`) paired with the standalone WebGL1 UI template (`index.html`).
- **Strict Stage 1 Dependency Boundary**: Depends on `op-core`, `op-rectify` (`default-features = false`, omitting `parry3d`), and `op-mfg` (`default-features = false`), keeping `op_core_wasm_bg.wasm` strictly under `1.2 MB`.
- **In-Memory Artifact Generation**: Compiles rectified positives, watertight shells, `OrcaSlicer`/`PrusaSlicer` `.3mf` archives, 4-axis carver positives/G-code, safety lint reports, and PDF/MD/JSON fabrication dossiers entirely in memory.

## Build & Test

```bash
cargo test -p op-core-wasm
cargo check -p op-core-wasm --target wasm32-unknown-unknown --no-default-features
python3 scripts/build_wasm_bundle.py
```

## Documentation

- [Workstation & WASM Guide](../../docs/workstation_and_wasm_guide.md)
- [Auto-Generated API Reference](../../docs/api/README.md)
