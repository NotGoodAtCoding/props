# `op-ui`

Dual-target `eframe`/`egui` + `wgpu` 4-step clinician CAD/CAM workstation running natively on desktop and as a static WebGL2 WebAssembly application in the browser.

## Architectural Points

- **4-Step Clinician Wizard (`state.rs`, `app.rs`)**: Guides clinicians through `1. Import & Align`, `2. Rectify`, `3. Liner Pressure & Lattice Preview`, and `4. Export to FFF Slicer` backed by `ClinicalParams` and `AdvancedParams`.
- **WebGL2-Compatible 3D Viewport (`viewport/`)**: Renders meshes with scalar heatmap overlays (`None`, rectification delta, contact pressure `P(x)`, volume sensitivity `V(x)`, relative density `ρ(x)`) using vertex/normal/scalar attribute buffers (no compute or storage buffers).
- **Dual-Target Job Execution (`jobs.rs`)**: Native builds run full-resolution lattice meshing and live `op-macro-fea` optimization on background `std::thread` workers (`FeaJobRunner`); WASM builds run frame-budgeted (`<= 8 ms/frame`) time-sliced `fidget::vm` preview meshing (`TimeSlicedRunner`) with bundled demo FEA summaries.
- **Project Persistence (`project_io.rs`)**: Serializes `.opproj` (`opproj-v1`) directory manifests on native and self-contained `ProjectSnapshot` + browser Blob STL/3MF/PDF downloads on `wasm32-unknown-unknown`.

## Build & Test

```bash
cargo test -p op-ui
cargo check -p op-ui --target wasm32-unknown-unknown
python3 scripts/build_ui_wasm.py --strict-budget
```

## Documentation

- [Workstation & WASM Guide](../../docs/workstation_and_wasm_guide.md)
- [Auto-Generated API Reference](../../docs/api/README.md)
