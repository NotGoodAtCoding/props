[Home (README)](../README.md) | [Getting Started](./getting_started.md) | [Lattice & Meshing](./lattice_and_meshing_guide.md) | [Biomechanical FEA & RVE](./biomechanical_fea_and_rve_guide.md) | [Manufacturing & DFM](./manufacturing_and_dfm_guide.md) | **Workstation & WASM**

---

# Clinician Workstation & WASM Deployment Guide (`op-ui` & `op-core-wasm`)

> **Who this page is for:** Developers and clinicians building, running, or embedding the `op-ui` desktop/WebGL2 workstation and the preserved Stage 1 `op-core-wasm` browser kernel.

---

## 1. Two Browser/Desktop Targets

| Crate | Purpose | UI / Rendering Stack | Bundle Budget |
| :--- | :--- | :--- | :--- |
| **`op-ui`** | Full 4-step clinician CAD/CAM wizard (Scan QA, Rectify, Lattice + FEA, Dual-3MF Export) | `eframe` / `egui` + `wgpu` (Desktop native + WebGL2 WASM) | `< 2.5 MiB` gzipped (`op_ui_bg.wasm`) |
| **`op-core-wasm`** | Preserved Stage 1 kernel facade (`OpCoreWasm`) for legacy WebGL1 HTML workstation (`crates/op-core-wasm/index.html`) | `wasm-bindgen` + JSON API (`/api/sample`, `/api/rectify`, `/api/build`) | `< 1.2 MB` raw (`op_core_wasm_bg.wasm`) |

---

## 2. Running & Building `op-ui`

### Native Desktop
```bash
cargo run -p op-ui --release
```
On native Linux, `pkg-config` and `libfontconfig1-dev` are required for `egui` system font discovery.

### Static Browser WASM Bundle (`< 2.5 MiB` gzipped)
```bash
python3 scripts/build_ui_wasm.py --strict-budget
```
Outputs a static bundle under `dist/op-ui-wasm-pages/` (requiring no `SharedArrayBuffer` or special COOP/COEP HTTP headers).

### 4-Step Wizard & Dual-Target Execution (`state.rs`, `jobs.rs`, `project_io.rs`)
1. **`1. Import & Align` (`WizardStep::ImportAndAlign`)**: Load TT/TF/AFO synthetic samples or upload STL scans, inspect `ScanQaReport` (`20 mm` taut-tape slices), and place anatomical landmarks.
2. **`2. Rectify` (`WizardStep::Rectify`)**: Adjust non-destructive `.oprecipe.json` parameters (`M₀` reference domain) and inspect radial delta heatmaps.
3. **`3. Liner & Lattice` (`WizardStep::LinerAndLattice`)**: Configure `ClinicalParams` (`bony_relief_softness`, `volume_swing_accommodation`, `LinerSkinOption`, `nozzle_mm`, `liner_thickness_mm`, `socket_wall_mm`).
   - **Native**: Runs live `op-macro-fea` biomechanical optimization (`FeaJobRunner`) and full-resolution `0.5 mm` parallel lattice meshing.
   - **Browser WASM**: Runs frame-budgeted (`<= 8 ms/frame`) `TimeSlicedRunner` `fidget::vm` preview meshing and displays `FeaOptimizationSummary::precomputed_tt_demo()`.
4. **`4. Export to FFF Slicer` (`WizardStep::ExportToSlicer`)**: Runs `validate_fff_part` DFM checks and exports dual `.3mf` files, STLs, PDF dossiers, and `.opproj` snapshots (`ProjectSnapshot` / `ProjectManifest`).

---

## 3. Using & Building `op-core-wasm`

Build the Stage 1 WASM static pages bundle (`< 1.2 MB` raw `.wasm`):
```bash
python3 scripts/build_wasm_bundle.py
```

### JavaScript API (`OpCoreWasm`)
`OpCoreWasm` exposes 7 stateful methods over `WorkstationKernel`:

```js
import init, { OpCoreWasm } from './pkg/op_core_wasm.js';

await init();
const kernel = new OpCoreWasm();
const initPayload = JSON.parse(kernel.load_sample('tt'));
const rectified = JSON.parse(kernel.rectify(JSON.stringify(initPayload.recipe)));
const built = JSON.parse(kernel.build(JSON.stringify(initPayload.recipe), 'orcaslicer'));
const pdfBytes = kernel.get_artifact_bytes('device_dossier.pdf');
```

All request/response JSON schemas are formally documented in the auto-generated OpenAPI 3.1 specifications under [docs/api/README.md](./api/README.md).

---

**Next:** [Auto-Generated API Reference](./api/README.md) · [Getting Started](./getting_started.md)
