[Home (README)](../README.md) | [Getting Started](./getting_started.md) | **Getting Started (Rust)** | [CLI & Tools Reference](./cli_and_tools_reference.md) | [Lattice & Meshing](./lattice_and_meshing_guide.md) | [Biomechanical FEA & RVE](./biomechanical_fea_and_rve_guide.md) | [Manufacturing & DFM](./manufacturing_and_dfm_guide.md) | [Workstation & WASM](./workstation_and_wasm_guide.md)

---

# Getting Started with the Rust Crates (`props` Workspace)

> **Who this page is for:** Rust developers, CAD/CAM engineers, and biomechanical researchers running the pure-Rust O&P desktop workstation, WASM kernels, and runnable Cargo examples for the first time.  
> **What you will learn:** How to launch the `op-ui` 3D workstation, run the 4 deterministic Cargo demos (`rectify_and_shell`, `tpu_rve_lookup`, `lattice_liner_demo`, `end_to_end_pipeline`), wire the crates into your own `Cargo.toml`, and run tests and budget checks.

---

## 1. Prerequisites & Toolchain Setup

### Required
- **Rust stable toolchain** (`rustup` / `cargo` 2021 edition).
- **Linux desktop `op-ui` system libraries** (for native `egui` / `rfd` font & dialog discovery):
  ```bash
  sudo apt-get install -y pkg-config libfontconfig1-dev
  ```

### Optional (For Browser WASM Bundles)
```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
sudo apt-get install -y binaryen   # provides wasm-opt
```

### Workspace Crate Map at a Glance

| Crate | Purpose | Deep Dive |
| :--- | :--- | :--- |
| `op-core` | Units (`mm`, `N`, `MPa`), `OpError`, `ScalarField` / `IntervalField`, `LinerSocketInterface`, `TriMesh` | [Crate README](../crates/op-core/README.md) |
| `op-rectify` | Stage 1 Scan QA, repair, `.oprecipe.json` rectification, synthetic limbs, shelling, optional `parry3d` `sdf` | [Crate README](../crates/op-rectify/README.md) |
| `op-lattice` | `fidget` FFF unit cells, multi-topology blending, hygiene skins, mating, dual-target octree mesher | [Lattice & Meshing Guide](./lattice_and_meshing_guide.md) |
| `op-fem-core` | Locking-free `F-bar Tet4` & `Q1 SRI Hex8` linear + Neo-Hookean FEM on `faer` | [Biomechanical FEA & RVE Guide](./biomechanical_fea_and_rve_guide.md) |
| `op-rve` | Periodic voxel RVE homogenization + embedded `< 1 µs` orthotropic TPU lookup table | [Biomechanical FEA & RVE Guide](./biomechanical_fea_and_rve_guide.md) |
| `op-macro-fea` | Radial-extruded liner FEA, Winkler soft-tissue limb, rigid socket contact, field-driven optimizer | [Biomechanical FEA & RVE Guide](./biomechanical_fea_and_rve_guide.md) |
| `op-mfg` | FFF DFM gatekeeper, open-drainage & ISO 10328 checks, dual `.3mf`, PDF dossiers, 4-axis carver CAM | [Manufacturing & DFM Guide](./manufacturing_and_dfm_guide.md) |
| `op-cli` | Headless CLI (`demo`, `qa`, `build`, `lint`, `diff`, `cam`, `compare`, `gait`) | [Crate README](../crates/op-cli/README.md) |
| `op-ui` | Dual-target `eframe`/`egui` + `wgpu` 4-step clinician CAD/CAM wizard (native & WebGL2 WASM) | [Workstation & WASM Guide](./workstation_and_wasm_guide.md) |
| `op-core-wasm` | Preserved `< 1.2 MB` Stage 1 `wasm-bindgen` kernel (`OpCoreWasm`) | [Workstation & WASM Guide](./workstation_and_wasm_guide.md) |

---

## 2. Demos & Runnable Examples Quickstart

| Demo / Example | Command | What It Demonstrates |
| :--- | :--- | :--- |
| **3D Clinician Workstation (`op-ui`)** | `cargo run -p op-ui --release` | Interactive 4-step native CAD/CAM GUI (Scan QA, Rectify, Lattice + FEA, Dual `.3mf` Export). |
| **Headless CAD/CAM CLI (`op-cli`)** | `cargo run -p op-cli --release -- demo --out-dir ./demo_tt --device tt` | Headless synthetic TT/TF/AFO build, QA, `.3mf`, carver mold, ICP comparison, and gait sizing. |
| **Stage 1 Kernel (`op-rectify`)** | `cargo run -p op-rectify --release --example rectify_and_shell -- --out-dir ./demo_rust_stage1` | Synthetic TT scan QA, `M_0` recipe `v1 -> v2` diffing, watertight socket shell, CNC carver mold. |
| **OpenLimb Normalizer (`op-rectify`)** | `cargo run -p op-rectify --release --example normalize_openlimb -- --help` | Scales and repairs OpenLimbTT/TF `.stl` scans to clinical millimeters with open proximal cuffs. |
| **TPU RVE Lookup (`op-rve`)** | `cargo run -p op-rve --no-default-features --example tpu_rve_lookup` | WASM-clean `< 1 µs` orthotropic modulus & buckling lookup + inverse density query. |
| **Blended Lattice Liner (`op-lattice`)** | `cargo run -p op-lattice --release --example lattice_liner_demo -- --out-dir ./demo_rust_lattice` | Landmark-driven Gyroid/Diamond/Auxetic blending, open-drainage verification, watertight meshing. |
| **Full E2E Pipeline (`op-core`)** | `cargo run -p op-core --release --example end_to_end_pipeline -- --out-dir ./demo_rust_e2e` | Complete STL -> Macro-FEA optimizer -> `0.5 mm` liner + rigid socket -> DFM + Dual `.3mf` + PDF dossier. |
| **Validation Suite (`op-core`)** | `cargo run -p op-core --release --example run_experiments` | Reproducible `EXP-1` through `EXP-5` quantitative accuracy, drift, watertightness, and CAM checks. |

*(Always pass `--release` when running `op-lattice`, `op-macro-fea`, `op-ui`, or `end_to_end_pipeline` so octree meshing and sparse `faer` FEA solves execute at full speed.)*

---

## 3. Walkthrough 1: Launch the 3D Clinician Workstation (`op-ui`)

### Native Desktop
```bash
cargo run -p op-ui --release
```
Inside the 4-step wizard:
1. **1. Import & Align**: Load a synthetic `TT` / `TF` / `AFO` limb or open an `.stl` scan, inspect `ScanQaReport`, and verify `20 mm` taut-tape circumferences.
2. **2. Rectify**: Apply non-destructive compression, landmark reliefs, or alignment in reference domain `M_0` with live delta heatmaps.
3. **3. Liner & Lattice**: Tune bony relief softness, calf volume-swing accommodation, hygiene skin mode, and nozzle diameter; click **Run Native Biomechanical FEA** to optimize topology weights and relative density via `op-macro-fea`.
4. **4. Export to FFF Slicer**: Run the FFF DFM gatekeeper (`validate_fff_part`) and export dual `.3mf` files, `.stl` meshes, `.opproj` snapshots, and PDF fabrication dossiers.

### Static Browser WASM Build
```bash
python3 scripts/build_ui_wasm.py --strict-budget
python3 -m http.server -d dist/op-ui-wasm-pages 8080
```
Open `http://127.0.0.1:8080/` in a WebGL2-enabled browser. No `SharedArrayBuffer` or special HTTP headers are required.

---

## 4. Walkthrough 2: Stage 1 Scan QA, Rectification & Shelling (`op-rectify`)

Run [`crates/op-rectify/examples/rectify_and_shell.rs`](../crates/op-rectify/examples/rectify_and_shell.rs):

```bash
cargo run -p op-rectify --release --example rectify_and_shell -- --out-dir ./demo_rust_stage1
```

This generates `sample_scan.stl`, `rectified_positive.stl`, `device_shell.stl`, `carver_positive.stl`, and `recipe_v2.oprecipe.json`, while printing `20 mm` taut-tape slices and the `v1 -> v2` recipe diff.

Minimal Rust API flow:
```rust
use op_rectify::{apply_recipe, build_tt_socket_shell, default_recipe_for_device, generate_transtibial_limb, run_scan_qa};

let case = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 44, 64, 42)?;
let (aligned, qa) = run_scan_qa(&case.mesh, None, None)?;
let recipe = default_recipe_for_device("tt", &case.landmark_coords);
let rectified = apply_recipe(&aligned, &recipe)?;
let shell = build_tt_socket_shell(&rectified.rectified_mesh, 4.5, 2.5, 5.0, 5.0, Some(38.0), None)?;
```

---

## 5. Walkthrough 3: Pre-Baked Orthotropic TPU Lookup (`op-rve`)

Run [`crates/op-rve/examples/tpu_rve_lookup.rs`](../crates/op-rve/examples/tpu_rve_lookup.rs) using `--no-default-features` (matching the WASM dependency profile without `faer` or `op-fem-core`):

```bash
cargo run -p op-rve --no-default-features --example tpu_rve_lookup
```

It prints homogenized `E_axial`, `E_radial`, `nu_axial_radial`, and compressive `buckling_onset_strain` across `Gyroid`, `OffsetDiamond`, and `ReEntrantAuxetic` for `TPU 85A` and `TPU 95A`, demonstrates inverse modulus-to-density lookup, and benchmarks query latency (`< 1 µs/query`).

```rust
use op_rve::{RveTopology, RveTpuTable, TpuFilament};

let table = RveTpuTable::embedded()?;
let props = table.query(RveTopology::ReEntrantAuxetic, 0.35, TpuFilament::Tpu85A)?;
let rho = table.invert_density_for_axial_modulus(RveTopology::Gyroid, TpuFilament::Tpu85A, 1.5)?;
```

---

## 6. Walkthrough 4: Implicit Multi-Topology Lattice Liner (`op-lattice`)

Run [`crates/op-lattice/examples/lattice_liner_demo.rs`](../crates/op-lattice/examples/lattice_liner_demo.rs):

```bash
# Fast 2.0 mm preview mesh (completes in < 1 s)
cargo run -p op-lattice --release --example lattice_liner_demo -- --out-dir ./demo_rust_lattice

# Production 0.5 mm FFF resolution mesh
cargo run -p op-lattice --release --example lattice_liner_demo -- --high-res --out-dir ./demo_rust_lattice
```

This builds `CoupledSdfs` from a synthetic limb, synthesizes a `ClinicalHeuristicField` blending `Gyroid` (bony relief), `OffsetDiamond` (load transfer), and `ReEntrantAuxetic` (calf volume swing), wraps it in a `HygieneSkinLiner` + `MatedLinerField`, runs `verify_open_drainage` (`0` trapped void voxels), and emits a watertight `liner_lattice.stl`.

---

## 7. Walkthrough 5: End-to-End Biomechanical FEA, DFM & Dual-`.3mf` Pipeline (`op-core`)

Run [`crates/op-core/examples/end_to_end_pipeline.rs`](../crates/op-core/examples/end_to_end_pipeline.rs):

```bash
cargo run -p op-core --release --example end_to_end_pipeline -- --out-dir ./demo_rust_e2e
```

This executes all 6 stages deterministically (`seed = 42`) on [`fixtures/synthetic_tt_limb.stl`](../fixtures/synthetic_tt_limb.stl):
1. `run_scan_qa` + non-destructive `apply_recipe`.
2. `build_coupled_liner_socket_sdfs` (1-Lipschitz SDFs).
3. `extrude_coupled_liner` + `WinklerFoundation` + `optimize_liner_from_load_cases` (Stance/Heel-Strike + ±5% diurnal volume swing -> `>= 20%` peak bony-prominence pressure reduction).
4. `0.5 mm` distal TPU liner patch meshing + ventilated rigid socket with ISO 4-hole pyramid mount + clearance check.
5. `validate_fff_part` (overhangs, `>= 2 * nozzle_mm` walls, open drainage, ISO 10328 distal wall thickness).
6. `export_dual_part_3mf` (`OrcaSlicer`) + `export_fabrication_dossier_bundle`.

### Artifacts Written to `--out-dir`

| File | Description |
| :--- | :--- |
| `patient_liner_tpu.3mf` | Slicer-ready compliant `TPU 85A` liner archive (`support_enabled: false`). |
| `patient_socket_rigid.3mf` | Slicer-ready structural `PETG` rigid outer socket archive. |
| `liner.stl` / `socket.stl` | Watertight 2-manifold binary STLs for inspection. |
| `device_dossier.pdf` / `.md` / `.json` | Pure-Rust PDF-1.4, Markdown, and JSON fabrication traceability dossier. |
| `recipe.oprecipe.json` | Canonical `.oprecipe.json` v0.1 parameter record. |

---

## 8. Using the Crates in Your Own Rust Project

### Native Full Pipeline (`Cargo.toml`)
```toml
[dependencies]
op-core = { path = "crates/op-core" }
op-rectify = { path = "crates/op-rectify" }                  # default features enable `sdf` (parry3d)
op-lattice = { path = "crates/op-lattice" }                  # default features enable `native` (fidget::jit + rayon)
op-rve = { path = "crates/op-rve" }                          # default features enable `native` (PBC + buckling)
op-macro-fea = { path = "crates/op-macro-fea" }
op-mfg = { path = "crates/op-mfg", features = ["parallel"] }
```

### Browser / `wasm32-unknown-unknown` Safe Subset
```toml
[dependencies]
op-core = { path = "crates/op-core" }
op-rectify = { path = "crates/op-rectify", default-features = false }
op-lattice = { path = "crates/op-lattice", default-features = false } # uses single-threaded fidget::vm
op-rve = { path = "crates/op-rve", default-features = false }         # embedded .ron lookup (< 1 us)
op-mfg = { path = "crates/op-mfg", default-features = false }
```

> **Engineering Conventions:** Every crate strictly uses millimeters (`mm`), Newtons (`N`), and Megapascals (`MPa`) in a right-handed Z-up (`+Z` proximal) frame, returns `Result<T, OpError>` with zero silent fallbacks, and accepts explicit `u64` seeds for deterministic execution.

---

## 9. Running Tests, Benchmarks & Verification Gates

```bash
# Full workspace test suite (includes Macro-FEA < 15s, >= 20% pressure reduction, RVE < 1us)
cargo test --workspace --release

# Full-limb 0.5 mm meshing timing benchmark (< 30s budget)
cargo test -p op-core --test e2e_benchmarks --release -- --ignored --nocapture bench_e2e_full_synthetic_tt_limb_05mm_meshing

# Stage 1 WASM tests & < 1.2 MB bundle check
cargo test -p op-core-wasm
python3 scripts/build_wasm_bundle.py

# Dual-target wasm32-unknown-unknown compilation gates
cargo check -p op-core -p op-rectify -p op-lattice -p op-mfg -p op-ui -p op-core-wasm --target wasm32-unknown-unknown --no-default-features
cargo check -p op-rve --no-default-features --target wasm32-unknown-unknown

# Auto-generated OpenAPI / API docs drift check
python3 scripts/generate_api_docs.py --check
```

---

**Next:** [Lattice & Meshing Guide](./lattice_and_meshing_guide.md) · [Biomechanical FEA & RVE Guide](./biomechanical_fea_and_rve_guide.md) · [Auto-Generated API Reference](./api/README.md)
