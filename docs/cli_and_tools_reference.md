[Home (README)](../README.md) | [Getting Started](./getting_started.md) | **CLI & Tools Reference** | [`.oprecipe.json` Schema](./oprecipe_schema.md) | [Experiments](../experiments/high_value_experiments.md)

---

# CLI, Cargo Examples & Crate Reference (`op-cli`)

> **Who this page is for:** Technicians, clinical engineers, and contributors looking up exact `op-cli` command flags, runnable benchmark/dataset examples, or Rust crate boundaries.

---

## 1. Headless CLI (`op-cli`)

Run via `cargo run -p op-cli --release -- <COMMAND>` (or `op-cli <COMMAND>` after `cargo install --path crates/op-cli`). Every command prints structured JSON to stdout.

### `op-cli demo`
Generates a synthetic clinical mesh + `.oprecipe.json`, executes the Stage 1 pipeline, and writes all CAD/CAM outputs to `--out-dir`.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--out-dir DIR` | *(required)* | Output directory for sample inputs and compiled outputs. |
| `--device {tt,tf,afo}` | `tt` | `tt` = transtibial socket; `tf` = transfemoral socket; `afo` = ankle-foot orthosis. |
| `--target {orcaslicer,prusaslicer}` | `orcaslicer` | Slicer modifier schema embedded into the output `.3mf`. |

### `op-cli qa`
Validates a raw `.stl` scan, prunes background floaters, aligns `+Z` proximal, and computes `20 mm` taut-tape circumferences. Exit code is `0` on `PASS`/`WARN` and `1` on `FAIL`.

| Argument / Flag | Default | Description |
| :--- | :--- | :--- |
| `<SCAN.stl>` | *(required)* | Path to input binary or ASCII `.stl` mesh (in millimeters). |
| `--out-stl PATH` | `None` | Optional path to save the cleaned, canonically aligned binary `.stl`. |
| `--measured-bar-mm FLOAT` | `None` | Measured length of a reference calibration bar in the scan (mm). |
| `--expected-bar-mm FLOAT` | `100.0` | True physical length of the calibration bar (mm). Drift `> ±2%` triggers `FAIL`. |

### `op-cli build`
Compiles an input `.stl` scan + `.oprecipe.json` v0.1 file into `rectified_positive.stl`, `device_shell.stl`, `device_<target>.3mf`, `carver_positive.stl` (for TT/TF), and `device_dossier.pdf`/`.md`/`.json`.

| Argument / Flag | Default | Description |
| :--- | :--- | :--- |
| `<SCAN.stl>` | *(required)* | Input `.stl` limb scan (mm). |
| `<RECIPE.oprecipe.json>` | *(required)* | Input `.oprecipe.json` v0.1 specification. |
| `--out-dir DIR` | *(required)* | Directory to write generated STL, `.3mf`, and dossier files. |
| `--target {orcaslicer,prusaslicer}` | `orcaslicer` | Slicer modifier schema (`model_settings.config` vs `Slic3r_PE_model.config`). |

### `op-cli lint`
Inspects any finished shell `.stl` for watertight 2-manifoldness, minimum wall thickness, trimline notch radius, and print-Z tilt.

```bash
cargo run -p op-cli --release -- lint ./demo_tt/device_shell.stl --min-wall-mm 2.5
```

### `op-cli diff`
Prints a structured JSON diff between two `.oprecipe.json` files (e.g., check socket v1 vs. v2).

```bash
cargo run -p op-cli --release -- diff examples/tt_socket.oprecipe.json examples/tt_socket_v2.oprecipe.json
```

### `op-cli cam`
Generates GRBL/LinuxCNC-compatible 4-axis rotary foam-carver G-code (`X`, `Z`, `A`) from `carver_positive.stl` and verifies ball-nose stock removal (`max_gouge_mm == 0`, `mandrel_collisions == 0`).

```bash
cargo run -p op-cli --release -- cam ./demo_tt/carver_positive.stl --out-gcode ./demo_tt/carver.gcode --ball-radius-mm 4.0
```

### `op-cli compare`
Rigidly registers a follow-up scan onto a baseline scan via trimmed Horn/ICP (`op-rectify::metrology`) and reports signed surface deviation and limb volume change (`%`).

```bash
cargo run -p op-cli --release -- compare visit1.stl visit2.stl --out-stl visit2_aligned.stl
```

### `op-cli gait`
Parses OpenCap / OpenSim `.mot` kinematics and GRF tables (`op-rectify::gait_bridge`) to flag knee asymmetry, plantarflexion drop-foot, and ISO 10328 peak load sizing.

```bash
cargo run -p op-cli --release -- gait examples/sample_gait.mot --side left --body-mass-kg 80
```

---

## 2. Experiment Runner & Dataset Tools (Cargo Examples)

### Validation Experiments (`run_experiments`)
Reproducibly runs `EXP-1` through `EXP-5` defined in [`experiments/high_value_experiments.md`](../experiments/high_value_experiments.md):

```bash
# Run all Stage 1 validation experiments (EXP-1, EXP-2, EXP-2B+3, EXP-4+5)
cargo run -p op-core --release --example run_experiments

# Run a single experiment group
cargo run -p op-core --release --example run_experiments -- --exp EXP-1
```

| `--exp` Value | Benchmarks Executed |
| :--- | :--- |
| `all` | Runs every group below and exits `0` only if all pass. |
| `EXP-1` | 5-seed tilted/noisy `20 mm` circumference error, 5-seed corrupted-scan detection, ICP & atrophy (`EXP-1B`). |
| `EXP-2` | Reference-domain `M_0` zoned-isolation drift + global-scale relief-height invariance. |
| `EXP-2B_and_EXP-3` | 10 watertight MPT-aligned TT shells, 5 neutralized sole-flattened AFO shells, 3 repaired closed torn TT+TF shells. |
| `EXP-4_and_EXP-5` | Dual-schema `.3mf` checks, safety linter discrimination, 5 keyed carver positives, and 4-axis G-code simulation. |

### OpenLimb Benchmark Normalizer (`normalize_openlimb`)
Scales and repairs OpenLimbTT / OpenLimbTF benchmark STLs to clinical millimeters with open proximal cuffs:

```bash
# Offline directory normalization
cargo run -p op-rectify --release --example normalize_openlimb -- --input ./raw_stls --out-dir ./normalized_tt --target-length-mm 180

# Online clone + normalize
cargo run -p op-rectify --release --example normalize_openlimb -- --clone tt --dest ./data_external --target-length-mm 180
```

---

## 3. Workspace Crates & Interactive / WASM Tools

| Crate | Purpose | Reference |
| :--- | :--- | :--- |
| `op-core` | Units (`mm`, `N`, `MPa`), `OpError`, `ScalarField`/`IntervalField`, `LinerSocketInterface`, `TriMesh`, binary STL I/O | [`crates/op-core/README.md`](../crates/op-core/README.md) |
| `op-rectify` | Stage 1 Scan QA, repair, rectification, ICP metrology, gait bridge, synthetic limbs, shelling, optional `parry3d` `sdf` | [`crates/op-rectify/README.md`](../crates/op-rectify/README.md) |
| `op-lattice` | `fidget` FFF unit cells, blending, hygiene skins, mating, dual-target octree mesher | [`docs/lattice_and_meshing_guide.md`](./lattice_and_meshing_guide.md) |
| `op-fem-core` | Locking-free `F-bar Tet4` / `Q1 SRI Hex8` linear & Neo-Hookean FEM + sparse `faer` solvers | [`docs/biomechanical_fea_and_rve_guide.md`](./biomechanical_fea_and_rve_guide.md) |
| `op-rve` | Periodic voxel RVE homogenization + embedded `< 1 us` orthotropic TPU lookup table | [`docs/biomechanical_fea_and_rve_guide.md`](./biomechanical_fea_and_rve_guide.md) |
| `op-macro-fea` | Radial-extruded liner FEA, Winkler soft-tissue limb, rigid socket contact, field-driven optimizer | [`docs/biomechanical_fea_and_rve_guide.md`](./biomechanical_fea_and_rve_guide.md) |
| `op-mfg` | FFF DFM gatekeeper, dual `.3mf`, pre-print linter, PDF-1.4 fabrication dossiers, 4-axis carver CAM | [`docs/manufacturing_and_dfm_guide.md`](./manufacturing_and_dfm_guide.md) |
| `op-cli` | Headless Stage 1 CLI binary (`demo`, `qa`, `build`, `lint`, `diff`, `cam`, `compare`, `gait`) | [`crates/op-cli/README.md`](../crates/op-cli/README.md) |
| `op-ui` | Native desktop & WebGL2 WASM 4-step clinician workstation (`eframe` / `egui` + `wgpu`) | [`docs/workstation_and_wasm_guide.md`](./workstation_and_wasm_guide.md) |
| `op-core-wasm` | Preserved `< 1.2 MB` Stage 1 `wasm-bindgen` kernel + standalone WebGL1 HTML workstation | [`docs/workstation_and_wasm_guide.md`](./workstation_and_wasm_guide.md) |

All OpenAPI 3.1 payloads emitted via `utoipa` are indexed in [`docs/api/README.md`](./api/README.md).
