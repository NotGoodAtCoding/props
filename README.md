**Home (README)** | [Getting Started](./docs/getting_started.md) | [Getting Started (Rust Crates)](./docs/getting_started_rust.md) | [CLI & Tools Reference](./docs/cli_and_tools_reference.md) | [`.oprecipe.json` Schema](./docs/oprecipe_schema.md) | [Action Plan](./o_p_technology_action_plan.md) | [Research](./research/practitioner_software_needs.md) | [Experiments](./experiments/high_value_experiments.md)

---

# `props` (`op-core`) — O&P Digital CAD/CAM Suite

**`props`** is an MIT / Apache-2.0 dual-licensed computational geometry, biomechanical FEA, and CAD/CAM workspace built to remove proprietary lock-in and destructive mesh editing from **Orthotics & Prosthetics (O&P)** digital workflows.

### Who This Is For & What It Solves
* **Practicing Clinicians (CPOs):** Catch bad mobile scans chairside in seconds (`op-cli qa` or the `op-ui` wizard), verify landmark-anchored circumferences against tape measurements, and record check-socket revisions in portable `.oprecipe.json` files.
* **O&P Technicians & Central Labs:** Apply non-destructive socket/AFO rectifications without topology drift, run Fused Filament Fabrication (FFF) Design for Manufacturing (DFM) checks and dual-part `.3mf` export (`TPU 85A` lattice liner + rigid `PETG` socket) *or* CNC foam-carver molds (`export_carver_positive`), and auto-generate custom-device traceability dossiers (PDF/MD/JSON).
* **Biomedical / CAD Engineers:** Run deterministic biomechanical macro-FEA (Finite Element Analysis) contact solves (`op-macro-fea`), periodic Representative Volume Element (RVE) homogenization (`op-rve`), and interval-pruned implicit TPMS lattice meshing (`op-lattice`) natively or in WebAssembly without native C++/VTK/OpenVDB runtime friction.

---

## End-to-End Pipeline

```text
  Raw Scan (.stl)
        │
        ▼
  [ 1. op-cli qa ] ──────► Prune floaters, flag double walls/seam steps/tears,
        │                  align +Z proximal, slice 20 mm MPT circumferences
        ▼
  [ 2. .oprecipe.json ] ─► Non-destructive liner offset, compression, reliefs,
        │                  & AFO ankle posture evaluated in reference domain M_0
        ▼
  [ 3. Stage 2 / op-cli ]┬─► patient_liner_tpu.3mf + patient_socket_rigid.3mf (DFM-gated dual .3mf)
                         ├─► device_shell.stl / device_<slicer>.3mf (Stage 1 shell + reinforcement)
                         ├─► carver_positive.stl + carver.gcode (keyed mandrel + 12° collar)
                         └─► device_dossier.pdf/md/json (safety lint + EU MDR / FDA audit log)
```

---

## 60-Second Quickstart (Pure Rust Workspace)

```bash
# 1. Launch the native 3D clinician workstation (eframe/wgpu 4-step CAD/CAM wizard)
cargo run -p op-ui --release

# 2. Or run an end-to-end headless Stage 1 CLI demo (STL, .3mf, carver mold, PDF dossier)
cargo run -p op-cli --release -- demo --out-dir ./demo_tt --device tt --target orcaslicer

# 3. Try the Ankle-Foot Orthosis (AFO) headless demo
cargo run -p op-cli --release -- demo --out-dir ./demo_afo --device afo --target prusaslicer

# 4. Run the full Stage 2 deterministic pipeline (Macro-FEA -> 0.5 mm lattice -> DFM -> Dual .3mf & PDF)
cargo run -p op-core --release --example end_to_end_pipeline -- --out-dir ./demo_rust_e2e
```
See [**Getting Started (CLI & Workstation)**](./docs/getting_started.md) and [**Getting Started (Rust Crates)**](./docs/getting_started_rust.md) for all runnable examples (`rectify_and_shell`, `tpu_rve_lookup`, `lattice_liner_demo`, `end_to_end_pipeline`, `run_experiments`, `normalize_openlimb`) and WebAssembly build steps.

---

## Navigation Map

### User Guides & Specifications
| Page | What You Will Find |
| :--- | :--- |
| [**Getting Started**](./docs/getting_started.md) | Step-by-step walkthroughs for `op-ui`, `op-cli` (`demo`, `qa`, `build`, `diff`, `cam`, `compare`, `gait`), and inspecting outputs. |
| [**Getting Started with Rust Crates**](./docs/getting_started_rust.md) | Developer guide for wiring workspace crates, runnable Cargo examples, and WASM targets. |
| [**CLI & Tools Reference**](./docs/cli_and_tools_reference.md) | Complete flags, defaults, and Rust crate map for `op-cli`, `run_experiments`, and `normalize_openlimb`. |
| [**`.oprecipe.json` Schema**](./docs/oprecipe_schema.md) | Canonical coordinate frame (`+Z` proximal, `+Y` anterior) and field-by-field authoring cookbook. |
| [**Examples (`examples/`)**](./examples/tt_socket.oprecipe.json) | Ready-to-run [`tt_socket.oprecipe.json`](./examples/tt_socket.oprecipe.json), [`tt_socket_v2.oprecipe.json`](./examples/tt_socket_v2.oprecipe.json), [`tf_socket.oprecipe.json`](./examples/tf_socket.oprecipe.json), and [`afo_leaf.oprecipe.json`](./examples/afo_leaf.oprecipe.json). |

### Workspace Crates, Deep Guides & Auto-Generated API Docs
| Crate / Guide | Scope |
| :--- | :--- |
| [`op-core`](./crates/op-core/README.md) | Physical units (`mm`, `N`, `MPa`), `OpError`, `ScalarField`/`IntervalField`, `LinerSocketInterface`, `TriMesh`. |
| [`op-rectify`](./crates/op-rectify/README.md) | Stage 1 Scan QA, mesh repair, `.oprecipe.json` rectification, ICP metrology, gait bridge, synthetic limbs, shelling, optional `parry3d` `sdf`. |
| [`op-lattice`](./crates/op-lattice/README.md) · [Guide](./docs/lattice_and_meshing_guide.md) | `fidget` implicit unit cells, multi-topology blending, hygiene skins, mating, and dual-target octree mesher. |
| [`op-fem-core`](./crates/op-fem-core/README.md) · [`op-rve`](./crates/op-rve/README.md) · [`op-macro-fea`](./crates/op-macro-fea/README.md) · [FEA & RVE Guide](./docs/biomechanical_fea_and_rve_guide.md) | `F-bar`/`Q1 SRI` Neo-Hookean FEM, periodic voxel RVE + pre-baked TPU table, Winkler limb & field-driven liner optimizer. |
| [`op-mfg`](./crates/op-mfg/README.md) · [MFG & DFM Guide](./docs/manufacturing_and_dfm_guide.md) | FFF DFM gatekeeper, open-drainage & ISO 10328 checks, dual-part `.3mf`, PDF dossiers, 4-axis carver CAM. |
| [`op-cli`](./crates/op-cli/README.md) | Headless CLI binary (`demo`, `qa`, `build`, `lint`, `diff`, `cam`, `compare`, `gait`). |
| [`op-ui`](./crates/op-ui/README.md) · [`op-core-wasm`](./crates/op-core-wasm/README.md) · [Workstation & WASM Guide](./docs/workstation_and_wasm_guide.md) | Dual-target `eframe`/`wgpu` 4-step clinician wizard + preserved `< 1.2 MB` Stage 1 WASM kernel. |
| [**Auto-Generated API Reference (`docs/api/`)**](./docs/api/README.md) | `utoipa` OpenAPI 3.1 schemas for public Rust crates. |

### Research & Benchmarks
| Page | What You Will Find |
| :--- | :--- |
| [**Practitioner Needs Research**](./research/practitioner_software_needs.md) | Clinical & technician pain points, audit of `ufit-blender`, `orthopen`, `ampscan`, and `Meshmixer`, plus priority rankings. |
| [**Action Plan**](./o_p_technology_action_plan.md) | Architecture design notes, hardware specs, and milestone roadmap. |
| [**Validation Experiments**](./experiments/high_value_experiments.md) | Hypotheses, datasets, protocols, and quantitative pass/fail gates for `EXP-1` through `EXP-6`. |

### Verification Commands
* **Workspace Test Suite:** `cargo test --workspace --release`
* **Stage 1 Experiment Suite (`EXP-1`–`EXP-5`):** `cargo run -p op-core --release --example run_experiments`
* **OpenLimb Dataset Normalizer:** `cargo run -p op-rectify --release --example normalize_openlimb -- --help`
* **Gait Example:** `cargo run -p op-cli --release -- gait examples/sample_gait.mot`
* **Stage 1 WASM Tests & Bundle:** `cargo test -p op-core-wasm && python3 scripts/build_wasm_bundle.py`
* **License:** [`LICENSE`](./LICENSE) (`MIT OR Apache-2.0`).
