**Home (README)** | [Getting Started (Python)](./docs/getting_started.md) | [Getting Started (Rust)](./docs/getting_started_rust.md) | [CLI & Tools Reference](./docs/cli_and_tools_reference.md) | [`.oprecipe.json` Schema](./docs/oprecipe_schema.md) | [Action Plan](./o_p_technology_action_plan.md) | [Research](./research/practitioner_software_needs.md) | [Experiments](./experiments/high_value_experiments.md)

---

# props (`op-core`) — Open-Source O&P Digital CAD/CAM Kernel

**`props`** is an MIT-licensed research repository and headless Python toolkit (**`op-core`**) built to remove proprietary lock-in and destructive mesh editing from **Orthotics & Prosthetics (O&P)** digital workflows.

### Who This Is For & What It Solves
* **Practicing Clinicians (CPOs):** Catch bad mobile scans chairside in seconds (`qa`), verify `20 mm` landmark-anchored circumferences against tape measurements, and record unambiguous check-socket revisions in portable `.oprecipe.json` files.
* **O&P Technicians & Central Labs:** Apply non-destructive socket/AFO rectifications without topology drift, export watertight shells (`STL` + slicer-targeted `.3mf` reinforcement modifiers) *or* CNC foam-carver molds (`export_carver_positive`), and auto-generate custom-device traceability dossiers.
* **Biomedical / CAD Engineers:** Run deterministic, zero-dependency Python geometry experiments (`EXP-1`–`EXP-5`) without Blender (`bpy`), VTK, or OpenVDB installation friction.

---

## End-to-End Pipeline

```
  Raw Scan (.stl)
        │
        ▼
  [ 1. op-core qa ] ────► Prune floaters, flag double walls/seam steps/tears,
        │                 align +Z proximal, slice 20 mm MPT circumferences
        ▼
  [ 2. .oprecipe.json ] ► Non-destructive liner offset, compression, reliefs,
        │                 & AFO ankle posture evaluated in reference domain M_0
        ▼
  [ 3. op-core build ] ──┬─► device_shell.stl      (watertight, MPT/AFO aligned)
                         ├─► device_<slicer>.3mf   (100% distal/neck modifiers)
                         ├─► carver_positive.stl   (keyed mandrel + 12° collar)
                         └─► device_dossier.json/md (safety lint + audit log)
```

---

## 60-Second Quickstart (Zero External Dependencies)

Works immediately with **Python 3.11 / 3.12+** using only the standard library:

```bash
# 1. Launch the 3D Browser UI (interactive WebGL scan QA, click landmarks, sliders & exports)
PYTHONPATH=src python3 -m op_core.cli ui --port 8765

# 2. Or run an end-to-end offline CLI demo (generates sample scan, recipe, STL, .3mf, carver mold, dossier)
PYTHONPATH=src python3 -m op_core.cli demo --out-dir ./demo_tt --device tt --target orcaslicer

# 3. Try the Ankle-Foot Orthosis (AFO) demo
PYTHONPATH=src python3 -m op_core.cli demo --out-dir ./demo_afo --device afo --target prusaslicer

# 4. Inspect CLI help for all commands (ui, demo, qa, build, lint, diff)
PYTHONPATH=src python3 -m op_core.cli --help
```

*(Optional editable install: `pip install -e .` enables `op-core ...` directly on your `PATH`.)*

### Rust Workstation & Examples Quickstart

```bash
# Launch the native 3D eframe/wgpu clinician workstation
cargo run -p op-ui --release

# Or run the full deterministic Rust pipeline (Macro-FEA -> 0.5 mm lattice -> DFM -> Dual .3mf & PDF)
cargo run -p op-core --release --example end_to_end_pipeline -- --out-dir ./demo_rust_e2e
```
See [**Getting Started (Rust)**](./docs/getting_started_rust.md) for all 4 runnable Cargo examples (`rectify_and_shell`, `tpu_rve_lookup`, `lattice_liner_demo`, `end_to_end_pipeline`) and WASM build steps.

---

## Navigation Map

### User Guides & Specifications
| Page | What You Will Find |
| :--- | :--- |
| [**Getting Started (Python)**](./docs/getting_started.md) | Step-by-step walkthroughs for `demo`, `qa`, `build`, `diff`, and inspecting every output file. |
| [**Getting Started (Rust)**](./docs/getting_started_rust.md) | Hands-on Rust workspace guide, `op-ui` desktop/WASM launch, and 4 runnable Cargo examples. |
| [**CLI & Tools Reference**](./docs/cli_and_tools_reference.md) | Complete flags, defaults, and Python module API guide for `op-core` and `scripts/run_experiments.py`. |
| [**`.oprecipe.json` Schema**](./docs/oprecipe_schema.md) | Canonical coordinate frame (`+Z` proximal, `+Y` anterior) and field-by-field authoring cookbook. |
| [**Examples (`examples/`)**](./examples/tt_socket.oprecipe.json) | Ready-to-run [`tt_socket.oprecipe.json`](./examples/tt_socket.oprecipe.json), [`tt_socket_v2.oprecipe.json`](./examples/tt_socket_v2.oprecipe.json), [`tf_socket.oprecipe.json`](./examples/tf_socket.oprecipe.json), and [`afo_leaf.oprecipe.json`](./examples/afo_leaf.oprecipe.json). |

### Strategy, Research & Benchmarks
| Page | What You Will Find |
| :--- | :--- |
| [**Practitioner Needs Research**](./research/practitioner_software_needs.md) | Clinical & technician pain points, audit of `ufit-blender`, `orthopen`, `ampscan`, and `Meshmixer`, plus priority rankings. |
| [**Action Plan (v2.1)**](./o_p_technology_action_plan.md) | Architecture blueprint (`op-core` MIT kernel + thin UI adapters), hardware specs, licensing boundaries, and 16-week roadmap. |
| [**Validation Experiments**](./experiments/high_value_experiments.md) | Hypotheses, datasets, protocols, and quantitative pass/fail gates for `EXP-1` through `EXP-6`. |

### Rust Workspace Crates, Deep Guides & Auto-Generated API Docs
| Crate / Guide | Scope |
| :--- | :--- |
| [`op-core`](./crates/op-core/README.md) | Physical units (`mm`, `N`, `MPa`), `OpError`, `ScalarField`/`IntervalField`, `LinerSocketInterface`, `TriMesh`. |
| [`op-rectify`](./crates/op-rectify/README.md) | Stage 1 Scan QA, mesh repair, `.oprecipe.json` rectification, synthetic limbs, shelling, optional `parry3d` `sdf`. |
| [`op-lattice`](./crates/op-lattice/README.md) · [Guide](./docs/lattice_and_meshing_guide.md) | `fidget` implicit unit cells, multi-topology blending, hygiene skins, mating, and dual-target octree mesher. |
| [`op-fem-core`](./crates/op-fem-core/README.md) · [`op-rve`](./crates/op-rve/README.md) · [`op-macro-fea`](./crates/op-macro-fea/README.md) · [FEA & RVE Guide](./docs/biomechanical_fea_and_rve_guide.md) | `F-bar`/`Q1 SRI` Neo-Hookean FEM, periodic voxel RVE + pre-baked TPU table, Winkler limb & field-driven liner optimizer. |
| [`op-mfg`](./crates/op-mfg/README.md) · [MFG & DFM Guide](./docs/manufacturing_and_dfm_guide.md) | FFF DFM gatekeeper, open-drainage & ISO 10328 checks, dual-part `.3mf`, PDF dossiers, 4-axis carver CAM. |
| [`op-ui`](./crates/op-ui/README.md) · [`op-core-wasm`](./crates/op-core-wasm/README.md) · [Workstation & WASM Guide](./docs/workstation_and_wasm_guide.md) | Dual-target `eframe`/`wgpu` 4-step clinician wizard + preserved `< 1.2 MB` Stage 1 WASM kernel. |
| [**Auto-Generated API Reference (`docs/api/`)**](./docs/api/README.md) | `utoipa` OpenAPI 3.1 schemas for public Rust crates + zero-dependency OpenAPI 3.1 & module reference for Python. |

### Code & Verification
* **Core Package:** [`src/op_core/`](./src/op_core/__init__.py) (`ui_server`, `cli`, `scan_qa`, `repair`, `metrology`, `recipe`, `rectify`, `shell`, `carver_cam`, `export_3mf`, `linter`, `gait_bridge`, `accel`, `mesh`, `math3d`, `synthetic`).
* **Subprocess FEA & Blender Adapters (`GPL` boundary):** [`src/op_fea/`](./src/op_fea/__init__.py) (`CalculiX` ISO 10328 `.inp`/`.dat`), [`adapters/blender_op_bridge.py`](./adapters/blender_op_bridge.py) (Blender 3.6/4.0+ clinical workspace bridge).
* **Unit Tests (`38` tests):** `PYTHONPATH=src python3 -m unittest discover -s tests -v`
* **Experiment Runner (`EXP-1`–`EXP-5B`):** `PYTHONPATH=src python3 scripts/run_experiments.py`
* **External Dataset Fetcher:** `PYTHONPATH=src python3 scripts/fetch_openlimb.py --help`
* **Gait Example:** [`examples/sample_gait.mot`](./examples/sample_gait.mot) (`op-core gait examples/sample_gait.mot`)
* **License:** [`LICENSE`](./LICENSE) (MIT).
