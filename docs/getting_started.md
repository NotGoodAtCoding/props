[Home (README)](../README.md) | **Getting Started** | [Getting Started (Rust Crates)](./getting_started_rust.md) | [CLI & Tools Reference](./cli_and_tools_reference.md) | [`.oprecipe.json` Schema](./oprecipe_schema.md) | [Experiments](../experiments/high_value_experiments.md)

---

# Getting Started with `props` (`op-ui` & `op-cli`)

> **Who this page is for:** Practicing O&P clinicians (CPOs), fabrication technicians, and developers running `props` for the first time.  
> **What you will learn:** How to launch the 3D workstation (`op-ui`), run the offline `op-cli` demo, inspect a raw `.stl` limb scan with chairside QA, compile a `.oprecipe.json` recipe into printable/carvable files, and compare two check-socket revisions.

*(Looking to embed the crates directly in Rust code or build WebAssembly bundles? See [Getting Started with the Rust Crates](./getting_started_rust.md).)*

---

## 1. Prerequisites & Setup

Requires a **Rust stable toolchain** (`cargo` / `rustc`, 2021 edition). On desktop Linux, `op-ui` also uses `pkg-config` and `libfontconfig1-dev`:

```bash
cargo --version
cargo test -p op-cli --release
cargo run -p op-cli --release -- --help
```

---

## 2. Walkthrough 1: Launch the 3D Workstation (`op-ui`)

Start the native 4-step CAD/CAM clinician workstation (`eframe` / `egui` + `wgpu`):

```bash
cargo run -p op-ui --release
```

Inside the 4-step wizard:
1. **1. Import & Align:** Load a synthetic `TT` / `TF` / `AFO` sample or open any `.stl` scan (in mm) to inspect `PASS`/`WARN`/`FAIL` QA metrics, `20 mm` taut-tape slices, and anatomical landmarks.
2. **2. Rectify:** Adjust non-destructive `M_0` `.oprecipe.json` parameters and inspect radial delta heatmaps.
3. **3. Liner & Lattice:** Tune bony relief softness, calf volume-swing accommodation, hygiene skin mode, and FFF nozzle width; run native `op-macro-fea` optimization and inspect contact pressure & cellular lattice views.
4. **4. Export to FFF Slicer:** Run the FFF DFM gatekeeper (`validate_fff_part`) and export dual `.3mf` files, watertight `.stl` meshes, `.opproj` snapshots, and PDF/MD/JSON fabrication dossiers.

---

## 3. Walkthrough 2: Run the Headless `op-cli` Demo

If you don't have a patient `.stl` scan handy, use `op-cli demo` to generate a synthetic transtibial (TT), transfemoral (TF), or Ankle-Foot Orthosis (AFO) scan and compile Stage 1 outputs:

```bash
# Transtibial socket demo (OrcaSlicer .3mf + CNC carver mold + PDF/MD/JSON dossier)
cargo run -p op-cli --release -- demo --out-dir ./demo_tt --device tt --target orcaslicer

# Ankle-Foot Orthosis (AFO) demo (ankle neutralization + sole flattening + coaxial joints)
cargo run -p op-cli --release -- demo --out-dir ./demo_afo --device afo --target prusaslicer
```

### What Gets Created in `./demo_tt/`

| Output File | Who Uses It | Purpose |
| :--- | :--- | :--- |
| `sample_scan.stl` | Clinician / QA | Synthetic raw limb scan (mm units) used as input. |
| `sample.oprecipe.json` | Clinician & Lab | Portable, human-readable record of all reductions, reliefs, and alignment angles. |
| `rectified_positive.stl` | Technician | Modified limb positive after liner subtraction, compression, and landmark reliefs. |
| `device_shell.stl` | 3D Print Tech | Watertight printable shell with rounded proximal brim, `5°/5°` MPT alignment, and captive M6 nut pockets. |
| `device_orcaslicer.3mf` | 3D Print Tech | Slicer-ready `.3mf` embedding a `100%` infill / `6`-perimeter modifier volume around the distal pyramid zone. |
| `carver_positive.stl` | Central Lab / Carver | Positive mold extended with a `12°` tapered thermoforming draft collar and square-keyed `25.4 mm` mandrel bore. |
| `device_dossier.pdf` / `.md` / `.json` | Clinician / QA | Traceability bundle (scan SHA-256, 20 mm circumferences, lint result, and operations log). |

---

## 4. Walkthrough 3: Chairside Scan QA (`op-cli qa`)

Before spending time sculpting an input `.stl` scan, run `qa` on any binary or ASCII `.stl` scan:

```bash
cargo run -p op-cli --release -- qa ./demo_tt/sample_scan.stl --out-stl ./demo_tt/aligned.stl
```

What `qa` checks and outputs (as JSON):
1. **Status (`PASS` / `WARN` / `FAIL`):**
   * `floater_components_removed`: Detached background/table fragments automatically pruned.
   * `proximal_cuff_loops` vs. `internal_tear_loops`: Verifies the open proximal cuff is intact and flags unintended scanning holes (`FAIL`).
   * `double_wall_vertices`: Flags overlapping SLAM tracking surfaces (`FAIL` if `> 15` stacked vertices).
   * `seam_step_score_mm`: Flags sharp loop-closure ridge steps (`FAIL` if `> 1.0 mm`).
   * `detected_scale_ratio`: If you pass `--measured-bar-mm` and `--expected-bar-mm`, flags scale drift exceeding `±2.0%`.
2. **`slices` (20 mm Taut-Tape Table):** Convex-hull circumferences and cross-sectional areas measured every `20 mm` downward from the Mid-Patellar Tendon (MPT) anchor plane.

---

## 5. Walkthrough 4: Compile & Revise a Recipe (`build` + `diff`)

To run `build` with your own scan and one of the example recipes in [`examples/`](../examples/tt_socket.oprecipe.json):

```bash
cargo run -p op-cli --release -- build \
  ./demo_tt/sample_scan.stl \
  examples/tt_socket.oprecipe.json \
  --out-dir ./build_v1 \
  --target orcaslicer
```

If a patient returns from a check-socket fitting needing less global compression (`-3.0% -> -1.5%`) and extra fibular head relief (`+4.0 mm -> +5.5 mm`), update the recipe (see [`examples/tt_socket_v2.oprecipe.json`](../examples/tt_socket_v2.oprecipe.json)) and inspect the exact clinical diff before rebuilding:

```bash
cargo run -p op-cli --release -- diff \
  examples/tt_socket.oprecipe.json \
  examples/tt_socket_v2.oprecipe.json
```

Because `op-rectify` evaluates every relief in the **undeformed reference mesh domain (`M_0`)**, relaxing global compression in `v2` will **not** distort or shift surrounding anatomical reliefs.

---

## 6. Verify Tests & Stage 1 Experiments

Run the full workspace release test suite and reproducible Stage 1 experiment runner (`EXP-1` through `EXP-5`) anytime:

```bash
cargo test --workspace --release
cargo run -p op-core --release --example run_experiments
```

---

**Next:** [CLI & Tools Reference](./cli_and_tools_reference.md) · [Getting Started with Rust Crates](./getting_started_rust.md) · [`.oprecipe.json` Schema](./oprecipe_schema.md)
