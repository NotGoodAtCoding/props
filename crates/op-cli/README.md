# `op-cli`

Headless pure-Rust O&P CAD/CAM command-line interface wrapping [`op-core`](../op-core/README.md), [`op-rectify`](../op-rectify/README.md), and [`op-mfg`](../op-mfg/README.md).

## Subcommands

- `demo` — Generate a synthetic `TT`, `TF`, or `AFO` limb scan + `.oprecipe.json` and run the full Stage 1 CAD/CAM compilation pipeline.
- `qa` — Chairside Scan QA (`PASS`/`WARN`/`FAIL`), canonical `+Z` proximal alignment, calibration bar scale verification, and `20 mm` taut-tape circumferences.
- `build` — Compile an `.stl` scan + `.oprecipe.json` v0.1 recipe into `rectified_positive.stl`, `device_shell.stl`, `device_<target>.3mf`, `carver_positive.stl`, and archival JSON/MD/PDF dossiers.
- `lint` — Audit an existing shell STL for watertight 2-manifoldness, minimum wall thickness, and trimline radius.
- `diff` — Emit a structured JSON revision diff between two `.oprecipe.json` files.
- `cam` — Generate 4-axis rotary foam-carver G-code and simulate ball-nose stock removal (`RMS`, gouges, mandrel collisions).
- `compare` — Rigidly register a follow-up scan onto a baseline scan via 3D ICP and compute surface RMSE + limb volume delta (`%`).
- `gait` — Parse OpenCap / OpenSim `.mot` curves for knee asymmetry, foot-drop detection, and ISO 10328 force sizing.

## Quick Run

```bash
cargo run -p op-cli --release -- demo --out-dir ./demo_tt --device tt --target orcaslicer
cargo run -p op-cli --release -- --help
```

## Documentation

- [Getting Started](../../docs/getting_started.md)
- [CLI & Tools Reference](../../docs/cli_and_tools_reference.md)
