# `op-rectify`

Stage 1 clinical O&P geometry kernel providing chairside scan QA, automated mesh repair, non-destructive `.oprecipe.json` v0.1 rectification, procedural anatomical limb/foot generators, and watertight socket/AFO shelling.

## Architectural Points

- **Chairside Scan QA (`scan_qa.rs`)**: Prunes detached floaters, classifies proximal cuff vs. internal tear boundary loops, detects double walls and seam steps, aligns to the canonical `+Z` proximal frame, and measures `20 mm` taut-tape circumferences.
- **Mesh Repair (`repair.rs`)**: Deterministic vertex welding, consistent outward winding repair, small-hole filling, and axial Z clipping.
- **Non-Destructive Rectification (`recipe.rs`, `rectify.rs`)**: Evaluates `.oprecipe.json` v0.1 (`OpRecipe`) operators (`global_compression`, `zoned_compression`, `landmark_relief`, `sculpt_stroke`, `afo_posture`, Taubin `smooth`) against the undeformed reference mesh `M₀` with `< 1e-5 mm` modifier round-trip error.
- **Procedural Anatomical Fixtures (`synthetic.rs`) & Shelling (`shell.rs`)**: Generates deterministic seeded TT, TF, and foot-ankle AFO meshes (plus `corrupt_scan` artifact injection) and compiles watertight variable-wall shells, contoured trimlines, hardware mounts, and CNC foam-carver positives.
- **ICP Metrology (`metrology.rs`) & Gait Sizing (`gait_bridge.rs`)**: Computes Horn rigid-body ICP alignment, signed surface deviation heatmaps, volumetric change (`compare_scans`), and OpenSim/OpenCap `.mot` kinematics / ISO 10328 load sizing (`analyze_gait_mot`).
- **Optional `sdf` Feature (`sdf.rs`)**: Enables `parry3d` BVH queries (`MeshSdf`, `OffsetSdf`, trilinear `SdfGrid`, and `CoupledSdfs`) used by `op-lattice`, `op-macro-fea`, and `op-ui`. Disabled (`default-features = false`) in `op-core-wasm` to keep Stage 1 WASM `< 1.2 MB`.

## Build & Test

```bash
cargo run -p op-rectify --release --example rectify_and_shell
cargo test -p op-rectify
cargo check -p op-rectify --target wasm32-unknown-unknown --no-default-features
cargo check -p op-rectify --features sdf --target wasm32-unknown-unknown
```

## Documentation

- [Getting Started with Rust Crates](../../docs/getting_started_rust.md)
- [`.oprecipe.json` v0.1 Schema](../../docs/oprecipe_schema.md)
- [Workstation & WASM Guide](../../docs/workstation_and_wasm_guide.md)
- [Auto-Generated API Reference](../../docs/api/README.md)
