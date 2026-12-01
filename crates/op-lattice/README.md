# `op-lattice`

Dual-target implicit FFF-printable lattice synthesis engine built on `fidget`, generating watertight modular TPU prosthetic liners and ventilated rigid outer sockets.

## Architectural Points

- **FFF-Printable Unit Cells (`unit_cells.rs`)**: Implements `Gyroid`, `OffsetDiamond`, and FFF-tuned `<= 45°` `ReEntrantAuxetic` implicit trees with density-to-offset calibration and overhang analysis.
- **SDF Interval Bridge (`bridge.rs`)**: Couples rectified `op-rectify` SDFs (`ShellRegion`, `AxialZSlab`) with `fidget` trees via conservative `IntervalField` CSG combinators (`IntervalUnion`, `IntervalIntersection`, `IntervalDifference`, smooth min/max).
- **Multi-Topology Blending & RVE Inversion (`blend.rs`, `heuristic_field.rs`)**: Smoothly blends all three topologies (`BlendedLatticeField`) using clinical RBF heuristics (`ClinicalHeuristicField`) or FEA-driven target stiffness inverted through `TabulatedStiffnessLookup` (`op-rve`).
- **Hygiene, Mating & Rigid Socket (`hygiene_skin.rs`, `mating.rs`, `socket.rs`)**: Supports open-channel or dual soft-skin liners with distal drainage verification (`verify_open_drainage`), distal anti-rotation keyways and proximal retention brims (`MatedLinerField`), and ventilated rigid sockets with pyramid mounts (`RigidSocketField`).
- **Dual-Target Octree Mesher (`mesher.rs`)**: Brick-aligned conservative interval-pruned 6-tetrahedron Kuhn Marching Tetrahedra guaranteed to emit watertight 2-manifold meshes with zero T-junctions. Runs parallel `fidget::jit` + `rayon` under `native`, and single-threaded resumable `MesherJob::step_budget` (`fidget::vm`) under `--no-default-features` on `wasm32-unknown-unknown`.

## Build & Test

```bash
cargo run -p op-lattice --release --example lattice_liner_demo
cargo test -p op-lattice
cargo check -p op-lattice --target wasm32-unknown-unknown --no-default-features
```

## Documentation

- [Getting Started with Rust Crates](../../docs/getting_started_rust.md)
- [Lattice & Meshing Guide](../../docs/lattice_and_meshing_guide.md)
