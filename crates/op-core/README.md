# `op-core`

Shared foundational contracts, physical unit newtypes, typed errors, continuous spatial fields, mechanical mating specs, and triangle-mesh geometry utilities for the pure-Rust O&P CAD/CAM and biomechanical simulation suite.

## Architectural Points

- **Units & Coordinate Frame (`units.rs`)**: Enforces right-handed Z-up (`+Z` proximal along the limb axis) and strict physical units (`Millimeters`, `Newtons`, `Megapascals` = `N/mm²`), plus `DeterministicRng` (SplitMix64) and `math3d` primitives.
- **No Silent Fallbacks (`error.rs`)**: Defines `OpError` and `OpResult<T>` used at every geometry, SDF, meshing, DFM, I/O, and solver boundary so invalid parameters, inverted elements, or solver divergence fail loudly.
- **Scalar & Conservative Interval Fields (`field.rs`)**: Defines `ScalarField` and `IntervalField` (with Lipschitz interval helpers, `LandmarkRbfField` using Gaussian or compact Wendland C2 kernels, and `WeightedSumField`) to enable sound octree pruning in `op-lattice`.
- **Liner/Socket Interface (`interface.rs`)**: Defines `LinerSocketInterface`, `KeywaySpec`, and `RetentionBrimSpec` coupling the compliant TPU liner to the rigid outer socket with validated FFF mating clearances (`>= 0.25 mm`).
- **Triangle Mesh Bridge (`mesh.rs`)**: Implements `TriMesh`, binary/ASCII STL I/O, watertight 2-manifold topology verification, Dijkstra geodesics, Z-slice taut-tape circumferences, and `nalgebra` point/array bridges.

## Build & Test

```bash
cargo run -p op-core --release --example end_to_end_pipeline
cargo test -p op-core
cargo check -p op-core --target wasm32-unknown-unknown --no-default-features
```

## Documentation

Foundational contract crate—see [Getting Started with Rust Crates](../../docs/getting_started_rust.md), [rustdoc](src/lib.rs), and the [Auto-Generated API Reference](../../docs/api/README.md) for schema definitions (no separate standalone guide required).
