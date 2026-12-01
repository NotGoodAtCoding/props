# `op-rve`

Periodic voxel Representative Volume Element (RVE) homogenization engine and pre-baked orthotropic TPU lookup table for O&P lattice unit cells.

## Architectural Points

- **Pre-Baked WASM-Clean Lookup (`table.rs`, `assets/rve_tpu_table.ron`)**: Under `--no-default-features`, embeds `rve_tpu_table.ron` via `include_bytes!` and caches it in a `OnceLock` so `(RveTopology, rel_density, TpuFilament)` queries and stiffness inversions execute in `< 1 µs` on both native and `wasm32-unknown-unknown` without `faer` or `op-fem-core`.
- **Periodic Voxel Q1 Mesher (`voxel_rve.rs`, `native`)**: Generates conforming `Hex8` periodic voxel meshes directly from `op-lattice` unit-cell SDFs (`Gyroid`, `OffsetDiamond`, `ReEntrantAuxetic`) with verified periodic node pairings.
- **6-Mode Orthotropic PBC Homogenization (`pbc.rs`, `native`)**: Enforces periodic boundary conditions via master-slave DOF condensation across the 6 canonical Voigt strain modes using a single sparse Cholesky factorization to extract `E_axial`, `E_radial`, and `nu_axial_radial`.
- **Buckling-Onset Detection & Sweep (`buckling.rs`, `sweep.rs`, `native`)**: Runs incremental nonlinear Neo-Hookean PBC compression with `LDL^T` negative-pivot tracking to detect compressive buckling onset strain and regenerate the embedded `.ron` lookup table.

## Build & Test

```bash
cargo run -p op-rve --no-default-features --example tpu_rve_lookup
cargo test -p op-rve --release
cargo check -p op-rve --no-default-features --target wasm32-unknown-unknown
```

## Documentation

- [Getting Started with Rust Crates](../../docs/getting_started_rust.md)
- [Biomechanical FEA & RVE Guide](../../docs/biomechanical_fea_and_rve_guide.md)
- [Auto-Generated API Reference](../../docs/api/README.md)
