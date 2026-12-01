# `op-mfg`

Pure-Rust O&P additive (desktop FFF) and subtractive (4-axis rotary CNC) manufacturing gatekeeper, slicer archive exporter, and fabrication dossier generator.

## Architectural Points

- **FFF DFM Gatekeeper (`dfm.rs`)**: `validate_fff_part` verifies watertight 2-manifoldness, single connected component, non-bed overhang fraction (`<= 50°`), minimum wall/strut thickness (`>= 2.0 * nozzle_mm`), 3D voxel flood-fill open-drainage cavity connectivity, and ISO 10328 distal wall/pyramid-mount ligament thickness (`>= 3.5 mm` for `PartRole::RigidSocket`).
- **Dual-Schema `.3mf` Exporter (`export_3mf.rs`)**: Pure-Rust ZIP `.3mf` generator supporting `OrcaSlicer` and `PrusaSlicer`, including modular dual-part bundles (`patient_liner_tpu.3mf` for `TPU 85A/95A` + `patient_socket_rigid.3mf` for `PETG`/`PA-CF`).
- **Pre-Print Safety Linter & Dossiers (`linter.rs`)**: `lint_device` audits wall thickness, trimline notch radius, and load-to-print-Z angle, and `export_fabrication_dossier_bundle` emits pure-Rust PDF-1.4, Markdown, and JSON compliance dossiers.
- **4-Axis Carver CAM (`carver_cam.rs`)**: Generates GRBL/LinuxCNC 4-axis rotary (`X`, `Z`, `A`) foam-carver G-code and verifies ball-nose stock removal (`RMS <= 0.5 mm`, zero mandrel collisions).
- **WASM-Clean by Default**: `rayon` acceleration is gated behind `#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]`.

## Build & Test

```bash
cargo test -p op-mfg
cargo check -p op-mfg --target wasm32-unknown-unknown --no-default-features
```

## Documentation

- [Manufacturing & DFM Guide](../../docs/manufacturing_and_dfm_guide.md)
- [Auto-Generated API Reference](../../docs/api/README.md)
