# `op-macro-fea`

Macroscopic 3D prosthetic liner finite-element analysis and field-driven multi-topology lattice optimizer.

## Architectural Points

- **Radial-Extruded Liner Mesher (`extruded_mesh.rs`)**: Extrudes a rectified `TriMesh` radially outward into a conforming multi-layer `Tet4` solid liner mesh compatible with `op-fem-core`.
- **Winkler Soft-Tissue Foundation (`winkler_limb.rs`)**: Models residual-limb soft tissue vs. rigid bony prominences (tibial crest, fibular head, patellar tendon) using spatially varying normal/tangential Winkler foundation springs with unilateral unloading.
- **Unilateral Socket Contact (`contact.rs`)**: Enforces unilateral penalty / Augmented-Lagrangian contact between the deformable Neo-Hookean liner and a smooth `socket_inner_sdf`.
- **Clinical Load Cases (`load_cases.rs`)**: Solves `StanceHeelStrike` (axial + sagittal moment), `VolumeLossMinus5Pct`, and `VolumeGainPlus5Pct` in `< 15 s` (native release), emitting smooth `IntervalField` contact pressure `P(x)` and diurnal volume-sensitivity `V(x)` fields.
- **Field-Driven Optimizer (`optimizer.rs`)**: Maps `P(x)` and `V(x)` onto `op-lattice` topology weights (`Gyroid` for bony relief, `OffsetDiamond` for load transfer, `ReEntrantAuxetic` for volume-swing zones) and graded densities inverted via `op-rve`, achieving `>= 20%` peak bony-prominence pressure reduction vs. a uniform liner.

## Build & Test

```bash
cargo test -p op-macro-fea --release
```

## Documentation

- [Biomechanical FEA & RVE Guide](../../docs/biomechanical_fea_and_rve_guide.md)
