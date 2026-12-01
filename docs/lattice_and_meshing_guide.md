[Home (README)](../README.md) | [Getting Started](./getting_started.md) | **Lattice & Meshing (`op-lattice`)** | [Biomechanical FEA & RVE](./biomechanical_fea_and_rve_guide.md) | [Manufacturing & DFM](./manufacturing_and_dfm_guide.md) | [Workstation & WASM](./workstation_and_wasm_guide.md)

---

# Implicit Lattice & Dual-Target Meshing Guide (`op-lattice`)

> **Who this page is for:** CAD/geometry engineers integrating `op-lattice` for FFF-printable compliant TPU liners, ventilated rigid sockets, and frame-budgeted WASM preview meshing.

---

## 1. Architecture Overview

`op-lattice` synthesizes watertight, self-supporting modular liners and rigid outer sockets directly from implicit `fidget` expression trees coupled with `op-rectify` signed distance fields (`CoupledSdfs`).

- **Coordinate System & Units:** Strictly millimeters (`mm`), right-handed Z-up (`+Z` proximal/print-bed build axis). Negative SDF values represent solid struts/walls; positive values represent open void space.
- **Dual-Target Execution:**
  - `native` feature (default): Enables `fidget::jit` and `rayon` parallelism for full-resolution `0.4–0.5 mm` FFF meshing (`< 30 s` budget on synthetic TT limbs).
  - `--no-default-features` (`wasm32-unknown-unknown`): Uses `fidget::vm` single-threaded without `SharedArrayBuffer` or COOP/COEP headers.

---

## 2. FFF-Printable Unit Cells (`unit_cells.rs`)

Three topologies are exposed via `TopologyKind` and validated by `UnitCellSpec`:

| Topology | Geometry Role | FFF Overhang / Printability Design |
| :--- | :--- | :--- |
| `TopologyKind::Gyroid` | Sheet-network TPMS | Bony-prominence cushioning & open interconnected drainage channels |
| `TopologyKind::OffsetDiamond` | Skeletal beam lattice | High stiffness-to-weight load-transfer zones (patellar tendon, popliteal) |
| `TopologyKind::ReEntrantAuxetic` | FFF-tuned 3D auxetic | `AUXETIC_Z_RATIO = 2.4` keeps strut overhangs `<= 45°` for support-free TPU printing |

`UnitCellSpec::with_nozzle` enforces `min_strut_thickness_mm >= max(1.2, 2.0 * nozzle_mm)` and `relative_density` in `0.15..=0.60`. Use `analyze_unit_cell_overhang` to inspect unit-cell slope distribution before meshing.

---

## 3. Coupling Rectified SDFs & Multi-Topology Blending (`bridge.rs`, `blend.rs`, `heuristic_field.rs`)

1. **Shell Envelope (`bridge.rs`)**: Wrap `op_rectify::CoupledSdfs` (`liner_inner_sdf`, `liner_outer_sdf`, `socket_inner_sdf`, `socket_outer_sdf`) into `ShellRegion` / `AxialZSlab` and combine them with `IntervalUnion`, `IntervalIntersection`, `IntervalDifference`, or `IntervalSmoothUnion` / `IntervalSmoothIntersection`.
2. **Continuous Multi-Topology Blending (`blend.rs`)**: `BlendedLatticeField` interpolates `Gyroid`, `OffsetDiamond`, and `ReEntrantAuxetic` using a `TopologyWeightField` (`ConstantWeights`, `NormalizedWeightField`, `SoftmaxWeightField`, or `op-macro-fea` optimized weights) and spatially graded `rho(x)` inverted through `TabulatedStiffnessLookup` (`op_rve::RveTpuTable`).
3. **Clinical Heuristic Mode (`heuristic_field.rs`)**: When full FEA has not been run (e.g., instant browser preview), `ClinicalHeuristicField` constructs `CompactWendlandC2` RBF fields from `ClinicalLandmarks` (`tibial_crest`, `fibular_head`, `patellar_tendon_bar`, `calf_belly`, `popliteal`, `distal_end`, `patella`).

---

## 4. Hygiene Skins, Mating Features & Rigid Sockets (`hygiene_skin.rs`, `mating.rs`, `socket.rs`)

- **Hygiene Skins (`HygieneSkinLiner`, `HygieneSkinConfig`)**:
  - `HygieneSkinMode::OpenChannel`: Exposed radial channels for direct washability.
  - `HygieneSkinMode::MembraneWithDrainage`: Smooth inner/outer TPU comfort membranes perforated by explicit distal `DrainagePort` openings so trapped moisture/washing fluid drains freely (verified via `verify_open_drainage`).
- **Liner/Socket Mechanical Interface (`MatedLinerField`, `op_core::LinerSocketInterface`)**: Adds distal anti-rotation keyways (`DistalKeywayField`) and a proximal circumferential retention brim (`RetentionBrimField`), and verifies radial clearance `>= 0.25 mm` via `verify_liner_socket_clearance`.
- **Rigid Outer Socket (`RigidSocketField`, `RigidSocketConfig`)**: Synthesizes the outer `PETG`/`PA-CF` shell with gyroid-aligned breathable vents (`generate_gyroid_aligned_vents`, `VentilationConfig`) and an integrated distal pyramid mount (`PyramidMountSpec`) respecting ISO 10328 distal wall thickness.

---

## 5. Dual-Target Octree Mesher (`mesher.rs`)

`mesher.rs` uses a brick-aligned conservative interval-pruned octree paired with a 6-tetrahedron Kuhn Marching Tetrahedra decomposition:

- **Watertightness Guarantee**: Consistent edge-keyed vertex deduplication eliminates T-junction cracks and produces watertight 2-manifold `TriMesh` outputs with deterministic vertex/face ordering.
- **Native Parallel Extraction**:

```rust
use op_lattice::{mesh_field, MesherConfig};

let cfg = MesherConfig {
    voxel_size_mm: 0.5, // native release production FFF resolution
    ..MesherConfig::default()
};
let liner_mesh = mesh_field(&mated_liner_field, aabb_min, aabb_max, &cfg)?;
```

- **WASM Time-Sliced Extraction (`<= 8 ms/frame`)**: Drive `MesherJob` incrementally via `MesherJob::step_budget(max_cells, frame_budget_ms)` from the UI frame loop (`op-ui::jobs::TimeSlicedRunner`) without blocking the browser main thread.

---

**Next:** [Biomechanical FEA & RVE](./biomechanical_fea_and_rve_guide.md) · [Manufacturing & DFM](./manufacturing_and_dfm_guide.md)
