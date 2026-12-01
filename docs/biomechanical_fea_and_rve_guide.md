[Home (README)](../README.md) | [Getting Started](./getting_started.md) | [Lattice & Meshing](./lattice_and_meshing_guide.md) | **Biomechanical FEA & RVE** | [Manufacturing & DFM](./manufacturing_and_dfm_guide.md) | [Workstation & WASM](./workstation_and_wasm_guide.md)

---

# Biomechanical FEA & RVE Homogenization Guide (`op-fem-core`, `op-rve`, `op-macro-fea`)

> **Who this page is for:** Simulation engineers and researchers working on hyperelastic TPU unit-cell homogenization, residual-limb contact mechanics, and field-driven multi-topology liner optimization.

---

## 1. Multi-Scale Pipeline Architecture

```mermaid
flowchart LR
    FEM["op-fem-core\n(F-bar Tet4 / Q1 SRI Hex8,\nNeo-Hookean + faer LDL^T)"] --> RVE["op-rve\n(Periodic Voxel PBCs,\nBuckling + .ron Table)"]
    FEM --> MACRO["op-macro-fea\n(Winkler Limb + Socket Contact,\nStance & +/-5% Volume Swing)"]
    RVE -->|"< 1 us Lookup"| MACRO
    MACRO -->|"P(x), V(x) -> weights + rho(x)"| LAT["op-lattice\n(BlendedLatticeField)"]
```

All internal mechanics strictly use **millimeters (`mm`)**, **Newtons (`N`)**, and **Megapascals (`MPa` = `N/mm²`)** in a right-handed Z-up (`+Z` proximal) frame.

---

## 2. `op-fem-core`: Locking-Free Solid Mechanics Kernel

Standard linear `Tet4` and full-integration `Hex8` elements suffer severe volumetric locking for near-incompressible TPU elastomers (`nu = 0.45–0.48`). `op-fem-core` solves this using:

- **Element Formulations (`ElementFormulation::FBarSri`)**:
  - `F-bar` P1 tetrahedra (`Tet4`) with nodal dilatation averaging.
  - `Q1` selectively reduced integration (`Hex8` SRI) separating deviatoric (`2x2x2` Gauss) and volumetric (`1`-point centroid) terms.
  - Both pass linear and 20% finite-strain Neo-Hookean uniaxial/bending patch tests at `nu = 0.48` within `< 0.1%` analytical error.
- **Nonlinear Solver (`solve_neo_hookean`, `NewtonConfig`)**:
  - Incremental load-stepping damped Newton-Raphson with Armijo backtracking line search and adaptive step bisection.
  - `SparseLdlt` (`faer`) tracks minimum tangent pivots and detects structural instability (`has_negative_pivot`).
  - Inverted element Jacobians (`det(J) <= 0`) immediately return `OpError::InvertedElement`; divergence returns `OpError::SolverDidNotConverge`.

---

## 3. `op-rve`: Periodic Homogenization & Pre-Baked TPU Lookup

`op-rve` bridges unit-cell geometry and macroscopic continuum properties in two modes:

### Fast Lookup Mode (Native & WASM `--no-default-features`)
`assets/rve_tpu_table.ron` is embedded via `include_bytes!` and parsed once into a `OnceLock`. Queries across all `3` topologies (`Gyroid`, `OffsetDiamond`, `ReEntrantAuxetic`) and `2` filaments (`Tpu85A`: `E = 12 MPa, nu = 0.48`; `Tpu95A`: `E = 26 MPa, nu = 0.45`) execute in `< 1 µs`:

```rust
use op_rve::{query_tpu_rve, RveTopology, TpuFilament};

let props = query_tpu_rve(RveTopology::ReEntrantAuxetic, 0.32, TpuFilament::Tpu85A)?;
// props.e_axial, props.e_radial, props.nu_axial_radial (< 0 for auxetic!), props.buckling_onset_strain
```

### Offline Homogenization & Table Regeneration (`native` feature)
- **`voxel_rve.rs`**: Voxelizes any `op-lattice` unit cell SDF into a conforming periodic `Hex8` RVE mesh (`PeriodicVoxelMesh`).
- **`pbc.rs`**: `solve_pbc_linear` condenses master-slave periodic boundary DOFs across the 6 canonical Voigt strain modes using a single sparse Cholesky factorization to extract orthotropic compliance/stiffness.
- **`buckling.rs`**: `solve_pbc_buckling` runs incremental nonlinear Neo-Hookean compression until a negative `LDL^T` pivot signals compressive buckling onset.
- **`sweep.rs`**: `generate_and_write_ron_table` sweeps densities (`0.15..=0.60`) across all topology/filament pairs to regenerate `assets/rve_tpu_table.ron`.

---

## 4. `op-macro-fea`: Clinical Load Cases & Liner Optimizer

1. **Radial-Extruded Mesh (`extruded_mesh.rs`)**: `extrude_coupled_liner` extrudes the rectified residual-limb `TriMesh` outward into a multi-layer `Tet4` liner mesh with deterministic node/element ordering.
2. **Soft-Tissue Winkler Foundation (`winkler_limb.rs`)**: `WinklerFoundation` assigns high normal stiffness over bony prominences (`tibial_crest`, `fibular_head`, `patella`) and soft compliance over posterior muscle (`calf_belly`), with `WinklerSupportMode::CompressionOnly` to model tissue unloading during volume loss.
3. **Socket Contact & Load Cases (`contact.rs`, `load_cases.rs`)**: `solve_clinical_load_cases` evaluates:
   - `StanceHeelStrike`: Axial compressive load + sagittal AP bending moment -> contact pressure field `P(x)` (`MPa`).
   - `VolumeLossMinus5Pct` & `VolumeGainPlus5Pct`: ±5% diurnal radial volume swing -> radial volume-sensitivity field `V(x)` (`mm/MPa`).
4. **Field-Driven Optimizer (`optimizer.rs`)**: `optimize_liner_from_load_cases` / `run_field_driven_optimization` maps `P(x)` and `V(x)` into:
   - High-compliance low-density `Gyroid` over peak bony pressures,
   - High-stiffness `OffsetDiamond` over load-transfer zones, and
   - `ReEntrantAuxetic` over high diurnal volume-swing regions (`V(x)`),
   inverting target moduli via `RveTpuTable` (`op-rve`). On the synthetic transtibial benchmark (`op-core` `e2e_benchmarks`), this solves in `< 15 s` and achieves `>= 20%` peak bony-prominence contact pressure reduction vs. a uniform liner.

```rust
use op_macro_fea::{
    run_field_driven_optimization, ClinicalLoadCasesConfig, OptimizerConfig,
    RadialExtrusionConfig, WinklerConfig,
};

let plan = run_field_driven_optimization(
    &coarse_limb_mesh,
    &coupled_sdfs.socket_inner_sdf,
    &landmarks,
    &RadialExtrusionConfig::default(),
    &WinklerConfig::default(),
    &ClinicalLoadCasesConfig::default(),
    &OptimizerConfig::default(),
)?;
```

---

**Next:** [Manufacturing & DFM](./manufacturing_and_dfm_guide.md) · [Lattice & Meshing](./lattice_and_meshing_guide.md)
