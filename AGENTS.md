# AGENTS.md — Pure-Rust O&P CAD/CAM & Biomechanical Suite Guardrails

This file defines mandatory engineering rules, compilation gates, and verification protocols for all human and automated agents working in this repository.

## 1. Workspace Layout & Crate Boundaries

```text
/
├── Cargo.toml             # Workspace root (members = ["crates/*"], resolver = "2")
├── AGENTS.md              # Execution guardrails (this file)
├── fixtures/              # Deterministic anonymized/synthetic STLs and reference recipes
├── scripts/               # Static WASM bundling and automation scripts
└── crates/
    ├── op-core/           # Units (mm, N, MPa), OpError, ScalarField, IntervalField, LinerSocketInterface, TriMesh
    ├── op-rectify/        # Stage 1 kernel + optional `sdf` feature (parry3d BVH & 1-Lipschitz SDFs)
    ├── op-lattice/        # fidget implicit unit cells, SDF interval bridge, modular liner, comfort brim & volume shims
    ├── op-mfg/            # Desktop FFF DFM gatekeeper, sparse 0.5 mm hygiene flood-fill, ISO 10328/10993, 3MF/STL, carver CAM
    ├── op-orthotics/      # Upper-limb open-lattice splints, synthetic forearm fixture, Gothic-arch trimlines & strap slots
    ├── op-fem-core/       # Lean FEM (F-bar P1 tet & Q1 SRI hex; linear elastic & Neo-Hookean) on faer + nalgebra
    ├── op-rve/            # Periodic voxel RVE homogenization & pre-baked orthotropic lookup table
    ├── op-macro-fea/      # Radial-extruded liner FEA, Winkler soft-tissue limb, rigid socket contact & optimizer
    ├── op-ui/             # Dual-target eframe/egui + wgpu 3D clinician wizard (native + wasm32-unknown-unknown)
    ├── op-cli/            # Headless CLI pipelines (qa, rectify, compare, build, hygiene, shims, splint)
    └── op-core-wasm/      # Preserved thin wasm-bindgen Stage 1 facade (`sdf` disabled; < 1.2 MB .wasm)
```

## 2. Units & Coordinate Conventions

- **Coordinate System:** Right-handed, Z-up (`+Z` proximal along the limb axis).
- **Physical Units:** Strictly millimeters (`mm`), Newtons (`N`), and Megapascals (`MPa` = `N/mm^2`). Never mix meters or inches in internal APIs.

## 3. Hard Engineering Guardrails

### 3.1 No Silent Fallbacks
- Return typed `Result<T, OpError>` from every geometry, SDF, meshing, DFM, I/O, and solver boundary.
- **Never** silently clamp invalid geometry, degenerate/inverted element Jacobians (`J <= 0`), non-manifold Booleans, trapped cavities, DFM violations, or swallow Newton-Raphson / linear solver divergence.
- Emit explicit, actionable `OpError` variants (e.g., `OpError::SolverDidNotConverge`, `OpError::InvertedElement`, DFM/drainage errors).

### 3.2 Deterministic Seeds
- Every mesher, sampler, synthetic generator, optimizer, test, and benchmark must accept an explicit deterministic `u64` seed.
- Do not rely on non-deterministic OS entropy (`rand::thread_rng()` / `OsRng`) or iteration over randomized `HashMap` ordering in geometry, FEM, or regression outputs.

### 3.3 Dual-Target Compilation Gates (Native + WASM)
Any change touching dual-target crates (`op-core`, `op-rectify`, `op-lattice`, `op-mfg`, `op-orthotics`, `op-ui`, `op-core-wasm`) must pass both native tests and `wasm32-unknown-unknown` compilation checks:
- `op-core`, `op-mfg`: Pure Rust, `wasm32-unknown-unknown`-clean by default; gate `rayon` behind native-only `#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]`.
- `op-rectify`: Gate `parry3d` behind the `sdf` feature (without `simd-nightly`); `op-core-wasm` must depend on `op-rectify` with `default-features = false`.
- `op-lattice`, `op-orthotics`: Gate `fidget::jit` and `rayon` behind `native`; `--no-default-features` must build cleanly on `wasm32-unknown-unknown` using `fidget::vm` single-threaded (no `SharedArrayBuffer` or COOP/COEP headers required).
- `op-rve`: Must compile under `--no-default-features --target wasm32-unknown-unknown` exposing the embedded pre-baked lookup table (`include_bytes!`).
- `op-ui`: Must compile for native desktop and `wasm32-unknown-unknown` (`wgpu` with WebGL2-compatible vertex/normal/scalar attribute buffers—no compute/storage buffers). All browser lattice meshing must run via a frame-budgeted time-sliced job runner (`<= 8 ms/frame`).

### 3.4 Zero Regression on Stage 1 WASM
- Never break public `OpCoreWasm` JS exports or JSON payload schemas (`load_sample`, `upload_stl`, `rectify`, `diff_recipe`, `build`, `get_artifact_bytes`).
- Keep `cargo test -p op-core-wasm` passing and `python3 scripts/build_wasm_bundle.py` working at all times.
- Keep `dist/op-core-wasm-pages/pkg/op_core_wasm_bg.wasm` strictly `< 1.2 MB`.

### 3.5 Unified Dependencies & Licensing
- Inherit package metadata (`version.workspace = true`, `edition.workspace = true`, `license.workspace = true`) and shared dependency versions (`serde`, `serde_json`, `nalgebra`, `parry3d`, `bytemuck`, `thiserror`, `wasm-bindgen`) from the root `Cargo.toml`.
- Standard workspace license is `MIT OR Apache-2.0`.
- Keep `Cargo.lock` free of duplicate math crate versions (`nalgebra`, `parry3d`).

## 4. Benchmark & Regression Budgets

Do not merge changes that regress these performance or size budgets:
- **Stage 1 WASM binary (`op-core-wasm`):** `< 1.2 MB` raw `.wasm`.
- **`op-ui` static WASM bundle:** `< 2.5 MB` gzipped (after `wasm-opt -Oz`).
- **Full synthetic liner meshing (`0.5 mm`, native release):** `< 30 s`.
- **Macro-FEA clinical load-case solve (8-core native release):** `< 15 s`.
- **Pre-baked RVE table lookup (`op-rve`):** `< 1 us` per query.
- **Rectification modifier round-trip error (`op-rectify`):** `< 1e-5 mm`.
- **FEM linear & Neo-Hookean patch tests (`op-fem-core`):** `< 0.1%` error vs. analytical solution (including near-incompressible `nu = 0.48`).
- **Field-driven liner optimizer (`op-macro-fea`):** `>= 20%` peak bony-prominence contact pressure reduction vs. uniform liner.

## 5. Task Verification Protocol

Before marking any task complete:
1. Run every command listed in the task's `verify_commands` and confirm all exit with status `0`.
2. Verify `cargo metadata --no-deps --format-version 1 > /dev/null` and `cargo test -p op-core-wasm` remain green.
3. Never commit build artifacts (`target/`, `dist/`).
