# `op-fem-core`

Lean pure-Rust solid-mechanics finite-element library built on `faer` and `nalgebra`, providing locking-free linear elasticity and finite-strain Neo-Hookean hyperelasticity for soft elastomers (`TPU` up to `nu = 0.48`).

## Architectural Points

- **Anti-Locking Element Formulations (`elements.rs`, `mesh.rs`)**: Supports `F-bar P1` tetrahedra (`Tet4`) and `Q1` selectively reduced integration (`Hex8` SRI) alongside standard full integration, eliminating volumetric locking on near-incompressible elastomers (`nu = 0.48`) within `< 0.1%` patch-test accuracy.
- **Sparse Direct Solvers (`solver.rs`)**: Implements Dirichlet boundary condition condensation and `faer` sparse Cholesky / `LDL^T` (`SparseLdlt`) factorization with inertia and minimum-pivot inspection.
- **Linear & Hyperelastic Models (`linear_elastic.rs`, `neo_hookean.rs`)**: Provides small-strain isotropic linear elasticity and compressible Neo-Hookean finite-strain hyperelasticity with exact consistent tangent stiffness matrices.
- **Damped Newton-Raphson (`newton.rs`)**: Incremental load-stepping solver with Armijo backtracking line search, adaptive load-step bisection, and optional abort on negative `LDL^T` pivots. Inverted element Jacobians (`det(J) <= 0`) immediately emit `OpError::InvertedElement`.

## Build & Test

```bash
cargo test -p op-fem-core --release
```

## Documentation

- [Biomechanical FEA & RVE Guide](../../docs/biomechanical_fea_and_rve_guide.md)
