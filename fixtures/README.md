# Test & Benchmark Fixtures

This directory holds deterministic, anonymized or procedurally generated O&P test fixtures used across workspace unit tests, integration tests, and regression benchmarks.

## Contents & Planned Assets

- `synthetic_tt_limb.stl` — Deterministic synthetic transtibial (TT) residual limb surface mesh with canonical anatomical landmarks (tibial crest, fibular head, patellar tendon bar, calf belly) for end-to-end Scan QA, rectification, lattice meshing, DFM, and macro-FEA benchmarks.
- Reference `.oprecipe.json` files — Canonical non-destructive rectification recipes used to verify round-trip reversibility (`< 1e-5 mm`) and regression stability.

## Conventions

1. **Coordinate Frame & Units:** Right-handed Z-up (`+Z` proximal), strictly in millimeters (`mm`).
2. **Determinism:** Every procedurally generated fixture must be reproducible from an explicit fixed `u64` seed in `op-rectify::synthetic` (or its originating generator).
3. **Privacy / Zero PHI:** Never commit real patient scans containing Protected Health Information (PHI), personal identifiers, or un-anonymized clinical metadata.
