[Home (README)](../README.md) | [Getting Started](./getting_started.md) | [Lattice & Meshing](./lattice_and_meshing_guide.md) | [Biomechanical FEA & RVE](./biomechanical_fea_and_rve_guide.md) | **Manufacturing & DFM (`op-mfg`)** | [Workstation & WASM](./workstation_and_wasm_guide.md)

---

# Manufacturing, DFM Gatekeeper & CAM Guide (`op-mfg`)

> **Who this page is for:** O&P technicians, manufacturing engineers, and integrators running automated FFF printability checks, slicer `.3mf` packaging, compliance dossiers, and 4-axis CNC carver toolpaths.

---

## 1. Desktop FFF DFM Gatekeeper (`dfm.rs`)

Before exporting a liner or rigid socket for desktop FFF printing, `validate_fff_part` runs six deterministic checks and returns a typed `Result<DfmReport, OpError>` (failing loudly with `OpError::DfmViolation` or `OpError::DrainageViolation` when any gate fails):

1. **Watertight 2-Manifoldness**: Zero boundary edges, zero non-manifold edges, consistent winding, positive signed volume.
2. **Single Connected Solid Component**: Rejects floating islands or disconnected lattice struts.
3. **Self-Supporting Overhangs**: Measures non-bed triangle area exceeding `max_overhang_deg` (default `50.0°` from `+Z`).
4. **Minimum Strut / Wall Thickness**: Verifies wall/strut thickness `>= 2.0 * nozzle_mm` (`0.8 mm` for a `0.4 mm` nozzle) within `max_thin_area_fraction`.
5. **Open-Drainage Connectivity**: Performs a 3D exterior flood-fill at `drainage_voxel_mm` pitch to guarantee zero blind trapped internal cavities in washable liners or walls.
6. **ISO 10328 Distal Mount Safeguard (`PartRole::RigidSocket`)**: Enforces `min_distal_wall_mm >= 3.5 mm` in the distal pyramid-mount zone.

```rust
use op_mfg::{validate_fff_part, FffDfmConfig};

let liner_cfg = FffDfmConfig::for_tpu_liner(0.4);
let liner_report = validate_fff_part(&liner_mesh, &liner_cfg)?;

let socket_cfg = FffDfmConfig::for_rigid_socket(0.4);
let socket_report = validate_fff_part(&socket_mesh, &socket_cfg)?;
```

---

## 2. Dual-Part & Modifier `.3mf` Slicer Export (`export_3mf.rs`)

`op-mfg` writes pure-Rust ZIP `.3mf` archives tailored for **`OrcaSlicer`** (`SlicerTarget::OrcaSlicer`) and **`PrusaSlicer`** (`SlicerTarget::PrusaSlicer`):

- **Modular Dual-Part Bundle (`export_dual_part_3mf`)**: Emits `DualPart3mfBundle` containing:
  - `patient_liner_tpu.3mf` (`LinerMaterialProfile::Tpu85A` or `Tpu95A`, `support_enabled: false`, `SeamPosition::Aligned`), and
  - `patient_socket_rigid.3mf` (`SocketMaterialProfile::Petg` or `PaCf`, 5 perimeters, `SeamPosition::Back`, `0.6 mm` hardened nozzle recommendation for `PA-CF`).
- **Stage 1 Shell + Modifier Export (`export_3mf_bytes`)**: Embeds 100%-infill distal/neck modifier meshes directly into slicer configuration metadata.

---

## 3. Pre-Print Safety Linter & Fabrication Dossiers (`linter.rs`)

- **`lint_device`**: Checks shell manifoldness, minimum wall thickness (`estimate_min_wall_thickness_mm`), trimline notch radius, and load-axis to print-Z tilt angle, producing a `LintReport`.
- **`export_fabrication_dossier_bundle`**: Generates three synchronized traceability artifacts entirely in pure Rust (zero external PDF libraries):
  - `device_dossier.json` (machine-readable audit record)
  - `device_dossier.md` (human-readable markdown report)
  - `device_dossier.pdf` (valid PDF-1.4 document summarizing scan QA, recipe hash, parameters, and safety checks)

---

## 4. 4-Axis Rotary CNC Foam-Carver CAM (`carver_cam.rs`)

For central fabrication facilities carving positive EVA/polyurethane foam molds instead of direct 3D printing:

- **`try_generate_4axis_gcode_and_simulate`**: Generates GRBL/LinuxCNC-compatible `X / Z / A` helical rotary toolpaths from `carver_positive.stl` and runs a ball-nose stock-removal verification simulation (`CarverCamResult`), reporting `rms_error_mm`, `max_gouge_mm`, `max_excess_mm`, and `mandrel_collisions`.

---

**Next:** [Workstation & WASM Guide](./workstation_and_wasm_guide.md) · [Auto-Generated API Reference](./api/README.md)
