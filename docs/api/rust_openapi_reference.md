[Auto-Generated API Index](./README.md) | **Rust OpenAPI Reference (`utoipa`)**

---

# Rust OpenAPI Reference (Auto-Generated via `utoipa`)

> **Do not edit manually.** Regenerate with `python3 scripts/generate_api_docs.py`.

This document summarizes the OpenAPI 3.1 endpoints and component schemas emitted by `utoipa`
for the public-facing Rust crates (`op-core-wasm`, `op-ui`, `op-rve`, `op-mfg`, `op-rectify`, `op-core`).

## 1. `op-core-wasm` Stage 1 Kernel & Endpoints

- **Source OpenAPI JSON:** [`op_core_wasm.openapi.json`](./op_core_wasm.openapi.json)
- **OpenAPI Version:** `3.1.0` | **API Version:** `0.1.0`
- **Summary:** Auto-generated OpenAPI 3.1 schema for the OpCoreWasm JavaScript/WASM facade and shared Stage 1 clinical CAD/CAM contracts (units: mm, N, MPa; right-handed +Z proximal).

### Endpoints

| Method | Path | Summary / Description | Request / Params | Responses |
| :--- | :--- | :--- | :--- | :--- |
| `POST` | `/api/build` | Compile watertight shell, slicer `.3mf`, carver CAM, safety lint, and PDF dossier (`OpCoreWasm::build`). | `BuildRequest` (`application/json`) | `200`: `BuildResponse`<br>`400`: `ErrorResponse` |
| `POST` | `/api/diff` | Diff current recipe against intake baseline (`OpCoreWasm::diff_recipe`). | `DiffRequest` (`application/json`) | `200`: `DiffResponse`<br>`400`: `ErrorResponse` |
| `GET` | `/api/download/{session_id}/{filename}` | Fetch generated session artifact bytes (`OpCoreWasm::get_artifact_bytes`). | `session_id` (path), `filename` (path) | `200`: `any`<br>`404`: `ErrorResponse` |
| `GET` | `/api/health` | Service health check and kernel version (`OpCoreWasm::version`). | — | `200`: `HealthResponse` |
| `POST` | `/api/rectify` | Evaluate `.oprecipe.json` non-destructively against M_0 (`OpCoreWasm::rectify`). | `RectifyRequest` (`application/json`) | `200`: `RectifyResponse`<br>`400`: `ErrorResponse` |
| `GET` | `/api/sample` | Load procedural TT, TF, or AFO sample scan (`OpCoreWasm::load_sample`). | `device` (query) | `200`: `SessionInitResponse`<br>`400`: `ErrorResponse` |
| `POST` | `/api/upload` | Upload STL scan and run chairside Scan QA (`OpCoreWasm::upload_stl`). | `UploadStlRequest` (`application/json`) | `200`: `SessionInitResponse`<br>`400`: `ErrorResponse` |

### Component Schemas

#### `BuildRequest`

Request payload for `POST /api/build` and `OpCoreWasm::build`.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `recipe` | `OpRecipe` | Yes | — |
| `session_id` | `string` | No | — |
| `target` | `string \| null` | No | Target slicer schema (`"orcaslicer"` or `"prusaslicer"`). |

#### `BuildResponse`

Response payload for `POST /api/build` and `OpCoreWasm::build`.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `downloads` | `map<string, string>` | Yes | — |
| `hardware_metrics` | `object` | Yes | — |
| `lint` | `LintReport` | Yes | — |
| `rectified` | `MeshPayload` | Yes | — |
| `shell` | `MeshPayload` | Yes | — |

#### `CarverCamResult`

Generated 4-axis rotary G-code and ball-nose stock-removal verification metrics.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `ball_radius_mm` | `number (double)` | Yes | — |
| `gcode` | `string` | Yes | — |
| `line_count` | `integer` | Yes | — |
| `mandrel_collisions` | `integer` | Yes | — |
| `max_excess_mm` | `number (double)` | Yes | — |
| `max_gouge_mm` | `number (double)` | Yes | — |
| `rms_error_mm` | `number (double)` | Yes | — |
| `stock_radius_mm` | `number (double)` | Yes | — |
| `warnings` | `array<string>` | Yes | — |

#### `DiffRequest`

Request payload for `POST /api/diff` and `OpCoreWasm::diff_recipe`.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `recipe` | `OpRecipe` | Yes | — |
| `session_id` | `string` | No | — |

#### `DiffResponse`

Response payload for `POST /api/diff` and `OpCoreWasm::diff_recipe`.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `diff` | `object` | Yes | — |

#### `EdgeTopology`

Edge topology summary for manifoldness and watertightness verification.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `boundary_edges` | `integer` | Yes | — |
| `degenerate_faces` | `integer` | Yes | — |
| `non_manifold_edges` | `integer` | Yes | — |
| `winding_mismatches` | `integer` | Yes | — |

#### `ErrorResponse`

Structured error response emitted on invalid parameters, geometry, or recipes.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `error` | `string` | Yes | — |

#### `HealthResponse`

Service health check payload (`GET /api/health`, `OpCoreWasm::version`).

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `status` | `string` | Yes | — |
| `version` | `string` | Yes | — |

#### `LintReport`

Pre-print structural and geometric safety check results.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `failures` | `array<string>` | Yes | — |
| `is_watertight_manifold` | `boolean` | Yes | — |
| `load_to_print_z_angle_deg` | `number (double)` | Yes | — |
| `min_estimated_wall_mm` | `number (double)` | Yes | — |
| `passed` | `boolean` | Yes | — |
| `trimline_min_radius_mm` | `number (double)` | Yes | — |
| `warnings` | `array<string>` | Yes | — |

#### `MeshBoundsPayload`

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `max` | `array<number (double)>` | Yes | — |
| `min` | `array<number (double)>` | Yes | — |

#### `MeshPayload`

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `bounds` | `MeshBoundsPayload` | Yes | — |
| `center` | `array<number (double)>` | Yes | — |
| `deltas` | `array \| null` | No | — |
| `face_count` | `integer` | Yes | — |
| `indices` | `array<integer>` | Yes | — |
| `normals` | `array<number (double)>` | Yes | — |
| `vertex_count` | `integer` | Yes | — |
| `vertices` | `array<number (double)>` | Yes | — |

#### `OpRecipe`

Portable, deterministic O&P modification recipe (`.oprecipe.json` v0.1).

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `alignment` | `object` | No | — |
| `device_type` | `string` | Yes | — |
| `kernel_version` | `string` | No | — |
| `landmarks` | `map<string, object>` | No | — |
| `liner_thickness_mm` | `number (double)` | No | — |
| `operations` | `array<object>` | No | — |
| `scale_factor` | `number (double)` | No | — |
| `scan_sha256` | `string` | No | — |
| `schema_version` | `string` | No | — |
| `shell` | `object` | No | — |
| `side` | `string` | No | — |
| `units` | `string` | No | — |

#### `RectifyRequest`

Request payload for `POST /api/rectify` and `OpCoreWasm::rectify`.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `recipe` | `OpRecipe` | Yes | — |
| `session_id` | `string` | No | — |

#### `RectifyResponse`

Response payload for `POST /api/rectify` and `OpCoreWasm::rectify`.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `rectified` | `MeshPayload` | Yes | — |

#### `RepairReport`

Summary of automated mesh cleanup and topological repairs.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `clipped_proximal_cuff` | `boolean` | Yes | — |
| `degenerate_faces_removed` | `integer` | Yes | — |
| `flipped_faces` | `integer` | Yes | — |
| `holes_filled` | `integer` | Yes | — |
| `warnings` | `array<string>` | Yes | — |
| `welded_vertices_removed` | `integer` | Yes | — |

#### `ScanQaReport`

Structured chairside scan quality assurance report and 20 mm girth slices.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `detected_scale_ratio` | `number \| null` | No | — |
| `double_wall_vertices` | `integer` | Yes | — |
| `errors` | `array<string>` | Yes | — |
| `floater_components_removed` | `integer` | Yes | — |
| `internal_tear_loops` | `integer` | Yes | — |
| `proximal_cuff_loops` | `integer` | Yes | — |
| `seam_step_score_mm` | `number (double)` | Yes | — |
| `slices` | `array<SliceSummary>` | Yes | — |
| `status` | `string` | Yes | — |
| `warnings` | `array<string>` | Yes | — |

#### `SessionInitResponse`

Session initialization payload returned by `OpCoreWasm::load_sample`, `OpCoreWasm::upload_stl`, `GET /api/sample`, and `POST /api/upload`.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `mesh` | `MeshPayload` | Yes | — |
| `qa` | `ScanQaReport` | Yes | — |
| `recipe` | `OpRecipe` | Yes | — |
| `session_id` | `string` | Yes | — |

#### `SliceSummary`

Cross-sectional Z-slice taut-tape measurement.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `depth_from_anchor_mm` | `number (double)` | Yes | — |
| `hull_area_mm2` | `number (double)` | Yes | — |
| `points` | `integer` | Yes | — |
| `taut_circumference_mm` | `number (double)` | Yes | — |
| `z_mm` | `number (double)` | Yes | — |

#### `TriMesh`

Lightweight indexed triangle mesh (`mm`, right-handed Z-up) with geometric, topological, and `nalgebra` helpers.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `faces` | `array<array<integer>>` | Yes | — |
| `vertices` | `array<Vec3>` | Yes | — |

#### `UploadStlRequest`

Request payload for `POST /api/upload` (in `OpCoreWasm::upload_stl`, raw STL bytes are passed directly).

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `stl_base64` | `string` | Yes | Base64-encoded binary or ASCII STL file bytes. |

#### `Vec3`

3D Cartesian point or vector in millimeters (`mm`, right-handed Z-up).

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `x` | `number (double)` | Yes | — |
| `y` | `number (double)` | Yes | — |
| `z` | `number (double)` | Yes | — |

## 2. `op-ui` Workstation, DFM & Manufacturing Schemas

- **Source OpenAPI JSON:** [`op_ui_schemas.openapi.json`](./op_ui_schemas.openapi.json)
- **OpenAPI Version:** `3.1.0` | **API Version:** `0.1.0`
- **Summary:** Auto-generated OpenAPI 3.1 component schemas for .opproj manifests, clinician wizard parameters, liner/socket interface specs, FFF DFM validation reports, and dual-part .3mf print profiles (units: mm, N, MPa; right-handed +Z proximal).

### Component Schemas

#### `AdvancedParams`

Solver and mesher tolerances tucked inside the collapsible "Advanced" drawer.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `auxetic_cell_mm` | `number (double)` | Yes | Re-Entrant Auxetic unit cell pitch (`mm`). |
| `diamond_cell_mm` | `number (double)` | Yes | Offset Diamond unit cell pitch (`mm`). |
| `frame_budget_ms` | `number (double)` | Yes | Maximum per-frame WASM meshing time budget (`<= 8.0 ms`). |
| `gyroid_cell_mm` | `number (double)` | Yes | Gyroid unit cell pitch (`mm`). |
| `native_voxel_mm` | `number (double)` | Yes | Native release FFF meshing resolution (`mm`). |
| `sdf_grid_pitch_mm` | `number (double)` | Yes | Pre-sampled trilinear `SdfGrid` pitch (`mm`). |
| `seed` | `integer (int64)` | Yes | Explicit deterministic seed for procedural cases and pipeline operations. |
| `wasm_cells_per_slice` | `integer` | Yes | Work units per `MesherJob::step_budget` slice in WASM time-sliced mode. |
| `wasm_preview_voxel_mm` | `number (double)` | Yes | Browser WASM preview meshing resolution (`mm`). |

#### `BrimTargetTopology`

Target compliant unit-cell family for the proximal comfort brim transition zone.

Enum values: `ReEntrantAuxetic`, `Gyroid`

#### `CarverCamResult`

Generated 4-axis rotary G-code and ball-nose stock-removal verification metrics.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `ball_radius_mm` | `number (double)` | Yes | — |
| `gcode` | `string` | Yes | — |
| `line_count` | `integer` | Yes | — |
| `mandrel_collisions` | `integer` | Yes | — |
| `max_excess_mm` | `number (double)` | Yes | — |
| `max_gouge_mm` | `number (double)` | Yes | — |
| `rms_error_mm` | `number (double)` | Yes | — |
| `stock_radius_mm` | `number (double)` | Yes | — |
| `warnings` | `array<string>` | Yes | — |

#### `ClinicalAnnotation`

Clinician-pinned 3D anatomical symptom annotation mapped onto the limb/liner surface.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `id` | `ClinicalId` | Yes | Unique deterministic annotation identifier. |
| `linked_export_version` | `string \| null` | No | Optional liner/socket export version tag associated with this pin. |
| `linked_modifier_id` | `null \| ClinicalId` | No | — |
| `notes` | `string` | No | Free-text clinical notes. |
| `position_mm` | `array<number (double)>` | Yes | 3D anatomical surface coordinate (`mm`, right-handed Z-up). |
| `radius_mm` | `number (double)` | Yes | Affected influence radius around `position_mm` (`mm`, strictly `> 0`). |
| `severity` | `integer (int32)` | Yes | Subjective/clinical severity score in `1..=5`. |
| `status` | `ResolutionStatus` | No | Follow-up symptom resolution tracking status. |
| `symptom` | `SymptomType` | Yes | Clinical symptom classification. |
| `timestamp` | `string` | Yes | ISO-8601 timestamp string recording when the symptom was logged. |

#### `ClinicalId`

Pure-Rust deterministic 128-bit clinical identifier serialized as an RFC 4122 UUID string. Generated deterministically from [`DeterministicRng`] without OS entropy or `uuid`/`getrandom` dependencies so tests, benchmarks, and `wasm32-unknown-unknown` builds remain reproducible.

Schema type: `string (uuid)`

#### `ClinicalParams`

Clinician-facing parameters exposed across Steps 2-4.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `advanced` | `AdvancedParams` | Yes | Collapsible advanced tolerances. |
| `bony_relief_softness` | `number (double)` | Yes | Relief softness over bony prominences (`0.0..=1.0`). |
| `comfort_brim` | `ComfortBrimSpec` | No | Multi-posture proximal comfort brim parameters (`transition_band_mm`, `flare_mm`, `target_topology`). |
| `comfort_brim_enabled` | `boolean` | No | Enables C^2 smoothstep5 proximal comfort brim & `<= 42 deg` flare on TT/TF liners. |
| `comfort_brim_sector` | `ComfortBrimSectorPreset` | No | High-flexion sector preset applied to [`Self::comfort_brim`]. |
| `device_kind` | `DeviceKind` | Yes | — |
| `include_rigid_socket` | `boolean` | Yes | Whether to synthesize the coupled rigid outer socket alongside the TPU liner. |
| `liner_material` | `LinerMaterialProfile` | Yes | TPU filament profile for the liner. |
| `liner_pigment_policy` | `PigmentPolicy` | No | Skin-contact filament pigment policy (`UndyedNatural` ISO 10993 vs `Pigmented`). |
| `liner_skin_mode` | `LinerSkinOption` | Yes | Open-cell washable channels vs. dual soft-skin membrane with distal drainage. |
| `liner_thickness_mm` | `number (double)` | Yes | Compliant liner radial wall thickness (`mm`). |
| `nozzle_mm` | `number (double)` | Yes | Desktop FFF extruder nozzle diameter (`mm`). |
| `slicer_target` | `SlicerTarget` | Yes | Target desktop slicer schema (`OrcaSlicer` or `PrusaSlicer`). |
| `socket_material` | `SocketMaterialProfile` | Yes | Structural filament profile for the rigid outer socket. |
| `socket_wall_mm` | `number (double)` | Yes | Structural rigid outer socket wall thickness (`mm`). |
| `splint` | `SplintParams` | No | Open-lattice upper-limb splint configuration (`op-orthotics`). |
| `volume_swing_accommodation` | `number (double)` | Yes | Posterior calf volume-swing accommodation (`0.0..=1.0`). |

#### `ComfortBrimSectorPreset`

High-flexion proximal sector preset for [`ComfortBrimSpec`].

Enum values: `AutoByDevice`, `PosteriorPopliteal`, `AnteriorMedialGroin`, `Both`, `None`

#### `ComfortBrimSpec`

Validated specification for a multi-posture proximal comfort brim (`I2-008` / `I2-009`).

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `flare_mm` | `number (double)` | No | Outward proximal edge flare radial excursion (`mm`, in `[1.5, 3.0]`). |
| `flexion_sectors` | `array<FlexionSectorTag>` | No | Tagged anatomical high-flexion sectors receiving boosted compliance/topology shift. |
| `min_density` | `number (double)` | No | Minimum relative lattice density at the proximal edge (`[0.15, 0.35]`). |
| `sector_boost` | `number (double)` | No | Extra compliance/topology shift boost in tagged high-flexion sectors (`[0.0, 1.0]`). |
| `target_topology` | `BrimTargetTopology` | No | Target compliant unit-cell topology in the comfort brim band. |
| `transition_band_mm` | `number (double)` | No | Axial transition band downward from the trimline (`mm`, in `[20.0, 30.0]`). |

#### `DensityOverrideTerm`

Localized radial relative-density override term (`IntervalField`-sound) driven by a clinical pin. Evaluates `density_delta * kernel(\|\|p - center_mm\|\|, radius_mm)` so negative `density_delta` softens the liner locally (e.g., `-0.15` over a `BonyPain` pin) while preserving conservative interval bounds for `fidget` and FEA density queries.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `annotation_id` | `null \| ClinicalId` | No | — |
| `center_mm` | `array<number (double)>` | Yes | Override center in millimeters (`mm`, right-handed Z-up). |
| `density_delta` | `number (double)` | Yes | Relative lattice density delta in `[-1.0, 1.0]` (e.g., `-0.15` for `-15%` local density). |
| `kernel` | `RbfKernel` | No | Monotonically non-increasing radial falloff kernel. |
| `radius_mm` | `number (double)` | Yes | Characteristic influence radius (`mm`, strictly `> 0`). |

#### `DeviceKind`

Supported prosthetic/orthotic device archetypes.

Enum values: `Transtibial`, `Transfemoral`, `Afo`, `UpperLimbSplint`

#### `DfmReport`

Complete quantitative DFM inspection report emitted when [`validate_fff_part`] succeeds.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `connected_components` | `integer` | Yes | — |
| `is_watertight_manifold` | `boolean` | Yes | — |
| `max_overhang_deg` | `number (double)` | Yes | — |
| `min_distal_wall_mm` | `number \| null` | No | — |
| `min_wall_thickness_mm` | `number (double)` | Yes | — |
| `overhang_area_fraction` | `number (double)` | Yes | — |
| `overhang_triangle_count` | `integer` | Yes | — |
| `overhang_triangle_fraction` | `number (double)` | Yes | — |
| `passed` | `boolean` | Yes | — |
| `role` | `PartRole` | Yes | — |
| `signed_volume_mm3` | `number (double)` | Yes | — |
| `surface_area_mm2` | `number (double)` | Yes | — |
| `thin_wall_area_fraction` | `number (double)` | Yes | — |
| `total_non_bed_triangles` | `integer` | Yes | — |
| `trapped_cavity_components` | `integer` | Yes | — |
| `trapped_void_voxels` | `integer` | Yes | — |
| `warnings` | `array<string>` | Yes | — |

#### `EdgeTopology`

Edge topology summary for manifoldness and watertightness verification.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `boundary_edges` | `integer` | Yes | — |
| `degenerate_faces` | `integer` | Yes | — |
| `non_manifold_edges` | `integer` | Yes | — |
| `winding_mismatches` | `integer` | Yes | — |

#### `FeaOptimizationSummary`

Summary of full 3D biomechanical FEA optimization (`op-macro-fea`) or bundled demo results.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `baseline_crest_pressure_mpa` | `number (double)` | Yes | — |
| `baseline_gain_fibular_pressure_mpa` | `number (double)` | Yes | — |
| `baseline_peak_pressure_mpa` | `number (double)` | Yes | — |
| `crest_pressure_reduction_pct` | `number (double)` | Yes | — |
| `element_count` | `integer` | Yes | — |
| `is_precomputed_demo` | `boolean` | Yes | — |
| `node_count` | `integer` | Yes | — |
| `optimized_crest_pressure_mpa` | `number (double)` | Yes | — |
| `optimized_gain_fibular_pressure_mpa` | `number (double)` | Yes | — |
| `optimized_peak_pressure_mpa` | `number (double)` | Yes | — |
| `peak_pressure_reduction_pct` | `number (double)` | Yes | — |
| `solve_time_secs` | `number (double)` | Yes | — |
| `source_label` | `string` | Yes | — |

#### `FffDfmConfig`

Configuration for [`validate_fff_part`].

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `bed_contact_tol_mm` | `number (double)` | Yes | Vertical tolerance above `z_min` (`mm`) for faces resting flat on the build plate. |
| `bed_parallel_normal_z` | `number (double)` | No | Minimum `\|normal.z\|` threshold classifying a face as bed-parallel (`(0.0, 1.0]`, default `0.5`). |
| `check_open_drainage` | `boolean` | Yes | Whether to run 3D void-connectivity open-drainage verification (`true` by default). |
| `distal_zone_height_mm` | `number (double)` | Yes | Axial height above `z_min` (`mm`) defining the distal socket mount zone. |
| `drainage_voxel_mm` | `number (double)` | Yes | Voxel pitch (`mm`) for open-drainage flood-fill (<= `min_wall_mm` prevents diagonal tunneling). |
| `layer_height_mm` | `number (double)` | No | FFF layer height (`mm`, default `0.2 mm`) used for Z-layered feather thickness checks. |
| `max_overhang_deg` | `number (double)` | Yes | Maximum self-supporting overhang angle from vertical `+Z` (`deg`, e.g. `50.0 deg`). |
| `max_overhang_fraction` | `number (double)` | Yes | Maximum allowed non-bed surface-area fraction exceeding `max_overhang_deg` (`[0.0, 1.0]`). |
| `max_thin_area_fraction` | `number (double)` | Yes | Maximum allowed surface-area fraction below `min_wall_mm` (`[0.0, 1.0]`). |
| `min_distal_wall_mm` | `number \| null` | No | Optional minimum solid distal wall / pyramid-mount ligament thickness (`mm`, ISO 10328). |
| `min_feather_edge_mm` | `number \| null` | No | Optional Z-layered perimeter feather minimum thickness (`>= 3 * layer_height_mm`) allowed on bed-parallel faces (`\|normal.z\| >= bed_parallel_normal_z`) for [`PartRole::VolumeShim`]. |
| `min_wall_mm` | `number (double)` | Yes | Minimum required wall/strut thickness (`mm`; must be `>= 2.0 * nozzle_mm`). |
| `nozzle_mm` | `number (double)` | Yes | Extruder nozzle diameter (`mm`, e.g. `0.4 mm`). |
| `role` | `PartRole` | Yes | Part role (`Liner`, `RigidSocket`, `VolumeShim`, or `Generic`). |

#### `FitHistoryEntry`

Versioned liner/socket export record linking exported revisions to clinical annotations.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `annotation_ids` | `array<ClinicalId>` | No | Annotations addressed or observed during this fit iteration. |
| `export_version` | `string` | Yes | Human-readable export version label (e.g., `"v1.0"`, `"liner-r2"`). |
| `id` | `ClinicalId` | Yes | Unique deterministic fit-history entry identifier. |
| `notes` | `string` | No | Summary clinical notes for this revision. |
| `recipe_hash` | `string \| null` | No | Optional deterministic recipe hash or revision digest for traceability. |
| `timestamp` | `string` | Yes | ISO-8601 timestamp string when the export/fit iteration was recorded. |

#### `FlexionSectorTag`

Anatomical high-flexion sector tag around the proximal trimline circumference.

Union variants:

- `'PosteriorPopliteal'`
- `'AnteriorMedialGroin'`
- `object`

#### `FlushabilityConfig`

Configuration for [`validate_sdf_flushability`].

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `bounds_max` | `array<number (double)>` | Yes | Maximum bounding box corner (`mm`). |
| `bounds_min` | `array<number (double)>` | Yes | Minimum bounding box corner (`mm`). |
| `liner_thickness_mm` | `number (double)` | Yes | Target liner shell thickness (`mm`, e.g. `6.0 mm`). Voxels with `0 <= limb_sdf(p) <= liner_thickness_mm` belong to the shell envelope. |
| `max_isolated_speck_voxels` | `integer` | Yes | Maximum isolated blind void component size ignored as sub-voxel surface staircase noise (default `2`; cavities strictly larger than this fail with [`OpError::TrappedVoidDetected`]). |
| `min_flushable_void_fraction` | `number (double)` | Yes | Minimum fraction (`[0.0, 1.0]`) of interior shell void reachable via channels of diameter `>= min_hydraulic_pore_mm` (default `0.85`). |
| `min_hydraulic_pore_mm` | `number (double)` | Yes | Minimum required effective hydraulic pore diameter (`mm`, default `2.0 mm`). |
| `voxel_size_mm` | `number (double)` | Yes | Voxel sampling pitch (`mm`; default `0.5 mm` native, `1.2-1.5 mm` coarse WASM). |

#### `FlushabilityReport`

Quantitative flushability & hydraulic pore report returned by [`validate_sdf_flushability`].

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `active_bricks` | `integer` | Yes | Number of mixed `8x8x8` bit-packed bricks evaluated voxel-by-voxel. |
| `drained_void_voxels` | `integer` | Yes | Interior shell void voxels reachable from the exterior (6-connected). |
| `elapsed_ms` | `number (double)` | Yes | Wall-clock validation elapsed time (`ms`, `0.0` on `wasm32`). |
| `flushable_void_fraction` | `number (double)` | Yes | Fraction (`[0.0, 1.0]`) of interior shell void voxels reachable via `>= min_hydraulic_pore_mm` pathways. |
| `interior_void_voxels` | `integer` | Yes | Total void voxels inside the shell envelope (`0 <= limb_sdf <= liner_thickness_mm`). |
| `min_channel_diameter_mm` | `number (double)` | Yes | Minimum measured effective hydraulic pore/channel diameter (`mm`). |
| `total_bricks` | `integer` | Yes | Total `8x8x8` bricks spanning the padded grid. |
| `trapped_components` | `integer` | Yes | Number of disconnected blind trapped cavity components. |
| `trapped_void_voxels` | `integer` | Yes | Trapped blind-pocket void voxels exceeding `max_isolated_speck_voxels`. |
| `voxel_size_mm` | `number (double)` | Yes | Sampling voxel pitch (`mm`). |

#### `GeneratedShimKitSummary`

Summary of a synthesized `1mm / 2mm / 3mm` snap-in volume shim kit and single-plate `.3mf` export.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `center_mm` | `Vec3` | Yes | — |
| `dfm_passed` | `boolean` | Yes | — |
| `dfm_reports` | `array<DfmReport>` | Yes | — |
| `embossed_labels` | `array<string>` | Yes | — |
| `packed_part_names` | `array<string>` | Yes | — |
| `region_label` | `string` | Yes | — |
| `subtended_arc_deg` | `number (double)` | Yes | — |
| `surface_area_mm2` | `number (double)` | Yes | — |

#### `KeywaySpec`

Distal anti-rotation keyway geometry (male liner lug / female socket slot with clearance).

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `azimuth_deg` | `number (double)` | Yes | Angular orientation of the primary keyway around `+Z` (`deg`, 0 = `+X` lateral/medial per limb frame). |
| `count` | `integer (int32)` | Yes | Number of evenly spaced keyway lobes around the distal circumference (`1` or `2` typical). |
| `depth_mm` | `number (double)` | Yes | Radial engagement depth of the keyway (`mm`). |
| `length_mm` | `number (double)` | Yes | Axial length along `+Z` from the distal apex (`mm`). |
| `radial_clearance_mm` | `number (double)` | Yes | Positive radial/lateral mating clearance between male liner lug and female socket slot (`mm`). |
| `width_mm` | `number (double)` | Yes | Circumferential width of the male keyway lug (`mm`). |

#### `LinerMaterialProfile`

Compliant liner TPU filament profile tag.

Enum values: `Tpu85A`, `Tpu95A`

#### `LinerSkinOption`

Clinician choice between open outer channels and dual washable hygiene skins with distal drains.

Enum values: `WashableOpenCell`, `SoftSkin`

#### `LinerSocketInterface`

Shared coupling specification between the compliant TPU liner and rigid outer socket. Coordinate frame: right-handed Z-up (`+Z` proximal along limb axis), units strictly `mm`.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `keyway` | `KeywaySpec` | Yes | Distal anti-rotation keyway feature dimensions. |
| `nominal_radial_clearance_mm` | `number (double)` | Yes | Nominal radial air/sliding clearance between liner outer surface and socket inner wall (`0.3–0.5 mm`). |
| `retention_brim` | `RetentionBrimSpec` | Yes | Proximal retention brim lip feature dimensions. |

#### `LintReport`

Pre-print structural and geometric safety check results.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `failures` | `array<string>` | Yes | — |
| `is_watertight_manifold` | `boolean` | Yes | — |
| `load_to_print_z_angle_deg` | `number (double)` | Yes | — |
| `min_estimated_wall_mm` | `number (double)` | Yes | — |
| `passed` | `boolean` | Yes | — |
| `trimline_min_radius_mm` | `number (double)` | Yes | — |
| `warnings` | `array<string>` | Yes | — |

#### `Megapascals`

Physical stress or elastic modulus in Megapascals (`MPa` = `N/mm^2`).

Schema type: `number (double)`

#### `Millimeters`

Physical length in millimeters (`mm`).

Schema type: `number (double)`

#### `Newtons`

Physical force in Newtons (`N`).

Schema type: `number (double)`

#### `OpRecipe`

Portable, deterministic O&P modification recipe (`.oprecipe.json` v0.1).

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `alignment` | `object` | No | — |
| `device_type` | `string` | Yes | — |
| `kernel_version` | `string` | No | — |
| `landmarks` | `map<string, object>` | No | — |
| `liner_thickness_mm` | `number (double)` | No | — |
| `operations` | `array<object>` | No | — |
| `scale_factor` | `number (double)` | No | — |
| `scan_sha256` | `string` | No | — |
| `schema_version` | `string` | No | — |
| `shell` | `object` | No | — |
| `side` | `string` | No | — |
| `units` | `string` | No | — |

#### `PartRole`

Target O&P part role determining DFM rule thresholds.

Enum values: `Liner`, `RigidSocket`, `VolumeShim`, `Generic`

#### `PendingShimRegion`

Candidate compensating snap-in volume-shim region queued by longitudinal atrophy diffing (`Delta d < -1.5 mm`) or slippage pins for Step 3/4 shim-kit generation.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `center_mm` | `Vec3` | Yes | Geometric centroid of the patch vertices (`mm`). |
| `label` | `string` | Yes | — |
| `mean_dev_mm` | `number (double)` | Yes | Mean signed surface deviation across the patch (`mm`). |
| `min_dev_mm` | `number (double)` | Yes | Most negative signed surface deviation inside the patch (`mm`). |
| `radius_mm` | `number (double)` | Yes | Bounding radius from `center_mm` across patch vertices (`mm`). |
| `threshold_mm` | `number (double)` | Yes | Signed deviation threshold (`mm`, e.g. `-1.5`) used to extract this patch. |
| `vertex_indices` | `array<integer>` | Yes | Baseline mesh vertex indices belonging to this connected compensating patch. |
| `z_bounds_mm` | `array<number (double)>` | Yes | Axial Z span `[z_min, z_max]` (`mm`). |

#### `PigmentPolicy`

Filament pigment / colorant policy for skin-contact O&P devices.

Enum values: `UndyedNatural`, `Pigmented`

#### `PrintProfileMetadata`

Slicer print profile metadata embedded into exported `.3mf` archives.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `biocompatibility_standard` | `string \| null` | No | Optional biocompatibility standard identifier (e.g. `"ISO 10993-5 / ISO 10993-10"`). |
| `infill_pct` | `integer (int32)` | Yes | Sparse infill percentage (`0..=100`). |
| `layer_height_mm` | `number (double)` | Yes | Recommended layer height (`mm`). |
| `material_tag` | `string` | Yes | Material profile tag (`"TPU 85A"`, `"TPU 95A"`, `"PETG"`, `"PA-CF"`). |
| `nozzle_mm` | `number (double)` | Yes | Recommended nozzle diameter (`mm`). |
| `part_name` | `string` | Yes | Logical object/part name inside the `.3mf` assembly. |
| `perimeters` | `integer (int32)` | Yes | Wall perimeters / loops count. |
| `pigment_policy` | `PigmentPolicy` | No | Filament pigment policy (`UndyedNatural` by default for skin-contact TPU). |
| `seam_position` | `SeamPosition` | Yes | Z-seam placement policy. |
| `support_enabled` | `boolean` | Yes | Whether slicer auto-supports are enabled (default `false` for self-supporting FFF). |

#### `ProjectManifest`

Portable JSON manifest persisted inside `.opproj/project.json` and WASM snapshots.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `annotations` | `array<ClinicalAnnotation>` | No | — |
| `fea_summary` | `null \| FeaOptimizationSummary` | No | — |
| `fit_history` | `array<FitHistoryEntry>` | No | — |
| `flushability_report` | `null \| FlushabilityReport` | No | — |
| `landmarks` | `map<string, Vec3>` | Yes | — |
| `params` | `ClinicalParams` | Yes | — |
| `pending_shim_regions` | `array<PendingShimRegion>` | No | — |
| `project_name` | `string` | Yes | — |
| `qa_report` | `null \| ScanQaReport` | No | — |
| `schema_version` | `string` | Yes | — |
| `shim_kit_summary` | `null \| GeneratedShimKitSummary` | No | — |
| `status_message` | `string` | Yes | — |
| `step` | `WizardStep` | Yes | — |

#### `ProjectSnapshot`

Self-contained JSON-serializable snapshot used for portable export/import on WASM & tests.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `active_shim_detents` | `array<object>` | No | — |
| `baseline_recipe` | `null \| OpRecipe` | No | — |
| `canonical_stl_b64_or_bytes` | `array \| null` | No | — |
| `liner_stl_bytes` | `array \| null` | No | — |
| `manifest` | `ProjectManifest` | Yes | — |
| `recipe` | `null \| OpRecipe` | No | — |
| `rectified_stl_bytes` | `array \| null` | No | — |
| `shim_meshes_stl_bytes` | `array<array<integer (int32)>>` | No | — |
| `shim_plate_3mf_bytes` | `array \| null` | No | — |
| `socket_stl_bytes` | `array \| null` | No | — |

#### `RbfKernel`

Radial basis kernel shape for anatomical landmark fields.

Enum values: `Gaussian`, `CompactWendlandC2`

#### `RepairReport`

Summary of automated mesh cleanup and topological repairs.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `clipped_proximal_cuff` | `boolean` | Yes | — |
| `degenerate_faces_removed` | `integer` | Yes | — |
| `flipped_faces` | `integer` | Yes | — |
| `holes_filled` | `integer` | Yes | — |
| `warnings` | `array<string>` | Yes | — |
| `welded_vertices_removed` | `integer` | Yes | — |

#### `ResolutionStatus`

Resolution lifecycle status for a [`ClinicalAnnotation`].

Enum values: `Open`, `Improved`, `Resolved`

#### `RetentionBrimSpec`

Proximal circumferential retention brim lip geometry preventing pistoning.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `axial_clearance_mm` | `number (double)` | Yes | Axial/radial snap clearance between liner lip and socket undercut (`mm`). |
| `fillet_radius_mm` | `number (double)` | Yes | Smooth transition fillet radius (`mm`). |
| `lip_height_mm` | `number (double)` | Yes | Axial height of the proximal retention lip along `+Z` (`mm`). |
| `lip_protrusion_mm` | `number (double)` | Yes | Radial outward engagement protrusion of the retention lip (`mm`). |

#### `ScanQaReport`

Structured chairside scan quality assurance report and 20 mm girth slices.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `detected_scale_ratio` | `number \| null` | No | — |
| `double_wall_vertices` | `integer` | Yes | — |
| `errors` | `array<string>` | Yes | — |
| `floater_components_removed` | `integer` | Yes | — |
| `internal_tear_loops` | `integer` | Yes | — |
| `proximal_cuff_loops` | `integer` | Yes | — |
| `seam_step_score_mm` | `number (double)` | Yes | — |
| `slices` | `array<SliceSummary>` | Yes | — |
| `status` | `string` | Yes | — |
| `warnings` | `array<string>` | Yes | — |

#### `SeamPosition`

Slicer Z-seam placement policy.

Enum values: `Aligned`, `Back`, `Nearest`, `Random`

#### `SliceSummary`

Cross-sectional Z-slice taut-tape measurement.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `depth_from_anchor_mm` | `number (double)` | Yes | — |
| `hull_area_mm2` | `number (double)` | Yes | — |
| `points` | `integer` | Yes | — |
| `taut_circumference_mm` | `number (double)` | Yes | — |
| `z_mm` | `number (double)` | Yes | — |

#### `SlicerTarget`

Target desktop FFF slicer schema for `.3mf` metadata generation.

Enum values: `OrcaSlicer`, `PrusaSlicer`

#### `SocketMaterialProfile`

Structural rigid outer socket filament profile tag.

Enum values: `Petg`, `PaCf`

#### `SplintMaterialOption`

FFF polymer profile for [`DeviceKind::UpperLimbSplint`].

Enum values: `Petg`, `Tpu95A`

#### `SplintParams`

Clinician parameters for open-lattice upper-limb splints (`op-orthotics`).

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `cell_size_mm` | `number (double)` | Yes | — |
| `inner_clearance_mm` | `number (double)` | Yes | — |
| `material` | `SplintMaterialOption` | Yes | — |
| `pattern` | `SplintPatternOption` | Yes | — |
| `relative_density` | `number (double)` | Yes | — |
| `rim_width_mm` | `number (double)` | Yes | — |
| `side` | `SplintSideOption` | Yes | — |
| `wall_thickness_mm` | `number (double)` | Yes | — |

#### `SplintPatternOption`

Open-lattice perforation topology for [`DeviceKind::UpperLimbSplint`].

Enum values: `Gyroid`, `DiamondVoronoi`

#### `SplintSideOption`

Laterality for [`DeviceKind::UpperLimbSplint`].

Enum values: `Left`, `Right`

#### `SuggestedAdjustment`

Non-destructive CAD/CAM adjustment suggested for a [`ClinicalAnnotation`].

Union variants:

- `object`
- `object`

#### `SymptomType`

Patient-reported or clinician-observed socket/liner fit symptom category.

Enum values: `Redness`, `Blister`, `BonyPain`, `Pinching`, `Slippage`

#### `TriMesh`

Lightweight indexed triangle mesh (`mm`, right-handed Z-up) with geometric, topological, and `nalgebra` helpers.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `faces` | `array<array<integer>>` | Yes | — |
| `vertices` | `array<Vec3>` | Yes | — |

#### `Vec3`

3D Cartesian point or vector in millimeters (`mm`, right-handed Z-up).

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `x` | `number (double)` | Yes | — |
| `y` | `number (double)` | Yes | — |
| `z` | `number (double)` | Yes | — |

#### `WizardStep`

Linear 4-step clinical CAD/CAM wizard stages.

Enum values: `ImportAndAlign`, `Rectify`, `LinerAndLattice`, `ExportToSlicer`

## 3. `op-rve` Orthotropic TPU Lookup Schemas

- **Source OpenAPI JSON:** [`op_rve.openapi.json`](./op_rve.openapi.json)
- **OpenAPI Version:** `3.1.0` | **API Version:** `0.1.0`
- **Summary:** Auto-generated OpenAPI 3.1 component schemas for pre-baked orthotropic TPU RVE homogenization curves and buckling-onset lookup tables (units: mm, MPa).

### Component Schemas

#### `OrthotropicCellProps`

Pre-baked homogenized orthotropic mechanical properties for a `(topology, rel_density, filament)` query.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `buckling_onset_strain` | `number (double)` | Yes | First compressive buckling onset strain (or `max_strain` if stable up to `max_strain`). |
| `e_axial` | `number (double)` | Yes | Effective axial (`+Z`) Young's modulus (`MPa`). |
| `e_radial` | `number (double)` | Yes | Effective radial/transverse (`X/Y`) Young's modulus (`MPa`). |
| `nu_axial_radial` | `number (double)` | Yes | Effective axial-to-radial Poisson's ratio (`nu_zx / nu_zy`, negative for Re-Entrant Auxetic). |

#### `RveCurve`

Homogenized property curve across sorted relative densities for one `(filament, topology)`.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `base_poissons_ratio` | `number (double)` | Yes | — |
| `base_youngs_modulus_mpa` | `number (double)` | Yes | — |
| `filament` | `TpuFilament` | Yes | — |
| `points` | `array<RveSweepPoint>` | Yes | — |
| `topology` | `RveTopology` | Yes | — |

#### `RveSweepPoint`

Single homogenized sample point along a `(filament, topology)` density sweep curve.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `measured_relative_density` | `number (double)` | Yes | Actual active voxel volume fraction measured on the periodic RVE mesh. |
| `props` | `OrthotropicCellProps` | Yes | Homogenized orthotropic properties at this density. |
| `target_relative_density` | `number (double)` | Yes | Target nominal relative density passed to `UnitCellSpec` (`0.15..=0.60`). |

#### `RveTopology`

Unit cell lattice topologies covered by the pre-baked RVE lookup table.

Enum values: `Gyroid`, `OffsetDiamond`, `ReEntrantAuxetic`

#### `RveTpuTable`

Pre-baked orthotropic TPU RVE lookup table covering `3 topologies x 2 filaments`.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `buckling_grid_dims` | `array<integer>` | Yes | — |
| `curves` | `array<RveCurve>` | Yes | — |
| `linear_grid_dims` | `array<integer>` | Yes | — |
| `seed` | `integer (int64)` | Yes | — |
| `version` | `integer (int32)` | Yes | — |

#### `TpuFilament`

Supported compliant TPU filament profiles for O&P modular liners.

Enum values: `Tpu85A`, `Tpu95A`
