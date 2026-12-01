[Auto-Generated API Index](./README.md) | [Rust OpenAPI Reference (`utoipa`)](./rust_openapi_reference.md) | **Python API Reference**

---

# Python API & `ui_server` OpenAPI Reference (Auto-Generated)

> **Do not edit manually.** Regenerate with `python3 scripts/generate_api_docs.py`.

Generated using Python's standard library (`dataclasses`, `typing.get_type_hints`, `inspect`)
without external dependencies, preserving `pyproject.toml` `dependencies = []`.
When `op-core ui` is running, the live OpenAPI 3.1 spec is served at `GET /api/openapi.json`.

## 1. `op_core.ui_server` REST API & Dataclass Schemas

- **Source OpenAPI JSON:** [`python_ui_server.openapi.json`](./python_ui_server.openapi.json)
- **OpenAPI Version:** `3.1.0` | **API Version:** `0.1.0`
- **Summary:** Auto-generated zero-dependency OpenAPI 3.1 specification reflected from op_core.ui_server routes and op_core / op_fea dataclass schemas (units: mm, N, MPa; right-handed +Z proximal).

### Endpoints

| Method | Path | Summary / Description | Request / Params | Responses |
| :--- | :--- | :--- | :--- | :--- |
| `POST` | `/api/build` | Compile watertight shell, slicer .3mf, carver G-code, lint, and dossier | `BuildRequest` (`application/json`) | `200`: `BuildResponse`<br>`400`: `ErrorResponse`<br>`404`: `ErrorResponse` |
| `POST` | `/api/diff` | Diff current recipe against intake baseline | `DiffRequest` (`application/json`) | `200`: `DiffResponse`<br>`400`: `ErrorResponse`<br>`404`: `ErrorResponse` |
| `GET` | `/api/download/{session_id}/{filename}` | Download compiled session artifact | `session_id` (path), `filename` (path) | `200`: `string (binary)`<br>`400`: `ErrorResponse`<br>`404`: `ErrorResponse` |
| `GET` | `/api/health` | Service health check | — | `200`: `HealthResponse` |
| `GET` | `/api/openapi.json` | OpenAPI 3.1 specification document | — | `200`: `object` |
| `POST` | `/api/rectify` | Evaluate .oprecipe.json non-destructively against M_0 | `RectifyRequest` (`application/json`) | `200`: `RectifyResponse`<br>`400`: `ErrorResponse`<br>`404`: `ErrorResponse` |
| `GET` | `/api/sample` | Load procedural TT, TF, or AFO sample scan | `device` (query) | `200`: `SessionInitResponse` |
| `POST` | `/api/upload` | Upload base64 STL scan and run chairside Scan QA | `UploadStlRequest` (`application/json`) | `200`: `SessionInitResponse`<br>`400`: `ErrorResponse` |

### Component Schemas

#### `BackendStatus`

Availability report for optional Python accelerators and external subprocess binaries.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `core_ready` | `boolean` | No | — |
| `external_binaries` | `map<string, string \| null>` | Yes | — |
| `python_packages` | `map<string, boolean>` | Yes | — |

#### `BuildRequest`

Request payload for `POST /api/build`.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `recipe` | `OpRecipe` | Yes | — |
| `session_id` | `string` | Yes | — |
| `target` | `string` | No | — |

#### `BuildResponse`

Response payload for `POST /api/build`.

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
| `warnings` | `array<string>` | No | — |

#### `DiffRequest`

Request payload for `POST /api/diff`.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `recipe` | `OpRecipe` | Yes | — |
| `session_id` | `string` | Yes | — |

#### `DiffResponse`

Response payload for `POST /api/diff`.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `diff` | `object` | Yes | — |

#### `ErrorResponse`

Structured error response emitted by `ui_server.py`.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `error` | `string` | Yes | — |

#### `FeaCheckResult`

Result of generating/running a CalculiX ISO 10328 pre-check.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `executed` | `boolean` | Yes | — |
| `inp_path` | `string` | Yes | — |
| `notes` | `array<string>` | No | — |
| `passed` | `boolean \| null` | Yes | — |
| `peak_von_mises_mpa` | `number \| null` | Yes | — |
| `peak_z_peel_mpa` | `number \| null` | Yes | — |
| `safety_factor_z` | `number \| null` | Yes | — |

#### `GaitClinicalSummary`

Actionable O&P gait symmetry, foot-drop, and ISO 10328 load-sizing metrics.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `affected_side` | `string` | Yes | — |
| `duration_s` | `number (double)` | Yes | — |
| `knee_flexion_asymmetry_pct` | `number (double)` | Yes | — |
| `min_ankle_angle_affected_deg` | `number (double)` | Yes | — |
| `peak_ankle_dorsiflexion_affected_deg` | `number (double)` | Yes | — |
| `peak_knee_flexion_affected_deg` | `number (double)` | Yes | — |
| `peak_knee_flexion_contralateral_deg` | `number (double)` | Yes | — |
| `peak_vertical_grf_bw` | `number (double)` | Yes | — |
| `recommendations` | `array<string>` | No | — |
| `recommended_iso10328_force_n` | `number (double)` | Yes | — |
| `sample_count` | `integer` | Yes | — |

#### `GaitTable`

Parsed OpenSim `.mot` or `.sto` time-series table.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `columns` | `array<string>` | Yes | — |
| `in_degrees` | `boolean` | No | — |
| `rows` | `array<array<number (double)>>` | Yes | — |

#### `HealthResponse`

Response payload for `GET /api/health`.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `status` | `string` | Yes | — |
| `version` | `string` | Yes | — |

#### `LandmarkRef`

Mesh-anchored or canonical landmark specification.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `bary` | `array \| null` | No | — |
| `face_idx` | `integer \| null` | No | — |
| `vertex_idx` | `integer \| null` | No | — |
| `xyz` | `array \| null` | No | — |

#### `LintReport`

Pre-print structural and geometric safety check results.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `failures` | `array<string>` | No | — |
| `is_watertight_manifold` | `boolean` | Yes | — |
| `load_to_print_z_angle_deg` | `number (double)` | Yes | — |
| `min_estimated_wall_mm` | `number (double)` | Yes | — |
| `passed` | `boolean` | Yes | — |
| `trimline_min_radius_mm` | `number (double)` | Yes | — |
| `warnings` | `array<string>` | No | — |

#### `MeshBoundsPayload`

Axis-aligned 3D mesh bounding box in millimeters (`mm`).

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `max` | `array<number (double)>` | Yes | — |
| `min` | `array<number (double)>` | Yes | — |

#### `MeshPayload`

WebGL-ready flat vertex/normal/triangle mesh payload returned by `ui_server.py`.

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

Portable, deterministic O&P modification recipe (.oprecipe.json v0.1).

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

#### `OrthotropicPrintMaterial`

Anisotropic FFF polymer material constants accounting for weaker Z-axis inter-layer bonding.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `e_xy_mpa` | `number (double)` | No | — |
| `e_z_mpa` | `number (double)` | No | — |
| `g_xz_mpa` | `number (double)` | No | — |
| `name` | `string` | No | — |
| `nu_xy` | `number (double)` | No | — |
| `nu_xz` | `number (double)` | No | — |
| `z_peel_allowable_mpa` | `number (double)` | No | — |

#### `RectifyRequest`

Request payload for `POST /api/rectify`.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `recipe` | `OpRecipe` | Yes | — |
| `session_id` | `string` | Yes | — |

#### `RectifyResponse`

Response payload for `POST /api/rectify`.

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
| `warnings` | `array<string>` | No | — |
| `welded_vertices_removed` | `integer` | Yes | — |

#### `ScanComparisonResult`

Quantitative comparison between a baseline scan and an aligned follow-up/rectified scan.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `aligned_followup` | `TriMesh` | Yes | — |
| `baseline_volume_ml` | `number (double)` | Yes | — |
| `followup_volume_ml` | `number (double)` | Yes | — |
| `icp_iterations` | `integer` | No | — |
| `max_abs_dev_mm` | `number (double)` | Yes | — |
| `mean_signed_dev_mm` | `number (double)` | Yes | — |
| `per_vertex_dev_mm` | `array<number (double)>` | No | — |
| `rmse_mm` | `number (double)` | Yes | — |
| `volume_change_pct` | `number (double)` | Yes | — |

#### `ScanQAReport`

Structured chairside scan quality assurance report and 20 mm girth slices.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `detected_scale_ratio` | `number \| null` | Yes | — |
| `double_wall_vertices` | `integer` | Yes | — |
| `errors` | `array<string>` | No | — |
| `floater_components_removed` | `integer` | Yes | — |
| `internal_tear_loops` | `integer` | Yes | — |
| `proximal_cuff_loops` | `integer` | Yes | — |
| `seam_step_score_mm` | `number (double)` | Yes | — |
| `slices` | `array<map<string, number (double)>>` | No | — |
| `status` | `string` | Yes | — |
| `warnings` | `array<string>` | No | — |

#### `SessionInitResponse`

Response payload for `GET /api/sample` and `POST /api/upload`.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `mesh` | `MeshPayload` | Yes | — |
| `qa` | `ScanQAReport` | Yes | — |
| `recipe` | `OpRecipe` | Yes | — |
| `session_id` | `string` | Yes | — |

#### `TriMesh`

Lightweight triangle mesh container with pure-Python geometric queries.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `faces` | `array<array<integer>>` | Yes | — |
| `vertices` | `array<array<number (double)>>` | Yes | — |

#### `UploadStlRequest`

Request payload for `POST /api/upload`.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `stl_base64` | `string` | Yes | — |

## 2. Python Package Public Symbols (`op_core` & `op_fea`)

### `op_core` Public Exports (`__all__`)

| Symbol | Kind | Signature / Summary |
| :--- | :--- | :--- |
| `BackendStatus` | dataclass | `(python_packages, external_binaries, core_ready)` — Availability report for optional Python accelerators and external subprocess binaries. |
| `CarverCamResult` | dataclass | `(gcode, line_count, rms_error_mm, max_gouge_mm, max_excess_mm, mandrel_collisions, stock_radius_mm, ball_radius_mm, warnings)` — Generated 4-axis rotary G-code and ball-nose stock-removal verification metrics. |
| `CarverPositiveResult` | dataclass | `(positive_mesh, mandrel_axis, draft_angle_deg, max_overhang_deg, recommended_cant_deg)` — Carver-ready positive foam mold with keyed mandrel bore, draft collar, and overhang diagnostics. |
| `GaitClinicalSummary` | dataclass | `(affected_side, duration_s, sample_count, peak_knee_flexion_affected_deg, peak_knee_flexion_contralateral_deg, knee_flexion_asymmetry_pct, min_ankle_angle_affected_deg, peak_ankle_dorsiflexion_affected_deg, peak_vertical_grf_bw, recommended_iso10328_force_n, recommendations)` — Actionable O&P gait symmetry, foot-drop, and ISO 10328 load-sizing metrics. |
| `GaitTable` | dataclass | `(columns, rows, in_degrees)` — Parsed OpenSim `.mot` or `.sto` time-series table. |
| `LintReport` | dataclass | `(passed, is_watertight_manifold, min_estimated_wall_mm, trimline_min_radius_mm, load_to_print_z_angle_deg, failures, warnings)` — Pre-print structural and geometric safety check results. |
| `OpRecipe` | dataclass | `(device_type, side, units, schema_version, kernel_version, scan_sha256, scale_factor, liner_thickness_mm, alignment, landmarks, operations, shell)` — Portable, deterministic O&P modification recipe (.oprecipe.json v0.1). |
| `RectificationResult` | dataclass | `(rectified_mesh, base_compressed_mesh, relief_field_mm, resolved_landmarks)` — Outputs of applying an `.oprecipe.json` stack in reference domain M_0. |
| `RepairReport` | dataclass | `(welded_vertices_removed, degenerate_faces_removed, flipped_faces, holes_filled, clipped_proximal_cuff, warnings)` — Summary of automated mesh cleanup and topological repairs. |
| `ScanComparisonResult` | dataclass | `(aligned_followup, rmse_mm, mean_signed_dev_mm, max_abs_dev_mm, baseline_volume_ml, followup_volume_ml, volume_change_pct, per_vertex_dev_mm, icp_iterations)` — Quantitative comparison between a baseline scan and an aligned follow-up/rectified scan. |
| `ScanQAReport` | dataclass | `(status, floater_components_removed, proximal_cuff_loops, internal_tear_loops, double_wall_vertices, seam_step_score_mm, detected_scale_ratio, warnings, errors, slices)` — Structured chairside scan quality assurance report and 20 mm girth slices. |
| `ShellBuildResult` | dataclass | `(shell_mesh, modifier_mesh, alignment_normal, trimline_min_radius_mm, hardware_metrics)` — Compiled watertight socket or AFO shell, reinforcement modifier volume, and hardware metrics. |
| `TriMesh` | dataclass | `(vertices, faces)` — Lightweight triangle mesh container with pure-Python geometric queries. |
| `align_canonical_limb` | function | `(mesh: 'TriMesh', mpt_point: 'Vec3 \| None' = None, distal_point: 'Vec3 \| None' = None) -> 'TriMesh'` — Align limb to canonical frame (+Z proximal, +Y anterior, z=0 at MPT plane). |
| `analyze_gait_mot` | function | `(path: 'str \| Path', affected_side: 'str' = 'left', body_mass_kg: 'float' = 80.0) -> 'GaitClinicalSummary'` — Extract O&P alignment diagnostics and ISO 10328 peak load sizing from OpenCap/OpenSim `.mot`. |
| `apply_afo_posture` | function | `(mesh: 'TriMesh', dorsiflexion_deg: 'float' = 12.0, eversion_deg: 'float' = 5.0, heel_pitch_mm: 'float' = 10.0, ankle_origin: 'Vec3' = (0.0, 0.0, 58.0)) -> 'TriMesh'` — Smooth biharmonic/quintic ankle articulation + plantar sole flattening at footwear heel pitch. |
| `apply_recipe` | function | `(canonical_mesh: 'TriMesh', recipe: 'OpRecipe') -> 'RectificationResult'` — Apply .oprecipe.json deterministically in the undeformed reference domain M_0. |
| `build_afo_shell` | function | `(neutral_foot_mesh: 'TriMesh', wall_neck_mm: 'float' = 4.5, wall_calf_mm: 'float' = 2.5, trimline_fillet_mm: 'float' = 10.0, joint_y_mm: 'float' = 0.0, joint_z_mm: 'float' = 56.0, calf_anterior_y_mm: 'float' = 12.0, footplate_z_mm: 'float' = 24.0, footplate_max_y_mm: 'float' = 240.0, joint_recess_radius_mm: 'float' = 8.0, joint_recess_depth_mm: 'float' = 2.0) -> 'ShellBuildResult'` — Build a watertight posterior-leaf / solid AFO shell with custom trimlines & coaxial joint pockets. |
| `build_tf_socket_shell` | function | `(rectified_positive: 'TriMesh', wall_distal_mm: 'float' = 5.5, wall_proximal_mm: 'float' = 3.0, flexion_deg: 'float' = 5.0, adduction_deg: 'float' = 8.0, brim_round_segments: 'int' = 3, proximal_trim_z_mm: 'float \| None' = None, trimline: 'dict[str, Any] \| None' = None) -> 'ShellBuildResult'` — Build a watertight transfemoral (TF) socket shell with contoured trimline and TKA pyramid boss. |
| `build_tt_socket_shell` | function | `(rectified_positive: 'TriMesh', wall_distal_mm: 'float' = 4.5, wall_proximal_mm: 'float' = 2.5, flexion_deg: 'float' = 5.0, adduction_deg: 'float' = 5.0, brim_round_segments: 'int' = 3, proximal_trim_z_mm: 'float \| None' = None, trimline: 'dict[str, Any] \| None' = None) -> 'ShellBuildResult'` — Build a watertight TT socket shell with contoured trimline, rounded brim, and pyramid boss. |
| `clip_mesh_z` | function | `(mesh: 'TriMesh', z_cut: 'float', keep_above: 'bool' = True) -> 'TriMesh'` — Clip a TriMesh cleanly against plane z = z_cut with shared edge vertices (zero T-junctions). |
| `compare_scans` | function | `(baseline_mesh: 'TriMesh', followup_mesh: 'TriMesh', align_icp: 'bool' = True) -> 'ScanComparisonResult'` — Align follow-up scan onto baseline and compute signed deviation & limb volume change. |
| `diff_recipes` | function | `(v1: 'OpRecipe', v2: 'OpRecipe') -> 'dict[str, Any]'` — Compute a structured clinical revision diff between two .oprecipe.json specs. |
| `export_3mf` | function | `(shell_mesh: 'TriMesh', modifier_mesh: 'TriMesh', output_path: 'str \| Path', target: 'str' = 'orcaslicer', infill_pct: 'int' = 100, wall_loops: 'int' = 6) -> 'Path'` — Write a slicer-targeted .3mf archive containing device shell + modifier volume. |
| `export_carver_positive` | function | `(rectified_positive: 'TriMesh', draft_angle_deg: 'float' = 12.0, collar_height_mm: 'float' = 40.0, mandrel_radius_mm: 'float' = 12.7, bore_depth_mm: 'float' = 95.0, proximal_trim_z_mm: 'float \| None' = None, trimline: 'dict[str, Any] \| None' = None) -> 'CarverPositiveResult'` — Convert any rectified positive (open or closed) into a watertight CNC foam-carver mold. |
| `export_fabrication_dossier` | function | `(recipe: 'OpRecipe', qa_report: 'ScanQAReport', lint_report: 'LintReport', output_dir: 'str \| Path', basename: 'str' = 'device_dossier') -> 'tuple[Path, Path]'` — Write archival JSON, Markdown, and PDF custom-device fabrication dossier (MDR Annex XIII / QMSR trace). |
| `export_fabrication_dossier_pdf` | function | `(recipe: 'OpRecipe', qa_report: 'ScanQAReport', lint_report: 'LintReport', output_path: 'str \| Path') -> 'Path'` — Write a standalone pure-Python PDF 1.4 custom-device fabrication dossier (no external deps). |
| `fill_small_holes` | function | `(mesh: 'TriMesh', max_loop_edges: 'int' = 80, keep_proximal_cuff: 'bool' = True) -> 'tuple[TriMesh, int]'` — Fill internal tear holes cleanly while optionally keeping the primary proximal cuff open. |
| `fix_consistent_winding` | function | `(mesh: 'TriMesh') -> 'tuple[TriMesh, int]'` — Enforce consistent outward face winding across every connected component via BFS. |
| `generate_4axis_gcode_and_simulate` | function | `(positive_mesh: 'TriMesh', ball_radius_mm: 'float' = 4.0, z_step_mm: 'float' = 2.0, n_theta: 'int' = 60, rough_allowance_mm: 'float' = 3.0, feed_rough_mm_min: 'float' = 3200.0, feed_finish_mm_min: 'float' = 2000.0, output_path: 'str \| Path \| None' = None) -> 'CarverCamResult'` — Generate gouge-free 4-axis rotary foam-carver G-code (X, Z, A) and verify stock removal. |
| `has_ampscan` | function | `() -> 'bool'` — Return True if optional `ampscan` package is installed. |
| `has_manifold3d` | function | `() -> 'bool'` — Return True if optional C++ `manifold3d` accelerator is installed. |
| `horn_rigid_transform` | function | `(src_pts: 'list[Vec3]', dst_pts: 'list[Vec3]') -> 'tuple[tuple[Vec3, Vec3, Vec3], Vec3]'` — Compute exact least-squares rigid transform (R, t) mapping `src_pts` onto `dst_pts` via Horn's quaternion method. |
| `icp_align_scans` | function | `(source_mesh: 'TriMesh', target_mesh: 'TriMesh', max_iters: 'int' = 20, sample_count: 'int' = 320, tol_mm: 'float' = 0.001) -> 'tuple[TriMesh, int]'` — Rigidly align `source_mesh` onto `target_mesh` using point-to-point ICP. |
| `lint_device` | function | `(shell_mesh: 'TriMesh', min_wall_mm: 'float' = 2.5, min_trimline_radius_mm: 'float' = 8.0, trimline_points: 'list[Vec3] \| None' = None, load_axis: 'Vec3' = (0.0, 0.0, 1.0), print_z_axis: 'Vec3' = (0.0, 0.0, 1.0), measured_wall_override_mm: 'float \| None' = None) -> 'LintReport'` — Run pre-print safety checks: manifoldness, min wall thickness, notch radius, print-Z angle. |
| `measure_circumferences` | function | `(mesh: 'TriMesh', anchor_z_mm: 'float' = 0.0, step_mm: 'float' = 20.0, max_depth_mm: 'float' = 160.0) -> 'list[dict[str, float]]'` — Measure taut-tape (convex hull) circumferences downward from an anatomical anchor plane. |
| `mesh_sha256` | function | `(mesh: 'TriMesh') -> 'str'` — Compute a deterministic SHA-256 checksum for a TriMesh's canonical geometry. |
| `parse_opensim_mot` | function | `(path: 'str \| Path') -> 'GaitTable'` — Parse an OpenSim / OpenCap `.mot` or `.sto` kinematics/kinetics file. |
| `probe_backends` | function | `() -> 'BackendStatus'` — Inspect installed optional packages and external binaries without importing GPL modules. |
| `read_stl` | function | `(path: 'str \| Path', merge_tol: 'float' = 1e-05) -> 'TriMesh'` — Read binary or ASCII STL and deduplicate coincident vertices. |
| `repair_scan_mesh` | function | `(mesh: 'TriMesh', weld_tol: 'float' = 0.0001, fill_holes: 'bool' = True, ensure_open_cuff: 'bool' = False, cuff_crop_fraction: 'float' = 0.06) -> 'tuple[TriMesh, RepairReport]'` — Run full scan repair: weld/clean -> fix winding -> fill internal tears -> optional cuff crop. |
| `run_scan_qa` | function | `(raw_mesh: 'TriMesh', mpt_point: 'Vec3 \| None' = None, distal_point: 'Vec3 \| None' = None, clinical_tape_mm: 'dict[float, float] \| None' = None, calibration_measured_mm: 'float \| None' = None, calibration_expected_mm: 'float' = 100.0) -> 'tuple[TriMesh, ScanQAReport]'` — Execute full chairside Scan QA pipeline and return (clean_aligned_mesh, report). |
| `weld_and_clean` | function | `(mesh: 'TriMesh', tol: 'float' = 0.0001) -> 'tuple[TriMesh, int, int]'` — Weld near-coincident vertices and drop degenerate or duplicate triangles. |
| `write_binary_stl` | function | `(mesh: 'TriMesh', path: 'str \| Path', header_text: 'str' = 'op-core binary STL') -> 'Path'` — Write a TriMesh to binary STL format. |

### `op_fea` Public Exports (`__all__`)

| Symbol | Kind | Signature / Summary |
| :--- | :--- | :--- |
| `FeaCheckResult` | dataclass | `(executed, inp_path, peak_von_mises_mpa, peak_z_peel_mpa, safety_factor_z, passed, notes)` — Result of generating/running a CalculiX ISO 10328 pre-check. |
| `OrthotropicPrintMaterial` | dataclass | `(name, e_xy_mpa, e_z_mpa, nu_xy, nu_xz, g_xz_mpa, z_peel_allowable_mpa)` — Anisotropic FFF polymer material constants accounting for weaker Z-axis inter-layer bonding. |
| `generate_iso10328_inp` | function | `(shell_mesh: 'TriMesh', output_inp: 'str \| Path', material: 'OrthotropicPrintMaterial \| None' = None, load_case: 'str' = 'P5_100kg_heel_strike', force_n: 'float' = 4025.0) -> 'Path'` — Write a CalculiX static `.inp` deck approximating ISO 10328 Condition I/II peak loading. |
| `has_calculix_toolchain` | function | `() -> 'bool'` — Return True if external `ccx` and `gmsh` binaries exist on PATH. |
| `parse_calculix_dat` | function | `(dat_text: 'str') -> 'tuple[float, float]'` — Parse peak von Mises and Z-axial stress (MPa) from a CalculiX `.dat` output table. |
| `run_calculix_precheck` | function | `(shell_mesh: 'TriMesh', work_dir: 'str \| Path', material: 'OrthotropicPrintMaterial \| None' = None, load_case: 'str' = 'P5_100kg_heel_strike') -> 'FeaCheckResult'` — Generate CalculiX deck and run `ccx` in a subprocess if available on PATH. |
