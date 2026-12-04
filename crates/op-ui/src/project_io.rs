//! Project persistence: `.opproj` directory save/load on native (`std::fs`) and
//! JSON/STL/3MF browser upload/download helpers on `wasm32-unknown-unknown`.

use std::collections::BTreeMap;

use op_core::{
    read_stl_bytes, try_write_binary_stl_bytes, ClinicalAnnotation, FitHistoryEntry, OpError,
    OpResult, TriMesh, Vec3,
};
use op_rectify::{build_coupled_liner_socket_sdfs, OpRecipe, RectificationResult, ScanQaReport};
use serde::{Deserialize, Serialize};

use crate::state::{ClinicalParams, ClinicianState, FeaOptimizationSummary, WizardStep};

pub const OPPROJ_SCHEMA_VERSION: &str = "opproj-v1";

/// Portable JSON manifest persisted inside `.opproj/project.json` and WASM snapshots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ProjectManifest {
    pub schema_version: String,
    pub project_name: String,
    pub step: WizardStep,
    pub params: ClinicalParams,
    pub landmarks: BTreeMap<String, Vec3>,
    pub qa_report: Option<ScanQaReport>,
    #[serde(default)]
    pub fea_summary: Option<FeaOptimizationSummary>,
    #[serde(default)]
    pub annotations: Vec<ClinicalAnnotation>,
    #[serde(default)]
    pub fit_history: Vec<FitHistoryEntry>,
    pub status_message: String,
}

/// Self-contained JSON-serializable snapshot used for portable export/import on WASM & tests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ProjectSnapshot {
    pub manifest: ProjectManifest,
    pub baseline_recipe: Option<OpRecipe>,
    pub recipe: Option<OpRecipe>,
    pub canonical_stl_b64_or_bytes: Option<Vec<u8>>,
    pub rectified_stl_bytes: Option<Vec<u8>>,
    pub liner_stl_bytes: Option<Vec<u8>>,
    pub socket_stl_bytes: Option<Vec<u8>>,
}

/// Builds a [`ProjectManifest`] from [`ClinicianState`].
pub fn build_manifest(state: &ClinicianState) -> OpResult<ProjectManifest> {
    state.params.validate()?;
    for ann in &state.annotations {
        ann.validate()?;
    }
    for entry in &state.fit_history {
        entry.validate()?;
    }
    Ok(ProjectManifest {
        schema_version: OPPROJ_SCHEMA_VERSION.to_string(),
        project_name: state.project_name.clone(),
        step: state.step,
        params: state.params.clone(),
        landmarks: state.landmarks.clone(),
        qa_report: state.qa_report.clone(),
        fea_summary: state.fea_summary.clone(),
        annotations: state.annotations.clone(),
        fit_history: state.fit_history.clone(),
        status_message: state.status_message.clone(),
    })
}

/// Serializes the active [`ClinicianState`] into a self-contained [`ProjectSnapshot`].
pub fn to_snapshot(state: &ClinicianState) -> OpResult<ProjectSnapshot> {
    let manifest = build_manifest(state)?;
    let canonical = state
        .canonical_mesh
        .as_ref()
        .map(|m| try_write_binary_stl_bytes(m, "op-ui canonical scan"))
        .transpose()?;
    let rectified = state
        .rectification
        .as_ref()
        .map(|r| try_write_binary_stl_bytes(&r.rectified_mesh, "op-ui rectified positive"))
        .transpose()?;
    let liner = state
        .liner_mesh
        .as_ref()
        .map(|m| try_write_binary_stl_bytes(m, "op-ui compliant liner"))
        .transpose()?;
    let socket = state
        .socket_mesh
        .as_ref()
        .map(|m| try_write_binary_stl_bytes(m, "op-ui rigid socket"))
        .transpose()?;

    Ok(ProjectSnapshot {
        manifest,
        baseline_recipe: state.baseline_recipe.clone(),
        recipe: state.recipe.clone(),
        canonical_stl_b64_or_bytes: canonical,
        rectified_stl_bytes: rectified,
        liner_stl_bytes: liner,
        socket_stl_bytes: socket,
    })
}

/// Reconstructs a validated [`ClinicianState`] from a [`ProjectSnapshot`].
pub fn from_snapshot(snap: ProjectSnapshot) -> OpResult<ClinicianState> {
    if snap.manifest.schema_version != OPPROJ_SCHEMA_VERSION {
        return Err(OpError::InvalidRecipe(format!(
            "Unsupported .opproj schema_version {:?}; expected {:?}",
            snap.manifest.schema_version, OPPROJ_SCHEMA_VERSION
        )));
    }
    snap.manifest.params.validate()?;
    for ann in &snap.manifest.annotations {
        ann.validate()?;
    }
    for entry in &snap.manifest.fit_history {
        entry.validate()?;
    }
    if let Some(ref rec) = snap.recipe {
        rec.validate()?;
    }
    if let Some(ref base) = snap.baseline_recipe {
        base.validate()?;
    }

    let canonical_mesh = snap
        .canonical_stl_b64_or_bytes
        .as_deref()
        .map(|b| read_stl_bytes(b, 1e-5))
        .transpose()?;
    let rectified_mesh = snap
        .rectified_stl_bytes
        .as_deref()
        .map(|b| read_stl_bytes(b, 1e-5))
        .transpose()?;
    let liner_mesh = snap
        .liner_stl_bytes
        .as_deref()
        .map(|b| read_stl_bytes(b, 1e-5))
        .transpose()?;
    let socket_mesh = snap
        .socket_stl_bytes
        .as_deref()
        .map(|b| read_stl_bytes(b, 1e-5))
        .transpose()?;

    restore_state(
        snap.manifest,
        snap.baseline_recipe,
        snap.recipe,
        canonical_mesh,
        rectified_mesh,
        liner_mesh,
        socket_mesh,
    )
}

fn restore_state(
    manifest: ProjectManifest,
    baseline_recipe: Option<OpRecipe>,
    recipe: Option<OpRecipe>,
    canonical_mesh: Option<TriMesh>,
    rectified_mesh: Option<TriMesh>,
    liner_mesh: Option<TriMesh>,
    socket_mesh: Option<TriMesh>,
) -> OpResult<ClinicianState> {
    let mut state = ClinicianState::new();
    state.project_name = manifest.project_name;
    state.params = manifest.params;
    state.landmarks = manifest.landmarks;
    state.qa_report = manifest.qa_report;
    state.fea_summary = manifest.fea_summary;
    state.annotations = manifest.annotations;
    state.fit_history = manifest.fit_history;
    state.selected_annotation_id = state.annotations.first().map(|a| a.id);
    state.next_annotation_seq = (state.annotations.len() + state.fit_history.len() + 1) as u64;
    state.annotations_revision = state.annotations_revision.wrapping_add(1);
    state.baseline_recipe = baseline_recipe;
    state.recipe = recipe;
    state.canonical_mesh = canonical_mesh;
    state.liner_mesh = liner_mesh;
    state.socket_mesh = socket_mesh;

    if let (Some(canon), Some(rec)) = (&state.canonical_mesh, &state.recipe) {
        if rectified_mesh.is_some() {
            // Re-evaluate deterministic rectification & coupled SDFs so relief field & BVH match.
            let res: RectificationResult = op_rectify::apply_recipe(canon, rec)?;
            let coupled = build_coupled_liner_socket_sdfs(
                &res.rectified_mesh,
                state.params.liner_thickness_mm,
                &op_core::LinerSocketInterface::default(),
            )?;
            state.rectification = Some(res);
            state.coupled_sdfs = Some(coupled);
        }
    } else if let Some(rect) = rectified_mesh {
        let canonical = state.canonical_mesh.clone().ok_or_else(|| {
            OpError::InvalidGeometry("Rectified mesh missing canonical scan".to_string())
        })?;
        let coupled = build_coupled_liner_socket_sdfs(
            &rect,
            state.params.liner_thickness_mm,
            &op_core::LinerSocketInterface::default(),
        )?;
        state.rectification = Some(RectificationResult {
            rectified_mesh: rect,
            base_compressed_mesh: canonical,
            relief_field_mm: Vec::new(),
            resolved_landmarks: BTreeMap::new(),
        });
        state.coupled_sdfs = Some(coupled);
    }

    // Validate restored step against loaded artifacts; step down cleanly if artifact missing.
    state.step = if state.can_go_to(manifest.step).is_ok() {
        manifest.step
    } else if state.can_go_to(WizardStep::LinerAndLattice).is_ok() {
        WizardStep::LinerAndLattice
    } else if state.can_go_to(WizardStep::Rectify).is_ok() {
        WizardStep::Rectify
    } else {
        WizardStep::ImportAndAlign
    };
    state.status_message = manifest.status_message;
    Ok(state)
}

#[cfg(not(target_arch = "wasm32"))]
pub mod native {
    use std::fs;
    use std::path::{Path, PathBuf};

    use op_core::{read_stl_bytes, try_write_binary_stl_bytes, OpError, OpResult, TriMesh};
    use op_rectify::OpRecipe;

    use super::{build_manifest, restore_state, ProjectManifest, OPPROJ_SCHEMA_VERSION};
    use crate::state::ClinicianState;

    /// Saves the complete clinician project into an `.opproj` directory via `std::fs`.
    pub fn save_opproj_dir(dir: &Path, state: &ClinicianState) -> OpResult<()> {
        let manifest = build_manifest(state)?;
        fs::create_dir_all(dir)?;

        let manifest_json = serde_json::to_string_pretty(&manifest)?;
        write_bytes(&dir.join("project.json"), manifest_json.as_bytes())?;

        if let Some(ref rec) = state.recipe {
            write_bytes(&dir.join("recipe.json"), rec.to_json_pretty()?.as_bytes())?;
        }
        if let Some(ref base) = state.baseline_recipe {
            write_bytes(
                &dir.join("baseline_recipe.json"),
                base.to_json_pretty()?.as_bytes(),
            )?;
        }
        if let Some(ref canon) = state.canonical_mesh {
            let stl = try_write_binary_stl_bytes(canon, "op-ui canonical scan")?;
            write_bytes(&dir.join("canonical.stl"), &stl)?;
        }
        if let Some(ref rect) = state.rectification {
            let stl = try_write_binary_stl_bytes(&rect.rectified_mesh, "op-ui rectified positive")?;
            write_bytes(&dir.join("rectified.stl"), &stl)?;
        }
        if let Some(ref liner) = state.liner_mesh {
            let stl = try_write_binary_stl_bytes(liner, "op-ui compliant liner")?;
            write_bytes(&dir.join("liner.stl"), &stl)?;
        }
        if let Some(ref sock) = state.socket_mesh {
            let stl = try_write_binary_stl_bytes(sock, "op-ui rigid socket")?;
            write_bytes(&dir.join("socket.stl"), &stl)?;
        }
        if let Some(ref bundle) = state.dual_3mf {
            write_bytes(&dir.join(&bundle.liner_filename), &bundle.liner_3mf_bytes)?;
            write_bytes(&dir.join(&bundle.socket_filename), &bundle.socket_3mf_bytes)?;
        }
        if let Some(ref single) = state.single_liner_3mf {
            write_bytes(&dir.join("patient_liner_tpu.3mf"), single)?;
        }
        if let Some(ref md) = state.dossier_markdown {
            write_bytes(&dir.join("fabrication_dossier.md"), md.as_bytes())?;
        }

        Ok(())
    }

    /// Loads a previously saved `.opproj` directory via `std::fs`.
    pub fn load_opproj_dir(dir: &Path) -> OpResult<ClinicianState> {
        let project_path = dir.join("project.json");
        let manifest_str = fs::read_to_string(&project_path)?;
        let manifest: ProjectManifest = serde_json::from_str(&manifest_str)?;
        if manifest.schema_version != OPPROJ_SCHEMA_VERSION {
            return Err(OpError::InvalidRecipe(format!(
                "Unsupported .opproj schema_version {:?}; expected {:?}",
                manifest.schema_version, OPPROJ_SCHEMA_VERSION
            )));
        }
        manifest.params.validate()?;
        for ann in &manifest.annotations {
            ann.validate()?;
        }
        for entry in &manifest.fit_history {
            entry.validate()?;
        }

        let recipe = read_opt_string(&dir.join("recipe.json"))?
            .map(|s| OpRecipe::from_json(&s))
            .transpose()?;
        let baseline_recipe = read_opt_string(&dir.join("baseline_recipe.json"))?
            .map(|s| OpRecipe::from_json(&s))
            .transpose()?;
        let canonical_mesh = read_opt_stl(&dir.join("canonical.stl"))?;
        let rectified_mesh = read_opt_stl(&dir.join("rectified.stl"))?;
        let liner_mesh = read_opt_stl(&dir.join("liner.stl"))?;
        let socket_mesh = read_opt_stl(&dir.join("socket.stl"))?;
        let liner_3mf = read_opt_bytes(&dir.join("patient_liner_tpu.3mf"))?;
        let socket_3mf = read_opt_bytes(&dir.join("patient_socket_rigid.3mf"))?;
        let dossier_markdown = read_opt_string(&dir.join("fabrication_dossier.md"))?;

        let mut state = restore_state(
            manifest,
            baseline_recipe,
            recipe,
            canonical_mesh,
            rectified_mesh,
            liner_mesh,
            socket_mesh,
        )?;
        match (liner_3mf, socket_3mf) {
            (Some(l_bytes), Some(s_bytes)) => {
                state.dual_3mf = Some(op_mfg::DualPart3mfBundle {
                    liner_filename: "patient_liner_tpu.3mf".to_string(),
                    liner_3mf_bytes: l_bytes,
                    socket_filename: "patient_socket_rigid.3mf".to_string(),
                    socket_3mf_bytes: s_bytes,
                });
            }
            (Some(l_bytes), None) => {
                state.single_liner_3mf = Some(l_bytes);
            }
            _ => {}
        }
        state.dossier_markdown = dossier_markdown;
        Ok(state)
    }

    /// Writes raw export bytes (`.3mf`, `.stl`, `.md`) to a native file path.
    pub fn write_bytes(path: &Path, bytes: &[u8]) -> OpResult<()> {
        fs::write(path, bytes)?;
        Ok(())
    }

    fn read_opt_bytes(path: &Path) -> OpResult<Option<Vec<u8>>> {
        if !path.exists() {
            return Ok(None);
        }
        Ok(Some(fs::read(path)?))
    }

    fn read_opt_string(path: &Path) -> OpResult<Option<String>> {
        if !path.exists() {
            return Ok(None);
        }
        Ok(Some(fs::read_to_string(path)?))
    }

    fn read_opt_stl(path: &Path) -> OpResult<Option<TriMesh>> {
        if !path.exists() {
            return Ok(None);
        }
        let bytes = fs::read(path)?;
        Ok(Some(read_stl_bytes(&bytes, 1e-5)?))
    }

    pub fn pick_open_stl() -> Option<PathBuf> {
        rfd::FileDialog::new()
            .add_filter("STL Mesh", &["stl", "STL"])
            .pick_file()
    }

    pub fn pick_open_opproj_dir() -> Option<PathBuf> {
        rfd::FileDialog::new().pick_folder()
    }

    pub fn pick_save_opproj_dir(default_name: &str) -> Option<PathBuf> {
        rfd::FileDialog::new()
            .set_file_name(format!("{default_name}.opproj"))
            .save_file()
    }

    pub fn pick_save_file(default_name: &str, ext: &str) -> Option<PathBuf> {
        rfd::FileDialog::new()
            .set_file_name(default_name)
            .add_filter(ext, &[ext])
            .save_file()
    }
}

#[cfg(target_arch = "wasm32")]
pub mod wasm {
    use std::cell::RefCell;
    use std::rc::Rc;

    use js_sys::{Array, Uint8Array};
    use wasm_bindgen::closure::Closure;
    use wasm_bindgen::JsCast;
    use wasm_bindgen_futures::JsFuture;

    use op_core::{OpError, OpResult};

    #[derive(Debug, Clone)]
    pub struct BrowserUpload {
        pub kind: UploadKind,
        pub filename: String,
        pub bytes: Vec<u8>,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum UploadKind {
        Stl,
        FollowupStl,
        ProjectJson,
    }

    fn io_err(msg: impl Into<String>) -> OpError {
        OpError::Io(std::io::Error::other(msg.into()))
    }

    /// Triggers an immediate browser Blob download for `.3mf`, `.stl`, `.opproj.json`, or `.md`.
    pub fn trigger_download(filename: &str, mime: &str, bytes: &[u8]) -> OpResult<()> {
        let window = web_sys::window().ok_or_else(|| io_err("window not available"))?;
        let document = window
            .document()
            .ok_or_else(|| io_err("document not available"))?;

        let uint8 = Uint8Array::from(bytes);
        let parts = Array::new();
        parts.push(&uint8.buffer());

        let props = web_sys::BlobPropertyBag::new();
        props.set_type(mime);

        let blob = web_sys::Blob::new_with_u8_array_sequence_and_options(&parts, &props)
            .map_err(|e| io_err(format!("Blob creation failed: {e:?}")))?;
        let url = web_sys::Url::create_object_url_with_blob(&blob)
            .map_err(|e| io_err(format!("Object URL failed: {e:?}")))?;

        let anchor: web_sys::HtmlAnchorElement = document
            .create_element("a")
            .map_err(|e| io_err(format!("create_element('a') failed: {e:?}")))?
            .dyn_into()
            .map_err(|_| io_err("Anchor cast failed"))?;
        anchor.set_href(&url);
        anchor.set_download(filename);
        anchor.click();
        let _ = web_sys::Url::revoke_object_url(&url);
        Ok(())
    }

    /// Opens a hidden `<input type="file">` picker and pushes selected bytes into `inbox`.
    pub fn trigger_upload(
        accept: &str,
        kind: UploadKind,
        inbox: Rc<RefCell<Option<OpResult<BrowserUpload>>>>,
    ) -> OpResult<()> {
        let window = web_sys::window().ok_or_else(|| io_err("window not available"))?;
        let document = window
            .document()
            .ok_or_else(|| io_err("document not available"))?;

        let input: web_sys::HtmlInputElement = document
            .create_element("input")
            .map_err(|e| io_err(format!("create_element('input') failed: {e:?}")))?
            .dyn_into()
            .map_err(|_| io_err("Input cast failed"))?;
        input.set_type("file");
        input.set_accept(accept);

        let input_clone = input.clone();
        let closure = Closure::wrap(Box::new(move |_event: web_sys::Event| {
            let inbox = Rc::clone(&inbox);
            if let Some(files) = input_clone.files() {
                if let Some(file) = files.get(0) {
                    let filename = file.name();
                    let promise = file.array_buffer();
                    wasm_bindgen_futures::spawn_local(async move {
                        match JsFuture::from(promise).await {
                            Ok(buf) => {
                                let arr = Uint8Array::new(&buf);
                                *inbox.borrow_mut() = Some(Ok(BrowserUpload {
                                    kind,
                                    filename,
                                    bytes: arr.to_vec(),
                                }));
                            }
                            Err(err) => {
                                *inbox.borrow_mut() = Some(Err(io_err(format!(
                                    "Failed reading browser file: {err:?}"
                                ))));
                            }
                        }
                    });
                }
            }
        }) as Box<dyn FnMut(web_sys::Event)>);

        input.set_onchange(Some(closure.as_ref().unchecked_ref()));
        closure.forget();
        input.click();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{from_snapshot, native, to_snapshot, ProjectSnapshot};
    use crate::state::{ClinicianState, DeviceKind, WizardStep};

    #[test]
    fn opproj_directory_round_trip_preserves_state_and_meshes() {
        let mut state = ClinicianState::new();
        state.params.bony_relief_softness = 0.85;
        state.params.volume_swing_accommodation = 0.42;
        state.params.nozzle_mm = 0.6;
        state.load_sample(DeviceKind::Transtibial).unwrap();
        state.apply_rectification().unwrap();
        state.go_to_step(WizardStep::LinerAndLattice).unwrap();

        let dir = std::env::temp_dir().join("op_ui_test_roundtrip_opproj");
        let _ = std::fs::remove_dir_all(&dir);

        native::save_opproj_dir(&dir, &state).unwrap();
        assert!(dir.join("project.json").exists());
        assert!(dir.join("recipe.json").exists());
        assert!(dir.join("canonical.stl").exists());
        assert!(dir.join("rectified.stl").exists());

        let loaded = native::load_opproj_dir(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(loaded.project_name, state.project_name);
        assert_eq!(loaded.step, WizardStep::LinerAndLattice);
        assert!((loaded.params.bony_relief_softness - 0.85).abs() < 1e-12);
        assert!((loaded.params.nozzle_mm - 0.6).abs() < 1e-12);
        assert_eq!(
            loaded.canonical_mesh.as_ref().unwrap().faces.len(),
            state.canonical_mesh.as_ref().unwrap().faces.len()
        );
        assert!(loaded.coupled_sdfs.is_some());
    }

    #[test]
    fn snapshot_json_round_trip_works_for_wasm_persistence() {
        let mut state = ClinicianState::new();
        state.load_sample(DeviceKind::Afo).unwrap();
        state.apply_rectification().unwrap();

        let snap = to_snapshot(&state).unwrap();
        let bytes = serde_json::to_vec(&snap).unwrap();
        let decoded: ProjectSnapshot = serde_json::from_slice(&bytes).unwrap();
        let restored = from_snapshot(decoded).unwrap();

        assert_eq!(restored.project_name, state.project_name);
        assert_eq!(restored.params, state.params);
        assert!(restored.coupled_sdfs.is_some());
    }

    #[test]
    fn opproj_and_snapshot_preserve_annotations_modifier_ids_and_fit_history_losslessly() {
        let mut state = ClinicianState::new();
        state.load_sample(DeviceKind::Transtibial).unwrap();
        state.apply_rectification().unwrap();
        state.go_to_step(WizardStep::LinerAndLattice).unwrap();

        let (lms, _) = state.resolve_clinical_landmarks().unwrap();
        let crest = lms.tibial_crest;
        let ann1 = state
            .add_annotation(
                crest,
                16.0,
                op_core::SymptomType::BonyPain,
                4,
                "Anterior tibial crest pressure",
            )
            .unwrap();
        state.suggest_relief_for_annotation(ann1).unwrap();
        let ann2 = state
            .add_annotation(
                lms.calf_belly,
                24.0,
                op_core::SymptomType::Slippage,
                2,
                "Mild distal slippage",
            )
            .unwrap();
        state
            .update_annotation(
                ann2,
                op_core::SymptomType::Slippage,
                2,
                24.0,
                op_core::ResolutionStatus::Improved,
                "Added 1mm shim plan".to_string(),
            )
            .unwrap();
        let hist = state
            .record_fit_history_entry("v1.2-relief", "Clinic follow-up relief")
            .unwrap();

        // 1. Directory .opproj round-trip
        let dir = std::env::temp_dir().join("op_ui_test_roundtrip_annotations_opproj");
        let _ = std::fs::remove_dir_all(&dir);
        native::save_opproj_dir(&dir, &state).unwrap();
        let loaded = native::load_opproj_dir(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(loaded.annotations.len(), state.annotations.len());
        for (got, exp) in loaded.annotations.iter().zip(&state.annotations) {
            assert_eq!(got.id, exp.id);
            assert_eq!(got.timestamp, exp.timestamp);
            assert!((got.position_mm - exp.position_mm).norm() < 1e-12);
            assert!((got.radius_mm - exp.radius_mm).abs() < 1e-12);
            assert_eq!(got.symptom, exp.symptom);
            assert_eq!(got.severity, exp.severity);
            assert_eq!(got.linked_modifier_id, exp.linked_modifier_id);
            assert_eq!(got.linked_export_version, exp.linked_export_version);
            assert_eq!(got.status, exp.status);
            assert_eq!(got.notes, exp.notes);
        }
        assert_eq!(loaded.fit_history, state.fit_history);
        assert_eq!(loaded.fit_history[0].id, hist.id);
        assert_eq!(
            loaded.annotations[0].linked_modifier_id,
            state.annotations[0].linked_modifier_id
        );
        assert_eq!(
            loaded.recipe.as_ref().unwrap().operations,
            state.recipe.as_ref().unwrap().operations
        );

        // 2. WASM ProjectSnapshot JSON round-trip
        let snap = to_snapshot(&state).unwrap();
        let json_bytes = serde_json::to_vec(&snap).unwrap();
        let decoded: ProjectSnapshot = serde_json::from_slice(&json_bytes).unwrap();
        let restored = from_snapshot(decoded).unwrap();
        assert_eq!(restored.annotations.len(), state.annotations.len());
        for (got, exp) in restored.annotations.iter().zip(&state.annotations) {
            assert_eq!(got.id, exp.id);
            assert_eq!(got.timestamp, exp.timestamp);
            assert!((got.position_mm - exp.position_mm).norm() < 1e-12);
            assert!((got.radius_mm - exp.radius_mm).abs() < 1e-12);
            assert_eq!(got.symptom, exp.symptom);
            assert_eq!(got.severity, exp.severity);
            assert_eq!(got.linked_modifier_id, exp.linked_modifier_id);
            assert_eq!(got.linked_export_version, exp.linked_export_version);
            assert_eq!(got.status, exp.status);
            assert_eq!(got.notes, exp.notes);
        }
        assert_eq!(restored.fit_history, state.fit_history);
        assert_eq!(
            restored.annotations[0].linked_modifier_id,
            state.annotations[0].linked_modifier_id
        );
        assert_eq!(
            restored.recipe.as_ref().unwrap().operations,
            state.recipe.as_ref().unwrap().operations
        );

        // 3. Backwards compatibility: Iteration 1 manifest JSON without annotations/fit_history.
        let mut raw_val = serde_json::to_value(&snap).unwrap();
        let man_obj = raw_val["manifest"].as_object_mut().unwrap();
        man_obj.remove("annotations");
        man_obj.remove("fit_history");
        let legacy_snap: ProjectSnapshot = serde_json::from_value(raw_val).unwrap();
        let legacy_restored = from_snapshot(legacy_snap).unwrap();
        assert!(legacy_restored.annotations.is_empty());
        assert!(legacy_restored.fit_history.is_empty());
    }
}
