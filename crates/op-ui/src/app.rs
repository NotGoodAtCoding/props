//! Dual-target `eframe::App` implementing the 4-step O&P clinician wizard.

use egui::{Color32, RichText};
use op_core::{OpError, ResolutionStatus, SymptomType, TriMesh};
use op_mfg::{LinerMaterialProfile, PigmentPolicy, SlicerTarget, SocketMaterialProfile};
use op_rectify::BrimTargetTopology;

#[cfg(not(target_arch = "wasm32"))]
use crate::jobs::{FeaJobPoll, FeaJobRunner};
use crate::jobs::{JobPoll, JobProgress, JobRunner, ShimKitJobRunner, ShimKitPoll};
use crate::project_io;
use crate::state::{
    ClinicianState, ComfortBrimSectorPreset, DeviceKind, LinerSkinOption, SplintMaterialOption,
    SplintPatternOption, SplintSideOption, WizardStep,
};
use crate::viewport::{symptom_color, HeatmapMode, ViewportState};

#[cfg(target_arch = "wasm32")]
use std::{cell::RefCell, rc::Rc};

#[cfg(target_arch = "wasm32")]
use crate::project_io::wasm::{BrowserUpload, UploadKind};

/// Primary `eframe`/`egui` application shell for native desktop and WASM presentation.
pub struct OpUiApp {
    pub state: ClinicianState,
    pub jobs: JobRunner,
    pub shim_jobs: ShimKitJobRunner,
    #[cfg(not(target_arch = "wasm32"))]
    pub fea_jobs: FeaJobRunner,
    pub viewport: ViewportState,
    pub last_progress: Option<JobProgress>,
    pub last_shim_progress: Option<JobProgress>,
    #[cfg(not(target_arch = "wasm32"))]
    pub last_fea_progress: Option<JobProgress>,
    pub last_job_summary: Option<String>,
    pub last_shim_summary: Option<String>,
    pub pending_symptom: SymptomType,
    pub pending_severity: u8,
    pub pending_radius_mm: f64,
    pub pending_pin_notes: String,
    pub fit_version_draft: String,
    pub fit_notes_draft: String,
    #[cfg(target_arch = "wasm32")]
    wasm_upload_inbox: Rc<RefCell<Option<op_core::OpResult<BrowserUpload>>>>,
}

impl Default for OpUiApp {
    fn default() -> Self {
        Self::new_headless()
    }
}

impl OpUiApp {
    /// Constructs the application from `eframe::CreationContext` (with clean clinical visuals).
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        let mut app = Self::new_headless();
        app.viewport.init_wgpu(cc);
        // Pre-load deterministic TT sample so browser/portfolio visitors see live anatomy immediately.
        if let Err(err) = app.state.load_sample(DeviceKind::Transtibial) {
            app.state.last_error = Some(err.to_string());
        }
        app.viewport.sync_from_state(&app.state);
        app
    }

    /// Constructs the application without requiring an active GPU/window context (for tests).
    pub fn new_headless() -> Self {
        Self {
            state: ClinicianState::new(),
            jobs: JobRunner::Idle,
            shim_jobs: ShimKitJobRunner::Idle,
            #[cfg(not(target_arch = "wasm32"))]
            fea_jobs: FeaJobRunner::Idle,
            viewport: ViewportState::new(),
            last_progress: None,
            last_shim_progress: None,
            #[cfg(not(target_arch = "wasm32"))]
            last_fea_progress: None,
            last_job_summary: None,
            last_shim_summary: None,
            pending_symptom: SymptomType::BonyPain,
            pending_severity: 3,
            pending_radius_mm: 18.0,
            pending_pin_notes: String::new(),
            fit_version_draft: "v1.0".to_string(),
            fit_notes_draft: String::new(),
            #[cfg(target_arch = "wasm32")]
            wasm_upload_inbox: Rc::new(RefCell::new(None)),
        }
    }

    fn set_error(&mut self, err: impl std::fmt::Display) {
        self.state.last_error = Some(err.to_string());
    }

    fn reset_active_jobs(&mut self) {
        self.jobs.cancel();
        self.last_progress = None;
        self.shim_jobs.cancel();
        self.last_shim_progress = None;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.fea_jobs.cancel();
            self.last_fea_progress = None;
        }
    }

    fn poll_async_inputs_and_jobs(&mut self, ctx: &egui::Context) {
        // 1. Poll active native worker thread or WASM time-sliced mesher.
        if self.jobs.is_running() {
            match self.jobs.poll() {
                JobPoll::Idle => {
                    self.last_progress = None;
                }
                JobPoll::Running(prog) => {
                    self.last_progress = Some(prog);
                    ctx.request_repaint();
                }
                JobPoll::Done(out) => {
                    self.last_progress = None;
                    self.state.last_splint_config = out.splint_config;
                    self.last_job_summary = Some(format!(
                        "Completed in {:.1} ms ({} slice(s)); {} {} tris{}",
                        out.elapsed_ms,
                        out.total_slices,
                        if self.state.params.device_kind == DeviceKind::UpperLimbSplint {
                            "splint"
                        } else {
                            "liner"
                        },
                        out.liner_mesh.faces.len(),
                        out.socket_mesh
                            .as_ref()
                            .map(|s| format!(", socket {} tris", s.faces.len()))
                            .unwrap_or_default()
                    ));
                    #[cfg(not(target_arch = "wasm32"))]
                    let store_res = self
                        .state
                        .set_verified_generated_meshes(out.liner_mesh, out.socket_mesh);
                    #[cfg(target_arch = "wasm32")]
                    let store_res = self
                        .state
                        .set_generated_meshes(out.liner_mesh, out.socket_mesh);
                    if let Err(err) = store_res {
                        self.set_error(err);
                    }
                }
                JobPoll::Failed(err) => {
                    self.last_progress = None;
                    self.set_error(err);
                }
            }
        }

        if self.shim_jobs.is_running() {
            match self.shim_jobs.poll() {
                ShimKitPoll::Idle => {
                    self.last_shim_progress = None;
                }
                ShimKitPoll::Running(prog) => {
                    self.last_shim_progress = Some(prog);
                    ctx.request_repaint();
                }
                ShimKitPoll::Done(out) => {
                    self.last_shim_progress = None;
                    self.last_shim_summary = Some(format!(
                        "1/2/3mm shim kit for '{}' ready in {:.1} ms ({} slice(s))",
                        out.region_label, out.elapsed_ms, out.total_slices
                    ));
                    if let Err(err) = self.state.set_generated_shim_kit(out) {
                        self.set_error(err);
                    }
                }
                ShimKitPoll::Failed(err) => {
                    self.last_shim_progress = None;
                    self.set_error(err);
                }
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        if self.fea_jobs.is_running() {
            match self.fea_jobs.poll() {
                FeaJobPoll::Idle => {
                    self.last_fea_progress = None;
                }
                FeaJobPoll::Running(prog) => {
                    self.last_fea_progress = Some(prog);
                    ctx.request_repaint();
                }
                FeaJobPoll::Done(out) => {
                    self.last_fea_progress = None;
                    self.state.apply_fea_result(out.summary, out.plan);
                }
                FeaJobPoll::Failed(err) => {
                    self.last_fea_progress = None;
                    self.set_error(err);
                }
            }
        }

        // 2. Poll drag-and-dropped STL / .opproj.json files across native & WASM.
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        for file in dropped {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let path = file.path();
                if path.is_dir() {
                    match project_io::native::load_opproj_dir(path) {
                        Ok(loaded) => {
                            self.state = loaded;
                            self.reset_active_jobs();
                        }
                        Err(err) => self.set_error(err),
                    }
                } else {
                    let name = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("scan.stl")
                        .to_string();
                    match file.bytes() {
                        Ok(bytes) => self.handle_uploaded_bytes(&name, &bytes),
                        Err(err) => self.set_error(err),
                    }
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                let filename = file
                    .path()
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("scan.stl")
                    .to_string();
                let kind = if filename.ends_with(".json") || filename.ends_with(".opproj.json") {
                    UploadKind::ProjectJson
                } else {
                    UploadKind::Stl
                };
                let inbox = Rc::clone(&self.wasm_upload_inbox);
                wasm_bindgen_futures::spawn_local(async move {
                    match file.bytes_async().await {
                        Ok(bytes) => {
                            *inbox.borrow_mut() = Some(Ok(BrowserUpload {
                                kind,
                                filename,
                                bytes,
                            }));
                        }
                        Err(err) => {
                            *inbox.borrow_mut() =
                                Some(Err(OpError::Io(std::io::Error::other(err))));
                        }
                    }
                });
            }
        }

        // 3. Poll WASM <input type="file"> upload inbox.
        #[cfg(target_arch = "wasm32")]
        {
            let pending = self.wasm_upload_inbox.borrow_mut().take();
            if let Some(res) = pending {
                match res {
                    Ok(upload) => match upload.kind {
                        UploadKind::Stl => {
                            match self.state.load_stl_bytes(&upload.filename, &upload.bytes) {
                                Ok(()) => {
                                    self.reset_active_jobs();
                                    self.last_job_summary = None;
                                }
                                Err(err) => self.set_error(err),
                            }
                        }
                        UploadKind::FollowupStl => {
                            match self
                                .state
                                .load_followup_stl_bytes(&upload.filename, &upload.bytes)
                            {
                                Ok(()) => {
                                    self.viewport.heatmap_mode = HeatmapMode::AtrophyDiff;
                                    self.viewport.heatmap_enabled = true;
                                    ctx.request_repaint();
                                }
                                Err(err) => self.set_error(err),
                            }
                        }
                        UploadKind::ProjectJson => {
                            match serde_json::from_slice::<project_io::ProjectSnapshot>(
                                &upload.bytes,
                            ) {
                                Ok(snap) => match project_io::from_snapshot(snap) {
                                    Ok(loaded) => {
                                        self.state = loaded;
                                        self.reset_active_jobs();
                                    }
                                    Err(err) => self.set_error(err),
                                },
                                Err(err) => self.set_error(err),
                            }
                        }
                    },
                    Err(err) => self.set_error(err),
                }
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn handle_uploaded_bytes(&mut self, filename: &str, bytes: &[u8]) {
        if filename.ends_with(".json") || filename.ends_with(".opproj.json") {
            match serde_json::from_slice::<project_io::ProjectSnapshot>(bytes)
                .map_err(OpError::from)
                .and_then(project_io::from_snapshot)
            {
                Ok(loaded) => {
                    self.state = loaded;
                    self.reset_active_jobs();
                }
                Err(err) => self.set_error(err),
            }
        } else {
            match self.state.load_stl_bytes(filename, bytes) {
                Ok(()) => {
                    self.reset_active_jobs();
                    self.last_job_summary = None;
                }
                Err(err) => self.set_error(err),
            }
        }
    }

    fn draw_top_bar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("top_wizard_bar").show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.heading("O&P CAD/CAM Clinician Workstation");
                ui.separator();
                #[cfg(not(target_arch = "wasm32"))]
                ui.label(
                    RichText::new("Native Desktop (JIT + Rayon)")
                        .small()
                        .color(Color32::LIGHT_GREEN),
                );
                #[cfg(target_arch = "wasm32")]
                ui.label(
                    RichText::new("WASM Preview (VM Time-Sliced <= 8 ms/frame)")
                        .small()
                        .color(Color32::LIGHT_BLUE),
                );

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        if ui.button("Open .opproj").clicked() {
                            if let Some(dir) = project_io::native::pick_open_opproj_dir() {
                                match project_io::native::load_opproj_dir(&dir) {
                                    Ok(loaded) => {
                                        self.state = loaded;
                                        self.reset_active_jobs();
                                    }
                                    Err(err) => self.set_error(err),
                                }
                            }
                        }
                        if ui.button("Save .opproj").clicked() {
                            if let Some(target) =
                                project_io::native::pick_save_opproj_dir(&self.state.project_name)
                            {
                                match project_io::native::save_opproj_dir(&target, &self.state) {
                                    Ok(()) => {
                                        self.state.status_message =
                                            format!("Saved project to {}", target.display());
                                        self.state.last_error = None;
                                    }
                                    Err(err) => self.set_error(err),
                                }
                            }
                        }
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        if ui.button("Load .opproj.json").clicked() {
                            if let Err(err) = project_io::wasm::trigger_upload(
                                ".json,.opproj.json",
                                UploadKind::ProjectJson,
                                Rc::clone(&self.wasm_upload_inbox),
                            ) {
                                self.set_error(err);
                            }
                        }
                        if ui.button("Save .opproj.json").clicked() {
                            match project_io::to_snapshot(&self.state)
                                .and_then(|s| serde_json::to_vec_pretty(&s).map_err(OpError::from))
                            {
                                Ok(bytes) => {
                                    let fname = format!("{}.opproj.json", self.state.project_name);
                                    if let Err(err) = project_io::wasm::trigger_download(
                                        &fname,
                                        "application/json",
                                        &bytes,
                                    ) {
                                        self.set_error(err);
                                    }
                                }
                                Err(err) => self.set_error(err),
                            }
                        }
                    }
                });
            });

            ui.separator();
            ui.horizontal_wrapped(|ui| {
                for step in WizardStep::all() {
                    let is_current = self.state.step == step;
                    let can_enter = self.state.can_go_to(step).is_ok();
                    let label = if is_current {
                        RichText::new(step.title()).strong()
                    } else {
                        RichText::new(step.short_label())
                    };
                    let resp = ui.add_enabled(
                        can_enter || is_current,
                        egui::Button::selectable(is_current, label),
                    );
                    if resp.clicked() && !is_current {
                        if let Err(err) = self.state.go_to_step(step) {
                            self.set_error(err);
                        }
                    }
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let can_next = self
                        .state
                        .step
                        .next()
                        .is_some_and(|n| self.state.can_go_to(n).is_ok());
                    if ui
                        .add_enabled(can_next, egui::Button::new("Next ->"))
                        .clicked()
                    {
                        if let Err(err) = self.state.advance_step() {
                            self.set_error(err);
                        }
                    }

                    let can_prev = self.state.step.prev().is_some();
                    if ui
                        .add_enabled(can_prev, egui::Button::new("<- Back"))
                        .clicked()
                    {
                        if let Err(err) = self.state.previous_step() {
                            self.set_error(err);
                        }
                    }
                });
            });
            ui.add_space(2.0);
        });
    }

    fn draw_bottom_bar(&self, ui: &mut egui::Ui) {
        egui::Panel::bottom("status_bar").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                if let Some(ref err) = self.state.last_error {
                    ui.colored_label(Color32::LIGHT_RED, format!("Error: {err}"));
                } else {
                    ui.label(&self.state.status_message);
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let liner_info = self
                        .state
                        .liner_mesh
                        .as_ref()
                        .map(|m| format!("Liner: {} tris", m.faces.len()))
                        .unwrap_or_else(|| "Liner: --".to_string());
                    let scan_info = self
                        .state
                        .canonical_mesh
                        .as_ref()
                        .map(|m| format!("Scan: {} tris", m.faces.len()))
                        .unwrap_or_else(|| "Scan: --".to_string());
                    ui.small(format!("{scan_info} | {liner_info}"));
                });
            });
        });
    }

    fn draw_left_panel(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("wizard_controls")
            .default_size(390.0)
            .min_size(320.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading(self.state.step.title());
                    ui.separator();
                    match self.state.step {
                        WizardStep::ImportAndAlign => self.draw_step_import(ui),
                        WizardStep::Rectify => self.draw_step_rectify(ui),
                        WizardStep::LinerAndLattice => self.draw_step_lattice(ui),
                        WizardStep::ExportToSlicer => self.draw_step_export(ui),
                    }
                    if self.state.canonical_mesh.is_some() {
                        ui.add_space(8.0);
                        ui.separator();
                        self.draw_atrophy_diff_section(ui);
                        ui.add_space(6.0);
                        self.draw_pain_map_section(ui);
                        ui.add_space(6.0);
                        self.draw_fit_history_section(ui);
                    }
                });
            });
    }

    fn draw_step_import(&mut self, ui: &mut egui::Ui) {
        ui.label("Project Name:");
        ui.text_edit_singleline(&mut self.state.project_name);
        ui.add_space(6.0);

        ui.label(RichText::new("Load Procedural Clinical Sample").strong());
        ui.horizontal_wrapped(|ui| {
            for dev in DeviceKind::all() {
                if ui.button(dev.label()).clicked() {
                    match self.state.load_sample(dev) {
                        Ok(()) => {
                            self.reset_active_jobs();
                            self.last_job_summary = None;
                            self.last_shim_summary = None;
                        }
                        Err(err) => self.set_error(err),
                    }
                }
            }
        });
        if self.state.params.device_kind == DeviceKind::UpperLimbSplint {
            ui.horizontal(|ui| {
                ui.label("Splint Side:");
                let mut side_changed = false;
                side_changed |= ui
                    .radio_value(
                        &mut self.state.params.splint.side,
                        SplintSideOption::Left,
                        SplintSideOption::Left.label(),
                    )
                    .changed();
                side_changed |= ui
                    .radio_value(
                        &mut self.state.params.splint.side,
                        SplintSideOption::Right,
                        SplintSideOption::Right.label(),
                    )
                    .changed();
                if side_changed {
                    match self.state.load_sample(DeviceKind::UpperLimbSplint) {
                        Ok(()) => {
                            self.reset_active_jobs();
                            self.last_job_summary = None;
                        }
                        Err(err) => self.set_error(err),
                    }
                }
            });
        }
        ui.add_space(6.0);

        ui.label(RichText::new("Import STL Scan").strong());
        #[cfg(not(target_arch = "wasm32"))]
        {
            if ui.button("Browse .STL File...").clicked() {
                if let Some(path) = project_io::native::pick_open_stl() {
                    match std::fs::read(&path) {
                        Ok(bytes) => {
                            let name = path
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("scan.stl");
                            match self.state.load_stl_bytes(name, &bytes) {
                                Ok(()) => {
                                    self.reset_active_jobs();
                                    self.last_job_summary = None;
                                }
                                Err(err) => self.set_error(err),
                            }
                        }
                        Err(err) => self.set_error(err),
                    }
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            if ui.button("Upload .STL File...").clicked() {
                if let Err(err) = project_io::wasm::trigger_upload(
                    ".stl,.STL",
                    UploadKind::Stl,
                    Rc::clone(&self.wasm_upload_inbox),
                ) {
                    self.set_error(err);
                }
            }
        }
        ui.small("Tip: You can also drag and drop a .stl or .opproj.json file into this window.");
        ui.add_space(8.0);

        if let Some(ref qa) = self.state.qa_report {
            ui.separator();
            ui.label(RichText::new("Chairside Scan QA Report").strong());
            let status_color = if qa.status == "PASS" {
                Color32::LIGHT_GREEN
            } else {
                Color32::YELLOW
            };
            ui.colored_label(status_color, format!("Status: {}", qa.status));
            ui.label(format!(
                "Floaters removed: {} | Cuff loops: {} | Tear loops: {}",
                qa.floater_components_removed, qa.proximal_cuff_loops, qa.internal_tear_loops
            ));
            ui.label(format!(
                "Seam step: {:.3} mm | 20 mm girth slices: {}",
                qa.seam_step_score_mm,
                qa.slices.len()
            ));
            if !qa.warnings.is_empty() {
                for w in &qa.warnings {
                    ui.colored_label(Color32::YELLOW, format!("Warning: {w}"));
                }
            }
            if !qa.errors.is_empty() {
                for e in &qa.errors {
                    ui.colored_label(Color32::LIGHT_RED, format!("Error: {e}"));
                }
            }
        }
    }

    fn draw_step_rectify(&mut self, ui: &mut egui::Ui) {
        let mut changed = false;
        let is_splint = self.state.params.device_kind == DeviceKind::UpperLimbSplint;
        if is_splint {
            ui.small("Upper-limb forearm scan preserves 1:1 anatomical wrist/thumb geometry; Pain & Redness pins still apply local non-destructive relief.");
        } else {
            let mut thickness = self.state.params.liner_thickness_mm;
            if ui
                .add(
                    egui::Slider::new(&mut thickness, 3.0..=12.0)
                        .text("Liner Thickness (mm)")
                        .step_by(0.5),
                )
                .changed()
            {
                self.state.params.liner_thickness_mm = thickness;
                changed = true;
            }
        }

        if let Some(ref mut rec) = self.state.recipe {
            if ui
                .add(
                    egui::Slider::new(&mut rec.scale_factor, 0.90..=1.10)
                        .text("Global Volume Scale")
                        .step_by(0.005),
                )
                .changed()
            {
                changed = true;
            }
            if !is_splint {
                let mut flex = rec.alignment_f64("flexion_deg", 5.0);
                let mut add = rec.alignment_f64("adduction_deg", 5.0);
                if ui
                    .add(
                        egui::Slider::new(&mut flex, -5.0..=20.0)
                            .text("Socket Flexion (deg)")
                            .step_by(0.5),
                    )
                    .changed()
                {
                    rec.alignment
                        .insert("flexion_deg".to_string(), serde_json::Value::from(flex));
                    changed = true;
                }
                if ui
                    .add(
                        egui::Slider::new(&mut add, -10.0..=15.0)
                            .text("Socket Adduction (deg)")
                            .step_by(0.5),
                    )
                    .changed()
                {
                    rec.alignment
                        .insert("adduction_deg".to_string(), serde_json::Value::from(add));
                    changed = true;
                }
            }
            ui.small(format!(
                "Recipe ops: {} | Scan SHA: {}",
                rec.operations.len(),
                &rec.scan_sha256[..rec.scan_sha256.len().min(12)]
            ));
        }

        if changed {
            self.state.invalidate_rectification();
            self.reset_active_jobs();
            self.last_job_summary = None;
        }

        ui.add_space(8.0);
        if ui
            .button("Apply Rectification & Build Coupled SDFs")
            .clicked()
        {
            if let Err(err) = self.state.apply_rectification() {
                self.set_error(err);
            }
        }

        if let Some(ref rect) = self.state.rectification {
            let min_d = rect
                .relief_field_mm
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let max_d = rect
                .relief_field_mm
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            ui.separator();
            ui.colored_label(Color32::LIGHT_GREEN, "Coupled BVH SDFs ready.");
            if min_d.is_finite() && max_d.is_finite() {
                ui.label(format!(
                    "Surface relief delta range: [{min_d:.2}, {max_d:.2}] mm"
                ));
            }
            if let Some(ref base) = self.state.baseline_recipe {
                if let Some(ref cur) = self.state.recipe {
                    let diff = op_rectify::diff_recipes(base, cur);
                    ui.small(format!("Recipe diff vs intake baseline: {} change(s)", diff.len()));
                }
            }
        }
    }

    fn draw_step_lattice(&mut self, ui: &mut egui::Ui) {
        let mut lattice_changed = false;
        let is_splint = self.state.params.device_kind == DeviceKind::UpperLimbSplint;
        let is_prosthetic = matches!(
            self.state.params.device_kind,
            DeviceKind::Transtibial | DeviceKind::Transfemoral
        );

        if is_splint {
            ui.label(RichText::new("Open-Lattice Upper-Limb Splint Controls").strong());
            ui.horizontal(|ui| {
                ui.label("Laterality:");
                let mut side_changed = false;
                side_changed |= ui
                    .radio_value(
                        &mut self.state.params.splint.side,
                        SplintSideOption::Left,
                        SplintSideOption::Left.label(),
                    )
                    .changed();
                side_changed |= ui
                    .radio_value(
                        &mut self.state.params.splint.side,
                        SplintSideOption::Right,
                        SplintSideOption::Right.label(),
                    )
                    .changed();
                if side_changed {
                    if self.state.landmarks.contains_key("thumb_webspace") {
                        match self
                            .state
                            .load_sample(DeviceKind::UpperLimbSplint)
                            .and_then(|()| self.state.apply_rectification())
                            .and_then(|()| self.state.go_to_step(WizardStep::LinerAndLattice))
                        {
                            Ok(()) => {
                                self.reset_active_jobs();
                                self.last_job_summary = None;
                            }
                            Err(err) => self.set_error(err),
                        }
                    } else {
                        lattice_changed = true;
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label("Polymer:");
                lattice_changed |= ui
                    .radio_value(
                        &mut self.state.params.splint.material,
                        SplintMaterialOption::Petg,
                        SplintMaterialOption::Petg.label(),
                    )
                    .changed();
                lattice_changed |= ui
                    .radio_value(
                        &mut self.state.params.splint.material,
                        SplintMaterialOption::Tpu95A,
                        SplintMaterialOption::Tpu95A.label(),
                    )
                    .changed();
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Lattice:");
                let mut pattern_changed = ui
                    .radio_value(
                        &mut self.state.params.splint.pattern,
                        SplintPatternOption::DiamondVoronoi,
                        SplintPatternOption::DiamondVoronoi.label(),
                    )
                    .changed();
                pattern_changed |= ui
                    .radio_value(
                        &mut self.state.params.splint.pattern,
                        SplintPatternOption::Gyroid,
                        SplintPatternOption::Gyroid.label(),
                    )
                    .changed();
                if pattern_changed {
                    self.state.params.splint.relative_density =
                        self.state.params.splint.pattern.default_relative_density();
                }
                lattice_changed |= pattern_changed;
            });
            lattice_changed |= ui
                .add(
                    egui::Slider::new(&mut self.state.params.splint.wall_thickness_mm, 3.0..=4.0)
                        .text("Shell Thickness (mm)")
                        .step_by(0.1),
                )
                .changed();
            lattice_changed |= ui
                .add(
                    egui::Slider::new(
                        &mut self.state.params.splint.inner_clearance_mm,
                        0.0..=2.0,
                    )
                    .text("Skin Clearance (mm)")
                    .step_by(0.1),
                )
                .changed();
            lattice_changed |= ui
                .add(
                    egui::Slider::new(&mut self.state.params.splint.rim_width_mm, 2.0..=12.0)
                        .text("Solid Trimline Rim (mm)")
                        .step_by(0.5),
                )
                .changed();
            lattice_changed |= ui
                .add(
                    egui::Slider::new(&mut self.state.params.splint.cell_size_mm, 6.0..=28.0)
                        .text("Open-Cell Pitch (mm)")
                        .step_by(1.0),
                )
                .changed();
            lattice_changed |= ui
                .add(
                    egui::Slider::new(&mut self.state.params.splint.relative_density, 0.25..=0.65)
                        .text("Solid Strut Fraction")
                        .step_by(0.02),
                )
                .changed();
            ui.small("Includes <= 45 deg Gothic-arch thumb cutout & vertical 25 x 3.5 mm Velcro strap slots.");
        } else {
            ui.label(RichText::new("Clinical Liner Controls").strong());
            lattice_changed |= ui
                .add(
                    egui::Slider::new(&mut self.state.params.bony_relief_softness, 0.0..=1.0)
                        .text("Bony Relief Softness")
                        .step_by(0.05),
                )
                .changed();
            lattice_changed |= ui
                .add(
                    egui::Slider::new(
                        &mut self.state.params.volume_swing_accommodation,
                        0.0..=1.0,
                    )
                    .text("Volume-Swing Accommodation")
                    .step_by(0.05),
                )
                .changed();

            ui.add_space(4.0);
            ui.label("Hygiene Skin Mode:");
            ui.horizontal(|ui| {
                lattice_changed |= ui
                    .radio_value(
                        &mut self.state.params.liner_skin_mode,
                        LinerSkinOption::WashableOpenCell,
                        LinerSkinOption::WashableOpenCell.label(),
                    )
                    .changed();
                lattice_changed |= ui
                    .radio_value(
                        &mut self.state.params.liner_skin_mode,
                        LinerSkinOption::SoftSkin,
                        LinerSkinOption::SoftSkin.label(),
                    )
                    .changed();
            });

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label("Nozzle Size:");
                for preset in [0.4, 0.6, 0.8] {
                    lattice_changed |= ui
                        .selectable_value(
                            &mut self.state.params.nozzle_mm,
                            preset,
                            format!("{preset:.1} mm"),
                        )
                        .changed();
                }
            });
            lattice_changed |= ui
                .add(
                    egui::Slider::new(&mut self.state.params.nozzle_mm, 0.25..=1.2)
                        .text("Custom Nozzle (mm)")
                        .step_by(0.05),
                )
                .changed();

            let is_afo = self.state.params.device_kind == DeviceKind::Afo;
            let socket_label = if is_afo {
                "Synthesize Coupled Rigid AFO Outer Shell"
            } else {
                "Synthesize Coupled Rigid Outer Socket"
            };
            let wall_label = if is_afo {
                "Rigid AFO Shell Wall (mm)"
            } else {
                "Rigid Socket Wall (mm)"
            };

            ui.add_space(4.0);
            lattice_changed |= ui
                .checkbox(&mut self.state.params.include_rigid_socket, socket_label)
                .changed();
            if self.state.params.include_rigid_socket {
                lattice_changed |= ui
                    .add(
                        egui::Slider::new(&mut self.state.params.socket_wall_mm, 3.5..=8.0)
                            .text(wall_label)
                            .step_by(0.25),
                    )
                    .changed();
            }

            if is_prosthetic {
                ui.add_space(6.0);
                egui::CollapsingHeader::new(
                    RichText::new("Multi-Posture Comfort Brim (<= 42 deg)").strong(),
                )
                .id_salt("comfort_brim_controls")
                .default_open(true)
                .show(ui, |ui| {
                    lattice_changed |= ui
                        .checkbox(
                            &mut self.state.params.comfort_brim_enabled,
                            "Enable Soft Flared Comfort Brim",
                        )
                        .changed();
                    if self.state.params.comfort_brim_enabled {
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Flexion Sector:");
                            for preset in ComfortBrimSectorPreset::all() {
                                lattice_changed |= ui
                                    .selectable_value(
                                        &mut self.state.params.comfort_brim_sector,
                                        preset,
                                        preset.label(),
                                    )
                                    .changed();
                            }
                        });
                        lattice_changed |= ui
                            .add(
                                egui::Slider::new(
                                    &mut self.state.params.comfort_brim.transition_band_mm,
                                    20.0..=30.0,
                                )
                                .text("Transition Band (mm)")
                                .step_by(0.5),
                            )
                            .changed();
                        lattice_changed |= ui
                            .add(
                                egui::Slider::new(
                                    &mut self.state.params.comfort_brim.flare_mm,
                                    1.5..=3.0,
                                )
                                .text("Outward Brim Flare (mm)")
                                .step_by(0.1),
                            )
                            .changed();
                        lattice_changed |= ui
                            .add(
                                egui::Slider::new(
                                    &mut self.state.params.comfort_brim.min_density,
                                    0.15..=0.30,
                                )
                                .text("Proximal Edge Min Density")
                                .step_by(0.01),
                            )
                            .changed();
                        ui.horizontal(|ui| {
                            ui.label("Brim Topology:");
                            lattice_changed |= ui
                                .radio_value(
                                    &mut self.state.params.comfort_brim.target_topology,
                                    BrimTargetTopology::ReEntrantAuxetic,
                                    "Re-Entrant Auxetic",
                                )
                                .changed();
                            lattice_changed |= ui
                                .radio_value(
                                    &mut self.state.params.comfort_brim.target_topology,
                                    BrimTargetTopology::Gyroid,
                                    "Gyroid",
                                )
                                .changed();
                        });
                    }
                });
            }
        }

        ui.add_space(6.0);
        egui::CollapsingHeader::new("Advanced")
            .default_open(false)
            .show(ui, |ui| {
                let adv = &mut self.state.params.advanced;
                lattice_changed |= ui
                    .add(
                        egui::Slider::new(&mut adv.native_voxel_mm, 0.35..=2.5)
                            .text("Native Mesher Voxel (mm)")
                            .step_by(0.05),
                    )
                    .changed();
                lattice_changed |= ui
                    .add(
                        egui::Slider::new(&mut adv.wasm_preview_voxel_mm, 1.2..=3.5)
                            .text("WASM Preview Voxel (mm)")
                            .step_by(0.1),
                    )
                    .changed();
                lattice_changed |= ui
                    .add(
                        egui::Slider::new(&mut adv.sdf_grid_pitch_mm, 1.0..=4.0)
                            .text("SdfGrid Mipmap Pitch (mm)")
                            .step_by(0.25),
                    )
                    .changed();
                lattice_changed |= ui
                    .add(
                        egui::Slider::new(&mut adv.gyroid_cell_mm, 12.0..=36.0)
                            .text("Gyroid Cell Size (mm)")
                            .step_by(1.0),
                    )
                    .changed();
                lattice_changed |= ui
                    .add(
                        egui::Slider::new(&mut adv.diamond_cell_mm, 8.0..=24.0)
                            .text("Offset Diamond Cell (mm)")
                            .step_by(1.0),
                    )
                    .changed();
                lattice_changed |= ui
                    .add(
                        egui::Slider::new(&mut adv.auxetic_cell_mm, 8.0..=20.0)
                            .text("Auxetic Cell Size (mm)")
                            .step_by(1.0),
                    )
                    .changed();
                lattice_changed |= ui
                    .add(
                        egui::Slider::new(&mut adv.frame_budget_ms, 1.0..=8.0)
                            .text("WASM Frame Budget (ms <= 8)")
                            .step_by(0.5),
                    )
                    .changed();
                lattice_changed |= ui
                    .add(
                        egui::Slider::new(&mut adv.wasm_cells_per_slice, 1..=32)
                            .text("Cells / Time Slice"),
                    )
                    .changed();
                ui.horizontal(|ui| {
                    ui.label("Deterministic Seed:");
                    lattice_changed |= ui.add(egui::DragValue::new(&mut adv.seed).speed(1)).changed();
                });
            });
        if lattice_changed {
            self.state.invalidate_lattice();
        }

        if is_prosthetic {
            ui.add_space(8.0);
            ui.separator();
            ui.label(RichText::new("Biomechanical FEA Optimization").strong());
            #[cfg(not(target_arch = "wasm32"))]
            {
                if !self.fea_jobs.is_running() {
                    let can_run_fea = !self.jobs.is_running();
                    if ui
                        .add_enabled(can_run_fea, egui::Button::new("Run Full Biomechanical FEA"))
                        .clicked()
                    {
                        match self.state.build_fea_job_input() {
                            Ok(input) => {
                                if let Err(err) = self.fea_jobs.start(input) {
                                    self.set_error(err);
                                } else {
                                    self.state.last_error = None;
                                    self.state.status_message =
                                        "Running 3D biomechanical FEA (Stance, -5%, +5%)..."
                                            .to_string();
                                }
                            }
                            Err(err) => self.set_error(err),
                        }
                    }
                } else {
                    if let Some(ref prog) = self.last_fea_progress {
                        ui.label(RichText::new(&prog.phase).strong());
                        ui.add(
                            egui::ProgressBar::new(prog.fraction)
                                .show_percentage()
                                .animate(true),
                        );
                        ui.small(&prog.detail);
                    } else {
                        ui.add(egui::ProgressBar::new(0.1).animate(true));
                    }
                    if ui.button("Cancel FEA").clicked() {
                        self.fea_jobs.cancel();
                        self.last_fea_progress = None;
                        self.state.status_message = "Biomechanical FEA cancelled.".to_string();
                    }
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                ui.small(
                    "Browser WASM uses instant heuristic pressure fields. Full Neo-Hookean FEA solving is available on native desktop.",
                );
                if self.state.fea_summary.is_none()
                    && ui.button("Load Pre-Computed TT FEA Demo").clicked()
                {
                    self.state.load_precomputed_fea_demo();
                }
            }

            if let Some(ref fea) = self.state.fea_summary {
                ui.add_space(4.0);
                let badge_color = if fea.is_precomputed_demo {
                    Color32::LIGHT_BLUE
                } else {
                    Color32::LIGHT_GREEN
                };
                ui.colored_label(badge_color, &fea.source_label);
                ui.label(format!(
                    "Stance peak: {:.4} -> {:.4} MPa (-{:.1}%)",
                    fea.baseline_peak_pressure_mpa,
                    fea.optimized_peak_pressure_mpa,
                    fea.peak_pressure_reduction_pct
                ));
                let crest_delta_pct = if fea.baseline_crest_pressure_mpa > 1e-9 {
                    (fea.optimized_crest_pressure_mpa - fea.baseline_crest_pressure_mpa)
                        / fea.baseline_crest_pressure_mpa
                        * 100.0
                } else {
                    0.0
                };
                ui.label(format!(
                    "Tibial crest peak: {:.4} -> {:.4} MPa ({:+.1}%)",
                    fea.baseline_crest_pressure_mpa,
                    fea.optimized_crest_pressure_mpa,
                    crest_delta_pct
                ));
                if fea.baseline_gain_fibular_pressure_mpa > 0.0 {
                    let fib_delta_pct = (fea.optimized_gain_fibular_pressure_mpa
                        - fea.baseline_gain_fibular_pressure_mpa)
                        / fea.baseline_gain_fibular_pressure_mpa
                        * 100.0;
                    ui.label(format!(
                        "+5% swelling fibular head: {:.4} -> {:.4} MPa ({:+.1}%)",
                        fea.baseline_gain_fibular_pressure_mpa,
                        fea.optimized_gain_fibular_pressure_mpa,
                        fib_delta_pct
                    ));
                }
                ui.small(format!(
                    "Mesh: {} nodes, {} tets | Solve: {:.2} s",
                    fea.node_count, fea.element_count, fea.solve_time_secs
                ));
            }
        }

        ui.add_space(8.0);
        if !self.jobs.is_running() {
            let gen_label = match self.state.params.device_kind {
                DeviceKind::UpperLimbSplint => "Generate Open-Lattice Splint",
                DeviceKind::Afo => {
                    if self.state.params.include_rigid_socket {
                        "Generate AFO Liner & Shell"
                    } else {
                        "Generate AFO Liner"
                    }
                }
                DeviceKind::Transtibial | DeviceKind::Transfemoral => "Generate Liner & Socket",
            };
            if ui.button(gen_label).clicked() {
                match self.state.build_lattice_job_input() {
                    Ok(input) => {
                        if let Err(err) = self.jobs.start(input) {
                            self.set_error(err);
                        } else {
                            self.state.last_error = None;
                            self.state.status_message = "Meshing job running...".to_string();
                        }
                    }
                    Err(err) => self.set_error(err),
                }
            }
        } else {
            if let Some(ref prog) = self.last_progress {
                ui.label(RichText::new(&prog.phase).strong());
                ui.add(
                    egui::ProgressBar::new(prog.fraction)
                        .show_percentage()
                        .animate(true),
                );
                ui.small(&prog.detail);
            } else {
                ui.add(egui::ProgressBar::new(0.1).animate(true));
            }
            if ui.button("Cancel Job").clicked() {
                self.jobs.cancel();
                self.last_progress = None;
                self.state.status_message = "Meshing job cancelled.".to_string();
            }
        }

        if let Some(ref summary) = self.last_job_summary {
            ui.add_space(4.0);
            ui.colored_label(Color32::LIGHT_GREEN, summary);
        }

        if is_prosthetic {
            ui.add_space(8.0);
            ui.separator();
            self.draw_shim_kit_section(ui);
        }
    }

    fn draw_shim_kit_section(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new(RichText::new("Targeted Snap-In Volume Shim Kit (1/2/3 mm)").strong())
            .id_salt("volume_shim_kit_section")
            .default_open(!self.state.pending_shim_regions.is_empty() || self.state.shim_kit_summary.is_some())
            .show(ui, |ui| {
                if self.state.pending_shim_regions.is_empty() {
                    ui.small(
                        "No shim regions queued yet. Run Atrophy Diff -> Generate Compensating Shims or pin Slippage -> Suggest Relief.",
                    );
                } else {
                    ui.small("Select queued target patch (from M5 Atrophy Diff or M6 Slippage):");
                    for (idx, region) in self.state.pending_shim_regions.iter().enumerate() {
                        ui.radio_value(
                            &mut self.state.selected_shim_region_idx,
                            idx,
                            format!(
                                "{} (r={:.0} mm, min {:+.2} mm)",
                                region.label, region.radius_mm, region.min_dev_mm
                            ),
                        );
                    }
                    if ui
                        .checkbox(
                            &mut self.state.attach_shim_detents_to_liner,
                            "Cut matching +0.30 mm alignment detents on outer liner",
                        )
                        .changed()
                    {
                        self.state.invalidate_lattice();
                    }

                    ui.add_space(4.0);
                    if !self.shim_jobs.is_running() {
                        if ui.button("Generate 1/2/3 mm Snap-In Shim Kit").clicked() {
                            match self.state.build_shim_kit_input() {
                                Ok(input) => {
                                    if let Err(err) = self.shim_jobs.start(input) {
                                        self.set_error(err);
                                    } else {
                                        self.state.last_error = None;
                                        self.state.status_message =
                                            "Synthesizing embossed 1mm/2mm/3mm snap-in shim kit..."
                                                .to_string();
                                    }
                                }
                                Err(err) => self.set_error(err),
                            }
                        }
                    } else {
                        if let Some(ref prog) = self.last_shim_progress {
                            ui.label(RichText::new(&prog.phase).strong());
                            ui.add(
                                egui::ProgressBar::new(prog.fraction)
                                    .show_percentage()
                                    .animate(true),
                            );
                            ui.small(&prog.detail);
                        } else {
                            ui.add(egui::ProgressBar::new(0.1).animate(true));
                        }
                        if ui.button("Cancel Shim Kit").clicked() {
                            self.shim_jobs.cancel();
                            self.last_shim_progress = None;
                            self.state.status_message = "Shim kit job cancelled.".to_string();
                        }
                    }
                }

                if let Some(ref summary) = self.last_shim_summary {
                    ui.small(summary);
                }

                if let Some(ref kit) = self.state.shim_kit_summary {
                    ui.add_space(4.0);
                    let col = if kit.dfm_passed {
                        Color32::LIGHT_GREEN
                    } else {
                        Color32::LIGHT_RED
                    };
                    ui.colored_label(
                        col,
                        format!(
                            "Shim Kit {}: arc {:.1} deg | area {:.0} mm^2 | labels {:?}",
                            if kit.dfm_passed { "DFM PASS" } else { "DFM FAIL" },
                            kit.subtended_arc_deg,
                            kit.surface_area_mm2,
                            kit.embossed_labels
                        ),
                    );
                    if let Some(plate_bytes) = self.state.shim_plate_3mf.clone() {
                        if ui
                            .button("Export patient_shim_kit_plate.3mf (1/2/3 mm)")
                            .clicked()
                        {
                            self.export_bytes(
                                "patient_shim_kit_plate.3mf",
                                "application/vnd.ms-package.3dmanufacturing-3dmodel+xml",
                                &plate_bytes,
                            );
                        }
                    }
                }
            });
    }

    fn draw_step_export(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("Slicer & Filament Profiles").strong());
        let mut export_changed = false;
        let is_splint = self.state.params.device_kind == DeviceKind::UpperLimbSplint;
        let is_prosthetic = matches!(
            self.state.params.device_kind,
            DeviceKind::Transtibial | DeviceKind::Transfemoral
        );

        ui.horizontal(|ui| {
            ui.label("Slicer:");
            export_changed |= ui
                .radio_value(
                    &mut self.state.params.slicer_target,
                    SlicerTarget::OrcaSlicer,
                    "OrcaSlicer",
                )
                .changed();
            export_changed |= ui
                .radio_value(
                    &mut self.state.params.slicer_target,
                    SlicerTarget::PrusaSlicer,
                    "PrusaSlicer",
                )
                .changed();
        });

        if is_splint {
            ui.horizontal(|ui| {
                ui.label("Splint:");
                export_changed |= ui
                    .radio_value(
                        &mut self.state.params.splint.material,
                        SplintMaterialOption::Petg,
                        "PETG",
                    )
                    .changed();
                export_changed |= ui
                    .radio_value(
                        &mut self.state.params.splint.material,
                        SplintMaterialOption::Tpu95A,
                        "TPU 95A",
                    )
                    .changed();
            });
        } else {
            ui.horizontal(|ui| {
                ui.label("Liner:");
                export_changed |= ui
                    .radio_value(
                        &mut self.state.params.liner_material,
                        LinerMaterialProfile::Tpu85A,
                        "TPU 85A",
                    )
                    .changed();
                export_changed |= ui
                    .radio_value(
                        &mut self.state.params.liner_material,
                        LinerMaterialProfile::Tpu95A,
                        "TPU 95A",
                    )
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label("Socket:");
                export_changed |= ui
                    .radio_value(
                        &mut self.state.params.socket_material,
                        SocketMaterialProfile::Petg,
                        "PETG",
                    )
                    .changed();
                export_changed |= ui
                    .radio_value(
                        &mut self.state.params.socket_material,
                        SocketMaterialProfile::PaCf,
                        "PA-CF",
                    )
                    .changed();
            });
        }

        ui.add_space(4.0);
        ui.label("Skin-Contact Biocompatibility Policy:");
        ui.horizontal_wrapped(|ui| {
            export_changed |= ui
                .radio_value(
                    &mut self.state.params.liner_pigment_policy,
                    PigmentPolicy::UndyedNatural,
                    "Undyed Natural (ISO 10993-5/-10)",
                )
                .changed();
            export_changed |= ui
                .radio_value(
                    &mut self.state.params.liner_pigment_policy,
                    PigmentPolicy::Pigmented,
                    "Pigmented Filament",
                )
                .changed();
        });
        if self.state.params.liner_pigment_policy == PigmentPolicy::Pigmented {
            ui.colored_label(
                Color32::YELLOW,
                "Warning: Pigmented filament omits ISO 10993-5/-10 undyed skin-safe certification.",
            );
        }

        if export_changed {
            self.state.invalidate_export();
            if let Err(err) = self.state.refresh_shim_plate_export() {
                self.set_error(err);
            }
        }

        if !is_splint {
            ui.add_space(6.0);
            ui.label(RichText::new("Sparse Hygiene & Flushability Gate").strong());
            if let Some(ref rep) = self.state.flushability_report {
                ui.colored_label(
                    Color32::LIGHT_GREEN,
                    format!(
                        "PASS: {} trapped voids | min pore {:.2} mm | {:.1}% flushable ({:.2} mm bricks)",
                        rep.trapped_void_voxels,
                        rep.min_channel_diameter_mm,
                        rep.flushable_void_fraction * 100.0,
                        rep.voxel_size_mm
                    ),
                );
            } else if let Some(ref err) = self.state.flushability_error {
                ui.colored_label(Color32::LIGHT_RED, format!("FAIL: {err}"));
            } else {
                ui.small(
                    "Sparse flushability check not yet run — click Verify Coarse (1.25 mm) or Full (0.5 mm) Hygiene.",
                );
            }
            ui.horizontal_wrapped(|ui| {
                if ui.button("Verify Coarse Hygiene (1.25 mm)").clicked() {
                    if let Err(err) = self.state.run_sparse_flushability_check(Some(1.25)) {
                        self.set_error(err);
                    }
                }
                #[cfg(not(target_arch = "wasm32"))]
                if ui.button("Verify Full 0.5 mm Hygiene").clicked() {
                    if let Err(err) = self.state.run_sparse_flushability_check(Some(0.5)) {
                        self.set_error(err);
                    }
                }
            });
        }

        ui.add_space(6.0);
        if ui.button("Run FFF DFM & Prepare Export").clicked() {
            if let Err(err) = self.state.run_dfm_and_prepare_export() {
                self.set_error(err);
            }
        }

        if let Some(ref dfm) = self.state.liner_dfm {
            ui.separator();
            let part_lbl = if is_splint { "Splint" } else { "Liner" };
            ui.colored_label(
                Color32::LIGHT_GREEN,
                format!(
                    "{part_lbl} DFM PASS: overhang {:.1}%, thin {:.1}%, trapped voids {}",
                    dfm.overhang_area_fraction * 100.0,
                    dfm.thin_wall_area_fraction * 100.0,
                    dfm.trapped_void_voxels
                ),
            );
        }
        if let Some(ref dfm) = self.state.socket_dfm {
            ui.colored_label(
                Color32::LIGHT_GREEN,
                format!(
                    "Socket DFM PASS: overhang {:.1}%, ISO distal wall {:.2} mm",
                    dfm.overhang_area_fraction * 100.0,
                    dfm.min_distal_wall_mm.unwrap_or(0.0)
                ),
            );
        }

        if is_prosthetic {
            ui.add_space(6.0);
            self.draw_shim_kit_section(ui);
        }

        if self.state.dual_3mf.is_some()
            || self.state.single_liner_3mf.is_some()
            || self.state.shim_plate_3mf.is_some()
        {
            ui.add_space(6.0);
            ui.label(RichText::new("Download Slicer Packages").strong());
            self.draw_export_buttons(ui);
        }
    }

    fn draw_export_buttons(&mut self, ui: &mut egui::Ui) {
        let default_single_name = if self.state.params.device_kind == DeviceKind::UpperLimbSplint {
            "patient_upper_limb_splint.3mf"
        } else {
            "patient_liner_tpu.3mf"
        };
        let liner_bytes = self
            .state
            .dual_3mf
            .as_ref()
            .map(|b| (b.liner_filename.clone(), b.liner_3mf_bytes.clone()))
            .or_else(|| {
                self.state
                    .single_liner_3mf
                    .as_ref()
                    .map(|bytes| (default_single_name.to_string(), bytes.clone()))
            });

        if let Some((fname, bytes)) = liner_bytes {
            if ui.button(format!("Export {fname}")).clicked() {
                self.export_bytes(&fname, "application/vnd.ms-package.3dmanufacturing-3dmodel+xml", &bytes);
            }
        }
        if let Some(ref bundle) = self.state.dual_3mf {
            let fname = bundle.socket_filename.clone();
            let bytes = bundle.socket_3mf_bytes.clone();
            if ui.button(format!("Export {fname}")).clicked() {
                self.export_bytes(&fname, "application/vnd.ms-package.3dmanufacturing-3dmodel+xml", &bytes);
            }
        }
        if let Some(plate_bytes) = self.state.shim_plate_3mf.clone() {
            if ui.button("Export patient_shim_kit_plate.3mf").clicked() {
                self.export_bytes(
                    "patient_shim_kit_plate.3mf",
                    "application/vnd.ms-package.3dmanufacturing-3dmodel+xml",
                    &plate_bytes,
                );
            }
        }
        if let Some(ref md) = self.state.dossier_markdown {
            let md_bytes = md.as_bytes().to_vec();
            if ui.button("Export fabrication_dossier.md").clicked() {
                self.export_bytes("fabrication_dossier.md", "text/markdown", &md_bytes);
            }
        }
    }

    fn export_bytes(&mut self, filename: &str, _mime: &str, bytes: &[u8]) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let ext = filename.rsplit('.').next().unwrap_or("bin");
            if let Some(path) = project_io::native::pick_save_file(filename, ext) {
                match project_io::native::write_bytes(&path, bytes) {
                    Ok(()) => {
                        self.state.status_message = format!("Exported {}", path.display());
                        self.state.last_error = None;
                    }
                    Err(err) => self.set_error(err),
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            if let Err(err) = project_io::wasm::trigger_download(filename, _mime, bytes) {
                self.set_error(err);
            } else {
                self.state.status_message = format!("Downloaded {filename}");
                self.state.last_error = None;
            }
        }
    }

    fn draw_central_preview(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(format!("Project: {}", self.state.project_name)).strong());
                ui.separator();
                ui.label(format!("Device: {}", self.state.params.device_kind.label()));
                ui.separator();
                ui.label(format!(
                    "Canonical: {} | Rectified: {} | Liner: {} | Socket: {}",
                    mesh_stat(self.state.canonical_mesh.as_ref()),
                    mesh_stat(
                        self.state
                            .rectification
                            .as_ref()
                            .map(|r| &r.rectified_mesh)
                    ),
                    mesh_stat(self.state.liner_mesh.as_ref()),
                    mesh_stat(self.state.socket_mesh.as_ref()),
                ));
            });
            ui.separator();
            self.viewport.hover_preview_radius_mm = self.pending_radius_mm;
            let interaction = self.viewport.show_with_picking(ui, &self.state);
            if let Some(hit) = interaction.dropped_pin {
                let notes = self.pending_pin_notes.clone();
                if let Err(err) = self.state.add_annotation(
                    hit.position_mm,
                    self.pending_radius_mm,
                    self.pending_symptom,
                    self.pending_severity,
                    notes,
                ) {
                    self.set_error(err);
                } else {
                    ui.ctx().request_repaint();
                }
            }
            if let Some(selected_id) = interaction.selected_annotation {
                self.state.selected_annotation_id = Some(selected_id);
                ui.ctx().request_repaint();
            }
        });
    }

    fn draw_pain_map_section(&mut self, ui: &mut egui::Ui) {
        let default_open = matches!(
            self.state.step,
            WizardStep::Rectify | WizardStep::LinerAndLattice
        ) || !self.state.annotations.is_empty();
        let header = format!(
            "Pain & Redness Map ({} pin{})",
            self.state.annotations.len(),
            if self.state.annotations.len() == 1 {
                ""
            } else {
                "s"
            }
        );
        egui::CollapsingHeader::new(RichText::new(header).strong())
            .id_salt("pain_redness_map_section")
            .default_open(default_open)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.toggle_value(&mut self.viewport.annotate_mode, "Pin Symptom on 3D Mesh")
                        .on_hover_text(
                            "When active, click directly on the 3D limb/liner mesh to drop a pin",
                        );
                    ui.checkbox(&mut self.viewport.show_annotations, "Show Pins");
                });

                ui.add_space(4.0);
                ui.small("New Pin Defaults:");
                ui.horizontal_wrapped(|ui| {
                    for sym in [
                        SymptomType::BonyPain,
                        SymptomType::Redness,
                        SymptomType::Blister,
                        SymptomType::Pinching,
                        SymptomType::Slippage,
                    ] {
                        let col = symptom_color(sym);
                        let label = RichText::new(sym.as_str()).color(col);
                        ui.selectable_value(&mut self.pending_symptom, sym, label);
                    }
                });
                ui.add(
                    egui::Slider::new(&mut self.pending_severity, 1..=5).text("Severity (1-5)"),
                );
                ui.add(
                    egui::Slider::new(&mut self.pending_radius_mm, 5.0..=50.0)
                        .text("Radius (mm)")
                        .step_by(1.0),
                );
                ui.horizontal(|ui| {
                    ui.label("Note:");
                    ui.text_edit_singleline(&mut self.pending_pin_notes);
                });

                if self.state.annotations.is_empty() {
                    ui.small("No clinical pins yet. Enable 'Pin Symptom on 3D Mesh' and click on the 3D model.");
                    return;
                }

                ui.separator();
                ui.small("Pinned Symptoms (click to edit & Suggest Relief):");
                let mut clicked_select = None;
                for ann in &self.state.annotations {
                    let is_sel = self.state.selected_annotation_id == Some(ann.id);
                    let col = symptom_color(ann.symptom);
                    let relief_tag = if ann.linked_modifier_id.is_some() {
                        " [Relief]"
                    } else {
                        ""
                    };
                    let ver_tag = ann
                        .linked_export_version
                        .as_deref()
                        .map(|v| format!(" [{v}]"))
                        .unwrap_or_default();
                    let text = format!(
                        "{} (S{}, r={:.0}mm, {}){relief_tag}{ver_tag}",
                        ann.symptom.as_str(),
                        ann.severity,
                        ann.radius_mm,
                        ann.status.as_str(),
                    );
                    if ui
                        .selectable_label(is_sel, RichText::new(text).color(col))
                        .clicked()
                    {
                        clicked_select = Some(ann.id);
                    }
                }
                if let Some(id) = clicked_select {
                    self.state.selected_annotation_id = Some(id);
                }

                if let Some(sel_id) = self.state.selected_annotation_id {
                    if let Some(ann_snapshot) =
                        self.state.annotations.iter().find(|a| a.id == sel_id).cloned()
                    {
                        ui.separator();
                        ui.label(
                            RichText::new(format!(
                                "Selected Pin @ [{:.1}, {:.1}, {:.1}] mm",
                                ann_snapshot.position_mm.x,
                                ann_snapshot.position_mm.y,
                                ann_snapshot.position_mm.z
                            ))
                            .strong(),
                        );

                        let mut sym = ann_snapshot.symptom;
                        let mut sev = ann_snapshot.severity;
                        let mut rad = ann_snapshot.radius_mm;
                        let mut status = ann_snapshot.status;
                        let mut notes = ann_snapshot.notes.clone();
                        let mut edited = false;

                        ui.horizontal_wrapped(|ui| {
                            for candidate in [
                                SymptomType::BonyPain,
                                SymptomType::Redness,
                                SymptomType::Blister,
                                SymptomType::Pinching,
                                SymptomType::Slippage,
                            ] {
                                edited |= ui
                                    .selectable_value(&mut sym, candidate, candidate.as_str())
                                    .changed();
                            }
                        });
                        edited |= ui
                            .add(egui::Slider::new(&mut sev, 1..=5).text("Pin Severity"))
                            .changed();
                        edited |= ui
                            .add(
                                egui::Slider::new(&mut rad, 5.0..=50.0)
                                    .text("Pin Radius (mm)")
                                    .step_by(0.5),
                            )
                            .changed();
                        ui.horizontal(|ui| {
                            ui.label("Status:");
                            for st in [
                                ResolutionStatus::Open,
                                ResolutionStatus::Improved,
                                ResolutionStatus::Resolved,
                            ] {
                                edited |= ui.radio_value(&mut status, st, st.as_str()).changed();
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label("Notes:");
                            edited |= ui.text_edit_singleline(&mut notes).changed();
                        });

                        if edited {
                            if let Err(err) = self
                                .state
                                .update_annotation(sel_id, sym, sev, rad, status, notes)
                            {
                                self.set_error(err);
                            } else {
                                ui.ctx().request_repaint();
                            }
                        }

                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui.button("Suggest Relief").clicked() {
                                match self.state.suggest_relief_for_annotation(sel_id) {
                                    Ok(_) => {
                                        self.reset_active_jobs();
                                        self.last_job_summary = None;
                                        ui.ctx().request_repaint();
                                    }
                                    Err(err) => self.set_error(err),
                                }
                            }
                            if ann_snapshot.linked_modifier_id.is_some()
                                && ui.button("Clear Relief").clicked()
                            {
                                match self.state.remove_relief_for_annotation(sel_id) {
                                    Ok(_) => {
                                        self.reset_active_jobs();
                                        ui.ctx().request_repaint();
                                    }
                                    Err(err) => self.set_error(err),
                                }
                            }
                            if ui.button("Delete Pin").clicked() {
                                match self.state.remove_annotation(sel_id) {
                                    Ok(_) => {
                                        self.reset_active_jobs();
                                        ui.ctx().request_repaint();
                                    }
                                    Err(err) => self.set_error(err),
                                }
                            }
                        });
                        if let Some(mod_id) = ann_snapshot.linked_modifier_id {
                            ui.small(format!("Linked OpRecipe modifier: {mod_id}"));
                        }
                    }
                }
            });
    }

    fn draw_fit_history_section(&mut self, ui: &mut egui::Ui) {
        let default_open =
            self.state.step == WizardStep::ExportToSlicer || !self.state.fit_history.is_empty();
        let header = format!("Versioned Fit History ({})", self.state.fit_history.len());
        egui::CollapsingHeader::new(RichText::new(header).strong())
            .id_salt("fit_history_section")
            .default_open(default_open)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Version:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.fit_version_draft).desired_width(80.0),
                    );
                    if ui.button("Record Fit Revision").clicked() {
                        let notes = self.fit_notes_draft.clone();
                        match self
                            .state
                            .record_fit_history_entry(self.fit_version_draft.clone(), notes)
                        {
                            Ok(_) => {
                                self.fit_version_draft =
                                    format!("v{}.0", self.state.fit_history.len() + 1);
                                self.fit_notes_draft.clear();
                                self.state.last_error = None;
                            }
                            Err(err) => self.set_error(err),
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Summary:");
                    ui.text_edit_singleline(&mut self.fit_notes_draft);
                });

                if self.state.fit_history.is_empty() {
                    ui.small("No fit exports recorded yet. Exporting in Step 4 or clicking 'Record Fit Revision' logs a snapshot.");
                    return;
                }
                ui.separator();
                for entry in self.state.fit_history.iter().rev() {
                    let hash_short = entry
                        .recipe_hash
                        .as_deref()
                        .map(|h| &h[..h.len().min(8)])
                        .unwrap_or("--");
                    ui.label(
                        RichText::new(format!(
                            "{} | {} | {} pin(s) | recipe {}",
                            entry.export_version,
                            entry.timestamp,
                            entry.annotation_ids.len(),
                            hash_short
                        ))
                        .small()
                        .strong(),
                    );
                    if !entry.notes.trim().is_empty() {
                        ui.small(&entry.notes);
                    }
                }
            });
    }

    fn draw_atrophy_diff_section(&mut self, ui: &mut egui::Ui) {
        let default_open = self.state.longitudinal_diff.is_some();
        let header = if let Some(ref diff) = self.state.longitudinal_diff {
            format!(
                "Follow-Up Scan Compare (Delta V {:+.1}%)",
                diff.volume_change_pct
            )
        } else {
            "Follow-Up Scan Compare (Atrophy Diff)".to_string()
        };
        egui::CollapsingHeader::new(RichText::new(header).strong())
            .id_salt("followup_scan_compare_section")
            .default_open(default_open)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    #[cfg(not(target_arch = "wasm32"))]
                    if ui.button("Upload Follow-Up .STL...").clicked() {
                        if let Some(path) = project_io::native::pick_open_stl() {
                            match std::fs::read(&path) {
                                Ok(bytes) => {
                                    let name = path
                                        .file_name()
                                        .and_then(|s| s.to_str())
                                        .unwrap_or("followup.stl");
                                    match self.state.load_followup_stl_bytes(name, &bytes) {
                                        Ok(()) => {
                                            self.viewport.heatmap_mode = HeatmapMode::AtrophyDiff;
                                            self.viewport.heatmap_enabled = true;
                                            ui.ctx().request_repaint();
                                        }
                                        Err(err) => self.set_error(err),
                                    }
                                }
                                Err(err) => self.set_error(err),
                            }
                        }
                    }
                    #[cfg(target_arch = "wasm32")]
                    if ui.button("Upload Follow-Up .STL...").clicked() {
                        if let Err(err) = project_io::wasm::trigger_upload(
                            ".stl,.STL",
                            UploadKind::FollowupStl,
                            Rc::clone(&self.wasm_upload_inbox),
                        ) {
                            self.set_error(err);
                        }
                    }

                    if ui.button("Generate -5% Atrophy Demo").clicked() {
                        let seed = self.state.params.advanced.seed;
                        match self.state.generate_synthetic_atrophy_followup(0.05, seed) {
                            Ok(()) => {
                                self.viewport.heatmap_mode = HeatmapMode::AtrophyDiff;
                                self.viewport.heatmap_enabled = true;
                                ui.ctx().request_repaint();
                            }
                            Err(err) => self.set_error(err),
                        }
                    }
                });

                let Some(diff) = self.state.longitudinal_diff.clone() else {
                    ui.small("Import a follow-up scan STL or generate a deterministic -5% atrophy demo to quantify Delta V, 10 mm girth changes, and compensating shims.");
                    return;
                };

                if let Some(ref name) = self.state.followup_name {
                    ui.small(format!("Follow-up scan: {name}"));
                }
                let vol_color = if diff.delta_volume_ml < 0.0 {
                    Color32::from_rgb(120, 185, 255)
                } else {
                    Color32::from_rgb(255, 145, 145)
                };
                ui.colored_label(
                    vol_color,
                    format!(
                        "Delta V: {:+.1} mL ({:+.2}%) | {:.1} -> {:.1} mL",
                        diff.delta_volume_ml,
                        diff.volume_change_pct,
                        diff.baseline_volume_ml,
                        diff.followup_volume_ml
                    ),
                );
                ui.label(format!(
                    "Surface RMSE: {:.3} mm | Mean Delta d: {:+.2} mm | Max |Delta d|: {:.2} mm",
                    diff.rmse_mm, diff.mean_signed_dev_mm, diff.max_abs_dev_mm
                ));
                ui.small(format!(
                    "Alignment: {} ({} ICP iters, common Z [{:.1}, {:.1}] mm)",
                    if diff.used_landmark_init {
                        "landmark-weighted ICP"
                    } else {
                        "PCA multi-start ICP"
                    },
                    diff.icp_iterations,
                    diff.common_z_range_mm[0],
                    diff.common_z_range_mm[1]
                ));

                ui.add_space(4.0);
                if ui
                    .button("Show Atrophy Heatmap (Blue/White/Red)")
                    .clicked()
                {
                    self.viewport.heatmap_mode = HeatmapMode::AtrophyDiff;
                    self.viewport.heatmap_enabled = true;
                    ui.ctx().request_repaint();
                }

                ui.add_space(4.0);
                ui.label(RichText::new("10 mm Z-Interval Circumference Deltas").strong());
                if diff.circumference_deltas.is_empty() {
                    ui.small("No common Z slices found.");
                } else {
                    egui::ScrollArea::vertical()
                        .id_salt("atrophy_circumference_scroll")
                        .max_height(160.0)
                        .show(ui, |ui| {
                            egui::Grid::new("atrophy_circumference_table")
                                .striped(true)
                                .spacing([10.0, 3.0])
                                .show(ui, |ui| {
                                    ui.strong("Z (mm)");
                                    ui.strong("Base");
                                    ui.strong("Follow");
                                    ui.strong("Delta C");
                                    ui.strong("Delta %");
                                    ui.end_row();

                                    for row in &diff.circumference_deltas {
                                        ui.small(format!("{:.1}", row.z_mm));
                                        ui.small(format!("{:.1}", row.baseline_circumference_mm));
                                        ui.small(format!("{:.1}", row.followup_circumference_mm));
                                        let col = if row.delta_circumference_mm <= -1.5 {
                                            Color32::from_rgb(120, 185, 255)
                                        } else if row.delta_circumference_mm >= 1.5 {
                                            Color32::from_rgb(255, 145, 145)
                                        } else {
                                            Color32::LIGHT_GRAY
                                        };
                                        ui.colored_label(
                                            col,
                                            RichText::new(format!(
                                                "{:+.2}",
                                                row.delta_circumference_mm
                                            ))
                                            .small(),
                                        );
                                        ui.colored_label(
                                            col,
                                            RichText::new(format!(
                                                "{:+.1}%",
                                                row.delta_circumference_pct
                                            ))
                                            .small(),
                                        );
                                        ui.end_row();
                                    }
                                });
                        });
                }

                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Generate Compensating Shims").clicked() {
                        match self.state.queue_compensating_shims_from_atrophy(
                            ClinicianState::ATROPHY_SHIM_THRESHOLD_MM,
                        ) {
                            Ok(_) => {
                                self.state.last_error = None;
                                ui.ctx().request_repaint();
                            }
                            Err(err) => self.set_error(err),
                        }
                    }
                    if ui.button("Clear Follow-Up").clicked() {
                        self.state.clear_longitudinal_diff();
                        ui.ctx().request_repaint();
                    }
                });

                if !self.state.pending_shim_regions.is_empty() {
                    ui.add_space(4.0);
                    ui.colored_label(
                        Color32::LIGHT_GREEN,
                        format!(
                            "Queued {} compensating shim region(s) (Delta d < {:.1} mm):",
                            self.state.pending_shim_regions.len(),
                            ClinicianState::ATROPHY_SHIM_THRESHOLD_MM
                        ),
                    );
                    for region in &self.state.pending_shim_regions {
                        ui.small(format!(
                            "• {} ({} verts, min {:+.2} mm, mean {:+.2} mm, Z [{:.0}, {:.0}] mm)",
                            region.label,
                            region.vertex_indices.len(),
                            region.min_dev_mm,
                            region.mean_dev_mm,
                            region.z_bounds_mm[0],
                            region.z_bounds_mm[1]
                        ));
                    }
                }
            });
    }
}

impl eframe::App for OpUiApp {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_async_inputs_and_jobs(ctx);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.draw_top_bar(ui);
        self.draw_bottom_bar(ui);
        self.draw_left_panel(ui);
        self.draw_central_preview(ui);
    }
}

fn mesh_stat(mesh: Option<&TriMesh>) -> String {
    mesh.map(|m| format!("{} tris", m.faces.len()))
        .unwrap_or_else(|| "--".to_string())
}
