//! Dual-target `egui_wgpu` 3D viewport with orbit/pan/zoom camera, interactive Z-slice
//! clipping plane, exploded liner/socket toggle, and 4 WebGL2-safe clinical heatmaps.

pub mod camera;
pub mod heatmap;
pub mod picking;
pub mod pipeline;

use std::f64::consts::TAU;
use std::sync::Arc;

use eframe::egui_wgpu;
use eframe::wgpu;
use egui::{Color32, Pos2, Rect, Stroke, Vec2 as EguiVec2};
use nalgebra::{Point3, Vector3};
use op_core::{ClinicalId, OpResult, ResolutionStatus, SymptomType, TriMesh};
use op_rectify::SdfGrid;

use crate::state::ClinicianState;
use camera::OrbitCamera;
use heatmap::{
    build_clearance_grid, build_mesh_render_data_with_scalars, build_scalar_grid_for_bounds,
    compute_scalar_sync_key, compute_vertex_scalars_with_caches, mesh_sample_hash,
    select_primary_mesh, update_render_data_scalars, ClearanceGridKey, PartFingerprint,
    ScalarSyncKey, LARGE_MESH_GRID_THRESHOLD,
};
use picking::{MeshPickBvh, RaycastHit};
use pipeline::{MeshRenderData, ViewportCallback, VIEWPORT_DEPTH_FORMAT};

pub use heatmap::{build_mesh_render_data, compute_vertex_scalars, HeatmapMode};
pub use pipeline::{init_gpu_resources, VIEWPORT_DEPTH_BUFFER_BITS};

/// Outcome of a single frame's 3D viewport pointer interaction.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ViewportInteraction {
    /// Raycast hit on the primary limb/liner BVH when `annotate_mode` is active and clicked.
    pub dropped_pin: Option<RaycastHit>,
    /// Existing clinical annotation clicked directly in the 3D viewport.
    pub selected_annotation: Option<ClinicalId>,
}

/// Returns the deterministic UI color assigned to each clinical symptom category.
pub const fn symptom_color(symptom: SymptomType) -> Color32 {
    match symptom {
        SymptomType::BonyPain => Color32::from_rgb(235, 64, 52),
        SymptomType::Redness => Color32::from_rgb(255, 130, 46),
        SymptomType::Blister => Color32::from_rgb(245, 200, 48),
        SymptomType::Pinching => Color32::from_rgb(200, 88, 225),
        SymptomType::Slippage => Color32::from_rgb(56, 189, 248),
    }
}

/// Stateful 3D viewport controller owning camera, Z-clip plane, heatmap mode, exploded toggle, and GPU cache.
pub struct ViewportState {
    pub camera: OrbitCamera,
    pub heatmap_mode: HeatmapMode,
    pub heatmap_enabled: bool,
    pub z_clip_enabled: bool,
    pub z_clip_mm: f32,
    pub z_bounds_mm: [f32; 2],
    pub exploded_view: bool,
    pub show_primary: bool,
    pub show_socket: bool,
    pub show_landmarks: bool,
    pub show_annotations: bool,
    pub annotate_mode: bool,
    pub hover_preview_radius_mm: f64,
    target_format: Option<wgpu::TextureFormat>,
    primary_data: Option<Arc<MeshRenderData>>,
    socket_data: Option<Arc<MeshRenderData>>,
    primary_bvh: Option<(PartFingerprint, Arc<MeshPickBvh>)>,
    next_geom_revision: u64,
    next_revision: u64,
    last_primary_fp: Option<PartFingerprint>,
    last_socket_fp: Option<PartFingerprint>,
    last_scalar_key: Option<ScalarSyncKey>,
    clearance_grid: Option<(ClearanceGridKey, Arc<SdfGrid>)>,
    last_build_error: Option<String>,
}

impl Default for ViewportState {
    fn default() -> Self {
        Self::new()
    }
}

impl ViewportState {
    pub fn new() -> Self {
        Self {
            camera: OrbitCamera::default(),
            heatmap_mode: HeatmapMode::HeuristicPressure,
            heatmap_enabled: true,
            z_clip_enabled: false,
            z_clip_mm: 200.0,
            z_bounds_mm: [0.0, 200.0],
            exploded_view: false,
            show_primary: true,
            show_socket: true,
            show_landmarks: true,
            show_annotations: true,
            annotate_mode: false,
            hover_preview_radius_mm: 18.0,
            target_format: None,
            primary_data: None,
            socket_data: None,
            primary_bvh: None,
            next_geom_revision: 1,
            next_revision: 1,
            last_primary_fp: None,
            last_socket_fp: None,
            last_scalar_key: None,
            clearance_grid: None,
            last_build_error: None,
        }
    }

    /// Binds `egui_wgpu` render resources during application startup when a GPU backend is active.
    pub fn init_wgpu(&mut self, cc: &eframe::CreationContext<'_>) {
        if let Some(ref wgpu_rs) = cc.wgpu_render_state {
            self.target_format = Some(wgpu_rs.target_format);
            init_gpu_resources(wgpu_rs);
        }
    }

    /// Returns `true` when `eframe` provided an active `wgpu::Device` / `RenderState`.
    pub fn has_wgpu(&self) -> bool {
        self.target_format.is_some()
    }

    fn current_combined_bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        let mut bmin: Option<[f32; 3]> = None;
        let mut bmax: Option<[f32; 3]> = None;
        let (p_off, s_off) = self.part_offsets();

        let mut accum = |data: &MeshRenderData, off: [f32; 3]| {
            let mn = [
                data.bounds_min[0] + off[0],
                data.bounds_min[1] + off[1],
                data.bounds_min[2] + off[2],
            ];
            let mx = [
                data.bounds_max[0] + off[0],
                data.bounds_max[1] + off[1],
                data.bounds_max[2] + off[2],
            ];
            bmin = Some(match bmin {
                Some(cur) => [cur[0].min(mn[0]), cur[1].min(mn[1]), cur[2].min(mn[2])],
                None => mn,
            });
            bmax = Some(match bmax {
                Some(cur) => [cur[0].max(mx[0]), cur[1].max(mx[1]), cur[2].max(mx[2])],
                None => mx,
            });
        };

        if self.show_primary {
            if let Some(ref p) = self.primary_data {
                accum(p, p_off);
            }
        }
        if self.show_socket {
            if let Some(ref s) = self.socket_data {
                accum(s, s_off);
            }
        }
        bmin.zip(bmax)
    }

    fn part_offsets(&self) -> ([f32; 3], [f32; 3]) {
        if !self.exploded_view || self.primary_data.is_none() || self.socket_data.is_none() {
            return ([0.0; 3], [0.0; 3]);
        }
        let primary_w = self
            .primary_data
            .as_ref()
            .map(|d| (d.bounds_max[0] - d.bounds_min[0]).max(40.0))
            .unwrap_or(80.0);
        let socket_w = self
            .socket_data
            .as_ref()
            .map(|d| (d.bounds_max[0] - d.bounds_min[0]).max(40.0))
            .unwrap_or(80.0);
        let half_shift = 0.5 * (0.5 * primary_w + 0.5 * socket_w + 28.0);
        ([-half_shift, 0.0, 0.0], [half_shift, 0.0, 0.0])
    }

    fn ensure_clearance_grid(&mut self, state: &ClinicianState) -> OpResult<Option<Arc<SdfGrid>>> {
        let Some(ref coupled) = state.coupled_sdfs else {
            self.clearance_grid = None;
            return Ok(None);
        };
        let key = ClearanceGridKey {
            limb_sdf_ptr: Arc::as_ptr(&coupled.limb_sdf) as usize,
            limb_mesh_hash: mesh_sample_hash(coupled.limb_sdf.mesh()),
            liner_thickness_bits: coupled.liner_thickness_mm.to_bits(),
            total_offset_bits: coupled.total_offset_mm.to_bits(),
        };
        if let Some((cached_key, ref grid)) = self.clearance_grid {
            if cached_key == key {
                return Ok(Some(Arc::clone(grid)));
            }
        }
        let grid = build_clearance_grid(coupled)?;
        self.clearance_grid = Some((key, Arc::clone(&grid)));
        Ok(Some(grid))
    }

    /// Rebuilds GPU-ready mesh buffers only when geometry, heatmap mode, or scalar inputs change.
    ///
    /// Geometry (`validate`, `vertex_normals`, `indices`) is rebuilt only for parts whose mesh
    /// fingerprint changed; pure heatmap/scalar updates reuse existing geometry and `Arc<Vec<u32>>`.
    pub fn sync_from_state(&mut self, state: &ClinicianState) {
        let (primary_tag, primary_mesh) = select_primary_mesh(state);
        let primary_fp = PartFingerprint::from_mesh(primary_tag, primary_mesh);
        let socket_fp = PartFingerprint::from_mesh(1, state.socket_mesh.as_ref());
        let scalar_key = compute_scalar_sync_key(state, self.heatmap_mode);

        let primary_geom_changed = self.last_primary_fp.as_ref() != Some(&primary_fp);
        let socket_geom_changed = self.last_socket_fp.as_ref() != Some(&socket_fp);
        let scalars_changed = self.last_scalar_key.as_ref() != Some(&scalar_key);

        if !primary_geom_changed && !socket_geom_changed && !scalars_changed {
            return;
        }

        self.last_build_error = None;

        if primary_geom_changed {
            self.primary_bvh = match primary_mesh {
                Some(mesh) => match MeshPickBvh::try_new(mesh) {
                    Ok(bvh) => Some((primary_fp.clone(), Arc::new(bvh))),
                    Err(err) => {
                        self.last_build_error = Some(err.to_string());
                        None
                    }
                },
                None => None,
            };
        }

        let need_primary = primary_mesh.is_some() && (primary_geom_changed || scalars_changed);
        let need_socket = state.socket_mesh.is_some() && (socket_geom_changed || scalars_changed);

        let any_large = (need_primary
            && primary_mesh.is_some_and(|m| m.vertices.len() > LARGE_MESH_GRID_THRESHOLD))
            || (need_socket
                && state
                    .socket_mesh
                    .as_ref()
                    .is_some_and(|m| m.vertices.len() > LARGE_MESH_GRID_THRESHOLD));

        let clearance_grid = if self.heatmap_mode == HeatmapMode::SocketLinerClearance && any_large {
            match self.ensure_clearance_grid(state) {
                Ok(g) => g,
                Err(err) => {
                    self.last_build_error = Some(err.to_string());
                    None
                }
            }
        } else {
            None
        };

        let shared_scalar_grid =
            if self.heatmap_mode != HeatmapMode::SocketLinerClearance && any_large {
                let mut bmin: Option<Point3<f64>> = None;
                let mut bmax: Option<Point3<f64>> = None;
                for m in [primary_mesh, state.socket_mesh.as_ref()].into_iter().flatten() {
                    if let Ok((lo, hi)) = m.bounds_points() {
                        bmin = Some(match bmin {
                            Some(cur) => Point3::new(cur.x.min(lo.x), cur.y.min(lo.y), cur.z.min(lo.z)),
                            None => lo,
                        });
                        bmax = Some(match bmax {
                            Some(cur) => Point3::new(cur.x.max(hi.x), cur.y.max(hi.y), cur.z.max(hi.z)),
                            None => hi,
                        });
                    }
                }
                match bmin.zip(bmax) {
                    Some((lo, hi)) => match build_scalar_grid_for_bounds(lo, hi, state, self.heatmap_mode) {
                        Ok(g) => g,
                        Err(err) => {
                            self.last_build_error = Some(err.to_string());
                            None
                        }
                    },
                    None => None,
                }
            } else {
                None
            };

        if let Some(mesh) = primary_mesh {
            if need_primary {
                match compute_vertex_scalars_with_caches(
                    mesh,
                    state,
                    0.0,
                    self.heatmap_mode,
                    shared_scalar_grid.as_ref(),
                    clearance_grid.as_deref(),
                ) {
                    Ok(scalars) => {
                        let rev = self.next_revision;
                        self.next_revision += 1;
                        if !primary_geom_changed {
                            if let Some(ref existing) = self.primary_data {
                                self.primary_data = Some(Arc::new(update_render_data_scalars(
                                    existing, &scalars, rev,
                                )));
                            } else {
                                let grev = self.next_geom_revision;
                                self.next_geom_revision += 1;
                                match build_mesh_render_data_with_scalars(
                                    mesh, 0.0, &scalars, grev, rev,
                                ) {
                                    Ok(data) => self.primary_data = Some(Arc::new(data)),
                                    Err(err) => {
                                        self.last_build_error = Some(err.to_string());
                                        self.primary_data = None;
                                    }
                                }
                            }
                        } else {
                            let grev = self.next_geom_revision;
                            self.next_geom_revision += 1;
                            match build_mesh_render_data_with_scalars(
                                mesh, 0.0, &scalars, grev, rev,
                            ) {
                                Ok(data) => self.primary_data = Some(Arc::new(data)),
                                Err(err) => {
                                    self.last_build_error = Some(err.to_string());
                                    self.primary_data = None;
                                }
                            }
                        }
                    }
                    Err(err) => {
                        self.last_build_error = Some(err.to_string());
                        self.primary_data = None;
                    }
                }
            }
        } else {
            self.primary_data = None;
        }

        if let Some(mesh) = state.socket_mesh.as_ref() {
            if need_socket {
                match compute_vertex_scalars_with_caches(
                    mesh,
                    state,
                    1.0,
                    self.heatmap_mode,
                    shared_scalar_grid.as_ref(),
                    clearance_grid.as_deref(),
                ) {
                    Ok(scalars) => {
                        let rev = self.next_revision;
                        self.next_revision += 1;
                        if !socket_geom_changed {
                            if let Some(ref existing) = self.socket_data {
                                self.socket_data = Some(Arc::new(update_render_data_scalars(
                                    existing, &scalars, rev,
                                )));
                            } else {
                                let grev = self.next_geom_revision;
                                self.next_geom_revision += 1;
                                match build_mesh_render_data_with_scalars(
                                    mesh, 1.0, &scalars, grev, rev,
                                ) {
                                    Ok(data) => self.socket_data = Some(Arc::new(data)),
                                    Err(err) => {
                                        self.last_build_error = Some(err.to_string());
                                        self.socket_data = None;
                                    }
                                }
                            }
                        } else {
                            let grev = self.next_geom_revision;
                            self.next_geom_revision += 1;
                            match build_mesh_render_data_with_scalars(
                                mesh, 1.0, &scalars, grev, rev,
                            ) {
                                Ok(data) => self.socket_data = Some(Arc::new(data)),
                                Err(err) => {
                                    self.last_build_error = Some(err.to_string());
                                    self.socket_data = None;
                                }
                            }
                        }
                    }
                    Err(err) => {
                        self.last_build_error = Some(err.to_string());
                        self.socket_data = None;
                    }
                }
            }
        } else {
            self.socket_data = None;
        }

        let any_geom_changed = primary_geom_changed || socket_geom_changed;
        if let Some((bmin, bmax)) = self.current_combined_bounds() {
            self.z_bounds_mm = [bmin[2] - 1.0, bmax[2] + 1.0];
            if any_geom_changed {
                self.z_clip_mm = self.z_bounds_mm[1];
                self.camera.fit_to_bounds(bmin, bmax);
            } else {
                self.z_clip_mm = self.z_clip_mm.clamp(self.z_bounds_mm[0], self.z_bounds_mm[1]);
            }
        }

        self.last_primary_fp = Some(primary_fp);
        self.last_socket_fp = Some(socket_fp);
        self.last_scalar_key = Some(scalar_key);
    }

    /// Raycasts `pos` inside `rect` against the active primary limb/liner BVH, accounting for
    /// exploded view offsets and active Z-slice clipping.
    pub fn pick_primary_at(&self, pos: Pos2, rect: Rect) -> Option<RaycastHit> {
        if !self.show_primary {
            return None;
        }
        let (_, bvh) = self.primary_bvh.as_ref()?;
        let (origin, dir) = self.camera.unproject_ray(pos, rect)?;
        let (p_off, _) = self.part_offsets();
        let z_clip = self.z_clip_enabled.then_some(self.z_clip_mm);
        bvh.cast_ray(origin, dir, p_off, z_clip, f64::from(self.camera.far_mm))
    }

    /// Renders the 3D viewport toolbar, GPU/fallback canvas, colorbar legend, and landmarks.
    pub fn show(&mut self, ui: &mut egui::Ui, state: &ClinicianState) {
        let _ = self.show_with_picking(ui, state);
    }

    /// Renders the 3D viewport and returns any pin-drop raycast hit or pin selection made this frame.
    pub fn show_with_picking(
        &mut self,
        ui: &mut egui::Ui,
        state: &ClinicianState,
    ) -> ViewportInteraction {
        self.sync_from_state(state);
        let prev_mode = self.heatmap_mode;
        self.draw_toolbar(ui, state);
        if self.heatmap_mode != prev_mode {
            self.sync_from_state(state);
        }
        ui.separator();
        self.draw_canvas(ui, state)
    }

    fn draw_toolbar(&mut self, ui: &mut egui::Ui, state: &ClinicianState) {
        ui.horizontal_wrapped(|ui| {
            let mut repaint_needed = false;
            if ui.checkbox(&mut self.heatmap_enabled, "Heatmap").changed() {
                repaint_needed = true;
            }
            ui.add_enabled_ui(self.heatmap_enabled, |ui| {
                for mode in HeatmapMode::all() {
                    if ui
                        .selectable_value(&mut self.heatmap_mode, mode, mode.short_label())
                        .on_hover_text(mode.label())
                        .changed()
                    {
                        repaint_needed = true;
                    }
                }
            });

            ui.separator();
            if ui.checkbox(&mut self.z_clip_enabled, "Z-Slice Clip").changed() {
                repaint_needed = true;
            }
            if self.z_clip_enabled {
                let z_lo = self.z_bounds_mm[0];
                let z_hi = self.z_bounds_mm[1].max(z_lo + 1.0);
                if ui
                    .add(
                        egui::Slider::new(&mut self.z_clip_mm, z_lo..=z_hi)
                            .suffix(" mm")
                            .max_decimals(1),
                    )
                    .changed()
                {
                    repaint_needed = true;
                }
            }

            if state.socket_mesh.is_some() {
                ui.separator();
                let prev_exploded = self.exploded_view;
                if ui
                    .toggle_value(&mut self.exploded_view, "Exploded / Side-by-Side")
                    .changed()
                    || self.exploded_view != prev_exploded
                {
                    if let Some((bmin, bmax)) = self.current_combined_bounds() {
                        self.camera.fit_to_bounds(bmin, bmax);
                    }
                    repaint_needed = true;
                }
                if ui.checkbox(&mut self.show_primary, "Liner").changed() {
                    repaint_needed = true;
                }
                if ui.checkbox(&mut self.show_socket, "Socket").changed() {
                    repaint_needed = true;
                }
            }

            ui.separator();
            if ui.checkbox(&mut self.show_landmarks, "Landmarks").changed() {
                repaint_needed = true;
            }
            if ui.checkbox(&mut self.show_annotations, "Pins").changed() {
                repaint_needed = true;
            }
            if ui
                .toggle_value(&mut self.annotate_mode, "Pin Symptom")
                .on_hover_text("Click directly on the 3D limb or liner surface to drop a Pain & Redness pin")
                .changed()
            {
                repaint_needed = true;
            }
            if ui.button("Fit View").clicked() {
                self.camera.reset_angles();
                if let Some((bmin, bmax)) = self.current_combined_bounds() {
                    self.camera.fit_to_bounds(bmin, bmax);
                }
                repaint_needed = true;
            }
            if repaint_needed {
                ui.ctx().request_repaint();
            }
        });
    }

    fn draw_canvas(&mut self, ui: &mut egui::Ui, state: &ClinicianState) -> ViewportInteraction {
        let mut interaction = ViewportInteraction::default();
        let avail = ui.available_size();
        let (rect, response) = ui.allocate_exact_size(
            EguiVec2::new(avail.x.max(200.0), avail.y.max(200.0)),
            egui::Sense::click_and_drag(),
        );

        let bounds = self.current_combined_bounds();
        if self.camera.handle_egui_input(ui, &response, bounds) {
            ui.ctx().request_repaint();
        }
        if self.annotate_mode && response.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        }

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 6.0, Color32::from_rgb(16, 20, 28));

        if let Some(ref err) = self.last_build_error {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                format!("Viewport geometry error: {err}"),
                egui::FontId::proportional(14.0),
                Color32::LIGHT_RED,
            );
            return interaction;
        }

        let (p_off, s_off) = self.part_offsets();
        let primary_slot = if self.show_primary {
            self.primary_data.as_ref().map(|d| (Arc::clone(d), p_off))
        } else {
            None
        };
        let socket_slot = if self.show_socket {
            self.socket_data.as_ref().map(|d| (Arc::clone(d), s_off))
        } else {
            None
        };

        if primary_slot.is_none() && socket_slot.is_none() {
            let msg = if self.primary_data.is_some() || self.socket_data.is_some() {
                "Liner and Socket views are hidden.\nRe-enable Liner or Socket in the viewport toolbar."
            } else {
                "No scan loaded.\nUse Step 1 (Import & Align) to load TT / TF / AFO or upload STL."
            };
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                msg,
                egui::FontId::proportional(16.0),
                Color32::GRAY,
            );
            return interaction;
        }

        if response.clicked_by(egui::PointerButton::Primary) {
            if let Some(click_pos) = response.interact_pointer_pos() {
                if self.annotate_mode {
                    interaction.dropped_pin = self.pick_primary_at(click_pos, rect);
                } else if self.show_annotations {
                    interaction.selected_annotation =
                        self.find_clicked_annotation(click_pos, rect, state, p_off);
                }
            }
        }

        if let Some(target_format) = self.target_format {
            let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);
            let eye = self.camera.eye_position();
            let cb = ViewportCallback {
                target_format,
                depth_format: VIEWPORT_DEPTH_FORMAT,
                view_proj: self.camera.view_proj_matrix(aspect),
                camera_eye: [eye.x, eye.y, eye.z],
                z_clip_mm: self.z_clip_mm,
                z_clip_enabled: self.z_clip_enabled,
                heatmap_mode: self.heatmap_mode.index(),
                heatmap_enabled: self.heatmap_enabled,
                primary: primary_slot,
                socket: socket_slot,
            };
            painter.add(egui_wgpu::Callback::new_paint_callback(rect, cb));
        } else {
            // Headless / test fallback when no GPU device is bound.
            self.draw_headless_wireframe(&painter, rect, state, p_off, s_off);
        }

        if self.show_landmarks {
            self.draw_landmark_overlay(&painter, rect, state, p_off);
        }
        if self.show_annotations {
            self.draw_annotation_overlay(&painter, rect, state, p_off);
        }
        if self.annotate_mode && response.hovered() {
            if let Some(hover_pos) = ui.input(|i| i.pointer.hover_pos()) {
                if rect.contains(hover_pos) {
                    if let Some(hover_hit) = self.pick_primary_at(hover_pos, rect) {
                        let ring_color = Color32::from_rgba_unmultiplied(255, 235, 100, 210);
                        self.draw_tangent_ring(
                            &painter,
                            rect,
                            hover_hit.position_mm,
                            hover_hit.normal,
                            self.hover_preview_radius_mm.max(1.0),
                            p_off,
                            Stroke::new(1.8, ring_color),
                        );
                        if let Some(px) = self.camera.project_to_rect(
                            [
                                hover_hit.position_mm.x as f32 + p_off[0],
                                hover_hit.position_mm.y as f32 + p_off[1],
                                hover_hit.position_mm.z as f32 + p_off[2],
                            ],
                            rect,
                        ) {
                            painter.circle_filled(px, 4.0, ring_color);
                        }
                    }
                }
            }
        }
        self.draw_hud_overlay(&painter, rect, state);
        interaction
    }

    fn draw_headless_wireframe(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        state: &ClinicianState,
        p_off: [f32; 3],
        s_off: [f32; 3],
    ) {
        let draw_mesh = |mesh: &TriMesh, off: [f32; 3], color: Color32| {
            let stride = (mesh.faces.len() / 2200).max(1);
            let stroke = Stroke::new(1.0, color);
            for &[a, b, c] in mesh.faces.iter().step_by(stride) {
                let va = mesh.vertices[a];
                let vb = mesh.vertices[b];
                let vc = mesh.vertices[c];
                if self.z_clip_enabled
                    && (va.z as f32 > self.z_clip_mm
                        || vb.z as f32 > self.z_clip_mm
                        || vc.z as f32 > self.z_clip_mm)
                {
                    continue;
                }
                if let (Some(p0), Some(p1), Some(p2)) = (
                    self.camera
                        .project_to_rect([va.x as f32 + off[0], va.y as f32 + off[1], va.z as f32 + off[2]], rect),
                    self.camera
                        .project_to_rect([vb.x as f32 + off[0], vb.y as f32 + off[1], vb.z as f32 + off[2]], rect),
                    self.camera
                        .project_to_rect([vc.x as f32 + off[0], vc.y as f32 + off[1], vc.z as f32 + off[2]], rect),
                ) {
                    painter.line_segment([p0, p1], stroke);
                    painter.line_segment([p1, p2], stroke);
                }
            }
        };

        if self.show_socket {
            if let Some(ref sock) = state.socket_mesh {
                draw_mesh(sock, s_off, Color32::from_rgba_unmultiplied(120, 175, 255, 85));
            }
        }
        if self.show_primary {
            if let Some(mesh) = select_primary_mesh(state).1 {
                draw_mesh(mesh, p_off, Color32::from_rgba_unmultiplied(80, 220, 165, 110));
            }
        }
    }

    fn draw_landmark_overlay(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        state: &ClinicianState,
        primary_offset: [f32; 3],
    ) {
        for (name, v) in &state.landmarks {
            let z = v.z as f32;
            if self.z_clip_enabled && z > self.z_clip_mm {
                continue;
            }
            let world = [
                v.x as f32 + primary_offset[0],
                v.y as f32 + primary_offset[1],
                z + primary_offset[2],
            ];
            if let Some(pos) = self.camera.project_to_rect(world, rect) {
                painter.circle_filled(pos, 4.0, Color32::from_rgb(255, 224, 72));
                painter.circle_stroke(pos, 4.5, Stroke::new(1.0, Color32::BLACK));
                painter.text(
                    pos + EguiVec2::new(7.0, -4.0),
                    egui::Align2::LEFT_CENTER,
                    name,
                    egui::FontId::monospace(11.0),
                    Color32::from_rgb(255, 232, 128),
                );
            }
        }
    }

    fn find_clicked_annotation(
        &self,
        click_pos: Pos2,
        rect: Rect,
        state: &ClinicianState,
        primary_offset: [f32; 3],
    ) -> Option<ClinicalId> {
        let mut best: Option<(f32, ClinicalId)> = None;
        for ann in &state.annotations {
            let z = ann.position_mm.z as f32;
            if self.z_clip_enabled && z + primary_offset[2] > self.z_clip_mm {
                continue;
            }
            let world = [
                ann.position_mm.x as f32 + primary_offset[0],
                ann.position_mm.y as f32 + primary_offset[1],
                z + primary_offset[2],
            ];
            if let Some(pos) = self.camera.project_to_rect(world, rect) {
                let d = pos.distance(click_pos);
                if d <= 14.0 && best.is_none_or(|(bd, _)| d < bd) {
                    best = Some((d, ann.id));
                }
            }
        }
        best.map(|(_, id)| id)
    }

    fn draw_annotation_overlay(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        state: &ClinicianState,
        primary_offset: [f32; 3],
    ) {
        for ann in &state.annotations {
            let z = ann.position_mm.z as f32;
            if self.z_clip_enabled && z + primary_offset[2] > self.z_clip_mm {
                continue;
            }

            let base_color = symptom_color(ann.symptom);
            let is_selected = state.selected_annotation_id == Some(ann.id);
            let is_resolved = ann.status == ResolutionStatus::Resolved;
            let color = if is_resolved {
                Color32::from_rgba_unmultiplied(
                    base_color.r(),
                    base_color.g(),
                    base_color.b(),
                    145,
                )
            } else {
                base_color
            };

            let normal = self
                .primary_bvh
                .as_ref()
                .map(|(_, bvh)| bvh.nearest_surface_normal(ann.position_mm))
                .unwrap_or_else(|| {
                    let radial = Vector3::new(ann.position_mm.x, ann.position_mm.y, 0.0);
                    let len = radial.norm();
                    if len > 1e-6 {
                        radial / len
                    } else {
                        Vector3::y()
                    }
                });

            let ring_stroke = Stroke::new(if is_selected { 2.6 } else { 1.5 }, color);
            self.draw_tangent_ring(
                painter,
                rect,
                ann.position_mm,
                normal,
                ann.radius_mm,
                primary_offset,
                ring_stroke,
            );

            let world = [
                ann.position_mm.x as f32 + primary_offset[0],
                ann.position_mm.y as f32 + primary_offset[1],
                z + primary_offset[2],
            ];
            if let Some(pos) = self.camera.project_to_rect(world, rect) {
                let pin_radius = if is_selected { 6.0 } else { 4.5 };
                painter.circle_filled(pos, pin_radius, color);
                let outline = if is_selected {
                    Stroke::new(2.0, Color32::WHITE)
                } else if is_resolved {
                    Stroke::new(1.5, Color32::LIGHT_GREEN)
                } else {
                    Stroke::new(1.2, Color32::BLACK)
                };
                painter.circle_stroke(pos, pin_radius + 0.8, outline);

                let relief_tag = if ann.linked_modifier_id.is_some() {
                    " [Relief]"
                } else {
                    ""
                };
                let status_tag = match ann.status {
                    ResolutionStatus::Open => "",
                    ResolutionStatus::Improved => " (Improved)",
                    ResolutionStatus::Resolved => " (Resolved)",
                };
                painter.text(
                    pos + EguiVec2::new(8.0, -5.0),
                    egui::Align2::LEFT_CENTER,
                    format!(
                        "{} S{}{}{}",
                        ann.symptom.as_str(),
                        ann.severity,
                        relief_tag,
                        status_tag
                    ),
                    egui::FontId::proportional(11.5),
                    if is_selected { Color32::WHITE } else { color },
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_tangent_ring(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        center_mm: Point3<f64>,
        normal: Vector3<f64>,
        radius_mm: f64,
        primary_offset: [f32; 3],
        stroke: Stroke,
    ) {
        let n = if normal.norm() > 1e-6 {
            normal.normalize()
        } else {
            Vector3::y()
        };
        let ref_axis = if n.z.abs() < 0.9 {
            Vector3::z()
        } else {
            Vector3::x()
        };
        let u = ref_axis.cross(&n).normalize();
        let v = n.cross(&u).normalize();
        let lifted_center = center_mm + n * 0.35;

        const SEGMENTS: usize = 28;
        let mut prev: Option<Pos2> = None;
        for i in 0..=SEGMENTS {
            let theta = TAU * (i as f64) / (SEGMENTS as f64);
            let p = lifted_center + (u * theta.cos() + v * theta.sin()) * radius_mm;
            let world = [
                p.x as f32 + primary_offset[0],
                p.y as f32 + primary_offset[1],
                p.z as f32 + primary_offset[2],
            ];
            let cur = self.camera.project_to_rect(world, rect);
            if let (Some(a), Some(b)) = (prev, cur) {
                painter.line_segment([a, b], stroke);
            }
            prev = cur;
        }
    }

    fn draw_hud_overlay(&self, painter: &egui::Painter, rect: Rect, state: &ClinicianState) {
        // Bottom-left interaction hint & active view label.
        let mode_badge = if state.socket_mesh.is_some() {
            if self.exploded_view {
                "Exploded: TPU Liner (Left) | Rigid Socket (Right)"
            } else {
                "Coupled View: TPU Liner + Rigid Outer Socket"
            }
        } else {
            match select_primary_mesh(state).0 {
                3 => "TPU Liner Preview",
                2 => "Rectified Residual Limb",
                1 => "Canonical Limb Scan",
                _ => "Empty",
            }
        };
        painter.text(
            rect.left_top() + EguiVec2::new(10.0, 10.0),
            egui::Align2::LEFT_TOP,
            mode_badge,
            egui::FontId::proportional(12.0),
            Color32::from_gray(225),
        );

        painter.text(
            rect.left_bottom() + EguiVec2::new(10.0, -10.0),
            egui::Align2::LEFT_BOTTOM,
            "LMB: Orbit | RMB / Shift+Drag: Pan | Scroll: Zoom | Double-Click: Reset",
            egui::FontId::proportional(11.0),
            Color32::from_gray(170),
        );

        // Top-right compact colorbar legend.
        let legend_w = 180.0_f32;
        let legend_h = 54.0_f32;
        let legend_rect = Rect::from_min_size(
            Pos2::new(rect.right() - legend_w - 12.0, rect.top() + 10.0),
            EguiVec2::new(legend_w, legend_h),
        );
        painter.rect_filled(
            legend_rect,
            4.0,
            Color32::from_rgba_unmultiplied(12, 15, 22, 200),
        );
        painter.text(
            legend_rect.left_top() + EguiVec2::new(8.0, 6.0),
            egui::Align2::LEFT_TOP,
            self.heatmap_mode.label(),
            egui::FontId::proportional(11.0),
            Color32::WHITE,
        );

        let bar_rect = Rect::from_min_max(
            legend_rect.left_top() + EguiVec2::new(8.0, 23.0),
            legend_rect.right_top() + EguiVec2::new(-8.0, 33.0),
        );
        if self.heatmap_mode == HeatmapMode::AtrophyDiff {
            let blue = Color32::from_rgb(26, 92, 219);
            let white = Color32::from_rgb(245, 245, 247);
            let red = Color32::from_rgb(224, 46, 46);
            let mid_x = bar_rect.center().x;
            for (x0, x1, c0, c1) in [
                (bar_rect.left(), mid_x, blue, white),
                (mid_x, bar_rect.right(), white, red),
            ] {
                let mut mesh = egui::Mesh::default();
                mesh.colored_vertex(Pos2::new(x0, bar_rect.top()), c0);
                mesh.colored_vertex(Pos2::new(x1, bar_rect.top()), c1);
                mesh.colored_vertex(Pos2::new(x1, bar_rect.bottom()), c1);
                mesh.colored_vertex(Pos2::new(x0, bar_rect.bottom()), c0);
                mesh.add_triangle(0, 1, 2);
                mesh.add_triangle(0, 2, 3);
                painter.add(egui::Shape::mesh(mesh));
            }
        } else {
            let stops = self.heatmap_mode.legend_stops();
            let seg_w = bar_rect.width() / 3.0;
            for i in 0..3 {
                let x0 = bar_rect.left() + i as f32 * seg_w;
                let x1 = x0 + seg_w;
                let mut mesh = egui::Mesh::default();
                mesh.colored_vertex(Pos2::new(x0, bar_rect.top()), stops[i]);
                mesh.colored_vertex(Pos2::new(x1, bar_rect.top()), stops[i + 1]);
                mesh.colored_vertex(Pos2::new(x1, bar_rect.bottom()), stops[i + 1]);
                mesh.colored_vertex(Pos2::new(x0, bar_rect.bottom()), stops[i]);
                mesh.add_triangle(0, 1, 2);
                mesh.add_triangle(0, 2, 3);
                painter.add(egui::Shape::mesh(mesh));
            }
        }

        let (lo_lbl, hi_lbl) = self.heatmap_mode.legend_endpoints();
        painter.text(
            Pos2::new(bar_rect.left(), bar_rect.bottom() + 4.0),
            egui::Align2::LEFT_TOP,
            lo_lbl,
            egui::FontId::proportional(10.0),
            Color32::LIGHT_GRAY,
        );
        painter.text(
            Pos2::new(bar_rect.right(), bar_rect.bottom() + 4.0),
            egui::Align2::RIGHT_TOP,
            hi_lbl,
            egui::FontId::proportional(10.0),
            Color32::LIGHT_GRAY,
        );
    }
}

#[cfg(test)]
mod tests {
    use op_core::ScalarField;

    use super::*;
    use crate::state::{DeviceKind, LinerSkinOption};

    #[test]
    fn viewport_sync_caches_unchanged_state_and_explodes_dual_parts() {
        let mut state = ClinicianState::new();
        state.load_sample(DeviceKind::Transtibial).unwrap();
        let mut vp = ViewportState::new();
        vp.sync_from_state(&state);
        let first_rev = vp.primary_data.as_ref().unwrap().revision;

        // Calling sync again without changes must reuse the cached revision.
        vp.sync_from_state(&state);
        assert_eq!(vp.primary_data.as_ref().unwrap().revision, first_rev);

        // Changing heatmap mode triggers a rebuild.
        vp.heatmap_mode = HeatmapMode::LatticeDensity;
        vp.sync_from_state(&state);
        assert!(vp.primary_data.as_ref().unwrap().revision > first_rev);

        // Exploded mode shifts liner (-X) and socket (+X) cleanly apart.
        let canonical = state.canonical_mesh.clone().unwrap();
        state.liner_mesh = Some(canonical.clone());
        state.socket_mesh = Some(canonical);
        vp.exploded_view = true;
        vp.sync_from_state(&state);
        let (p_off, s_off) = vp.part_offsets();
        assert!(p_off[0] < -20.0);
        assert!(s_off[0] > 20.0);
        assert!((p_off[0] + s_off[0]).abs() < 1e-4);
    }

    #[test]
    fn toggling_liner_and_socket_visibility_never_rebuilds_geometry_or_loses_data() {
        let mut state = ClinicianState::new();
        state.load_sample(DeviceKind::Transtibial).unwrap();
        state.apply_rectification().unwrap();
        let rect = state.rectification.as_ref().unwrap().rectified_mesh.clone();
        state.liner_mesh = Some(rect.clone());
        state.socket_mesh = Some(rect);

        let mut vp = ViewportState::new();
        vp.sync_from_state(&state);
        let p0 = Arc::clone(vp.primary_data.as_ref().unwrap());
        let s0 = Arc::clone(vp.socket_data.as_ref().unwrap());

        // Toggling Liner / Socket / Exploded view must keep cached GPU render data intact.
        vp.show_primary = false;
        vp.sync_from_state(&state);
        vp.show_socket = false;
        vp.sync_from_state(&state);
        vp.show_primary = true;
        vp.show_socket = true;
        vp.exploded_view = true;
        vp.sync_from_state(&state);

        let p1 = vp.primary_data.as_ref().unwrap();
        let s1 = vp.socket_data.as_ref().unwrap();
        assert!(Arc::ptr_eq(&p0, p1));
        assert!(Arc::ptr_eq(&s0, s1));
        assert!(vp.current_combined_bounds().is_some());
    }

    #[test]
    fn switching_heatmap_modes_reuses_geometry_and_large_mesh_grid_matches_exact() {
        let mut state = ClinicianState::new();
        state.load_sample(DeviceKind::Transtibial).unwrap();
        state.apply_rectification().unwrap();
        let rect = state.rectification.as_ref().unwrap().rectified_mesh.clone();
        state.liner_mesh = Some(rect.clone());
        state.socket_mesh = Some(rect.clone());

        let mut vp = ViewportState::new();
        vp.sync_from_state(&state);
        let initial = Arc::clone(vp.primary_data.as_ref().unwrap());
        let initial_geom_rev = initial.geom_revision;

        // Changing skin_mode or nozzle_mm must NOT trigger scalar/geometry rebuilds.
        state.params.liner_skin_mode = LinerSkinOption::WashableOpenCell;
        state.params.nozzle_mm = 0.6;
        vp.sync_from_state(&state);
        assert!(Arc::ptr_eq(&initial, vp.primary_data.as_ref().unwrap()));

        // Switching across all 4 heatmap modes must reuse geom_revision & indices Arc.
        for mode in HeatmapMode::all() {
            vp.heatmap_mode = mode;
            vp.sync_from_state(&state);
            let cur = vp.primary_data.as_ref().unwrap();
            assert_eq!(cur.geom_revision, initial_geom_rev);
            assert!(Arc::ptr_eq(&initial.indices, &cur.indices));
        }

        // Verify ScalarGrid3D and SdfGrid fast paths on > 20k-vertex mesh match exact values.
        let mut dense_verts = Vec::with_capacity(24_000);
        while dense_verts.len() < 24_000 {
            dense_verts.extend_from_slice(&rect.vertices);
        }
        dense_verts.truncate(24_000);
        let dense_mesh = TriMesh::try_new(dense_verts, rect.faces.clone()).unwrap();

        let (bmin, bmax) = dense_mesh.bounds_points().unwrap();
        let p_grid =
            build_scalar_grid_for_bounds(bmin, bmax, &state, HeatmapMode::HeuristicPressure)
                .unwrap()
                .unwrap();
        let c_grid = build_clearance_grid(state.coupled_sdfs.as_ref().unwrap()).unwrap();
        let coupled = state.coupled_sdfs.as_ref().unwrap();

        let exact_p = compute_vertex_scalars(&rect, &state, 0.0, HeatmapMode::HeuristicPressure).unwrap();
        let exact_c = compute_vertex_scalars(&rect, &state, 0.0, HeatmapMode::SocketLinerClearance).unwrap();
        let norm_scale = 3.0 * coupled.interface.nominal_radial_clearance_mm.max(0.1);

        let mut max_p_err = 0.0_f32;
        let mut max_c_err = 0.0_f32;
        for (i, v) in rect.vertices.iter().enumerate().step_by(7) {
            let pt = Point3::new(v.x, v.y, v.z);
            max_p_err = max_p_err.max((p_grid.eval(pt) - exact_p[i]).abs());
            let d_limb = c_grid.eval(pt);
            let c_approx = (-(d_limb - coupled.total_offset_mm) / norm_scale).clamp(0.0, 1.0) as f32;
            max_c_err = max_c_err.max((c_approx - exact_c[i]).abs());
        }
        assert!(max_p_err < 0.05, "pressure grid error too high: {max_p_err}");
        assert!(max_c_err < 0.08, "clearance grid error too high: {max_c_err}");
    }

    #[test]
    fn viewport_picking_and_suggest_relief_refresh_density_scalars() {
        let mut state = ClinicianState::new();
        state.load_sample(DeviceKind::Transtibial).unwrap();
        state.apply_rectification().unwrap();

        let mut vp = ViewportState::new();
        vp.heatmap_mode = HeatmapMode::LatticeDensity;
        vp.sync_from_state(&state);
        assert!(vp.primary_bvh.is_some());

        let rect_px = Rect::from_min_size(Pos2::ZERO, EguiVec2::new(800.0, 600.0));
        let hit = vp
            .pick_primary_at(rect_px.center(), rect_px)
            .expect("center screen click should raycast onto TT limb");

        // Exploded view shifts the primary mesh in -X, yet pick_primary_at returns the same anatomical point.
        let rect_only = state.rectification.as_ref().unwrap().rectified_mesh.clone();
        state.liner_mesh = Some(rect_only.clone());
        state.socket_mesh = Some(rect_only);
        vp.exploded_view = true;
        vp.sync_from_state(&state);
        let (p_off, _) = vp.part_offsets();
        let exploded_world = [
            hit.position_mm.x as f32 + p_off[0],
            hit.position_mm.y as f32 + p_off[1],
            hit.position_mm.z as f32 + p_off[2],
        ];
        let exploded_px = vp
            .camera
            .project_to_rect(exploded_world, rect_px)
            .expect("exploded hit point should project");
        let exploded_hit = vp
            .pick_primary_at(exploded_px, rect_px)
            .expect("exploded view click should pick primary BVH");
        assert!(
            (exploded_hit.position_mm - hit.position_mm).norm() < 0.5,
            "expected anatomical coordinate match in exploded view, diff={}",
            (exploded_hit.position_mm - hit.position_mm).norm()
        );

        // Suggest Relief on a pin dropped at hit.position_mm updates density scalars locally.
        state.liner_mesh = None;
        state.socket_mesh = None;
        vp.exploded_view = false;
        vp.sync_from_state(&state);

        let rect_mesh = &state.rectification.as_ref().unwrap().rectified_mesh;
        let near_idx = rect_mesh.nearest_vertex(op_core::Vec3::from_point3(hit.position_mm));
        let density_before = vp.primary_data.as_ref().unwrap().vertices[near_idx].scalar;

        let ann_id = state
            .add_annotation(
                hit.position_mm,
                20.0,
                SymptomType::BonyPain,
                5,
                "Pin drop test",
            )
            .unwrap();
        state.suggest_relief_for_annotation(ann_id).unwrap();
        vp.sync_from_state(&state);

        let density_after = vp.primary_data.as_ref().unwrap().vertices[near_idx].scalar;
        assert!(
            density_after < density_before - 0.05,
            "expected local density drop after Suggest Relief: before={density_before}, after={density_after}"
        );
    }

    #[test]
    fn atrophy_diff_heatmap_syncs_neutral_then_blue_after_followup_without_rebuilding_geometry() {
        let mut state = ClinicianState::new();
        state.load_sample(DeviceKind::Transtibial).unwrap();

        let mut vp = ViewportState::new();
        vp.heatmap_mode = HeatmapMode::AtrophyDiff;
        vp.sync_from_state(&state);
        let d0 = Arc::clone(vp.primary_data.as_ref().unwrap());
        assert!(d0.vertices.iter().all(|v| (v.scalar - 0.5).abs() < 1e-6));

        state.generate_synthetic_atrophy_followup(0.05, 42).unwrap();
        vp.sync_from_state(&state);
        let d1 = Arc::clone(vp.primary_data.as_ref().unwrap());
        assert_eq!(d1.geom_revision, d0.geom_revision);
        assert!(Arc::ptr_eq(&d0.indices, &d1.indices));
        assert!(d1.revision > d0.revision);
        assert!(d1.vertices.iter().any(|v| v.scalar < 0.35));
    }
}
