//! Right-handed Z-up (`+Z` proximal) orbit/pan/zoom camera for the `wgpu` 3D viewport.

use nalgebra::{Matrix4, Perspective3, Point3, Vector3, Vector4};

/// Remaps OpenGL NDC depth `[-1, 1]` to WebGPU/WGPU NDC depth `[0, 1]`.
#[rustfmt::skip]
const OPENGL_TO_WGPU: Matrix4<f32> = Matrix4::new(
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 0.5, 0.5,
    0.0, 0.0, 0.0, 1.0,
);

/// Interactive orbit/pan/zoom camera configured for millimeter-scale O&P anatomy (`Z-up`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitCamera {
    pub target: Point3<f32>,
    /// Azimuth around `+Z` (`rad`).
    pub yaw_rad: f32,
    /// Elevation above the `XY` plane (`rad`), clamped to `[-1.50, 1.50]`.
    pub pitch_rad: f32,
    /// Orbit radius from `target` (`mm`).
    pub distance_mm: f32,
    /// Vertical field of view (`rad`).
    pub fov_y_rad: f32,
    /// Near clipping plane (`mm`).
    pub near_mm: f32,
    /// Far clipping plane (`mm`).
    pub far_mm: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Point3::new(0.0, 0.0, 90.0),
            yaw_rad: 0.65,
            pitch_rad: 0.25,
            distance_mm: 320.0,
            fov_y_rad: 38.0_f32.to_radians(),
            near_mm: 2.0,
            far_mm: 4000.0,
        }
    }
}

impl OrbitCamera {
    const MIN_PITCH: f32 = -1.50;
    const MAX_PITCH: f32 = 1.50;
    const MIN_DISTANCE_MM: f32 = 15.0;
    const MAX_DISTANCE_MM: f32 = 2500.0;

    /// Centers the camera on an axis-aligned `[min, max]` bounding box (`mm`) and frames it cleanly.
    pub fn fit_to_bounds(&mut self, min: [f32; 3], max: [f32; 3]) {
        let cx = 0.5 * (min[0] + max[0]);
        let cy = 0.5 * (min[1] + max[1]);
        let cz = 0.5 * (min[2] + max[2]);
        self.target = Point3::new(cx, cy, cz);

        let dx = (max[0] - min[0]).max(10.0);
        let dy = (max[1] - min[1]).max(10.0);
        let dz = (max[2] - min[2]).max(10.0);
        let radius = 0.5 * (dx * dx + dy * dy + dz * dz).sqrt();
        let half_fov = (0.5 * self.fov_y_rad).max(0.1);
        let fit_dist = (radius / half_fov.sin()) * 1.15;
        self.distance_mm = fit_dist.clamp(Self::MIN_DISTANCE_MM, Self::MAX_DISTANCE_MM);
        self.near_mm = (self.distance_mm * 0.01).clamp(0.5, 10.0);
        self.far_mm = (self.distance_mm * 10.0).max(2000.0);
    }

    /// Resets viewing angles to a standard anterior-lateral clinical 3/4 view.
    pub fn reset_angles(&mut self) {
        self.yaw_rad = 0.65;
        self.pitch_rad = 0.25;
    }

    /// Rotates camera azimuth and elevation.
    pub fn orbit(&mut self, delta_yaw_rad: f32, delta_pitch_rad: f32) {
        self.yaw_rad = (self.yaw_rad + delta_yaw_rad).rem_euclid(std::f32::consts::TAU);
        self.pitch_rad = (self.pitch_rad + delta_pitch_rad).clamp(Self::MIN_PITCH, Self::MAX_PITCH);
    }

    /// Translates `target` in the camera image plane using screen-space pixel deltas.
    pub fn pan(&mut self, delta_x_px: f32, delta_y_px: f32, viewport_height_px: f32) {
        let h = viewport_height_px.max(1.0);
        let world_per_px = (2.0 * self.distance_mm * (0.5 * self.fov_y_rad).tan()) / h;

        let forward = (self.target - self.eye_position()).normalize();
        let right = forward.cross(&Vector3::z()).normalize();
        let cam_up = right.cross(&forward).normalize();

        let shift = right * (-delta_x_px * world_per_px) + cam_up * (delta_y_px * world_per_px);
        self.target += shift;
    }

    /// Zooms smoothly using scroll wheel / trackpad delta (`> 0` zooms in).
    pub fn zoom(&mut self, scroll_delta: f32) {
        if scroll_delta.abs() < 1e-5 {
            return;
        }
        let factor = (-scroll_delta * 0.0025).exp();
        self.distance_mm = (self.distance_mm * factor).clamp(Self::MIN_DISTANCE_MM, Self::MAX_DISTANCE_MM);
    }

    /// Zooms by a multiplicative factor (`> 1` zooms in, e.g. pinch-to-zoom).
    pub fn zoom_scale(&mut self, scale: f32) {
        if scale.is_finite() && scale > 0.01 {
            self.distance_mm = (self.distance_mm / scale).clamp(Self::MIN_DISTANCE_MM, Self::MAX_DISTANCE_MM);
        }
    }

    /// World-space camera eye position (`mm`).
    pub fn eye_position(&self) -> Point3<f32> {
        let cp = self.pitch_rad.cos();
        let sp = self.pitch_rad.sin();
        let cy = self.yaw_rad.cos();
        let sy = self.yaw_rad.sin();
        Point3::new(
            self.target.x + self.distance_mm * cp * cy,
            self.target.y + self.distance_mm * cp * sy,
            self.target.z + self.distance_mm * sp,
        )
    }

    /// Right-handed Z-up view matrix.
    pub fn view_matrix(&self) -> Matrix4<f32> {
        let eye = self.eye_position();
        Matrix4::look_at_rh(&eye, &self.target, &Vector3::z())
    }

    /// WGPU `[0, 1]`-depth perspective projection matrix.
    pub fn proj_matrix(&self, aspect: f32) -> Matrix4<f32> {
        let safe_aspect = aspect.clamp(0.05, 20.0);
        let gl_proj = Perspective3::new(safe_aspect, self.fov_y_rad, self.near_mm, self.far_mm)
            .to_homogeneous();
        OPENGL_TO_WGPU * gl_proj
    }

    /// Combined column-major `view_proj` matrix ready for WGSL uniform upload.
    pub fn view_proj_matrix(&self, aspect: f32) -> [[f32; 4]; 4] {
        let vp = self.proj_matrix(aspect) * self.view_matrix();
        *vp.as_ref()
    }

    /// Projects a world-space point (`mm`) into viewport logical pixel coordinates if visible.
    pub fn project_to_rect(
        &self,
        world_mm: [f32; 3],
        rect: egui::Rect,
    ) -> Option<egui::Pos2> {
        if rect.width() <= 1.0 || rect.height() <= 1.0 {
            return None;
        }
        let aspect = rect.width() / rect.height();
        let vp = self.proj_matrix(aspect) * self.view_matrix();
        let clip = vp * Vector4::new(world_mm[0], world_mm[1], world_mm[2], 1.0);
        if clip.w <= 1e-4 {
            return None;
        }
        let ndc_x = clip.x / clip.w;
        let ndc_y = clip.y / clip.w;
        let ndc_z = clip.z / clip.w;
        if !(0.0..=1.0).contains(&ndc_z) {
            return None;
        }
        let x = rect.left() + (ndc_x * 0.5 + 0.5) * rect.width();
        let y = rect.top() + (0.5 - ndc_y * 0.5) * rect.height();
        let pos = egui::pos2(x, y);
        rect.contains(pos).then_some(pos)
    }

    /// Unprojects a viewport logical pixel coordinate into a world-space ray `(origin_mm, unit_dir)`.
    ///
    /// Returns `None` when `rect` is degenerate, `pos` lies outside `rect`, or the projection
    /// matrix is non-invertible.
    pub fn unproject_ray(
        &self,
        pos: egui::Pos2,
        rect: egui::Rect,
    ) -> Option<(Point3<f64>, Vector3<f64>)> {
        if rect.width() <= 1.0
            || rect.height() <= 1.0
            || !pos.x.is_finite()
            || !pos.y.is_finite()
            || !rect.contains(pos)
        {
            return None;
        }
        let aspect = rect.width() / rect.height();
        let vp = (self.proj_matrix(aspect) * self.view_matrix()).cast::<f64>();
        let inv_vp = vp.try_inverse()?;

        let ndc_x = ((f64::from(pos.x) - f64::from(rect.left())) / f64::from(rect.width())) * 2.0
            - 1.0;
        let ndc_y = 1.0
            - ((f64::from(pos.y) - f64::from(rect.top())) / f64::from(rect.height())) * 2.0;

        let p_far_h = inv_vp * Vector4::new(ndc_x, ndc_y, 1.0, 1.0);
        if !p_far_h.w.is_finite() || p_far_h.w.abs() <= 1e-12 {
            return None;
        }
        let p_far = Point3::new(
            p_far_h.x / p_far_h.w,
            p_far_h.y / p_far_h.w,
            p_far_h.z / p_far_h.w,
        );
        let eye = self.eye_position();
        let origin = Point3::new(f64::from(eye.x), f64::from(eye.y), f64::from(eye.z));
        let delta = p_far - origin;
        let norm = delta.norm();
        if !norm.is_finite() || norm <= 1e-12 {
            return None;
        }
        Some((origin, delta / norm))
    }

    /// Applies egui orbit/pan/zoom/reset interactions on `response`; returns `true` if updated.
    pub fn handle_egui_input(
        &mut self,
        ui: &egui::Ui,
        response: &egui::Response,
        bounds: Option<([f32; 3], [f32; 3])>,
    ) -> bool {
        let mut changed = false;
        let shift = ui.input(|i| i.modifiers.shift);

        if response.dragged_by(egui::PointerButton::Primary) && !shift {
            let d = response.drag_delta();
            if d.length_sq() > 0.0 {
                self.orbit(-d.x * 0.0085, d.y * 0.0085);
                changed = true;
            }
        }

        if response.dragged_by(egui::PointerButton::Secondary)
            || response.dragged_by(egui::PointerButton::Middle)
            || (response.dragged_by(egui::PointerButton::Primary) && shift)
        {
            let d = response.drag_delta();
            if d.length_sq() > 0.0 {
                self.pan(d.x, d.y, response.rect.height());
                changed = true;
            }
        }

        if response.hovered() {
            let (scroll_y, pinch_zoom) =
                ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            if scroll_y.abs() > 0.01 {
                self.zoom(scroll_y);
                changed = true;
            }
            if (pinch_zoom - 1.0).abs() > 1e-3 {
                self.zoom_scale(pinch_zoom);
                changed = true;
            }
        }

        if response.double_clicked() {
            self.reset_angles();
            if let Some((bmin, bmax)) = bounds {
                self.fit_to_bounds(bmin, bmax);
            }
            changed = true;
        }

        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orbit_camera_frames_bounds_and_maps_wgpu_depth_range() {
        let mut cam = OrbitCamera::default();
        cam.fit_to_bounds([-55.0, -60.0, 0.0], [55.0, 60.0, 180.0]);
        assert!((cam.target.z - 90.0).abs() < 1e-4);
        assert!(cam.distance_mm > 150.0);

        // Pitch clamps strictly inside (-pi/2, pi/2) to avoid gimbal lock.
        cam.orbit(0.0, 10.0);
        assert!(cam.pitch_rad <= OrbitCamera::MAX_PITCH + 1e-6);
        cam.orbit(0.0, -20.0);
        assert!(cam.pitch_rad >= OrbitCamera::MIN_PITCH - 1e-6);

        // Verify WGPU NDC depth mapping: near -> 0.0, far -> 1.0, target -> (0, 0, in (0, 1)).
        let view = cam.view_matrix();
        let proj = cam.proj_matrix(1.5);
        let vp = proj * view;

        let t_clip = vp * Vector4::new(cam.target.x, cam.target.y, cam.target.z, 1.0);
        let t_ndc_x = t_clip.x / t_clip.w;
        let t_ndc_y = t_clip.y / t_clip.w;
        let t_ndc_z = t_clip.z / t_clip.w;
        assert!(t_ndc_x.abs() < 1e-4);
        assert!(t_ndc_y.abs() < 1e-4);
        assert!(t_ndc_z > 0.0 && t_ndc_z < 1.0);

        let eye = cam.eye_position();
        let forward = (cam.target - eye).normalize();
        let near_pt = eye + forward * cam.near_mm;
        let far_pt = eye + forward * cam.far_mm;

        let near_clip = vp * Vector4::new(near_pt.x, near_pt.y, near_pt.z, 1.0);
        let far_clip = vp * Vector4::new(far_pt.x, far_pt.y, far_pt.z, 1.0);
        assert!((near_clip.z / near_clip.w).abs() < 1e-3);
        assert!((far_clip.z / far_clip.w - 1.0).abs() < 1e-3);

        // Verify zoom stays within clamped bounds.
        cam.zoom(100_000.0);
        assert!(cam.distance_mm >= OrbitCamera::MIN_DISTANCE_MM);
        cam.zoom(-100_000.0);
        assert!(cam.distance_mm <= OrbitCamera::MAX_DISTANCE_MM);
    }

    #[test]
    fn unproject_ray_round_trips_projected_world_points_and_rejects_invalid_rects() {
        let mut cam = OrbitCamera::default();
        cam.fit_to_bounds([-55.0, -60.0, 0.0], [55.0, 60.0, 180.0]);
        let rect = egui::Rect::from_min_size(egui::pos2(120.0, 40.0), egui::vec2(800.0, 600.0));

        // Center pixel ray must pass through cam.target.
        let (c_origin, c_dir) = cam
            .unproject_ray(rect.center(), rect)
            .expect("center pixel ray");
        assert!((c_dir.norm() - 1.0).abs() < 1e-9);
        let target_f64 = Point3::new(
            f64::from(cam.target.x),
            f64::from(cam.target.y),
            f64::from(cam.target.z),
        );
        let t_target = (target_f64 - c_origin).dot(&c_dir);
        assert!(t_target > 0.0);
        let closest_target = c_origin + c_dir * t_target;
        assert!((closest_target - target_f64).norm() < 1e-2);

        // Any projected world point must lie within < 1e-2 mm of its unprojected ray.
        for world in [
            [25.0_f32, 40.0, 120.0],
            [-30.0, -15.0, 50.0],
            [12.0, 48.0, 95.0],
        ] {
            let px = cam
                .project_to_rect(world, rect)
                .expect("point should project inside viewport");
            let (origin, dir) = cam.unproject_ray(px, rect).expect("ray should unproject");
            let w64 = Point3::new(f64::from(world[0]), f64::from(world[1]), f64::from(world[2]));
            let t = (w64 - origin).dot(&dir);
            assert!(t > 0.0);
            let perp = (origin + dir * t - w64).norm();
            assert!(
                perp < 5e-3,
                "expected ray to pass through {world:?}, got perp error {perp}"
            );
        }

        // Out-of-rect and degenerate rects must return None.
        assert!(cam.unproject_ray(egui::pos2(10.0, 10.0), rect).is_none());
        assert!(cam
            .unproject_ray(
                egui::pos2(0.5, 0.5),
                egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1.0, 1.0))
            )
            .is_none());
    }
}
