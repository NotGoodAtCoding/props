//! Zero-dependency pure-Rust vector capsule-stroke SDF embossed labels (`0`–`9`, `m`, `L`, `R`, `.`)
//! mapped onto the curved non-skin outer surface of [`VolumeShimField`](crate::shims::VolumeShimField)
//! via [`AnatomicalPatch`]'s `(pca_tangent_u, pca_tangent_v, mean_normal)` frame (`I2-012`).
//!
//! Coordinates are strictly in millimeters (`mm`, right-handed Z-up).
//! Sign convention: `< 0` inside embossed stroke solid, `0` on surface, `> 0` outside.

use nalgebra::{Point3, Vector3};
use op_core::{
    eval_lipschitz_interval, validate_aabb, CapsuleSdf, IntervalField, OpError, OpResult,
    ScalarField, TriMesh, Vec3,
};
use op_rectify::{AnatomicalPatch, PatchMaskSdf};
use serde::{Deserialize, Serialize};

use crate::mesher::BatchIntervalField;
use crate::shims::{finite_diff_grad, project_to_surface, VolumeShimConfig, VolumeShimField};

/// Minimum allowed character height (`mm`) for FFF readability.
pub const MIN_EMBOSS_CHAR_HEIGHT_MM: f64 = 7.0;

/// Minimum allowed capsule stroke width (`mm`, `>= 2.25x` standard `0.4 mm` FFF nozzle).
pub const MIN_EMBOSS_STROKE_WIDTH_MM: f64 = 0.9;

/// Default embossed character height (`mm`).
pub const DEFAULT_EMBOSS_CHAR_HEIGHT_MM: f64 = 7.2;

/// Default embossed capsule stroke width (`mm`).
pub const DEFAULT_EMBOSS_STROKE_WIDTH_MM: f64 = 1.0;

/// Default positive emboss relief above the non-skin shim surface (`mm`).
pub const DEFAULT_EMBOSS_RELIEF_MM: f64 = 0.5;

/// Default maximum 3D capsule segment length (`mm`) when conforming strokes to curved surfaces.
pub const DEFAULT_EMBOSS_SEGMENT_LEN_MM: f64 = 1.5;

/// Parametric configuration for [`EmbossedLabelField`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EmbossLabelConfig {
    /// Character height in the patch tangent plane (`mm`, `>= 7.0`, default `7.2`).
    pub char_height_mm: f64,
    /// Capsule stroke diameter (`mm`, `>= 0.9`, default `1.0`).
    pub stroke_width_mm: f64,
    /// Positive relief height above the non-skin shim surface (`mm`, default `0.5`).
    pub relief_mm: f64,
    /// Maximum 2D stroke subdivision length before projecting onto the curved surface (`mm`, default `1.5`).
    pub max_segment_len_mm: f64,
}

impl Default for EmbossLabelConfig {
    fn default() -> Self {
        Self {
            char_height_mm: DEFAULT_EMBOSS_CHAR_HEIGHT_MM,
            stroke_width_mm: DEFAULT_EMBOSS_STROKE_WIDTH_MM,
            relief_mm: DEFAULT_EMBOSS_RELIEF_MM,
            max_segment_len_mm: DEFAULT_EMBOSS_SEGMENT_LEN_MM,
        }
    }
}

impl EmbossLabelConfig {
    /// Returns a validated [`EmbossLabelConfig`] with the given `char_height_mm`, `stroke_width_mm`,
    /// and `relief_mm`.
    pub fn new(char_height_mm: f64, stroke_width_mm: f64, relief_mm: f64) -> OpResult<Self> {
        let cfg = Self {
            char_height_mm,
            stroke_width_mm,
            relief_mm,
            ..Self::default()
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates character height, stroke width, emboss relief, and surface-anchoring invariants.
    pub fn validate(&self) -> OpResult<()> {
        for (name, val) in [
            ("char_height_mm", self.char_height_mm),
            ("stroke_width_mm", self.stroke_width_mm),
            ("relief_mm", self.relief_mm),
            ("max_segment_len_mm", self.max_segment_len_mm),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(OpError::invalid_parameter(
                    name,
                    format!("{name} must be finite and > 0 mm"),
                ));
            }
        }
        if self.char_height_mm < MIN_EMBOSS_CHAR_HEIGHT_MM || self.char_height_mm > 50.0 {
            return Err(OpError::invalid_parameter(
                "char_height_mm",
                format!(
                    "char_height_mm ({:.3} mm) must be within [{MIN_EMBOSS_CHAR_HEIGHT_MM:.1}, 50.0] mm",
                    self.char_height_mm
                ),
            ));
        }
        if self.stroke_width_mm < MIN_EMBOSS_STROKE_WIDTH_MM || self.stroke_width_mm > 4.0 {
            return Err(OpError::invalid_parameter(
                "stroke_width_mm",
                format!(
                    "stroke_width_mm ({:.3} mm) must be within [{MIN_EMBOSS_STROKE_WIDTH_MM:.1}, 4.0] mm",
                    self.stroke_width_mm
                ),
            ));
        }
        let max_relief = (self.stroke_width_mm - 0.20).min(1.5);
        if self.relief_mm < 0.30 || self.relief_mm > max_relief {
            return Err(OpError::invalid_parameter(
                "relief_mm",
                format!(
                    "relief_mm ({:.3} mm) must be within [0.30, {max_relief:.3}] mm so strokes fuse solidly and preserve >= 0.8 mm surface width",
                    self.relief_mm
                ),
            ));
        }
        if self.max_segment_len_mm < 0.4 || self.max_segment_len_mm > 5.0 {
            return Err(OpError::invalid_parameter(
                "max_segment_len_mm",
                format!(
                    "max_segment_len_mm ({:.3} mm) must be within [0.4, 5.0] mm",
                    self.max_segment_len_mm
                ),
            ));
        }
        Ok(())
    }

    /// Returns the edge-to-edge inter-character centerline gap (`mm`) ensuring `>= 0.8 mm` clear air gap.
    #[inline]
    pub fn inter_glyph_gap_centerline_mm(&self) -> f64 {
        (0.24 * self.char_height_mm).max(self.stroke_width_mm + 0.85)
    }
}

/// Returns `true` if `ch` is supported by the zero-dependency capsule-stroke vector font.
#[inline]
pub const fn is_supported_emboss_char(ch: char) -> bool {
    matches!(ch, '0'..='9' | 'm' | 'L' | 'R' | '.' | ' ')
}

/// Formats a shim thickness (`mm`) into its canonical embossed label string (`"1mm"`, `"2mm"`, `"3mm"`).
pub fn format_shim_thickness_label(thickness_mm: f64) -> OpResult<String> {
    if !thickness_mm.is_finite() || thickness_mm <= 0.0 || thickness_mm > 20.0 {
        return Err(OpError::invalid_parameter(
            "thickness_mm",
            format!("shim thickness_mm must be finite and in (0, 20] mm, got {thickness_mm}"),
        ));
    }
    let rounded = thickness_mm.round();
    if (thickness_mm - rounded).abs() < 1e-4 {
        Ok(format!("{}mm", rounded as u32))
    } else {
        let mut s = format!("{thickness_mm:.2}");
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
        s.push_str("mm");
        Ok(s)
    }
}

/// Normalized glyph definition: width in units of `char_height_mm` and static stroke polylines.
struct GlyphDef {
    width: f64,
    polylines: &'static [&'static [[f64; 2]]],
}

fn glyph_def(ch: char) -> OpResult<GlyphDef> {
    match ch {
        '0' => Ok(GlyphDef {
            width: 0.54,
            polylines: &[&[
                [0.14, 0.0],
                [0.40, 0.0],
                [0.54, 0.16],
                [0.54, 0.84],
                [0.40, 1.0],
                [0.14, 1.0],
                [0.0, 0.84],
                [0.0, 0.16],
                [0.14, 0.0],
            ]],
        }),
        '1' => Ok(GlyphDef {
            width: 0.42,
            polylines: &[&[[0.06, 0.80], [0.24, 1.0], [0.24, 0.0]], &[[0.04, 0.0], [0.42, 0.0]]],
        }),
        '2' => Ok(GlyphDef {
            width: 0.54,
            polylines: &[&[
                [0.02, 0.82],
                [0.16, 1.0],
                [0.40, 1.0],
                [0.54, 0.84],
                [0.54, 0.64],
                [0.0, 0.0],
                [0.54, 0.0],
            ]],
        }),
        '3' => Ok(GlyphDef {
            width: 0.54,
            polylines: &[
                &[
                    [0.02, 0.84],
                    [0.16, 1.0],
                    [0.40, 1.0],
                    [0.54, 0.84],
                    [0.54, 0.64],
                    [0.40, 0.52],
                    [0.20, 0.52],
                ],
                &[
                    [0.40, 0.52],
                    [0.54, 0.38],
                    [0.54, 0.16],
                    [0.40, 0.0],
                    [0.16, 0.0],
                    [0.02, 0.16],
                ],
            ],
        }),
        '4' => Ok(GlyphDef {
            width: 0.54,
            polylines: &[&[[0.42, 0.0], [0.42, 1.0], [0.0, 0.34], [0.54, 0.34]]],
        }),
        '5' => Ok(GlyphDef {
            width: 0.54,
            polylines: &[&[
                [0.52, 1.0],
                [0.04, 1.0],
                [0.02, 0.58],
                [0.40, 0.58],
                [0.54, 0.44],
                [0.54, 0.16],
                [0.40, 0.0],
                [0.14, 0.0],
                [0.0, 0.16],
            ]],
        }),
        '6' => Ok(GlyphDef {
            width: 0.54,
            polylines: &[&[
                [0.50, 0.90],
                [0.36, 1.0],
                [0.14, 1.0],
                [0.0, 0.82],
                [0.0, 0.16],
                [0.14, 0.0],
                [0.40, 0.0],
                [0.54, 0.16],
                [0.54, 0.40],
                [0.40, 0.54],
                [0.0, 0.54],
            ]],
        }),
        '7' => Ok(GlyphDef {
            width: 0.54,
            polylines: &[&[[0.0, 1.0], [0.54, 1.0], [0.18, 0.0]]],
        }),
        '8' => Ok(GlyphDef {
            width: 0.54,
            polylines: &[
                &[
                    [0.14, 0.52],
                    [0.02, 0.64],
                    [0.02, 0.86],
                    [0.16, 1.0],
                    [0.38, 1.0],
                    [0.52, 0.86],
                    [0.52, 0.64],
                    [0.40, 0.52],
                    [0.14, 0.52],
                ],
                &[
                    [0.14, 0.52],
                    [0.0, 0.38],
                    [0.0, 0.14],
                    [0.14, 0.0],
                    [0.40, 0.0],
                    [0.54, 0.14],
                    [0.54, 0.38],
                    [0.40, 0.52],
                ],
            ],
        }),
        '9' => Ok(GlyphDef {
            width: 0.54,
            polylines: &[&[
                [0.04, 0.10],
                [0.18, 0.0],
                [0.40, 0.0],
                [0.54, 0.18],
                [0.54, 0.84],
                [0.40, 1.0],
                [0.14, 1.0],
                [0.0, 0.84],
                [0.0, 0.60],
                [0.14, 0.46],
                [0.54, 0.46],
            ]],
        }),
        'm' => Ok(GlyphDef {
            width: 0.68,
            polylines: &[
                &[[0.0, 0.0], [0.0, 0.68]],
                &[[0.0, 0.50], [0.10, 0.68], [0.24, 0.68], [0.34, 0.50], [0.34, 0.0]],
                &[[0.34, 0.50], [0.44, 0.68], [0.58, 0.68], [0.68, 0.50], [0.68, 0.0]],
            ],
        }),
        'L' => Ok(GlyphDef {
            width: 0.48,
            polylines: &[&[[0.0, 1.0], [0.0, 0.0], [0.48, 0.0]]],
        }),
        'R' => Ok(GlyphDef {
            width: 0.54,
            polylines: &[
                &[
                    [0.0, 0.0],
                    [0.0, 1.0],
                    [0.40, 1.0],
                    [0.54, 0.86],
                    [0.54, 0.64],
                    [0.40, 0.50],
                    [0.0, 0.50],
                ],
                &[[0.28, 0.50], [0.54, 0.0]],
            ],
        }),
        '.' => Ok(GlyphDef {
            width: 0.14,
            polylines: &[&[[0.07, 0.02], [0.07, 0.05]]],
        }),
        ' ' => Ok(GlyphDef {
            width: 0.36,
            polylines: &[],
        }),
        _ => Err(OpError::invalid_parameter(
            "label_text",
            format!(
                "unsupported character '{ch}' in emboss vector font (supported: 0-9, m, L, R, ., space)"
            ),
        )),
    }
}

/// Centered 2D stroke layout produced by [`layout_vector_label`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorLabelLayout {
    pub text: String,
    pub char_height_mm: f64,
    pub stroke_width_mm: f64,
    /// Total centerline width (`mm`).
    pub width_mm: f64,
    /// Total centerline height (`mm`).
    pub height_mm: f64,
    /// Minimum edge-to-edge clearance between adjacent non-space glyphs (`mm`).
    pub min_inter_glyph_gap_mm: f64,
    /// Subdivided 2D stroke segments `([u0, v0], [u1, v1])` centered around `(0.0, 0.0)` (`mm`).
    pub segments_2d: Vec<([f64; 2], [f64; 2])>,
    /// Per-glyph centerline bounds `(char, [u_min, v_min], [u_max, v_max])` (`mm`).
    pub glyph_bounds_2d: Vec<(char, [f64; 2], [f64; 2])>,
}

/// Deterministic 2D layout of `text` using the pure-Rust capsule-stroke vector font.
pub fn layout_vector_label(text: &str, config: &EmbossLabelConfig) -> OpResult<VectorLabelLayout> {
    config.validate()?;
    if text.trim().is_empty() {
        return Err(OpError::invalid_parameter(
            "label_text",
            "emboss label text must not be empty or whitespace-only",
        ));
    }

    let chars: Vec<char> = text.chars().collect();
    let mut defs = Vec::with_capacity(chars.len());
    for &ch in &chars {
        defs.push((ch, glyph_def(ch)?));
    }

    let h = config.char_height_mm;
    let gap_centerline = config.inter_glyph_gap_centerline_mm();

    let mut raw_segments = Vec::new();
    let mut glyph_bounds = Vec::with_capacity(defs.len());
    let mut cursor_x = 0.0_f64;
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;

    for (idx, (ch, def)) in defs.iter().enumerate() {
        if idx > 0 {
            cursor_x += gap_centerline;
        }
        let g_u0 = cursor_x;
        let g_u1 = cursor_x + def.width * h;
        let mut g_v0 = f64::INFINITY;
        let mut g_v1 = f64::NEG_INFINITY;

        for &poly in def.polylines {
            for win in poly.windows(2) {
                let a = [cursor_x + win[0][0] * h, win[0][1] * h];
                let b = [cursor_x + win[1][0] * h, win[1][1] * h];
                let seg_len = (b[0] - a[0]).hypot(b[1] - a[1]);
                let n_sub = ((seg_len / config.max_segment_len_mm).ceil() as usize).max(1);
                for s in 0..n_sub {
                    let t0 = (s as f64) / (n_sub as f64);
                    let t1 = ((s + 1) as f64) / (n_sub as f64);
                    let p0 = [a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0];
                    let p1 = [a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1];
                    raw_segments.push((p0, p1));
                    for pt in [p0, p1] {
                        u_min = u_min.min(pt[0]);
                        u_max = u_max.max(pt[0]);
                        v_min = v_min.min(pt[1]);
                        v_max = v_max.max(pt[1]);
                        g_v0 = g_v0.min(pt[1]);
                        g_v1 = g_v1.max(pt[1]);
                    }
                }
            }
        }
        if *ch != ' ' {
            glyph_bounds.push((*ch, [g_u0, g_v0], [g_u1, g_v1]));
        }
        cursor_x = g_u1;
    }

    if raw_segments.is_empty() {
        return Err(OpError::invalid_parameter(
            "label_text",
            "emboss label produced zero stroke segments",
        ));
    }

    let u_mid = 0.5 * (u_min + u_max);
    let v_mid = 0.5 * (v_min + v_max);
    let segments_2d: Vec<([f64; 2], [f64; 2])> = raw_segments
        .into_iter()
        .map(|(a, b)| ([a[0] - u_mid, a[1] - v_mid], [b[0] - u_mid, b[1] - v_mid]))
        .collect();
    let glyph_bounds_2d: Vec<(char, [f64; 2], [f64; 2])> = glyph_bounds
        .into_iter()
        .map(|(ch, lo, hi)| (ch, [lo[0] - u_mid, lo[1] - v_mid], [hi[0] - u_mid, hi[1] - v_mid]))
        .collect();

    let min_inter_glyph_gap_mm = if glyph_bounds_2d.len() >= 2 {
        let mut min_gap = f64::INFINITY;
        for win in glyph_bounds_2d.windows(2) {
            let gap = (win[1].1[0] - win[0].2[0]) - config.stroke_width_mm;
            min_gap = min_gap.min(gap);
        }
        min_gap
    } else {
        f64::INFINITY
    };

    Ok(VectorLabelLayout {
        text: text.to_string(),
        char_height_mm: config.char_height_mm,
        stroke_width_mm: config.stroke_width_mm,
        width_mm: u_max - u_min,
        height_mm: v_max - v_min,
        min_inter_glyph_gap_mm,
        segments_2d,
        glyph_bounds_2d,
    })
}

/// 3D capsule-stroke embossed label SDF anchored onto the non-skin surface of a
/// [`VolumeShimField`](crate::shims::VolumeShimField).
///
/// Exact 1-Lipschitz Euclidean SDF everywhere in 3D (`< 0` inside label solid, `0` on surface, `> 0` outside).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbossedLabelField {
    text: String,
    config: EmbossLabelConfig,
    layout: VectorLabelLayout,
    #[serde(with = "op_core::point3_serde")]
    origin_mm: Point3<f64>,
    tangent_u: Vec3,
    tangent_v: Vec3,
    mean_normal: Vec3,
    capsules: Vec<CapsuleSdf>,
    #[serde(with = "op_core::point3_serde")]
    core_min_mm: Point3<f64>,
    #[serde(with = "op_core::point3_serde")]
    core_max_mm: Point3<f64>,
    max_radius_mm: f64,
}

impl EmbossedLabelField {
    /// Maps `label_text` onto the non-skin side of `shim_field` using its [`AnatomicalPatch`]
    /// `(pca_tangent_u, pca_tangent_v, mean_normal)` frame.
    pub fn from_shim_field<S: ScalarField>(
        shim_field: &VolumeShimField<S>,
        label_text: &str,
        config: EmbossLabelConfig,
    ) -> OpResult<Self> {
        Self::from_surface_and_patch(
            shim_field.liner_outer_sdf(),
            shim_field.mask_sdf(),
            shim_field.patch(),
            shim_field.config(),
            label_text,
            config,
        )
    }

    /// Maps `label_text` onto the curved non-skin shim surface (`liner_outer_sdf == local_thickness(p)`)
    /// using `patch`'s `(pca_tangent_u, pca_tangent_v, mean_normal)` frame.
    pub fn from_surface_and_patch<S: ScalarField>(
        liner_outer_sdf: &S,
        mask_sdf: &PatchMaskSdf,
        patch: &AnatomicalPatch,
        shim_config: &VolumeShimConfig,
        label_text: &str,
        config: EmbossLabelConfig,
    ) -> OpResult<Self> {
        shim_config.validate()?;
        patch.submesh.validate()?;
        let layout = layout_vector_label(label_text, &config)?;

        let (u_axis, v_axis, n_axis) = orthonormal_patch_frame(patch)?;
        let center_anchor = find_best_patch_anchor(
            liner_outer_sdf,
            mask_sdf,
            patch,
            u_axis,
            v_axis,
            &layout,
        )?;

        let radius_mm = 0.5 * config.stroke_width_mm;
        let centerline_offset = config.relief_mm - radius_mm;

        let map_point = |uv: [f64; 2]| -> OpResult<Point3<f64>> {
            let seed = center_anchor + u_axis * uv[0] + v_axis * uv[1];
            let (p_outer, n_outer) = project_to_surface(liner_outer_sdf, seed)?;
            let d_mask = mask_sdf.eval(p_outer);
            if !d_mask.is_finite() {
                return Err(OpError::SdfError(format!(
                    "non-finite PatchMaskSdf at embossed label point {p_outer:?}"
                )));
            }
            if d_mask > -0.25 * config.stroke_width_mm {
                return Err(OpError::InvalidGeometry(format!(
                    "patch is too small to fit embossed label '{label_text}' safely inside boundary (d_mask={d_mask:.3} mm)"
                )));
            }
            let local_t = shim_config.local_thickness_from_mask_dist(d_mask);
            let mut p_ns = p_outer + n_outer * local_t;
            for _ in 0..4 {
                let d_o = liner_outer_sdf.eval(p_ns);
                let d_m = mask_sdf.eval(p_ns);
                if !d_o.is_finite() || !d_m.is_finite() {
                    return Err(OpError::SdfError(format!(
                        "non-finite SDF during non-skin surface projection at {p_ns:?}"
                    )));
                }
                let t_here = shim_config.local_thickness_from_mask_dist(d_m);
                let err = d_o - t_here;
                if err.abs() < 1e-5 {
                    break;
                }
                let g = finite_diff_grad(liner_outer_sdf, p_ns)?;
                p_ns -= g * err.clamp(-4.0, 4.0);
            }
            let n_ns = finite_diff_grad(liner_outer_sdf, p_ns)?;
            Ok(p_ns + n_ns * centerline_offset)
        };

        let mut capsules = Vec::with_capacity(layout.segments_2d.len());
        for &(a_uv, b_uv) in &layout.segments_2d {
            let p0 = map_point(a_uv)?;
            let p1 = map_point(b_uv)?;
            capsules.push(CapsuleSdf::new(p0, p1, radius_mm)?);
        }

        let origin_on_ns = map_point([0.0, 0.0])?;
        Self::from_capsules(
            layout,
            config,
            origin_on_ns,
            Vec3::new(u_axis.x, u_axis.y, u_axis.z),
            Vec3::new(v_axis.x, v_axis.y, v_axis.z),
            Vec3::new(n_axis.x, n_axis.y, n_axis.z),
            capsules,
        )
    }

    /// Constructs a planar [`EmbossedLabelField`] in an explicit `(tangent_u, tangent_v, normal)` frame.
    pub fn new_planar(
        origin_mm: Point3<f64>,
        tangent_u: Vec3,
        tangent_v: Vec3,
        normal: Vec3,
        label_text: &str,
        config: EmbossLabelConfig,
    ) -> OpResult<Self> {
        if !origin_mm.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::invalid_parameter(
                "origin_mm",
                "emboss label origin must be finite",
            ));
        }
        let u_axis = normalize_vec(tangent_u, "tangent_u")?;
        let n_axis = normalize_vec(normal, "normal")?;
        let v_axis = normalize_vec(tangent_v, "tangent_v")?;
        let layout = layout_vector_label(label_text, &config)?;
        let radius_mm = 0.5 * config.stroke_width_mm;
        let centerline_offset = config.relief_mm - radius_mm;
        let base = origin_mm + n_axis * centerline_offset;

        let mut capsules = Vec::with_capacity(layout.segments_2d.len());
        for &(a_uv, b_uv) in &layout.segments_2d {
            let p0 = base + u_axis * a_uv[0] + v_axis * a_uv[1];
            let p1 = base + u_axis * b_uv[0] + v_axis * b_uv[1];
            capsules.push(CapsuleSdf::new(p0, p1, radius_mm)?);
        }

        Self::from_capsules(
            layout,
            config,
            origin_mm,
            Vec3::new(u_axis.x, u_axis.y, u_axis.z),
            Vec3::new(v_axis.x, v_axis.y, v_axis.z),
            Vec3::new(n_axis.x, n_axis.y, n_axis.z),
            capsules,
        )
    }

    fn from_capsules(
        layout: VectorLabelLayout,
        config: EmbossLabelConfig,
        origin_mm: Point3<f64>,
        tangent_u: Vec3,
        tangent_v: Vec3,
        mean_normal: Vec3,
        capsules: Vec<CapsuleSdf>,
    ) -> OpResult<Self> {
        if capsules.is_empty() {
            return Err(OpError::invalid_parameter(
                "capsules",
                "EmbossedLabelField requires at least one capsule",
            ));
        }
        let mut core_min = capsules[0].start_mm;
        let mut core_max = capsules[0].start_mm;
        let mut max_radius_mm = 0.0_f64;
        for cap in &capsules {
            cap.validate()?;
            max_radius_mm = max_radius_mm.max(cap.radius_mm);
            for pt in [cap.start_mm, cap.end_mm] {
                core_min.x = core_min.x.min(pt.x);
                core_min.y = core_min.y.min(pt.y);
                core_min.z = core_min.z.min(pt.z);
                core_max.x = core_max.x.max(pt.x);
                core_max.y = core_max.y.max(pt.y);
                core_max.z = core_max.z.max(pt.z);
            }
        }
        let field = Self {
            text: layout.text.clone(),
            config,
            layout,
            origin_mm,
            tangent_u,
            tangent_v,
            mean_normal,
            capsules,
            core_min_mm: core_min,
            core_max_mm: core_max,
            max_radius_mm,
        };
        field.validate()?;
        Ok(field)
    }

    /// Validates all capsules and label invariants.
    pub fn validate(&self) -> OpResult<()> {
        self.config.validate()?;
        if self.capsules.is_empty() {
            return Err(OpError::invalid_parameter(
                "capsules",
                "EmbossedLabelField contains no capsules",
            ));
        }
        for cap in &self.capsules {
            cap.validate()?;
        }
        Ok(())
    }

    /// Returns the embossed text string (e.g., `"1mm"`, `"2mm"`, `"3mm"`).
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Returns the embossing configuration.
    pub const fn config(&self) -> &EmbossLabelConfig {
        &self.config
    }

    /// Returns the 2D layout metadata.
    pub const fn layout(&self) -> &VectorLabelLayout {
        &self.layout
    }

    /// Returns the label's origin point (`mm`).
    pub const fn origin_mm(&self) -> Point3<f64> {
        self.origin_mm
    }

    /// Returns the orthonormal patch frame `(tangent_u, tangent_v, mean_normal)`.
    pub const fn frame(&self) -> (Vec3, Vec3, Vec3) {
        (self.tangent_u, self.tangent_v, self.mean_normal)
    }

    /// Returns all 3D capsule segments forming the embossed label.
    pub fn capsules(&self) -> &[CapsuleSdf] {
        &self.capsules
    }

    /// Returns conservative 3D AABB `(min, max)` enclosing the full embossed label (`mm`).
    #[inline]
    pub fn bounds(&self) -> (Point3<f64>, Point3<f64>) {
        let pad = Vector3::repeat(self.max_radius_mm);
        (self.core_min_mm - pad, self.core_max_mm + pad)
    }

    /// Fast O(1) lower bound on `self.eval(p)` from the core segment AABB (`mm`).
    #[inline]
    pub fn lower_bound_point(&self, p: Point3<f64>) -> f64 {
        let mut d2 = 0.0_f64;
        for axis in 0..3 {
            let v = p[axis];
            if v < self.core_min_mm[axis] {
                let d = self.core_min_mm[axis] - v;
                d2 += d * d;
            } else if v > self.core_max_mm[axis] {
                let d = v - self.core_max_mm[axis];
                d2 += d * d;
            }
        }
        d2.sqrt() - self.max_radius_mm
    }

    /// Evaluates the label SDF at `p` with finite coordinate validation.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in EmbossedLabelField::try_eval: {p:?}"
            )));
        }
        let v = self.eval(p);
        if !v.is_finite() {
            return Err(OpError::SdfError(format!(
                "EmbossedLabelField produced non-finite value {v} at {p:?}"
            )));
        }
        Ok(v)
    }

    /// Evaluates conservative 1-Lipschitz interval bounds over `[min, max]` with AABB validation.
    pub fn try_eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> OpResult<(f64, f64)> {
        validate_aabb(min, max)?;
        let (lo, hi) = self.eval_interval(min, max);
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(OpError::SdfError(format!(
                "EmbossedLabelField produced invalid interval ({lo}, {hi}) on [{min:?}, {max:?}]"
            )));
        }
        Ok((lo, hi))
    }
}

impl ScalarField for EmbossedLabelField {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        let mut best = f64::INFINITY;
        for cap in &self.capsules {
            let d = cap.eval(p);
            if !d.is_finite() {
                return f64::NAN;
            }
            best = best.min(d);
        }
        best
    }
}

impl IntervalField for EmbossedLabelField {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        let mut min_d2 = 0.0_f64;
        for axis in 0..3 {
            if max[axis] < self.core_min_mm[axis] {
                let d = self.core_min_mm[axis] - max[axis];
                min_d2 += d * d;
            } else if min[axis] > self.core_max_mm[axis] {
                let d = min[axis] - self.core_max_mm[axis];
                min_d2 += d * d;
            }
        }
        let d_box_min = min_d2.sqrt();
        const PAD: f64 = 1e-11;

        // O(1) exact outside fast-path when query box is clear of the label capsules.
        if d_box_min > self.max_radius_mm + 0.25 {
            let mut max_d2 = 0.0_f64;
            for axis in 0..3 {
                let far = (min[axis] - self.core_min_mm[axis])
                    .abs()
                    .max((min[axis] - self.core_max_mm[axis]).abs())
                    .max((max[axis] - self.core_min_mm[axis]).abs())
                    .max((max[axis] - self.core_max_mm[axis]).abs());
                max_d2 += far * far;
            }
            let d_box_max = max_d2.sqrt();
            return (
                d_box_min - self.max_radius_mm - PAD,
                d_box_max - self.max_radius_mm + PAD,
            );
        }

        let (lo, hi) = eval_lipschitz_interval(self, min, max, 1.0);
        if !lo.is_finite() || !hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        (lo - PAD, hi + PAD)
    }
}

impl BatchIntervalField for EmbossedLabelField {}

/// Quantitative manifold, positive relief, and `0.4 mm`-nozzle readability report for an embossed shim.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbossVerificationReport {
    pub label: String,
    pub capsule_count: usize,
    pub connected_components: usize,
    pub embossed_vertex_count: usize,
    pub base_outer_vertex_count: usize,
    pub min_relief_mm: f64,
    pub max_relief_mm: f64,
    pub mean_peak_relief_mm: f64,
    pub stroke_width_mm: f64,
    pub min_inter_glyph_gap_mm: f64,
    pub stroke_probes_checked: usize,
    pub gap_probes_checked: usize,
    pub min_stroke_probe_relief_mm: f64,
    pub max_gap_probe_deviation_mm: f64,
}

/// Verifies that a meshed embossed [`VolumeShimField`] is a single watertight manifold with
/// positive relief inside `expected_relief_range_mm` (`[0.4, 0.6]` mm by default), stroke width
/// `>= 0.8 mm` (`>= 2x` `nozzle_mm`), continuous raised stroke geometry, and clean inter-glyph
/// separation on the meshed triangles.
pub fn verify_embossed_shim<S: IntervalField>(
    shim_mesh: &TriMesh,
    shim_field: &VolumeShimField<S>,
    nozzle_mm: f64,
    expected_relief_range_mm: [f64; 2],
) -> OpResult<EmbossVerificationReport> {
    if !nozzle_mm.is_finite() || nozzle_mm <= 0.0 {
        return Err(OpError::invalid_parameter(
            "nozzle_mm",
            "nozzle_mm must be finite and > 0 mm",
        ));
    }
    if expected_relief_range_mm.len() != 2
        || !expected_relief_range_mm[0].is_finite()
        || !expected_relief_range_mm[1].is_finite()
        || expected_relief_range_mm[0] > expected_relief_range_mm[1]
    {
        return Err(OpError::invalid_parameter(
            "expected_relief_range_mm",
            "expected_relief_range_mm must be finite [min, max] with min <= max",
        ));
    }

    let label = shim_field.emboss().ok_or_else(|| {
        OpError::invalid_parameter(
            "shim_field",
            "verify_embossed_shim requires a VolumeShimField with an attached EmbossedLabelField",
        )
    })?;

    shim_mesh.ensure_watertight_manifold()?;
    if shim_mesh.signed_volume() <= 0.0 {
        return Err(OpError::InvalidGeometry(
            "embossed volume shim mesh must have positive outward signed volume".to_string(),
        ));
    }
    let connected_components = shim_mesh.connected_components().len();
    if connected_components != 1 {
        return Err(OpError::InvalidGeometry(format!(
            "embossed volume shim mesh must be a single connected component, got {connected_components}"
        )));
    }

    let min_readable_stroke = (2.0 * nozzle_mm).max(0.8);
    if label.config().stroke_width_mm < min_readable_stroke {
        return Err(OpError::InvalidGeometry(format!(
            "embossed stroke_width_mm ({:.3} mm) < readable threshold {min_readable_stroke:.3} mm",
            label.config().stroke_width_mm
        )));
    }
    if label.layout().min_inter_glyph_gap_mm < 2.0 * nozzle_mm {
        return Err(OpError::InvalidGeometry(format!(
            "embossed inter-glyph gap ({:.3} mm) < 2x nozzle ({:.3} mm)",
            label.layout().min_inter_glyph_gap_mm,
            2.0 * nozzle_mm
        )));
    }

    let liner_outer = shim_field.liner_outer_sdf();
    let mask_sdf = shim_field.mask_sdf();
    let cfg = shim_field.config();
    let v_normals = shim_mesh.vertex_normals();

    let mut embossed_vertex_count = 0usize;
    let mut base_outer_vertex_count = 0usize;
    let mut min_relief_mm = f64::INFINITY;
    let mut max_relief_mm = f64::NEG_INFINITY;
    let mut peak_sum = 0.0_f64;
    let mut peak_count = 0usize;

    for (vi, v) in shim_mesh.vertices.iter().enumerate() {
        let p = v.to_point3();
        let d_outer = liner_outer.eval(p);
        let d_mask = mask_sdf.eval(p);
        let d_label = label.eval(p);
        if !d_outer.is_finite() || !d_mask.is_finite() || !d_label.is_finite() {
            return Err(OpError::SdfError(format!(
                "non-finite SDF sample at embossed mesh vertex {vi}"
            )));
        }
        if d_mask >= -0.3 {
            continue;
        }
        let local_t = cfg.local_thickness_from_mask_dist(d_mask);
        let approx_relief = d_outer - local_t;

        if d_label <= 0.12 && approx_relief > 0.05 {
            let g_outer = finite_diff_grad(liner_outer, p)?;
            let mut p_ns = p - g_outer * approx_relief;
            for _ in 0..3 {
                let do_ns = liner_outer.eval(p_ns);
                let dm_ns = mask_sdf.eval(p_ns);
                if !do_ns.is_finite() || !dm_ns.is_finite() {
                    break;
                }
                let t_ns = cfg.local_thickness_from_mask_dist(dm_ns);
                p_ns -= g_outer * (do_ns - t_ns).clamp(-2.0, 2.0);
            }
            let relief = (p - p_ns).dot(&g_outer);
            embossed_vertex_count += 1;
            min_relief_mm = min_relief_mm.min(relief);
            max_relief_mm = max_relief_mm.max(relief);
            if relief >= 0.70 * label.config().relief_mm {
                peak_sum += relief;
                peak_count += 1;
            }
        } else if d_label > 0.50 && d_mask < -(cfg.feather_border_mm + 0.5) {
            let g_outer = finite_diff_grad(liner_outer, p)?;
            let vn = Vector3::new(v_normals[vi].x, v_normals[vi].y, v_normals[vi].z);
            if vn.dot(&g_outer) > 0.5 {
                base_outer_vertex_count += 1;
            }
        }
    }

    if embossed_vertex_count == 0 {
        return Err(OpError::InvalidGeometry(
            "meshed embossed shim contains zero embossed label vertices above non-skin surface"
                .to_string(),
        ));
    }
    if max_relief_mm < expected_relief_range_mm[0] || max_relief_mm > expected_relief_range_mm[1] {
        return Err(OpError::InvalidGeometry(format!(
            "measured embossed max relief ({max_relief_mm:.4} mm) outside expected [{:.2}, {:.2}] mm",
            expected_relief_range_mm[0], expected_relief_range_mm[1]
        )));
    }
    let mean_peak_relief_mm = if peak_count > 0 {
        peak_sum / (peak_count as f64)
    } else {
        max_relief_mm
    };

    // Raycast directly against the meshed TriMesh at stroke midpoints and inter-glyph gaps
    // to verify continuous raised strokes and unbridged readability at `nozzle_mm`.
    let tris: Vec<[Point3<f64>; 3]> = shim_mesh
        .faces
        .iter()
        .map(|&[a, b, c]| {
            [
                shim_mesh.vertices[a].to_point3(),
                shim_mesh.vertices[b].to_point3(),
                shim_mesh.vertices[c].to_point3(),
            ]
        })
        .collect();

    let (u_vec, v_vec, _) = label.frame();
    let u_axis = Vector3::new(u_vec.x, u_vec.y, u_vec.z).normalize();
    let v_axis = Vector3::new(v_vec.x, v_vec.y, v_vec.z).normalize();
    let r = 0.5 * label.config().stroke_width_mm;
    let centerline_offset = label.config().relief_mm - r;

    let mut stroke_probes_checked = 0usize;
    let mut min_stroke_probe_relief_mm = f64::INFINITY;
    let stride = (label.capsules().len() / 24).max(1);
    for cap in label.capsules().iter().step_by(stride) {
        let mid_cap = nalgebra::center(&cap.start_mm, &cap.end_mm);
        let n_local = finite_diff_grad(liner_outer, mid_cap)?;
        let p_nonskin = mid_cap - n_local * centerline_offset;
        if let Some(hit_h) = raycast_outer_height(&tris, p_nonskin, n_local) {
            stroke_probes_checked += 1;
            min_stroke_probe_relief_mm = min_stroke_probe_relief_mm.min(hit_h);
            if hit_h < expected_relief_range_mm[0] * 0.70 {
                return Err(OpError::InvalidGeometry(format!(
                    "embossed stroke probe at {p_nonskin:?} has broken relief {hit_h:.4} mm"
                )));
            }
        }
    }
    if stroke_probes_checked == 0 {
        return Err(OpError::InvalidGeometry(
            "no stroke probes intersected the embossed mesh".to_string(),
        ));
    }

    let mut gap_probes_checked = 0usize;
    let mut max_gap_probe_deviation_mm = 0.0_f64;
    let origin = label.origin_mm();
    for win in label.layout().glyph_bounds_2d.windows(2) {
        let gap_u = 0.5 * (win[0].2[0] + win[1].1[0]);
        let gap_v = 0.5 * (win[0].1[1].min(win[1].1[1]) + win[0].2[1].max(win[1].2[1]));
        let seed = origin + u_axis * gap_u + v_axis * gap_v;
        let (p_outer, n_outer) = project_to_surface(liner_outer, seed)?;
        let d_mask = mask_sdf.eval(p_outer);
        if d_mask <= -0.5 {
            let local_t = cfg.local_thickness_from_mask_dist(d_mask);
            let mut p_ns = p_outer + n_outer * local_t;
            for _ in 0..3 {
                let d_o = liner_outer.eval(p_ns);
                let d_m = mask_sdf.eval(p_ns);
                let t_here = cfg.local_thickness_from_mask_dist(d_m);
                let g = finite_diff_grad(liner_outer, p_ns)?;
                p_ns -= g * (d_o - t_here).clamp(-2.0, 2.0);
            }
            let n_ns = finite_diff_grad(liner_outer, p_ns)?;
            if let Some(hit_h) = raycast_outer_height(&tris, p_ns, n_ns) {
                gap_probes_checked += 1;
                max_gap_probe_deviation_mm = max_gap_probe_deviation_mm.max(hit_h.abs());
                if hit_h.abs() > 0.16 {
                    return Err(OpError::InvalidGeometry(format!(
                        "inter-glyph gap bridged at gap_u={gap_u:.2} mm: height {hit_h:.4} mm"
                    )));
                }
            }
        }
    }

    Ok(EmbossVerificationReport {
        label: label.text().to_string(),
        capsule_count: label.capsules().len(),
        connected_components,
        embossed_vertex_count,
        base_outer_vertex_count,
        min_relief_mm,
        max_relief_mm,
        mean_peak_relief_mm,
        stroke_width_mm: label.config().stroke_width_mm,
        min_inter_glyph_gap_mm: label.layout().min_inter_glyph_gap_mm,
        stroke_probes_checked,
        gap_probes_checked,
        min_stroke_probe_relief_mm,
        max_gap_probe_deviation_mm,
    })
}

fn normalize_vec(v: Vec3, name: &str) -> OpResult<Vector3<f64>> {
    let vec = Vector3::new(v.x, v.y, v.z);
    let len = vec.norm();
    if !len.is_finite() || len <= 1e-9 {
        return Err(OpError::invalid_parameter(
            name,
            format!("{name} must be a non-zero finite vector"),
        ));
    }
    Ok(vec / len)
}

fn orthonormal_patch_frame(
    patch: &AnatomicalPatch,
) -> OpResult<(Vector3<f64>, Vector3<f64>, Vector3<f64>)> {
    let n = normalize_vec(patch.mean_normal, "patch.mean_normal")?;
    let raw_u = normalize_vec(patch.pca_tangent_u, "patch.pca_tangent_u")?;
    let u_proj = raw_u - n * raw_u.dot(&n);
    let u_len = u_proj.norm();
    let u = if u_len > 1e-6 {
        u_proj / u_len
    } else {
        normalize_vec(patch.pca_tangent_v, "patch.pca_tangent_v")?
    };
    let v = n.cross(&u);
    let v_len = v.norm();
    if !v_len.is_finite() || v_len <= 1e-6 {
        return Err(OpError::InvalidGeometry(
            "degenerate AnatomicalPatch tangent frame".to_string(),
        ));
    }
    Ok((u, v / v_len, n))
}

fn find_best_patch_anchor<S: ScalarField>(
    liner_outer_sdf: &S,
    mask_sdf: &PatchMaskSdf,
    patch: &AnatomicalPatch,
    u_axis: Vector3<f64>,
    v_axis: Vector3<f64>,
    layout: &VectorLabelLayout,
) -> OpResult<Point3<f64>> {
    let centroid = patch.center_mm.to_point3();
    let mut u_min = 0.0_f64;
    let mut u_max = 0.0_f64;
    let mut v_min = 0.0_f64;
    let mut v_max = 0.0_f64;
    for &vert in &patch.submesh.vertices {
        let d = vert.to_point3() - centroid;
        let u = d.dot(&u_axis);
        let v = d.dot(&v_axis);
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }

    let bbox_mid = centroid + u_axis * (0.5 * (u_min + u_max)) + v_axis * (0.5 * (v_min + v_max));
    let half_w = 0.5 * layout.width_mm;
    let half_h = 0.5 * layout.height_mm;
    let corners = [
        [0.0, 0.0],
        [-half_w, -half_h],
        [half_w, -half_h],
        [-half_w, half_h],
        [half_w, half_h],
    ];

    let mut best_anchor = None;
    let mut best_worst_mask = f64::INFINITY;
    for candidate in [centroid, bbox_mid] {
        let Ok((anchor, _)) = project_to_surface(liner_outer_sdf, candidate) else {
            continue;
        };
        let mut worst_mask = f64::NEG_INFINITY;
        let mut valid = true;
        for [cu, cv] in corners {
            let Ok((pt, _)) = project_to_surface(liner_outer_sdf, anchor + u_axis * cu + v_axis * cv) else {
                valid = false;
                break;
            };
            let dm = mask_sdf.eval(pt);
            if !dm.is_finite() {
                valid = false;
                break;
            }
            worst_mask = worst_mask.max(dm);
        }
        if valid && worst_mask < best_worst_mask {
            best_worst_mask = worst_mask;
            best_anchor = Some(anchor);
        }
    }

    best_anchor.ok_or_else(|| {
        OpError::InvalidGeometry(
            "failed to project embossed label anchor onto liner_outer_sdf".to_string(),
        )
    })
}

fn raycast_outer_height(
    tris: &[[Point3<f64>; 3]],
    origin: Point3<f64>,
    dir: Vector3<f64>,
) -> Option<f64> {
    let mut best_t: Option<f64> = None;
    for &[v0, v1, v2] in tris {
        let e1 = v1 - v0;
        let e2 = v2 - v0;
        let h = dir.cross(&e2);
        let a = e1.dot(&h);
        if a.abs() < 1e-10 {
            continue;
        }
        let f = 1.0 / a;
        let s = origin - v0;
        let u = f * s.dot(&h);
        if !(-1e-6..=1.0 + 1e-6).contains(&u) {
            continue;
        }
        let q = s.cross(&e1);
        let v = f * dir.dot(&q);
        if v < -1e-6 || u + v > 1.0 + 1e-6 {
            continue;
        }
        let t = f * e2.dot(&q);
        if (-0.4..=2.0).contains(&t) {
            best_t = Some(match best_t {
                Some(prev) => prev.max(t),
                None => t,
            });
        }
    }
    best_t
}
