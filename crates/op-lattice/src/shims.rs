//! Parametric snap-in volume shim kit (`1.0 / 2.0 / 3.0 mm`), C² smoothstep5 perimeter
//! feathering, 45°-beveled alignment keying nubs, and shared female [`ShimDetentField`]
//! pockets for [`MatedLinerField`](crate::mating::MatedLinerField) (`I2-011`).
//!
//! All coordinates are strictly in millimeters (`mm`, right-handed Z-up with `+Z` proximal).
//! Sign convention: `< 0` inside solid (or inside female detent pocket for [`ShimDetentField`]),
//! `0` on surface, `> 0` outside.

use nalgebra::{Point3, Vector3};
use op_core::{
    eval_lipschitz_interval, math3d, validate_aabb, IntervalField, OpError, OpResult, ScalarField,
    TriMesh, Vec3,
};
use op_rectify::{AnatomicalPatch, PatchMaskSdf};
use serde::{Deserialize, Serialize};

use crate::emboss::{format_shim_thickness_label, EmbossLabelConfig, EmbossedLabelField};
use crate::mesher::{BatchIntervalField, MesherConfig};

/// Standard snap-in volume shim kit thicknesses (`mm`).
pub const SHIM_KIT_THICKNESSES_MM: [f64; 3] = [1.0, 2.0, 3.0];

/// Default smoothstep5 perimeter feathering border width (`mm`).
pub const DEFAULT_FEATHER_BORDER_MM: f64 = 10.0;

/// Default minimum perimeter edge thickness (`mm`, `>= 3 * 0.2 mm` FFF layer height).
pub const DEFAULT_FEATHER_EDGE_MM: f64 = 0.6;

/// Default alignment keying nub base diameter at `liner_outer == 0` (`mm`).
pub const DEFAULT_KEY_NUB_DIAMETER_MM: f64 = 5.0;

/// Default alignment keying nub inward protrusion depth (`mm`).
pub const DEFAULT_KEY_NUB_HEIGHT_MM: f64 = 1.2;

/// Default radial/axial clearance added to female liner detent pockets (`mm`).
pub const DEFAULT_KEY_CLEARANCE_MM: f64 = 0.30;

/// Minimum FFF mating clearance enforced for snap-in shim keying nubs (`mm`).
pub const MIN_KEY_CLEARANCE_MM: f64 = 0.25;

/// Default inward anchor root depth extending a male nub into the shim body (`mm`).
pub const DEFAULT_NUB_ANCHOR_MM: f64 = 0.35;

/// Parametric configuration for a snap-in [`VolumeShimField`] and its [`ShimDetentField`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VolumeShimConfig {
    /// Nominal full shim thickness inside the feathered interior (`1.0`, `2.0`, or `3.0` mm).
    pub thickness_mm: f64,
    /// Perimeter C² smoothstep5 taper border width inward from the patch boundary (`mm`, default `10.0`).
    pub feather_border_mm: f64,
    /// Minimum perimeter edge thickness at the patch boundary (`mm`, default `0.6`).
    pub feather_edge_mm: f64,
    /// Base diameter of each 45°-beveled alignment keying nub at `liner_outer == 0` (`mm`, default `5.0`).
    pub key_nub_diameter_mm: f64,
    /// Inward protrusion height of each alignment keying nub (`mm`, default `1.2`).
    pub key_nub_height_mm: f64,
    /// Mating clearance expanded on the female detent pockets (`mm`, default `0.30`, `>= 0.25`).
    pub key_clearance_mm: f64,
    /// Number of alignment keying nubs placed deterministically inside the patch (`>= 1`, default `2`).
    #[serde(default = "default_key_nub_count")]
    pub key_nub_count: usize,
}

const fn default_key_nub_count() -> usize {
    2
}

impl Default for VolumeShimConfig {
    fn default() -> Self {
        Self {
            thickness_mm: 2.0,
            feather_border_mm: DEFAULT_FEATHER_BORDER_MM,
            feather_edge_mm: DEFAULT_FEATHER_EDGE_MM,
            key_nub_diameter_mm: DEFAULT_KEY_NUB_DIAMETER_MM,
            key_nub_height_mm: DEFAULT_KEY_NUB_HEIGHT_MM,
            key_clearance_mm: DEFAULT_KEY_CLEARANCE_MM,
            key_nub_count: 2,
        }
    }
}

impl VolumeShimConfig {
    /// Creates and validates a [`VolumeShimConfig`] for `thickness_mm` (`1.0`, `2.0`, or `3.0` mm).
    pub fn with_thickness(thickness_mm: f64) -> OpResult<Self> {
        let cfg = Self {
            thickness_mm,
            ..Self::default()
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Returns the standard 3-piece snap-in shim kit configurations (`[1.0, 2.0, 3.0]` mm).
    pub fn standard_kit() -> [Self; 3] {
        [
            Self {
                thickness_mm: 1.0,
                ..Self::default()
            },
            Self {
                thickness_mm: 2.0,
                ..Self::default()
            },
            Self {
                thickness_mm: 3.0,
                ..Self::default()
            },
        ]
    }

    /// Validates shim thickness, feathering dimensions, nub geometry, and FFF clearance.
    pub fn validate(&self) -> OpResult<()> {
        for (name, val) in [
            ("thickness_mm", self.thickness_mm),
            ("feather_border_mm", self.feather_border_mm),
            ("feather_edge_mm", self.feather_edge_mm),
            ("key_nub_diameter_mm", self.key_nub_diameter_mm),
            ("key_nub_height_mm", self.key_nub_height_mm),
            ("key_clearance_mm", self.key_clearance_mm),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(OpError::invalid_parameter(
                    name,
                    format!("{name} must be finite and > 0 mm"),
                ));
            }
        }
        if self.feather_edge_mm < 0.4 {
            return Err(OpError::invalid_parameter(
                "feather_edge_mm",
                format!(
                    "feather_edge_mm ({:.3} mm) must be >= 0.4 mm for FFF printability",
                    self.feather_edge_mm
                ),
            ));
        }
        if self.thickness_mm < self.feather_edge_mm || self.thickness_mm > 6.0 {
            return Err(OpError::invalid_parameter(
                "thickness_mm",
                format!(
                    "thickness_mm ({:.3} mm) must be within [feather_edge_mm ({:.3}), 6.0] mm",
                    self.thickness_mm, self.feather_edge_mm
                ),
            ));
        }
        if self.key_nub_diameter_mm < 2.0 {
            return Err(OpError::invalid_parameter(
                "key_nub_diameter_mm",
                "key_nub_diameter_mm must be >= 2.0 mm",
            ));
        }
        let max_bevel_height = 0.5 * self.key_nub_diameter_mm - 0.4;
        if self.key_nub_height_mm > max_bevel_height {
            return Err(OpError::invalid_parameter(
                "key_nub_height_mm",
                format!(
                    "key_nub_height_mm ({:.3} mm) leaves tip diameter < 0.8 mm at 45-deg bevel (max {max_bevel_height:.3} mm)",
                    self.key_nub_height_mm
                ),
            ));
        }
        if self.key_clearance_mm < MIN_KEY_CLEARANCE_MM {
            return Err(OpError::invalid_parameter(
                "key_clearance_mm",
                format!(
                    "key_clearance_mm ({:.3} mm) must be >= {MIN_KEY_CLEARANCE_MM:.2} mm to prevent binding",
                    self.key_clearance_mm
                ),
            ));
        }
        if !(1..=8).contains(&self.key_nub_count) {
            return Err(OpError::invalid_parameter(
                "key_nub_count",
                "key_nub_count must be within [1, 8]",
            ));
        }
        Ok(())
    }

    #[inline]
    fn resolved_anchor_mm(&self) -> f64 {
        DEFAULT_NUB_ANCHOR_MM.min(0.75 * self.feather_edge_mm)
    }

    /// Evaluates the C² smoothstep5 feathered local thickness (`mm`) given signed patch boundary
    /// distance `d_mask` (`<= 0` inside patch).
    #[inline]
    pub fn local_thickness_from_mask_dist(&self, d_mask: f64) -> f64 {
        let w = if d_mask >= 0.0 {
            0.0
        } else {
            let u = (-d_mask / self.feather_border_mm).clamp(0.0, 1.0);
            math3d::smoothstep5(u)
        };
        self.feather_edge_mm + (self.thickness_mm - self.feather_edge_mm) * w
    }
}

/// Single 45°-beveled conical-frustum alignment keying nub anchored on `liner_outer_sdf == 0`.
///
/// Sign convention for [`Self::eval_male`]: `< 0` inside the male nub solid, `0` on surface, `> 0` outside.
/// Exact 1-Lipschitz Euclidean SDF everywhere in 3D.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShimKeyNub {
    /// Surface anchor point on `liner_outer_sdf == 0` (`mm`).
    #[serde(with = "op_core::point3_serde")]
    pub center_mm: Point3<f64>,
    /// Outward unit surface normal at `center_mm` (pointing from liner toward shim).
    pub outward_normal: Vec3,
    /// Base diameter at `h = 0` (`mm`).
    pub diameter_mm: f64,
    /// Inward protrusion height along `-outward_normal` (`mm`).
    pub height_mm: f64,
    /// Root anchor depth extending into `+outward_normal` inside the shim body (`mm`).
    pub anchor_mm: f64,
}

impl ShimKeyNub {
    /// Validates finite coordinates, unit normal, positive dimensions, and 45°-bevel tip margin.
    pub fn validate(&self) -> OpResult<()> {
        if !self.center_mm.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::invalid_parameter(
                "nub.center_mm",
                "nub center_mm must have finite coordinates",
            ));
        }
        let n_norm = math3d::v_norm(self.outward_normal);
        if !n_norm.is_finite() || (n_norm - 1.0).abs() > 1e-3 {
            return Err(OpError::invalid_parameter(
                "nub.outward_normal",
                "nub outward_normal must be a finite unit vector",
            ));
        }
        for (name, val) in [
            ("nub.diameter_mm", self.diameter_mm),
            ("nub.height_mm", self.height_mm),
            ("nub.anchor_mm", self.anchor_mm),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(OpError::invalid_parameter(
                    name,
                    format!("{name} must be finite and > 0 mm"),
                ));
            }
        }
        if self.tip_diameter_mm() < 0.8 {
            return Err(OpError::invalid_parameter(
                "nub.height_mm",
                "45-deg beveled nub tip diameter must be >= 0.8 mm",
            ));
        }
        Ok(())
    }

    /// Returns the tip center point (`center_mm - height_mm * outward_normal`, `mm`).
    #[inline]
    pub fn tip_center_mm(&self) -> Point3<f64> {
        let n = self.unit_normal();
        self.center_mm - n * self.height_mm
    }

    /// Returns the 45°-beveled tip flat diameter (`diameter_mm - 2 * height_mm`, `mm`).
    #[inline]
    pub fn tip_diameter_mm(&self) -> f64 {
        self.diameter_mm - 2.0 * self.height_mm
    }

    #[inline]
    fn unit_normal(&self) -> Vector3<f64> {
        let n = Vector3::new(
            self.outward_normal.x,
            self.outward_normal.y,
            self.outward_normal.z,
        );
        let len = n.norm();
        if len > 1e-12 {
            n / len
        } else {
            Vector3::z()
        }
    }

    /// Evaluates the exact 1-Lipschitz 45°-beveled frustum SDF of the male keying nub (`mm`).
    #[inline]
    pub fn eval_male(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        let n = self.unit_normal();
        let v = p - self.center_mm;
        let h = v.dot(&n);
        let r = (v - n * h).norm();

        let h_bot = -self.height_mm;
        let h_top = self.anchor_mm;
        let r_bot = 0.5 * self.diameter_mm - self.height_mm;
        let r_top = 0.5 * self.diameter_mm + self.anchor_mm;

        let hh = 0.5 * (h_top - h_bot);
        let h_mid = 0.5 * (h_top + h_bot);
        let y = h - h_mid;

        let k1x = r_top;
        let k1y = hh;
        let k2x = r_top - r_bot;
        let k2y = 2.0 * hh;

        let r_cap = if y < 0.0 { r_bot } else { r_top };
        let ca_x = r - r.min(r_cap);
        let ca_y = y.abs() - hh;

        let k2_dot = k2x * k2x + k2y * k2y;
        let t = (((k1x - r) * k2x + (k1y - y) * k2y) / k2_dot).clamp(0.0, 1.0);
        let cb_x = r - k1x + k2x * t;
        let cb_y = y - k1y + k2y * t;

        let sign = if cb_x < 0.0 && ca_y < 0.0 { -1.0 } else { 1.0 };
        sign * (ca_x * ca_x + ca_y * ca_y).min(cb_x * cb_x + cb_y * cb_y).sqrt()
    }

    /// Evaluates the exact 1-Lipschitz female clearance pocket (`eval_male(p) - clearance_mm`).
    #[inline]
    pub fn eval_female_with_clearance(&self, p: Point3<f64>, clearance_mm: f64) -> f64 {
        self.eval_male(p) - clearance_mm
    }
}

/// Shared alignment keying nub and detent pocket field coupling [`VolumeShimField`] (male nubs)
/// with [`MatedLinerField`](crate::mating::MatedLinerField) (female `+clearance_mm` pockets).
///
/// [`ScalarField`] and [`IntervalField`] evaluate the **female clearance pocket SDF**
/// (`<= 0` inside the pocket cavity, `> 0` outside) so [`MatedLinerField`](crate::mating::MatedLinerField)
/// can subtract it directly via `max(..., -detent.eval(p))`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShimDetentField {
    nubs: Vec<ShimKeyNub>,
    clearance_mm: f64,
}

impl ShimDetentField {
    /// Constructs a [`ShimDetentField`] from explicit validated [`ShimKeyNub`] anchors and clearance.
    pub fn from_nubs(nubs: Vec<ShimKeyNub>, clearance_mm: f64) -> OpResult<Self> {
        if nubs.is_empty() {
            return Err(OpError::invalid_parameter(
                "nubs",
                "ShimDetentField requires at least one alignment keying nub",
            ));
        }
        if !clearance_mm.is_finite() || clearance_mm < MIN_KEY_CLEARANCE_MM {
            return Err(OpError::invalid_parameter(
                "clearance_mm",
                format!(
                    "ShimDetentField clearance_mm ({clearance_mm:.3} mm) must be finite and >= {MIN_KEY_CLEARANCE_MM:.2} mm"
                ),
            ));
        }
        for nub in &nubs {
            nub.validate()?;
        }
        let field = Self { nubs, clearance_mm };
        field.validate()?;
        Ok(field)
    }

    /// Deterministically places alignment keying nubs on `liner_outer_sdf == 0` inside `patch`
    /// using its [`PatchMaskSdf`].
    pub fn from_patch<S: ScalarField>(
        liner_outer_sdf: &S,
        patch: &AnatomicalPatch,
        config: &VolumeShimConfig,
    ) -> OpResult<Self> {
        let mask_sdf = patch.mask_sdf()?;
        Self::from_patch_and_mask(liner_outer_sdf, patch, &mask_sdf, config)
    }

    /// Deterministically places alignment keying nubs on `liner_outer_sdf == 0` inside `patch`
    /// using an explicit [`PatchMaskSdf`].
    pub fn from_patch_and_mask<S: ScalarField>(
        liner_outer_sdf: &S,
        patch: &AnatomicalPatch,
        mask_sdf: &PatchMaskSdf,
        config: &VolumeShimConfig,
    ) -> OpResult<Self> {
        config.validate()?;
        patch.submesh.validate()?;

        let safe_margin = 0.5 * config.key_nub_diameter_mm + config.key_clearance_mm + 1.2;
        let min_center_dist =
            config.key_nub_diameter_mm + 2.0 * config.key_clearance_mm + 2.0;

        let u_axis = Vector3::new(
            patch.pca_tangent_u.x,
            patch.pca_tangent_u.y,
            patch.pca_tangent_u.z,
        )
        .normalize();
        let v_axis = Vector3::new(
            patch.pca_tangent_v.x,
            patch.pca_tangent_v.y,
            patch.pca_tangent_v.z,
        )
        .normalize();
        let center = patch.center_mm.to_point3();

        let (u_min_sub, u_max_sub, v_min_sub, v_max_sub) =
            patch_tangent_extents(&patch.submesh, center, u_axis, v_axis);

        let anchor_mm = config.resolved_anchor_mm();
        let make_nub = |pt: Point3<f64>, n: Vector3<f64>| ShimKeyNub {
            center_mm: pt,
            outward_normal: Vec3::new(n.x, n.y, n.z),
            diameter_mm: config.key_nub_diameter_mm,
            height_mm: config.key_nub_height_mm,
            anchor_mm,
        };

        let mut nubs = Vec::with_capacity(config.key_nub_count);

        if config.key_nub_count == 1 {
            let (c0, n0) = project_safe_anchor(
                liner_outer_sdf,
                mask_sdf,
                &patch.submesh,
                center,
                safe_margin,
            )?;
            nubs.push(make_nub(c0, n0));
        } else if config.key_nub_count == 2 {
            let (u_pos, u_neg) = find_safe_axis_pair_extents(
                liner_outer_sdf,
                mask_sdf,
                center,
                u_axis,
                u_min_sub,
                u_max_sub,
                safe_margin,
            );
            let pair_u = try_place_axis_pair(
                liner_outer_sdf,
                mask_sdf,
                center,
                u_axis,
                u_pos,
                u_neg,
                safe_margin,
                min_center_dist,
            )?;

            let [(a0, n0), (a1, n1)] = match pair_u {
                Some(pair) => pair,
                None => {
                    let (v_pos, v_neg) = find_safe_axis_pair_extents(
                        liner_outer_sdf,
                        mask_sdf,
                        center,
                        v_axis,
                        v_min_sub,
                        v_max_sub,
                        safe_margin,
                    );
                    try_place_axis_pair(
                        liner_outer_sdf,
                        mask_sdf,
                        center,
                        v_axis,
                        v_pos,
                        v_neg,
                        safe_margin,
                        min_center_dist,
                    )?
                    .ok_or_else(|| {
                        OpError::InvalidGeometry(
                            "patch interior is too small to place 2 non-overlapping alignment keying nubs"
                                .to_string(),
                        )
                    })?
                }
            };
            nubs.push(make_nub(a0, n0));
            nubs.push(make_nub(a1, n1));
        } else {
            let (u_pos, u_neg) = find_safe_axis_pair_extents(
                liner_outer_sdf,
                mask_sdf,
                center,
                u_axis,
                u_min_sub,
                u_max_sub,
                safe_margin,
            );
            let (v_pos, v_neg) = find_safe_axis_pair_extents(
                liner_outer_sdf,
                mask_sdf,
                center,
                v_axis,
                v_min_sub,
                v_max_sub,
                safe_margin,
            );
            let ru = u_pos.min(u_neg);
            let rv = v_pos.min(v_neg);
            let mut placed = None;
            for frac in [0.55, 0.70, 0.85] {
                let mut cand = Vec::with_capacity(config.key_nub_count);
                let mut ok = true;
                for k in 0..config.key_nub_count {
                    let theta = std::f64::consts::TAU * (k as f64) / (config.key_nub_count as f64);
                    let (s, c) = theta.sin_cos();
                    let target = center + u_axis * (frac * ru * c) + v_axis * (frac * rv * s);
                    match project_to_surface(liner_outer_sdf, target) {
                        Ok((pt, n)) if mask_sdf.eval(pt) <= -safe_margin + 1e-6 => {
                            cand.push(make_nub(pt, n));
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && pairwise_spacing_ok(&cand, min_center_dist) {
                    placed = Some(cand);
                    break;
                }
            }
            nubs = placed.ok_or_else(|| {
                OpError::InvalidGeometry(format!(
                    "patch interior cannot fit {} non-overlapping alignment keying nubs",
                    config.key_nub_count
                ))
            })?;
        }

        Self::from_nubs(nubs, config.key_clearance_mm)
    }

    /// Validates all nubs, clearance, and pairwise separation.
    pub fn validate(&self) -> OpResult<()> {
        if self.nubs.is_empty() {
            return Err(OpError::invalid_parameter(
                "nubs",
                "ShimDetentField requires at least one nub",
            ));
        }
        if !self.clearance_mm.is_finite() || self.clearance_mm < MIN_KEY_CLEARANCE_MM {
            return Err(OpError::invalid_parameter(
                "clearance_mm",
                format!(
                    "ShimDetentField clearance_mm must be >= {MIN_KEY_CLEARANCE_MM:.2} mm"
                ),
            ));
        }
        for nub in &self.nubs {
            nub.validate()?;
        }
        for i in 0..self.nubs.len() {
            for j in (i + 1)..self.nubs.len() {
                let min_d = 0.5 * (self.nubs[i].diameter_mm + self.nubs[j].diameter_mm)
                    + 2.0 * self.clearance_mm;
                let dist = (self.nubs[i].center_mm - self.nubs[j].center_mm).norm();
                if dist < min_d {
                    return Err(OpError::InvalidGeometry(format!(
                        "shim keying nubs {i} and {j} overlap or lack clearance: dist={dist:.3} mm < {min_d:.3} mm"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Returns the alignment keying nub anchors.
    pub fn nubs(&self) -> &[ShimKeyNub] {
        &self.nubs
    }

    /// Returns the female detent pocket radial/axial clearance (`mm`).
    #[inline]
    pub const fn clearance_mm(&self) -> f64 {
        self.clearance_mm
    }

    /// Returns the maximum radial/axial pocket depth into the liner outer surface (`mm`).
    #[inline]
    pub fn max_pocket_depth_mm(&self) -> f64 {
        self.nubs
            .iter()
            .map(|n| n.height_mm + self.clearance_mm)
            .fold(0.0_f64, f64::max)
    }

    /// Evaluates the union of the male alignment keying nubs (`<= 0` inside nub solid).
    #[inline]
    pub fn eval_male_nubs(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        let mut best = f64::INFINITY;
        for nub in &self.nubs {
            let d = nub.eval_male(p);
            if !d.is_finite() {
                return f64::NAN;
            }
            best = best.min(d);
        }
        best
    }

    /// Evaluates conservative 1-Lipschitz bounds for [`Self::eval_male_nubs`] over `[min, max]`.
    #[inline]
    pub fn eval_male_nubs_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        let (lo, hi) = eval_lipschitz_interval(&MaleNubsAdapter(self), min, max, 1.0);
        if !lo.is_finite() || !hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        const PAD: f64 = 1e-11;
        (lo - PAD, hi + PAD)
    }

    /// Evaluates the union of the female clearance pockets (`<= 0` inside clearance pocket).
    #[inline]
    pub fn eval_female_pockets(&self, p: Point3<f64>) -> f64 {
        self.eval_male_nubs(p) - self.clearance_mm
    }

    /// Evaluates conservative 1-Lipschitz bounds for [`Self::eval_female_pockets`] over `[min, max]`.
    #[inline]
    pub fn eval_female_pockets_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (lo, hi) = self.eval_male_nubs_interval(min, max);
        if !lo.is_finite() || !hi.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        (lo - self.clearance_mm, hi - self.clearance_mm)
    }

    /// Evaluates the female detent pocket SDF at `p` with finite validation.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in ShimDetentField::try_eval: {p:?}"
            )));
        }
        let v = self.eval_female_pockets(p);
        if !v.is_finite() {
            return Err(OpError::SdfError(format!(
                "ShimDetentField produced non-finite value {v} at {p:?}"
            )));
        }
        Ok(v)
    }
}

struct MaleNubsAdapter<'a>(&'a ShimDetentField);

impl ScalarField for MaleNubsAdapter<'_> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.0.eval_male_nubs(p)
    }
}

impl ScalarField for ShimDetentField {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.eval_female_pockets(p)
    }
}

impl IntervalField for ShimDetentField {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        self.eval_female_pockets_interval(min, max)
    }
}

impl BatchIntervalField for ShimDetentField {}

/// Parametric snap-in volume shim SDF conforming directly to `liner_outer_sdf` (`<= 0` inside
/// shim solid, `0` on surface, `> 0` outside) with C² smoothstep5 perimeter feathering down to
/// `feather_edge_mm` and 45°-beveled alignment keying nubs on the liner-facing side.
#[derive(Debug, Clone)]
pub struct VolumeShimField<S> {
    liner_outer_sdf: S,
    mask_sdf: PatchMaskSdf,
    patch: AnatomicalPatch,
    config: VolumeShimConfig,
    detents: ShimDetentField,
    emboss: Option<EmbossedLabelField>,
}

impl<S> VolumeShimField<S> {
    /// Builds a [`VolumeShimField`] reusing a precomputed [`ShimDetentField`] (used by
    /// [`build_volume_shim_kit`] so 1mm/2mm/3mm shims share identical keying pockets).
    pub fn with_detents(
        liner_outer_sdf: S,
        patch: &AnatomicalPatch,
        mask_sdf: PatchMaskSdf,
        config: VolumeShimConfig,
        detents: ShimDetentField,
    ) -> OpResult<Self> {
        config.validate()?;
        patch.submesh.validate()?;
        detents.validate()?;
        Ok(Self {
            liner_outer_sdf,
            mask_sdf,
            patch: patch.clone(),
            config,
            detents,
            emboss: None,
        })
    }

    /// Returns the underlying `liner_outer_sdf`.
    pub fn liner_outer_sdf(&self) -> &S {
        &self.liner_outer_sdf
    }

    /// Returns the patch boundary SDF.
    pub const fn mask_sdf(&self) -> &PatchMaskSdf {
        &self.mask_sdf
    }

    /// Returns the parent [`AnatomicalPatch`] (including its PCA frame `(u, v, mean_normal)`).
    pub const fn patch(&self) -> &AnatomicalPatch {
        &self.patch
    }

    /// Returns the shim configuration.
    pub const fn config(&self) -> &VolumeShimConfig {
        &self.config
    }

    /// Returns the shared [`ShimDetentField`].
    pub const fn detents(&self) -> &ShimDetentField {
        &self.detents
    }

    /// Returns the optional non-skin embossed [`EmbossedLabelField`].
    pub const fn emboss(&self) -> Option<&EmbossedLabelField> {
        self.emboss.as_ref()
    }

    /// Attaches a prebuilt [`EmbossedLabelField`] onto the non-skin outer surface of this shim.
    pub fn with_embossed_label_field(mut self, label: EmbossedLabelField) -> OpResult<Self> {
        label.validate()?;
        self.emboss = Some(label);
        Ok(self)
    }

    /// Evaluates the C² smoothstep5 feathered local thickness (`mm`) given signed patch boundary
    /// distance `d_mask` (`<= 0` inside patch).
    #[inline]
    pub fn local_thickness_from_mask_dist(&self, d_mask: f64) -> f64 {
        self.config.local_thickness_from_mask_dist(d_mask)
    }

    /// Evaluates the feathered local shim thickness (`mm`) at 3D point `p`.
    #[inline]
    pub fn local_thickness_at(&self, p: Point3<f64>) -> f64 {
        let d_mask = self.mask_sdf.eval(p);
        if !d_mask.is_finite() {
            return f64::NAN;
        }
        self.local_thickness_from_mask_dist(d_mask)
    }

    /// Evaluates conservative `(min, max)` bounds on feathered local thickness (`mm`) over `[min, max]`.
    #[inline]
    pub fn local_thickness_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (m_lo, m_hi) = self.mask_sdf.eval_interval(min, max);
        if !m_lo.is_finite() || !m_hi.is_finite() || m_lo > m_hi {
            return (f64::NAN, f64::NAN);
        }
        self.local_thickness_interval_from_mask(m_lo, m_hi)
    }

    #[inline]
    fn local_thickness_interval_from_mask(&self, m_lo: f64, m_hi: f64) -> (f64, f64) {
        let w_lo = if m_hi >= 0.0 {
            0.0
        } else {
            math3d::smoothstep5((-m_hi / self.config.feather_border_mm).clamp(0.0, 1.0))
        };
        let w_hi = if m_lo >= 0.0 {
            0.0
        } else {
            math3d::smoothstep5((-m_lo / self.config.feather_border_mm).clamp(0.0, 1.0))
        };
        let span = self.config.thickness_mm - self.config.feather_edge_mm;
        (
            self.config.feather_edge_mm + span * w_lo,
            self.config.feather_edge_mm + span * w_hi,
        )
    }

    /// Returns a [`MesherConfig`] whose voxel diagonal `h * sqrt(3)` is strictly smaller than
    /// `config.feather_edge_mm` (default `0.30 mm` for a `0.60 mm` feather edge), preventing
    /// tetrahedra from bridging opposite faces of the thin perimeter wall or blurring embossed strokes.
    pub fn suggested_mesher_config(&self) -> OpResult<MesherConfig> {
        let mut max_safe_h = (self.config.feather_edge_mm / 3.0_f64.sqrt()) * 0.88;
        if let Some(label) = &self.emboss {
            max_safe_h = max_safe_h.min(0.30 * label.config().stroke_width_mm);
        }
        MesherConfig::with_voxel_size(max_safe_h.min(0.50))
    }
}

impl<S: ScalarField> VolumeShimField<S> {
    /// Builds a [`VolumeShimField`] directly from `liner_outer_sdf` (e.g. `CoupledSdfs::liner_outer_sdf()`),
    /// an extracted [`AnatomicalPatch`], and [`VolumeShimConfig`].
    pub fn new(
        liner_outer_sdf: S,
        patch: &AnatomicalPatch,
        config: VolumeShimConfig,
    ) -> OpResult<Self> {
        let mask_sdf = patch.mask_sdf()?;
        Self::with_mask_sdf(liner_outer_sdf, patch, mask_sdf, config)
    }

    /// Builds a [`VolumeShimField`] using an explicit [`PatchMaskSdf`].
    pub fn with_mask_sdf(
        liner_outer_sdf: S,
        patch: &AnatomicalPatch,
        mask_sdf: PatchMaskSdf,
        config: VolumeShimConfig,
    ) -> OpResult<Self> {
        config.validate()?;
        let detents = ShimDetentField::from_patch_and_mask(&liner_outer_sdf, patch, &mask_sdf, &config)?;
        Self::with_detents(liner_outer_sdf, patch, mask_sdf, config, detents)
    }

    /// Maps an arbitrary `label_text` (characters `0`–`9`, `m`, `L`, `R`, `.`) onto the
    /// non-skin surface of this shim using its [`AnatomicalPatch`] PCA tangent frame.
    pub fn with_embossed_label(
        self,
        label_text: &str,
        label_config: EmbossLabelConfig,
    ) -> OpResult<Self> {
        let label = EmbossedLabelField::from_shim_field(&self, label_text, label_config)?;
        self.with_embossed_label_field(label)
    }

    /// Maps the canonical thickness label (`"1mm"`, `"2mm"`, `"3mm"`) onto the non-skin surface.
    pub fn with_thickness_label(self, label_config: EmbossLabelConfig) -> OpResult<Self> {
        let text = format_shim_thickness_label(self.config.thickness_mm)?;
        self.with_embossed_label(&text, label_config)
    }

    /// Evaluates the shim body SDF without alignment keying nubs (`<= 0` inside feathered shell).
    #[inline]
    pub fn eval_body_only(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        let d_outer = self.liner_outer_sdf.eval(p);
        let d_mask = self.mask_sdf.eval(p);
        if !d_outer.is_finite() || !d_mask.is_finite() {
            return f64::NAN;
        }
        let local_t = self.local_thickness_from_mask_dist(d_mask);
        let shell = (-d_outer).max(d_outer - local_t);
        shell.max(d_mask)
    }

    /// Evaluates the shim SDF at `p` with finite validation.
    pub fn try_eval(&self, p: Point3<f64>) -> OpResult<f64> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in VolumeShimField::try_eval: {p:?}"
            )));
        }
        let v = self.eval(p);
        if !v.is_finite() {
            return Err(OpError::SdfError(format!(
                "VolumeShimField produced non-finite value {v} at {p:?}"
            )));
        }
        Ok(v)
    }

    /// Returns a tight, conservative 3D AABB `(min, max)` enclosing the full shim and keying nubs (`mm`).
    pub fn suggested_bounds(&self) -> OpResult<(Point3<f64>, Point3<f64>)> {
        let (sub_min, sub_max) = self.patch.submesh.bounds_points()?;
        // Estimate liner offset between patch.submesh (limb surface) and liner_outer_sdf == 0.
        let mut max_limb_to_outer = 0.0_f64;
        for v in self.patch.submesh.vertices.iter().step_by(
            (self.patch.submesh.vertices.len() / 16).max(1),
        ) {
            let d = self.liner_outer_sdf.eval(v.to_point3());
            if d.is_finite() {
                max_limb_to_outer = max_limb_to_outer.max(-d);
            }
        }
        let mut pad = max_limb_to_outer + self.config.thickness_mm + self.config.key_nub_height_mm + 4.0;
        if let Some(label) = &self.emboss {
            pad = pad.max(max_limb_to_outer + self.config.thickness_mm + label.config().relief_mm + 4.0);
        }
        let mut bmin = Point3::new(sub_min.x - pad, sub_min.y - pad, sub_min.z - pad);
        let mut bmax = Point3::new(sub_max.x + pad, sub_max.y + pad, sub_max.z + pad);

        // Also ensure all nub tips/bases are conservatively enclosed.
        for nub in self.detents.nubs() {
            let r_pad = 0.5 * nub.diameter_mm + nub.height_mm + 2.0;
            for pt in [nub.center_mm, nub.tip_center_mm()] {
                bmin.x = bmin.x.min(pt.x - r_pad);
                bmin.y = bmin.y.min(pt.y - r_pad);
                bmin.z = bmin.z.min(pt.z - r_pad);
                bmax.x = bmax.x.max(pt.x + r_pad);
                bmax.y = bmax.y.max(pt.y + r_pad);
                bmax.z = bmax.z.max(pt.z + r_pad);
            }
        }
        if let Some(label) = &self.emboss {
            let (lmin, lmax) = label.bounds();
            bmin.x = bmin.x.min(lmin.x - 2.0);
            bmin.y = bmin.y.min(lmin.y - 2.0);
            bmin.z = bmin.z.min(lmin.z - 2.0);
            bmax.x = bmax.x.max(lmax.x + 2.0);
            bmax.y = bmax.y.max(lmax.y + 2.0);
            bmax.z = bmax.z.max(lmax.z + 2.0);
        }
        Ok((bmin, bmax))
    }
}

impl<S: IntervalField> VolumeShimField<S> {
    /// Evaluates conservative interval bounds over `[min, max]` with AABB validation.
    pub fn try_eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> OpResult<(f64, f64)> {
        validate_aabb(min, max)?;
        let (lo, hi) = self.eval_interval(min, max);
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(OpError::SdfError(format!(
                "VolumeShimField produced invalid interval ({lo}, {hi}) on [{min:?}, {max:?}]"
            )));
        }
        Ok((lo, hi))
    }
}

impl<S: ScalarField> ScalarField for VolumeShimField<S> {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        let d_outer = self.liner_outer_sdf.eval(p);
        let d_mask = self.mask_sdf.eval(p);
        if !d_outer.is_finite() || !d_mask.is_finite() {
            return f64::NAN;
        }
        let local_t = self.local_thickness_from_mask_dist(d_mask);
        let shell = (-d_outer).max(d_outer - local_t);
        let body = shell.max(d_mask);

        let nubs = self.detents.eval_male_nubs(p);
        if !nubs.is_finite() {
            return f64::NAN;
        }
        let mut res = body.min(nubs.max(d_mask));
        if let Some(label) = &self.emboss {
            if label.lower_bound_point(p) < res {
                let d_label = label.eval(p);
                if !d_label.is_finite() {
                    return f64::NAN;
                }
                let clipped_label = d_label.max(0.15 - d_outer).max(d_mask);
                res = res.min(clipped_label);
            }
        }
        res
    }
}

impl<S: IntervalField> IntervalField for VolumeShimField<S> {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        if validate_aabb(min, max).is_err() {
            return (f64::NAN, f64::NAN);
        }
        let (do_lo, do_hi) = self.liner_outer_sdf.eval_interval(min, max);
        let (nub_lo, nub_hi) = self.detents.eval_male_nubs_interval(min, max);
        if !do_lo.is_finite() || !do_hi.is_finite() || !nub_lo.is_finite() || !nub_hi.is_finite()
            || do_lo > do_hi
            || nub_lo > nub_hi
        {
            return (f64::NAN, f64::NAN);
        }
        let emb_iv = if let Some(label) = &self.emboss {
            let (elo, ehi) = label.eval_interval(min, max);
            if !elo.is_finite() || !ehi.is_finite() || elo > ehi {
                return (f64::NAN, f64::NAN);
            }
            Some((elo, ehi))
        } else {
            None
        };

        // Fast empty-outside pruning without touching the 3 BVHs inside PatchMaskSdf when the
        // shell + nubs + emboss already certify the box is strictly outside the shim.
        let emb_outside = emb_iv.map_or(true, |(elo, _)| elo.max(0.15 - do_hi) > 0.0);
        if nub_lo > 0.0 && emb_outside && (do_lo > self.config.thickness_mm || do_hi < 0.0) {
            if let Some(&ref_vec) = self
                .patch
                .boundary_loop_mm
                .first()
                .or_else(|| self.patch.all_boundary_loops_mm.first().and_then(|l| l.first()))
            {
                let shell_lo = (-do_hi).max(do_lo - self.config.thickness_mm);
                if shell_lo > 0.0 {
                    let shell_hi = (-do_lo).max(do_hi - self.config.feather_edge_mm);
                    let ref_pt = ref_vec.to_point3();
                    let center = nalgebra::center(&min, &max);
                    let half_diag = 0.5 * (max - min).norm();
                    let m_hi_bound = (center - ref_pt).norm() + half_diag + 1e-6;
                    let body_hi = shell_hi.max(m_hi_bound);
                    let cnub_hi = nub_hi.max(m_hi_bound);
                    let mut lo = shell_lo.min(nub_lo);
                    let mut hi = body_hi.min(cnub_hi);
                    if let Some((elo, ehi)) = emb_iv {
                        let cemb_lo = elo.max(0.15 - do_hi);
                        let cemb_hi = ehi.max(0.15 - do_lo).max(m_hi_bound);
                        lo = lo.min(cemb_lo);
                        hi = hi.min(cemb_hi);
                    }
                    return (lo, hi);
                }
            }
        }

        let (m_lo, m_hi) = self.mask_sdf.eval_interval(min, max);
        if !m_lo.is_finite() || !m_hi.is_finite() || m_lo > m_hi {
            return (f64::NAN, f64::NAN);
        }

        let (t_lo, t_hi) = self.local_thickness_interval_from_mask(m_lo, m_hi);
        let shell_lo = (-do_hi).max(do_lo - t_hi);
        let shell_hi = (-do_lo).max(do_hi - t_lo);
        let body_lo = shell_lo.max(m_lo);
        let body_hi = shell_hi.max(m_hi);

        let cnub_lo = nub_lo.max(m_lo);
        let cnub_hi = nub_hi.max(m_hi);
        let mut lo = body_lo.min(cnub_lo);
        let mut hi = body_hi.min(cnub_hi);
        if let Some((elo, ehi)) = emb_iv {
            let cemb_lo = elo.max(0.15 - do_hi).max(m_lo);
            let cemb_hi = ehi.max(0.15 - do_lo).max(m_hi);
            lo = lo.min(cemb_lo);
            hi = hi.min(cemb_hi);
        }
        (lo, hi)
    }
}

impl<S: IntervalField> BatchIntervalField for VolumeShimField<S> {
    fn eval_batch_into(&self, points: &[Point3<f64>], out: &mut Vec<f64>) -> OpResult<()> {
        out.clear();
        if points.is_empty() {
            return Ok(());
        }
        out.reserve(points.len());

        let mut bmin = points[0];
        let mut bmax = points[0];
        for &p in &points[1..] {
            if !p.coords.iter().all(|v| v.is_finite()) {
                return Err(OpError::SdfError(format!(
                    "non-finite query point in VolumeShimField::eval_batch_into: {p:?}"
                )));
            }
            bmin.x = bmin.x.min(p.x);
            bmin.y = bmin.y.min(p.y);
            bmin.z = bmin.z.min(p.z);
            bmax.x = bmax.x.max(p.x);
            bmax.y = bmax.y.max(p.y);
            bmax.z = bmax.z.max(p.z);
        }

        // If the entire batch AABB lies strictly inside the full-thickness interior
        // (d_mask <= -feather_border_mm), local_thickness == config.thickness_mm and
        // d_mask cannot dominate shell, nubs, or emboss when lower-bounded above m_hi,
        // so we skip all 3 BVHs of PatchMaskSdf.
        let (m_lo, m_hi) = self.mask_sdf.eval_interval(bmin, bmax);
        if m_lo.is_finite() && m_hi.is_finite() && m_hi <= -self.config.feather_border_mm {
            let full_t = self.config.thickness_mm;
            for (i, &p) in points.iter().enumerate() {
                let d_outer = self.liner_outer_sdf.eval(p);
                let nubs = self.detents.eval_male_nubs(p);
                if !d_outer.is_finite() || !nubs.is_finite() {
                    return Err(OpError::SdfError(format!(
                        "non-finite SDF sample in VolumeShimField::eval_batch_into at index {i}"
                    )));
                }
                let shell = (-d_outer).max(d_outer - full_t);
                let fast_res = shell.min(nubs);
                let emb_clear = self
                    .emboss
                    .as_ref()
                    .map_or(true, |label| label.lower_bound_point(p) >= fast_res);
                if shell >= m_hi && nubs >= m_hi && emb_clear {
                    out.push(fast_res);
                } else {
                    let d_mask = self.mask_sdf.eval(p);
                    if !d_mask.is_finite() {
                        return Err(OpError::SdfError(format!(
                            "non-finite mask SDF in VolumeShimField::eval_batch_into at index {i}"
                        )));
                    }
                    let body = shell.max(d_mask);
                    let mut res = body.min(nubs.max(d_mask));
                    if let Some(label) = &self.emboss {
                        if label.lower_bound_point(p) < res {
                            let d_label = label.eval(p);
                            if !d_label.is_finite() {
                                return Err(OpError::SdfError(format!(
                                    "non-finite emboss SDF in VolumeShimField::eval_batch_into at index {i}"
                                )));
                            }
                            res = res.min(d_label.max(0.15 - d_outer).max(d_mask));
                        }
                    }
                    out.push(res);
                }
            }
            return Ok(());
        }

        for (i, &p) in points.iter().enumerate() {
            let v = self.eval(p);
            if !v.is_finite() {
                return Err(OpError::SdfError(format!(
                    "non-finite SDF sample at batch index {i}: {v}"
                )));
            }
            out.push(v);
        }
        Ok(())
    }
}

/// Matched 3-piece snap-in volume shim kit (`1.0 mm`, `2.0 mm`, `3.0 mm`) sharing identical
/// [`ShimDetentField`] pockets on the parent liner.
#[derive(Debug, Clone)]
pub struct VolumeShimKit<S> {
    pub detents: ShimDetentField,
    pub shims: [VolumeShimField<S>; 3],
}

impl<S> VolumeShimKit<S> {
    /// Returns the `1.0 mm` shim.
    pub const fn shim_1mm(&self) -> &VolumeShimField<S> {
        &self.shims[0]
    }

    /// Returns the `2.0 mm` shim.
    pub const fn shim_2mm(&self) -> &VolumeShimField<S> {
        &self.shims[1]
    }

    /// Returns the `3.0 mm` shim.
    pub const fn shim_3mm(&self) -> &VolumeShimField<S> {
        &self.shims[2]
    }
}

impl<S: ScalarField> VolumeShimKit<S> {
    /// Embosses `"1mm"`, `"2mm"`, and `"3mm"` onto the non-skin surfaces of the 3 shims in this kit.
    pub fn with_thickness_labels(self, label_config: EmbossLabelConfig) -> OpResult<Self> {
        let [s1, s2, s3] = self.shims;
        Ok(Self {
            detents: self.detents,
            shims: [
                s1.with_thickness_label(label_config)?,
                s2.with_thickness_label(label_config)?,
                s3.with_thickness_label(label_config)?,
            ],
        })
    }
}

/// Builds a matched `[1.0, 2.0, 3.0] mm` [`VolumeShimKit`] sharing one deterministic [`ShimDetentField`].
pub fn build_volume_shim_kit<S: IntervalField + Clone>(
    liner_outer_sdf: S,
    patch: &AnatomicalPatch,
    base_config: VolumeShimConfig,
) -> OpResult<VolumeShimKit<S>> {
    base_config.validate()?;
    let mask_sdf = patch.mask_sdf()?;
    let detents =
        ShimDetentField::from_patch_and_mask(&liner_outer_sdf, patch, &mask_sdf, &base_config)?;

    let mut shims_vec = Vec::with_capacity(3);
    for t_mm in SHIM_KIT_THICKNESSES_MM {
        let mut cfg = base_config;
        cfg.thickness_mm = t_mm;
        cfg.validate()?;
        shims_vec.push(VolumeShimField::with_detents(
            liner_outer_sdf.clone(),
            patch,
            mask_sdf.clone(),
            cfg,
            detents.clone(),
        )?);
    }
    let shims: [VolumeShimField<S>; 3] = shims_vec
        .try_into()
        .map_err(|_| OpError::InvalidParameter {
            name: "shims".to_string(),
            reason: "expected 3 shims in standard kit".to_string(),
        })?;

    Ok(VolumeShimKit { detents, shims })
}

/// Builds a matched `[1.0, 2.0, 3.0] mm` [`VolumeShimKit`] with embossed `"1mm"`, `"2mm"`, `"3mm"`
/// labels on each shim's non-skin outer surface.
pub fn build_embossed_volume_shim_kit<S: IntervalField + Clone>(
    liner_outer_sdf: S,
    patch: &AnatomicalPatch,
    base_config: VolumeShimConfig,
    label_config: EmbossLabelConfig,
) -> OpResult<VolumeShimKit<S>> {
    build_volume_shim_kit(liner_outer_sdf, patch, base_config)?
        .with_thickness_labels(label_config)
}

/// Quantitative conformance and keying clearance report for a meshed [`VolumeShimField`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShimConformanceReport {
    pub vertex_count: usize,
    pub connected_components: usize,
    pub liner_facing_body_vertices: usize,
    pub outer_interior_vertices: usize,
    pub nub_vertices_checked: usize,
    pub max_liner_gap_error_mm: f64,
    pub max_outer_thickness_error_mm: f64,
    pub min_detent_clearance_mm: f64,
    pub min_liner_nub_clearance_mm: f64,
}

/// Verifies watertight single-manifold topology, `<= max_gap_error_mm` surface conformance to
/// `shim_field.liner_outer_sdf()`, feathered/interior outer thickness accuracy, and `>= min_key_clearance_mm`
/// mating clearance against `detents` (and optionally a `mated_liner_sdf`).
pub fn verify_shim_conformance<S: IntervalField, L: ScalarField>(
    shim_mesh: &TriMesh,
    shim_field: &VolumeShimField<S>,
    mated_liner_sdf: Option<&L>,
    max_gap_error_mm: f64,
    min_key_clearance_mm: f64,
) -> OpResult<ShimConformanceReport> {
    shim_mesh.ensure_watertight_manifold()?;
    if shim_mesh.signed_volume() <= 0.0 {
        return Err(OpError::InvalidGeometry(
            "meshed volume shim must have positive outward signed volume".to_string(),
        ));
    }
    let components = shim_mesh.connected_components().len();
    if components != 1 {
        return Err(OpError::InvalidGeometry(format!(
            "meshed volume shim must be a single connected component, got {components}"
        )));
    }
    if !max_gap_error_mm.is_finite() || max_gap_error_mm <= 0.0 {
        return Err(OpError::invalid_parameter(
            "max_gap_error_mm",
            "max_gap_error_mm must be finite and > 0 mm",
        ));
    }
    if !min_key_clearance_mm.is_finite() || min_key_clearance_mm <= 0.0 {
        return Err(OpError::invalid_parameter(
            "min_key_clearance_mm",
            "min_key_clearance_mm must be finite and > 0 mm",
        ));
    }

    let v_normals = shim_mesh.vertex_normals();
    let liner_outer = shim_field.liner_outer_sdf();
    let mask_sdf = shim_field.mask_sdf();
    let detents = shim_field.detents();
    let cfg = shim_field.config();

    let mut liner_facing_body_vertices = 0usize;
    let mut outer_interior_vertices = 0usize;
    let mut nub_vertices_checked = 0usize;
    let mut max_liner_gap_error_mm = 0.0_f64;
    let mut max_outer_thickness_error_mm = 0.0_f64;
    let mut min_detent_clearance_mm = f64::INFINITY;
    let mut min_liner_nub_clearance_mm = f64::INFINITY;

    for (vi, v) in shim_mesh.vertices.iter().enumerate() {
        let p = v.to_point3();
        let d_outer = liner_outer.eval(p);
        let d_mask = mask_sdf.eval(p);
        let d_male = detents.eval_male_nubs(p);
        if !d_outer.is_finite() || !d_mask.is_finite() || !d_male.is_finite() {
            return Err(OpError::SdfError(format!(
                "non-finite SDF evaluation at shim vertex {vi} ({p:?})"
            )));
        }

        let check_inner = d_male > 0.25 && d_mask < -0.8;
        let check_outer = d_mask < -(cfg.feather_border_mm + 0.5);
        if check_inner || check_outer {
            let g_outer = finite_diff_grad(liner_outer, p)?;
            let vn = Vector3::new(v_normals[vi].x, v_normals[vi].y, v_normals[vi].z);
            let align = vn.dot(&g_outer);

            // 1. Liner-facing body surface (inward-facing normals, outside nubs, away from 0.6 mm edge rim).
            if check_inner && align < -0.5 {
                liner_facing_body_vertices += 1;
                let err = d_outer.abs();
                max_liner_gap_error_mm = max_liner_gap_error_mm.max(err);
                if err > max_gap_error_mm {
                    return Err(OpError::InvalidGeometry(format!(
                        "shim vertex {vi} ({p:?}) liner gap error {err:.4} mm exceeds {max_gap_error_mm:.4} mm"
                    )));
                }
            }

            // 2. Non-skin outer surface inside full-thickness interior (excluding embossed label strokes
            // and immediate 0.50 mm Marching Tetrahedra transition shoulder around strokes).
            let outside_emboss = shim_field
                .emboss()
                .map_or(true, |label| label.eval(p) > 0.50);
            if check_outer && align > 0.5 && outside_emboss {
                outer_interior_vertices += 1;
                let err = (d_outer - cfg.thickness_mm).abs();
                max_outer_thickness_error_mm = max_outer_thickness_error_mm.max(err);
                if err > max_gap_error_mm {
                    return Err(OpError::InvalidGeometry(format!(
                        "shim vertex {vi} ({p:?}) outer thickness error {err:.4} mm exceeds {max_gap_error_mm:.4} mm"
                    )));
                }
            }
        }

        // 3. Keying nub clearance against shared female detent pockets (and optional MatedLinerField).
        if d_male <= 0.04 && d_outer < -0.10 {
            nub_vertices_checked += 1;
            let pocket_clearance = -detents.eval_female_pockets(p);
            min_detent_clearance_mm = min_detent_clearance_mm.min(pocket_clearance);
            if pocket_clearance < min_key_clearance_mm {
                return Err(OpError::InvalidGeometry(format!(
                    "shim nub vertex {vi} ({p:?}) detent clearance {pocket_clearance:.4} mm < {min_key_clearance_mm:.4} mm"
                )));
            }
            if let Some(liner_sdf) = mated_liner_sdf {
                let d_liner = liner_sdf.eval(p);
                if !d_liner.is_finite() {
                    return Err(OpError::SdfError(format!(
                        "non-finite mated_liner_sdf at shim nub vertex {vi} ({p:?})"
                    )));
                }
                min_liner_nub_clearance_mm = min_liner_nub_clearance_mm.min(d_liner);
                if d_liner < min_key_clearance_mm {
                    return Err(OpError::InvalidGeometry(format!(
                        "shim nub vertex {vi} ({p:?}) mated liner clearance {d_liner:.4} mm < {min_key_clearance_mm:.4} mm"
                    )));
                }
            }
        }
    }

    if liner_facing_body_vertices == 0 {
        return Err(OpError::InvalidGeometry(
            "meshed volume shim has no classified liner-facing body vertices".to_string(),
        ));
    }
    if nub_vertices_checked == 0 {
        return Err(OpError::InvalidGeometry(
            "meshed volume shim has no classified alignment keying nub vertices".to_string(),
        ));
    }

    Ok(ShimConformanceReport {
        vertex_count: shim_mesh.vertices.len(),
        connected_components: components,
        liner_facing_body_vertices,
        outer_interior_vertices,
        nub_vertices_checked,
        max_liner_gap_error_mm,
        max_outer_thickness_error_mm,
        min_detent_clearance_mm,
        min_liner_nub_clearance_mm,
    })
}

#[inline]
pub(crate) fn finite_diff_grad<S: ScalarField + ?Sized>(
    sdf: &S,
    p: Point3<f64>,
) -> OpResult<Vector3<f64>> {
    const EPS: f64 = 0.05;
    let gx = (sdf.eval(p + Vector3::x() * EPS) - sdf.eval(p - Vector3::x() * EPS)) / (2.0 * EPS);
    let gy = (sdf.eval(p + Vector3::y() * EPS) - sdf.eval(p - Vector3::y() * EPS)) / (2.0 * EPS);
    let gz = (sdf.eval(p + Vector3::z() * EPS) - sdf.eval(p - Vector3::z() * EPS)) / (2.0 * EPS);
    let g = Vector3::new(gx, gy, gz);
    let norm = g.norm();
    if !norm.is_finite() || norm <= 1e-6 {
        return Err(OpError::SdfError(format!(
            "degenerate SDF gradient at {p:?}: {g:?}"
        )));
    }
    Ok(g / norm)
}

pub(crate) fn project_to_surface<S: ScalarField + ?Sized>(
    sdf: &S,
    mut p: Point3<f64>,
) -> OpResult<(Point3<f64>, Vector3<f64>)> {
    if !p.coords.iter().all(|v| v.is_finite()) {
        return Err(OpError::invalid_parameter(
            "target",
            "surface projection seed must be finite",
        ));
    }
    for _ in 0..16 {
        let d = sdf.eval(p);
        if !d.is_finite() {
            return Err(OpError::SdfError(format!(
                "non-finite SDF during surface projection at {p:?}"
            )));
        }
        let n = finite_diff_grad(sdf, p)?;
        if d.abs() < 1e-6 {
            return Ok((p, n));
        }
        p -= n * d.clamp(-20.0, 20.0);
    }
    let final_d = sdf.eval(p);
    if !final_d.is_finite() || final_d.abs() > 1e-3 {
        return Err(OpError::InvalidGeometry(format!(
            "failed to project shim nub anchor onto liner_outer_sdf == 0 (residual {final_d:.4} mm)"
        )));
    }
    let n = finite_diff_grad(sdf, p)?;
    Ok((p, n))
}

fn project_safe_anchor<S: ScalarField + ?Sized>(
    liner_outer_sdf: &S,
    mask_sdf: &PatchMaskSdf,
    submesh: &TriMesh,
    preferred: Point3<f64>,
    safe_margin: f64,
) -> OpResult<(Point3<f64>, Vector3<f64>)> {
    if let Ok((pt, n)) = project_to_surface(liner_outer_sdf, preferred) {
        if mask_sdf.eval(pt) <= -safe_margin + 1e-6 {
            return Ok((pt, n));
        }
    }
    // Fall back deterministically to the submesh vertex deepest inside PatchMaskSdf.
    let mut best_v = None;
    let mut best_d = f64::INFINITY;
    for &v in &submesh.vertices {
        let d = mask_sdf.eval(v.to_point3());
        if d.is_finite() && d < best_d {
            best_d = d;
            best_v = Some(v.to_point3());
        }
    }
    let seed = best_v.ok_or_else(|| {
        OpError::InvalidGeometry("patch submesh contains no valid vertices".to_string())
    })?;
    let (pt, n) = project_to_surface(liner_outer_sdf, seed)?;
    if mask_sdf.eval(pt) > -safe_margin + 1e-6 {
        return Err(OpError::InvalidGeometry(
            "patch interior is narrower than alignment keying nub margin".to_string(),
        ));
    }
    Ok((pt, n))
}

fn patch_tangent_extents(
    submesh: &TriMesh,
    center: Point3<f64>,
    u_axis: Vector3<f64>,
    v_axis: Vector3<f64>,
) -> (f64, f64, f64, f64) {
    let mut u_min = 0.0_f64;
    let mut u_max = 0.0_f64;
    let mut v_min = 0.0_f64;
    let mut v_max = 0.0_f64;
    for &vert in &submesh.vertices {
        let d = vert.to_point3() - center;
        let u = d.dot(&u_axis);
        let v = d.dot(&v_axis);
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }
    (u_min, u_max, v_min, v_max)
}

fn find_safe_axis_extent<S: ScalarField + ?Sized>(
    liner_outer_sdf: &S,
    mask_sdf: &PatchMaskSdf,
    center: Point3<f64>,
    dir: Vector3<f64>,
    max_submesh_extent: f64,
    safe_margin: f64,
) -> f64 {
    let limit = max_submesh_extent.max(0.0);
    let mut last_safe = 0.0_f64;
    let mut s = 0.0_f64;
    while s <= limit + 1e-9 {
        if let Ok((pt, _)) = project_to_surface(liner_outer_sdf, center + dir * s) {
            if mask_sdf.eval(pt) <= -safe_margin + 1e-6 {
                last_safe = s;
            } else if s > 2.0 {
                break;
            }
        } else {
            break;
        }
        s += 0.5;
    }
    last_safe
}

type SurfaceAnchor = (Point3<f64>, Vector3<f64>);

fn find_safe_axis_pair_extents<S: ScalarField + ?Sized>(
    liner_outer_sdf: &S,
    mask_sdf: &PatchMaskSdf,
    center: Point3<f64>,
    axis: Vector3<f64>,
    min_submesh_extent: f64,
    max_submesh_extent: f64,
    safe_margin: f64,
) -> (f64, f64) {
    let pos = find_safe_axis_extent(
        liner_outer_sdf,
        mask_sdf,
        center,
        axis,
        max_submesh_extent,
        safe_margin,
    );
    let neg = find_safe_axis_extent(
        liner_outer_sdf,
        mask_sdf,
        center,
        -axis,
        (-min_submesh_extent).max(0.0),
        safe_margin,
    );
    (pos, neg)
}

#[allow(clippy::too_many_arguments)]
fn try_place_axis_pair<S: ScalarField + ?Sized>(
    liner_outer_sdf: &S,
    mask_sdf: &PatchMaskSdf,
    center: Point3<f64>,
    axis: Vector3<f64>,
    pos_extent: f64,
    neg_extent: f64,
    safe_margin: f64,
    min_center_dist: f64,
) -> OpResult<Option<[SurfaceAnchor; 2]>> {
    for frac in [0.55, 0.72, 0.90, 1.0] {
        let s_pos = frac * pos_extent;
        let s_neg = frac * neg_extent;
        if s_pos + s_neg < min_center_dist * 0.9 {
            continue;
        }
        let Ok((p_pos, n_pos)) = project_to_surface(liner_outer_sdf, center + axis * s_pos) else {
            continue;
        };
        let Ok((p_neg, n_neg)) = project_to_surface(liner_outer_sdf, center - axis * s_neg) else {
            continue;
        };
        if mask_sdf.eval(p_pos) <= -safe_margin + 1e-6
            && mask_sdf.eval(p_neg) <= -safe_margin + 1e-6
            && (p_pos - p_neg).norm() >= min_center_dist
        {
            return Ok(Some([(p_pos, n_pos), (p_neg, n_neg)]));
        }
    }
    Ok(None)
}

fn pairwise_spacing_ok(nubs: &[ShimKeyNub], min_dist: f64) -> bool {
    for i in 0..nubs.len() {
        for j in (i + 1)..nubs.len() {
            if (nubs[i].center_mm - nubs[j].center_mm).norm() < min_dist {
                return false;
            }
        }
    }
    true
}
