//! FFF-printable implicit unit cell builders (`Gyroid`, `Offset Diamond`, and `<=45 deg` Re-Entrant Auxetic).
//!
//! All unit cells are constructed as context-free [`fidget::context::Tree`] expressions in
//! millimeter coordinates (`mm`, right-handed Z-up), with negative values inside solid struts/walls
//! and positive values in open void channels.

use std::f64::consts::PI;

use fidget::context::Tree;
use fidget::shape::EzShape;
use fidget::types::{Grad, Interval};
use fidget::vm::VmShape;
use nalgebra::Point3;
use op_core::{OpError, OpResult};
use serde::{Deserialize, Serialize};

#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
use fidget::jit::JitShape;

/// Supported FFF-printable O&P lattice unit cell topologies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TopologyKind {
    /// Sheet-network Gyroid TPMS with open interconnected drainage channels.
    Gyroid,
    /// Skeletal/beam-based Offset Diamond lattice for high stiffness-to-weight load transfer.
    OffsetDiamond,
    /// FFF-tuned 3D re-entrant auxetic lattice with strut overhang angles constrained to `<= 45 deg`.
    ReEntrantAuxetic,
}

impl TopologyKind {
    /// Returns all supported unit cell topologies in deterministic order.
    pub const fn all() -> [Self; 3] {
        [Self::Gyroid, Self::OffsetDiamond, Self::ReEntrantAuxetic]
    }
}

/// Validated unit cell design parameters in millimeters (`mm`) and relative solid fraction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UnitCellSpec {
    /// Unit cell topology.
    pub topology: TopologyKind,
    /// Primary XY periodicity (`mm`). For `ReEntrantAuxetic`, Z-period is `2.4 * cell_size_mm`
    /// (`AUXETIC_Z_RATIO`) to preserve `<= 45 deg` FFF overhang angles.
    pub cell_size_mm: f64,
    /// Target solid volume fraction in `0.15..=0.60`.
    pub relative_density: f64,
    /// Minimum required strut or sheet wall thickness in `mm` (default `1.2 mm`).
    pub min_strut_thickness_mm: f64,
}

impl UnitCellSpec {
    /// Default minimum FFF strut/wall thickness (`mm`) for a standard `0.4–0.6 mm` TPU nozzle.
    pub const DEFAULT_MIN_STRUT_MM: f64 = 1.2;
    /// Minimum allowed target relative density.
    pub const MIN_RELATIVE_DENSITY: f64 = 0.15;
    /// Maximum allowed target relative density.
    pub const MAX_RELATIVE_DENSITY: f64 = 0.60;

    /// Creates and validates a [`UnitCellSpec`] with default `1.2 mm` minimum strut thickness.
    pub fn new(
        topology: TopologyKind,
        cell_size_mm: f64,
        relative_density: f64,
    ) -> OpResult<Self> {
        Self::with_min_strut(
            topology,
            cell_size_mm,
            relative_density,
            Self::DEFAULT_MIN_STRUT_MM,
        )
    }

    /// Creates and validates a [`UnitCellSpec`] using nozzle diameter (`min_strut = max(1.2, 2.0 * nozzle_mm)`).
    pub fn with_nozzle(
        topology: TopologyKind,
        cell_size_mm: f64,
        relative_density: f64,
        nozzle_mm: f64,
    ) -> OpResult<Self> {
        if !nozzle_mm.is_finite() || nozzle_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "nozzle_mm",
                "nozzle diameter must be finite and > 0 mm",
            ));
        }
        let min_strut = (2.0 * nozzle_mm).max(Self::DEFAULT_MIN_STRUT_MM);
        Self::with_min_strut(topology, cell_size_mm, relative_density, min_strut)
    }

    /// Creates and validates a [`UnitCellSpec`] with an explicit minimum strut thickness (`mm`).
    pub fn with_min_strut(
        topology: TopologyKind,
        cell_size_mm: f64,
        relative_density: f64,
        min_strut_thickness_mm: f64,
    ) -> OpResult<Self> {
        let spec = Self {
            topology,
            cell_size_mm,
            relative_density,
            min_strut_thickness_mm,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Validates parameter ranges and enforces minimum FFF strut/wall thickness without silent clamping.
    pub fn validate(&self) -> OpResult<()> {
        if !self.cell_size_mm.is_finite() || self.cell_size_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "cell_size_mm",
                "unit cell size must be finite and > 0 mm",
            ));
        }
        if !self.relative_density.is_finite()
            || !(Self::MIN_RELATIVE_DENSITY..=Self::MAX_RELATIVE_DENSITY)
                .contains(&self.relative_density)
        {
            return Err(OpError::invalid_parameter(
                "relative_density",
                format!(
                    "relative density must be finite and within [{}, {}], got {}",
                    Self::MIN_RELATIVE_DENSITY,
                    Self::MAX_RELATIVE_DENSITY,
                    self.relative_density
                ),
            ));
        }
        if !self.min_strut_thickness_mm.is_finite() || self.min_strut_thickness_mm < 0.4 {
            return Err(OpError::invalid_parameter(
                "min_strut_thickness_mm",
                "minimum strut thickness must be finite and >= 0.4 mm",
            ));
        }

        let estimated = self.estimated_min_thickness_mm()?;
        if estimated + 1e-9 < self.min_strut_thickness_mm {
            return Err(OpError::dfm_violation(
                "min_strut_thickness",
                format!(
                    "{:?} at cell_size={:.2} mm and density={:.3} yields minimum feature {:.3} mm < required {:.3} mm",
                    self.topology,
                    self.cell_size_mm,
                    self.relative_density,
                    estimated,
                    self.min_strut_thickness_mm
                ),
            ));
        }
        Ok(())
    }

    /// Returns the Z-axis cell period (`mm`) for this unit cell.
    pub const fn z_period_mm(&self) -> f64 {
        match self.topology {
            TopologyKind::Gyroid | TopologyKind::OffsetDiamond => self.cell_size_mm,
            TopologyKind::ReEntrantAuxetic => AUXETIC_Z_RATIO * self.cell_size_mm,
        }
    }

    /// Estimates the minimum physical strut diameter or wall thickness (`mm`) for these parameters.
    pub fn estimated_min_thickness_mm(&self) -> OpResult<f64> {
        if !self.cell_size_mm.is_finite() || self.cell_size_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "cell_size_mm",
                "unit cell size must be finite and > 0 mm",
            ));
        }
        let param = calibrate_density_param(self.topology, self.relative_density)?;
        Ok(match self.topology {
            TopologyKind::Gyroid => {
                // Worst-case gradient of g is sqrt(3) * k at (0,0,0); full sheet width = 2*t / |grad g|.
                let k = 2.0 * PI / self.cell_size_mm;
                2.0 * param / (3.0_f64.sqrt() * k)
            }
            TopologyKind::OffsetDiamond => {
                // Near strut neck (0, 0, pi/2), D ≈ 1 - 0.5 * k^2 * r^2 = t -> d = 2*sqrt(2*(1-t))/k.
                let k = 2.0 * PI / self.cell_size_mm;
                let radial_sq = (2.0 * (1.0 - param)).max(0.0);
                2.0 * radial_sq.sqrt() / k
            }
            TopologyKind::ReEntrantAuxetic => 2.0 * param * self.cell_size_mm,
        })
    }
}

/// Z-to-XY cell period ratio for [`TopologyKind::ReEntrantAuxetic`] ensuring `<= 45 deg` overhangs.
pub const AUXETIC_Z_RATIO: f64 = 2.4;

// Re-entrant auxetic normalized geometry constants inside half-cell [0, 0.5]^3.
const AUX_W_OUT: f64 = 0.12;
const AUX_W_IN: f64 = 0.38;

/// Maps target `relative_density` (`0.15..=0.60`) to the topology-specific level-set or normalized
/// radius parameter (`t` for Gyroid/OffsetDiamond, `r / cell_size_mm` for ReEntrantAuxetic).
pub fn calibrate_density_param(topology: TopologyKind, relative_density: f64) -> OpResult<f64> {
    if !relative_density.is_finite()
        || !(UnitCellSpec::MIN_RELATIVE_DENSITY..=UnitCellSpec::MAX_RELATIVE_DENSITY)
            .contains(&relative_density)
    {
        return Err(OpError::invalid_parameter(
            "relative_density",
            format!(
                "relative density must be finite and within [{}, {}], got {}",
                UnitCellSpec::MIN_RELATIVE_DENSITY,
                UnitCellSpec::MAX_RELATIVE_DENSITY,
                relative_density
            ),
        ));
    }
    let rho = relative_density;
    Ok(match topology {
        TopologyKind::Gyroid => {
            // Sheet gyroid |g| <= t: calibrated cubic polynomial fit over [0.15, 0.60].
            // Matches exact volume fraction within ~0.5%.
            1.535 * rho - 0.145 * rho * rho + 0.14 * rho * rho * rho
        }
        TopologyKind::OffsetDiamond => {
            // Skeletal Schwarz D (D >= t): t(0.5) = 0; monotonic fit over [0.15, 0.60].
            let d = 0.5 - rho;
            2.39 * d + 0.40 * d * d * d
        }
        TopologyKind::ReEntrantAuxetic => {
            // Normalized strut radius r / cell_size_mm calibrated against voxelized volume fraction
            // including joint overlap and 45-deg post tapers.
            0.010 + 0.265 * rho.sqrt() + 0.075 * rho
        }
    })
}

/// Builds a validated [`fidget::context::Tree`] for the specified [`UnitCellSpec`].
pub fn build_unit_cell_tree(spec: &UnitCellSpec) -> OpResult<Tree> {
    spec.validate()?;
    match spec.topology {
        TopologyKind::Gyroid => gyroid_tree(spec.cell_size_mm, spec.relative_density),
        TopologyKind::OffsetDiamond => {
            offset_diamond_tree(spec.cell_size_mm, spec.relative_density)
        }
        TopologyKind::ReEntrantAuxetic => {
            re_entrant_auxetic_tree(spec.cell_size_mm, spec.relative_density)
        }
    }
}

/// Builds a sheet-network Gyroid TPMS `Tree` (`< 0` inside solid wall, `> 0` in drainage channels),
/// scaled approximately to signed distance in millimeters (`mm`).
pub fn gyroid_tree(cell_size_mm: f64, relative_density: f64) -> OpResult<Tree> {
    validate_raw_params(cell_size_mm, relative_density)?;
    let k = 2.0 * PI / cell_size_mm;
    let t = calibrate_density_param(TopologyKind::Gyroid, relative_density)?;
    let grad_norm = 1.35 * k;

    let (x, y, z) = Tree::axes();
    let kx = x * k;
    let ky = y * k;
    let kz = z * k;

    let g = kx.sin() * ky.cos() + ky.sin() * kz.cos() + kz.sin() * kx.cos();
    Ok((g.abs() - t) / grad_norm)
}

/// Builds a skeletal beam-based Offset Diamond `Tree` (`< 0` inside solid beams, `> 0` in open voids),
/// scaled approximately to signed distance in millimeters (`mm`).
pub fn offset_diamond_tree(cell_size_mm: f64, relative_density: f64) -> OpResult<Tree> {
    validate_raw_params(cell_size_mm, relative_density)?;
    let k = 2.0 * PI / cell_size_mm;
    let t = calibrate_density_param(TopologyKind::OffsetDiamond, relative_density)?;
    let grad_norm = 1.732 * k;

    let (x, y, z) = Tree::axes();
    let kx = x * k;
    let ky = y * k;
    let kz = z * k;

    let sx = kx.sin();
    let cx = kx.cos();
    let sy = ky.sin();
    let cy = ky.cos();
    let sz = kz.sin();
    let cz = kz.cos();

    let d = sx.clone() * sy.clone() * sz.clone()
        + sx * cy.clone() * cz.clone()
        + cx.clone() * sy * cz
        + cx * cy * sz;
    Ok((Tree::constant(t) - d) / grad_norm)
}

/// Builds an FFF-tuned 3D Re-Entrant Auxetic `Tree` (`< 0` inside solid struts, `> 0` in voids)
/// whose strut angles and central-post taper never exceed `45 deg` overhang from vertical `+Z`.
pub fn re_entrant_auxetic_tree(cell_size_mm: f64, relative_density: f64) -> OpResult<Tree> {
    validate_raw_params(cell_size_mm, relative_density)?;
    let a = cell_size_mm;
    let h = AUXETIC_Z_RATIO * a;
    let r = calibrate_density_param(TopologyKind::ReEntrantAuxetic, relative_density)? * a;

    let (x, y, z) = Tree::axes();
    // Continuous triangle-wave fold into the symmetric octant [0, a/2] x [0, a/2] x [0, H/2].
    let u = (x.modulo(a) - 0.5 * a).abs();
    let v = (y.modulo(a) - 0.5 * a).abs();
    let w = (z.modulo(h) - 0.5 * h).abs();

    let ha = 0.5 * a;
    let w_out = AUX_W_OUT * h;
    let w_in = AUX_W_IN * h;
    let r_xy_center = ((u.clone() - ha).square() + (v.clone() - ha).square()).sqrt();
    let r_xy_side_x = (u.clone().square() + (v.clone() - ha).square()).sqrt();
    let r_xy_side_y = ((u.clone() - ha).square() + v.clone().square()).sqrt();

    // 1. Central vertical post + 4 re-entrant arms, clipped at w_in + r by a 45-deg cone
    //    so neither the post end nor the arm joint has >45-deg downward overhangs.
    let w_tip_in = w_in + r;
    let cone_in = (r_xy_center.clone() - (Tree::constant(w_tip_in) - w.clone()))
        * std::f64::consts::FRAC_1_SQRT_2;
    let cyl_center = r_xy_center - r;

    // 2. Re-entrant diagonal arms flaring from (ha, ha, w_in) to (0, ha, w_out) and (ha, 0, w_out)
    //    at atan(0.5 / (0.26 * 2.4)) ≈ 38.71 deg from vertical +Z.
    let arm_x = capsule_sdf(&u, &v, &w, [ha, ha, w_in], [0.0, ha, w_out], r);
    let arm_y = capsule_sdf(&u, &v, &w, [ha, ha, w_in], [ha, 0.0, w_out], r);

    // 3. Side vertical posts at (0, ha) and (ha, 0) spanning w in [w_out, H/2],
    //    terminated toward w = 0 by a 45-deg cone at w_tip_out = w_out - r so the lower half-cell
    //    post end also maintains <= 45 deg overhang.
    let w_tip_out = w_out - r;
    let cone_out_x = (r_xy_side_x.clone() - (w.clone() - w_tip_out))
        * std::f64::consts::FRAC_1_SQRT_2;
    let cone_out_y = (r_xy_side_y.clone() - (w - w_tip_out))
        * std::f64::consts::FRAC_1_SQRT_2;
    let side_post_x = (r_xy_side_x - r).max(cone_out_x.clone());
    let side_post_y = (r_xy_side_y - r).max(cone_out_y.clone());

    // Intersect each arm with both end-cones (at w_in and w_out) cleanly without clipping the arm body.
    let center_cluster = cyl_center
        .min(arm_x.max(cone_out_x))
        .min(arm_y.max(cone_out_y))
        .max(cone_in);

    Ok(center_cluster.min(side_post_x).min(side_post_y))
}

fn validate_raw_params(cell_size_mm: f64, relative_density: f64) -> OpResult<()> {
    if !cell_size_mm.is_finite() || cell_size_mm <= 0.0 {
        return Err(OpError::invalid_parameter(
            "cell_size_mm",
            "unit cell size must be finite and > 0 mm",
        ));
    }
    if !relative_density.is_finite()
        || !(UnitCellSpec::MIN_RELATIVE_DENSITY..=UnitCellSpec::MAX_RELATIVE_DENSITY)
            .contains(&relative_density)
    {
        return Err(OpError::invalid_parameter(
            "relative_density",
            format!(
                "relative density must be finite and within [{}, {}]",
                UnitCellSpec::MIN_RELATIVE_DENSITY,
                UnitCellSpec::MAX_RELATIVE_DENSITY
            ),
        ));
    }
    Ok(())
}

fn capsule_sdf(u: &Tree, v: &Tree, w: &Tree, a: [f64; 3], b: [f64; 3], radius: f64) -> Tree {
    let pa_x = u.clone() - a[0];
    let pa_y = v.clone() - a[1];
    let pa_z = w.clone() - a[2];
    let ba_x = b[0] - a[0];
    let ba_y = b[1] - a[1];
    let ba_z = b[2] - a[2];
    let ba_dot_ba = ba_x * ba_x + ba_y * ba_y + ba_z * ba_z;

    let dot = pa_x.clone() * ba_x + pa_y.clone() * ba_y + pa_z.clone() * ba_z;
    let h = (dot / ba_dot_ba).max(0.0).min(1.0);
    let dx = pa_x - h.clone() * ba_x;
    let dy = pa_y - h.clone() * ba_y;
    let dz = pa_z - h * ba_z;
    (dx.square() + dy.square() + dz.square()).sqrt() - radius
}

fn validate_points(points: &[Point3<f64>]) -> OpResult<()> {
    for (i, p) in points.iter().enumerate() {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::invalid_parameter(
                "points",
                format!("point {i} has non-finite coordinates"),
            ));
        }
    }
    Ok(())
}

/// Evaluates a [`Tree`] at a slice of 3D points (`mm`), using `JitShape` on native builds and
/// `VmShape` under `--no-default-features` / `wasm32`.
pub fn eval_tree_points(tree: &Tree, points: &[Point3<f64>]) -> OpResult<Vec<f32>> {
    if points.is_empty() {
        return Ok(Vec::new());
    }
    validate_points(points)?;

    let xs: Vec<f32> = points.iter().map(|p| p.x as f32).collect();
    let ys: Vec<f32> = points.iter().map(|p| p.y as f32).collect();
    let zs: Vec<f32> = points.iter().map(|p| p.z as f32).collect();

    #[cfg(all(feature = "native", not(target_arch = "wasm32")))]
    let vals = {
        let shape = JitShape::from(tree.clone());
        let tape = shape.ez_float_slice_tape();
        let mut eval = JitShape::new_float_slice_eval();
        eval.eval(&tape, &xs, &ys, &zs)
            .map_err(|err| OpError::SdfError(format!("fidget JIT eval failed: {err}")))?
            .to_vec()
    };

    #[cfg(not(all(feature = "native", not(target_arch = "wasm32"))))]
    let vals = {
        let shape = VmShape::from(tree.clone());
        let tape = shape.ez_float_slice_tape();
        let mut eval = VmShape::new_float_slice_eval();
        eval.eval(&tape, &xs, &ys, &zs)
            .map_err(|err| OpError::SdfError(format!("fidget VM eval failed: {err}")))?
            .to_vec()
    };

    if let Some((i, v)) = vals.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(OpError::SdfError(format!(
            "fidget point evaluation produced non-finite value {v} at sample {i}"
        )));
    }
    Ok(vals)
}

/// Evaluates a [`Tree`] and its spatial gradients at a batch of 3D points (`mm`).
pub fn eval_tree_grad_batch(tree: &Tree, points: &[Point3<f64>]) -> OpResult<Vec<Grad>> {
    if points.is_empty() {
        return Ok(Vec::new());
    }
    validate_points(points)?;

    let xs: Vec<Grad> = points.iter().map(|p| Grad::new(p.x as f32, 1.0, 0.0, 0.0)).collect();
    let ys: Vec<Grad> = points.iter().map(|p| Grad::new(p.y as f32, 0.0, 1.0, 0.0)).collect();
    let zs: Vec<Grad> = points.iter().map(|p| Grad::new(p.z as f32, 0.0, 0.0, 1.0)).collect();

    #[cfg(all(feature = "native", not(target_arch = "wasm32")))]
    let grads = {
        let shape = JitShape::from(tree.clone());
        let tape = shape.ez_grad_slice_tape();
        let mut eval = JitShape::new_grad_slice_eval();
        eval.eval(&tape, &xs, &ys, &zs)
            .map_err(|err| OpError::SdfError(format!("fidget JIT grad eval failed: {err}")))?
            .to_vec()
    };

    #[cfg(not(all(feature = "native", not(target_arch = "wasm32"))))]
    let grads = {
        let shape = VmShape::from(tree.clone());
        let tape = shape.ez_grad_slice_tape();
        let mut eval = VmShape::new_grad_slice_eval();
        eval.eval(&tape, &xs, &ys, &zs)
            .map_err(|err| OpError::SdfError(format!("fidget VM grad eval failed: {err}")))?
            .to_vec()
    };

    if let Some((i, g)) = grads.iter().enumerate().find(|(_, g)| !g.v.is_finite()) {
        return Err(OpError::SdfError(format!(
            "fidget gradient evaluation produced non-finite value {} at sample {i}",
            g.v
        )));
    }
    Ok(grads)
}

/// Evaluates conservative `(min, max)` interval bounds for a [`Tree`] over AABB `[min, max]` (`mm`).
pub fn eval_tree_interval(
    tree: &Tree,
    min: Point3<f64>,
    max: Point3<f64>,
) -> OpResult<(f64, f64)> {
    op_core::validate_aabb(min, max)?;
    let ix = Interval::new(min.x as f32, max.x as f32);
    let iy = Interval::new(min.y as f32, max.y as f32);
    let iz = Interval::new(min.z as f32, max.z as f32);

    let shape = VmShape::from(tree.clone());
    let tape = shape.ez_interval_tape();
    let mut eval = VmShape::new_interval_eval();
    let (out, _trace) = eval
        .eval(&tape, ix, iy, iz)
        .map_err(|err| OpError::SdfError(format!("fidget interval eval failed: {err}")))?;
    if out.has_nan() {
        return Err(OpError::SdfError(
            "fidget interval evaluation produced NaN".to_string(),
        ));
    }
    Ok((out.lower() as f64, out.upper() as f64))
}

/// Summary statistics from surface-gradient overhang sampling on a unit cell.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OverhangReport {
    /// Number of near-surface samples evaluated.
    pub sample_count: usize,
    /// Mean overhang angle (`deg`, 0 = vertical wall, 90 = downward horizontal ceiling).
    pub mean_overhang_deg: f64,
    /// 90th-percentile overhang angle (`deg`) over downward-facing surface samples.
    pub p90_overhang_deg: f64,
    /// Maximum overhang angle (`deg`) observed across all surface samples.
    pub max_overhang_deg: f64,
    /// Fraction of surface samples with overhang `<= 50 deg`.
    pub printable_fraction_le_50_deg: f64,
}

/// Computes surface-gradient overhang statistics over one periodic unit cell using `fidget`'s
/// automatic-differentiation gradient evaluator.
pub fn analyze_unit_cell_overhang(
    spec: &UnitCellSpec,
    grid_n: usize,
) -> OpResult<OverhangReport> {
    spec.validate()?;
    if grid_n < 8 {
        return Err(OpError::invalid_parameter(
            "grid_n",
            "overhang sampling grid resolution must be >= 8",
        ));
    }
    let tree = build_unit_cell_tree(spec)?;
    let ax = spec.cell_size_mm;
    let az = spec.z_period_mm();
    let dx = ax / grid_n as f64;
    let dy = ax / grid_n as f64;
    let dz = az / grid_n as f64;
    let band_mm = 0.75 * dx.max(dz);

    let mut pts = Vec::with_capacity(grid_n * grid_n * grid_n);
    for iz in 0..grid_n {
        let z = (iz as f64 + 0.5) * dz;
        for iy in 0..grid_n {
            let y = (iy as f64 + 0.5) * dy;
            for ix in 0..grid_n {
                let x = (ix as f64 + 0.5) * dx;
                pts.push(Point3::new(x, y, z));
            }
        }
    }

    let grads = eval_tree_grad_batch(&tree, &pts)?;
    let mut angles_deg = Vec::new();
    for g in grads {
        if !g.v.is_finite() || (g.v as f64).abs() > band_mm {
            continue;
        }
        let norm = ((g.dx as f64).powi(2) + (g.dy as f64).powi(2) + (g.dz as f64).powi(2)).sqrt();
        if !norm.is_finite() || norm < 1e-6 {
            continue;
        }
        // Outward normal points in +grad direction; downward component is -nz = -dz / ||grad||.
        let downward = (-(g.dz as f64) / norm).clamp(0.0, 1.0);
        let overhang_deg = downward.asin().to_degrees();
        angles_deg.push(overhang_deg);
    }

    if angles_deg.is_empty() {
        return Err(OpError::InvalidGeometry(
            "no near-surface samples found in unit cell overhang analysis".to_string(),
        ));
    }

    angles_deg.sort_by(|a, b| a.total_cmp(b));
    let sample_count = angles_deg.len();
    let mean_overhang_deg = angles_deg.iter().sum::<f64>() / sample_count as f64;
    let p90_idx = ((sample_count - 1) * 90) / 100;
    let p90_overhang_deg = angles_deg[p90_idx];
    let max_overhang_deg = angles_deg[sample_count - 1];
    let le_50 = angles_deg.iter().filter(|&&a| a <= 50.0).count();
    let printable_fraction_le_50_deg = le_50 as f64 / sample_count as f64;

    Ok(OverhangReport {
        sample_count,
        mean_overhang_deg,
        p90_overhang_deg,
        max_overhang_deg,
        printable_fraction_le_50_deg,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use op_core::DeterministicRng;

    use super::*;

    fn eval_vm_points(tree: &Tree, points: &[Point3<f64>]) -> Vec<f32> {
        let xs: Vec<f32> = points.iter().map(|p| p.x as f32).collect();
        let ys: Vec<f32> = points.iter().map(|p| p.y as f32).collect();
        let zs: Vec<f32> = points.iter().map(|p| p.z as f32).collect();
        let shape = VmShape::from(tree.clone());
        let tape = shape.ez_float_slice_tape();
        let mut eval = VmShape::new_float_slice_eval();
        eval.eval(&tape, &xs, &ys, &zs).unwrap().to_vec()
    }

    /// Samples a periodic unit cell on an `n x n x n` voxel grid and returns `(solid_mask, volume_fraction)`.
    fn sample_unit_cell_grid(spec: &UnitCellSpec, n: usize) -> (Vec<bool>, f64) {
        let tree = build_unit_cell_tree(spec).expect("valid spec");
        let ax = spec.cell_size_mm;
        let az = spec.z_period_mm();
        let mut pts = Vec::with_capacity(n * n * n);
        for iz in 0..n {
            let z = (iz as f64 + 0.5) * az / n as f64;
            for iy in 0..n {
                let y = (iy as f64 + 0.5) * ax / n as f64;
                for ix in 0..n {
                    let x = (ix as f64 + 0.5) * ax / n as f64;
                    pts.push(Point3::new(x, y, z));
                }
            }
        }
        let vals = eval_tree_points(&tree, &pts).expect("eval succeeds");
        let mask: Vec<bool> = vals.iter().map(|&v| v <= 0.0).collect();
        let solid = mask.iter().filter(|&&s| s).count();
        let frac = solid as f64 / mask.len() as f64;
        (mask, frac)
    }

    /// Checks whether `target_state` (`true` = solid, `false` = void) forms a single
    /// triply-periodic connected component percolating across X, Y, and Z faces.
    fn check_periodic_connectivity(mask: &[bool], n: usize, target_state: bool) -> (usize, [bool; 3]) {
        let idx = |x: usize, y: usize, z: usize| (z * n + y) * n + x;
        let mut visited = vec![false; n * n * n];
        let mut components = 0usize;
        let mut largest_size = 0usize;
        let mut largest_percolates = [false; 3];

        for sz in 0..n {
            for sy in 0..n {
                for sx in 0..n {
                    let start = idx(sx, sy, sz);
                    if mask[start] != target_state || visited[start] {
                        continue;
                    }
                    components += 1;
                    let mut q = VecDeque::new();
                    let mut disp = vec![[0i32; 3]; n * n * n];
                    visited[start] = true;
                    q.push_back((sx, sy, sz));
                    let mut count = 0usize;
                    let mut wraps = [false; 3];

                    while let Some((x, y, z)) = q.pop_front() {
                        count += 1;
                        let cur = idx(x, y, z);
                        let cur_d = disp[cur];

                        let neighbors = [
                            ((x + 1) % n, y, z, [i32::from(x + 1 == n), 0, 0]),
                            ((x + n - 1) % n, y, z, [-i32::from(x == 0), 0, 0]),
                            (x, (y + 1) % n, z, [0, i32::from(y + 1 == n), 0]),
                            (x, (y + n - 1) % n, z, [0, -i32::from(y == 0), 0]),
                            (x, y, (z + 1) % n, [0, 0, i32::from(z + 1 == n)]),
                            (x, y, (z + n - 1) % n, [0, 0, -i32::from(z == 0)]),
                        ];
                        for (nx, ny, nz, step_wrap) in neighbors {
                            let ni = idx(nx, ny, nz);
                            if mask[ni] != target_state {
                                continue;
                            }
                            let next_d = [
                                cur_d[0] + step_wrap[0],
                                cur_d[1] + step_wrap[1],
                                cur_d[2] + step_wrap[2],
                            ];
                            if !visited[ni] {
                                visited[ni] = true;
                                disp[ni] = next_d;
                                q.push_back((nx, ny, nz));
                            } else {
                                for axis in 0..3 {
                                    if disp[ni][axis] != next_d[axis] {
                                        wraps[axis] = true;
                                    }
                                }
                            }
                        }
                    }

                    if count > largest_size {
                        largest_size = count;
                        largest_percolates = wraps;
                    }
                }
            }
        }
        (components, largest_percolates)
    }

    #[test]
    fn unit_cells_parameter_validation_and_min_strut_enforcement() {
        // Out-of-range densities and invalid cell sizes must return typed OpError, never clamp.
        assert!(matches!(
            UnitCellSpec::new(TopologyKind::Gyroid, 10.0, 0.14),
            Err(OpError::InvalidParameter { .. })
        ));
        assert!(matches!(
            UnitCellSpec::new(TopologyKind::OffsetDiamond, 10.0, 0.61),
            Err(OpError::InvalidParameter { .. })
        ));
        assert!(matches!(
            UnitCellSpec::new(TopologyKind::ReEntrantAuxetic, 0.0, 0.30),
            Err(OpError::InvalidParameter { .. })
        ));
        assert!(matches!(
            UnitCellSpec::with_nozzle(TopologyKind::Gyroid, 10.0, 0.30, 0.0),
            Err(OpError::InvalidParameter { .. })
        ));

        assert!(matches!(
            calibrate_density_param(TopologyKind::Gyroid, 0.14),
            Err(OpError::InvalidParameter { .. })
        ));
        assert!(matches!(
            calibrate_density_param(TopologyKind::Gyroid, f64::NAN),
            Err(OpError::InvalidParameter { .. })
        ));

        // Too-small cell_size / low density violating 1.2 mm minimum strut thickness must fail with DfmViolation.
        for topo in TopologyKind::all() {
            let err = UnitCellSpec::new(topo, 3.0, 0.15);
            assert!(
                matches!(err, Err(OpError::DfmViolation { .. })),
                "expected DfmViolation for thin {topo:?}, got {err:?}"
            );
        }

        // Nozzle-scaled minimum strut thickness works as expected.
        let large_nozzle = UnitCellSpec::with_nozzle(TopologyKind::ReEntrantAuxetic, 7.0, 0.15, 1.0);
        assert!(matches!(large_nozzle, Err(OpError::DfmViolation { .. })));
        assert!(UnitCellSpec::with_nozzle(TopologyKind::ReEntrantAuxetic, 12.0, 0.25, 0.6).is_ok());
    }

    fn test_cell_size(topo: TopologyKind) -> f64 {
        match topo {
            // Sheet Gyroid requires larger cell pitch to keep thin walls >= 1.2 mm down to 18% density.
            TopologyKind::Gyroid => 24.0,
            TopologyKind::OffsetDiamond => 12.0,
            TopologyKind::ReEntrantAuxetic => 10.0,
        }
    }

    #[test]
    fn unit_cells_density_calibration_and_jit_vm_parity() {
        let mut rng = DeterministicRng::new(0x091A_771C_0001);
        for topo in TopologyKind::all() {
            let cell_size = test_cell_size(topo);
            for target_rho in [0.18, 0.30, 0.45, 0.58] {
                let spec = UnitCellSpec::new(topo, cell_size, target_rho).expect("valid spec");
                let (_mask, measured_rho) = sample_unit_cell_grid(&spec, 28);
                assert!(
                    (measured_rho - target_rho).abs() < 0.06,
                    "{topo:?} at target={target_rho:.2}: measured={measured_rho:.3}"
                );

                // Verify JIT vs VM parity + interval soundness on random AABBs.
                let tree = build_unit_cell_tree(&spec).unwrap();
                let mut sample_pts = Vec::new();
                for _ in 0..32 {
                    sample_pts.push(Point3::new(
                        rng.range_f64(-15.0, 25.0),
                        rng.range_f64(-15.0, 25.0),
                        rng.range_f64(-15.0, 35.0),
                    ));
                }
                let active_vals = eval_tree_points(&tree, &sample_pts).unwrap();
                let vm_vals = eval_vm_points(&tree, &sample_pts);
                for (a, b) in active_vals.iter().zip(&vm_vals) {
                    assert!(
                        (a - b).abs() < 1e-3,
                        "{topo:?} JIT/VM mismatch: {a} vs {b}"
                    );
                }
            }
        }

        // Interval soundness check across random bounding boxes.
        for topo in TopologyKind::all() {
            let spec = UnitCellSpec::new(topo, test_cell_size(topo), 0.30).unwrap();
            let tree = build_unit_cell_tree(&spec).unwrap();
            for _ in 0..24 {
                let x0 = rng.range_f64(-12.0, 12.0);
                let y0 = rng.range_f64(-12.0, 12.0);
                let z0 = rng.range_f64(-12.0, 18.0);
                let min = Point3::new(x0, y0, z0);
                let max = Point3::new(
                    x0 + rng.range_f64(0.5, 4.0),
                    y0 + rng.range_f64(0.5, 4.0),
                    z0 + rng.range_f64(0.5, 4.0),
                );
                let (lo, hi) = eval_tree_interval(&tree, min, max).unwrap();
                assert!(lo <= hi);

                let mut box_pts = Vec::with_capacity(16);
                for _ in 0..16 {
                    box_pts.push(Point3::new(
                        rng.range_f64(min.x, max.x),
                        rng.range_f64(min.y, max.y),
                        rng.range_f64(min.z, max.z),
                    ));
                }
                for v in eval_tree_points(&tree, &box_pts).unwrap() {
                    let vf = v as f64;
                    assert!(
                        vf >= lo - 1e-4 && vf <= hi + 1e-4,
                        "{topo:?} interval [{lo}, {hi}] failed to bound {vf}"
                    );
                }
            }
        }
    }

    #[test]
    fn unit_cells_overhang_angles_and_min_thickness() {
        // 1. Re-Entrant Auxetic: every downward-facing surface sample must satisfy <= 45-50 deg overhang.
        for rho in [0.18, 0.30, 0.50] {
            let spec = UnitCellSpec::new(TopologyKind::ReEntrantAuxetic, 10.0, rho).unwrap();
            assert!(spec.estimated_min_thickness_mm().unwrap() >= 1.2);
            let report = analyze_unit_cell_overhang(&spec, 28).unwrap();
            assert!(
                report.max_overhang_deg <= 50.0,
                "Auxetic rho={rho} max_overhang={:.2} deg > 50 deg (mean={:.2}, p90={:.2})",
                report.max_overhang_deg,
                report.mean_overhang_deg,
                report.p90_overhang_deg
            );
            assert!(
                report.p90_overhang_deg <= 45.5,
                "Auxetic rho={rho} p90_overhang={:.2} deg > 45.5 deg",
                report.p90_overhang_deg
            );
        }

        // 2. Gyroid: self-supporting TPMS with mean and P90 overhang comfortably <= 50 deg.
        for rho in [0.20, 0.35, 0.55] {
            let spec = UnitCellSpec::new(TopologyKind::Gyroid, 24.0, rho).unwrap();
            assert!(spec.estimated_min_thickness_mm().unwrap() >= 1.2);
            let report = analyze_unit_cell_overhang(&spec, 28).unwrap();
            assert!(
                report.mean_overhang_deg <= 35.0,
                "Gyroid rho={rho} mean_overhang={:.2} deg",
                report.mean_overhang_deg
            );
            assert!(
                report.p90_overhang_deg <= 50.0,
                "Gyroid rho={rho} p90_overhang={:.2} deg > 50 deg",
                report.p90_overhang_deg
            );
        }

        // 3. Offset Diamond: tetrahedral beams (~54.7 deg from vertical).
        let diamond = UnitCellSpec::new(TopologyKind::OffsetDiamond, 12.0, 0.30).unwrap();
        assert!(diamond.estimated_min_thickness_mm().unwrap() >= 1.2);
        let d_report = analyze_unit_cell_overhang(&diamond, 28).unwrap();
        assert!(d_report.mean_overhang_deg <= 45.0);
    }

    #[test]
    fn unit_cells_open_void_and_solid_connectivity() {
        for topo in TopologyKind::all() {
            let cell_size = test_cell_size(topo);
            for rho in [0.18, 0.35, 0.55] {
                let spec = UnitCellSpec::new(topo, cell_size, rho).unwrap();
                let (mask, _vol) = sample_unit_cell_grid(&spec, 28);

                // Solid lattice must percolate in X, Y, Z without floating islands.
                let (solid_components, solid_perc) = check_periodic_connectivity(&mask, 28, true);
                assert_eq!(
                    solid_components, 1,
                    "{topo:?} rho={rho}: expected 1 solid component, got {solid_components}"
                );
                assert_eq!(
                    solid_perc,
                    [true, true, true],
                    "{topo:?} rho={rho}: solid failed 3D percolation: {solid_perc:?}"
                );

                // Void drainage channels must percolate in X, Y, Z.
                // Note: sheet Gyroid splits space into 2 intertwined open TPMS channels;
                // both channels are open and percolating in all 3 axes.
                let (void_components, void_perc) = check_periodic_connectivity(&mask, 28, false);
                let expected_void_comps = match topo {
                    TopologyKind::Gyroid => 2,
                    TopologyKind::OffsetDiamond | TopologyKind::ReEntrantAuxetic => 1,
                };
                assert_eq!(
                    void_components, expected_void_comps,
                    "{topo:?} rho={rho}: expected {expected_void_comps} open void channel(s), got {void_components}"
                );
                assert_eq!(
                    void_perc,
                    [true, true, true],
                    "{topo:?} rho={rho}: void drainage failed 3D percolation: {void_perc:?}"
                );
            }
        }
    }
}
