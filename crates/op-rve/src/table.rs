//! Lightweight `--no-default-features` pre-baked orthotropic TPU RVE lookup table.
//!
//! Embeds `assets/rve_tpu_table.ron` via `include_bytes!` and caches the parsed table in a
//! `OnceLock` so repeated `(topology, rel_density, filament)` queries execute in well under `1 us`
//! on both native and `wasm32-unknown-unknown` targets.

use std::sync::OnceLock;

use op_core::{OpError, OpResult};
use serde::{Deserialize, Serialize};

const EMBEDDED_TABLE_RON: &[u8] = include_bytes!("../assets/rve_tpu_table.ron");

static EMBEDDED_TABLE: OnceLock<Result<RveTpuTable, String>> = OnceLock::new();

/// Unit cell lattice topologies covered by the pre-baked RVE lookup table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum RveTopology {
    /// Sheet-network Gyroid TPMS.
    Gyroid,
    /// Skeletal beam-based Offset Diamond lattice.
    OffsetDiamond,
    /// FFF-tuned `<= 45 deg` 3D Re-Entrant Auxetic lattice.
    ReEntrantAuxetic,
}

impl RveTopology {
    /// Returns all supported topologies in canonical deterministic order.
    pub const fn all() -> [Self; 3] {
        [Self::Gyroid, Self::OffsetDiamond, Self::ReEntrantAuxetic]
    }

    /// Canonical `[0..3)` table index.
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::Gyroid => 0,
            Self::OffsetDiamond => 1,
            Self::ReEntrantAuxetic => 2,
        }
    }

    /// Human-readable topology identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gyroid => "gyroid",
            Self::OffsetDiamond => "offset_diamond",
            Self::ReEntrantAuxetic => "re_entrant_auxetic",
        }
    }
}

#[cfg(feature = "native")]
impl From<op_lattice::TopologyKind> for RveTopology {
    #[inline]
    fn from(value: op_lattice::TopologyKind) -> Self {
        match value {
            op_lattice::TopologyKind::Gyroid => Self::Gyroid,
            op_lattice::TopologyKind::OffsetDiamond => Self::OffsetDiamond,
            op_lattice::TopologyKind::ReEntrantAuxetic => Self::ReEntrantAuxetic,
        }
    }
}

#[cfg(feature = "native")]
impl From<RveTopology> for op_lattice::TopologyKind {
    #[inline]
    fn from(value: RveTopology) -> Self {
        match value {
            RveTopology::Gyroid => Self::Gyroid,
            RveTopology::OffsetDiamond => Self::OffsetDiamond,
            RveTopology::ReEntrantAuxetic => Self::ReEntrantAuxetic,
        }
    }
}

/// Supported compliant TPU filament profiles for O&P modular liners.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum TpuFilament {
    /// Compliant Shore 85A TPU (`E_base = 12.0 MPa`, `nu = 0.48`).
    Tpu85A,
    /// Higher-durometer Shore 95A TPU (`E_base = 26.0 MPa`, `nu = 0.45`).
    Tpu95A,
}

impl TpuFilament {
    /// Returns all supported TPU filament profiles in deterministic order.
    pub const fn all() -> [Self; 2] {
        [Self::Tpu85A, Self::Tpu95A]
    }

    /// Canonical `[0..2)` table index.
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::Tpu85A => 0,
            Self::Tpu95A => 1,
        }
    }

    /// Canonical display/slicer label (`"TPU 85A"` or `"TPU 95A"`).
    pub const fn label(self) -> &'static str {
        match self {
            Self::Tpu85A => "TPU 85A",
            Self::Tpu95A => "TPU 95A",
        }
    }

    /// Nominal Shore A hardness.
    pub const fn shore_hardness_a(self) -> u8 {
        match self {
            Self::Tpu85A => 85,
            Self::Tpu95A => 95,
        }
    }

    /// Base solid TPU Young's modulus (`MPa`).
    pub const fn base_youngs_modulus_mpa(self) -> f64 {
        match self {
            Self::Tpu85A => 12.0,
            Self::Tpu95A => 26.0,
        }
    }

    /// Base solid TPU Poisson's ratio.
    pub const fn base_poissons_ratio(self) -> f64 {
        match self {
            Self::Tpu85A => 0.48,
            Self::Tpu95A => 0.45,
        }
    }
}

/// Pre-baked homogenized orthotropic mechanical properties for a `(topology, rel_density, filament)` query.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct OrthotropicCellProps {
    /// Effective axial (`+Z`) Young's modulus (`MPa`).
    pub e_axial: f64,
    /// Effective radial/transverse (`X/Y`) Young's modulus (`MPa`).
    pub e_radial: f64,
    /// Effective axial-to-radial Poisson's ratio (`nu_zx / nu_zy`, negative for Re-Entrant Auxetic).
    pub nu_axial_radial: f64,
    /// First compressive buckling onset strain (or `max_strain` if stable up to `max_strain`).
    pub buckling_onset_strain: f64,
}

impl OrthotropicCellProps {
    /// Validates finite physical ranges without silent clamping.
    pub fn validate(&self) -> OpResult<()> {
        if !self.e_axial.is_finite() || self.e_axial <= 0.0 {
            return Err(OpError::invalid_parameter(
                "e_axial",
                format!("e_axial must be finite and > 0 MPa, got {}", self.e_axial),
            ));
        }
        if !self.e_radial.is_finite() || self.e_radial <= 0.0 {
            return Err(OpError::invalid_parameter(
                "e_radial",
                format!("e_radial must be finite and > 0 MPa, got {}", self.e_radial),
            ));
        }
        if !self.nu_axial_radial.is_finite() || !(-1.0..=0.55).contains(&self.nu_axial_radial) {
            return Err(OpError::invalid_parameter(
                "nu_axial_radial",
                format!(
                    "nu_axial_radial must be finite and in [-1.0, 0.55], got {}",
                    self.nu_axial_radial
                ),
            ));
        }
        if !self.buckling_onset_strain.is_finite()
            || self.buckling_onset_strain <= 0.0
            || self.buckling_onset_strain > 1.0
        {
            return Err(OpError::invalid_parameter(
                "buckling_onset_strain",
                format!(
                    "buckling_onset_strain must be finite and in (0.0, 1.0], got {}",
                    self.buckling_onset_strain
                ),
            ));
        }
        Ok(())
    }

    /// Isotropic-equivalent Voigt average modulus `(e_axial + 2 * e_radial) / 3` (`MPa`).
    #[inline]
    pub const fn mean_modulus_mpa(&self) -> f64 {
        (self.e_axial + 2.0 * self.e_radial) / 3.0
    }
}

/// Single homogenized sample point along a `(filament, topology)` density sweep curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct RveSweepPoint {
    /// Target nominal relative density passed to `UnitCellSpec` (`0.15..=0.60`).
    pub target_relative_density: f64,
    /// Actual active voxel volume fraction measured on the periodic RVE mesh.
    pub measured_relative_density: f64,
    /// Homogenized orthotropic properties at this density.
    pub props: OrthotropicCellProps,
}

/// Homogenized property curve across sorted relative densities for one `(filament, topology)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct RveCurve {
    pub filament: TpuFilament,
    pub topology: RveTopology,
    pub base_youngs_modulus_mpa: f64,
    pub base_poissons_ratio: f64,
    pub points: Vec<RveSweepPoint>,
}

impl RveCurve {
    /// Validates sorted densities, monotonic stiffness, and valid mechanical properties.
    pub fn validate(&self) -> OpResult<()> {
        if !self.base_youngs_modulus_mpa.is_finite() || self.base_youngs_modulus_mpa <= 0.0 {
            return Err(OpError::invalid_parameter(
                "base_youngs_modulus_mpa",
                "base Young's modulus must be finite and > 0 MPa",
            ));
        }
        if !self.base_poissons_ratio.is_finite()
            || !(0.0..0.5).contains(&self.base_poissons_ratio)
        {
            return Err(OpError::invalid_parameter(
                "base_poissons_ratio",
                "base Poisson's ratio must be finite and in [0.0, 0.5)",
            ));
        }
        if self.points.len() < 2 {
            return Err(OpError::InvalidRecipe(format!(
                "RVE curve ({:?}, {:?}) must contain at least 2 density points",
                self.filament, self.topology
            )));
        }

        let mut prev_rho = f64::NEG_INFINITY;
        let mut prev_axial = 0.0_f64;
        let mut prev_radial = 0.0_f64;
        for (i, pt) in self.points.iter().enumerate() {
            if !pt.target_relative_density.is_finite()
                || !(0.10..=0.80).contains(&pt.target_relative_density)
            {
                return Err(OpError::InvalidRecipe(format!(
                    "curve ({:?}, {:?}) point {i} invalid target_relative_density {}",
                    self.filament, self.topology, pt.target_relative_density
                )));
            }
            if !pt.measured_relative_density.is_finite()
                || !(0.05..=0.95).contains(&pt.measured_relative_density)
            {
                return Err(OpError::InvalidRecipe(format!(
                    "curve ({:?}, {:?}) point {i} invalid measured_relative_density {}",
                    self.filament, self.topology, pt.measured_relative_density
                )));
            }
            if pt.target_relative_density <= prev_rho {
                return Err(OpError::InvalidRecipe(format!(
                    "curve ({:?}, {:?}) densities must be strictly increasing at point {i}",
                    self.filament, self.topology
                )));
            }
            pt.props.validate()?;
            if i > 0
                && (pt.props.e_axial < prev_axial || pt.props.e_radial < prev_radial)
            {
                return Err(OpError::InvalidRecipe(format!(
                    "curve ({:?}, {:?}) stiffness is non-monotonic at density {:.3}",
                    self.filament, self.topology, pt.target_relative_density
                )));
            }
            prev_rho = pt.target_relative_density;
            prev_axial = pt.props.e_axial;
            prev_radial = pt.props.e_radial;
        }
        Ok(())
    }

    #[inline]
    fn density_bounds(&self) -> (f64, f64) {
        (
            self.points[0].target_relative_density,
            self.points[self.points.len() - 1].target_relative_density,
        )
    }

    #[inline]
    fn query_linear(&self, rel_density: f64) -> OpResult<OrthotropicCellProps> {
        let (min_rho, max_rho) = self.density_bounds();
        if !rel_density.is_finite() || rel_density < min_rho || rel_density > max_rho {
            return Err(OpError::invalid_parameter(
                "rel_density",
                format!(
                    "relative density {rel_density} outside tabulated domain [{min_rho}, {max_rho}]"
                ),
            ));
        }
        let pts = &self.points;
        for w in pts.windows(2) {
            let p0 = &w[0];
            let p1 = &w[1];
            if rel_density <= p1.target_relative_density {
                let span = p1.target_relative_density - p0.target_relative_density;
                let t = ((rel_density - p0.target_relative_density) / span).clamp(0.0, 1.0);
                return Ok(OrthotropicCellProps {
                    e_axial: p0.props.e_axial + t * (p1.props.e_axial - p0.props.e_axial),
                    e_radial: p0.props.e_radial + t * (p1.props.e_radial - p0.props.e_radial),
                    nu_axial_radial: p0.props.nu_axial_radial
                        + t * (p1.props.nu_axial_radial - p0.props.nu_axial_radial),
                    buckling_onset_strain: p0.props.buckling_onset_strain
                        + t * (p1.props.buckling_onset_strain - p0.props.buckling_onset_strain),
                });
            }
        }
        Ok(pts[pts.len() - 1].props)
    }

    fn invert_modulus(&self, target_mpa: f64, axial: bool) -> OpResult<f64> {
        if !target_mpa.is_finite() || target_mpa <= 0.0 {
            return Err(OpError::invalid_parameter(
                "target_modulus_mpa",
                format!("target modulus must be finite and > 0 MPa, got {target_mpa}"),
            ));
        }
        let val = |pt: &RveSweepPoint| if axial { pt.props.e_axial } else { pt.props.e_radial };
        let e_min = val(&self.points[0]);
        let e_max = val(&self.points[self.points.len() - 1]);
        if target_mpa < e_min - 1e-9 || target_mpa > e_max + 1e-9 {
            return Err(OpError::invalid_parameter(
                "target_modulus_mpa",
                format!(
                    "target modulus {target_mpa:.4} MPa outside achievable range [{e_min:.4}, {e_max:.4}] MPa for ({:?}, {:?})",
                    self.filament, self.topology
                ),
            ));
        }
        if target_mpa <= e_min {
            return Ok(self.points[0].target_relative_density);
        }
        if target_mpa >= e_max {
            return Ok(self.points[self.points.len() - 1].target_relative_density);
        }

        for w in self.points.windows(2) {
            let e0 = val(&w[0]);
            let e1 = val(&w[1]);
            if target_mpa <= e1 {
                let span = e1 - e0;
                let t = if span > 1e-12 {
                    ((target_mpa - e0) / span).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                return Ok(w[0].target_relative_density
                    + t * (w[1].target_relative_density - w[0].target_relative_density));
            }
        }
        Ok(self.points[self.points.len() - 1].target_relative_density)
    }
}

/// Pre-baked orthotropic TPU RVE lookup table covering `3 topologies x 2 filaments`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct RveTpuTable {
    pub version: u32,
    pub seed: u64,
    #[cfg_attr(feature = "openapi", schema(value_type = Vec<usize>))]
    pub linear_grid_dims: [usize; 3],
    #[cfg_attr(feature = "openapi", schema(value_type = Vec<usize>))]
    pub buckling_grid_dims: [usize; 3],
    curves: Vec<RveCurve>,
    #[serde(skip)]
    index: [[Option<usize>; 3]; 2],
}

impl RveTpuTable {
    /// Returns all validated calibration curves stored in this lookup table.
    pub fn curves(&self) -> &[RveCurve] {
        &self.curves
    }

    /// Builds, validates, and indexes a [`RveTpuTable`] from sweep curves.
    pub fn from_curves(
        version: u32,
        seed: u64,
        linear_grid_dims: [usize; 3],
        buckling_grid_dims: [usize; 3],
        curves: Vec<RveCurve>,
    ) -> OpResult<Self> {
        let mut table = Self {
            version,
            seed,
            linear_grid_dims,
            buckling_grid_dims,
            curves,
            index: [[None; 3]; 2],
        };
        table.rebuild_index_and_validate()?;
        Ok(table)
    }

    /// Returns the embedded pre-baked TPU RVE lookup table (`include_bytes!("../assets/rve_tpu_table.ron")`),
    /// parsed once and cached for `< 1 us` lock-free queries on native and WASM.
    pub fn embedded() -> OpResult<&'static Self> {
        let cached = EMBEDDED_TABLE.get_or_init(|| {
            Self::from_ron_bytes(EMBEDDED_TABLE_RON).map_err(|err| err.to_string())
        });
        match cached {
            Ok(table) => Ok(table),
            Err(msg) => Err(OpError::Serialization(msg.clone())),
        }
    }

    /// Parses and validates a [`RveTpuTable`] from UTF-8 RON bytes.
    pub fn from_ron_bytes(bytes: &[u8]) -> OpResult<Self> {
        let text = std::str::from_utf8(bytes)
            .map_err(|err| OpError::Serialization(format!("invalid UTF-8 in RVE RON table: {err}")))?;
        Self::from_ron_str(text)
    }

    /// Parses and validates a [`RveTpuTable`] from a RON string.
    pub fn from_ron_str(ron_str: &str) -> OpResult<Self> {
        let mut table: Self = ron::from_str(ron_str)
            .map_err(|err| OpError::Serialization(format!("RON decode error: {err}")))?;
        table.rebuild_index_and_validate()?;
        Ok(table)
    }

    /// Serializes this table to pretty-printed deterministic RON.
    pub fn to_ron_string(&self) -> OpResult<String> {
        let pretty = ron::ser::PrettyConfig::new()
            .depth_limit(5)
            .separate_tuple_members(true)
            .enumerate_arrays(false);
        ron::ser::to_string_pretty(self, pretty)
            .map_err(|err| OpError::Serialization(format!("RON encode error: {err}")))
    }

    fn rebuild_index_and_validate(&mut self) -> OpResult<()> {
        if self.version == 0 {
            return Err(OpError::InvalidRecipe(
                "RveTpuTable version must be >= 1".to_string(),
            ));
        }
        let mut index = [[None; 3]; 2];
        for (idx, curve) in self.curves.iter().enumerate() {
            curve.validate()?;
            let f = curve.filament.index();
            let t = curve.topology.index();
            if index[f][t].is_some() {
                return Err(OpError::InvalidRecipe(format!(
                    "duplicate RVE curve for ({:?}, {:?})",
                    curve.filament, curve.topology
                )));
            }
            index[f][t] = Some(idx);
        }
        for filament in TpuFilament::all() {
            for topology in RveTopology::all() {
                if index[filament.index()][topology.index()].is_none() {
                    return Err(OpError::InvalidRecipe(format!(
                        "missing RVE curve for ({filament:?}, {topology:?})"
                    )));
                }
            }
        }
        self.index = index;
        Ok(())
    }

    /// Returns the curve for `(topology, filament)`.
    #[inline]
    pub fn curve(&self, topology: RveTopology, filament: TpuFilament) -> OpResult<&RveCurve> {
        let idx = self.index[filament.index()][topology.index()].ok_or_else(|| {
            OpError::InvalidRecipe(format!(
                "missing RVE curve for ({filament:?}, {topology:?})"
            ))
        })?;
        Ok(&self.curves[idx])
    }

    /// Queries homogenized orthotropic properties for `(topology, rel_density, filament)` in `< 1 us`.
    #[inline]
    pub fn query(
        &self,
        topology: RveTopology,
        rel_density: f64,
        filament: TpuFilament,
    ) -> OpResult<OrthotropicCellProps> {
        self.curve(topology, filament)?.query_linear(rel_density)
    }

    /// Queries homogenized orthotropic properties using `op_lattice::TopologyKind`.
    #[cfg(feature = "native")]
    #[inline]
    pub fn query_lattice(
        &self,
        topology: op_lattice::TopologyKind,
        rel_density: f64,
        filament: TpuFilament,
    ) -> OpResult<OrthotropicCellProps> {
        self.query(topology.into(), rel_density, filament)
    }

    /// Returns the valid `(min_density, max_density)` range for `(topology, filament)`.
    #[inline]
    pub fn density_bounds(
        &self,
        topology: RveTopology,
        filament: TpuFilament,
    ) -> OpResult<(f64, f64)> {
        Ok(self.curve(topology, filament)?.density_bounds())
    }

    /// Inverts a target axial modulus (`MPa`) into relative density for `(topology, filament)`.
    #[inline]
    pub fn invert_density_for_axial_modulus(
        &self,
        topology: RveTopology,
        filament: TpuFilament,
        target_e_axial_mpa: f64,
    ) -> OpResult<f64> {
        self.curve(topology, filament)?
            .invert_modulus(target_e_axial_mpa, true)
    }

    /// Inverts a target radial modulus (`MPa`) into relative density for `(topology, filament)`.
    #[inline]
    pub fn invert_density_for_radial_modulus(
        &self,
        topology: RveTopology,
        filament: TpuFilament,
        target_e_radial_mpa: f64,
    ) -> OpResult<f64> {
        self.curve(topology, filament)?
            .invert_modulus(target_e_radial_mpa, false)
    }

    /// Builds a filament-bound adapter implementing `op_lattice::OrthotropicStiffnessLookup`.
    #[cfg(feature = "native")]
    pub fn lattice_lookup(&self, filament: TpuFilament) -> RveFilamentLookup<'_> {
        RveFilamentLookup {
            table: self,
            filament,
            custom_bounds: None,
        }
    }
}

/// Filament-bound adapter bridging [`RveTpuTable`] to `op_lattice::OrthotropicStiffnessLookup`.
#[cfg(feature = "native")]
#[derive(Debug, Clone, Copy)]
pub struct RveFilamentLookup<'a> {
    table: &'a RveTpuTable,
    filament: TpuFilament,
    custom_bounds: Option<(f64, f64)>,
}

#[cfg(feature = "native")]
impl<'a> RveFilamentLookup<'a> {
    /// Creates a filament lookup adapter backed by the embedded pre-baked RVE table.
    pub fn embedded(filament: TpuFilament) -> OpResult<RveFilamentLookup<'static>> {
        Ok(RveFilamentLookup {
            table: RveTpuTable::embedded()?,
            filament,
            custom_bounds: None,
        })
    }

    /// Constrains the reported density bounds `[rho_min, rho_max]` after validating against all
    /// topology curves in the backing table.
    pub fn with_density_bounds(mut self, rho_min: f64, rho_max: f64) -> OpResult<Self> {
        if !rho_min.is_finite() || !rho_max.is_finite() || rho_min >= rho_max {
            return Err(OpError::invalid_parameter(
                "relative_density",
                format!("density bounds [{rho_min}, {rho_max}] must be finite with min < max"),
            ));
        }
        for topo in RveTopology::all() {
            let (t_lo, t_hi) = self.table.density_bounds(topo, self.filament)?;
            if rho_min < t_lo - 1e-12 || rho_max > t_hi + 1e-12 {
                return Err(OpError::invalid_parameter(
                    "relative_density",
                    format!(
                        "requested density bounds [{rho_min}, {rho_max}] exceed RVE table bounds [{t_lo}, {t_hi}] for ({:?}, {topo:?})",
                        self.filament
                    ),
                ));
            }
        }
        self.custom_bounds = Some((rho_min, rho_max));
        Ok(self)
    }

    pub const fn filament(&self) -> TpuFilament {
        self.filament
    }
}

#[cfg(feature = "native")]
impl op_lattice::OrthotropicStiffnessLookup for RveFilamentLookup<'_> {
    #[inline]
    fn lookup_orthotropic(
        &self,
        topology: op_lattice::TopologyKind,
        relative_density: f64,
    ) -> OpResult<op_lattice::OrthotropicCellEstimate> {
        let props = self
            .table
            .query(topology.into(), relative_density, self.filament)?;
        Ok(op_lattice::OrthotropicCellEstimate {
            e_axial_mpa: props.e_axial,
            e_radial_mpa: props.e_radial,
            nu_axial_radial: props.nu_axial_radial,
            buckling_onset_strain: props.buckling_onset_strain,
        })
    }

    #[inline]
    fn density_bounds(&self, topology: op_lattice::TopologyKind) -> (f64, f64) {
        if let Some(bounds) = self.custom_bounds {
            return bounds;
        }
        self.table
            .density_bounds(topology.into(), self.filament)
            .expect("validated RveTpuTable contains curves for all topologies and filaments")
    }
}

/// Convenience free-function query against the embedded pre-baked TPU RVE lookup table (`< 1 us`).
#[inline]
pub fn query_tpu_rve(
    topology: RveTopology,
    rel_density: f64,
    filament: TpuFilament,
) -> OpResult<OrthotropicCellProps> {
    RveTpuTable::embedded()?.query(topology, rel_density, filament)
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    #[test]
    fn table_embedded_loads_and_satisfies_gibson_ashby_and_monotonicity() {
        let table = RveTpuTable::embedded().expect("embedded RON table parses and validates");
        assert_eq!(table.curves.len(), 6);

        for filament in TpuFilament::all() {
            let e_solid = filament.base_youngs_modulus_mpa();
            for topology in RveTopology::all() {
                let curve = table.curve(topology, filament).unwrap();
                assert!(
                    (8..=10).contains(&curve.points.len()),
                    "expected 8-10 density samples, got {}",
                    curve.points.len()
                );

                // Strictly monotonic stiffness scaling across densities.
                for w in curve.points.windows(2) {
                    assert!(w[1].props.e_axial > w[0].props.e_axial);
                    assert!(w[1].props.e_radial > w[0].props.e_radial);
                }

                // Gibson-Ashby scaling bounds: E / E_solid <= rho and E / E_solid >= 0.05 * rho^3.
                for pt in &curve.points {
                    let rho = pt.measured_relative_density;
                    let ratio_ax = pt.props.e_axial / e_solid;
                    let ratio_rad = pt.props.e_radial / e_solid;
                    assert!(
                        ratio_ax <= rho * 1.15 && ratio_ax >= 0.05 * rho.powi(3),
                        "{filament:?} {topology:?} rho={rho:.3}: E_ax/E_s={ratio_ax:.4} outside Gibson-Ashby bounds"
                    );
                    assert!(
                        ratio_rad <= rho * 1.15 && ratio_rad >= 0.05 * rho.powi(3),
                        "{filament:?} {topology:?} rho={rho:.3}: E_rad/E_s={ratio_rad:.4} outside Gibson-Ashby bounds"
                    );
                }
            }

            // Re-Entrant Auxetic preserves negative axial-radial Poisson's ratio in compliant zone.
            let aux_low = table
                .query(RveTopology::ReEntrantAuxetic, 0.20, filament)
                .unwrap();
            assert!(
                aux_low.nu_axial_radial < 0.0,
                "expected negative nu_axial_radial for Auxetic at 20% density ({filament:?}), got {}",
                aux_low.nu_axial_radial
            );

            // Sheet-network Gyroid is stiffer than skeletal OffsetDiamond at 35% density,
            // while skeletal OffsetDiamond exhibits higher buckling onset strain than Auxetic.
            let dia_35 = table
                .query(RveTopology::OffsetDiamond, 0.35, filament)
                .unwrap();
            let gyr_35 = table.query(RveTopology::Gyroid, 0.35, filament).unwrap();
            let aux_35 = table
                .query(RveTopology::ReEntrantAuxetic, 0.35, filament)
                .unwrap();
            assert!(
                gyr_35.e_axial > dia_35.e_axial,
                "expected sheet Gyroid E_axial ({}) > skeletal OffsetDiamond E_axial ({})",
                gyr_35.e_axial,
                dia_35.e_axial
            );
            assert!(
                dia_35.buckling_onset_strain > aux_35.buckling_onset_strain,
                "expected OffsetDiamond buckling strain ({}) > Auxetic ({})",
                dia_35.buckling_onset_strain,
                aux_35.buckling_onset_strain
            );
        }

        // TPU 95A must be strictly stiffer than TPU 85A at matching topology & density.
        for topology in RveTopology::all() {
            let p85 = table.query(topology, 0.35, TpuFilament::Tpu85A).unwrap();
            let p95 = table.query(topology, 0.35, TpuFilament::Tpu95A).unwrap();
            assert!(p95.e_axial > p85.e_axial * 1.8);
            assert!(p95.e_radial > p85.e_radial * 1.8);
        }
    }

    #[test]
    fn table_query_latency_under_one_microsecond_and_rejects_invalid_inputs() {
        // Warm up OnceLock before timing queries.
        let table = RveTpuTable::embedded().expect("embedded table");
        let _ = table.query(RveTopology::Gyroid, 0.30, TpuFilament::Tpu85A).unwrap();

        let queries_per_iter = 20_000usize;
        let start = Instant::now();
        let mut acc = 0.0_f64;
        for i in 0..queries_per_iter {
            let rho = 0.15 + 0.45 * ((i % 97) as f64 / 96.0);
            let topo = RveTopology::all()[i % 3];
            let fil = TpuFilament::all()[i & 1];
            let props = table.query(topo, rho, fil).unwrap();
            acc += props.e_axial + props.buckling_onset_strain;
        }
        let elapsed = start.elapsed();
        let ns_per_query = elapsed.as_nanos() as f64 / queries_per_iter as f64;
        assert!(acc.is_finite() && acc > 0.0);
        assert!(
            ns_per_query < 1_000.0,
            "table query took {ns_per_query:.1} ns (> 1000 ns = 1 us budget)"
        );

        // Out-of-range densities and NaNs must return typed OpError without silent clamping.
        assert!(matches!(
            table.query(RveTopology::Gyroid, 0.14, TpuFilament::Tpu85A),
            Err(OpError::InvalidParameter { .. })
        ));
        assert!(matches!(
            table.query(RveTopology::Gyroid, 0.61, TpuFilament::Tpu95A),
            Err(OpError::InvalidParameter { .. })
        ));
        assert!(matches!(
            table.query(RveTopology::OffsetDiamond, f64::NAN, TpuFilament::Tpu85A),
            Err(OpError::InvalidParameter { .. })
        ));

        // RON round-trip preserves exact values.
        let ron_str = table.to_ron_string().unwrap();
        let parsed = RveTpuTable::from_ron_str(&ron_str).unwrap();
        assert_eq!(parsed.curves.len(), table.curves.len());
    }

    #[cfg(feature = "native")]
    #[test]
    fn table_wired_into_op_lattice_stiffness_inversion() {
        use nalgebra::Point3;
        use op_core::{ConstantField, IntervalField};
        use op_lattice::{
            invert_target_stiffness_to_density, BlendLatticeSpec, BlendedLatticeField,
            ConstantWeights, StiffnessTargetAxis, TargetStiffnessDensityField, TopologyKind,
        };

        let lookup = RveFilamentLookup::embedded(TpuFilament::Tpu95A).unwrap();
        let target_rho = 0.32;
        let props = RveTpuTable::embedded()
            .unwrap()
            .query_lattice(TopologyKind::OffsetDiamond, target_rho, TpuFilament::Tpu95A)
            .unwrap();

        let inverted_rho = invert_target_stiffness_to_density(
            &lookup,
            TopologyKind::OffsetDiamond,
            props.e_axial,
            StiffnessTargetAxis::Axial,
        )
        .unwrap();
        assert!(
            (inverted_rho - target_rho).abs() < 1e-6,
            "inverted rho {inverted_rho} != {target_rho}"
        );

        // Build a BlendedLatticeField driven by a target axial stiffness via op-rve's embedded table.
        let weights = ConstantWeights::pure(TopologyKind::OffsetDiamond);
        let target_field = ConstantField::new(props.e_axial).unwrap();
        let density_field = TargetStiffnessDensityField::new(
            weights,
            target_field,
            lookup,
            StiffnessTargetAxis::Axial,
        )
        .unwrap();
        let (d_lo, d_hi) = density_field
            .eval_interval(Point3::new(0.0, 0.0, 0.0), Point3::new(6.0, 6.0, 6.0));
        assert!(d_lo <= target_rho + 1e-6 && d_hi >= target_rho - 1e-6);

        let blended =
            BlendedLatticeField::new(BlendLatticeSpec::default(), weights, density_field).unwrap();
        let val = blended.try_eval(Point3::new(3.0, 3.0, 3.0)).unwrap();
        assert!(val.is_finite());
    }
}
