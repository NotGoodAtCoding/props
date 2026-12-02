//! Spatially varying Winkler soft-tissue foundation springs on the inner liner surface.
//!
//! Soft-tissue compliance is modeled per unit area (`k_limb(x)` in `MPa/mm` = `N/mm^3`):
//! - High stiffness over bony prominences (`tibial_crest`, `fibular_head`, `patella`) so
//!   pressure spikes emerge naturally without rigid clamping of the inner surface.
//! - Low stiffness over soft muscle belly (`calf_belly`) so soft tissue yields compliantly.
//!
//! Each inner surface node `i` with tributary area `A_i` receives normal spring stiffness
//! `k_n,i = k_limb(X_i) * A_i` (`N/mm`) and optional tangential shear coupling
//! `k_t,i = tangential_stiffness_ratio * k_n,i`.

use std::collections::BTreeMap;

use faer::sparse::Triplet;
use nalgebra::{Matrix3, Point3, Vector3};
use op_core::{
    ConstantField, IntervalField, LandmarkRbfField, LandmarkRbfTerm, OpError, OpResult, RbfKernel,
    ScalarField, Vec3,
};
use op_lattice::{ClampedRbfField, ClinicalLandmarks};
use serde::{Deserialize, Serialize};

use crate::extruded_mesh::ExtrudedLinerMesh;

/// Axial/normal support behavior of the limb soft-tissue Winkler foundation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum WinklerSupportMode {
    /// Symmetric linear spring resisting both inward tissue compression and outward separation.
    #[default]
    Bilateral,
    /// Unilateral soft-tissue compression (`d_n <= 0`) with reduced tensile suction ratio (`0..=1`).
    CompressionOnly { tension_ratio: f64 },
}

impl WinklerSupportMode {
    /// Validates support-mode parameters.
    pub fn validate(&self) -> OpResult<()> {
        if let Self::CompressionOnly { tension_ratio } = self {
            if !tension_ratio.is_finite() || !(0.0..=1.0).contains(tension_ratio) {
                return Err(OpError::invalid_parameter(
                    "tension_ratio",
                    "Winkler CompressionOnly tension_ratio must be finite and in [0.0, 1.0]",
                ));
            }
        }
        Ok(())
    }
}

/// Configuration for landmark-driven residual-limb Winkler foundation stiffness (`MPa/mm`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WinklerConfig {
    /// Baseline subcutaneous tissue foundation modulus (`MPa/mm`, `N/mm^3`).
    pub baseline_stiffness_mpa_per_mm: f64,
    /// Soft-tissue foundation modulus over posterior calf belly (`MPa/mm`).
    pub calf_soft_stiffness_mpa_per_mm: f64,
    /// Stiff foundation modulus over bony prominences (`tibial_crest`, `fibular_head`) (`MPa/mm`).
    pub bony_peak_stiffness_mpa_per_mm: f64,
    /// Moderate foundation modulus over load-transfer zones (`patellar_tendon_bar`, `popliteal`) (`MPa/mm`).
    pub load_transfer_stiffness_mpa_per_mm: f64,
    /// RBF influence radius around bony prominences (`mm`).
    pub bony_radius_mm: f64,
    /// RBF influence radius around load-transfer zones (`mm`).
    pub load_transfer_radius_mm: f64,
    /// RBF influence radius around posterior calf belly (`mm`).
    pub calf_radius_mm: f64,
    /// Ratio of tangential skin-liner shear stiffness to normal foundation stiffness (`>= 0`).
    pub tangential_stiffness_ratio: f64,
    /// Bilateral or compression-only normal response.
    pub support_mode: WinklerSupportMode,
    /// Radial basis kernel shape.
    pub kernel: RbfKernel,
}

impl Default for WinklerConfig {
    fn default() -> Self {
        Self {
            baseline_stiffness_mpa_per_mm: 0.16,
            calf_soft_stiffness_mpa_per_mm: 0.04,
            bony_peak_stiffness_mpa_per_mm: 2.40,
            load_transfer_stiffness_mpa_per_mm: 0.55,
            bony_radius_mm: 24.0,
            load_transfer_radius_mm: 24.0,
            calf_radius_mm: 40.0,
            tangential_stiffness_ratio: 0.15,
            support_mode: WinklerSupportMode::Bilateral,
            kernel: RbfKernel::CompactWendlandC2,
        }
    }
}

impl WinklerConfig {
    /// Validates all stiffness bounds, radii, and ratios.
    pub fn validate(&self) -> OpResult<()> {
        for (name, val) in [
            (
                "baseline_stiffness_mpa_per_mm",
                self.baseline_stiffness_mpa_per_mm,
            ),
            (
                "calf_soft_stiffness_mpa_per_mm",
                self.calf_soft_stiffness_mpa_per_mm,
            ),
            (
                "bony_peak_stiffness_mpa_per_mm",
                self.bony_peak_stiffness_mpa_per_mm,
            ),
            (
                "load_transfer_stiffness_mpa_per_mm",
                self.load_transfer_stiffness_mpa_per_mm,
            ),
            ("bony_radius_mm", self.bony_radius_mm),
            ("load_transfer_radius_mm", self.load_transfer_radius_mm),
            ("calf_radius_mm", self.calf_radius_mm),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(OpError::invalid_parameter(
                    name,
                    format!("{name} must be finite and > 0 (got {val})"),
                ));
            }
        }
        if self.calf_soft_stiffness_mpa_per_mm > self.baseline_stiffness_mpa_per_mm {
            return Err(OpError::invalid_parameter(
                "calf_soft_stiffness_mpa_per_mm",
                "calf_soft_stiffness_mpa_per_mm must be <= baseline_stiffness_mpa_per_mm",
            ));
        }
        if self.bony_peak_stiffness_mpa_per_mm < self.baseline_stiffness_mpa_per_mm {
            return Err(OpError::invalid_parameter(
                "bony_peak_stiffness_mpa_per_mm",
                "bony_peak_stiffness_mpa_per_mm must be >= baseline_stiffness_mpa_per_mm",
            ));
        }
        if !self.tangential_stiffness_ratio.is_finite() || self.tangential_stiffness_ratio < 0.0 {
            return Err(OpError::invalid_parameter(
                "tangential_stiffness_ratio",
                "tangential_stiffness_ratio must be finite and >= 0",
            ));
        }
        self.support_mode.validate()
    }
}

/// Spatial Winkler soft-tissue stiffness field `k_limb(x)` (`MPa/mm` = `N/mm^3`).
#[derive(Debug, Clone, PartialEq)]
pub enum WinklerStiffnessField {
    Uniform(ConstantField),
    Anatomical(ClampedRbfField),
}

impl WinklerStiffnessField {
    /// Creates a spatially uniform Winkler stiffness field (`MPa/mm`).
    pub fn uniform(k_mpa_per_mm: f64) -> OpResult<Self> {
        if !k_mpa_per_mm.is_finite() || k_mpa_per_mm <= 0.0 {
            return Err(OpError::invalid_parameter(
                "k_mpa_per_mm",
                "uniform Winkler stiffness must be finite and > 0 MPa/mm",
            ));
        }
        Ok(Self::Uniform(ConstantField::new(k_mpa_per_mm)?))
    }

    /// Builds an anatomically varying Winkler stiffness field from [`ClinicalLandmarks`].
    pub fn from_landmarks(
        landmarks: &ClinicalLandmarks,
        config: &WinklerConfig,
    ) -> OpResult<Self> {
        landmarks.validate()?;
        config.validate()?;

        let k = config.kernel;
        let base = config.baseline_stiffness_mpa_per_mm;
        let min_k = config.calf_soft_stiffness_mpa_per_mm;
        let max_k = config.bony_peak_stiffness_mpa_per_mm;

        let bony_boost = max_k - base;
        let load_boost = (config.load_transfer_stiffness_mpa_per_mm - base).max(0.0);
        let calf_drop = base - min_k;

        let crest_prox = Point3::new(
            landmarks.tibial_crest.x,
            landmarks.tibial_crest.y,
            landmarks.tibial_crest.z + 24.0,
        );
        let crest_dist = Point3::new(
            landmarks.tibial_crest.x,
            landmarks.tibial_crest.y * 0.85,
            landmarks.tibial_crest.z - 28.0,
        );

        let mut terms = vec![
            LandmarkRbfTerm::new(landmarks.tibial_crest, config.bony_radius_mm, bony_boost)?,
            LandmarkRbfTerm::new(crest_prox, config.bony_radius_mm * 0.85, 0.75 * bony_boost)?,
            LandmarkRbfTerm::new(crest_dist, config.bony_radius_mm * 0.85, 0.75 * bony_boost)?,
            LandmarkRbfTerm::new(landmarks.fibular_head, config.bony_radius_mm, bony_boost)?,
            LandmarkRbfTerm::new(
                landmarks.patellar_tendon_bar,
                config.load_transfer_radius_mm,
                load_boost,
            )?,
            LandmarkRbfTerm::new(landmarks.calf_belly, config.calf_radius_mm, -calf_drop)?,
        ];
        if let Some(pop) = landmarks.popliteal {
            terms.push(LandmarkRbfTerm::new(
                pop,
                config.load_transfer_radius_mm,
                0.7 * load_boost,
            )?);
        }
        if let Some(pat) = landmarks.patella {
            terms.push(LandmarkRbfTerm::new(
                pat,
                config.bony_radius_mm,
                0.9 * bony_boost,
            )?);
        }
        if let Some(dist) = landmarks.distal_end {
            terms.push(LandmarkRbfTerm::new(
                dist,
                config.bony_radius_mm * 0.9,
                0.55 * bony_boost,
            )?);
        }

        let rbf = LandmarkRbfField::new(base, k, terms)?;
        let clamped = ClampedRbfField::new(rbf, min_k, max_k)?;
        Ok(Self::Anatomical(clamped))
    }

    /// Builds an anatomically varying Winkler stiffness field directly from a landmark map.
    pub fn from_landmark_map(
        map: &BTreeMap<String, Vec3>,
        config: &WinklerConfig,
    ) -> OpResult<Self> {
        let landmarks = ClinicalLandmarks::from_map(map)?;
        Self::from_landmarks(&landmarks, config)
    }
}

impl ScalarField for WinklerStiffnessField {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        match self {
            Self::Uniform(f) => f.eval(p),
            Self::Anatomical(f) => f.eval(p),
        }
    }
}

impl IntervalField for WinklerStiffnessField {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        match self {
            Self::Uniform(f) => f.eval_interval(min, max),
            Self::Anatomical(f) => f.eval_interval(min, max),
        }
    }
}

/// Single inner-surface nodal Winkler spring element.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WinklerSpring {
    /// Global node index on the inner liner surface.
    pub node: usize,
    /// Unit outward limb normal (pointing from limb into liner).
    pub normal: Vector3<f64>,
    /// Lumped tributary surface area (`mm^2`).
    pub area_mm2: f64,
    /// Foundation modulus normal to the limb (`MPa/mm`).
    pub k_normal_mpa_per_mm: f64,
    /// Foundation shear modulus tangent to the limb (`MPa/mm`).
    pub k_tangent_mpa_per_mm: f64,
    /// Prescribed radial limb surface motion along `+normal` (`mm`; `> 0` swelling, `< 0` shrinkage).
    pub prescribed_limb_radial_disp_mm: f64,
}

/// Assembled collection of inner-surface Winkler soft-tissue foundation springs.
#[derive(Debug, Clone, PartialEq)]
pub struct WinklerFoundation {
    pub springs: Vec<WinklerSpring>,
    pub support_mode: WinklerSupportMode,
}

impl WinklerFoundation {
    /// Constructs a [`WinklerFoundation`] over all inner nodes of an [`ExtrudedLinerMesh`]
    /// using an arbitrary [`ScalarField`] evaluating `k_limb(x)` in `MPa/mm`.
    pub fn from_extruded_mesh(
        liner: &ExtrudedLinerMesh,
        stiffness_field: &dyn ScalarField,
        tangential_stiffness_ratio: f64,
        support_mode: WinklerSupportMode,
    ) -> OpResult<Self> {
        if !tangential_stiffness_ratio.is_finite() || tangential_stiffness_ratio < 0.0 {
            return Err(OpError::invalid_parameter(
                "tangential_stiffness_ratio",
                "tangential_stiffness_ratio must be finite and >= 0",
            ));
        }
        support_mode.validate()?;

        let mut springs = Vec::with_capacity(liner.inner_nodes.len());
        for (idx, &node) in liner.inner_nodes.iter().enumerate() {
            let p = liner.fem_mesh.nodes[node];
            let k_n = stiffness_field.eval(p);
            if !k_n.is_finite() || k_n <= 0.0 {
                return Err(OpError::invalid_parameter(
                    "k_limb",
                    format!("non-finite or non-positive Winkler stiffness {k_n} at inner node {node}"),
                ));
            }
            let area = liner.inner_nodal_areas[idx];
            if !area.is_finite() || area <= 0.0 {
                return Err(OpError::InvalidGeometry(format!(
                    "inner node {node} has non-positive tributary area {area}"
                )));
            }
            springs.push(WinklerSpring {
                node,
                normal: liner.inner_normals[idx],
                area_mm2: area,
                k_normal_mpa_per_mm: k_n,
                k_tangent_mpa_per_mm: k_n * tangential_stiffness_ratio,
                prescribed_limb_radial_disp_mm: 0.0,
            });
        }
        Ok(Self {
            springs,
            support_mode,
        })
    }

    /// Convenience constructor building an anatomically varying foundation from [`ClinicalLandmarks`].
    pub fn from_landmarks(
        liner: &ExtrudedLinerMesh,
        landmarks: &ClinicalLandmarks,
        config: &WinklerConfig,
    ) -> OpResult<Self> {
        let field = WinklerStiffnessField::from_landmarks(landmarks, config)?;
        Self::from_extruded_mesh(
            liner,
            &field,
            config.tangential_stiffness_ratio,
            config.support_mode,
        )
    }

    /// Convenience constructor building a spatially uniform foundation (`MPa/mm`).
    pub fn uniform(
        liner: &ExtrudedLinerMesh,
        k_mpa_per_mm: f64,
        tangential_stiffness_ratio: f64,
        support_mode: WinklerSupportMode,
    ) -> OpResult<Self> {
        let field = WinklerStiffnessField::uniform(k_mpa_per_mm)?;
        Self::from_extruded_mesh(liner, &field, tangential_stiffness_ratio, support_mode)
    }

    /// Sets a uniform radial limb volume shift (`mm`) along each spring's outward normal.
    pub fn set_uniform_radial_limb_shift(&mut self, delta_r_mm: f64) -> OpResult<()> {
        if !delta_r_mm.is_finite() {
            return Err(OpError::invalid_parameter(
                "delta_r_mm",
                "radial limb shift must be finite",
            ));
        }
        for s in &mut self.springs {
            s.prescribed_limb_radial_disp_mm = delta_r_mm;
        }
        Ok(())
    }

    /// Sets a spatially varying radial limb volume shift (`mm`) sampled at each inner node.
    pub fn set_radial_limb_shift_field(
        &mut self,
        liner: &ExtrudedLinerMesh,
        shift_field: &dyn ScalarField,
    ) -> OpResult<()> {
        if self.springs.len() != liner.inner_nodes.len() {
            return Err(OpError::invalid_parameter(
                "springs",
                "WinklerFoundation spring count does not match ExtrudedLinerMesh inner_nodes",
            ));
        }
        for s in &mut self.springs {
            let p = liner.fem_mesh.nodes[s.node];
            let d = shift_field.eval(p);
            if !d.is_finite() {
                return Err(OpError::invalid_parameter(
                    "shift_field",
                    format!("non-finite radial limb shift at node {}", s.node),
                ));
            }
            s.prescribed_limb_radial_disp_mm = d;
        }
        Ok(())
    }

    /// Accumulates Winkler foundation potential energy (`N*mm`), internal forces (`N`), and
    /// optional tangent stiffness triplets (`N/mm`).
    pub fn accumulate(
        &self,
        displacements: &[f64],
        load_factor: f64,
        energy: &mut f64,
        internal_forces: &mut [f64],
        mut triplets: Option<&mut Vec<Triplet<usize, usize, f64>>>,
    ) -> OpResult<()> {
        let block_fn = triplets.as_deref_mut().map(|tris| {
            move |node: usize, k_block: &Matrix3<f64>| {
                let base = 3 * node;
                for r in 0..3 {
                    for c in 0..3 {
                        let val = k_block[(r, c)];
                        if val != 0.0 {
                            tris.push(Triplet::new(base + r, base + c, val));
                        }
                    }
                }
            }
        });
        self.accumulate_with_block_fn(displacements, load_factor, energy, internal_forces, block_fn)
    }

    /// Accumulates Winkler foundation potential energy (`N*mm`), internal forces (`N`), and
    /// optional 3x3 nodal diagonal tangent blocks (`N/mm`) via `block_fn(node, block)`.
    pub fn accumulate_with_block_fn<F: FnMut(usize, &Matrix3<f64>)>(
        &self,
        displacements: &[f64],
        load_factor: f64,
        energy: &mut f64,
        internal_forces: &mut [f64],
        mut block_fn: Option<F>,
    ) -> OpResult<()> {
        if !load_factor.is_finite() {
            return Err(OpError::invalid_parameter(
                "load_factor",
                "load_factor must be finite",
            ));
        }
        for s in &self.springs {
            let base = 3 * s.node;
            if base + 2 >= displacements.len() || base + 2 >= internal_forces.len() {
                return Err(OpError::invalid_parameter(
                    "displacements",
                    format!("spring node {} out of bounds for DOF vector", s.node),
                ));
            }
            let u = Vector3::new(
                displacements[base],
                displacements[base + 1],
                displacements[base + 2],
            );
            let u_target = s.normal * (load_factor * s.prescribed_limb_radial_disp_mm);
            let d = u - u_target;
            let d_n = d.dot(&s.normal);
            let d_t = d - s.normal * d_n;

            let k_n_eff = match self.support_mode {
                WinklerSupportMode::Bilateral => s.k_normal_mpa_per_mm * s.area_mm2,
                WinklerSupportMode::CompressionOnly { tension_ratio } => {
                    let scale = if d_n <= 0.0 { 1.0 } else { tension_ratio };
                    s.k_normal_mpa_per_mm * s.area_mm2 * scale
                }
            };
            let k_t = s.k_tangent_mpa_per_mm * s.area_mm2;

            *energy += 0.5 * k_n_eff * d_n * d_n + 0.5 * k_t * d_t.norm_squared();
            let f_w = s.normal * (k_n_eff * d_n) + d_t * k_t;
            internal_forces[base] += f_w.x;
            internal_forces[base + 1] += f_w.y;
            internal_forces[base + 2] += f_w.z;

            if let Some(ref mut emit) = block_fn {
                let k_block =
                    (s.normal * s.normal.transpose()) * (k_n_eff - k_t) + Matrix3::identity() * k_t;
                emit(s.node, &k_block);
            }
        }
        Ok(())
    }

    /// Recovers compressive normal pressure (`MPa`, positive when compressing the limb)
    /// at each inner-surface spring node for converged displacements at `load_factor = 1.0`.
    pub fn recover_interface_pressures(&self, displacements: &[f64]) -> OpResult<Vec<f64>> {
        let mut pressures = Vec::with_capacity(self.springs.len());
        for s in &self.springs {
            let base = 3 * s.node;
            if base + 2 >= displacements.len() {
                return Err(OpError::invalid_parameter(
                    "displacements",
                    format!("spring node {} out of bounds for DOF vector", s.node),
                ));
            }
            let u = Vector3::new(
                displacements[base],
                displacements[base + 1],
                displacements[base + 2],
            );
            let u_target = s.normal * s.prescribed_limb_radial_disp_mm;
            let d_n = (u - u_target).dot(&s.normal);
            let k_mod = match self.support_mode {
                WinklerSupportMode::Bilateral => s.k_normal_mpa_per_mm,
                WinklerSupportMode::CompressionOnly { tension_ratio } => {
                    if d_n <= 0.0 {
                        s.k_normal_mpa_per_mm
                    } else {
                        s.k_normal_mpa_per_mm * tension_ratio
                    }
                }
            };
            // Positive pressure means inward compression against the limb (`d_n < 0`).
            pressures.push((-k_mod * d_n).max(0.0));
        }
        Ok(pressures)
    }
}

#[cfg(test)]
mod tests {
    use op_core::LinerSocketInterface;
    use op_rectify::{build_coupled_liner_socket_sdfs, generate_transtibial_limb};

    use super::*;
    use crate::extruded_mesh::{extrude_coupled_liner, RadialExtrusionConfig};

    #[test]
    fn winkler_landmarks_spike_over_bony_prominences_vs_calf() {
        let tt = generate_transtibial_limb(160.0, 50.0, 32.0, 30.0, false, false, 16, 24, 99)
            .unwrap();
        let landmarks = ClinicalLandmarks::from_map(&tt.landmark_coords).unwrap();
        let cfg = WinklerConfig::default();
        let field = WinklerStiffnessField::from_landmarks(&landmarks, &cfg).unwrap();

        let k_crest = field.eval(landmarks.tibial_crest);
        let k_fib = field.eval(landmarks.fibular_head);
        let k_calf = field.eval(landmarks.calf_belly);

        assert!(
            k_crest > 10.0 * k_calf,
            "expected tibial crest stiffness ({k_crest}) >> calf belly ({k_calf})"
        );
        assert!(
            k_fib > 10.0 * k_calf,
            "expected fibular head stiffness ({k_fib}) >> calf belly ({k_calf})"
        );

        let coupled =
            build_coupled_liner_socket_sdfs(&tt.mesh, 5.0, &LinerSocketInterface::default())
                .unwrap();
        let liner =
            extrude_coupled_liner(&coupled, &RadialExtrusionConfig::default()).unwrap();
        let winkler = WinklerFoundation::from_landmarks(&liner, &landmarks, &cfg).unwrap();
        assert_eq!(winkler.springs.len(), liner.inner_nodes.len());
    }
}
