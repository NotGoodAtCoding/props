//! Landmark-driven heuristic clinical pressure, target density, and topology weight fields
//! for transtibial (TT) O&P liners prior to full biomechanical FEA.
//!
//! Coordinates are strictly in millimeters (`mm`, right-handed Z-up with `+Z` proximal,
//! `+Y` anterior, `-Y` posterior).

use std::collections::BTreeMap;

use nalgebra::Point3;
use op_core::{
    IntervalField, LandmarkRbfField, LandmarkRbfTerm, OpError, OpResult, RbfKernel, ScalarField,
    Vec3,
};
use serde::{Deserialize, Serialize};

use crate::blend::{
    BlendLatticeSpec, BlendedLatticeField, NormalizedWeightField, TopologyWeightField,
};
use crate::unit_cells::{TopologyKind, UnitCellSpec};

/// Anatomical landmark coordinates (`mm`) used to synthesize clinical heuristic fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClinicalLandmarks {
    /// Anterior tibial crest bony prominence (`mm`).
    pub tibial_crest: Point3<f64>,
    /// Lateral fibular head bony prominence (`mm`).
    pub fibular_head: Point3<f64>,
    /// Patellar tendon bar primary load-transfer landmark (`mm`).
    pub patellar_tendon_bar: Point3<f64>,
    /// Posterior gastrocnemius / calf belly soft-tissue volume-swing center (`mm`).
    pub calf_belly: Point3<f64>,
    /// Optional posterior popliteal fossa counter-pressure landmark (`mm`).
    pub popliteal: Option<Point3<f64>>,
    /// Optional distal residual limb apex (`mm`).
    pub distal_end: Option<Point3<f64>>,
    /// Optional anterior patella prominence (`mm`).
    pub patella: Option<Point3<f64>>,
}

impl ClinicalLandmarks {
    /// Constructs and validates [`ClinicalLandmarks`] from a landmark coordinate map
    /// (such as `SyntheticLimbCase::landmark_coords` or `OpRecipe::landmarks`).
    ///
    /// Accepts either `"pt_bar"` or `"mpt"` for the patellar tendon bar, and infers a
    /// canonical posterior `"calf_belly"` center if not explicitly present in the map.
    pub fn from_map(map: &BTreeMap<String, Vec3>) -> OpResult<Self> {
        let req = |key: &str| -> OpResult<Point3<f64>> {
            let v = map.get(key).ok_or_else(|| {
                OpError::invalid_parameter(
                    "landmarks",
                    format!("missing required anatomical landmark `{key}`"),
                )
            })?;
            if !v.is_finite() {
                return Err(OpError::invalid_parameter(
                    "landmarks",
                    format!("landmark `{key}` has non-finite coordinates"),
                ));
            }
            Ok(v.to_point3())
        };

        let opt = |key: &str| -> OpResult<Option<Point3<f64>>> {
            match map.get(key) {
                Some(v) => {
                    if !v.is_finite() {
                        return Err(OpError::invalid_parameter(
                            "landmarks",
                            format!("landmark `{key}` has non-finite coordinates"),
                        ));
                    }
                    Ok(Some(v.to_point3()))
                }
                None => Ok(None),
            }
        };

        let tibial_crest = req("tibial_crest")?;
        let fibular_head = req("fibular_head")?;
        let patellar_tendon_bar = if map.contains_key("pt_bar") {
            req("pt_bar")?
        } else {
            req("mpt")?
        };
        let popliteal = opt("popliteal")?;
        let distal_end = opt("distal_end")?;
        let patella = opt("patella")?;

        let calf_belly = match opt("calf_belly")? {
            Some(cb) => cb,
            None => {
                let y_post = popliteal
                    .map(|p| p.y)
                    .unwrap_or_else(|| -tibial_crest.y.abs().max(35.0));
                let z_calf = 0.7 * tibial_crest.z + 0.3 * patellar_tendon_bar.z;
                Point3::new(0.0, y_post, z_calf)
            }
        };

        let landmarks = Self {
            tibial_crest,
            fibular_head,
            patellar_tendon_bar,
            calf_belly,
            popliteal,
            distal_end,
            patella,
        };
        landmarks.validate()?;
        Ok(landmarks)
    }

    /// Validates that all landmark coordinates are finite.
    pub fn validate(&self) -> OpResult<()> {
        for (name, pt) in [
            ("tibial_crest", self.tibial_crest),
            ("fibular_head", self.fibular_head),
            ("patellar_tendon_bar", self.patellar_tendon_bar),
            ("calf_belly", self.calf_belly),
        ] {
            if !pt.coords.iter().all(|v| v.is_finite()) {
                return Err(OpError::invalid_parameter(
                    name,
                    "landmark coordinates must be finite",
                ));
            }
        }
        for (name, opt_pt) in [
            ("popliteal", self.popliteal),
            ("distal_end", self.distal_end),
            ("patella", self.patella),
        ] {
            if let Some(pt) = opt_pt {
                if !pt.coords.iter().all(|v| v.is_finite()) {
                    return Err(OpError::invalid_parameter(
                        name,
                        "optional landmark coordinates must be finite",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Clinician-facing tuning parameters for [`ClinicalHeuristicField`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeuristicFieldConfig {
    /// Bony prominence relief intensity in `[0.0, 1.0]` (drives low-density Gyroid).
    pub bony_relief_softness: f64,
    /// Soft-tissue volume-swing accommodation in `[0.0, 1.0]` (drives Auxetic over calf belly).
    pub volume_swing_accommodation: f64,
    /// Baseline liner relative density in `[0.15, 0.60]`.
    pub base_relative_density: f64,
    /// Minimum target relative density in `[0.15, 0.60]`.
    pub min_relative_density: f64,
    /// Maximum target relative density in `[0.15, 0.60]`.
    pub max_relative_density: f64,
    /// Spatial RBF influence radius around bony prominences (`mm`).
    pub bony_radius_mm: f64,
    /// Spatial RBF influence radius around load-transfer zones (`mm`).
    pub load_transfer_radius_mm: f64,
    /// Spatial RBF influence radius around calf belly volume-swing zones (`mm`).
    pub calf_radius_mm: f64,
    /// Radial basis kernel used for smooth landmark falloff.
    pub kernel: RbfKernel,
    /// Multi-topology blending parameters (`cell_sizes_mm`, min strut, transition reinforcement).
    pub blend_spec: BlendLatticeSpec,
}

impl Default for HeuristicFieldConfig {
    fn default() -> Self {
        let blend_spec = BlendLatticeSpec::default();
        Self {
            bony_relief_softness: 0.75,
            volume_swing_accommodation: 0.65,
            base_relative_density: 0.35,
            min_relative_density: blend_spec.min_relative_density,
            max_relative_density: blend_spec.max_relative_density,
            bony_radius_mm: 28.0,
            load_transfer_radius_mm: 26.0,
            calf_radius_mm: 42.0,
            kernel: RbfKernel::CompactWendlandC2,
            blend_spec,
        }
    }
}

impl HeuristicFieldConfig {
    /// Validates all clinician sliders, density bounds, influence radii, and blend parameters.
    pub fn validate(&self) -> OpResult<()> {
        for (name, val) in [
            ("bony_relief_softness", self.bony_relief_softness),
            (
                "volume_swing_accommodation",
                self.volume_swing_accommodation,
            ),
        ] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(OpError::invalid_parameter(
                    name,
                    "must be finite and within [0.0, 1.0]",
                ));
            }
        }
        for (name, val) in [
            ("bony_radius_mm", self.bony_radius_mm),
            ("load_transfer_radius_mm", self.load_transfer_radius_mm),
            ("calf_radius_mm", self.calf_radius_mm),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(OpError::invalid_parameter(
                    name,
                    "influence radius must be finite and > 0 mm",
                ));
            }
        }
        if !self.min_relative_density.is_finite()
            || !self.base_relative_density.is_finite()
            || !self.max_relative_density.is_finite()
            || self.min_relative_density < UnitCellSpec::MIN_RELATIVE_DENSITY
            || self.max_relative_density > UnitCellSpec::MAX_RELATIVE_DENSITY
            || self.min_relative_density > self.base_relative_density
            || self.base_relative_density > self.max_relative_density
        {
            return Err(OpError::invalid_parameter(
                "relative_density",
                "requires 0.15 <= min_relative_density <= base_relative_density <= max_relative_density <= 0.60",
            ));
        }
        self.blend_spec.validate()?;
        Ok(())
    }
}

/// Clamped [`LandmarkRbfField`] preserving exact conservative interval bounds `[lo.clamp, hi.clamp]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ClampedRbfField {
    inner: LandmarkRbfField,
    min_val: f64,
    max_val: f64,
}

impl ClampedRbfField {
    /// Creates a bounded RBF field clamped to `[min_val, max_val]`.
    pub fn new(inner: LandmarkRbfField, min_val: f64, max_val: f64) -> OpResult<Self> {
        if !min_val.is_finite() || !max_val.is_finite() || min_val > max_val {
            return Err(OpError::invalid_parameter(
                "clamp_bounds",
                "clamped RBF bounds must be finite with min_val <= max_val",
            ));
        }
        Ok(Self {
            inner,
            min_val,
            max_val,
        })
    }

    pub fn inner(&self) -> &LandmarkRbfField {
        &self.inner
    }

    pub const fn bounds(&self) -> (f64, f64) {
        (self.min_val, self.max_val)
    }
}

impl ScalarField for ClampedRbfField {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.inner.eval(p).clamp(self.min_val, self.max_val)
    }
}

impl IntervalField for ClampedRbfField {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        let (lo, hi) = self.inner.eval_interval(min, max);
        (
            lo.clamp(self.min_val, self.max_val),
            hi.clamp(self.min_val, self.max_val),
        )
    }
}

/// Target relative-density field (`0.15..=0.60`) derived from clinical landmarks.
pub type ClinicalDensityField = ClampedRbfField;

/// Normalized `[w_gyroid, w_diamond, w_auxetic]` weight field derived from clinical landmarks.
pub type ClinicalTopologyWeights =
    NormalizedWeightField<LandmarkRbfField, LandmarkRbfField, LandmarkRbfField>;

/// Landmark-based heuristic clinical pressure, density, and multi-topology weight field.
///
/// Implements [`ScalarField`] and [`IntervalField`] returning the normalized heuristic contact
/// pressure / relief-demand index in `[0.0, 1.0]`, and exposes:
/// - `density_field()`: low density over bony prominences (`tibial_crest`, `fibular_head`),
///   high density in load-transfer zones (`patellar_tendon_bar`, `popliteal`),
/// - `weights_field()`: Gyroid over bony prominences, Offset Diamond in load-transfer zones,
///   and Re-Entrant Auxetic over the calf belly volume-swing zone.
#[derive(Debug, Clone)]
pub struct ClinicalHeuristicField {
    landmarks: ClinicalLandmarks,
    config: HeuristicFieldConfig,
    pressure_field: ClampedRbfField,
    density_field: ClinicalDensityField,
    weights_field: ClinicalTopologyWeights,
}

impl ClinicalHeuristicField {
    /// Builds a [`ClinicalHeuristicField`] from validated landmarks and default clinical settings.
    pub fn from_landmarks(landmarks: ClinicalLandmarks) -> OpResult<Self> {
        Self::new(landmarks, HeuristicFieldConfig::default())
    }

    /// Builds a [`ClinicalHeuristicField`] directly from a landmark coordinate map.
    pub fn from_landmark_map(
        map: &BTreeMap<String, Vec3>,
        config: HeuristicFieldConfig,
    ) -> OpResult<Self> {
        let landmarks = ClinicalLandmarks::from_map(map)?;
        Self::new(landmarks, config)
    }

    /// Builds and validates a [`ClinicalHeuristicField`].
    pub fn new(landmarks: ClinicalLandmarks, config: HeuristicFieldConfig) -> OpResult<Self> {
        landmarks.validate()?;
        config.validate()?;

        let k = config.kernel;
        let r_bone = config.bony_radius_mm;
        let r_load = config.load_transfer_radius_mm;
        let r_calf = config.calf_radius_mm;

        // Extend tibial crest along its axial ridge so the entire anterior crest gets Gyroid relief.
        let crest_prox = Point3::new(
            landmarks.tibial_crest.x,
            landmarks.tibial_crest.y,
            landmarks.tibial_crest.z + 28.0,
        );
        let crest_dist = Point3::new(
            landmarks.tibial_crest.x,
            landmarks.tibial_crest.y * 0.85,
            landmarks.tibial_crest.z - 32.0,
        );

        // 1. Heuristic pressure / sensitivity index in [0.0, 1.0].
        let mut pressure_terms = vec![
            LandmarkRbfTerm::new(landmarks.tibial_crest, r_bone, 0.72)?,
            LandmarkRbfTerm::new(crest_prox, r_bone * 0.85, 0.45)?,
            LandmarkRbfTerm::new(crest_dist, r_bone * 0.85, 0.45)?,
            LandmarkRbfTerm::new(landmarks.fibular_head, r_bone, 0.68)?,
            LandmarkRbfTerm::new(landmarks.patellar_tendon_bar, r_load, 0.58)?,
            LandmarkRbfTerm::new(landmarks.calf_belly, r_calf, 0.12)?,
        ];
        if let Some(pop) = landmarks.popliteal {
            pressure_terms.push(LandmarkRbfTerm::new(pop, r_load, 0.35)?);
        }
        if let Some(pat) = landmarks.patella {
            pressure_terms.push(LandmarkRbfTerm::new(pat, r_bone, 0.50)?);
        }
        if let Some(dist) = landmarks.distal_end {
            pressure_terms.push(LandmarkRbfTerm::new(dist, r_bone * 0.9, 0.42)?);
        }
        let pressure_field = ClampedRbfField::new(
            LandmarkRbfField::new(0.15, k, pressure_terms)?,
            0.0,
            1.0,
        )?;

        // 2. Target relative density field clamped inside [min_relative_density, max_relative_density].
        let relief_drop = (config.base_relative_density - config.min_relative_density)
            * (0.45 + 0.55 * config.bony_relief_softness);
        let load_boost = (config.max_relative_density - config.base_relative_density) * 0.95;
        let calf_drop = (config.base_relative_density - config.min_relative_density)
            * 0.25
            * config.volume_swing_accommodation;

        let mut density_terms = vec![
            LandmarkRbfTerm::new(landmarks.tibial_crest, r_bone, -relief_drop)?,
            LandmarkRbfTerm::new(crest_prox, r_bone * 0.85, -0.6 * relief_drop)?,
            LandmarkRbfTerm::new(crest_dist, r_bone * 0.85, -0.6 * relief_drop)?,
            LandmarkRbfTerm::new(landmarks.fibular_head, r_bone, -relief_drop)?,
            LandmarkRbfTerm::new(landmarks.patellar_tendon_bar, r_load, load_boost)?,
            LandmarkRbfTerm::new(landmarks.calf_belly, r_calf, -calf_drop)?,
        ];
        if let Some(pop) = landmarks.popliteal {
            density_terms.push(LandmarkRbfTerm::new(pop, r_load, 0.65 * load_boost)?);
        }
        if let Some(pat) = landmarks.patella {
            density_terms.push(LandmarkRbfTerm::new(pat, r_bone, -0.8 * relief_drop)?);
        }
        let density_field = ClampedRbfField::new(
            LandmarkRbfField::new(config.base_relative_density, k, density_terms)?,
            config.min_relative_density,
            config.max_relative_density,
        )?;

        // 3. Topology score fields: Gyroid (bony relief), OffsetDiamond (load transfer), Auxetic (calf volume swing).
        let gyroid_gain = 0.6 + 1.6 * config.bony_relief_softness;
        let mut gyroid_terms = vec![
            LandmarkRbfTerm::new(landmarks.tibial_crest, r_bone, gyroid_gain)?,
            LandmarkRbfTerm::new(crest_prox, r_bone * 0.9, 0.7 * gyroid_gain)?,
            LandmarkRbfTerm::new(crest_dist, r_bone * 0.9, 0.7 * gyroid_gain)?,
            LandmarkRbfTerm::new(landmarks.fibular_head, r_bone, gyroid_gain)?,
        ];
        if let Some(pat) = landmarks.patella {
            gyroid_terms.push(LandmarkRbfTerm::new(pat, r_bone, 0.85 * gyroid_gain)?);
        }
        if let Some(dist) = landmarks.distal_end {
            gyroid_terms.push(LandmarkRbfTerm::new(dist, r_bone * 0.9, 0.6 * gyroid_gain)?);
        }
        let gyroid_scores = LandmarkRbfField::new(0.20, k, gyroid_terms)?;

        let mut diamond_terms = vec![LandmarkRbfTerm::new(
            landmarks.patellar_tendon_bar,
            r_load,
            1.8,
        )?];
        if let Some(pop) = landmarks.popliteal {
            diamond_terms.push(LandmarkRbfTerm::new(pop, r_load, 1.15)?);
        }
        let diamond_scores = LandmarkRbfField::new(0.24, k, diamond_terms)?;

        let aux_gain = 0.5 + 1.8 * config.volume_swing_accommodation;
        let calf_med = Point3::new(
            landmarks.calf_belly.x - 22.0,
            landmarks.calf_belly.y,
            landmarks.calf_belly.z,
        );
        let calf_lat = Point3::new(
            landmarks.calf_belly.x + 22.0,
            landmarks.calf_belly.y,
            landmarks.calf_belly.z,
        );
        let auxetic_scores = LandmarkRbfField::new(
            0.16,
            k,
            vec![
                LandmarkRbfTerm::new(landmarks.calf_belly, r_calf, aux_gain)?,
                LandmarkRbfTerm::new(calf_med, r_calf * 0.85, 0.75 * aux_gain)?,
                LandmarkRbfTerm::new(calf_lat, r_calf * 0.85, 0.75 * aux_gain)?,
            ],
        )?;

        let weights_field =
            NormalizedWeightField::new(gyroid_scores, diamond_scores, auxetic_scores, 0.02)?;

        Ok(Self {
            landmarks,
            config,
            pressure_field,
            density_field,
            weights_field,
        })
    }

    pub const fn landmarks(&self) -> &ClinicalLandmarks {
        &self.landmarks
    }

    pub const fn config(&self) -> &HeuristicFieldConfig {
        &self.config
    }

    pub fn pressure_field(&self) -> &ClampedRbfField {
        &self.pressure_field
    }

    pub fn density_field(&self) -> &ClinicalDensityField {
        &self.density_field
    }

    pub fn weights_field(&self) -> &ClinicalTopologyWeights {
        &self.weights_field
    }

    /// Evaluates normalized heuristic contact/relief pressure index in `[0.0, 1.0]` at `p` (`mm`).
    #[inline]
    pub fn eval_pressure(&self, p: Point3<f64>) -> f64 {
        self.pressure_field.eval(p)
    }

    /// Evaluates target lattice relative density in `[0.15, 0.60]` at `p` (`mm`).
    #[inline]
    pub fn eval_density(&self, p: Point3<f64>) -> f64 {
        self.density_field.eval(p)
    }

    /// Evaluates normalized `[w_gyroid, w_diamond, w_auxetic]` weights summing to `1.0` at `p`.
    #[inline]
    pub fn eval_weights(&self, p: Point3<f64>) -> [f64; 3] {
        self.weights_field.eval_weights(p)
    }

    /// Returns the dominant [`TopologyKind`] at point `p` (`mm`).
    pub fn dominant_topology(&self, p: Point3<f64>) -> TopologyKind {
        let w = self.eval_weights(p);
        if w[0] >= w[1] && w[0] >= w[2] {
            TopologyKind::Gyroid
        } else if w[1] >= w[2] {
            TopologyKind::OffsetDiamond
        } else {
            TopologyKind::ReEntrantAuxetic
        }
    }

    /// Constructs a ready-to-mesh [`BlendedLatticeField`] driven by this clinical heuristic field.
    pub fn build_blended_lattice(
        &self,
    ) -> OpResult<BlendedLatticeField<ClinicalTopologyWeights, ClinicalDensityField>> {
        let mut spec = self.config.blend_spec;
        spec.min_relative_density = self.config.min_relative_density;
        spec.max_relative_density = self.config.max_relative_density;
        BlendedLatticeField::new(spec, self.weights_field.clone(), self.density_field.clone())
    }
}

impl ScalarField for ClinicalHeuristicField {
    #[inline]
    fn eval(&self, p: Point3<f64>) -> f64 {
        self.pressure_field.eval(p)
    }
}

impl IntervalField for ClinicalHeuristicField {
    #[inline]
    fn eval_interval(&self, min: Point3<f64>, max: Point3<f64>) -> (f64, f64) {
        self.pressure_field.eval_interval(min, max)
    }
}

#[cfg(test)]
mod tests {
    use op_rectify::generate_transtibial_limb;

    use super::*;

    #[test]
    fn heuristic_field_validation_and_slider_sensitivity() {
        let tt = generate_transtibial_limb(175.0, 52.0, 34.0, 35.0, false, true, 24, 32, 11)
            .expect("TT limb");
        let mut bad_map = tt.landmark_coords.clone();
        bad_map.remove("tibial_crest");
        assert!(matches!(
            ClinicalLandmarks::from_map(&bad_map),
            Err(OpError::InvalidParameter { .. })
        ));

        let mut nan_map = tt.landmark_coords.clone();
        nan_map.insert("fibular_head".to_string(), Vec3::new(f64::NAN, 0.0, 0.0));
        assert!(matches!(
            ClinicalLandmarks::from_map(&nan_map),
            Err(OpError::InvalidParameter { .. })
        ));

        let mut bad_cfg = HeuristicFieldConfig::default();
        bad_cfg.bony_relief_softness = 1.5;
        assert!(matches!(
            ClinicalHeuristicField::from_landmark_map(&tt.landmark_coords, bad_cfg),
            Err(OpError::InvalidParameter { .. })
        ));

        // Higher bony_relief_softness produces lower density and higher Gyroid weight at tibial crest.
        let mut soft_low = HeuristicFieldConfig::default();
        soft_low.bony_relief_softness = 0.1;
        let mut soft_high = HeuristicFieldConfig::default();
        soft_high.bony_relief_softness = 0.95;

        let f_low = ClinicalHeuristicField::from_landmark_map(&tt.landmark_coords, soft_low).unwrap();
        let f_high =
            ClinicalHeuristicField::from_landmark_map(&tt.landmark_coords, soft_high).unwrap();
        let crest = f_low.landmarks().tibial_crest;
        assert!(f_high.eval_density(crest) < f_low.eval_density(crest));
        assert!(f_high.eval_weights(crest)[0] > f_low.eval_weights(crest)[0]);

        // Higher volume_swing_accommodation produces higher Auxetic weight at calf belly.
        let mut swing_cfg = HeuristicFieldConfig::default();
        swing_cfg.volume_swing_accommodation = 0.95;
        swing_cfg.kernel = RbfKernel::Gaussian;
        let f_swing =
            ClinicalHeuristicField::from_landmark_map(&tt.landmark_coords, swing_cfg).unwrap();
        let calf = f_swing.landmarks().calf_belly;
        assert_eq!(f_swing.dominant_topology(calf), TopologyKind::ReEntrantAuxetic);
        assert!(f_swing.eval_weights(calf)[2] > 0.5);
    }
}
