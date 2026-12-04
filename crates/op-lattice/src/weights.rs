//! Spatial topology blending weight fields (`Gyroid`, `OffsetDiamond`, `ReEntrantAuxetic`)
//! with conservative AABB interval bounds on the probability simplex.

use std::sync::Arc;

use nalgebra::Point3;
use op_core::{IntervalField, OpError, OpResult};
use serde::{Deserialize, Serialize};

use crate::unit_cells::TopologyKind;

/// Spatial field providing normalized blending weights `[w_gyroid, w_diamond, w_auxetic]`
/// satisfying `w_i in [0, 1]` and `w_0 + w_1 + w_2 == 1.0`, along with conservative interval bounds.
pub trait TopologyWeightField: Send + Sync {
    /// Evaluates `[w_gyroid, w_diamond, w_auxetic]` at point `p` (`mm`).
    fn eval_weights(&self, p: Point3<f64>) -> [f64; 3];

    /// Evaluates conservative per-topology weight bounds `[(lo_0, hi_0), (lo_1, hi_1), (lo_2, hi_2)]`
    /// over the AABB `[min, max]`, each contained in `[0.0, 1.0]`.
    fn eval_weights_interval(&self, min: Point3<f64>, max: Point3<f64>) -> [(f64, f64); 3];
}

impl<T: TopologyWeightField + ?Sized> TopologyWeightField for Arc<T> {
    #[inline]
    fn eval_weights(&self, p: Point3<f64>) -> [f64; 3] {
        (**self).eval_weights(p)
    }

    #[inline]
    fn eval_weights_interval(&self, min: Point3<f64>, max: Point3<f64>) -> [(f64, f64); 3] {
        (**self).eval_weights_interval(min, max)
    }
}

impl<T: TopologyWeightField + ?Sized> TopologyWeightField for Box<T> {
    #[inline]
    fn eval_weights(&self, p: Point3<f64>) -> [f64; 3] {
        (**self).eval_weights(p)
    }

    #[inline]
    fn eval_weights_interval(&self, min: Point3<f64>, max: Point3<f64>) -> [(f64, f64); 3] {
        (**self).eval_weights_interval(min, max)
    }
}

/// Spatially constant normalized topology weights `[w_gyroid, w_diamond, w_auxetic]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConstantWeights {
    weights: [f64; 3],
}

impl ConstantWeights {
    /// Validates and normalizes non-negative weights `[gyroid, diamond, auxetic]`.
    pub fn new(raw: [f64; 3]) -> OpResult<Self> {
        for (i, w) in raw.iter().enumerate() {
            if !w.is_finite() || *w < 0.0 {
                return Err(OpError::invalid_parameter(
                    "weights",
                    format!("topology weight {i} must be finite and >= 0, got {w}"),
                ));
            }
        }
        let sum = raw[0] + raw[1] + raw[2];
        if sum <= 0.0 {
            return Err(OpError::invalid_parameter(
                "weights",
                "sum of topology weights must be > 0",
            ));
        }
        Ok(Self {
            weights: [raw[0] / sum, raw[1] / sum, raw[2] / sum],
        })
    }

    /// Returns pure weights selecting a single topology.
    pub fn pure(topology: TopologyKind) -> Self {
        match topology {
            TopologyKind::Gyroid => Self {
                weights: [1.0, 0.0, 0.0],
            },
            TopologyKind::OffsetDiamond => Self {
                weights: [0.0, 1.0, 0.0],
            },
            TopologyKind::ReEntrantAuxetic => Self {
                weights: [0.0, 0.0, 1.0],
            },
        }
    }

    pub const fn weights(&self) -> [f64; 3] {
        self.weights
    }
}

impl TopologyWeightField for ConstantWeights {
    #[inline]
    fn eval_weights(&self, _p: Point3<f64>) -> [f64; 3] {
        self.weights
    }

    #[inline]
    fn eval_weights_interval(&self, _min: Point3<f64>, _max: Point3<f64>) -> [(f64, f64); 3] {
        [
            (self.weights[0], self.weights[0]),
            (self.weights[1], self.weights[1]),
            (self.weights[2], self.weights[2]),
        ]
    }
}

/// Normalizes three non-negative spatial score [`IntervalField`]s `[g, d, a]` into weights
/// `w_i(x) = u_i(x) / sum_j u_j(x)` (`u_i = max(raw_i, 0) + floor`), preserving exact
/// conservative interval bounds.
#[derive(Debug, Clone)]
pub struct NormalizedWeightField<G, D, A> {
    gyroid: G,
    diamond: D,
    auxetic: A,
    floor: f64,
}

impl<G: IntervalField, D: IntervalField, A: IntervalField> NormalizedWeightField<G, D, A> {
    /// Creates a normalized weight field with non-negative `floor` added to each raw score.
    ///
    /// Using a small positive `floor` (e.g. `1e-4`) guarantees smooth `C^0/C^2` normalization
    /// without division by zero even when all raw scores approach zero.
    pub fn new(gyroid: G, diamond: D, auxetic: A, floor: f64) -> OpResult<Self> {
        if !floor.is_finite() || floor < 0.0 {
            return Err(OpError::invalid_parameter(
                "floor",
                "weight normalization floor must be finite and >= 0",
            ));
        }
        Ok(Self {
            gyroid,
            diamond,
            auxetic,
            floor,
        })
    }

    /// Evaluates normalized weights with explicit finite and positive-sum checks.
    pub fn try_eval_weights(&self, p: Point3<f64>) -> OpResult<[f64; 3]> {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite query point in NormalizedWeightField: {p:?}"
            )));
        }
        let raw = [
            self.gyroid.eval(p),
            self.diamond.eval(p),
            self.auxetic.eval(p),
        ];
        if !raw.iter().all(|v| v.is_finite()) {
            return Err(OpError::SdfError(format!(
                "non-finite raw topology weight at {p:?}: {raw:?}"
            )));
        }
        let u = [
            raw[0].max(0.0) + self.floor,
            raw[1].max(0.0) + self.floor,
            raw[2].max(0.0) + self.floor,
        ];
        let sum = u[0] + u[1] + u[2];
        if sum <= 0.0 {
            return Err(OpError::SdfError(format!(
                "all topology weights collapsed to zero at {p:?}"
            )));
        }
        Ok([u[0] / sum, u[1] / sum, u[2] / sum])
    }
}

impl<G: IntervalField, D: IntervalField, A: IntervalField> TopologyWeightField
    for NormalizedWeightField<G, D, A>
{
    fn eval_weights(&self, p: Point3<f64>) -> [f64; 3] {
        let u0 = self.gyroid.eval(p).max(0.0) + self.floor;
        let u1 = self.diamond.eval(p).max(0.0) + self.floor;
        let u2 = self.auxetic.eval(p).max(0.0) + self.floor;
        let sum = u0 + u1 + u2;
        if !sum.is_finite() || sum <= 0.0 {
            return [f64::NAN, f64::NAN, f64::NAN];
        }
        [u0 / sum, u1 / sum, u2 / sum]
    }

    fn eval_weights_interval(&self, min: Point3<f64>, max: Point3<f64>) -> [(f64, f64); 3] {
        let (g_lo, g_hi) = self.gyroid.eval_interval(min, max);
        let (d_lo, d_hi) = self.diamond.eval_interval(min, max);
        let (a_lo, a_hi) = self.auxetic.eval_interval(min, max);

        let u_lo = [
            g_lo.max(0.0) + self.floor,
            d_lo.max(0.0) + self.floor,
            a_lo.max(0.0) + self.floor,
        ];
        let u_hi = [
            g_hi.max(0.0) + self.floor,
            d_hi.max(0.0) + self.floor,
            a_hi.max(0.0) + self.floor,
        ];
        if !u_lo.iter().chain(&u_hi).all(|v| v.is_finite()) {
            return [(f64::NAN, f64::NAN); 3];
        }

        let mut bounds = [(0.0, 1.0); 3];
        for i in 0..3 {
            let other_lo: f64 = (0..3).filter(|&j| j != i).map(|j| u_lo[j]).sum();
            let other_hi: f64 = (0..3).filter(|&j| j != i).map(|j| u_hi[j]).sum();

            let lo = if u_lo[i] == 0.0 {
                0.0
            } else {
                (u_lo[i] / (u_lo[i] + other_hi)).clamp(0.0, 1.0)
            };
            let hi = if u_hi[i] == 0.0 {
                0.0
            } else if other_lo == 0.0 {
                1.0
            } else {
                (u_hi[i] / (u_hi[i] + other_lo)).clamp(0.0, 1.0)
            };
            bounds[i] = (lo.min(hi), lo.max(hi));
        }
        bounds
    }
}

/// Smooth `C^infty` softmax normalization of three unconstrained score [`IntervalField`]s:
/// `w_i(p) = exp(s_i(p) / tau) / sum_j exp(s_j(p) / tau)`.
#[derive(Debug, Clone)]
pub struct SoftmaxWeightField<G, D, A> {
    gyroid: G,
    diamond: D,
    auxetic: A,
    temperature: f64,
}

impl<G: IntervalField, D: IntervalField, A: IntervalField> SoftmaxWeightField<G, D, A> {
    /// Creates a softmax weight field with `temperature > 0.0`.
    pub fn new(gyroid: G, diamond: D, auxetic: A, temperature: f64) -> OpResult<Self> {
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(OpError::invalid_parameter(
                "temperature",
                "softmax temperature must be finite and > 0",
            ));
        }
        Ok(Self {
            gyroid,
            diamond,
            auxetic,
            temperature,
        })
    }
}

impl<G: IntervalField, D: IntervalField, A: IntervalField> TopologyWeightField
    for SoftmaxWeightField<G, D, A>
{
    fn eval_weights(&self, p: Point3<f64>) -> [f64; 3] {
        let s = [
            self.gyroid.eval(p) / self.temperature,
            self.diamond.eval(p) / self.temperature,
            self.auxetic.eval(p) / self.temperature,
        ];
        if !s.iter().all(|v| v.is_finite()) {
            return [f64::NAN, f64::NAN, f64::NAN];
        }
        let m = s[0].max(s[1]).max(s[2]);
        let e = [(s[0] - m).exp(), (s[1] - m).exp(), (s[2] - m).exp()];
        let sum = e[0] + e[1] + e[2];
        [e[0] / sum, e[1] / sum, e[2] / sum]
    }

    fn eval_weights_interval(&self, min: Point3<f64>, max: Point3<f64>) -> [(f64, f64); 3] {
        let ivs = [
            self.gyroid.eval_interval(min, max),
            self.diamond.eval_interval(min, max),
            self.auxetic.eval_interval(min, max),
        ];
        if !ivs.iter().all(|(lo, hi)| lo.is_finite() && hi.is_finite()) {
            return [(f64::NAN, f64::NAN); 3];
        }
        let inv_t = 1.0 / self.temperature;
        let mut out = [(0.0, 1.0); 3];
        for i in 0..3 {
            let mut denom_hi = 1.0;
            let mut denom_lo = 1.0;
            for (j, &(sj_lo, sj_hi)) in ivs.iter().enumerate() {
                if j == i {
                    continue;
                }
                denom_hi += ((sj_hi - ivs[i].0) * inv_t).exp();
                denom_lo += ((sj_lo - ivs[i].1) * inv_t).exp();
            }
            let lo = (1.0 / denom_hi).clamp(0.0, 1.0);
            let hi = (1.0 / denom_lo).clamp(0.0, 1.0);
            out[i] = (lo.min(hi), lo.max(hi));
        }
        out
    }
}

/// Exact tight linear-programming bounds for `sum_i w_i * f_i` subject to
/// `w_i in [w_lo, w_hi]`, `sum_i w_i = 1`, and `f_i in [f_lo, f_hi]`.
pub(crate) fn simplex_weighted_interval(
    w_ivs: [(f64, f64); 3],
    f_ivs: [(f64, f64); 3],
) -> (f64, f64) {
    let w_lo = [
        w_ivs[0].0.clamp(0.0, 1.0),
        w_ivs[1].0.clamp(0.0, 1.0),
        w_ivs[2].0.clamp(0.0, 1.0),
    ];
    let w_hi = [
        w_ivs[0].1.clamp(w_lo[0], 1.0),
        w_ivs[1].1.clamp(w_lo[1], 1.0),
        w_ivs[2].1.clamp(w_lo[2], 1.0),
    ];
    let sum_lo = w_lo[0] + w_lo[1] + w_lo[2];
    let sum_hi = w_hi[0] + w_hi[1] + w_hi[2];

    // Guard against tiny floating-point overshoot breaking simplex feasibility.
    if sum_lo <= 1.0 + 1e-12 && sum_hi >= 1.0 - 1e-12 {
        let mut order_asc = [0usize, 1, 2];
        order_asc.sort_by(|&a, &b| f_ivs[a].0.total_cmp(&f_ivs[b].0));
        let mut rem = (1.0 - sum_lo).max(0.0);
        let mut lo = 0.0;
        for &idx in &order_asc {
            let add = rem.min((w_hi[idx] - w_lo[idx]).max(0.0));
            lo += (w_lo[idx] + add) * f_ivs[idx].0;
            rem -= add;
        }

        let mut order_desc = [0usize, 1, 2];
        order_desc.sort_by(|&a, &b| f_ivs[b].1.total_cmp(&f_ivs[a].1));
        let mut rem_hi = (1.0 - sum_lo).max(0.0);
        let mut hi = 0.0;
        for &idx in &order_desc {
            let add = rem_hi.min((w_hi[idx] - w_lo[idx]).max(0.0));
            hi += (w_lo[idx] + add) * f_ivs[idx].1;
            rem_hi -= add;
        }
        return (lo.min(hi), lo.max(hi));
    }

    // Conservative product fallback if weight bounds were slightly inconsistent.
    let mut lo = 0.0;
    let mut hi = 0.0;
    for i in 0..3 {
        let min_term = if f_ivs[i].0 >= 0.0 {
            w_lo[i] * f_ivs[i].0
        } else {
            w_hi[i] * f_ivs[i].0
        };
        let max_term = if f_ivs[i].1 >= 0.0 {
            w_hi[i] * f_ivs[i].1
        } else {
            w_lo[i] * f_ivs[i].1
        };
        lo += min_term;
        hi += max_term;
    }
    (lo, hi)
}

#[cfg(test)]
mod tests {
    use op_core::{ConstantField, DeterministicRng, LandmarkRbfField, LandmarkRbfTerm, RbfKernel};

    use super::*;

    #[test]
    fn blend_weight_normalization_and_interval_soundness() {
        let f_g = LandmarkRbfField::new(
            0.2,
            RbfKernel::CompactWendlandC2,
            vec![LandmarkRbfTerm::new(Point3::new(0.0, 40.0, -50.0), 30.0, 1.4).unwrap()],
        )
        .unwrap();
        let f_d = LandmarkRbfField::new(
            0.25,
            RbfKernel::CompactWendlandC2,
            vec![LandmarkRbfTerm::new(Point3::new(0.0, 45.0, 0.0), 28.0, 1.8).unwrap()],
        )
        .unwrap();
        let f_a = LandmarkRbfField::new(
            0.15,
            RbfKernel::CompactWendlandC2,
            vec![LandmarkRbfTerm::new(Point3::new(0.0, -45.0, -60.0), 38.0, 1.6).unwrap()],
        )
        .unwrap();

        let norm = NormalizedWeightField::new(f_g.clone(), f_d.clone(), f_a.clone(), 0.02).unwrap();
        let soft = SoftmaxWeightField::new(f_g, f_d, f_a, 0.5).unwrap();

        let mut rng = DeterministicRng::new(0xb1e4_d001);
        for _ in 0..60 {
            let x0 = rng.range_f64(-60.0, 60.0);
            let y0 = rng.range_f64(-60.0, 60.0);
            let z0 = rng.range_f64(-150.0, 30.0);
            let bmin = Point3::new(x0, y0, z0);
            let bmax = Point3::new(
                x0 + rng.range_f64(1.0, 18.0),
                y0 + rng.range_f64(1.0, 18.0),
                z0 + rng.range_f64(1.0, 18.0),
            );

            for wf in [&norm as &dyn TopologyWeightField, &soft as &dyn TopologyWeightField] {
                let w_ivs = wf.eval_weights_interval(bmin, bmax);
                for (lo, hi) in w_ivs {
                    assert!(lo.is_finite() && hi.is_finite());
                    assert!(lo >= -1e-12 && hi <= 1.0 + 1e-12 && lo <= hi);
                }
                for _ in 0..16 {
                    let p = Point3::new(
                        rng.range_f64(bmin.x, bmax.x),
                        rng.range_f64(bmin.y, bmax.y),
                        rng.range_f64(bmin.z, bmax.z),
                    );
                    let w = wf.eval_weights(p);
                    let sum = w[0] + w[1] + w[2];
                    assert!((sum - 1.0).abs() < 1e-12, "weights did not sum to 1: {w:?}");
                    for i in 0..3 {
                        assert!(w[i] >= 0.0 && w[i] <= 1.0);
                        assert!(
                            w[i] >= w_ivs[i].0 - 1e-12 && w[i] <= w_ivs[i].1 + 1e-12,
                            "weight {i} value {} outside interval {:?}",
                            w[i],
                            w_ivs[i]
                        );
                    }
                }
            }
        }

        // Invalid parameters must return typed OpError.
        assert!(ConstantWeights::new([-0.1, 0.5, 0.6]).is_err());
        assert!(ConstantWeights::new([0.0, 0.0, 0.0]).is_err());
        assert!(NormalizedWeightField::new(
            ConstantField::new(0.0).unwrap(),
            ConstantField::new(0.0).unwrap(),
            ConstantField::new(0.0).unwrap(),
            -0.01
        )
        .is_err());
        assert!(SoftmaxWeightField::new(
            ConstantField::new(0.0).unwrap(),
            ConstantField::new(0.0).unwrap(),
            ConstantField::new(0.0).unwrap(),
            0.0
        )
        .is_err());
    }
}
