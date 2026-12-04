//! Isotropic linear-elastic constitutive matrices and stabilized element kinematics
//! (F-bar / nodal-averaged B-bar P1 tetrahedra and Q1 SRI / B-bar hexahedra).

use nalgebra::{Matrix3, Point3, SMatrix, SVector, Vector3};
use op_core::{OpError, OpResult};
use serde::{Deserialize, Serialize};

use crate::mesh::{hex8_gauss_points, hex8_jacobian_at, tet4_det_jacobian};

/// Voigt volumetric projector `m = [1, 1, 1, 0, 0, 0]^T`.
const VOIGT_M: [f64; 6] = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];

/// Isotropic linear-elastic material model (`E` in `MPa`, dimensionless `nu`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IsotropicMaterial {
    /// Young's modulus in Megapascals (`MPa` = `N/mm^2`).
    pub youngs_modulus_mpa: f64,
    /// Poisson's ratio `nu` in `(-1.0, 0.5)`.
    pub poissons_ratio: f64,
}

impl IsotropicMaterial {
    /// Creates and validates an isotropic elastic material.
    pub fn new(youngs_modulus_mpa: f64, poissons_ratio: f64) -> OpResult<Self> {
        if !youngs_modulus_mpa.is_finite() || youngs_modulus_mpa <= 0.0 {
            return Err(OpError::invalid_parameter(
                "youngs_modulus_mpa",
                "Young's modulus in MPa must be finite and > 0",
            ));
        }
        if !poissons_ratio.is_finite() || poissons_ratio <= -1.0 || poissons_ratio >= 0.5 {
            return Err(OpError::invalid_parameter(
                "poissons_ratio",
                "Poisson's ratio must be finite and strictly in (-1.0, 0.5)",
            ));
        }
        Ok(Self {
            youngs_modulus_mpa,
            poissons_ratio,
        })
    }

    /// Shear modulus `mu = E / (2 * (1 + nu))` in `MPa`.
    #[inline]
    pub fn lame_mu(&self) -> f64 {
        self.youngs_modulus_mpa / (2.0 * (1.0 + self.poissons_ratio))
    }

    /// First Lamé parameter `lambda = E * nu / ((1 + nu) * (1 - 2 * nu))` in `MPa`.
    #[inline]
    pub fn lame_lambda(&self) -> f64 {
        let e = self.youngs_modulus_mpa;
        let nu = self.poissons_ratio;
        e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    }

    /// Bulk modulus `kappa = E / (3 * (1 - 2 * nu))` in `MPa`.
    #[inline]
    pub fn bulk_modulus(&self) -> f64 {
        self.youngs_modulus_mpa / (3.0 * (1.0 - 2.0 * self.poissons_ratio))
    }

    /// Deviatoric 6x6 Voigt constitutive matrix `D_dev = 2*mu * (I_sym - 1/3 m m^T)`.
    pub fn deviatoric_matrix(&self) -> SMatrix<f64, 6, 6> {
        let mu = self.lame_mu();
        let two_mu = 2.0 * mu;
        let minus_two_thirds_mu = -(2.0 / 3.0) * mu;
        let mut d = SMatrix::<f64, 6, 6>::zeros();
        for i in 0..3 {
            for j in 0..3 {
                d[(i, j)] = minus_two_thirds_mu;
            }
            d[(i, i)] += two_mu;
        }
        d[(3, 3)] = mu;
        d[(4, 4)] = mu;
        d[(5, 5)] = mu;
        d
    }

    /// Volumetric 6x6 Voigt constitutive matrix `D_vol = kappa * m m^T`.
    pub fn volumetric_matrix(&self) -> SMatrix<f64, 6, 6> {
        let kappa = self.bulk_modulus();
        let mut d = SMatrix::<f64, 6, 6>::zeros();
        for i in 0..3 {
            for j in 0..3 {
                d[(i, j)] = kappa;
            }
        }
        d
    }

    /// Full 6x6 isotropic Voigt constitutive matrix `D = D_dev + D_vol`.
    pub fn constitutive_matrix(&self) -> SMatrix<f64, 6, 6> {
        self.deviatoric_matrix() + self.volumetric_matrix()
    }
}

/// Element volumetric stabilization strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ElementFormulation {
    /// Anti-locking stabilization: nodal-averaged B-bar/F-bar for `Tet4` and Q1 SRI (mean-dilatation B-bar) for `Hex8`.
    #[default]
    FBarSri,
    /// Standard unstabilized full integration (for locking comparison tests only).
    StandardFullIntegration,
}

/// Computes volume `V_e` and constant shape gradients `[grad N_0..N_3]` for a `Tet4` element.
pub fn tet4_volume_and_grads(
    coords: &[Point3<f64>; 4],
    element_id: usize,
) -> OpResult<(f64, [Vector3<f64>; 4])> {
    let det_j = tet4_det_jacobian(coords, element_id)?;
    let volume = det_j / 6.0;

    let jac = Matrix3::from_columns(&[
        coords[1] - coords[0],
        coords[2] - coords[0],
        coords[3] - coords[0],
    ]);
    let inv_t = jac.transpose().try_inverse().ok_or(OpError::InvertedElement {
        element_id,
        jacobian: det_j,
    })?;

    let g1 = inv_t.column(0).into_owned();
    let g2 = inv_t.column(1).into_owned();
    let g3 = inv_t.column(2).into_owned();
    let g0 = -(g1 + g2 + g3);

    Ok((volume, [g0, g1, g2, g3]))
}

/// Builds the 6x12 Voigt strain-displacement matrix `B` for a `Tet4` element.
///
/// Voigt order: `[eps_xx, eps_yy, eps_zz, gamma_xy, gamma_yz, gamma_zx]`.
pub fn tet4_b_matrix(grads: &[Vector3<f64>; 4]) -> SMatrix<f64, 6, 12> {
    let mut b = SMatrix::<f64, 6, 12>::zeros();
    for (a, g) in grads.iter().enumerate() {
        let c = 3 * a;
        b[(0, c)] = g.x;
        b[(1, c + 1)] = g.y;
        b[(2, c + 2)] = g.z;

        b[(3, c)] = g.y;
        b[(3, c + 1)] = g.x;

        b[(4, c + 1)] = g.z;
        b[(4, c + 2)] = g.y;

        b[(5, c)] = g.z;
        b[(5, c + 2)] = g.x;
    }
    b
}

/// Computes `Tet4` volume, shape gradients, and deviatoric element stiffness `V_e * B^T D_dev B`.
pub fn tet4_deviatoric_stiffness(
    coords: &[Point3<f64>; 4],
    mat: &IsotropicMaterial,
    element_id: usize,
) -> OpResult<(f64, [Vector3<f64>; 4], SMatrix<f64, 12, 12>)> {
    let (volume, grads) = tet4_volume_and_grads(coords, element_id)?;
    let b = tet4_b_matrix(&grads);
    let d_dev = mat.deviatoric_matrix();
    let k_dev = (b.transpose() * d_dev * b) * volume;
    Ok((volume, grads, k_dev))
}

/// Computes standard (unstabilized) full `Tet4` stiffness `V_e * B^T D B`.
pub fn tet4_full_stiffness(
    coords: &[Point3<f64>; 4],
    mat: &IsotropicMaterial,
    element_id: usize,
) -> OpResult<SMatrix<f64, 12, 12>> {
    let (volume, grads) = tet4_volume_and_grads(coords, element_id)?;
    let b = tet4_b_matrix(&grads);
    let d = mat.constitutive_matrix();
    Ok((b.transpose() * d * b) * volume)
}

/// Builds the 6x24 Voigt strain-displacement matrix `B` for a `Hex8` element from spatial gradients.
pub fn hex8_b_matrix(grads: &[Vector3<f64>; 8]) -> SMatrix<f64, 6, 24> {
    let mut b = SMatrix::<f64, 6, 24>::zeros();
    for (a, g) in grads.iter().enumerate() {
        let c = 3 * a;
        b[(0, c)] = g.x;
        b[(1, c + 1)] = g.y;
        b[(2, c + 2)] = g.z;

        b[(3, c)] = g.y;
        b[(3, c + 1)] = g.x;

        b[(4, c + 1)] = g.z;
        b[(4, c + 2)] = g.y;

        b[(5, c)] = g.z;
        b[(5, c + 2)] = g.x;
    }
    b
}

/// Computes physical reference shape-function gradients (`dN_a/dX`) and Jacobian determinant for a `Hex8` element.
pub fn hex8_spatial_gradients_at(
    coords: &[Point3<f64>; 8],
    xi: f64,
    eta: f64,
    zeta: f64,
    element_id: usize,
) -> OpResult<(f64, [Vector3<f64>; 8])> {
    let (jac, det_j, ref_grads) = hex8_jacobian_at(coords, xi, eta, zeta, element_id)?;
    let inv_t = jac.transpose().try_inverse().ok_or(OpError::InvertedElement {
        element_id,
        jacobian: det_j,
    })?;
    let mut spatial = [Vector3::zeros(); 8];
    for a in 0..8 {
        spatial[a] = inv_t * ref_grads[a];
    }
    Ok((det_j, spatial))
}

/// Computes the 24x24 Q1 SRI (mean-dilatation B-bar) element stiffness matrix for a `Hex8` element.
///
/// Integrates the deviatoric part with 2x2x2 Gauss quadrature and uses the mean volumetric
/// strain-displacement operator `b_bar_vol = (1 / V_e) int B_vol dV` (which coincides with
/// 1-point center SRI on affine/voxel hexes and satisfies the constant-strain patch test on
/// arbitrarily distorted hexahedra).
pub fn hex8_sri_stiffness(
    coords: &[Point3<f64>; 8],
    mat: &IsotropicMaterial,
    element_id: usize,
) -> OpResult<SMatrix<f64, 24, 24>> {
    // Also verify center Jacobian is positive.
    let _ = hex8_jacobian_at(coords, 0.0, 0.0, 0.0, element_id)?;

    let d_dev = mat.deviatoric_matrix();
    let kappa = mat.bulk_modulus();

    let mut k_dev = SMatrix::<f64, 24, 24>::zeros();
    let mut b_vol_accum = SVector::<f64, 24>::zeros();
    let mut volume = 0.0;

    for (xi, eta, zeta) in hex8_gauss_points() {
        let (det_j, grads) = hex8_spatial_gradients_at(coords, xi, eta, zeta, element_id)?;
        let b = hex8_b_matrix(&grads);
        k_dev += (b.transpose() * d_dev * b) * det_j;

        for (a, g) in grads.iter().enumerate() {
            let c = 3 * a;
            b_vol_accum[c] += det_j * g.x;
            b_vol_accum[c + 1] += det_j * g.y;
            b_vol_accum[c + 2] += det_j * g.z;
        }
        volume += det_j;
    }

    if !volume.is_finite() || volume <= 0.0 {
        return Err(OpError::InvertedElement {
            element_id,
            jacobian: volume,
        });
    }

    let b_bar_vol = b_vol_accum / volume;
    let k_vol = (b_bar_vol * b_bar_vol.transpose()) * (kappa * volume);
    Ok(k_dev + k_vol)
}

/// Computes standard full-integration (2x2x2 Gauss on both dev and vol) 24x24 `Hex8` stiffness.
pub fn hex8_full_stiffness(
    coords: &[Point3<f64>; 8],
    mat: &IsotropicMaterial,
    element_id: usize,
) -> OpResult<SMatrix<f64, 24, 24>> {
    let d = mat.constitutive_matrix();
    let mut k = SMatrix::<f64, 24, 24>::zeros();
    for (xi, eta, zeta) in hex8_gauss_points() {
        let (det_j, grads) = hex8_spatial_gradients_at(coords, xi, eta, zeta, element_id)?;
        let b = hex8_b_matrix(&grads);
        k += (b.transpose() * d * b) * det_j;
    }
    Ok(k)
}

/// Evaluates Voigt strain and Cauchy stress (`MPa`) at a `Tet4` element using nodal-averaged dilatation.
pub fn tet4_strain_and_stress(
    coords: &[Point3<f64>; 4],
    u_elem: &SVector<f64, 12>,
    nodal_dilatation: Option<[f64; 4]>,
    mat: &IsotropicMaterial,
    element_id: usize,
) -> OpResult<(SVector<f64, 6>, SVector<f64, 6>)> {
    let (_, grads) = tet4_volume_and_grads(coords, element_id)?;
    let b = tet4_b_matrix(&grads);
    let raw_strain = b * u_elem;
    let stress_dev = mat.deviatoric_matrix() * raw_strain;
    let theta = match nodal_dilatation {
        Some(d) => 0.25 * (d[0] + d[1] + d[2] + d[3]),
        None => raw_strain[0] + raw_strain[1] + raw_strain[2],
    };
    let p = mat.bulk_modulus() * theta;
    let m = SVector::<f64, 6>::from_column_slice(&VOIGT_M);
    let stress = stress_dev + m * p;
    Ok((raw_strain, stress))
}

/// Evaluates Voigt strain and Cauchy stress (`MPa`) at a `Hex8` element center using SRI mean dilatation.
pub fn hex8_strain_and_stress_sri(
    coords: &[Point3<f64>; 8],
    u_elem: &SVector<f64, 24>,
    mat: &IsotropicMaterial,
    element_id: usize,
) -> OpResult<(SVector<f64, 6>, SVector<f64, 6>)> {
    let (_, center_grads) = hex8_spatial_gradients_at(coords, 0.0, 0.0, 0.0, element_id)?;
    let b_center = hex8_b_matrix(&center_grads);
    let center_strain = b_center * u_elem;

    let mut b_vol_accum = SVector::<f64, 24>::zeros();
    let mut volume = 0.0;
    for (xi, eta, zeta) in hex8_gauss_points() {
        let (det_j, grads) = hex8_spatial_gradients_at(coords, xi, eta, zeta, element_id)?;
        for (a, g) in grads.iter().enumerate() {
            let c = 3 * a;
            b_vol_accum[c] += det_j * g.x;
            b_vol_accum[c + 1] += det_j * g.y;
            b_vol_accum[c + 2] += det_j * g.z;
        }
        volume += det_j;
    }
    let b_bar_vol = b_vol_accum / volume;
    let theta_bar = b_bar_vol.dot(u_elem);

    let m = SVector::<f64, 6>::from_column_slice(&VOIGT_M);
    let dev_strain = center_strain - m * ((center_strain[0] + center_strain[1] + center_strain[2]) / 3.0);
    let eff_strain = dev_strain + m * (theta_bar / 3.0);
    let stress = mat.deviatoric_matrix() * center_strain + m * (mat.bulk_modulus() * theta_bar);
    Ok((eff_strain, stress))
}
