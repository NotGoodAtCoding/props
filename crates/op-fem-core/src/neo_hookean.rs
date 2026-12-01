//! Compressible Neo-Hookean hyperelastic constitutive model and total-Lagrangian
//! `F-bar` / `Q1 SRI` finite-element assembly.
//!
//! Strain energy density:
//! ```text
//! Psi(F) = (mu / 2) * (I_1 - 3) - mu * ln(J) + (lambda / 2) * (ln J)^2
//! ```
//! where `I_1 = tr(F^T F)` and `J = det(F) > 0`.
//!
//! Both `Tet4` (nodal-averaged variational F-bar) and `Hex8` (mean-dilatation variational F-bar)
//! share a smooth scalar potential `Pi(u)` whose consistent tangent `K(u) = d^2 Pi / du^2` is
//! symmetric, positive-definite before bifurcation, and exact for constant-strain patch tests
//! even on distorted near-incompressible (`nu = 0.48`) meshes.

use std::collections::BTreeMap;

use faer::sparse::{SparseColMat, SymbolicSparseColMat, Triplet};
use nalgebra::{Matrix3, Point3, SVector, Vector3};
use op_core::{OpError, OpResult};
use serde::{Deserialize, Serialize};

use crate::elements::{
    tet4_volume_and_grads, ElementFormulation, IsotropicMaterial,
};
use crate::mesh::{hex8_gauss_points, hex8_jacobian_at, FemElement, FemMesh};
use crate::solver::map_creation_error;

/// Compressible Neo-Hookean material parameterized by Young's modulus (`MPa`) and Poisson's ratio.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NeoHookeanMaterial {
    /// Young's modulus in Megapascals (`MPa` = `N/mm^2`).
    pub youngs_modulus_mpa: f64,
    /// Poisson's ratio `nu` in `(-1.0, 0.5)`.
    pub poissons_ratio: f64,
}

impl NeoHookeanMaterial {
    /// Creates and validates a compressible Neo-Hookean material.
    pub fn new(youngs_modulus_mpa: f64, poissons_ratio: f64) -> OpResult<Self> {
        let iso = IsotropicMaterial::new(youngs_modulus_mpa, poissons_ratio)?;
        Ok(Self::from(iso))
    }

    /// Constructs a [`NeoHookeanMaterial`] from Lamé parameters `mu > 0` and `lambda` (`MPa`).
    pub fn from_lame(mu_mpa: f64, lambda_mpa: f64) -> OpResult<Self> {
        if !mu_mpa.is_finite() || mu_mpa <= 0.0 {
            return Err(OpError::invalid_parameter(
                "mu_mpa",
                "Lamé shear modulus mu must be finite and > 0",
            ));
        }
        if !lambda_mpa.is_finite() {
            return Err(OpError::invalid_parameter(
                "lambda_mpa",
                "Lamé first parameter lambda must be finite",
            ));
        }
        let denom = 2.0 * (lambda_mpa + mu_mpa);
        if denom <= 0.0 {
            return Err(OpError::invalid_parameter(
                "lambda_mpa",
                "lambda + mu must be > 0 for positive bulk modulus",
            ));
        }
        let nu = lambda_mpa / denom;
        let e = mu_mpa * (3.0 * lambda_mpa + 2.0 * mu_mpa) / (lambda_mpa + mu_mpa);
        Self::new(e, nu)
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

    /// Small-strain bulk modulus `kappa = E / (3 * (1 - 2 * nu))` in `MPa`.
    #[inline]
    pub fn bulk_modulus(&self) -> f64 {
        self.youngs_modulus_mpa / (3.0 * (1.0 - 2.0 * self.poissons_ratio))
    }

    /// Evaluates Neo-Hookean energy density, PK1 stress, and Cauchy stress at deformation gradient `f`.
    ///
    /// Returns [`OpError::InvertedElement`] if `det(F) <= 0` or non-finite.
    pub fn evaluate(&self, f: &Matrix3<f64>, element_id: usize) -> OpResult<NeoHookeanPointState> {
        let j = f.determinant();
        if !j.is_finite() || j <= 0.0 {
            return Err(OpError::InvertedElement {
                element_id,
                jacobian: j,
            });
        }
        let f_inv_t = f.transpose().try_inverse().ok_or(OpError::InvertedElement {
            element_id,
            jacobian: j,
        })?;

        let mu = self.lame_mu();
        let lambda = self.lame_lambda();
        let ln_j = j.ln();
        let i1 = f.norm_squared();
        let energy_density = 0.5 * mu * (i1 - 3.0) - mu * ln_j + 0.5 * lambda * ln_j * ln_j;

        let pk1_stress = f * mu + f_inv_t * (lambda * ln_j - mu);
        let cauchy_stress = (pk1_stress * f.transpose()) / j;

        Ok(NeoHookeanPointState {
            f: *f,
            f_inv_t,
            jacobian: j,
            energy_density,
            pk1_stress,
            cauchy_stress,
        })
    }

    /// Computes the 3x3 consistent tangent integrand block `d(P G_a)/du_b` at `F`
    /// given spatial gradients `g_a = F^{-T} G_a` and `g_b = F^{-T} G_b`.
    #[inline]
    pub fn tangent_block(
        &self,
        j: f64,
        ref_grad_a: &Vector3<f64>,
        ref_grad_b: &Vector3<f64>,
        spatial_grad_a: &Vector3<f64>,
        spatial_grad_b: &Vector3<f64>,
    ) -> Matrix3<f64> {
        let mu = self.lame_mu();
        let lambda = self.lame_lambda();
        let ln_j = j.ln();
        let ref_dot = ref_grad_a.dot(ref_grad_b);
        Matrix3::identity() * (mu * ref_dot)
            + (spatial_grad_b * spatial_grad_a.transpose()) * (mu - lambda * ln_j)
            + (spatial_grad_a * spatial_grad_b.transpose()) * lambda
    }
}

impl From<IsotropicMaterial> for NeoHookeanMaterial {
    #[inline]
    fn from(value: IsotropicMaterial) -> Self {
        Self {
            youngs_modulus_mpa: value.youngs_modulus_mpa,
            poissons_ratio: value.poissons_ratio,
        }
    }
}

/// Pointwise Neo-Hookean constitutive evaluation at a deformation gradient `F`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeoHookeanPointState {
    /// Deformation gradient `F`.
    pub f: Matrix3<f64>,
    /// Inverse-transpose deformation gradient `F^{-T}`.
    pub f_inv_t: Matrix3<f64>,
    /// Determinant `J = det(F) > 0`.
    pub jacobian: f64,
    /// Strain energy density `Psi(F)` (`MPa` = `N*mm/mm^3`).
    pub energy_density: f64,
    /// First Piola-Kirchhoff stress `P(F)` (`MPa`).
    pub pk1_stress: Matrix3<f64>,
    /// Symmetric Cauchy stress `sigma(F)` (`MPa`).
    pub cauchy_stress: Matrix3<f64>,
}

/// Recovered hyperelastic element state (using effective `F_bar` under `FBarSri`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeoHookeanElementState {
    /// Effective deformation gradient (`F_bar` for F-bar/SRI, or `F` for standard integration).
    pub f_bar: Matrix3<f64>,
    /// Effective Jacobian determinant `det(F_bar) > 0`.
    pub jacobian: f64,
    /// First Piola-Kirchhoff stress `P(F_bar)` (`MPa`).
    pub pk1_stress: Matrix3<f64>,
    /// Symmetric Cauchy stress in Voigt order `[sxx, syy, szz, sxy, syz, szx]` (`MPa`).
    pub cauchy_voigt: SVector<f64, 6>,
    /// Strain energy density `Psi(F_bar)` (`MPa`).
    pub energy_density: f64,
}

/// Result of assembling total-Lagrangian Neo-Hookean strain energy, internal force, and tangent.
#[derive(Debug, Clone)]
pub struct NeoHookeanAssembly {
    /// Total elastic strain energy `Pi_int(u)` (`N*mm`).
    pub strain_energy: f64,
    /// Global internal force vector `f_int(u) = dPi_int/du` (`N`).
    pub internal_forces: Vec<f64>,
    /// Global symmetric tangent stiffness `K_T(u) = d^2 Pi_int / du^2` (`N/mm`).
    pub tangent: SparseColMat<usize, f64>,
    /// Minimum element/quadrature Jacobian `det(F) > 0`.
    pub min_jacobian: f64,
}

#[derive(Debug, Clone, Copy)]
struct PointKinematics<const N: usize> {
    weight: f64,
    ref_grads: [Vector3<f64>; N],
    f: Matrix3<f64>,
    j: f64,
    spatial_grads: [Vector3<f64>; N],
    i1: f64,
    i1_iso: f64,
    f_ref_grads: [Vector3<f64>; N],
}

fn eval_point_kinematics<const N: usize>(
    nodes: &[usize; N],
    ref_grads: [Vector3<f64>; N],
    weight: f64,
    displacements: &[f64],
    element_id: usize,
) -> OpResult<PointKinematics<N>> {
    let mut f = Matrix3::identity();
    for (a, &nid) in nodes.iter().enumerate() {
        let base = 3 * nid;
        let u_a = Vector3::new(
            displacements[base],
            displacements[base + 1],
            displacements[base + 2],
        );
        f += u_a * ref_grads[a].transpose();
    }

    let j = f.determinant();
    if !j.is_finite() || j <= 0.0 {
        return Err(OpError::InvertedElement {
            element_id,
            jacobian: j,
        });
    }
    let f_inv_t = f.transpose().try_inverse().ok_or(OpError::InvertedElement {
        element_id,
        jacobian: j,
    })?;

    let mut spatial_grads = [Vector3::zeros(); N];
    let mut f_ref_grads = [Vector3::zeros(); N];
    for a in 0..N {
        spatial_grads[a] = f_inv_t * ref_grads[a];
        f_ref_grads[a] = f * ref_grads[a];
    }

    let i1 = f.norm_squared();
    let i1_iso = j.powf(-2.0 / 3.0) * i1;

    Ok(PointKinematics {
        weight,
        ref_grads,
        f,
        j,
        spatial_grads,
        i1,
        i1_iso,
        f_ref_grads,
    })
}

#[inline]
fn hex8_ref_spatial_gradients(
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

#[inline]
fn add_block_3x3_direct(vals: &mut [f64], base: usize, deg3: usize, block: &Matrix3<f64>) {
    vals[base] += block[(0, 0)];
    vals[base + 1] += block[(1, 0)];
    vals[base + 2] += block[(2, 0)];
    let c1 = base + deg3;
    vals[c1] += block[(0, 1)];
    vals[c1 + 1] += block[(1, 1)];
    vals[c1 + 2] += block[(2, 1)];
    let c2 = c1 + deg3;
    vals[c2] += block[(0, 2)];
    vals[c2 + 1] += block[(1, 2)];
    vals[c2 + 2] += block[(2, 2)];
}

#[inline]
fn push_block_3x3(
    triplets: &mut Vec<Triplet<usize, usize, f64>>,
    node_a: usize,
    node_b: usize,
    block: &Matrix3<f64>,
) {
    let ga = 3 * node_a;
    let gb = 3 * node_b;
    for r in 0..3 {
        for c in 0..3 {
            let v = block[(r, c)];
            if v != 0.0 {
                triplets.push(Triplet::new(ga + r, gb + c, v));
            }
        }
    }
}

#[inline]
fn iso_point_hessian_block<const N: usize>(
    kin: &PointKinematics<N>,
    a: usize,
    b: usize,
    factor: f64,
) -> Matrix3<f64> {
    let i1 = kin.i1;
    let ref_dot = kin.ref_grads[a].dot(&kin.ref_grads[b]);
    (Matrix3::identity() * ref_dot
        - (kin.f_ref_grads[a] * kin.spatial_grads[b].transpose()
            + kin.spatial_grads[a] * kin.f_ref_grads[b].transpose())
            * (2.0 / 3.0)
        + (kin.spatial_grads[a] * kin.spatial_grads[b].transpose()) * ((2.0 / 9.0) * i1)
        + (kin.spatial_grads[b] * kin.spatial_grads[a].transpose()) * (i1 / 3.0))
        * factor
}

#[inline]
fn vol_point_hessian_block<const N: usize>(
    kin: &PointKinematics<N>,
    a: usize,
    b: usize,
    factor: f64,
) -> Matrix3<f64> {
    (kin.spatial_grads[a] * kin.spatial_grads[b].transpose()
        - kin.spatial_grads[b] * kin.spatial_grads[a].transpose())
        * factor
}

#[inline]
fn add_iso_point_hessian<const N: usize>(
    nodes: &[usize; N],
    kin: &PointKinematics<N>,
    scale: f64,
    triplets: &mut Vec<Triplet<usize, usize, f64>>,
) {
    let factor = 2.0 * scale * kin.j.powf(-2.0 / 3.0);
    for (a, &na) in nodes.iter().enumerate() {
        for (b, &nb) in nodes.iter().enumerate() {
            let block = iso_point_hessian_block(kin, a, b, factor);
            push_block_3x3(triplets, na, nb, &block);
        }
    }
}

#[inline]
fn add_vol_point_hessian<const N: usize>(
    nodes: &[usize; N],
    kin: &PointKinematics<N>,
    scale: f64,
    triplets: &mut Vec<Triplet<usize, usize, f64>>,
) {
    let factor = scale * kin.j;
    for (a, &na) in nodes.iter().enumerate() {
        for (b, &nb) in nodes.iter().enumerate() {
            if a == b {
                continue;
            }
            let block = vol_point_hessian_block(kin, a, b, factor);
            push_block_3x3(triplets, na, nb, &block);
        }
    }
}

#[inline]
fn add_iso_point_hessian_direct<const N: usize>(
    nodes: &[usize; N],
    block_base: &[[usize; N]; N],
    node_col_deg3: &[usize],
    kin: &PointKinematics<N>,
    scale: f64,
    vals: &mut [f64],
) {
    let factor = 2.0 * scale * kin.j.powf(-2.0 / 3.0);
    for (a, _) in nodes.iter().enumerate() {
        for (b, &nb) in nodes.iter().enumerate() {
            let block = iso_point_hessian_block(kin, a, b, factor);
            add_block_3x3_direct(vals, block_base[a][b], node_col_deg3[nb], &block);
        }
    }
}

#[inline]
fn add_vol_point_hessian_direct<const N: usize>(
    nodes: &[usize; N],
    block_base: &[[usize; N]; N],
    node_col_deg3: &[usize],
    kin: &PointKinematics<N>,
    scale: f64,
    vals: &mut [f64],
) {
    let factor = scale * kin.j;
    for (a, _) in nodes.iter().enumerate() {
        for (b, &nb) in nodes.iter().enumerate() {
            if a == b {
                continue;
            }
            let block = vol_point_hessian_block(kin, a, b, factor);
            add_block_3x3_direct(vals, block_base[a][b], node_col_deg3[nb], &block);
        }
    }
}

fn validate_materials_and_displacements(
    n_elements: usize,
    n_dofs: usize,
    materials: &[NeoHookeanMaterial],
    displacements: &[f64],
) -> OpResult<()> {
    if materials.len() != n_elements {
        return Err(OpError::invalid_parameter(
            "materials",
            format!("expected {} element materials, got {}", n_elements, materials.len()),
        ));
    }
    if displacements.len() != n_dofs {
        return Err(OpError::invalid_parameter(
            "displacements",
            format!(
                "expected {} displacement DOFs, got {}",
                n_dofs,
                displacements.len()
            ),
        ));
    }
    if let Some((i, _)) = displacements.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(OpError::invalid_parameter(
            "displacements",
            format!("non-finite displacement entry at DOF {i}"),
        ));
    }
    Ok(())
}

fn validate_neo_hookean_inputs(
    mesh: &FemMesh,
    materials: &[NeoHookeanMaterial],
    displacements: &[f64],
) -> OpResult<()> {
    mesh.validate()?;
    validate_materials_and_displacements(
        mesh.num_elements(),
        mesh.num_dofs(),
        materials,
        displacements,
    )
}

/// Evaluates Neo-Hookean elastic energy and internal forces without assembling the tangent matrix.
///
/// Useful for fast backtracking line-search trials. Never clamps `J <= 0`.
pub fn evaluate_neo_hookean_energy_and_forces(
    mesh: &FemMesh,
    material: &NeoHookeanMaterial,
    formulation: ElementFormulation,
    displacements: &[f64],
) -> OpResult<(f64, Vec<f64>, f64)> {
    let materials = vec![*material; mesh.num_elements()];
    evaluate_neo_hookean_energy_and_forces_per_element(mesh, &materials, formulation, displacements)
}

/// Evaluates per-element Neo-Hookean elastic energy and internal forces without tangent assembly.
pub fn evaluate_neo_hookean_energy_and_forces_per_element(
    mesh: &FemMesh,
    materials: &[NeoHookeanMaterial],
    formulation: ElementFormulation,
    displacements: &[f64],
) -> OpResult<(f64, Vec<f64>, f64)> {
    let core = assemble_core(mesh, materials, formulation, displacements, false)?;
    Ok((core.strain_energy, core.internal_forces, core.min_jacobian))
}

/// Assembles Neo-Hookean strain energy, internal force vector, and symmetric tangent stiffness.
pub fn assemble_neo_hookean(
    mesh: &FemMesh,
    material: &NeoHookeanMaterial,
    formulation: ElementFormulation,
    displacements: &[f64],
) -> OpResult<NeoHookeanAssembly> {
    let materials = vec![*material; mesh.num_elements()];
    assemble_neo_hookean_per_element(mesh, &materials, formulation, displacements)
}

/// Assembles per-element Neo-Hookean strain energy, internal force vector, and symmetric tangent stiffness.
pub fn assemble_neo_hookean_per_element(
    mesh: &FemMesh,
    materials: &[NeoHookeanMaterial],
    formulation: ElementFormulation,
    displacements: &[f64],
) -> OpResult<NeoHookeanAssembly> {
    let core = assemble_core(mesh, materials, formulation, displacements, true)?;
    let n_dofs = mesh.num_dofs();
    let triplets = core.triplets.unwrap_or_default();
    let tangent = SparseColMat::<usize, f64>::try_new_from_triplets(n_dofs, n_dofs, &triplets)
        .map_err(|e| map_creation_error("k_tangent", e))?;

    Ok(NeoHookeanAssembly {
        strain_energy: core.strain_energy,
        internal_forces: core.internal_forces,
        tangent,
        min_jacobian: core.min_jacobian,
    })
}

struct CoreAssembly {
    strain_energy: f64,
    internal_forces: Vec<f64>,
    min_jacobian: f64,
    triplets: Option<Vec<Triplet<usize, usize, f64>>>,
}

fn accumulate_standard_point<const N: usize>(
    nodes: &[usize; N],
    mat: &NeoHookeanMaterial,
    kin: &PointKinematics<N>,
    element_id: usize,
    total_energy: &mut f64,
    forces: &mut [f64],
    triplets: Option<&mut Vec<Triplet<usize, usize, f64>>>,
) -> OpResult<()> {
    let st = mat.evaluate(&kin.f, element_id)?;
    *total_energy += kin.weight * st.energy_density;
    for (a, &nid) in nodes.iter().enumerate() {
        let f_a = (st.pk1_stress * kin.ref_grads[a]) * kin.weight;
        let base = 3 * nid;
        forces[base] += f_a.x;
        forces[base + 1] += f_a.y;
        forces[base + 2] += f_a.z;
    }
    if let Some(tris) = triplets {
        for (a, &na) in nodes.iter().enumerate() {
            for (b, &nb) in nodes.iter().enumerate() {
                let block = mat.tangent_block(
                    kin.j,
                    &kin.ref_grads[a],
                    &kin.ref_grads[b],
                    &kin.spatial_grads[a],
                    &kin.spatial_grads[b],
                ) * kin.weight;
                push_block_3x3(tris, na, nb, &block);
            }
        }
    }
    Ok(())
}

struct TetNodeAccumulator {
    first_element_id: Option<usize>,
    vol_ref: f64,
    vol_def: f64,
    mu_vol: f64,
    lambda_vol: f64,
    iso_energy_sum: f64,
    b_weights: BTreeMap<usize, [f64; 3]>,
    s_weights: BTreeMap<usize, [f64; 3]>,
}

impl TetNodeAccumulator {
    fn new() -> Self {
        Self {
            first_element_id: None,
            vol_ref: 0.0,
            vol_def: 0.0,
            mu_vol: 0.0,
            lambda_vol: 0.0,
            iso_energy_sum: 0.0,
            b_weights: BTreeMap::new(),
            s_weights: BTreeMap::new(),
        }
    }
}

#[derive(Clone)]
struct TetCachedElement {
    nodes: [usize; 4],
    kin: PointKinematics<4>,
    mu: f64,
}

fn assemble_core(
    mesh: &FemMesh,
    materials: &[NeoHookeanMaterial],
    formulation: ElementFormulation,
    displacements: &[f64],
    need_tangent: bool,
) -> OpResult<CoreAssembly> {
    validate_neo_hookean_inputs(mesh, materials, displacements)?;

    let n_nodes = mesh.num_nodes();
    let n_dofs = mesh.num_dofs();
    let mut total_energy = 0.0_f64;
    let mut forces = vec![0.0_f64; n_dofs];
    let mut triplets = need_tangent.then(Vec::new);
    let mut min_jacobian = f64::INFINITY;

    let mut tet_nodes: Vec<TetNodeAccumulator> = if matches!(formulation, ElementFormulation::FBarSri)
    {
        (0..n_nodes).map(|_| TetNodeAccumulator::new()).collect()
    } else {
        Vec::new()
    };
    let mut has_tet_fbar = false;
    let mut tet_cached: Vec<TetCachedElement> = Vec::new();

    for (elem_id, elem) in mesh.elements.iter().enumerate() {
        let mat = &materials[elem_id];
        let mu = mat.lame_mu();
        let lambda = mat.lame_lambda();

        match elem {
            FemElement::Tet4(n) => {
                let coords = [
                    mesh.nodes[n[0]],
                    mesh.nodes[n[1]],
                    mesh.nodes[n[2]],
                    mesh.nodes[n[3]],
                ];
                let (vol, grads) = tet4_volume_and_grads(&coords, elem_id)?;
                let kin = eval_point_kinematics(n, grads, vol, displacements, elem_id)?;
                min_jacobian = min_jacobian.min(kin.j);

                match formulation {
                    ElementFormulation::StandardFullIntegration => {
                        accumulate_standard_point(
                            n,
                            mat,
                            &kin,
                            elem_id,
                            &mut total_energy,
                            &mut forces,
                            triplets.as_mut(),
                        )?;
                    }
                    ElementFormulation::FBarSri => {
                        has_tet_fbar = true;
                        let qv = 0.25 * vol;
                        let factor_s = 2.0 * (0.5 * mu * qv) * kin.j.powf(-2.0 / 3.0);
                        let third_i1 = kin.i1 / 3.0;

                        for &owner in n {
                            let acc = &mut tet_nodes[owner];
                            acc.first_element_id.get_or_insert(elem_id);
                            acc.vol_ref += qv;
                            acc.vol_def += qv * kin.j;
                            acc.mu_vol += qv * mu;
                            acc.lambda_vol += qv * lambda;
                            acc.iso_energy_sum += 0.5 * mu * qv * kin.i1_iso;

                            for (b, &node_b) in n.iter().enumerate() {
                                let bw = qv * kin.j * kin.spatial_grads[b];
                                let b_entry = acc.b_weights.entry(node_b).or_insert([0.0; 3]);
                                b_entry[0] += bw.x;
                                b_entry[1] += bw.y;
                                b_entry[2] += bw.z;

                                let sw = (kin.f_ref_grads[b] - kin.spatial_grads[b] * third_i1)
                                    * factor_s;
                                let s_entry = acc.s_weights.entry(node_b).or_insert([0.0; 3]);
                                s_entry[0] += sw.x;
                                s_entry[1] += sw.y;
                                s_entry[2] += sw.z;
                            }
                        }

                        if need_tangent {
                            tet_cached.push(TetCachedElement {
                                nodes: *n,
                                kin,
                                mu,
                            });
                        }
                    }
                }
            }
            FemElement::Hex8(n) => {
                let coords = [
                    mesh.nodes[n[0]],
                    mesh.nodes[n[1]],
                    mesh.nodes[n[2]],
                    mesh.nodes[n[3]],
                    mesh.nodes[n[4]],
                    mesh.nodes[n[5]],
                    mesh.nodes[n[6]],
                    mesh.nodes[n[7]],
                ];
                let gauss = hex8_gauss_points();
                let mut q_kins = Vec::with_capacity(8);
                for &(xi, eta, zeta) in &gauss {
                    let (det_j0, grads) =
                        hex8_ref_spatial_gradients(&coords, xi, eta, zeta, elem_id)?;
                    let kin = eval_point_kinematics(n, grads, det_j0, displacements, elem_id)?;
                    min_jacobian = min_jacobian.min(kin.j);
                    q_kins.push(kin);
                }

                match formulation {
                    ElementFormulation::StandardFullIntegration => {
                        for kin in &q_kins {
                            accumulate_standard_point(
                                n,
                                mat,
                                kin,
                                elem_id,
                                &mut total_energy,
                                &mut forces,
                                triplets.as_mut(),
                            )?;
                        }
                    }
                    ElementFormulation::FBarSri => {
                        let mut vol_ref = 0.0;
                        let mut vol_def = 0.0;
                        let mut s_iso = 0.0;
                        let mut b_vec = SVector::<f64, 24>::zeros();
                        let mut s_vec = SVector::<f64, 24>::zeros();

                        for kin in &q_kins {
                            vol_ref += kin.weight;
                            vol_def += kin.weight * kin.j;
                            s_iso += 0.5 * mu * kin.weight * kin.i1_iso;

                            let factor_s = 2.0 * (0.5 * mu * kin.weight) * kin.j.powf(-2.0 / 3.0);
                            let third_i1 = kin.i1 / 3.0;
                            for a in 0..8 {
                                let c = 3 * a;
                                let bw = kin.spatial_grads[a] * (kin.weight * kin.j);
                                b_vec[c] += bw.x;
                                b_vec[c + 1] += bw.y;
                                b_vec[c + 2] += bw.z;

                                let sw = (kin.f_ref_grads[a] - kin.spatial_grads[a] * third_i1)
                                    * factor_s;
                                s_vec[c] += sw.x;
                                s_vec[c + 1] += sw.y;
                                s_vec[c + 2] += sw.z;
                            }
                        }

                        if !vol_ref.is_finite() || vol_ref <= 0.0 || !vol_def.is_finite() || vol_def <= 0.0 {
                            return Err(OpError::InvertedElement {
                                element_id: elem_id,
                                jacobian: vol_def / vol_ref.max(1e-30),
                            });
                        }

                        let j_bar = vol_def / vol_ref;
                        b_vec /= vol_ref;
                        let ln_j_bar = j_bar.ln();
                        let phi = j_bar.powf(2.0 / 3.0);
                        let phi_p = (2.0 / 3.0) * j_bar.powf(-1.0 / 3.0);
                        let phi_pp = -(2.0 / 9.0) * j_bar.powf(-4.0 / 3.0);

                        let u_val = -1.5 * mu - mu * ln_j_bar + 0.5 * lambda * ln_j_bar * ln_j_bar;
                        let u_p = (-mu + lambda * ln_j_bar) / j_bar;
                        let u_pp = (lambda + mu - lambda * ln_j_bar) / (j_bar * j_bar);

                        total_energy += phi * s_iso + vol_ref * u_val;

                        let b_scale = phi_p * s_iso + vol_ref * u_p;
                        for (a, &nid) in n.iter().enumerate() {
                            let c = 3 * a;
                            let base = 3 * nid;
                            forces[base] += b_scale * b_vec[c] + phi * s_vec[c];
                            forces[base + 1] += b_scale * b_vec[c + 1] + phi * s_vec[c + 1];
                            forces[base + 2] += b_scale * b_vec[c + 2] + phi * s_vec[c + 2];
                        }

                        if let Some(ref mut tris) = triplets {
                            let bb_coeff = phi_pp * s_iso + vol_ref * u_pp;
                            for (a, &na) in n.iter().enumerate() {
                                for (b, &nb) in n.iter().enumerate() {
                                    let ca = 3 * a;
                                    let cb = 3 * b;
                                    let ga = 3 * na;
                                    let gb = 3 * nb;
                                    for r in 0..3 {
                                        for c in 0..3 {
                                            let val = bb_coeff * b_vec[ca + r] * b_vec[cb + c]
                                                + phi_p
                                                    * (b_vec[ca + r] * s_vec[cb + c]
                                                        + s_vec[ca + r] * b_vec[cb + c]);
                                            if val != 0.0 {
                                                tris.push(Triplet::new(ga + r, gb + c, val));
                                            }
                                        }
                                    }
                                }
                            }

                            let j_hess_scale = (phi_p * s_iso) / vol_ref + u_p;
                            for kin in &q_kins {
                                add_iso_point_hessian(n, kin, 0.5 * mu * kin.weight * phi, tris);
                                add_vol_point_hessian(n, kin, j_hess_scale * kin.weight, tris);
                            }
                        }
                    }
                }
            }
        }
    }

    // Nodal-averaged variational F-bar terms for Tet4 elements.
    if has_tet_fbar {
        let mut nodal_phi = vec![1.0_f64; n_nodes];
        let mut nodal_j_hess_weight = vec![0.0_f64; n_nodes];

        for (node_idx, acc) in tet_nodes.iter().enumerate() {
            if acc.vol_ref <= 0.0 {
                continue;
            }
            let j_bar = acc.vol_def / acc.vol_ref;
            if !j_bar.is_finite() || j_bar <= 0.0 {
                return Err(OpError::InvertedElement {
                    element_id: acc.first_element_id.unwrap_or(0),
                    jacobian: j_bar,
                });
            }
            let ln_j_bar = j_bar.ln();
            let phi = j_bar.powf(2.0 / 3.0);
            let phi_p = (2.0 / 3.0) * j_bar.powf(-1.0 / 3.0);
            let phi_pp = -(2.0 / 9.0) * j_bar.powf(-4.0 / 3.0);

            let u_vol_val = -1.5 * acc.mu_vol - acc.mu_vol * ln_j_bar
                + 0.5 * acc.lambda_vol * ln_j_bar * ln_j_bar;
            let u_vol_p = (-acc.mu_vol + acc.lambda_vol * ln_j_bar) / j_bar;
            let u_vol_pp = (acc.lambda_vol + acc.mu_vol - acc.lambda_vol * ln_j_bar) / (j_bar * j_bar);

            total_energy += phi * acc.iso_energy_sum + u_vol_val;
            nodal_phi[node_idx] = phi;

            let inv_v = 1.0 / acc.vol_ref;
            let b_scale = (phi_p * acc.iso_energy_sum + u_vol_p) * inv_v;
            nodal_j_hess_weight[node_idx] = b_scale;

            for (&nid, &[bx, by, bz]) in &acc.b_weights {
                let base = 3 * nid;
                forces[base] += b_scale * bx;
                forces[base + 1] += b_scale * by;
                forces[base + 2] += b_scale * bz;
            }
            for (&nid, &[sx, sy, sz]) in &acc.s_weights {
                let base = 3 * nid;
                forces[base] += phi * sx;
                forces[base + 1] += phi * sy;
                forces[base + 2] += phi * sz;
            }

            if let Some(ref mut tris) = triplets {
                let bb_coeff = (phi_pp * acc.iso_energy_sum + u_vol_pp) * (inv_v * inv_v);
                let bs_coeff = phi_p * inv_v;

                // Both b_weights and s_weights share the exact same star node keys.
                let mut dof_b = Vec::with_capacity(3 * acc.b_weights.len());
                let mut dof_s = Vec::with_capacity(3 * acc.s_weights.len());
                for (&nid, &[bx, by, bz]) in &acc.b_weights {
                    let s = acc.s_weights.get(&nid).copied().unwrap_or([0.0; 3]);
                    dof_b.push((3 * nid, bx));
                    dof_b.push((3 * nid + 1, by));
                    dof_b.push((3 * nid + 2, bz));
                    dof_s.push((3 * nid, s[0]));
                    dof_s.push((3 * nid + 1, s[1]));
                    dof_s.push((3 * nid + 2, s[2]));
                }
                for (i, &(di, bi)) in dof_b.iter().enumerate() {
                    let si = dof_s[i].1;
                    for (j, &(dj, bj)) in dof_b.iter().enumerate() {
                        let sj = dof_s[j].1;
                        let val = bb_coeff * bi * bj + bs_coeff * (bi * sj + si * bj);
                        if val != 0.0 {
                            tris.push(Triplet::new(di, dj, val));
                        }
                    }
                }
            }
        }

        if let Some(ref mut tris) = triplets {
            for elem in &tet_cached {
                let qv = 0.25 * elem.kin.weight;
                let phi_avg = 0.25
                    * (nodal_phi[elem.nodes[0]]
                        + nodal_phi[elem.nodes[1]]
                        + nodal_phi[elem.nodes[2]]
                        + nodal_phi[elem.nodes[3]]);
                let j_hess_avg = qv
                    * (nodal_j_hess_weight[elem.nodes[0]]
                        + nodal_j_hess_weight[elem.nodes[1]]
                        + nodal_j_hess_weight[elem.nodes[2]]
                        + nodal_j_hess_weight[elem.nodes[3]]);

                add_iso_point_hessian(
                    &elem.nodes,
                    &elem.kin,
                    0.5 * elem.mu * elem.kin.weight * phi_avg,
                    tris,
                );
                add_vol_point_hessian(&elem.nodes, &elem.kin, j_hess_avg, tris);
            }
        }
    }

    Ok(CoreAssembly {
        strain_energy: total_energy,
        internal_forces: forces,
        min_jacobian,
        triplets,
    })
}

/// Recovers per-element Neo-Hookean stresses (`PK1` and Cauchy Voigt) for a converged displacement field.
pub fn recover_neo_hookean_element_states(
    mesh: &FemMesh,
    materials: &[NeoHookeanMaterial],
    formulation: ElementFormulation,
    displacements: &[f64],
) -> OpResult<Vec<NeoHookeanElementState>> {
    validate_neo_hookean_inputs(mesh, materials, displacements)?;

    let n_nodes = mesh.num_nodes();
    let mut nodal_vol_ref = vec![0.0_f64; n_nodes];
    let mut nodal_vol_def = vec![0.0_f64; n_nodes];

    if matches!(formulation, ElementFormulation::FBarSri) {
        for (elem_id, elem) in mesh.elements.iter().enumerate() {
            if let FemElement::Tet4(n) = elem {
                let coords = [
                    mesh.nodes[n[0]],
                    mesh.nodes[n[1]],
                    mesh.nodes[n[2]],
                    mesh.nodes[n[3]],
                ];
                let (vol, grads) = tet4_volume_and_grads(&coords, elem_id)?;
                let kin = eval_point_kinematics(n, grads, vol, displacements, elem_id)?;
                let qv = 0.25 * vol;
                for &nid in n {
                    nodal_vol_ref[nid] += qv;
                    nodal_vol_def[nid] += qv * kin.j;
                }
            }
        }
    }

    let mut states = Vec::with_capacity(mesh.num_elements());
    for (elem_id, elem) in mesh.elements.iter().enumerate() {
        let mat = &materials[elem_id];
        match elem {
            FemElement::Tet4(n) => {
                let coords = [
                    mesh.nodes[n[0]],
                    mesh.nodes[n[1]],
                    mesh.nodes[n[2]],
                    mesh.nodes[n[3]],
                ];
                let (vol, grads) = tet4_volume_and_grads(&coords, elem_id)?;
                let kin = eval_point_kinematics(n, grads, vol, displacements, elem_id)?;
                let f_bar = match formulation {
                    ElementFormulation::StandardFullIntegration => kin.f,
                    ElementFormulation::FBarSri => {
                        let j_bar = 0.25
                            * n.iter()
                                .map(|&nid| nodal_vol_def[nid] / nodal_vol_ref[nid])
                                .sum::<f64>();
                        kin.f * (j_bar / kin.j).cbrt()
                    }
                };
                let pt = mat.evaluate(&f_bar, elem_id)?;
                states.push(NeoHookeanElementState {
                    f_bar,
                    jacobian: pt.jacobian,
                    pk1_stress: pt.pk1_stress,
                    cauchy_voigt: cauchy_matrix_to_voigt(&pt.cauchy_stress),
                    energy_density: pt.energy_density,
                });
            }
            FemElement::Hex8(n) => {
                let coords = [
                    mesh.nodes[n[0]],
                    mesh.nodes[n[1]],
                    mesh.nodes[n[2]],
                    mesh.nodes[n[3]],
                    mesh.nodes[n[4]],
                    mesh.nodes[n[5]],
                    mesh.nodes[n[6]],
                    mesh.nodes[n[7]],
                ];
                let (_, center_grads) =
                    hex8_ref_spatial_gradients(&coords, 0.0, 0.0, 0.0, elem_id)?;
                let center_kin =
                    eval_point_kinematics(n, center_grads, 1.0, displacements, elem_id)?;

                let f_bar = match formulation {
                    ElementFormulation::StandardFullIntegration => center_kin.f,
                    ElementFormulation::FBarSri => {
                        let mut vol_ref = 0.0;
                        let mut vol_def = 0.0;
                        for (xi, eta, zeta) in hex8_gauss_points() {
                            let (det_j0, grads) =
                                hex8_ref_spatial_gradients(&coords, xi, eta, zeta, elem_id)?;
                            let kin = eval_point_kinematics(n, grads, det_j0, displacements, elem_id)?;
                            vol_ref += det_j0;
                            vol_def += det_j0 * kin.j;
                        }
                        let j_bar = vol_def / vol_ref;
                        center_kin.f * (j_bar / center_kin.j).cbrt()
                    }
                };
                let pt = mat.evaluate(&f_bar, elem_id)?;
                states.push(NeoHookeanElementState {
                    f_bar,
                    jacobian: pt.jacobian,
                    pk1_stress: pt.pk1_stress,
                    cauchy_voigt: cauchy_matrix_to_voigt(&pt.cauchy_stress),
                    energy_density: pt.energy_density,
                });
            }
        }
    }

    Ok(states)
}

#[inline]
fn cauchy_matrix_to_voigt(sigma: &Matrix3<f64>) -> SVector<f64, 6> {
    SVector::<f64, 6>::from_column_slice(&[
        sigma[(0, 0)],
        sigma[(1, 1)],
        sigma[(2, 2)],
        0.5 * (sigma[(0, 1)] + sigma[(1, 0)]),
        0.5 * (sigma[(1, 2)] + sigma[(2, 1)]),
        0.5 * (sigma[(2, 0)] + sigma[(0, 2)]),
    ])
}

struct PreparedTetElem {
    elem_id: usize,
    nodes: [usize; 4],
    vol: f64,
    grads: [Vector3<f64>; 4],
    block_base: [[usize; 4]; 4],
    star_slots: [[usize; 4]; 4],
}

struct PreparedHexElem {
    elem_id: usize,
    nodes: [usize; 8],
    gauss: [(f64, [Vector3<f64>; 8]); 8],
    block_base: [[usize; 8]; 8],
}

enum PreparedElem {
    Tet4(PreparedTetElem),
    Hex8(PreparedHexElem),
}

#[derive(Clone)]
struct PreparedTetCached {
    nodes: [usize; 4],
    block_base: [[usize; 4]; 4],
    kin: PointKinematics<4>,
    mu: f64,
}

/// Reusable per-solver scratch buffers for [`PreparedNeoHookeanMesh`].
pub struct NeoHookeanScratch {
    tet_vol_ref: Vec<f64>,
    tet_vol_def: Vec<f64>,
    tet_mu_vol: Vec<f64>,
    tet_lambda_vol: Vec<f64>,
    tet_iso_energy_sum: Vec<f64>,
    tet_b_weights: Vec<[f64; 3]>,
    tet_s_weights: Vec<[f64; 3]>,
    tet_nodal_phi: Vec<f64>,
    tet_nodal_j_hess_weight: Vec<f64>,
    tet_cached: Vec<PreparedTetCached>,
}

/// Precomputed reference element kinematics, node stars, and fixed CSC sparsity structure
/// for zero-triplet hyperelastic assembly on a fixed [`FemMesh`].
pub struct PreparedNeoHookeanMesh {
    n_nodes: usize,
    n_dofs: usize,
    n_elements: usize,
    formulation: ElementFormulation,
    has_tet_fbar: bool,
    elems: Vec<PreparedElem>,
    symbolic: SymbolicSparseColMat<usize>,
    node_col_deg3: Vec<usize>,
    diag_block_base: Vec<usize>,
    node_first_elem: Vec<Option<usize>>,
    star_offsets: Vec<usize>,
    star_nodes: Vec<usize>,
    star_pair_offsets: Vec<usize>,
    star_pair_base: Vec<usize>,
}

impl PreparedNeoHookeanMesh {
    /// Validates `mesh` once and precomputes element geometry and the deterministic CSC pattern.
    pub fn new(mesh: &FemMesh, formulation: ElementFormulation) -> OpResult<Self> {
        mesh.validate()?;

        let n_nodes = mesh.num_nodes();
        let n_dofs = mesh.num_dofs();
        let n_elements = mesh.num_elements();

        let mut node_cols: Vec<Vec<usize>> = (0..n_nodes).map(|n| vec![n]).collect();
        let mut node_star_lists: Vec<Vec<usize>> = Vec::new();
        let mut node_first_elem: Vec<Option<usize>> = Vec::new();
        let mut has_tet_fbar = false;

        if matches!(formulation, ElementFormulation::FBarSri)
            && mesh
                .elements
                .iter()
                .any(|e| matches!(e, FemElement::Tet4(_)))
        {
            has_tet_fbar = true;
            node_star_lists = vec![Vec::new(); n_nodes];
            node_first_elem = vec![None; n_nodes];
        }

        for (elem_id, elem) in mesh.elements.iter().enumerate() {
            let nodes = elem.nodes();
            for &nb in nodes {
                node_cols[nb].extend_from_slice(nodes);
            }
            if has_tet_fbar {
                if let FemElement::Tet4(n) = elem {
                    for &owner in n {
                        node_first_elem[owner].get_or_insert(elem_id);
                        node_star_lists[owner].extend_from_slice(n);
                    }
                }
            }
        }

        let mut star_offsets = Vec::new();
        let mut star_nodes = Vec::new();
        if has_tet_fbar {
            star_offsets.reserve(n_nodes + 1);
            star_offsets.push(0);
            for list in &mut node_star_lists {
                list.sort_unstable();
                list.dedup();
                for &nj in list.iter() {
                    node_cols[nj].extend_from_slice(list);
                }
                star_nodes.extend_from_slice(list);
                star_offsets.push(star_nodes.len());
            }
        }

        for list in &mut node_cols {
            list.sort_unstable();
            list.dedup();
        }

        let mut node_col_deg3 = Vec::with_capacity(n_nodes);
        let mut total_nnz = 0usize;
        for list in &node_cols {
            let deg3 = 3 * list.len();
            node_col_deg3.push(deg3);
            total_nnz += 3 * deg3;
        }

        let mut col_ptr = Vec::with_capacity(n_dofs + 1);
        let mut row_idx = Vec::with_capacity(total_nnz);
        col_ptr.push(0);
        for list in &node_cols {
            for _comp in 0..3 {
                for &r in list {
                    let gr = 3 * r;
                    row_idx.push(gr);
                    row_idx.push(gr + 1);
                    row_idx.push(gr + 2);
                }
                col_ptr.push(row_idx.len());
            }
        }

        let block_base_of = |row_node: usize, col_node: usize| -> usize {
            let pos = node_cols[col_node]
                .binary_search(&row_node)
                .expect("sparsity pattern includes node pair");
            col_ptr[3 * col_node] + 3 * pos
        };

        let diag_block_base: Vec<usize> = (0..n_nodes).map(|n| block_base_of(n, n)).collect();

        let mut star_pair_offsets = Vec::new();
        let mut star_pair_base = Vec::new();
        if has_tet_fbar {
            star_pair_offsets.reserve(n_nodes + 1);
            star_pair_offsets.push(0);
            for owner in 0..n_nodes {
                let s0 = star_offsets[owner];
                let s1 = star_offsets[owner + 1];
                let star = &star_nodes[s0..s1];
                for &nj in star {
                    for &ni in star {
                        star_pair_base.push(block_base_of(ni, nj));
                    }
                }
                star_pair_offsets.push(star_pair_base.len());
            }
        }

        let mut elems = Vec::with_capacity(n_elements);
        let gauss_pts = hex8_gauss_points();
        for (elem_id, elem) in mesh.elements.iter().enumerate() {
            match elem {
                FemElement::Tet4(n) => {
                    let coords = [
                        mesh.nodes[n[0]],
                        mesh.nodes[n[1]],
                        mesh.nodes[n[2]],
                        mesh.nodes[n[3]],
                    ];
                    let (vol, grads) = tet4_volume_and_grads(&coords, elem_id)?;
                    let mut block_base = [[0usize; 4]; 4];
                    for a in 0..4 {
                        for b in 0..4 {
                            block_base[a][b] = block_base_of(n[a], n[b]);
                        }
                    }
                    let mut star_slots = [[0usize; 4]; 4];
                    if has_tet_fbar {
                        for (ol, &owner) in n.iter().enumerate() {
                            let s0 = star_offsets[owner];
                            let s1 = star_offsets[owner + 1];
                            let star = &star_nodes[s0..s1];
                            for (bl, &nb) in n.iter().enumerate() {
                                star_slots[ol][bl] = star
                                    .binary_search(&nb)
                                    .expect("element node present in owner star");
                            }
                        }
                    }
                    elems.push(PreparedElem::Tet4(PreparedTetElem {
                        elem_id,
                        nodes: *n,
                        vol,
                        grads,
                        block_base,
                        star_slots,
                    }));
                }
                FemElement::Hex8(n) => {
                    let coords = [
                        mesh.nodes[n[0]],
                        mesh.nodes[n[1]],
                        mesh.nodes[n[2]],
                        mesh.nodes[n[3]],
                        mesh.nodes[n[4]],
                        mesh.nodes[n[5]],
                        mesh.nodes[n[6]],
                        mesh.nodes[n[7]],
                    ];
                    let mut gauss = [(0.0, [Vector3::zeros(); 8]); 8];
                    for (gp_idx, &(xi, eta, zeta)) in gauss_pts.iter().enumerate() {
                        gauss[gp_idx] =
                            hex8_ref_spatial_gradients(&coords, xi, eta, zeta, elem_id)?;
                    }
                    let mut block_base = [[0usize; 8]; 8];
                    for a in 0..8 {
                        for b in 0..8 {
                            block_base[a][b] = block_base_of(n[a], n[b]);
                        }
                    }
                    elems.push(PreparedElem::Hex8(PreparedHexElem {
                        elem_id,
                        nodes: *n,
                        gauss,
                        block_base,
                    }));
                }
            }
        }

        let symbolic =
            SymbolicSparseColMat::<usize>::new_checked(n_dofs, n_dofs, col_ptr, None, row_idx);

        Ok(Self {
            n_nodes,
            n_dofs,
            n_elements,
            formulation,
            has_tet_fbar,
            elems,
            symbolic,
            node_col_deg3,
            diag_block_base,
            node_first_elem,
            star_offsets,
            star_nodes,
            star_pair_offsets,
            star_pair_base,
        })
    }

    /// Allocates reusable zeroed scratch buffers sized for this prepared mesh.
    pub fn new_scratch(&self) -> NeoHookeanScratch {
        if self.has_tet_fbar {
            NeoHookeanScratch {
                tet_vol_ref: vec![0.0; self.n_nodes],
                tet_vol_def: vec![0.0; self.n_nodes],
                tet_mu_vol: vec![0.0; self.n_nodes],
                tet_lambda_vol: vec![0.0; self.n_nodes],
                tet_iso_energy_sum: vec![0.0; self.n_nodes],
                tet_b_weights: vec![[0.0; 3]; self.star_nodes.len()],
                tet_s_weights: vec![[0.0; 3]; self.star_nodes.len()],
                tet_nodal_phi: vec![1.0; self.n_nodes],
                tet_nodal_j_hess_weight: vec![0.0; self.n_nodes],
                tet_cached: Vec::with_capacity(self.n_elements),
            }
        } else {
            NeoHookeanScratch {
                tet_vol_ref: Vec::new(),
                tet_vol_def: Vec::new(),
                tet_mu_vol: Vec::new(),
                tet_lambda_vol: Vec::new(),
                tet_iso_energy_sum: Vec::new(),
                tet_b_weights: Vec::new(),
                tet_s_weights: Vec::new(),
                tet_nodal_phi: Vec::new(),
                tet_nodal_j_hess_weight: Vec::new(),
                tet_cached: Vec::new(),
            }
        }
    }

    /// Returns the fixed DOF-level CSC symbolic pattern.
    #[inline]
    pub fn symbolic(&self) -> &SymbolicSparseColMat<usize> {
        &self.symbolic
    }

    /// Number of stored scalar nonzeros in the CSC tangent value array.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.symbolic.row_idx().len()
    }

    /// Number of mesh nodes.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.n_nodes
    }

    /// Number of displacement DOFs (`3 * num_nodes`).
    #[inline]
    pub fn num_dofs(&self) -> usize {
        self.n_dofs
    }

    /// Number of finite elements.
    #[inline]
    pub fn num_elements(&self) -> usize {
        self.n_elements
    }

    /// Adds a 3x3 diagonal stiffness contribution for `node` directly into the CSC value buffer.
    #[inline]
    pub fn add_diag_block_3x3(&self, vals: &mut [f64], node: usize, block: &Matrix3<f64>) {
        add_block_3x3_direct(
            vals,
            self.diag_block_base[node],
            self.node_col_deg3[node],
            block,
        );
    }

    /// Wraps a populated CSC value buffer into a zero-copy [`SparseColMat`].
    #[inline]
    pub fn build_tangent_mat(&self, vals: Vec<f64>) -> SparseColMat<usize, f64> {
        SparseColMat::new(self.symbolic.clone(), vals)
    }

    /// Evaluates elastic energy, internal forces, and minimum Jacobian without tangent assembly.
    pub fn evaluate_energy_and_forces(
        &self,
        materials: &[NeoHookeanMaterial],
        displacements: &[f64],
        scratch: &mut NeoHookeanScratch,
    ) -> OpResult<(f64, Vec<f64>, f64)> {
        let (energy, forces, min_j, _) =
            self.assemble_core(materials, displacements, scratch, false)?;
        Ok((energy, forces, min_j))
    }

    /// Evaluates elastic energy, internal forces, minimum Jacobian, and flat CSC tangent values.
    pub fn assemble_values(
        &self,
        materials: &[NeoHookeanMaterial],
        displacements: &[f64],
        scratch: &mut NeoHookeanScratch,
    ) -> OpResult<(f64, Vec<f64>, f64, Vec<f64>)> {
        let (energy, forces, min_j, vals) =
            self.assemble_core(materials, displacements, scratch, true)?;
        Ok((energy, forces, min_j, vals.expect("tangent values built")))
    }

    fn assemble_core(
        &self,
        materials: &[NeoHookeanMaterial],
        displacements: &[f64],
        scratch: &mut NeoHookeanScratch,
        need_tangent: bool,
    ) -> OpResult<(f64, Vec<f64>, f64, Option<Vec<f64>>)> {
        validate_materials_and_displacements(
            self.n_elements,
            self.n_dofs,
            materials,
            displacements,
        )?;

        let mut total_energy = 0.0_f64;
        let mut forces = vec![0.0_f64; self.n_dofs];
        let mut vals = need_tangent.then(|| vec![0.0_f64; self.nnz()]);
        let mut min_jacobian = f64::INFINITY;

        if self.has_tet_fbar {
            scratch.tet_vol_ref.fill(0.0);
            scratch.tet_vol_def.fill(0.0);
            scratch.tet_mu_vol.fill(0.0);
            scratch.tet_lambda_vol.fill(0.0);
            scratch.tet_iso_energy_sum.fill(0.0);
            scratch.tet_b_weights.fill([0.0; 3]);
            scratch.tet_s_weights.fill([0.0; 3]);
            scratch.tet_nodal_phi.fill(1.0);
            scratch.tet_nodal_j_hess_weight.fill(0.0);
            scratch.tet_cached.clear();
        }

        for (elem_idx, elem) in self.elems.iter().enumerate() {
            let mat = &materials[elem_idx];
            let mu = mat.lame_mu();
            let lambda = mat.lame_lambda();

            match elem {
                PreparedElem::Tet4(t) => {
                    let kin = eval_point_kinematics(
                        &t.nodes,
                        t.grads,
                        t.vol,
                        displacements,
                        t.elem_id,
                    )?;
                    min_jacobian = min_jacobian.min(kin.j);

                    match self.formulation {
                        ElementFormulation::StandardFullIntegration => {
                            let st = mat.evaluate(&kin.f, t.elem_id)?;
                            total_energy += kin.weight * st.energy_density;
                            for (a, &nid) in t.nodes.iter().enumerate() {
                                let f_a = (st.pk1_stress * kin.ref_grads[a]) * kin.weight;
                                let base = 3 * nid;
                                forces[base] += f_a.x;
                                forces[base + 1] += f_a.y;
                                forces[base + 2] += f_a.z;
                            }
                            if let Some(ref mut v) = vals {
                                for a in 0..4 {
                                    for (b, &nb) in t.nodes.iter().enumerate() {
                                        let block = mat.tangent_block(
                                            kin.j,
                                            &kin.ref_grads[a],
                                            &kin.ref_grads[b],
                                            &kin.spatial_grads[a],
                                            &kin.spatial_grads[b],
                                        ) * kin.weight;
                                        add_block_3x3_direct(
                                            v,
                                            t.block_base[a][b],
                                            self.node_col_deg3[nb],
                                            &block,
                                        );
                                    }
                                }
                            }
                        }
                        ElementFormulation::FBarSri => {
                            let qv = 0.25 * t.vol;
                            let factor_s = 2.0 * (0.5 * mu * qv) * kin.j.powf(-2.0 / 3.0);
                            let third_i1 = kin.i1 / 3.0;

                            for (ol, &owner) in t.nodes.iter().enumerate() {
                                scratch.tet_vol_ref[owner] += qv;
                                scratch.tet_vol_def[owner] += qv * kin.j;
                                scratch.tet_mu_vol[owner] += qv * mu;
                                scratch.tet_lambda_vol[owner] += qv * lambda;
                                scratch.tet_iso_energy_sum[owner] += 0.5 * mu * qv * kin.i1_iso;

                                let star_start = self.star_offsets[owner];
                                for b in 0..4 {
                                    let slot = star_start + t.star_slots[ol][b];
                                    let bw = qv * kin.j * kin.spatial_grads[b];
                                    scratch.tet_b_weights[slot][0] += bw.x;
                                    scratch.tet_b_weights[slot][1] += bw.y;
                                    scratch.tet_b_weights[slot][2] += bw.z;

                                    let sw = (kin.f_ref_grads[b]
                                        - kin.spatial_grads[b] * third_i1)
                                        * factor_s;
                                    scratch.tet_s_weights[slot][0] += sw.x;
                                    scratch.tet_s_weights[slot][1] += sw.y;
                                    scratch.tet_s_weights[slot][2] += sw.z;
                                }
                            }

                            if need_tangent {
                                scratch.tet_cached.push(PreparedTetCached {
                                    nodes: t.nodes,
                                    block_base: t.block_base,
                                    kin,
                                    mu,
                                });
                            }
                        }
                    }
                }
                PreparedElem::Hex8(h) => {
                    let mut q_kins = Vec::with_capacity(8);
                    for &(det_j0, grads) in &h.gauss {
                        let kin =
                            eval_point_kinematics(&h.nodes, grads, det_j0, displacements, h.elem_id)?;
                        min_jacobian = min_jacobian.min(kin.j);
                        q_kins.push(kin);
                    }

                    match self.formulation {
                        ElementFormulation::StandardFullIntegration => {
                            for kin in &q_kins {
                                let st = mat.evaluate(&kin.f, h.elem_id)?;
                                total_energy += kin.weight * st.energy_density;
                                for (a, &nid) in h.nodes.iter().enumerate() {
                                    let f_a = (st.pk1_stress * kin.ref_grads[a]) * kin.weight;
                                    let base = 3 * nid;
                                    forces[base] += f_a.x;
                                    forces[base + 1] += f_a.y;
                                    forces[base + 2] += f_a.z;
                                }
                                if let Some(ref mut v) = vals {
                                    for a in 0..8 {
                                        for (b, &nb) in h.nodes.iter().enumerate() {
                                            let block = mat.tangent_block(
                                                kin.j,
                                                &kin.ref_grads[a],
                                                &kin.ref_grads[b],
                                                &kin.spatial_grads[a],
                                                &kin.spatial_grads[b],
                                            ) * kin.weight;
                                            add_block_3x3_direct(
                                                v,
                                                h.block_base[a][b],
                                                self.node_col_deg3[nb],
                                                &block,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        ElementFormulation::FBarSri => {
                            let mut vol_ref = 0.0;
                            let mut vol_def = 0.0;
                            let mut s_iso = 0.0;
                            let mut b_vec = SVector::<f64, 24>::zeros();
                            let mut s_vec = SVector::<f64, 24>::zeros();

                            for kin in &q_kins {
                                vol_ref += kin.weight;
                                vol_def += kin.weight * kin.j;
                                s_iso += 0.5 * mu * kin.weight * kin.i1_iso;

                                let factor_s =
                                    2.0 * (0.5 * mu * kin.weight) * kin.j.powf(-2.0 / 3.0);
                                let third_i1 = kin.i1 / 3.0;
                                for a in 0..8 {
                                    let c = 3 * a;
                                    let bw = kin.spatial_grads[a] * (kin.weight * kin.j);
                                    b_vec[c] += bw.x;
                                    b_vec[c + 1] += bw.y;
                                    b_vec[c + 2] += bw.z;

                                    let sw = (kin.f_ref_grads[a]
                                        - kin.spatial_grads[a] * third_i1)
                                        * factor_s;
                                    s_vec[c] += sw.x;
                                    s_vec[c + 1] += sw.y;
                                    s_vec[c + 2] += sw.z;
                                }
                            }

                            if !vol_ref.is_finite()
                                || vol_ref <= 0.0
                                || !vol_def.is_finite()
                                || vol_def <= 0.0
                            {
                                return Err(OpError::InvertedElement {
                                    element_id: h.elem_id,
                                    jacobian: vol_def / vol_ref.max(1e-30),
                                });
                            }

                            let j_bar = vol_def / vol_ref;
                            b_vec /= vol_ref;
                            let ln_j_bar = j_bar.ln();
                            let phi = j_bar.powf(2.0 / 3.0);
                            let phi_p = (2.0 / 3.0) * j_bar.powf(-1.0 / 3.0);
                            let phi_pp = -(2.0 / 9.0) * j_bar.powf(-4.0 / 3.0);

                            let u_val =
                                -1.5 * mu - mu * ln_j_bar + 0.5 * lambda * ln_j_bar * ln_j_bar;
                            let u_p = (-mu + lambda * ln_j_bar) / j_bar;
                            let u_pp = (lambda + mu - lambda * ln_j_bar) / (j_bar * j_bar);

                            total_energy += phi * s_iso + vol_ref * u_val;

                            let b_scale = phi_p * s_iso + vol_ref * u_p;
                            for (a, &nid) in h.nodes.iter().enumerate() {
                                let c = 3 * a;
                                let base = 3 * nid;
                                forces[base] += b_scale * b_vec[c] + phi * s_vec[c];
                                forces[base + 1] += b_scale * b_vec[c + 1] + phi * s_vec[c + 1];
                                forces[base + 2] += b_scale * b_vec[c + 2] + phi * s_vec[c + 2];
                            }

                            if let Some(ref mut v) = vals {
                                let bb_coeff = phi_pp * s_iso + vol_ref * u_pp;
                                for a in 0..8 {
                                    let ca = 3 * a;
                                    for (b, &nb) in h.nodes.iter().enumerate() {
                                        let cb = 3 * b;
                                        let base = h.block_base[a][b];
                                        let deg3 = self.node_col_deg3[nb];
                                        for c in 0..3 {
                                            let col_base = base + c * deg3;
                                            let b_c = b_vec[cb + c];
                                            let s_c = s_vec[cb + c];
                                            for r in 0..3 {
                                                let val = bb_coeff * b_vec[ca + r] * b_c
                                                    + phi_p
                                                        * (b_vec[ca + r] * s_c
                                                            + s_vec[ca + r] * b_c);
                                                v[col_base + r] += val;
                                            }
                                        }
                                    }
                                }

                                let j_hess_scale = (phi_p * s_iso) / vol_ref + u_p;
                                for kin in &q_kins {
                                    add_iso_point_hessian_direct(
                                        &h.nodes,
                                        &h.block_base,
                                        &self.node_col_deg3,
                                        kin,
                                        0.5 * mu * kin.weight * phi,
                                        v,
                                    );
                                    add_vol_point_hessian_direct(
                                        &h.nodes,
                                        &h.block_base,
                                        &self.node_col_deg3,
                                        kin,
                                        j_hess_scale * kin.weight,
                                        v,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        if self.has_tet_fbar {
            for node_idx in 0..self.n_nodes {
                let vol_ref = scratch.tet_vol_ref[node_idx];
                if vol_ref <= 0.0 {
                    continue;
                }
                let vol_def = scratch.tet_vol_def[node_idx];
                let j_bar = vol_def / vol_ref;
                if !j_bar.is_finite() || j_bar <= 0.0 {
                    return Err(OpError::InvertedElement {
                        element_id: self.node_first_elem[node_idx].unwrap_or(0),
                        jacobian: j_bar,
                    });
                }
                let mu_vol = scratch.tet_mu_vol[node_idx];
                let lambda_vol = scratch.tet_lambda_vol[node_idx];
                let iso_sum = scratch.tet_iso_energy_sum[node_idx];

                let ln_j_bar = j_bar.ln();
                let phi = j_bar.powf(2.0 / 3.0);
                let phi_p = (2.0 / 3.0) * j_bar.powf(-1.0 / 3.0);
                let phi_pp = -(2.0 / 9.0) * j_bar.powf(-4.0 / 3.0);

                let u_vol_val =
                    -1.5 * mu_vol - mu_vol * ln_j_bar + 0.5 * lambda_vol * ln_j_bar * ln_j_bar;
                let u_vol_p = (-mu_vol + lambda_vol * ln_j_bar) / j_bar;
                let u_vol_pp = (lambda_vol + mu_vol - lambda_vol * ln_j_bar) / (j_bar * j_bar);

                total_energy += phi * iso_sum + u_vol_val;
                scratch.tet_nodal_phi[node_idx] = phi;

                let inv_v = 1.0 / vol_ref;
                let b_scale = (phi_p * iso_sum + u_vol_p) * inv_v;
                scratch.tet_nodal_j_hess_weight[node_idx] = b_scale;

                let s0 = self.star_offsets[node_idx];
                let s1 = self.star_offsets[node_idx + 1];
                for k in s0..s1 {
                    let nid = self.star_nodes[k];
                    let [bx, by, bz] = scratch.tet_b_weights[k];
                    let [sx, sy, sz] = scratch.tet_s_weights[k];
                    let base = 3 * nid;
                    forces[base] += b_scale * bx + phi * sx;
                    forces[base + 1] += b_scale * by + phi * sy;
                    forces[base + 2] += b_scale * bz + phi * sz;
                }

                if let Some(ref mut v) = vals {
                    let bb_coeff = (phi_pp * iso_sum + u_vol_pp) * (inv_v * inv_v);
                    let bs_coeff = phi_p * inv_v;
                    let m = s1 - s0;
                    let pair_start = self.star_pair_offsets[node_idx];
                    for j in 0..m {
                        let nj = self.star_nodes[s0 + j];
                        let deg3 = self.node_col_deg3[nj];
                        let bj = scratch.tet_b_weights[s0 + j];
                        let sj = scratch.tet_s_weights[s0 + j];
                        let col_pairs = pair_start + j * m;
                        for i in 0..m {
                            let bi = scratch.tet_b_weights[s0 + i];
                            let si = scratch.tet_s_weights[s0 + i];
                            let base = self.star_pair_base[col_pairs + i];
                            for c in 0..3 {
                                let col_base = base + c * deg3;
                                let bjc = bj[c];
                                let sjc = sj[c];
                                for r in 0..3 {
                                    v[col_base + r] += bb_coeff * bi[r] * bjc
                                        + bs_coeff * (bi[r] * sjc + si[r] * bjc);
                                }
                            }
                        }
                    }
                }
            }

            if let Some(ref mut v) = vals {
                for elem in &scratch.tet_cached {
                    let qv = 0.25 * elem.kin.weight;
                    let phi_avg = 0.25
                        * (scratch.tet_nodal_phi[elem.nodes[0]]
                            + scratch.tet_nodal_phi[elem.nodes[1]]
                            + scratch.tet_nodal_phi[elem.nodes[2]]
                            + scratch.tet_nodal_phi[elem.nodes[3]]);
                    let j_hess_avg = qv
                        * (scratch.tet_nodal_j_hess_weight[elem.nodes[0]]
                            + scratch.tet_nodal_j_hess_weight[elem.nodes[1]]
                            + scratch.tet_nodal_j_hess_weight[elem.nodes[2]]
                            + scratch.tet_nodal_j_hess_weight[elem.nodes[3]]);

                    add_iso_point_hessian_direct(
                        &elem.nodes,
                        &elem.block_base,
                        &self.node_col_deg3,
                        &elem.kin,
                        0.5 * elem.mu * elem.kin.weight * phi_avg,
                        v,
                    );
                    add_vol_point_hessian_direct(
                        &elem.nodes,
                        &elem.block_base,
                        &self.node_col_deg3,
                        &elem.kin,
                        j_hess_avg,
                        v,
                    );
                }
            }
        }

        Ok((total_energy, forces, min_jacobian, vals))
    }
}
