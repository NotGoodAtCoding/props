//! Solid finite-element mesh representations (`Tet4` and `Hex8`) with strict Jacobian validation.
//!
//! All coordinates are in millimeters (`mm`), right-handed Z-up (`+Z` proximal).

use nalgebra::{Matrix3, Point3, Vector3};
use op_core::{DeterministicRng, OpError, OpResult};
use serde::{Deserialize, Serialize};

/// Reference Gauss integration point coordinate `1 / sqrt(3)` for 2x2x2 quadrature.
const GAUSS_INV_SQRT3: f64 = 0.577_350_269_189_625_8;

/// Reference corner signs `(xi, eta, zeta)` in `[-1, 1]^3` for standard Q1 hexahedron ordering:
/// - `0..4`: bottom face (`zeta = -1`) in CCW order when viewed from `+Z`
/// - `4..8`: top face (`zeta = +1`) in CCW order when viewed from `+Z`
pub const HEX8_REF_COORDS: [[f64; 3]; 8] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
];

/// Indexed solid finite element.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FemElement {
    /// 4-node linear tetrahedron (`det(J) = (x1 - x0) . ((x2 - x0) x (x3 - x0)) > 0`).
    Tet4([usize; 4]),
    /// 8-node trilinear hexahedron in standard [`HEX8_REF_COORDS`] ordering.
    Hex8([usize; 8]),
}

impl FemElement {
    /// Returns the node index slice for this element.
    #[inline]
    pub fn nodes(&self) -> &[usize] {
        match self {
            Self::Tet4(n) => n,
            Self::Hex8(n) => n,
        }
    }
}

/// Validated 3D solid finite-element mesh (`mm`, right-handed Z-up).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FemMesh {
    #[serde(with = "vec_point3_serde")]
    pub nodes: Vec<Point3<f64>>,
    pub elements: Vec<FemElement>,
}

mod vec_point3_serde {
    use nalgebra::Point3;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(pts: &[Point3<f64>], serializer: S) -> Result<S::Ok, S::Error> {
        let raw: Vec<[f64; 3]> = pts.iter().map(|p| [p.x, p.y, p.z]).collect();
        raw.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Point3<f64>>, D::Error> {
        let raw = Vec::<[f64; 3]>::deserialize(deserializer)?;
        Ok(raw
            .into_iter()
            .map(|[x, y, z]| Point3::new(x, y, z))
            .collect())
    }
}

impl FemMesh {
    /// Constructs and validates a [`FemMesh`], rejecting degenerate or inverted elements.
    pub fn try_new(nodes: Vec<Point3<f64>>, elements: Vec<FemElement>) -> OpResult<Self> {
        let mesh = Self { nodes, elements };
        mesh.validate()?;
        Ok(mesh)
    }

    /// Number of mesh nodes.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Total number of displacement degrees of freedom (`3 * num_nodes`).
    #[inline]
    pub fn num_dofs(&self) -> usize {
        3 * self.nodes.len()
    }

    /// Number of solid elements.
    #[inline]
    pub fn num_elements(&self) -> usize {
        self.elements.len()
    }

    /// Validates coordinates, vertex index bounds, distinctness, and positive element Jacobians.
    pub fn validate(&self) -> OpResult<()> {
        if self.nodes.is_empty() || self.elements.is_empty() {
            return Err(OpError::InvalidGeometry(
                "FemMesh must contain at least one node and one element".to_string(),
            ));
        }

        for (i, p) in self.nodes.iter().enumerate() {
            if !p.coords.iter().all(|v| v.is_finite()) {
                return Err(OpError::InvalidGeometry(format!(
                    "node {i} has non-finite coordinates: {p:?}"
                )));
            }
        }

        let n_nodes = self.nodes.len();
        for (elem_id, elem) in self.elements.iter().enumerate() {
            let idx = elem.nodes();
            for &nid in idx {
                if nid >= n_nodes {
                    return Err(OpError::InvalidGeometry(format!(
                        "element {elem_id} references out-of-bounds node {nid} (len={n_nodes})"
                    )));
                }
            }
            for i in 0..idx.len() {
                for j in (i + 1)..idx.len() {
                    if idx[i] == idx[j] {
                        return Err(OpError::InvalidGeometry(format!(
                            "element {elem_id} contains duplicate node index {}",
                            idx[i]
                        )));
                    }
                }
            }

            match elem {
                FemElement::Tet4(n) => {
                    let coords = [
                        self.nodes[n[0]],
                        self.nodes[n[1]],
                        self.nodes[n[2]],
                        self.nodes[n[3]],
                    ];
                    let _ = tet4_det_jacobian(&coords, elem_id)?;
                }
                FemElement::Hex8(n) => {
                    let coords = [
                        self.nodes[n[0]],
                        self.nodes[n[1]],
                        self.nodes[n[2]],
                        self.nodes[n[3]],
                        self.nodes[n[4]],
                        self.nodes[n[5]],
                        self.nodes[n[6]],
                        self.nodes[n[7]],
                    ];
                    validate_hex8_jacobians(&coords, elem_id)?;
                }
            }
        }

        Ok(())
    }

    /// Computes total mesh volume (`mm^3`) summed across all elements.
    pub fn total_volume(&self) -> OpResult<f64> {
        let mut vol = 0.0;
        for (elem_id, elem) in self.elements.iter().enumerate() {
            match elem {
                FemElement::Tet4(n) => {
                    let coords = [
                        self.nodes[n[0]],
                        self.nodes[n[1]],
                        self.nodes[n[2]],
                        self.nodes[n[3]],
                    ];
                    vol += tet4_det_jacobian(&coords, elem_id)? / 6.0;
                }
                FemElement::Hex8(n) => {
                    let coords = [
                        self.nodes[n[0]],
                        self.nodes[n[1]],
                        self.nodes[n[2]],
                        self.nodes[n[3]],
                        self.nodes[n[4]],
                        self.nodes[n[5]],
                        self.nodes[n[6]],
                        self.nodes[n[7]],
                    ];
                    vol += hex8_volume(&coords, elem_id)?;
                }
            }
        }
        Ok(vol)
    }

    /// Returns the 4 reference node coordinates of a `Tet4` element.
    #[inline]
    pub fn tet4_coords(&self, nodes: &[usize; 4]) -> [Point3<f64>; 4] {
        [
            self.nodes[nodes[0]],
            self.nodes[nodes[1]],
            self.nodes[nodes[2]],
            self.nodes[nodes[3]],
        ]
    }

    /// Returns the 8 reference node coordinates of a `Hex8` element.
    #[inline]
    pub fn hex8_coords(&self, nodes: &[usize; 8]) -> [Point3<f64>; 8] {
        [
            self.nodes[nodes[0]],
            self.nodes[nodes[1]],
            self.nodes[nodes[2]],
            self.nodes[nodes[3]],
            self.nodes[nodes[4]],
            self.nodes[nodes[5]],
            self.nodes[nodes[6]],
            self.nodes[nodes[7]],
        ]
    }

    /// Computes the axis-aligned bounding box `(min, max)` of all nodes.
    pub fn aabb(&self) -> OpResult<(Point3<f64>, Point3<f64>)> {
        if self.nodes.is_empty() {
            return Err(OpError::InvalidGeometry(
                "cannot compute AABB of empty mesh".to_string(),
            ));
        }
        let mut min = self.nodes[0];
        let mut max = self.nodes[0];
        for p in &self.nodes[1..] {
            min.x = min.x.min(p.x);
            min.y = min.y.min(p.y);
            min.z = min.z.min(p.z);
            max.x = max.x.max(p.x);
            max.y = max.y.max(p.y);
            max.z = max.z.max(p.z);
        }
        Ok((min, max))
    }

    /// Generates a structured Q1 hexahedral mesh over the box `[min, max]` with `(nx, ny, nz)` cells.
    pub fn box_hex(
        min: Point3<f64>,
        max: Point3<f64>,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> OpResult<Self> {
        let (nodes, n_x, n_y, _n_z) = structured_grid_nodes(min, max, nx, ny, nz)?;
        let node_idx = |ix: usize, iy: usize, iz: usize| (iz * n_y + iy) * n_x + ix;

        let mut elements = Vec::with_capacity(nx * ny * nz);
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let n0 = node_idx(ix, iy, iz);
                    let n1 = node_idx(ix + 1, iy, iz);
                    let n2 = node_idx(ix + 1, iy + 1, iz);
                    let n3 = node_idx(ix, iy + 1, iz);
                    let n4 = node_idx(ix, iy, iz + 1);
                    let n5 = node_idx(ix + 1, iy, iz + 1);
                    let n6 = node_idx(ix + 1, iy + 1, iz + 1);
                    let n7 = node_idx(ix, iy + 1, iz + 1);
                    elements.push(FemElement::Hex8([n0, n1, n2, n3, n4, n5, n6, n7]));
                }
            }
        }
        Self::try_new(nodes, elements)
    }

    /// Generates a unit cube `[0, 1]^3` Q1 hexahedral mesh with `(nx, ny, nz)` subdivisions.
    pub fn unit_cube_hex(nx: usize, ny: usize, nz: usize) -> OpResult<Self> {
        Self::box_hex(Point3::origin(), Point3::new(1.0, 1.0, 1.0), nx, ny, nz)
    }

    /// Generates a conformal P1 tetrahedral mesh over `[min, max]` by Kuhn-splitting each cell into 6 tets.
    pub fn box_tet6(
        min: Point3<f64>,
        max: Point3<f64>,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> OpResult<Self> {
        let (nodes, n_x, n_y, _n_z) = structured_grid_nodes(min, max, nx, ny, nz)?;
        let node_idx = |ix: usize, iy: usize, iz: usize| (iz * n_y + iy) * n_x + ix;

        let mut elements = Vec::with_capacity(6 * nx * ny * nz);
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let n0 = node_idx(ix, iy, iz);
                    let n1 = node_idx(ix + 1, iy, iz);
                    let n2 = node_idx(ix + 1, iy + 1, iz);
                    let n3 = node_idx(ix, iy + 1, iz);
                    let n4 = node_idx(ix, iy, iz + 1);
                    let n5 = node_idx(ix + 1, iy, iz + 1);
                    let n6 = node_idx(ix + 1, iy + 1, iz + 1);
                    let n7 = node_idx(ix, iy + 1, iz + 1);

                    // 6 Kuhn tetrahedra sharing main diagonal n0 -> n6, all positively oriented.
                    elements.push(FemElement::Tet4([n0, n1, n2, n6]));
                    elements.push(FemElement::Tet4([n0, n5, n1, n6]));
                    elements.push(FemElement::Tet4([n0, n2, n3, n6]));
                    elements.push(FemElement::Tet4([n0, n3, n7, n6]));
                    elements.push(FemElement::Tet4([n0, n4, n5, n6]));
                    elements.push(FemElement::Tet4([n0, n7, n4, n6]));
                }
            }
        }
        Self::try_new(nodes, elements)
    }

    /// Generates a unit cube `[0, 1]^3` conformal 6-tet-per-cell mesh with `(nx, ny, nz)` subdivisions.
    pub fn unit_cube_tet6(nx: usize, ny: usize, nz: usize) -> OpResult<Self> {
        Self::box_tet6(Point3::origin(), Point3::new(1.0, 1.0, 1.0), nx, ny, nz)
    }

    /// Extracts the 3D displacement vector (`mm`) at `node` from a flat `[ux_0, uy_0, uz_0, ...]` slice.
    pub fn node_displacement(&self, displacements: &[f64], node: usize) -> OpResult<Vector3<f64>> {
        node_displacement(displacements, node)
    }

    /// Deterministically perturbs strictly interior nodes within `[-amplitude, amplitude]` on each axis.
    ///
    /// Boundary nodes (within `tol` of the outer AABB faces) remain untouched so boundary conditions
    /// on planar faces remain exact for distorted-mesh patch tests. Re-validates all Jacobians.
    pub fn perturb_interior_nodes(&mut self, amplitude_mm: f64, seed: u64) -> OpResult<()> {
        if !amplitude_mm.is_finite() || amplitude_mm < 0.0 {
            return Err(OpError::invalid_parameter(
                "amplitude_mm",
                "perturbation amplitude must be finite and >= 0",
            ));
        }
        let (min, max) = self.aabb()?;
        let tol = 1e-12 * (max - min).norm().max(1.0);
        let mut rng = DeterministicRng::new(seed);
        for p in &mut self.nodes {
            let on_boundary = (p.x - min.x).abs() <= tol
                || (p.x - max.x).abs() <= tol
                || (p.y - min.y).abs() <= tol
                || (p.y - max.y).abs() <= tol
                || (p.z - min.z).abs() <= tol
                || (p.z - max.z).abs() <= tol;
            if !on_boundary {
                p.x += rng.range_f64(-amplitude_mm, amplitude_mm);
                p.y += rng.range_f64(-amplitude_mm, amplitude_mm);
                p.z += rng.range_f64(-amplitude_mm, amplitude_mm);
            }
        }
        self.validate()
    }
}

fn structured_grid_nodes(
    min: Point3<f64>,
    max: Point3<f64>,
    nx: usize,
    ny: usize,
    nz: usize,
) -> OpResult<(Vec<Point3<f64>>, usize, usize, usize)> {
    if nx == 0 || ny == 0 || nz == 0 {
        return Err(OpError::invalid_parameter(
            "subdivisions",
            "nx, ny, and nz must each be >= 1",
        ));
    }
    if !min.coords.iter().all(|v| v.is_finite()) || !max.coords.iter().all(|v| v.is_finite()) {
        return Err(OpError::InvalidGeometry(
            "box bounds must be finite".to_string(),
        ));
    }
    if min.x >= max.x || min.y >= max.y || min.z >= max.z {
        return Err(OpError::InvalidGeometry(format!(
            "box requires min < max on all axes, got min={min:?}, max={max:?}"
        )));
    }

    let n_x = nx + 1;
    let n_y = ny + 1;
    let n_z = nz + 1;
    let mut nodes = Vec::with_capacity(n_x * n_y * n_z);
    for iz in 0..n_z {
        let tz = (iz as f64) / (nz as f64);
        let z = min.z + tz * (max.z - min.z);
        for iy in 0..n_y {
            let ty = (iy as f64) / (ny as f64);
            let y = min.y + ty * (max.y - min.y);
            for ix in 0..n_x {
                let tx = (ix as f64) / (nx as f64);
                let x = min.x + tx * (max.x - min.x);
                nodes.push(Point3::new(x, y, z));
            }
        }
    }
    Ok((nodes, n_x, n_y, n_z))
}

/// Computes `det(J) = (x1 - x0) . ((x2 - x0) x (x3 - x0))` for a P1 tetrahedron.
///
/// Returns [`OpError::InvertedElement`] if `det(J) <= 0` or non-finite.
#[inline]
pub fn tet4_det_jacobian(coords: &[Point3<f64>; 4], element_id: usize) -> OpResult<f64> {
    let e1 = coords[1] - coords[0];
    let e2 = coords[2] - coords[0];
    let e3 = coords[3] - coords[0];
    let det_j = e1.dot(&e2.cross(&e3));
    if !det_j.is_finite() || det_j <= 0.0 {
        return Err(OpError::InvertedElement {
            element_id,
            jacobian: det_j,
        });
    }
    Ok(det_j)
}

/// Reference derivatives `dN_a / d(xi, eta, zeta)` for Q1 hexahedron at `(xi, eta, zeta)`.
#[inline]
pub fn hex8_ref_gradients(xi: f64, eta: f64, zeta: f64) -> [Vector3<f64>; 8] {
    let mut grads = [Vector3::zeros(); 8];
    for (a, [sx, sy, sz]) in HEX8_REF_COORDS.iter().enumerate() {
        let px = 1.0 + sx * xi;
        let py = 1.0 + sy * eta;
        let pz = 1.0 + sz * zeta;
        grads[a] = Vector3::new(0.125 * sx * py * pz, 0.125 * px * sy * pz, 0.125 * px * py * sz);
    }
    grads
}

/// 2x2x2 Gauss quadrature points in `[-1, 1]^3` (each with unit weight `1.0`).
#[inline]
pub fn hex8_gauss_points() -> [(f64, f64, f64); 8] {
    let g = GAUSS_INV_SQRT3;
    [
        (-g, -g, -g),
        (g, -g, -g),
        (g, g, -g),
        (-g, g, -g),
        (-g, -g, g),
        (g, -g, g),
        (g, g, g),
        (-g, g, g),
    ]
}

/// Computes Jacobian matrix `J = sum_a x_a (dN_a / dxi)^T` for a Q1 hexahedron.
#[inline]
pub fn hex8_jacobian_at(
    coords: &[Point3<f64>; 8],
    xi: f64,
    eta: f64,
    zeta: f64,
    element_id: usize,
) -> OpResult<(Matrix3<f64>, f64, [Vector3<f64>; 8])> {
    let ref_grads = hex8_ref_gradients(xi, eta, zeta);
    let mut jac = Matrix3::zeros();
    for a in 0..8 {
        jac += coords[a].coords * ref_grads[a].transpose();
    }
    let det_j = jac.determinant();
    if !det_j.is_finite() || det_j <= 0.0 {
        return Err(OpError::InvertedElement {
            element_id,
            jacobian: det_j,
        });
    }
    Ok((jac, det_j, ref_grads))
}

fn validate_hex8_jacobians(coords: &[Point3<f64>; 8], element_id: usize) -> OpResult<()> {
    let _ = hex8_jacobian_at(coords, 0.0, 0.0, 0.0, element_id)?;
    for (xi, eta, zeta) in hex8_gauss_points() {
        let _ = hex8_jacobian_at(coords, xi, eta, zeta, element_id)?;
    }
    Ok(())
}

fn hex8_volume(coords: &[Point3<f64>; 8], element_id: usize) -> OpResult<f64> {
    let mut vol = 0.0;
    for (xi, eta, zeta) in hex8_gauss_points() {
        let (_, det_j, _) = hex8_jacobian_at(coords, xi, eta, zeta, element_id)?;
        vol += det_j;
    }
    Ok(vol)
}

/// Extracts the 3D displacement vector (`mm`) at `node` from a flat `[ux_0, uy_0, uz_0, ...]` slice.
#[inline]
pub fn node_displacement(displacements: &[f64], node: usize) -> OpResult<Vector3<f64>> {
    let base = 3 * node;
    if base + 2 >= displacements.len() {
        return Err(OpError::invalid_parameter(
            "node",
            format!(
                "node index {node} out of bounds for displacement length {}",
                displacements.len()
            ),
        ));
    }
    Ok(Vector3::new(
        displacements[base],
        displacements[base + 1],
        displacements[base + 2],
    ))
}
