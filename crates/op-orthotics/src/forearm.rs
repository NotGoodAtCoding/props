//! Deterministic procedural forearm-wrist-palm-thumb scan generator and `op-rectify` scan ingestion.
//!
//! Coordinate convention: right-handed Z-up (`+Z` proximal toward elbow, `-Z` distal toward
//! palm/fingers, `+Y` palmar/volar, `-Y` dorsal), strictly in millimeters (`mm`).
//! For [`ForearmSide::Left`], `+X` is radial (thumb side) and `-X` is ulnar; for
//! [`ForearmSide::Right`], `-X` is radial and `+X` is ulnar.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, TAU};

use op_core::{math3d, DeterministicRng, OpError, OpResult, Tri, TriMesh, Vec3};
use op_rectify::{remap_landmarks, repair_scan_mesh, run_scan_qa, RepairReport, ScanQaReport};
use serde::{Deserialize, Serialize};

/// Canonical clinical landmark names emitted by [`generate_forearm_wrist_hand`].
pub const FOREARM_LANDMARK_NAMES: [&str; 6] = [
    "ulnar_styloid",
    "radial_styloid",
    "thumb_cmc",
    "thumb_webspace",
    "palmar_crease",
    "proximal_forearm",
];

/// Laterality of the upper-limb forearm-wrist-hand anatomy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ForearmSide {
    /// Left upper limb (`+X` radial / thumb side, `-X` ulnar, `+Y` palmar, `+Z` proximal).
    #[default]
    Left,
    /// Right upper limb (`-X` radial / thumb side, `+X` ulnar, `+Y` palmar, `+Z` proximal).
    Right,
}

impl ForearmSide {
    /// Returns `+1.0` when radial lies on `+X` ([`ForearmSide::Left`]) and `-1.0` when on `-X` ([`ForearmSide::Right`]).
    #[inline]
    pub const fn radial_sign(self) -> f64 {
        match self {
            Self::Left => 1.0,
            Self::Right => -1.0,
        }
    }
}

/// Parametric geometry configuration for [`generate_forearm_wrist_hand`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ForearmConfig {
    /// Laterality (`Left` puts thumb/radial on `+X`, `Right` puts thumb/radial on `-X`).
    pub side: ForearmSide,
    /// Axial span from proximal forearm reference (`z = 0`) down to distal MCP/palm cap (`mm`).
    pub forearm_length_mm: f64,
    /// Nominal proximal forearm radius (`mm`).
    pub proximal_radius_mm: f64,
    /// Mediolateral wrist breadth (`mm`).
    pub wrist_width_mm: f64,
    /// Palmar-dorsal wrist thickness (`mm`).
    pub wrist_thickness_mm: f64,
    /// Mediolateral palm breadth across metacarpal heads (`mm`).
    pub palm_width_mm: f64,
    /// Palmar-dorsal palm thickness (`mm`).
    pub palm_thickness_mm: f64,
    /// Radial-palmar thenar/thumb projection amplitude (`mm`).
    pub thumb_abduction_mm: f64,
    /// Number of axial cross-section rings along the main sweep.
    pub n_rings: usize,
    /// Number of circumferential segments per ring.
    pub n_seg: usize,
}

impl Default for ForearmConfig {
    fn default() -> Self {
        Self {
            side: ForearmSide::Left,
            forearm_length_mm: 175.0,
            proximal_radius_mm: 42.0,
            wrist_width_mm: 56.0,
            wrist_thickness_mm: 38.0,
            palm_width_mm: 78.0,
            palm_thickness_mm: 26.0,
            thumb_abduction_mm: 15.0,
            n_rings: 72,
            n_seg: 64,
        }
    }
}

impl ForearmConfig {
    /// Validates all forearm/wrist/hand generator parameters.
    pub fn validate(&self) -> OpResult<()> {
        for (name, val, min_v) in [
            ("forearm.forearm_length_mm", self.forearm_length_mm, 80.0),
            ("forearm.proximal_radius_mm", self.proximal_radius_mm, 18.0),
            ("forearm.wrist_width_mm", self.wrist_width_mm, 24.0),
            ("forearm.wrist_thickness_mm", self.wrist_thickness_mm, 16.0),
            ("forearm.palm_width_mm", self.palm_width_mm, 30.0),
            ("forearm.palm_thickness_mm", self.palm_thickness_mm, 14.0),
        ] {
            if !val.is_finite() || val < min_v {
                return Err(OpError::invalid_parameter(
                    name,
                    format!("{name} must be finite and >= {min_v} mm, got {val}"),
                ));
            }
        }
        if !self.thumb_abduction_mm.is_finite() || !(4.0..=35.0).contains(&self.thumb_abduction_mm)
        {
            return Err(OpError::invalid_parameter(
                "forearm.thumb_abduction_mm",
                format!(
                    "thumb_abduction_mm must be finite and in [4.0, 35.0] mm, got {}",
                    self.thumb_abduction_mm
                ),
            ));
        }
        if self.n_rings < 24 || self.n_seg < 24 {
            return Err(OpError::invalid_parameter(
                "forearm.mesh_resolution",
                "n_rings and n_seg must both be >= 24",
            ));
        }
        Ok(())
    }
}

/// Procedural watertight forearm-wrist-palm-thumb scan paired with clinical landmarks.
#[derive(Debug, Clone)]
pub struct SyntheticForearmCase {
    pub mesh: TriMesh,
    pub landmarks: BTreeMap<String, usize>,
    pub landmark_coords: BTreeMap<String, Vec3>,
    pub side: ForearmSide,
    pub device_type: String,
}

/// Result of ingesting and validating a forearm-wrist-hand scan via `op-rectify`.
#[derive(Debug, Clone)]
pub struct IngestedForearmScan {
    pub mesh: TriMesh,
    pub qa_report: ScanQaReport,
    pub repair_report: Option<RepairReport>,
    pub landmarks: BTreeMap<String, Vec3>,
}

#[inline]
fn signed_pow(v: f64, exp: f64) -> f64 {
    v.signum() * v.abs().powf(exp)
}

#[inline]
fn gauss(x: f64, center: f64, width: f64) -> f64 {
    let u = (x - center) / width.max(1e-6);
    (-u * u).exp()
}

fn close_proximal_dome(
    vertices: &mut Vec<Vec3>,
    faces: &mut Vec<Tri>,
    n_seg: usize,
    height_mm: f64,
    dome_rings: usize,
) {
    let inv = 1.0 / n_seg as f64;
    let cx = vertices[..n_seg].iter().map(|v| v.x).sum::<f64>() * inv;
    let cy = vertices[..n_seg].iter().map(|v| v.y).sum::<f64>() * inv;
    let cz = vertices[..n_seg].iter().map(|v| v.z).sum::<f64>() * inv;
    let base_offsets: Vec<Vec3> = vertices[..n_seg]
        .iter()
        .map(|v| Vec3::new(v.x - cx, v.y - cy, v.z - cz))
        .collect();

    let mut prev_ring: Vec<usize> = (0..n_seg).collect();
    for k in 1..dome_rings {
        let phi = (k as f64 / dome_rings as f64) * FRAC_PI_2;
        let r_scale = phi.cos();
        let z_lift = height_mm * phi.sin();
        let mut next_ring = Vec::with_capacity(n_seg);
        for d in &base_offsets {
            next_ring.push(vertices.len());
            vertices.push(Vec3::new(
                cx + d.x * r_scale,
                cy + d.y * r_scale,
                cz + d.z * r_scale + z_lift,
            ));
        }
        for s in 0..n_seg {
            let sn = (s + 1) % n_seg;
            let a = prev_ring[s];
            let b = prev_ring[sn];
            let c = next_ring[sn];
            let d = next_ring[s];
            faces.push([a, b, c]);
            faces.push([a, c, d]);
        }
        prev_ring = next_ring;
    }

    let prox_pole = vertices.len();
    vertices.push(Vec3::new(cx, cy, cz + height_mm));
    for s in 0..n_seg {
        let sn = (s + 1) % n_seg;
        faces.push([prev_ring[s], prev_ring[sn], prox_pole]);
    }
}

fn close_distal_dome(
    vertices: &mut Vec<Vec3>,
    faces: &mut Vec<Tri>,
    last_ring_start: usize,
    n_seg: usize,
    depth_mm: f64,
    dome_rings: usize,
) {
    let inv = 1.0 / n_seg as f64;
    let mut prev_ring: Vec<usize> = (last_ring_start..(last_ring_start + n_seg)).collect();
    let cx = prev_ring.iter().map(|&i| vertices[i].x).sum::<f64>() * inv;
    let cy = prev_ring.iter().map(|&i| vertices[i].y).sum::<f64>() * inv;
    let cz = prev_ring.iter().map(|&i| vertices[i].z).sum::<f64>() * inv;
    let base_offsets: Vec<Vec3> = prev_ring
        .iter()
        .map(|&i| {
            let v = vertices[i];
            Vec3::new(v.x - cx, v.y - cy, v.z - cz)
        })
        .collect();

    for k in 1..dome_rings {
        let phi = (k as f64 / dome_rings as f64) * FRAC_PI_2;
        let r_scale = phi.cos();
        let z_drop = depth_mm * phi.sin();
        let mut next_ring = Vec::with_capacity(n_seg);
        for d in &base_offsets {
            next_ring.push(vertices.len());
            vertices.push(Vec3::new(
                cx + d.x * r_scale,
                cy + d.y * r_scale,
                cz + d.z * r_scale - z_drop,
            ));
        }
        for s in 0..n_seg {
            let sn = (s + 1) % n_seg;
            let a = prev_ring[s];
            let b = prev_ring[sn];
            let c = next_ring[sn];
            let d = next_ring[s];
            faces.push([a, d, c]);
            faces.push([a, c, b]);
        }
        prev_ring = next_ring;
    }

    let distal_pole = vertices.len();
    vertices.push(Vec3::new(cx, cy, cz - depth_mm));
    for s in 0..n_seg {
        let sn = (s + 1) % n_seg;
        faces.push([prev_ring[s], distal_pole, prev_ring[sn]]);
    }
}

/// Generates a deterministic watertight forearm-wrist-palm-thumb surface mesh with clinical landmarks.
///
/// When `seed == 0`, exact nominal dimensions from `cfg` are used; nonzero seeds apply
/// deterministic anthropomorphic scaling (`±6%`) and slight anatomical asymmetry via [`DeterministicRng`].
pub fn generate_forearm_wrist_hand(
    cfg: &ForearmConfig,
    seed: u64,
) -> OpResult<SyntheticForearmCase> {
    cfg.validate()?;

    let (scale_len, scale_rad, thumb_var) = if seed == 0 {
        (1.0, 1.0, 1.0)
    } else {
        let mut rng = DeterministicRng::new(seed);
        (
            rng.range_f64(0.95, 1.05),
            rng.range_f64(0.94, 1.06),
            rng.range_f64(0.92, 1.08),
        )
    };

    let len = cfg.forearm_length_mm * scale_len;
    let prox_r = cfg.proximal_radius_mm * scale_rad;
    let wrist_rx = 0.5 * cfg.wrist_width_mm * scale_rad;
    let wrist_ry = 0.5 * cfg.wrist_thickness_mm * scale_rad;
    let palm_rx = 0.5 * cfg.palm_width_mm * scale_rad;
    let palm_ry = 0.5 * cfg.palm_thickness_mm * scale_rad;
    let thumb_amp = cfg.thumb_abduction_mm * scale_rad * thumb_var;

    let sx = cfg.side.radial_sign();
    let n_rings = cfg.n_rings;
    let n_seg = cfg.n_seg;

    // Canonical axial landmarks in Z (proximal +Z, distal -Z).
    let z_prox_top = 20.0 * scale_len;
    let z_wrist = -0.34 * len; // ~ -59.5 mm
    let z_thumb_cmc = -0.42 * len; // ~ -73.5 mm
    let z_thumb_web = -0.62 * len; // ~ -108.5 mm
    let z_palmar_crease = -0.71 * len; // ~ -124.25 mm
    let z_dist_bot = -len; // ~ -175.0 mm

    let mut vertices = Vec::with_capacity((n_rings + 12) * n_seg + 2);
    let mut faces = Vec::with_capacity((n_rings + 10) * n_seg * 2);

    for r in 0..n_rings {
        let u = r as f64 / (n_rings - 1) as f64;
        let z = z_prox_top + u * (z_dist_bot - z_prox_top);

        // Smooth axial interpolation of base mediolateral (rx) and palmar-dorsal (ry) half-axes.
        let (rx_base, ry_base) = if z >= z_wrist {
            let t = ((z - z_wrist) / (z_prox_top - z_wrist)).clamp(0.0, 1.0);
            let s = math3d::smoothstep5(t);
            let belly = 3.2 * scale_rad * gauss(t, 0.70, 0.30);
            (
                wrist_rx * (1.0 - s) + prox_r * s + belly,
                wrist_ry * (1.0 - s) + (0.86 * prox_r) * s + 0.85 * belly,
            )
        } else {
            let t = ((z_wrist - z) / (z_wrist - z_dist_bot)).clamp(0.0, 1.0);
            let palm_rise = math3d::smoothstep5((t / 0.65).clamp(0.0, 1.0));
            let distal_taper = math3d::smoothstep5(((t - 0.72) / 0.28).clamp(0.0, 1.0));
            let rx = (wrist_rx * (1.0 - palm_rise) + palm_rx * palm_rise)
                * (1.0 - 0.16 * distal_taper);
            let ry = (wrist_ry * (1.0 - palm_rise) + palm_ry * palm_rise)
                * (1.0 - 0.18 * distal_taper);
            (rx, ry)
        };

        // Subtle anatomical centerline drift: slight radial/palmar shift into the palm.
        let palm_t = math3d::smoothstep5(((z_wrist - z) / (0.65 * len)).clamp(0.0, 1.0));
        let x_shift = sx * 2.5 * gauss(z, z_thumb_web, 0.22 * len);
        let y_shift = 2.0 * palm_t;

        // Axial weights for local anatomical contours.
        let thumb_env = gauss(z, 0.5 * (z_thumb_cmc + z_thumb_web) - 4.0, 0.15 * len);
        let thenar_env = gauss(z, z_thumb_cmc - 12.0, 0.14 * len);
        let hypo_env = gauss(z, z_thumb_web, 0.16 * len);
        let palmar_hollow_env = gauss(z, z_thumb_web - 4.0, 0.17 * len);
        let rad_styloid_env = gauss(z, z_wrist - 2.0, 9.0);
        let uln_styloid_env = gauss(z, z_wrist + 4.0, 8.5);
        let dorsal_ridge_env = gauss(z, 0.5 * (z_prox_top + z_wrist), 0.25 * len);

        for s in 0..n_seg {
            let theta = TAU * (s as f64) / (n_seg as f64);
            let ct = theta.cos();
            let st = theta.sin();

            // Superelliptical flattening on wrist/palm, circular on proximal forearm.
            let exp_shape = if z >= z_wrist {
                let t = ((z - z_wrist) / (z_prox_top - z_wrist)).clamp(0.0, 1.0);
                0.86 + 0.14 * math3d::smoothstep5(t)
            } else {
                0.84
            };
            let px_base = signed_pow(ct, exp_shape) * rx_base;
            let py_base = signed_pow(st, exp_shape) * ry_base;

            // Anatomical radial (`+1` radial, `-1` ulnar) and palmar (`+1` palmar, `-1` dorsal) cues.
            let u_rad = sx * ct;
            let u_palm = st;

            // Radial-palmar abducted thumb & thenar eminence ridge.
            let ang_thumb = (u_rad * 0.91 + u_palm * 0.41).max(-1.0);
            let thumb_lobe = thumb_amp * (-(1.0 - ang_thumb) / 0.18).exp() * thumb_env;
            let thenar = 5.5
                * scale_rad
                * (-(((u_rad - 0.58).powi(2) + (u_palm - 0.72).powi(2)) / 0.22)).exp()
                * thenar_env;
            let hypothenar = 3.2
                * scale_rad
                * (-(((u_rad + 0.65).powi(2) + (u_palm - 0.62).powi(2)) / 0.20)).exp()
                * hypo_env;
            let palmar_arch = -2.2
                * scale_rad
                * (-((u_rad.powi(2) / 0.24) + ((u_palm - 0.92).powi(2) / 0.14))).exp()
                * palmar_hollow_env;

            // Radial & ulnar styloid processes at the wrist.
            let radial_styloid = 2.6
                * scale_rad
                * (-(((u_rad - 0.98).powi(2) + u_palm.powi(2)) / 0.14)).exp()
                * rad_styloid_env;
            let ulnar_styloid = 3.0
                * scale_rad
                * (-(((u_rad + 0.92).powi(2) + (u_palm + 0.36).powi(2)) / 0.12)).exp()
                * uln_styloid_env;

            // Subtle forearm ulna/extensor contour.
            let forearm_ulna =
                1.8 * scale_rad * (-(((u_rad + 0.60).powi(2) + (u_palm + 0.78).powi(2)) / 0.22)).exp()
                    * dorsal_ridge_env;

            let radial_delta = thumb_lobe
                + thenar
                + hypothenar
                + palmar_arch
                + radial_styloid
                + ulnar_styloid
                + forearm_ulna;

            // Displace smoothly along the unit outward cross-sectional vector.
            let r_base = px_base.hypot(py_base).max(1e-6);
            let nx = px_base / r_base;
            let ny = py_base / r_base;

            vertices.push(Vec3::new(
                px_base + x_shift + radial_delta * nx,
                py_base + y_shift + radial_delta * ny,
                z,
            ));
        }
    }

    for r in 0..(n_rings - 1) {
        for s in 0..n_seg {
            let sn = (s + 1) % n_seg;
            let a = r * n_seg + s;
            let b = r * n_seg + sn;
            let c = (r + 1) * n_seg + sn;
            let d = (r + 1) * n_seg + s;
            faces.push([a, d, c]);
            faces.push([a, c, b]);
        }
    }

    // Close both ends with smooth multi-ring domes so dihedral angles stay gently curved (< 30 deg).
    close_proximal_dome(&mut vertices, &mut faces, n_seg, 14.0 * scale_len, 5);
    close_distal_dome(
        &mut vertices,
        &mut faces,
        (n_rings - 1) * n_seg,
        n_seg,
        16.0 * scale_len,
        5,
    );

    let mesh = TriMesh::try_new(vertices, faces)?;
    mesh.ensure_watertight_manifold()?;
    let vol = mesh.signed_volume();
    if !vol.is_finite() || vol <= 0.0 {
        return Err(OpError::InvalidGeometry(format!(
            "synthetic forearm mesh signed volume must be positive, got {vol:.3}"
        )));
    }

    let targets = [
        ("proximal_forearm", Vec3::new(0.0, 0.86 * prox_r, 0.0)),
        (
            "radial_styloid",
            Vec3::new(sx * (wrist_rx + 3.0), 0.0, z_wrist - 2.0),
        ),
        (
            "ulnar_styloid",
            Vec3::new(-sx * (wrist_rx + 2.0), -0.35 * wrist_ry, z_wrist + 4.0),
        ),
        (
            "thumb_cmc",
            Vec3::new(
                sx * (wrist_rx + 5.0),
                0.45 * wrist_ry,
                z_thumb_cmc,
            ),
        ),
        (
            "thumb_webspace",
            Vec3::new(
                sx * (palm_rx + thumb_amp + 2.0),
                0.40 * palm_ry,
                z_thumb_web,
            ),
        ),
        (
            "palmar_crease",
            Vec3::new(0.0, palm_ry + 2.0, z_palmar_crease),
        ),
    ];

    let mut landmarks = BTreeMap::new();
    let mut landmark_coords = BTreeMap::new();
    for &(name, target) in &targets {
        let idx = mesh.nearest_vertex(target);
        landmarks.insert(name.to_string(), idx);
        landmark_coords.insert(name.to_string(), mesh.vertices[idx]);
    }

    Ok(SyntheticForearmCase {
        mesh,
        landmarks,
        landmark_coords,
        side: cfg.side,
        device_type: "splint".to_string(),
    })
}

/// Ingests an external or synthetic forearm-wrist-hand scan through `op_rectify::run_scan_qa`
/// (with optional automated `repair_scan_mesh` fallback if `auto_repair` is enabled) and
/// guarantees a watertight, positive-volume canonical mesh with synchronized landmarks.
pub fn ingest_forearm_scan(
    raw_mesh: &TriMesh,
    landmarks: &BTreeMap<String, Vec3>,
    landmark_indices: Option<&BTreeMap<String, usize>>,
    auto_repair: bool,
) -> OpResult<IngestedForearmScan> {
    raw_mesh.validate()?;
    let prox = landmarks.get("proximal_forearm").copied();
    let dist = landmarks.get("palmar_crease").copied();
    let resolved_indices;
    let effective_indices = if let Some(indices) = landmark_indices {
        indices
    } else {
        resolved_indices = landmarks
            .iter()
            .map(|(k, &pt)| (k.clone(), raw_mesh.nearest_vertex(pt)))
            .collect();
        &resolved_indices
    };

    let (mut aligned, mut qa) = run_scan_qa(raw_mesh, prox, dist)?;
    let mut remapped = remap_landmarks(effective_indices, raw_mesh, &aligned, landmarks);

    let mut repair_report = None;
    let needs_repair = !aligned.is_watertight_manifold()
        || aligned.signed_volume() <= 0.0
        || qa.internal_tear_loops > 0;

    if needs_repair {
        if !auto_repair {
            return Err(OpError::InvalidGeometry(format!(
                "forearm scan failed watertightness QA (status={}, tears={}, errors={:?})",
                qa.status, qa.internal_tear_loops, qa.errors
            )));
        }
        let (repaired, rep) = repair_scan_mesh(&aligned, 0.05, true, false, 0.0)?;
        let (repaired_qa_mesh, repaired_qa) = run_scan_qa(
            &repaired,
            remapped.get("proximal_forearm").copied(),
            remapped.get("palmar_crease").copied(),
        )?;
        repaired_qa_mesh.ensure_watertight_manifold()?;
        if repaired_qa_mesh.signed_volume() <= 0.0 {
            return Err(OpError::InvalidGeometry(
                "repaired forearm scan does not have positive outward volume".to_string(),
            ));
        }
        // `repair_scan_mesh` welds and re-indexes vertices, so re-snap landmarks spatially.
        for pt in remapped.values_mut() {
            let idx = repaired_qa_mesh.nearest_vertex(*pt);
            *pt = repaired_qa_mesh.vertices[idx];
        }
        aligned = repaired_qa_mesh;
        qa = repaired_qa;
        repair_report = Some(rep);
    }

    aligned.ensure_watertight_manifold()?;
    let vol = aligned.signed_volume();
    if !vol.is_finite() || vol <= 0.0 {
        return Err(OpError::InvalidGeometry(format!(
            "ingested forearm scan must have positive signed volume, got {vol:.3}"
        )));
    }

    Ok(IngestedForearmScan {
        mesh: aligned,
        qa_report: qa,
        repair_report,
        landmarks: remapped,
    })
}
