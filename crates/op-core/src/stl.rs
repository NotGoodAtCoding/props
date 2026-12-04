//! Binary and ASCII STL mesh serialization and parsing with deterministic vertex welding.

use std::collections::HashMap;

use crate::error::{OpError, OpResult};
use crate::mesh::{Tri, TriMesh};
use crate::units::{math3d, Vec3};

const STL_HEADER_BYTES: usize = 80;
const STL_COUNT_OFFSET: usize = 84;
const STL_RECORD_BYTES: usize = 50;

/// Serializes a `TriMesh` into binary STL bytes.
pub fn write_binary_stl_bytes(mesh: &TriMesh, header_text: &str) -> Vec<u8> {
    let tri_count = mesh.faces.len();
    let mut out = Vec::with_capacity(STL_COUNT_OFFSET + tri_count * STL_RECORD_BYTES);
    let mut header = [b' '; STL_HEADER_BYTES];
    let src = header_text.as_bytes();
    let copy_len = src.len().min(STL_HEADER_BYTES);
    header[..copy_len].copy_from_slice(&src[..copy_len]);
    out.extend_from_slice(&header);
    out.extend_from_slice(&(tri_count as u32).to_le_bytes());

    let fallback = Vec3::new(0.0, 0.0, 1.0);
    for &[a, b, c] in &mesh.faces {
        let va = mesh.vertices[a];
        let vb = mesh.vertices[b];
        let vc = mesh.vertices[c];
        let fn_vec = math3d::v_unit(
            math3d::v_cross(math3d::v_sub(vb, va), math3d::v_sub(vc, va)),
            fallback,
        );
        for val in [
            fn_vec.x as f32,
            fn_vec.y as f32,
            fn_vec.z as f32,
            va.x as f32,
            va.y as f32,
            va.z as f32,
            vb.x as f32,
            vb.y as f32,
            vb.z as f32,
            vc.x as f32,
            vc.y as f32,
            vc.z as f32,
        ] {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out
}

/// Validated binary STL serialization returning `OpError` if the mesh is invalid.
pub fn try_write_binary_stl_bytes(mesh: &TriMesh, header_text: &str) -> OpResult<Vec<u8>> {
    mesh.validate()?;
    Ok(write_binary_stl_bytes(mesh, header_text))
}

/// Parses binary or ASCII STL bytes and merges vertices within `merge_tol` (`mm`).
pub fn read_stl_bytes(data: &[u8], merge_tol: f64) -> OpResult<TriMesh> {
    if !merge_tol.is_finite() || merge_tol <= 0.0 {
        return Err(OpError::invalid_parameter(
            "merge_tol",
            "STL merge tolerance must be finite and > 0 mm",
        ));
    }
    if data.len() < STL_COUNT_OFFSET {
        return Err(OpError::Serialization(
            "Invalid STL file: fewer than 84 bytes".to_string(),
        ));
    }

    let tri_count = u32::from_le_bytes([data[80], data[81], data[82], data[83]]) as usize;
    let expected_bin = STL_COUNT_OFFSET.saturating_add(tri_count.saturating_mul(STL_RECORD_BYTES));
    let mut raw_tris: Vec<[Vec3; 3]> = Vec::new();

    if data.len() == expected_bin && tri_count > 0 {
        raw_tris.reserve(tri_count);
        let read_f32 = |off: usize| -> f64 {
            f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]) as f64
        };
        let mut off = STL_COUNT_OFFSET;
        for tri_idx in 0..tri_count {
            let v0 = Vec3::new(read_f32(off + 12), read_f32(off + 16), read_f32(off + 20));
            let v1 = Vec3::new(read_f32(off + 24), read_f32(off + 28), read_f32(off + 32));
            let v2 = Vec3::new(read_f32(off + 36), read_f32(off + 40), read_f32(off + 44));
            if !v0.is_finite() || !v1.is_finite() || !v2.is_finite() {
                return Err(OpError::InvalidGeometry(format!(
                    "STL triangle {tri_idx} contains non-finite coordinates"
                )));
            }
            raw_tris.push([v0, v1, v2]);
            off += STL_RECORD_BYTES;
        }
    } else {
        let text = String::from_utf8_lossy(data);
        let mut buf: Vec<Vec3> = Vec::with_capacity(3);
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            if let (Some(kw), Some(xs), Some(ys), Some(zs), None) = (
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
            ) {
                if kw.eq_ignore_ascii_case("vertex") {
                    let (Ok(x), Ok(y), Ok(z)) =
                        (xs.parse::<f64>(), ys.parse::<f64>(), zs.parse::<f64>())
                    else {
                        return Err(OpError::Serialization(
                            "ASCII STL contains malformed vertex coordinate".to_string(),
                        ));
                    };
                    let v = Vec3::new(x, y, z);
                    if !v.is_finite() {
                        return Err(OpError::InvalidGeometry(
                            "ASCII STL contains non-finite vertex coordinate".to_string(),
                        ));
                    }
                    buf.push(v);
                    if buf.len() == 3 {
                        raw_tris.push([buf[0], buf[1], buf[2]]);
                        buf.clear();
                    }
                }
            }
        }
    }

    if raw_tris.is_empty() {
        return Err(OpError::Serialization(
            "STL contains no readable triangles".to_string(),
        ));
    }

    let inv = 1.0 / merge_tol.max(1e-9);
    let mut vmap: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(raw_tris.len());
    let mut vertices: Vec<Vec3> = Vec::new();
    let mut faces: Vec<Tri> = Vec::with_capacity(raw_tris.len());

    for tri in raw_tris {
        let mut idxs = [0usize; 3];
        for (slot, p) in tri.into_iter().enumerate() {
            let key = (
                (p.x * inv).round() as i64,
                (p.y * inv).round() as i64,
                (p.z * inv).round() as i64,
            );
            let next_id = vertices.len();
            let mapped = *vmap.entry(key).or_insert_with(|| {
                vertices.push(p);
                next_id
            });
            idxs[slot] = mapped;
        }
        if idxs[0] != idxs[1] && idxs[1] != idxs[2] && idxs[2] != idxs[0] {
            faces.push(idxs);
        }
    }

    TriMesh::try_new(vertices, faces)
}
