//! `parry3d` BVH-accelerated 3D mesh raycasting and surface-normal queries for clinical pin placement.
//!
//! Accounts for exploded-view `model_offset` translations and active Z-slice clipping planes so
//! picked coordinates always resolve in anatomical mesh space (`mm`, right-handed Z-up).

use nalgebra::{Point3, Vector3};
use op_core::{OpError, OpResult, TriMesh};
use parry3d::bounding_volume::BoundingVolume;
use parry3d::partitioning::BvhNode;
use parry3d::query::{PointQueryWithLocation, Ray, RayCast};
use parry3d::shape::{FeatureId, TriMesh as ParryTriMesh, Triangle};

/// Exact surface hit returned by [`MeshPickBvh::cast_ray`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RaycastHit {
    /// Hit coordinate in un-offset anatomical mesh space (`mm`).
    pub position_mm: Point3<f64>,
    /// Outward unit surface normal at the hit triangle.
    pub normal: Vector3<f64>,
    /// Ray travel distance (`mm`) from the world-space ray origin.
    pub distance_mm: f64,
    /// Triangle index in the source [`TriMesh::faces`].
    pub face_index: usize,
}

/// Cached `parry3d` BVH picking accelerator built from a [`TriMesh`].
#[derive(Clone)]
pub struct MeshPickBvh {
    parry_mesh: ParryTriMesh,
    vertices: Vec<Point3<f64>>,
    faces: Vec<[usize; 3]>,
    face_normals: Vec<Vector3<f64>>,
}

impl std::fmt::Debug for MeshPickBvh {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MeshPickBvh")
            .field("vertices", &self.vertices.len())
            .field("faces", &self.faces.len())
            .finish()
    }
}

impl MeshPickBvh {
    /// Builds a `parry3d` BVH over `mesh` after validating non-empty manifold/finite geometry.
    pub fn try_new(mesh: &TriMesh) -> OpResult<Self> {
        mesh.validate()?;
        if mesh.faces.is_empty() {
            return Err(OpError::InvalidGeometry(
                "Cannot build picking BVH for an empty mesh".to_string(),
            ));
        }

        let parry_vertices: Vec<Point3<f32>> = mesh
            .vertices
            .iter()
            .map(|v| Point3::new(v.x as f32, v.y as f32, v.z as f32))
            .collect();
        let parry_indices: Vec<[u32; 3]> = mesh
            .faces
            .iter()
            .map(|&[a, b, c]| [a as u32, b as u32, c as u32])
            .collect();

        let parry_mesh = ParryTriMesh::new(parry_vertices, parry_indices)
            .map_err(|err| OpError::SdfError(format!("parry3d picking BVH failed: {err}")))?;

        let vertices = mesh.vertices.iter().map(|v| v.to_point3()).collect();
        let face_normals = mesh
            .face_normals()
            .into_iter()
            .map(|n| {
                let v = n.to_vector3();
                let len = v.norm();
                if len > 1e-12 {
                    v / len
                } else {
                    Vector3::z()
                }
            })
            .collect();

        Ok(Self {
            parry_mesh,
            vertices,
            faces: mesh.faces.clone(),
            face_normals,
        })
    }

    /// Returns the unit outward surface normal of the closest triangle to `local_point_mm`.
    pub fn nearest_surface_normal(&self, local_point_mm: Point3<f64>) -> Vector3<f64> {
        if !local_point_mm.coords.iter().all(|v| v.is_finite()) {
            return Vector3::z();
        }
        let q = Point3::new(
            local_point_mm.x as f32,
            local_point_mm.y as f32,
            local_point_mm.z as f32,
        );
        let (_, loc) = self.parry_mesh.project_local_point_and_get_location(&q, false);
        let face_idx = loc.0 as usize;
        self.face_normals
            .get(face_idx)
            .copied()
            .unwrap_or_else(Vector3::z)
    }

    /// Casts a world-space ray `(ray_origin_world_mm, ray_dir_world)` against the BVH.
    ///
    /// Subtracts `model_offset_mm` from the ray origin (accounting for exploded view), honors
    /// `z_clip_mm` (`world_z <= z_clip_mm`) by continuing through clipped front triangles when
    /// needed, and returns hit coordinates in un-offset anatomical mesh space.
    pub fn cast_ray(
        &self,
        ray_origin_world_mm: Point3<f64>,
        ray_dir_world: Vector3<f64>,
        model_offset_mm: [f32; 3],
        z_clip_mm: Option<f32>,
        max_distance_mm: f64,
    ) -> Option<RaycastHit> {
        if !ray_origin_world_mm.coords.iter().all(|v| v.is_finite())
            || !ray_dir_world.iter().all(|v| v.is_finite())
            || !max_distance_mm.is_finite()
            || max_distance_mm <= 0.0
        {
            return None;
        }
        let dir_norm = ray_dir_world.norm();
        if !dir_norm.is_finite() || dir_norm <= 1e-12 {
            return None;
        }
        let dir = ray_dir_world / dir_norm;

        let offset = Vector3::new(
            f64::from(model_offset_mm[0]),
            f64::from(model_offset_mm[1]),
            f64::from(model_offset_mm[2]),
        );
        let local_origin = ray_origin_world_mm - offset;

        let ray_f32 = Ray::new(
            Point3::new(
                local_origin.x as f32,
                local_origin.y as f32,
                local_origin.z as f32,
            ),
            Vector3::new(dir.x as f32, dir.y as f32, dir.z as f32),
        );

        let fast_hit = self.parry_mesh.cast_local_ray_and_get_normal(
            &ray_f32,
            max_distance_mm as f32,
            false,
        )?;

        let fast_face = match fast_hit.feature {
            FeatureId::Face(idx) => Some(idx as usize),
            _ => None,
        };
        let fast_t = f64::from(fast_hit.time_of_impact);
        let fast_pos = local_origin + dir * fast_t;
        let fast_world_z = fast_pos.z + offset.z;

        let z_limit = z_clip_mm.map(f64::from);
        if z_limit.is_none_or(|clip| fast_world_z <= clip + 1e-4) {
            if let Some(face_idx) = fast_face.filter(|&i| i < self.faces.len()) {
                let [ia, ib, ic] = self.faces[face_idx];
                if let Some((t_exact, pos_exact)) = ray_triangle_intersect_f64(
                    local_origin,
                    dir,
                    self.vertices[ia],
                    self.vertices[ib],
                    self.vertices[ic],
                ) {
                    if t_exact <= max_distance_mm {
                        return Some(RaycastHit {
                            position_mm: pos_exact,
                            normal: self.face_normals[face_idx],
                            distance_mm: t_exact,
                            face_index: face_idx,
                        });
                    }
                }
            }
            let n = Vector3::new(
                f64::from(fast_hit.normal.x),
                f64::from(fast_hit.normal.y),
                f64::from(fast_hit.normal.z),
            );
            let n_unit = if n.norm() > 1e-6 {
                n.normalize()
            } else {
                fast_face
                    .and_then(|i| self.face_normals.get(i).copied())
                    .unwrap_or_else(Vector3::z)
            };
            return Some(RaycastHit {
                position_mm: fast_pos,
                normal: n_unit,
                distance_mm: fast_t,
                face_index: fast_face.unwrap_or(0),
            });
        }

        // Closest hit was above the active Z-clip plane: traverse BVH leaves via parry3d::query::RayCast
        // to find the closest visible (possibly interior/backface) triangle with world_z <= z_clip.
        let clip_z = z_limit?;
        let mut best: Option<RaycastHit> = None;
        let best_t = std::cell::Cell::new(max_distance_mm);

        for leaf_id in self.parry_mesh.bvh().leaves(|node: &BvhNode| {
            node.aabb()
                .loosened(1e-2)
                .cast_local_ray(&ray_f32, best_t.get() as f32, true)
                .is_some()
        }) {
            let tri_idx = leaf_id as usize;
            let Some(&[ia, ib, ic]) = self.faces.get(tri_idx) else {
                continue;
            };
            let va = self.vertices[ia];
            let vb = self.vertices[ib];
            let vc = self.vertices[ic];

            // Quick parry3d Triangle RayCast pre-check / fallback + exact f64 Möller-Trumbore.
            if let Some((t, pos)) = ray_triangle_intersect_f64(local_origin, dir, va, vb, vc) {
                if t <= best_t.get() && (pos.z + offset.z) <= clip_z + 1e-4 {
                    best_t.set(t);
                    best = Some(RaycastHit {
                        position_mm: pos,
                        normal: self.face_normals[tri_idx],
                        distance_mm: t,
                        face_index: tri_idx,
                    });
                }
                continue;
            }

            let tri_f32 = Triangle::new(
                Point3::new(va.x as f32, va.y as f32, va.z as f32),
                Point3::new(vb.x as f32, vb.y as f32, vb.z as f32),
                Point3::new(vc.x as f32, vc.y as f32, vc.z as f32),
            );
            if let Some(inter) =
                tri_f32.cast_local_ray_and_get_normal(&ray_f32, best_t.get() as f32, false)
            {
                let t = f64::from(inter.time_of_impact);
                let pos = local_origin + dir * t;
                if t <= best_t.get() && (pos.z + offset.z) <= clip_z + 1e-4 {
                    best_t.set(t);
                    best = Some(RaycastHit {
                        position_mm: pos,
                        normal: self.face_normals[tri_idx],
                        distance_mm: t,
                        face_index: tri_idx,
                    });
                }
            }
        }

        best
    }
}

/// Two-sided exact `f64` Möller-Trumbore ray-triangle intersection returning `(t, hit_point)`.
fn ray_triangle_intersect_f64(
    origin: Point3<f64>,
    dir: Vector3<f64>,
    a: Point3<f64>,
    b: Point3<f64>,
    c: Point3<f64>,
) -> Option<(f64, Point3<f64>)> {
    let e1 = b - a;
    let e2 = c - a;
    let pvec = dir.cross(&e2);
    let det = e1.dot(&pvec);
    if det.abs() <= 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - a;
    let u = tvec.dot(&pvec) * inv_det;
    if !(-1e-7..=1.0 + 1e-7).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(&e1);
    let v = dir.dot(&qvec) * inv_det;
    if v < -1e-7 || u + v > 1.0 + 1e-7 {
        return None;
    }
    let t = e2.dot(&qvec) * inv_det;
    if !t.is_finite() || t < 0.0 {
        return None;
    }
    Some((t, origin + dir * t))
}

#[cfg(test)]
mod tests {
    use super::*;
    use op_rectify::generate_transtibial_limb;

    #[test]
    fn bvh_raycast_picks_surface_and_accounts_for_exploded_offset_and_z_clip() {
        let tt = generate_transtibial_limb(180.0, 54.0, 34.0, 35.0, false, true, 32, 40, 42)
            .expect("synthetic TT limb");
        let bvh = MeshPickBvh::try_new(&tt.mesh).expect("picking BVH");
        let (bmin, bmax) = tt.mesh.bounds();
        let mid_z = 0.5 * (bmin.z + bmax.z);

        // 1. Direct horizontal ray toward anterior surface (+Y -> -Y) at mid_z.
        let origin = Point3::new(0.0, 250.0, mid_z);
        let dir = Vector3::new(0.0, -1.0, 0.0);
        let hit = bvh
            .cast_ray(origin, dir, [0.0, 0.0, 0.0], None, 1000.0)
            .expect("expected direct hit on anterior surface");
        assert!((hit.position_mm.z - mid_z).abs() < 1e-2);
        assert!(hit.position_mm.y > 0.0);
        assert!(hit.normal.y > 0.5);

        // 2. Exploded view translation: shifting model by [-65, 0, 0] and aiming ray at x = -65
        //    must still return the un-offset anatomical coordinate near x = 0.
        let exploded_origin = Point3::new(-65.0, 250.0, mid_z);
        let hit_exploded = bvh
            .cast_ray(exploded_origin, dir, [-65.0, 0.0, 0.0], None, 1000.0)
            .expect("expected exploded-offset hit");
        assert!((hit_exploded.position_mm - hit.position_mm).norm() < 1e-4);

        // 3. Z-clip plane: ray aiming downward from above bmax.z at (0, 0, bmax.z + 100)
        //    hits proximal cap when unclipped, and hits interior distal wall when clipped at mid_z.
        let top_origin = Point3::new(0.0, 0.0, bmax.z + 100.0);
        let down_dir = Vector3::new(0.0, 0.0, -1.0);
        let unclipped = bvh
            .cast_ray(top_origin, down_dir, [0.0, 0.0, 0.0], None, 1000.0)
            .expect("unclipped top ray should hit");
        assert!(unclipped.position_mm.z > mid_z);

        let clipped = bvh
            .cast_ray(
                top_origin,
                down_dir,
                [0.0, 0.0, 0.0],
                Some(mid_z as f32),
                1000.0,
            )
            .expect("clipped top ray should continue to interior/distal geometry <= mid_z");
        assert!(
            clipped.position_mm.z <= mid_z + 1e-3,
            "expected clipped hit <= {mid_z}, got {}",
            clipped.position_mm.z
        );

        // 4. Ray pointing away returns None.
        assert!(bvh
            .cast_ray(origin, Vector3::new(0.0, 1.0, 0.0), [0.0; 3], None, 1000.0)
            .is_none());
    }
}
