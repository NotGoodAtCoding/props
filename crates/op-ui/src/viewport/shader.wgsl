// WebGL2-compatible clinical 3D mesh + heatmap shader for O&P liner & rigid socket preview.
// Uses only indexed vertex attributes (position, normal, scalar, part_id) and a 16-byte-aligned
// uniform block (no compute shaders or storage buffers).

struct ViewportUniforms {
    view_proj: mat4x4<f32>,
    // xyz = world translation offset (mm) for exploded/side-by-side view, w = reserved
    model_offset: vec4<f32>,
    // x = z_clip_mm, y = clip_enabled (0 or 1), z = heatmap_mode (0..4), w = slice_band_mm
    clip_params: vec4<f32>,
    // xyz = normalized key light direction, w = ambient strength
    light_dir: vec4<f32>,
    // xyz = camera world eye (mm), w = heatmap_enabled (0 or 1)
    camera_pos: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: ViewportUniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) scalar: f32,
    @location(3) part_id: f32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) scalar: f32,
    @location(3) part_id: f32,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let world = in.position + u.model_offset.xyz;
    out.clip_position = u.view_proj * vec4<f32>(world, 1.0);
    out.world_pos = world;
    out.world_normal = in.normal;
    out.scalar = in.scalar;
    out.part_id = in.part_id;
    return out;
}

fn ramp4(t: f32, c0: vec3<f32>, c1: vec3<f32>, c2: vec3<f32>, c3: vec3<f32>) -> vec3<f32> {
    let x = clamp(t, 0.0, 1.0);
    if (x < 0.3333333) {
        return mix(c0, c1, x * 3.0);
    } else if (x < 0.6666667) {
        return mix(c1, c2, (x - 0.3333333) * 3.0);
    } else {
        return mix(c2, c3, (x - 0.6666667) * 3.0);
    }
}

fn heatmap_color(scalar: f32, mode: i32) -> vec3<f32> {
    if (mode == 0) {
        // 0: Contact / Heuristic Pressure (cool slate -> teal -> amber -> crimson)
        return ramp4(
            scalar,
            vec3<f32>(0.16, 0.36, 0.72),
            vec3<f32>(0.14, 0.72, 0.68),
            vec3<f32>(0.96, 0.75, 0.18),
            vec3<f32>(0.88, 0.18, 0.16),
        );
    } else if (mode == 1) {
        // 1: Lattice Density (deep indigo -> teal -> emerald -> bright gold)
        return ramp4(
            scalar,
            vec3<f32>(0.24, 0.13, 0.45),
            vec3<f32>(0.13, 0.52, 0.56),
            vec3<f32>(0.28, 0.76, 0.42),
            vec3<f32>(0.97, 0.87, 0.24),
        );
    } else if (mode == 2) {
        // 2: Airflow Porosity (dense slate -> cerulean -> bright mint-cyan)
        return ramp4(
            scalar,
            vec3<f32>(0.18, 0.22, 0.30),
            vec3<f32>(0.15, 0.48, 0.78),
            vec3<f32>(0.18, 0.78, 0.78),
            vec3<f32>(0.68, 0.96, 0.78),
        );
    } else if (mode == 3) {
        // 3: Socket / Liner Clearance (tight contact red-orange -> nominal green -> wide gap cobalt)
        return ramp4(
            scalar,
            vec3<f32>(0.90, 0.24, 0.18),
            vec3<f32>(0.20, 0.80, 0.48),
            vec3<f32>(0.18, 0.58, 0.88),
            vec3<f32>(0.14, 0.24, 0.62),
        );
    } else {
        // 4: Longitudinal Atrophy Diff (Blue -5 mm -> White 0 mm -> Red +5 mm)
        let t = clamp(scalar, 0.0, 1.0);
        let blue = vec3<f32>(0.10, 0.36, 0.86);
        let white = vec3<f32>(0.96, 0.96, 0.97);
        let red = vec3<f32>(0.88, 0.18, 0.18);
        if (t < 0.5) {
            return mix(blue, white, t * 2.0);
        } else {
            return mix(white, red, (t - 0.5) * 2.0);
        }
    }
}

@fragment
fn fs_main(
    in: VertexOutput,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    if (u.clip_params.y > 0.5 && in.world_pos.z > u.clip_params.x) {
        discard;
    }

    let n_len = length(in.world_normal);
    var n = select(vec3<f32>(0.0, 0.0, 1.0), in.world_normal / n_len, n_len > 1e-6);
    if (!front_facing) {
        n = -n;
    }

    let key_dir = normalize(u.light_dir.xyz);
    let fill_dir = normalize(vec3<f32>(-key_dir.x, -key_dir.y, 0.35));
    let v_vec = u.camera_pos.xyz - in.world_pos;
    let v_len = length(v_vec);
    let view_dir = select(vec3<f32>(0.0, 1.0, 0.0), v_vec / v_len, v_len > 1e-6);

    let diff_key = max(dot(n, key_dir), 0.0);
    let diff_fill = max(dot(n, fill_dir), 0.0) * 0.35;
    let half_vec = normalize(key_dir + view_dir);
    let spec = pow(max(dot(n, half_vec), 0.0), 28.0) * 0.18;
    let fresnel = pow(1.0 - max(dot(n, view_dir), 0.0), 3.0) * 0.14;

    let mode = i32(u.clip_params.z + 0.5);
    var base_color: vec3<f32>;
    if (u.camera_pos.w > 0.5) {
        base_color = heatmap_color(in.scalar, mode);
    } else {
        base_color = vec3<f32>(0.62, 0.72, 0.80);
    }

    // Visually distinguish the Rigid Outer Socket (part_id > 0.5) in non-clearance modes.
    if (in.part_id > 0.5 && mode != 3) {
        let socket_tint = vec3<f32>(0.48, 0.60, 0.76);
        base_color = mix(base_color, socket_tint, 0.55);
    }

    // Subtle darkening on cut-open backfaces so internal lattice cavities read clearly.
    let face_shade = select(0.74, 1.0, front_facing);
    let lighting = u.light_dir.w + diff_key * 0.74 + diff_fill;
    var color = base_color * lighting * face_shade + vec3<f32>(spec + fresnel);

    // Highlight the active Z-slice cut plane edge.
    if (u.clip_params.y > 0.5) {
        let dist_to_slice = abs(in.world_pos.z - u.clip_params.x);
        let band = max(u.clip_params.w, 0.25);
        if (dist_to_slice < band) {
            let rim = 1.0 - (dist_to_slice / band);
            color = mix(color, vec3<f32>(1.0, 0.90, 0.35), 0.65 * rim);
        }
    }

    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
