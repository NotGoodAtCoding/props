//! WebGL2-compatible `egui_wgpu::CallbackTrait` rendering pipeline using indexed
//! vertex/normal/scalar attribute buffers (no compute shaders or storage buffers).

use std::num::NonZeroU64;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use eframe::egui_wgpu::{self, CallbackResources, CallbackTrait, ScreenDescriptor};
use eframe::epaint::PaintCallbackInfo;
use eframe::wgpu;
use eframe::wgpu::util::DeviceExt as _;

/// Depth buffer bit depth requested from `eframe` across native and WASM.
pub const VIEWPORT_DEPTH_BUFFER_BITS: u8 = 24;

/// Depth-stencil texture format matching [`VIEWPORT_DEPTH_BUFFER_BITS`].
pub const VIEWPORT_DEPTH_FORMAT: Option<wgpu::TextureFormat> =
    Some(wgpu::TextureFormat::Depth24Plus);

/// Per-vertex GPU payload (`32 bytes`, 16-byte/4-byte aligned, WebGL2 vertex attributes `0..=3`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub scalar: f32,
    /// `0.0` = anatomical limb / TPU liner, `1.0` = rigid outer socket.
    pub part_id: f32,
}

/// 16-byte-aligned (`std140`-compatible) uniform buffer matching `ViewportUniforms` in `shader.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ViewportUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub model_offset: [f32; 4],
    pub clip_params: [f32; 4],
    pub light_dir: [f32; 4],
    pub camera_pos: [f32; 4],
}

/// CPU-side indexed triangle buffers ready for upload to GPU vertex/index buffers.
#[derive(Debug, Clone)]
pub struct MeshRenderData {
    pub vertices: Vec<MeshVertex>,
    pub indices: Arc<Vec<u32>>,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub geom_revision: u64,
    pub revision: u64,
}

struct GpuMeshSlot {
    vertex_buffer: Option<wgpu::Buffer>,
    index_buffer: Option<wgpu::Buffer>,
    index_count: u32,
    visible: bool,
    uploaded_geom_revision: Option<u64>,
    uploaded_revision: Option<u64>,
    uploaded_vertex_count: usize,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl GpuMeshSlot {
    fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        label: &str,
    ) -> Self {
        let initial = ViewportUniforms {
            view_proj: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            model_offset: [0.0; 4],
            clip_params: [0.0; 4],
            light_dir: [0.45, 0.55, 0.70, 0.28],
            camera_pos: [0.0, 0.0, 300.0, 1.0],
        };
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_uniforms")),
            contents: bytemuck::bytes_of(&initial),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}_bind_group")),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        Self {
            vertex_buffer: None,
            index_buffer: None,
            index_count: 0,
            visible: false,
            uploaded_geom_revision: None,
            uploaded_revision: None,
            uploaded_vertex_count: 0,
            uniform_buffer,
            bind_group,
        }
    }

    fn sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: Option<&MeshRenderData>,
        uniforms: &ViewportUniforms,
        label: &str,
    ) {
        let Some(mesh) = data else {
            self.visible = false;
            return;
        };
        if mesh.indices.is_empty() || mesh.vertices.is_empty() {
            self.visible = false;
            return;
        }
        self.visible = true;
        self.index_count = mesh.indices.len() as u32;

        if self.uploaded_geom_revision != Some(mesh.geom_revision) || self.index_buffer.is_none() {
            self.index_buffer = Some(device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("{label}_indices")),
                    contents: bytemuck::cast_slice(&mesh.indices),
                    usage: wgpu::BufferUsages::INDEX,
                },
            ));
            self.uploaded_geom_revision = Some(mesh.geom_revision);
        }

        if self.uploaded_revision != Some(mesh.revision) || self.vertex_buffer.is_none() {
            if let Some(ref vb) = self.vertex_buffer {
                if self.uploaded_vertex_count == mesh.vertices.len() {
                    queue.write_buffer(vb, 0, bytemuck::cast_slice(&mesh.vertices));
                } else {
                    self.vertex_buffer = Some(device.create_buffer_init(
                        &wgpu::util::BufferInitDescriptor {
                            label: Some(&format!("{label}_vertices")),
                            contents: bytemuck::cast_slice(&mesh.vertices),
                            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        },
                    ));
                    self.uploaded_vertex_count = mesh.vertices.len();
                }
            } else {
                self.vertex_buffer = Some(device.create_buffer_init(
                    &wgpu::util::BufferInitDescriptor {
                        label: Some(&format!("{label}_vertices")),
                        contents: bytemuck::cast_slice(&mesh.vertices),
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    },
                ));
                self.uploaded_vertex_count = mesh.vertices.len();
            }
            self.uploaded_revision = Some(mesh.revision);
        }
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(uniforms));
    }
}

/// Persistent GPU render pipeline and mesh slots stored in `egui_wgpu::CallbackResources`.
pub struct ViewportGpuResources {
    pipeline: wgpu::RenderPipeline,
    primary_slot: GpuMeshSlot,
    socket_slot: GpuMeshSlot,
}

impl ViewportGpuResources {
    /// Compiles `shader.wgsl` and creates the WebGL2-safe indexed `RenderPipeline`.
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        depth_format: Option<wgpu::TextureFormat>,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("op_ui_viewport_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("op_ui_viewport_bind_group_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<ViewportUniforms>() as u64),
                },
                count: None,
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("op_ui_viewport_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<MeshVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3,
                1 => Float32x3,
                2 => Float32,
                3 => Float32,
            ],
        };

        let depth_stencil = depth_format.map(|format| wgpu::DepthStencilState {
            format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("op_ui_viewport_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(vertex_layout)],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil,
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let primary_slot = GpuMeshSlot::new(device, &bind_group_layout, "op_ui_primary");
        let socket_slot = GpuMeshSlot::new(device, &bind_group_layout, "op_ui_socket");

        Self {
            pipeline,
            primary_slot,
            socket_slot,
        }
    }
}

/// Registers [`ViewportGpuResources`] inside `egui_wgpu::Renderer::callback_resources` at startup.
pub fn init_gpu_resources(render_state: &egui_wgpu::RenderState) {
    let resources = ViewportGpuResources::new(
        &render_state.device,
        render_state.target_format,
        VIEWPORT_DEPTH_FORMAT,
    );
    render_state
        .renderer
        .write()
        .callback_resources
        .insert(resources);
}

/// Per-frame `egui_wgpu::CallbackTrait` payload drawing the 3D clinical mesh(es).
#[derive(Clone)]
pub struct ViewportCallback {
    pub target_format: wgpu::TextureFormat,
    pub depth_format: Option<wgpu::TextureFormat>,
    pub view_proj: [[f32; 4]; 4],
    pub camera_eye: [f32; 3],
    pub z_clip_mm: f32,
    pub z_clip_enabled: bool,
    pub heatmap_mode: u32,
    pub heatmap_enabled: bool,
    pub primary: Option<(Arc<MeshRenderData>, [f32; 3])>,
    pub socket: Option<(Arc<MeshRenderData>, [f32; 3])>,
}

impl ViewportCallback {
    fn build_uniforms(&self, model_offset: [f32; 3]) -> ViewportUniforms {
        // Normalize directional key light from anterior-superior-right.
        let lx = 0.45_f32;
        let ly = 0.62_f32;
        let lz = 0.64_f32;
        let inv = 1.0 / (lx * lx + ly * ly + lz * lz).sqrt();
        ViewportUniforms {
            view_proj: self.view_proj,
            model_offset: [model_offset[0], model_offset[1], model_offset[2], 0.0],
            clip_params: [
                self.z_clip_mm,
                if self.z_clip_enabled { 1.0 } else { 0.0 },
                self.heatmap_mode as f32,
                0.85,
            ],
            light_dir: [lx * inv, ly * inv, lz * inv, 0.28],
            camera_pos: [
                self.camera_eye[0],
                self.camera_eye[1],
                self.camera_eye[2],
                if self.heatmap_enabled { 1.0 } else { 0.0 },
            ],
        }
    }
}

impl CallbackTrait for ViewportCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if callback_resources.get::<ViewportGpuResources>().is_none() {
            callback_resources.insert(ViewportGpuResources::new(
                device,
                self.target_format,
                self.depth_format,
            ));
        }
        let Some(res) = callback_resources.get_mut::<ViewportGpuResources>() else {
            return Vec::new();
        };

        let (primary_mesh, primary_offset) = match &self.primary {
            Some((m, off)) => (Some(m.as_ref()), *off),
            None => (None, [0.0; 3]),
        };
        let primary_uniforms = self.build_uniforms(primary_offset);
        res.primary_slot
            .sync(device, queue, primary_mesh, &primary_uniforms, "primary");

        let (socket_mesh, socket_offset) = match &self.socket {
            Some((m, off)) => (Some(m.as_ref()), *off),
            None => (None, [0.0; 3]),
        };
        let socket_uniforms = self.build_uniforms(socket_offset);
        res.socket_slot
            .sync(device, queue, socket_mesh, &socket_uniforms, "socket");

        Vec::new()
    }

    fn paint(
        &self,
        info: PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &CallbackResources,
    ) {
        let Some(res) = callback_resources.get::<ViewportGpuResources>() else {
            return;
        };

        let clip_px = info.clip_rect_in_pixels();
        if clip_px.width_px <= 0 || clip_px.height_px <= 0 {
            return;
        }
        render_pass.set_scissor_rect(
            clip_px.left_px.max(0) as u32,
            clip_px.top_px.max(0) as u32,
            clip_px.width_px.max(0) as u32,
            clip_px.height_px.max(0) as u32,
        );
        render_pass.set_pipeline(&res.pipeline);

        for slot in [&res.primary_slot, &res.socket_slot] {
            if !slot.visible || slot.index_count == 0 {
                continue;
            }
            if let (Some(vb), Some(ib)) = (&slot.vertex_buffer, &slot.index_buffer) {
                render_pass.set_bind_group(0, &slot.bind_group, &[]);
                render_pass.set_vertex_buffer(0, vb.slice(..));
                render_pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                render_pass.draw_indexed(0..slot.index_count, 0, 0..1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_and_uniform_layouts_match_webgl2_alignment() {
        assert_eq!(std::mem::size_of::<MeshVertex>(), 32);
        assert_eq!(std::mem::size_of::<ViewportUniforms>(), 128);
        assert_eq!(std::mem::size_of::<ViewportUniforms>() % 16, 0);
    }

    #[test]
    fn mesh_render_data_shares_indices_arc_across_scalar_revisions() {
        let indices = Arc::new(vec![0_u32, 1, 2]);
        let v = MeshVertex {
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            scalar: 0.5,
            part_id: 0.0,
        };
        let d1 = MeshRenderData {
            vertices: vec![v; 3],
            indices: Arc::clone(&indices),
            bounds_min: [0.0; 3],
            bounds_max: [1.0; 3],
            geom_revision: 1,
            revision: 1,
        };
        let d2 = MeshRenderData {
            vertices: vec![v; 3],
            indices: Arc::clone(&d1.indices),
            bounds_min: d1.bounds_min,
            bounds_max: d1.bounds_max,
            geom_revision: d1.geom_revision,
            revision: 2,
        };
        assert_eq!(d1.geom_revision, d2.geom_revision);
        assert_ne!(d1.revision, d2.revision);
        assert!(Arc::ptr_eq(&d1.indices, &d2.indices));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn shader_wgsl_validates_with_naga_and_is_webgl2_compatible() {
        let source = include_str!("shader.wgsl");
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|err| panic!("WGSL parse failed: {}", err.emit_to_string(source)));

        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|err| panic!("Naga validation failed: {err:?}"));

        // Confirm vertex & fragment entry points exist and no storage/compute resources are used.
        assert!(module
            .entry_points
            .iter()
            .any(|ep| ep.name == "vs_main" && ep.stage == naga::ShaderStage::Vertex));
        assert!(module
            .entry_points
            .iter()
            .any(|ep| ep.name == "fs_main" && ep.stage == naga::ShaderStage::Fragment));
        assert!(!module
            .entry_points
            .iter()
            .any(|ep| ep.stage == naga::ShaderStage::Compute));
        for (_h, gv) in module.global_variables.iter() {
            assert_ne!(
                gv.space,
                naga::AddressSpace::Storage {
                    access: naga::StorageAccess::LOAD
                }
            );
            assert_ne!(
                gv.space,
                naga::AddressSpace::Storage {
                    access: naga::StorageAccess::LOAD | naga::StorageAccess::STORE
                }
            );
            assert_eq!(gv.space, naga::AddressSpace::Uniform);
        }
    }
}
