use std::time::{Duration, Instant};

use crate::camera::Camera;
use crate::chunk::ChunkPos;
use crate::chunk_store::{ChunkStore, Draw};
use crate::frustum::Frustum;
use crate::mesh::ChunkMesh;
use crate::texture;

pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Sky color in sRGB; converted to linear because the render target is sRGB.
const SKY_SRGB: [f64; 3] = [0.53, 0.75, 0.96];

/// Camera uniform; must match `struct Camera` in shader.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniform {
    view_proj: [f32; 16],
    cam_block: [i32; 4],
}

/// What one `render` call drew, for stats and benchmarks.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameInfo {
    pub visible_chunks: u32,
    pub draw_calls: u32,
    pub quads: u64,
    /// CPU time spent frustum/face culling and building the draw list.
    pub cull_time: Duration,
}

/// Device request for the renderer: raises the storage-buffer limits to what
/// the adapter supports (the chunk pool is one big storage buffer) and asks
/// for `TIMESTAMP_QUERY` only when wanted *and* available.
pub fn device_descriptor(
    adapter: &wgpu::Adapter,
    timestamps: bool,
) -> wgpu::DeviceDescriptor<'static> {
    let al = adapter.limits();
    let wanted = if timestamps {
        wgpu::Features::TIMESTAMP_QUERY
    } else {
        wgpu::Features::empty()
    };
    wgpu::DeviceDescriptor {
        label: Some("voxen"),
        required_features: adapter.features() & wanted,
        required_limits: wgpu::Limits {
            max_storage_buffer_binding_size: al.max_storage_buffer_binding_size,
            max_buffer_size: al.max_buffer_size,
            ..wgpu::Limits::default()
        },
        ..Default::default()
    }
}

/// Owns all GPU resources for drawing the world. Independent of any window,
/// so the same code renders on screen, in headless screenshots and benches.
pub struct Renderer {
    pipeline: wgpu::RenderPipeline,
    camera_buffer: wgpu::Buffer,
    texture_bind_group: wgpu::BindGroup,
    depth_view: wgpu::TextureView,
    size: (u32, u32),
    chunks: ChunkStore,
    /// Reused every frame to avoid a per-frame allocation.
    draws: Vec<Draw>,
}

impl Renderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera"),
            size: size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let chunk_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("chunks"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage(1),
                storage(2),
            ],
        });
        let chunks = ChunkStore::new(device, &chunk_layout, &camera_buffer);

        let (texture_view, sampler) = texture::create_block_textures(device, queue);
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("block textures"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let texture_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("block textures"),
            layout: &texture_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blocks"),
            bind_group_layouts: &[Some(&chunk_layout), Some(&texture_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blocks"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                // Vertex pulling: quads are read from a storage buffer.
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                // Reversed-Z: nearer fragments have *greater* depth.
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        Self {
            pipeline,
            camera_buffer,
            texture_bind_group,
            depth_view: create_depth_view(device, width, height),
            size: (width, height),
            chunks,
            draws: Vec::new(),
        }
    }

    pub fn aspect(&self) -> f32 {
        self.size.0 as f32 / self.size.1.max(1) as f32
    }

    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        self.size = (width, height);
        self.depth_view = create_depth_view(device, width, height);
    }

    /// Uploads (or replaces) one chunk's mesh. See [`ChunkStore::upsert`].
    pub fn upsert_chunk(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &ChunkMesh,
    ) -> bool {
        self.chunks.upsert(device, queue, mesh)
    }

    /// Unloads a chunk's mesh. See [`ChunkStore::remove`].
    #[allow(dead_code, reason = "Phase 3 unloads chunks")]
    pub fn remove_chunk(&mut self, pos: ChunkPos) -> bool {
        self.chunks.remove(pos)
    }

    pub fn chunk_store(&self) -> &ChunkStore {
        &self.chunks
    }

    /// Culls chunks against `camera` and records the world pass into
    /// `encoder`. `timestamps` optionally brackets the pass with GPU queries.
    pub fn render(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        camera: &Camera,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> FrameInfo {
        let cull_start = Instant::now();
        let (view_proj, cam_block) = camera.relative_view_proj(self.aspect());
        let frustum = Frustum::from_view_proj(view_proj);
        let cam_frac = camera.pos - cam_block.as_vec3();
        self.draws.clear();
        self.chunks
            .collect_draws(&frustum, cam_block, cam_frac, &mut self.draws);
        let info = FrameInfo {
            draw_calls: self.draws.len() as u32,
            quads: self
                .draws
                .iter()
                .map(|d| (d.indices.len() / 6) as u64)
                .sum(),
            visible_chunks: count_slots(&self.draws),
            cull_time: cull_start.elapsed(),
        };

        let uniform = CameraUniform {
            view_proj: view_proj.to_cols_array(),
            cam_block: cam_block.extend(0).to_array(),
        };
        queue.write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&uniform));

        let [r, g, b] = SKY_SRGB.map(srgb_to_linear);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("world"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a: 1.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: timestamps,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        if !self.draws.is_empty() {
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, self.chunks.bind_group(), &[]);
            pass.set_bind_group(1, &self.texture_bind_group, &[]);
            pass.set_index_buffer(
                self.chunks.index_buffer().slice(..),
                wgpu::IndexFormat::Uint32,
            );
            for d in &self.draws {
                // base_vertex stays 0: the shader adds the chunk's pool offset
                // itself, so this maps 1:1 onto indirect draws later.
                pass.draw_indexed(d.indices.clone(), 0, d.slot..d.slot + 1);
            }
        }
        info
    }
}

/// Distinct chunks in a draw list (draws of one chunk are adjacent).
fn count_slots(draws: &[Draw]) -> u32 {
    let mut n = 0;
    let mut last = None;
    for d in draws {
        if last != Some(d.slot) {
            n += 1;
            last = Some(d.slot);
        }
    }
    n
}

fn create_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}
