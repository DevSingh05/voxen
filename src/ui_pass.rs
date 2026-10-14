//! The UI render pass: draws a [`UiBatch`](crate::ui::UiBatch)'s quads over
//! the finished world image. One storage buffer of [`UiQuad`]s per frame
//! (one `write_buffer`), vertex pulling, and two pipelines: alpha blending,
//! and inversion (`1 − dst`) for the crosshair. Everything is created at
//! startup (no first-use hitch). See `docs/design/phase4-player.md` §7.

use crate::renderer::Renderer;
use crate::ui::font;
use crate::ui::{UiQuad, UiRun};

/// Quads the buffer holds before it has to grow (384 KiB).
const INITIAL_QUADS: u64 = 8192;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct UiUniform {
    screen: [f32; 4],
    flags: [f32; 4],
}

pub struct UiRenderer {
    alpha: wgpu::RenderPipeline,
    invert: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    quads: wgpu::Buffer,
    capacity: u64,
    layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    font_view: wgpu::TextureView,
    block_view: wgpu::TextureView,
    block_sampler: wgpu::Sampler,
    count: u32,
    /// Pipeline runs over the uploaded quads, in draw order.
    runs: Vec<UiRun>,
    /// The target is an sRGB view (no gamma view on this backend): colours
    /// are linearised in the shader and the crosshair can't invert.
    srgb_target: bool,
}

impl UiRenderer {
    /// `format` is the view format the UI pass renders to: the gamma
    /// (non-sRGB) variant of the target when available.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        renderer: &Renderer,
    ) -> Self {
        let srgb_target = format.is_srgb();
        let font_view = create_font_atlas(device, queue);
        let (bv, bs) = renderer.block_textures();
        let (block_view, block_sampler) = (bv.clone(), bs.clone());
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui uniform"),
            size: size_of::<UiUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let quads = quad_buffer(device, INITIAL_QUADS);
        let texture = |binding, dim| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float {
                    filterable: binding == 3,
                },
                view_dimension: dim,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ui"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                texture(2, wgpu::TextureViewDimension::D2),
                texture(3, wgpu::TextureViewDimension::D2Array),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::include_wgsl!("ui.wgsl"));
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ui"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let make = |label: &str, blend: wgpu::BlendState| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_ui"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_ui"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let alpha = make("ui alpha", wgpu::BlendState::ALPHA_BLENDING);
        // out = src · (1 − dst) + dst · (1 − src); with white src: 1 − dst.
        let invert = make(
            "ui invert",
            wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::OneMinusDst,
                    dst_factor: wgpu::BlendFactor::OneMinusSrc,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            },
        );
        let bind_group = make_bind_group(
            device,
            &layout,
            &uniform,
            &quads,
            &font_view,
            &block_view,
            &block_sampler,
        );
        if srgb_target {
            log::warn!("no gamma view for the UI: colours linearised, crosshair not inverting");
        }
        Self {
            alpha,
            invert,
            uniform,
            quads,
            capacity: INITIAL_QUADS,
            layout,
            bind_group,
            font_view,
            block_view,
            block_sampler,
            count: 0,
            runs: Vec::new(),
            srgb_target,
        }
    }

    /// Whether the crosshair can invert (a gamma view is available).
    pub fn can_invert(&self) -> bool {
        !self.srgb_target
    }

    /// Uploads this frame's quads, drawn as `runs` (alpha-blended or
    /// inverting) in order, for a `width × height` target.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        quads: &[UiQuad],
        runs: &[UiRun],
        width: u32,
        height: u32,
    ) {
        let (w, h) = (width.max(1) as f32, height.max(1) as f32);
        let u = UiUniform {
            screen: [w, h, 1.0 / w, 1.0 / h],
            flags: [self.srgb_target as u32 as f32, 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        if quads.len() as u64 > self.capacity {
            self.capacity = (quads.len() as u64).next_power_of_two();
            log::warn!("UI quad buffer grew to {} quads", self.capacity);
            self.quads = quad_buffer(device, self.capacity);
            self.bind_group = make_bind_group(
                device,
                &self.layout,
                &self.uniform,
                &self.quads,
                &self.font_view,
                &self.block_view,
                &self.block_sampler,
            );
        }
        if !quads.is_empty() {
            queue.write_buffer(&self.quads, 0, bytemuck::cast_slice(quads));
        }
        self.count = quads.len() as u32;
        self.runs.clear();
        self.runs.extend_from_slice(runs);
    }

    /// Records the UI pass over `target` (loads, no depth).
    pub fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ui"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timestamps,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if self.count == 0 {
            return;
        }
        pass.set_bind_group(0, &self.bind_group, &[]);
        let mut start = 0;
        for r in &self.runs {
            let end = r.end.min(self.count);
            if end > start {
                pass.set_pipeline(if r.invert { &self.invert } else { &self.alpha });
                pass.draw(0..6, start..end);
            }
            start = end;
        }
    }
}

fn quad_buffer(device: &wgpu::Device, quads: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ui quads"),
        size: quads * size_of::<UiQuad>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_font_atlas(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let size = wgpu::Extent3d {
        width: font::ATLAS_W,
        height: font::ATLAS_H,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("font atlas"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        texture.as_image_copy(),
        &font::atlas(),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(font::ATLAS_W),
            rows_per_image: Some(font::ATLAS_H),
        },
        size,
    );
    texture.create_view(&Default::default())
}

#[allow(clippy::too_many_arguments)]
fn make_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    quads: &wgpu::Buffer,
    font: &wgpu::TextureView,
    blocks: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ui"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: quads.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(font),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(blocks),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn ui_uniform_is_two_vec4s() {
        assert_eq!(size_of::<super::UiUniform>(), 32);
        assert!(include_str!("ui.wgsl").contains("struct Ui {\n    // (width"));
    }
}
