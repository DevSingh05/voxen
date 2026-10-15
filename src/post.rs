//! The HDR target, bloom chain and tonemap (Phase 6b,
//! `docs/design/phase6b-visuals.md` §4-6; shaders in `post.wgsl`, maths
//! in `hdr.rs`).
//!
//! The world pass renders linear HDR into [`HDR_FORMAT`]. When bloom is on,
//! a 13-tap downsample chain (Karis average and soft threshold on the first
//! mip) and a tent upsample chain build mip 0 of the bloom texture; the
//! tonemap then composites it, applies Khronos PBR Neutral (shoulder only)
//! and writes the caller's sRGB view with a ±0.5-step dither. Bloom off
//! records no passes and binds a 1×1 black texture.

use crate::hdr;

/// The world pass's colour target.
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Tonemap parameters; must match `struct Post` in post.wgsl (a test
/// checks).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PostUniform {
    /// x = exposure, y = bloom composite weight (0 = off), zw = 0.
    params: [f32; 4],
}

/// Exposure (fixed: auto exposure would fight the ambient floor and break
/// determinism). `VOXEN_EXPOSURE` overrides it for debugging.
fn exposure() -> f32 {
    std::env::var("VOXEN_EXPOSURE")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0)
}

/// The bloom texture with one view per mip and the bind groups that read
/// each source (HDR, then mips 0..levels).
struct Bloom {
    _texture: wgpu::Texture,
    mips: Vec<wgpu::TextureView>,
    /// Source groups: `[0]` reads the HDR target, `[1 + i]` mip i.
    sources: Vec<wgpu::BindGroup>,
    tone: wgpu::BindGroup,
    bytes: u64,
}

pub struct Post {
    device: wgpu::Device,
    hdr: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    size: (u32, u32),
    sampler: wgpu::Sampler,
    src_layout: wgpu::BindGroupLayout,
    tone_layout: wgpu::BindGroupLayout,
    down_first: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    up: wgpu::RenderPipeline,
    tonemap: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    bloom_format: wgpu::TextureFormat,
    bloom: Option<Bloom>,
    black: wgpu::TextureView,
    tone_off: wgpu::BindGroup,
    exposure: f32,
}

/// Bloom's texture format: `Rg11b10Ufloat` (half the bandwidth; a 5-bit
/// blue mantissa is fine for a blurred glow) where renderable, else
/// `Rgba16Float`.
pub fn bloom_format(features: wgpu::Features) -> wgpu::TextureFormat {
    if features.contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE) {
        wgpu::TextureFormat::Rg11b10Ufloat
    } else {
        wgpu::TextureFormat::Rgba16Float
    }
}

fn create_hdr(device: &wgpu::Device, w: u32, h: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("hdr"),
        size: wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

impl Post {
    pub fn new(
        device: &wgpu::Device,
        output_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let tex = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let samp = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let src_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post source"),
            entries: &[tex(0), samp(1)],
        });
        let tone_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap"),
            entries: &[
                tex(2),
                tex(3),
                samp(4),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::include_wgsl!("post.wgsl"));
        let bloom_format = bloom_format(device.features());
        let pipeline = |label: &str,
                        layout: &wgpu::BindGroupLayout,
                        fs: &str,
                        format: wgpu::TextureFormat,
                        blend: Option<wgpu::BlendState>| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let add = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let down_first = pipeline(
            "bloom down first",
            &src_layout,
            "fs_down_first",
            bloom_format,
            None,
        );
        let down = pipeline("bloom down", &src_layout, "fs_down", bloom_format, None);
        let up = pipeline(
            "bloom up",
            &src_layout,
            "fs_up",
            bloom_format,
            Some(wgpu::BlendState {
                color: add,
                alpha: add,
            }),
        );
        let tonemap = pipeline("tonemap", &tone_layout, "fs_tonemap", output_format, None);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("post"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("post"),
            size: size_of::<PostUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Zero-initialised: the "no bloom" input.
        let black = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("no bloom"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let hdr = create_hdr(device, width, height);
        let hdr_view = hdr.create_view(&Default::default());
        let tone_off =
            Self::tone_group(device, &tone_layout, &hdr_view, &black, &sampler, &uniform);
        Self {
            device: device.clone(),
            hdr,
            hdr_view,
            size: (width, height),
            sampler,
            src_layout,
            tone_layout,
            down_first,
            down,
            up,
            tonemap,
            uniform,
            bloom_format,
            bloom: None,
            black,
            tone_off,
            exposure: exposure(),
        }
    }

    fn tone_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        hdr: &wgpu::TextureView,
        bloom: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        uniform: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tonemap"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(bloom),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: uniform.as_entire_binding(),
                },
            ],
        })
    }

    fn source_group(&self, view: &wgpu::TextureView) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post source"),
            layout: &self.src_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    /// Allocates the bloom chain for the current size (first frame with
    /// bloom on, or after a resize).
    fn ensure_bloom(&mut self) {
        if self.bloom.is_some() {
            return;
        }
        let sizes = hdr::mip_sizes(self.size.0, self.size.1);
        let (w, h) = sizes[0];
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bloom"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: sizes.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.bloom_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let mips: Vec<wgpu::TextureView> = (0..sizes.len() as u32)
            .map(|i| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("bloom mip"),
                    base_mip_level: i,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let mut sources = vec![self.source_group(&self.hdr_view)];
        sources.extend(mips.iter().map(|m| self.source_group(m)));
        // The tonemap reads mip 0 and does the last tent upsample from
        // mip 1 itself (one pass fewer).
        let tone_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("bloom 0-1"),
            mip_level_count: Some(sizes.len().min(2) as u32),
            ..Default::default()
        });
        let tone = Self::tone_group(
            &self.device,
            &self.tone_layout,
            &self.hdr_view,
            &tone_view,
            &self.sampler,
            &self.uniform,
        );
        let texel = self.bloom_format.block_copy_size(None).unwrap_or(8) as u64;
        let bytes = sizes
            .iter()
            .map(|&(w, h)| w as u64 * h as u64 * texel)
            .sum();
        self.bloom = Some(Bloom {
            _texture: texture,
            mips,
            sources,
            tone,
            bytes,
        });
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.size = (width, height);
        self.hdr = create_hdr(&self.device, width, height);
        self.hdr_view = self.hdr.create_view(&Default::default());
        self.tone_off = Self::tone_group(
            &self.device,
            &self.tone_layout,
            &self.hdr_view,
            &self.black,
            &self.sampler,
            &self.uniform,
        );
        self.bloom = None;
    }

    /// The world pass's colour target.
    pub fn hdr_view(&self) -> &wgpu::TextureView {
        &self.hdr_view
    }

    pub fn uniform_buffer(&self) -> &wgpu::Buffer {
        &self.uniform
    }

    /// This frame's tonemap parameters (to be staged into
    /// [`Self::uniform_buffer`]); allocates the bloom chain on first use.
    pub fn prepare(&mut self, bloom: bool, strength: f32) -> PostUniform {
        let (weight, up) = if bloom {
            self.ensure_bloom();
            let levels = self.bloom.as_ref().map_or(1, |b| b.mips.len());
            (
                strength.clamp(0.0, 1.0) * hdr::BLOOM_MAX / levels as f32,
                (levels > 1) as u32 as f32,
            )
        } else {
            (0.0, 0.0)
        };
        PostUniform {
            params: [self.exposure, weight, up, 0.0],
        }
    }

    /// Bloom mip levels this frame (0 = off).
    pub fn bloom_levels(&self, on: bool) -> u8 {
        if on {
            self.bloom.as_ref().map_or(0, |b| b.mips.len() as u8)
        } else {
            0
        }
    }

    /// Bytes held: the HDR target and the bloom chain (if allocated).
    pub fn bytes(&self) -> u64 {
        self.size.0 as u64 * self.size.1 as u64 * 8 + self.bloom.as_ref().map_or(0, |b| b.bytes)
    }

    /// Records the bloom chain (after the world pass). `ts` brackets it:
    /// the first pass's begin and the last pass's end.
    pub fn record_bloom(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ts: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let Some(b) = &self.bloom else {
            return;
        };
        let levels = b.mips.len();
        // Downsamples, then upsamples into mips levels−2 ..= 1 (the
        // tonemap does the last one).
        let total = levels + levels.saturating_sub(2);
        let mut n = 0;
        let mut pass = |encoder: &mut wgpu::CommandEncoder,
                        pipeline: &wgpu::RenderPipeline,
                        source: &wgpu::BindGroup,
                        target: &wgpu::TextureView,
                        load: wgpu::LoadOp<wgpu::Color>| {
            let timestamp_writes = ts.map(|(set, base)| wgpu::RenderPassTimestampWrites {
                query_set: set,
                beginning_of_pass_write_index: (n == 0).then_some(base),
                end_of_pass_write_index: (n + 1 == total).then_some(base + 1),
            });
            let timestamp_writes = timestamp_writes.filter(|t| {
                t.beginning_of_pass_write_index.is_some() || t.end_of_pass_write_index.is_some()
            });
            n += 1;
            let mut p = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            p.set_pipeline(pipeline);
            p.set_bind_group(0, source, &[]);
            p.draw(0..3, 0..1);
        };
        let clear = wgpu::LoadOp::Clear(wgpu::Color::BLACK);
        pass(encoder, &self.down_first, &b.sources[0], &b.mips[0], clear);
        for i in 1..levels {
            pass(encoder, &self.down, &b.sources[i], &b.mips[i], clear);
        }
        for i in (1..levels.saturating_sub(1)).rev() {
            pass(
                encoder,
                &self.up,
                &b.sources[i + 2],
                &b.mips[i],
                wgpu::LoadOp::Load,
            );
        }
    }

    /// Records the tonemap into `output` (an sRGB view). `bloom` says
    /// whether this frame's chain was recorded.
    pub fn record_tonemap(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        output: &wgpu::TextureView,
        bloom: bool,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let group = match (&self.bloom, bloom) {
            (Some(b), true) => &b.tone,
            _ => &self.tone_off,
        };
        let mut p = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tonemap"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        p.set_pipeline(&self.tonemap);
        p.set_bind_group(0, group, &[]);
        p.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wgsl_const(src: &str, name: &str) -> f32 {
        let start = src.find(&format!("const {name}: f32 = ")).expect(name) + name.len() + 14;
        src[start..start + src[start..].find(';').unwrap()]
            .parse()
            .unwrap()
    }

    #[test]
    fn post_uniform_and_constants_match_wgsl() {
        assert_eq!(size_of::<PostUniform>(), 16);
        let src = include_str!("post.wgsl");
        assert!(src.contains("struct Post {\n    // x = exposure"));
        assert_eq!(wgsl_const(src, "TONEMAP_START"), hdr::TONEMAP_START);
        assert_eq!(wgsl_const(src, "TONEMAP_DESAT"), hdr::TONEMAP_DESAT);
        assert_eq!(wgsl_const(src, "BLOOM_THRESHOLD"), hdr::BLOOM_THRESHOLD);
        assert_eq!(wgsl_const(src, "BLOOM_KNEE"), hdr::BLOOM_KNEE);
        assert_eq!(wgsl_const(src, "BLOOM_CLAMP"), hdr::BLOOM_CLAMP);
    }
}
