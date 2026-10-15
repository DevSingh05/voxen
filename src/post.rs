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

/// One step of the bloom chain: a full-screen draw (fragment chain) or a
/// dispatch (compute chain) writing `target` from its bind group.
struct Step {
    pipeline: Kind,
    group: wgpu::BindGroup,
    target: wgpu::TextureView,
    size: (u32, u32),
}

#[derive(Clone, Copy)]
enum Kind {
    First,
    Down,
    Up,
}

/// The bloom chain for one output size: the downsample texture `D` (mips
/// 0..L), the upsample texture `U` (`U_i = D_i + tent(U_{i+1})` for i in
/// L−2 ..= 1; separate so no step reads the subresource it writes, which
/// the compute chain can't), the steps in order and the tonemap's group.
struct Bloom {
    _textures: Vec<wgpu::Texture>,
    levels: usize,
    steps: Vec<Step>,
    tone: wgpu::BindGroup,
    bytes: u64,
}

/// How the bloom chain runs. Every render pass costs frame-thread time
/// (wgpu and the Metal driver encode per pass: ~50 µs each on the M5 Pro),
/// so where compute shaders exist the whole chain is one compute pass of
/// dispatches; the fragment chain (one render pass per step) is the
/// fallback. Same textures and maths, so the outputs match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BloomChain {
    Compute,
    Fragment,
}

impl BloomChain {
    /// Compute when the device has compute shaders (downlevel GL devices
    /// report zero invocations); `VOXEN_BLOOM_FRAGMENT=1` forces the
    /// fallback (debugging, A/B).
    pub fn for_device(device: &wgpu::Device) -> Self {
        let forced = std::env::var("VOXEN_BLOOM_FRAGMENT").is_ok_and(|v| v == "1");
        if !forced && device.limits().max_compute_invocations_per_workgroup >= 64 {
            Self::Compute
        } else {
            Self::Fragment
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Fragment => "fragment",
        }
    }
}

pub struct Post {
    device: wgpu::Device,
    hdr: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    size: (u32, u32),
    sampler: wgpu::Sampler,
    src_layout: wgpu::BindGroupLayout,
    tone_layout: wgpu::BindGroupLayout,
    chain: BloomChain,
    /// First, down, up: render pipelines (fragment chain) …
    frag: [Option<wgpu::RenderPipeline>; 3],
    /// … or compute pipelines (compute chain).
    comp: [Option<wgpu::ComputePipeline>; 3],
    tonemap: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    bloom: Option<Bloom>,
    black: wgpu::TextureView,
    tone_off: wgpu::BindGroup,
    exposure: f32,
}

/// Bloom's texture format: `Rgba16Float` (renderable and a storage format
/// everywhere; `Rg11b10Ufloat` has no storage binding in core WebGPU).
pub const BLOOM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Compute workgroup edge (8×8 invocations; `@workgroup_size` in post.wgsl).
const GROUP: u32 = 8;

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
        let chain = BloomChain::for_device(device);
        let stages = match chain {
            BloomChain::Compute => wgpu::ShaderStages::COMPUTE,
            BloomChain::Fragment => wgpu::ShaderStages::FRAGMENT,
        };
        let tex = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let samp = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        // Bloom steps: source (bilinear), base (exact texels; the up
        // steps' own downsample) and, for compute, the storage target.
        let mut src_entries = vec![tex(0, stages), samp(1, stages), tex(6, stages)];
        if chain == BloomChain::Compute {
            src_entries.push(wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: BLOOM_FORMAT,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            });
        }
        let src_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom step"),
            entries: &src_entries,
        });
        let frag = wgpu::ShaderStages::FRAGMENT;
        let tone_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap"),
            entries: &[
                tex(2, frag),
                tex(3, frag),
                samp(4, frag),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: frag,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex(8, frag),
            ],
        });
        let shader = device.create_shader_module(wgpu::include_wgsl!("post.wgsl"));
        let render =
            |label: &str, layout: &wgpu::BindGroupLayout, fs: &str, format: wgpu::TextureFormat| {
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
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };
        let names = [
            ("bloom first", "first"),
            ("bloom down", "down"),
            ("bloom up", "up"),
        ];
        let (frag_pipes, comp_pipes) = match chain {
            BloomChain::Fragment => (
                names.map(|(l, e)| Some(render(l, &src_layout, &format!("fs_{e}"), BLOOM_FORMAT))),
                [None, None, None],
            ),
            BloomChain::Compute => {
                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("bloom"),
                    bind_group_layouts: &[Some(&src_layout)],
                    immediate_size: 0,
                });
                (
                    [None, None, None],
                    names.map(|(l, e)| {
                        Some(
                            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                                label: Some(l),
                                layout: Some(&pl),
                                module: &shader,
                                entry_point: Some(&format!("cs_{e}")),
                                compilation_options: Default::default(),
                                cache: None,
                            }),
                        )
                    }),
                )
            }
        };
        let tonemap = render("tonemap", &tone_layout, "fs_tonemap", output_format);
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
        let tone_off = Self::tone_group(
            device,
            &tone_layout,
            [&hdr_view, &black, &black],
            &sampler,
            &uniform,
        );
        Self {
            device: device.clone(),
            hdr,
            hdr_view,
            size: (width, height),
            sampler,
            src_layout,
            tone_layout,
            chain,
            frag: frag_pipes,
            comp: comp_pipes,
            tonemap,
            uniform,
            bloom: None,
            black,
            tone_off,
            exposure: exposure(),
        }
    }

    /// The tonemap's group: `views` = HDR target, bloom D_0, and the
    /// last upsample's source (U_1, D_1 with two levels, else black).
    fn tone_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        views: [&wgpu::TextureView; 3],
        sampler: &wgpu::Sampler,
        uniform: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tonemap"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(views[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(views[2]),
                },
            ],
        })
    }

    /// A step's group: bilinear `src`, exact `base`, storage `dst`
    /// (compute chain only).
    fn step_group(
        &self,
        src: &wgpu::TextureView,
        base: &wgpu::TextureView,
        dst: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(src),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&self.sampler),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(base),
            },
        ];
        if self.chain == BloomChain::Compute {
            entries.push(wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(dst),
            });
        }
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom step"),
            layout: &self.src_layout,
            entries: &entries,
        })
    }

    fn chain_texture(&self, label: &str, size: (u32, u32), mips: usize) -> wgpu::Texture {
        let target = match self.chain {
            BloomChain::Compute => wgpu::TextureUsages::STORAGE_BINDING,
            BloomChain::Fragment => wgpu::TextureUsages::RENDER_ATTACHMENT,
        };
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: mips as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: BLOOM_FORMAT,
            usage: target | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    }

    /// Allocates the bloom chain for the current size (first frame with
    /// bloom on, or after a resize).
    fn ensure_bloom(&mut self) {
        if self.bloom.is_some() {
            return;
        }
        let sizes = hdr::mip_sizes(self.size.0, self.size.1);
        let levels = sizes.len();
        let mip_views = |t: &wgpu::Texture, n: usize| -> Vec<wgpu::TextureView> {
            (0..n as u32)
                .map(|i| {
                    t.create_view(&wgpu::TextureViewDescriptor {
                        label: Some("bloom mip"),
                        base_mip_level: i,
                        mip_level_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect()
        };
        let down = self.chain_texture("bloom down", sizes[0], levels);
        let d = mip_views(&down, levels);
        let mut textures = vec![down];
        // U_i lives at the up texture's mip i − 1.
        let ups = levels.saturating_sub(2);
        let u = if ups > 0 {
            let up = self.chain_texture("bloom up", sizes[1], ups);
            let v = mip_views(&up, ups);
            textures.push(up);
            v
        } else {
            Vec::new()
        };
        let mut steps = Vec::with_capacity(levels + ups);
        let step =
            |kind: Kind, src: &wgpu::TextureView, base, i: usize, dst: &wgpu::TextureView| Step {
                pipeline: kind,
                group: self.step_group(src, base, dst),
                target: dst.clone(),
                size: sizes[i],
            };
        steps.push(step(Kind::First, &self.hdr_view, &self.hdr_view, 0, &d[0]));
        for i in 1..levels {
            steps.push(step(Kind::Down, &d[i - 1], &d[i - 1], i, &d[i]));
        }
        for i in (1..=ups).rev() {
            let src = if i == ups { &d[i + 1] } else { &u[i] };
            steps.push(step(Kind::Up, src, &d[i], i, &u[i - 1]));
        }
        let last = match (u.first(), d.get(1)) {
            (Some(u1), _) => u1,
            (None, Some(d1)) => d1,
            _ => &self.black,
        };
        let tone = Self::tone_group(
            &self.device,
            &self.tone_layout,
            [&self.hdr_view, &d[0], last],
            &self.sampler,
            &self.uniform,
        );
        let texel = BLOOM_FORMAT.block_copy_size(None).unwrap_or(8) as u64;
        let area = |&(w, h): &(u32, u32)| w as u64 * h as u64 * texel;
        let bytes =
            sizes.iter().map(area).sum::<u64>() + sizes[1..=ups].iter().map(area).sum::<u64>();
        self.bloom = Some(Bloom {
            _textures: textures,
            levels,
            steps,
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
            [&self.hdr_view, &self.black, &self.black],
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
            let levels = self.bloom.as_ref().map_or(1, |b| b.levels);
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
            self.bloom.as_ref().map_or(0, |b| b.levels as u8)
        } else {
            0
        }
    }

    /// Bytes held: the HDR target and the bloom chain (if allocated).
    pub fn bytes(&self) -> u64 {
        self.size.0 as u64 * self.size.1 as u64 * 8 + self.bloom.as_ref().map_or(0, |b| b.bytes)
    }

    /// Records the bloom chain (after the world pass): one compute pass,
    /// or one render pass per step. `ts` brackets it: the first pass's
    /// begin and the last pass's end.
    pub fn record_bloom(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ts: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let Some(b) = &self.bloom else {
            return;
        };
        if self.chain == BloomChain::Compute {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bloom"),
                timestamp_writes: ts.map(|(set, base)| wgpu::ComputePassTimestampWrites {
                    query_set: set,
                    beginning_of_pass_write_index: Some(base),
                    end_of_pass_write_index: Some(base + 1),
                }),
            });
            for s in &b.steps {
                let pipeline = self.comp[s.pipeline as usize]
                    .as_ref()
                    .expect("compute chain");
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &s.group, &[]);
                pass.dispatch_workgroups(s.size.0.div_ceil(GROUP), s.size.1.div_ceil(GROUP), 1);
            }
            return;
        }
        let total = b.steps.len();
        for (n, s) in b.steps.iter().enumerate() {
            let timestamp_writes = ts
                .map(|(set, base)| wgpu::RenderPassTimestampWrites {
                    query_set: set,
                    beginning_of_pass_write_index: (n == 0).then_some(base),
                    end_of_pass_write_index: (n + 1 == total).then_some(base + 1),
                })
                .filter(|t| {
                    t.beginning_of_pass_write_index.is_some() || t.end_of_pass_write_index.is_some()
                });
            let mut p = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &s.target,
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
            let pipeline = self.frag[s.pipeline as usize]
                .as_ref()
                .expect("fragment chain");
            p.set_pipeline(pipeline);
            p.set_bind_group(0, &s.group, &[]);
            p.draw(0..3, 0..1);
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
