//! Sun shadow maps on the GPU (Phase 6b, `docs/design/phase6b-visuals.md`
//! §3.5-3.10): the `Depth16Unorm` cascade array (one layer and one depth
//! pass per cascade), its comparison sampler and
//! the receivers' `Shadow` uniform (render group 3), one camera uniform and
//! [`CullView`] per cascade, the depth-only caster pipelines for both draw
//! paths, and the per-cascade cache. The maths is in `shadow.rs`.
//!
//! Casters: back faces only (`cull_mode: Front`, light-facing triangles are
//! dropped by the rasteriser; the cull's light face mask drops whole ranges
//! first), depth write `Greater` (the map keeps the depth nearest the sun),
//! no depth bias, pancaked in the vertex shader. Water casts nothing.

use crate::chunk_store::{ChunkStore, DrawLists, SortedDraw};
use crate::frustum::{FaceCull, ViewCull};
use crate::gpu_cull::{CullView, DrawPath, GpuCull};
use crate::meshlet::DrawList;
use crate::shadow::{
    BLEND_BAND, Cascade, CascadeKey, FADE_START, MAX_CASCADES, ShadowConfig, ShadowFrame,
};

pub const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth16Unorm;

/// Receivers' parameters; must match `struct Shadow` in shader.wgsl (a test
/// checks the field order).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ShadowUniform {
    cascades: [[f32; 16]; MAX_CASCADES],
    /// xyz = toward the quantised sun, w = k (0: no lookups).
    sun: [f32; 4],
    texel: [f32; 4],
    /// x = cascade count, y = 1 / resolution, z = fade start, w = fade end.
    params: [f32; 4],
    /// x = PCF taps, y = blend band.
    pcf: [f32; 4],
}

impl ShadowUniform {
    /// No sun term: every lookup is skipped (shadows off, night).
    pub fn off() -> Self {
        bytemuck::Zeroable::zeroed()
    }

    pub fn of(f: &ShadowFrame) -> Self {
        let mut u = Self::off();
        for (i, c) in f.cascades.iter().enumerate() {
            u.cascades[i] = c.view_proj.to_cols_array();
            u.texel[i] = c.texel;
        }
        u.sun = f.sun.extend(f.k).to_array();
        let d = f.config.distance;
        u.params = [
            f.cascades.len() as f32,
            1.0 / f.config.res as f32,
            FADE_START * d,
            d,
        ];
        u.pcf = [f.config.taps as f32, BLEND_BAND, 0.0, 0.0];
        u
    }
}

/// What the shadow passes did this frame (stats, bench).
#[derive(Clone, Copy, Debug, Default)]
pub struct ShadowInfo {
    /// Cascades in use (0: off or no sun).
    pub cascades: u8,
    /// Cascades re-rendered (the rest were cached or staggered).
    pub rendered: u8,
    /// Cascades that sat out this frame, read from last frame's map.
    pub staggered: u8,
    /// Direct path: caster quads drawn per cascade.
    pub quads: [u64; MAX_CASCADES],
    /// CPU time spent fitting and culling (direct lists or cull prep).
    pub cull_time: std::time::Duration,
}

struct CascadeView {
    camera: wgpu::Buffer,
    view: CullView,
    /// The key the map was last rendered with, the store's content version
    /// and the draw path then.
    rendered: Option<(CascadeKey, u64, DrawPath)>,
    /// Whether it sat out the previous frame (staggered): it must render
    /// now if stale, so a map is never more than a frame old.
    skipped: bool,
}

/// The cascade maps and everything to render and sample them.
pub struct ShadowMaps {
    device: wgpu::Device,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    config: Option<ShadowConfig>,
    _texture: wgpu::Texture,
    /// One depth attachment view per cascade layer.
    layers: Vec<wgpu::TextureView>,
    bind_group: wgpu::BindGroup,
    cascades: Vec<CascadeView>,
    /// Direct: opaque + fading, cutout. GPU: per list 0..3.
    direct: wgpu::RenderPipeline,
    direct_cutout: wgpu::RenderPipeline,
    meshlet: [wgpu::RenderPipeline; 3],
    /// Direct path: each cascade's caster draws this frame.
    lists: [DrawLists; MAX_CASCADES],
    camera_size: u64,
    /// Stagger the far cascades while they change (play; `shadow.rs`
    /// `STAGGER_FROM`), counting frames for their turns.
    stagger: bool,
    frames: u64,
}

fn depth_array(device: &wgpu::Device, res: u32, layers: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("shadow maps"),
        size: wgpu::Extent3d {
            width: res,
            height: res,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SHADOW_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

impl ShadowMaps {
    /// `view_layout`/`chunk_layout`/`texture_layout` are the world pass's
    /// groups 0-2 (the casters pull quads like the world pass); `camera_size`
    /// the camera uniform's size (each cascade has one).
    pub fn new(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        cull: &GpuCull,
        chunk_layout: &wgpu::BindGroupLayout,
        texture_layout: &wgpu::BindGroupLayout,
        camera_size: u64,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow receivers"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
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
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow compare"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            // Lit iff the receiver's depth ≥ the stored (nearest-the-sun)
            // caster depth: reversed-Z, like the camera.
            compare: Some(wgpu::CompareFunction::GreaterEqual),
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow"),
            size: size_of::<ShadowUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow casters"),
            bind_group_layouts: &[
                Some(cull.view_layout()),
                Some(chunk_layout),
                Some(texture_layout),
            ],
            immediate_size: 0,
        });
        let make = |label: &str, vs: &str, fs: Option<&str>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    // Only faces pointing away from the sun cast.
                    cull_mode: Some(wgpu::Face::Front),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: SHADOW_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: fs.map(|fs| wgpu::FragmentState {
                    module: shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let direct = make("shadow", "vs_shadow", None);
        let direct_cutout = make("shadow cutout", "vs_shadow", Some("fs_shadow_cutout"));
        let meshlet = [
            make("shadow meshlets", "vs_shadow_meshlet", None),
            make("shadow meshlets fade", "vs_shadow_meshlet_fade", None),
            make(
                "shadow meshlets cutout",
                "vs_shadow_meshlet_cutout",
                Some("fs_shadow_cutout"),
            ),
        ];
        let texture = depth_array(device, 1, 1);
        Self {
            device: device.clone(),
            bind_group: Self::group(device, &layout, &texture, &sampler, &uniform),
            layout,
            sampler,
            uniform,
            config: None,
            _texture: texture,
            layers: Vec::new(),
            cascades: Vec::new(),
            direct,
            direct_cutout,
            meshlet,
            lists: Default::default(),
            camera_size,
            stagger: false,
            frames: 0,
        }
    }

    fn group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        texture: &wgpu::Texture,
        sampler: &wgpu::Sampler,
        uniform: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("shadow maps"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow receivers"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
            ],
        })
    }

    /// Group 3's layout (world pipelines).
    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// Group 3: always bound (a 1×1 dummy when off).
    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    pub fn uniform_buffer(&self) -> &wgpu::Buffer {
        &self.uniform
    }

    /// Bytes of the maps.
    pub fn bytes(&self) -> u64 {
        self.config.map_or(0, |c| c.bytes())
    }

    /// (Re)allocates the maps for `config` (`None` = off) when the
    /// resolution or cascade count changed; the distance alone changes
    /// nothing here.
    pub fn configure(&mut self, cull: &GpuCull, config: Option<ShadowConfig>) {
        let shape = |c: Option<ShadowConfig>| c.map(|c| (c.cascades, c.res));
        if shape(config) == shape(self.config) {
            self.config = config;
            return;
        }
        self.config = config;
        let (n, res) = shape(config).unwrap_or((0, 1));
        let texture = depth_array(&self.device, res, n.max(1) as u32);
        self.bind_group = Self::group(
            &self.device,
            &self.layout,
            &texture,
            &self.sampler,
            &self.uniform,
        );
        self.layers = (0..n as u32)
            .map(|i| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("shadow cascade"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: i,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        self._texture = texture;
        self.cascades = (0..n)
            .map(|_| {
                let camera = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("cascade camera"),
                    size: self.camera_size,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let view = CullView::new(&self.device, cull, &camera);
                CascadeView {
                    camera,
                    view,
                    rendered: None,
                    skipped: false,
                }
            })
            .collect();
    }

    /// Cascade `i`'s camera uniform buffer.
    pub fn camera_buffer(&self, i: usize) -> &wgpu::Buffer {
        &self.cascades[i].camera
    }

    /// Staggers the far cascades (play only: with it, a frame's output
    /// depends on the frames before it, which the headless tools avoid).
    pub fn set_stagger(&mut self, on: bool) {
        self.stagger = on;
    }

    /// Which cascades must be re-rendered this frame: all of them unless
    /// `cache` is on and a cascade's key, the store's content and the path
    /// are what its map was last rendered with. With the stagger on, a far
    /// cascade whose turn it is to sit out keeps last frame's map instead
    /// (`frame`'s cascade is replaced by that map's, so the receivers read
    /// it with its own matrix); `staggered` counts those.
    pub fn plan(
        &mut self,
        frame: &mut ShadowFrame,
        version: u64,
        path: DrawPath,
        cache: bool,
        staggered: &mut u8,
    ) -> Vec<bool> {
        self.frames += 1;
        let n = frame.cascades.len();
        let mut stale = Vec::with_capacity(n);
        for (i, v) in self.cascades.iter_mut().enumerate().take(n) {
            let c = &mut frame.cascades[i];
            if cache && v.rendered == Some((c.key, version, path)) {
                v.skipped = false;
                stale.push(false);
                continue;
            }
            let stand_in = v.rendered.filter(|&(old, _, p)| {
                self.stagger
                    && cache
                    && !v.skipped
                    && p == path
                    && crate::shadow::stagger_turn(i, n, self.frames)
                    && crate::shadow::can_stand_in(&old, &c.key)
            });
            if let Some((old, ..)) = stand_in {
                *c = Cascade::of_key(old, &frame.basis, frame.cam_block);
                v.skipped = true;
                *staggered += 1;
                stale.push(false);
            } else {
                v.skipped = false;
                stale.push(true);
            }
        }
        stale
    }

    /// The cull inputs of cascade `c`: its planes, the camera's block, no
    /// distance cull, the light's face mask.
    pub fn view_cull(frame: &ShadowFrame, i: usize, base: &ViewCull) -> ViewCull {
        ViewCull {
            frustum: frame.cascades[i].frustum,
            cam_block: base.cam_block,
            cam_frac: base.cam_frac,
            max_dist: f32::INFINITY,
            faces: FaceCull::Light(crate::shadow::light_face_mask(frame.sun)),
        }
    }

    /// GPU path: sizes cascade `i`'s cull scratch and returns its
    /// parameters (to be staged into [`Self::cull_params_buffer`]).
    pub fn prepare_cull(
        &mut self,
        i: usize,
        cull: &GpuCull,
        store: &ChunkStore,
        view: &ViewCull,
    ) -> crate::gpu_cull::CullParams {
        self.cascades[i]
            .view
            .prepare(&self.device, cull, store, view)
    }

    pub fn cull_params_buffer(&self, i: usize) -> &wgpu::Buffer {
        self.cascades[i].view.params_buffer()
    }

    /// GPU path: records cascade `i`'s cull dispatches into an open
    /// compute pass.
    pub fn record_cull(&self, i: usize, pass: &mut wgpu::ComputePass<'_>, cull: &GpuCull) {
        self.cascades[i].view.record_in(pass, cull);
    }

    /// Records the depth pass of every cascade flagged in `render` (one
    /// pass per layer; direct lists collected here, GPU lists from the culls
    /// recorded before), marking them rendered with their keys. `ts` =
    /// (query set, first index): the first pass's begin, the last's end.
    ///
    /// One pass per cascade costs frame-thread time (wgpu encodes per
    /// pass), but an atlas rendered in one pass with viewports cost 5-10%
    /// GPU throughput on the M5 Pro (archived, see archive/README.md).
    #[allow(clippy::too_many_arguments, reason = "one frame's shadow inputs")]
    pub fn record(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        frame: &ShadowFrame,
        render: &[bool],
        base: &ViewCull,
        store: &ChunkStore,
        texture_group: &wgpu::BindGroup,
        path: DrawPath,
        version: u64,
        ts: Option<(&wgpu::QuerySet, u32)>,
        info: &mut ShadowInfo,
    ) {
        log::trace!(
            "shadow cascades re-rendered: {:?} of {}",
            render,
            frame.cascades.len()
        );
        let total = render.iter().filter(|&&r| r).count();
        let gpu = path == DrawPath::Gpu;
        if !gpu {
            // Every re-rendered cascade's casters in one walk.
            let t = std::time::Instant::now();
            let todo: Vec<usize> = (0..render.len()).filter(|&i| render[i]).collect();
            let views: Vec<ViewCull> = todo
                .iter()
                .map(|&i| Self::view_cull(frame, i, base))
                .collect();
            let mut lists: Vec<DrawLists> = todo
                .iter()
                .map(|&i| {
                    let mut l = std::mem::take(&mut self.lists[i]);
                    l.clear();
                    l
                })
                .collect();
            store.collect_casters(&views, &mut lists);
            for (&i, l) in todo.iter().zip(lists) {
                let q = |v: &[SortedDraw]| {
                    v.iter()
                        .map(|d| (d.draw.indices.len() / 6) as u64)
                        .sum::<u64>()
                };
                info.quads[i] = q(&l.opaque) + q(&l.fading) + q(&l.cutout);
                self.lists[i] = l;
            }
            info.cull_time += t.elapsed();
        }
        for (n, (i, _)) in render.iter().enumerate().filter(|(_, r)| **r).enumerate() {
            let timestamp_writes = ts
                .map(|(set, b)| wgpu::RenderPassTimestampWrites {
                    query_set: set,
                    beginning_of_pass_write_index: (n == 0).then_some(b),
                    end_of_pass_write_index: (n + 1 == total).then_some(b + 1),
                })
                .filter(|t| {
                    t.beginning_of_pass_write_index.is_some() || t.end_of_pass_write_index.is_some()
                });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow cascade"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.layers[i],
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let cv = &self.cascades[i];
            pass.set_bind_group(0, cv.view.view_bind_group(), &[]);
            pass.set_bind_group(1, store.bind_group(), &[]);
            pass.set_bind_group(2, texture_group, &[]);
            pass.set_index_buffer(store.index_buffer().slice(..), wgpu::IndexFormat::Uint32);
            if gpu {
                for (k, list) in [DrawList::Opaque, DrawList::Fade, DrawList::Cutout]
                    .into_iter()
                    .enumerate()
                {
                    pass.set_pipeline(&self.meshlet[k]);
                    pass.draw_indexed_indirect(cv.view.args(), CullView::args_offset(list));
                }
            } else {
                // Depth-only output doesn't depend on order: unsorted.
                let draw = |pass: &mut wgpu::RenderPass, draws: &[SortedDraw]| {
                    for SortedDraw { draw: d, .. } in draws {
                        pass.draw_indexed(d.indices.clone(), 0, d.slot..d.slot + 1);
                    }
                };
                let lists = &self.lists[i];
                pass.set_pipeline(&self.direct);
                draw(&mut pass, &lists.opaque);
                draw(&mut pass, &lists.fading);
                if !lists.cutout.is_empty() {
                    pass.set_pipeline(&self.direct_cutout);
                    draw(&mut pass, &lists.cutout);
                }
            }
            drop(pass);
            self.cascades[i].rendered = Some((frame.cascades[i].key, version, path));
            info.rendered += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadow_uniform_matches_wgsl() {
        assert_eq!(size_of::<ShadowUniform>(), 320);
        let src = include_str!("shader.wgsl");
        let start = src.find("struct Shadow {").unwrap();
        let body = &src[start..start + src[start..].find("};").unwrap()];
        let fields: Vec<&str> = body
            .lines()
            .skip(1)
            .map(str::trim)
            .filter(|l| !l.starts_with("//") && l.contains(':'))
            .map(|l| l.split(':').next().unwrap().trim())
            .collect();
        assert_eq!(fields, ["cascades", "sun", "texel", "params", "pcf"]);
        assert!(src.contains("cascades: array<mat4x4<f32>, 4>"));
    }
}
