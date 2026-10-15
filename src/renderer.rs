//! The frame's passes: GPU culls, sun shadow cascades, the world pass into
//! the HDR target, bloom and the tonemap into the caller's sRGB view
//! (`docs/design/phase6b-visuals.md` §6). The UI pass is the caller's.
//!
//! World pass order and depth states (see `docs/design/phase3-streaming.md`
//! §9.3 and `docs/design/phase5a-lighting.md` §10.3):
//! - opaque: depth `Greater`, write on, back-face culling, front to back;
//! - fading opaque ranges (LOD cross-fades): the same state with a dither
//!   `discard`, in their own pipeline so the opaque one keeps HSR;
//! - cutout (fancy leaves): the same depth state, alpha-tested (`discard`
//!   only in this pipeline), front to back; before the sky because it
//!   writes depth, like opaque;
//! - LOD water: the water shading drawn opaque (depth write on, no
//!   culling, front to back); it lies beyond the full-detail fog start,
//!   where water is opaque anyway;
//! - sky: a fullscreen triangle at depth 0 with `GreaterEqual` and no depth
//!   write, so it fills only pixels no terrain covered (depth still at the
//!   0.0 clear value; `Greater` would reject it everywhere);
//! - water: alpha blended, depth test on, write off, no culling (the surface
//!   is visible from below), chunks sorted back to front. It comes after the
//!   sky because it writes no depth: a later sky would paint over it.

use std::time::{Duration, Instant};

use glam::{IVec3, Vec3};

use crate::atmosphere::{self, SkyState};
use crate::camera::Camera;
use crate::chunk::ChunkPos;
use crate::chunk_store::{ChunkStore, DrawLists, SortedDraw, ViewStats};
use crate::frustum::{FaceCull, Frustum, ViewCull};
use crate::gpu_cull::{CullView, DrawPath, GpuCull};
use crate::lod::LodKey;
use crate::lod::mesh::LodMesh;
use crate::mesh::ChunkMesh;
use crate::meshlet::DrawList;
use crate::post::{HDR_FORMAT, Post};
use crate::settings::GraphicsSettings;
use crate::shadow::{ShadowConfig, ShadowFrame, ShadowView};
use crate::shadow_pass::{ShadowInfo, ShadowMaps, ShadowUniform};
use crate::stream::{ColumnDraw, DrawState, MeshSink, Upsert};
use crate::texture;

pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Camera uniform; must match `struct Camera` in shader.wgsl (a test parses
/// the WGSL field list and checks the order and size).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniform {
    view_proj: [f32; 16],
    inv_view_proj: [f32; 16],
    cam_block: [i32; 4],
    eye_frac: [f32; 4],
    sky_horizon: [f32; 4],
    sky_zenith: [f32; 4],
    fog: [f32; 4],
    /// xyz = sun direction, w = star brightness.
    sun_dir: [f32; 4],
    /// rgb = sky-light multiplier (perceptual), w = minimum ambient.
    sky_light: [f32; 4],
    /// rgb = block-light tint, w = brightness slider.
    block_light: [f32; 4],
    /// rgb = sunset glow (linear), w = its anisotropy.
    glow: [f32; 4],
    /// x = night factor (the moonlight grade), y = pixel angle, z = sky
    /// rotation, w = sky bodies on.
    misc: [f32; 4],
    /// rgb = the sky in Snell's window (linear), w = this frame's water
    /// texture layer.
    water: [f32; 4],
    /// x = distance where distant water turns opaque (the full-detail fog
    /// start; where the haze starts), y = T-junction epsilon (pixels),
    /// z = haze scale (blocks, 0 = off), w = T-junction epsilon (blocks).
    lod: [f32; 4],
    /// x = emissive gain, y = sun gain, z = moon gain, w = ripple drift.
    hdr: [f32; 4],
}

/// How far (pixels at the vertex's distance) opaque and cutout quad corners
/// are pushed out along the quad to close T-junction cracks between merged
/// quads (`docs/design/phase6a-performance.md` §3.8). `VOXEN_TJ_EPS`
/// overrides it (0 = off, for the sparkle comparison).
pub const TJ_EPS_PX: f32 = 1.0 / 64.0;

/// `VOXEN_HAZE=0` turns the LOD aerial-perspective haze off (A/B
/// comparisons of far terrain colours).
fn haze_on() -> bool {
    std::env::var("VOXEN_HAZE").map_or(true, |v| v != "0")
}

fn tj_eps() -> f32 {
    std::env::var("VOXEN_TJ_EPS")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(TJ_EPS_PX)
}

/// The time of day and graphics settings a frame is drawn with. All of it
/// goes into uniforms: changing it never remeshes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Environment {
    /// Day ticks (fractional: the render time between sim ticks).
    pub time: f64,
    pub settings: GraphicsSettings,
    /// Sim ticks (fractional): drives the water animation, which keeps
    /// moving while the day clock is paused.
    pub water_tick: f64,
    /// Effective (sky, block) light at the eye, eased (underwater fog).
    pub eye_light: glam::Vec2,
}

impl Default for Environment {
    /// Noon with default settings, water frame 0, eye in full sky light:
    /// what headless tools draw.
    fn default() -> Self {
        Self {
            time: crate::sim::time::HEADLESS_START,
            settings: GraphicsSettings::default(),
            water_tick: 0.0,
            eye_light: glam::Vec2::new(15.0, 0.0),
        }
    }
}

/// Selection outline uniform; must match `struct Outline` in outline.wgsl
/// (a test parses the WGSL fields).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct OutlineUniform {
    /// xyz = target block − cam_block (integers, exact far out), w = 1.
    block: [i32; 4],
    /// x = inflate, y = width (px), z = viewport width, w = height.
    params: [f32; 4],
}

/// The outline box is this much larger than the block on every side.
const OUTLINE_INFLATE: f32 = 0.002;

/// Outline width in pixels: 2 at 720p and 1080p, 3 at 1800p.
pub fn outline_width_px(height: u32) -> f32 {
    ((height as f32 / 540.0).round()).max(2.0)
}

/// Underwater fog scale: exponential, 0.98 at this distance (blocks,
/// spherical).
pub const WATER_FOG_END: f32 = 24.0;

/// Per-frame additions to the world pass. The default draws nothing extra,
/// so `--screenshot` output is unchanged.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorldOverlay {
    /// The targeted block to outline.
    pub outline: Option<IVec3>,
    /// The eye is under water: short blue fog.
    pub underwater: bool,
}

/// What one `render` call drew, for stats and benchmarks.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameInfo {
    pub visible_chunks: u32,
    pub draw_calls: u32,
    pub quads: u64,
    /// Cutout (fancy leaves) draws and their quads.
    pub cutout_draws: u32,
    pub cutout_quads: u64,
    /// Water draws (one per chunk with water in view, plus the direct
    /// path's LOD water runs) and their quads.
    pub translucent_draws: u32,
    pub translucent_quads: u64,
    /// CPU time spent frustum/face culling and building the draw lists.
    pub cull_time: Duration,
    /// Which path drew opaque terrain. On the GPU path `draw_calls` and
    /// `quads` count only the CPU lists (one indirect draw does the rest).
    pub path: Option<DrawPath>,
    /// Chunks in the frustum and their counters (merge ratio, unlit quads,
    /// meshlets), whole chunks.
    pub view: ViewStats,
    /// Meshlets in the table (the GPU path tests every entry).
    pub meshlets: u32,
    /// CPU draws through the cross-fade pipeline.
    pub fade_draws: u32,
    /// Indirect draws (GPU path: one per meshlet list).
    pub indirect_draws: u32,
    /// The sun shadow passes.
    pub shadow: ShadowInfo,
    /// Bloom mip levels drawn (0 = bloom off).
    pub bloom_levels: u8,
}

impl FrameInfo {
    /// The F3 overlay's draw and merge lines from this frame.
    pub fn fill_debug(&self, d: &mut crate::ui::hud::DebugInfo) {
        d.view_faces = self.view.unit_faces;
        d.view_quads = self.view.quads;
        d.draw_path = self.path.map_or("direct", DrawPath::name);
        d.draws = self.draw_calls + self.indirect_draws;
        d.meshlets = self.meshlets;
        d.shadow_cascades = self.shadow.cascades;
        d.shadow_rendered = self.shadow.rendered;
        d.bloom_levels = self.bloom_levels;
    }
}

/// GPU timestamps around the frame's pass groups: 8 queries from `base` in
/// `set`, as begin/end pairs for the shadow cascades, the world pass, the
/// bloom chain and the tonemap. A group that didn't run this frame gets an
/// empty pass (≈ 0 ms), so every pair is always written.
#[derive(Clone, Copy)]
pub struct PassTimers<'a> {
    pub set: &'a wgpu::QuerySet,
    pub base: u32,
}

/// Query pairs in a [`PassTimers`] block.
pub const PASS_GROUPS: u32 = 4;

/// Instance flags: the defaults without wgpu's indirect-call validation in
/// release builds. That validation injects a compute pass per
/// `draw_indexed_indirect` (sampled at ~8% of the frame thread with the
/// 16 indirect draws of the GPU path plus shadow cascades); our arguments
/// come from our own cull shader with a fixed index count and instance
/// counts bounded by the list stride, so they can't read out of bounds.
/// `WGPU_VALIDATION_INDIRECT_CALL=1` turns it back on.
pub fn instance_flags() -> wgpu::InstanceFlags {
    let mut f = wgpu::InstanceFlags::default();
    if !cfg!(debug_assertions) {
        f.remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
    }
    f.with_env()
}

/// Device request for the renderer: raises the storage-buffer limits to what
/// the adapter supports (the chunk pool is one big storage buffer) and asks
/// for `TIMESTAMP_QUERY` only when wanted *and* available.
pub fn device_descriptor(
    adapter: &wgpu::Adapter,
    timestamps: bool,
) -> wgpu::DeviceDescriptor<'static> {
    let al = adapter.limits();
    let mut wanted = wgpu::Features::empty();
    if timestamps {
        wanted |= wgpu::Features::TIMESTAMP_QUERY;
    }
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
    device: wgpu::Device,
    pipeline: wgpu::RenderPipeline,
    /// The GPU path's pipelines per meshlet list (`DrawList` order):
    /// `vs_meshlet*` with the matching fragment stage and state.
    meshlet_pipelines: [wgpu::RenderPipeline; crate::meshlet::DRAW_LISTS],
    cull: GpuCull,
    /// The camera's view: its uniform, cull scratch and visible lists.
    view: CullView,
    draw_path: DrawPath,
    outline_pipeline: wgpu::RenderPipeline,
    outline_buffer: wgpu::Buffer,
    outline_bind_group: wgpu::BindGroup,
    block_view: wgpu::TextureView,
    block_sampler: wgpu::Sampler,
    sky_pipeline: wgpu::RenderPipeline,
    fade_pipeline: wgpu::RenderPipeline,
    cutout_pipeline: wgpu::RenderPipeline,
    /// LOD water: `vs_water` + `fs_water`, opaque state (depth write).
    lod_water_pipeline: wgpu::RenderPipeline,
    water_pipeline: wgpu::RenderPipeline,
    camera_buffer: wgpu::Buffer,
    /// Sun shadow cascades (group 3 of the world pipelines).
    shadows: ShadowMaps,
    /// HDR target, bloom and tonemap.
    post: Post,
    /// Re-render a cascade only when its key or the store changed (play and
    /// the fly-throughs; headless tools render every cascade every frame).
    shadow_cache: bool,
    /// A 1×1 target for the empty passes that keep skipped pass groups'
    /// timestamps written.
    timer_dummy: wgpu::TextureView,
    environment: Environment,
    /// Fog start and end in blocks; follows the render distance.
    fog: (f32, f32),
    /// The full-detail fog `(start, end)` when LOD pushes the fog out
    /// (`set_full_detail_fog`): distant water turns opaque from its start,
    /// and the haze begins there.
    full_fog: Option<(f32, f32)>,
    tj_eps: f32,
    haze: bool,
    texture_bind_group: wgpu::BindGroup,
    depth_view: wgpu::TextureView,
    size: (u32, u32),
    chunks: ChunkStore,
    /// Reused every frame to avoid a per-frame allocation.
    lists: DrawLists,
}

impl Renderer {
    /// `output_format` is the sRGB format the tonemap writes (the world
    /// pipelines render into [`HDR_FORMAT`]).
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        output_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let color_format = HDR_FORMAT;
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
        // Geometry shared by every view: quads, slots, slot info (the LOD
        // owner masks and fade codes), meshlets.
        let chunk_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("chunks"),
            entries: &[storage(0), storage(1), storage(2), storage(3)],
        });
        let chunks = ChunkStore::new(device, &chunk_layout);
        let cull = GpuCull::new(device);
        let view = CullView::new(device, &cull, &camera_buffer);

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

        // Selection outline: created up front (no first-use hitch).
        let outline_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("outline"),
            size: size_of::<OutlineUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let outline_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("outline"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let outline_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("outline"),
            layout: &outline_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: outline_buffer.as_entire_binding(),
            }],
        });
        let outline_shader = device.create_shader_module(wgpu::include_wgsl!("outline.wgsl"));
        let outline_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("outline"),
                bind_group_layouts: &[Some(cull.view_layout()), Some(&outline_layout)],
                immediate_size: 0,
            });
        let outline_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("outline"),
            layout: Some(&outline_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &outline_shader,
                entry_point: Some("vs_outline"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            // Reversed-Z: the edges are pulled toward the eye in the shader,
            // so `GreaterEqual` passes them in front of their own faces.
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &outline_shader,
                entry_point: Some("fs_outline"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
        let shadows = ShadowMaps::new(
            device,
            &shader,
            &cull,
            &chunk_layout,
            &texture_layout,
            size_of::<CameraUniform>() as u64,
        );
        // Group 0: the view (camera + visible lists), 1: geometry, 2:
        // textures, 3: the shadow maps. One layout for every world
        // pipeline, direct and GPU path.
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blocks"),
            bind_group_layouts: &[
                Some(cull.view_layout()),
                Some(&chunk_layout),
                Some(&texture_layout),
                Some(shadows.layout()),
            ],
            immediate_size: 0,
        });
        let make = |label: &str,
                    vs: &str,
                    fs: &str,
                    cull: Option<wgpu::Face>,
                    depth_write: bool,
                    compare: wgpu::CompareFunction,
                    blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    // Vertex pulling: quads are read from a storage buffer.
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(compare),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        // Reversed-Z: nearer fragments have *greater* depth.
        use wgpu::CompareFunction::{Greater, GreaterEqual};
        let back = Some(wgpu::Face::Back);
        let meshlet_pipelines = [
            make(
                "meshlet blocks",
                "vs_meshlet",
                "fs_main",
                back,
                true,
                Greater,
                None,
            ),
            make(
                "meshlet fade",
                "vs_meshlet_fade",
                "fs_fade",
                back,
                true,
                Greater,
                None,
            ),
            make(
                "meshlet cutout",
                "vs_meshlet_cutout",
                "fs_cutout",
                back,
                true,
                Greater,
                None,
            ),
            make(
                "meshlet LOD water",
                "vs_meshlet_water",
                "fs_water",
                None,
                true,
                Greater,
                None,
            ),
        ];
        let pipeline = make(
            "blocks",
            "vs_main",
            "fs_main",
            Some(wgpu::Face::Back),
            true,
            Greater,
            None,
        );
        // Same depth state as opaque; back faces culled (fancy leaves emit
        // both faces between two leaves).
        let fade_pipeline = make(
            "fade",
            "vs_main",
            "fs_fade",
            Some(wgpu::Face::Back),
            true,
            Greater,
            None,
        );
        let cutout_pipeline = make(
            "cutout",
            "vs_main",
            "fs_cutout",
            Some(wgpu::Face::Back),
            true,
            Greater,
            None,
        );
        let sky_pipeline = make("sky", "vs_sky", "fs_sky", None, false, GreaterEqual, None);
        // LOD water: opaque state (its alpha output is ignored); no culling
        // like chunk water.
        let lod_water_pipeline = make(
            "LOD water",
            "vs_water",
            "fs_water",
            None,
            true,
            Greater,
            None,
        );
        // ALPHA_BLENDING's alpha is One/OneMinusSrcAlpha, so the target's
        // alpha stays 1 and screenshots read back opaque. `vs_water` adds the
        // animated layer and the shore depth.
        let water_pipeline = make(
            "water",
            "vs_water",
            "fs_water",
            None,
            false,
            Greater,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );

        Self {
            device: device.clone(),
            pipeline,
            meshlet_pipelines,
            cull,
            view,
            draw_path: DrawPath::Direct,
            outline_pipeline,
            outline_buffer,
            outline_bind_group,
            block_view: texture_view,
            block_sampler: sampler,
            sky_pipeline,
            fade_pipeline,
            cutout_pipeline,
            lod_water_pipeline,
            water_pipeline,
            camera_buffer,
            shadows,
            post: Post::new(device, output_format, width, height),
            shadow_cache: false,
            timer_dummy: device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("timer dummy"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default()),
            environment: Environment::default(),
            fog: atmosphere::fog_range(crate::stream::DEFAULT_RADIUS),
            full_fog: None,
            tj_eps: tj_eps(),
            haze: haze_on(),
            texture_bind_group,
            depth_view: create_depth_view(device, width, height),
            size: (width, height),
            chunks,
            lists: DrawLists::default(),
        }
    }

    /// Selects how opaque terrain is culled and drawn (check
    /// `gpu_cull::gpu_path_supported` before choosing `Gpu`).
    pub fn set_draw_path(&mut self, path: DrawPath) {
        self.draw_path = path;
    }

    /// How far (horizontally) geometry is drawn: the fog end (3× the short
    /// fog under water).
    pub fn draw_distance(&self, underwater: bool) -> f32 {
        if underwater {
            3.0 * WATER_FOG_END
        } else {
            self.fog.1
        }
    }

    pub fn draw_path(&self) -> DrawPath {
        self.draw_path
    }

    /// The indirect draws' argument buffer (bench: reads back the GPU's
    /// visible meshlet counts, list k at `CullView::args_offset(k)`).
    pub fn cull_args(&self) -> &wgpu::Buffer {
        self.view.args()
    }

    /// The camera view's culling inputs for this frame (also the bench's
    /// CPU reference of the GPU cull).
    pub fn view_cull(&self, camera: &Camera, underwater: bool) -> ViewCull {
        let (view_proj, cam_block, cam_frac) = camera.relative_view_proj(self.aspect());
        ViewCull {
            frustum: Frustum::from_view_proj(view_proj),
            cam_block,
            cam_frac,
            // Geometry wholly past the fog end is the sky's colour: not
            // drawn. Underwater the fog is exponential (0.98 at its end):
            // 3× is 1 − e⁻¹².
            max_dist: self.draw_distance(underwater),
            faces: FaceCull::Eye,
        }
    }

    /// Sets the time of day and graphics settings for the next frames.
    pub fn set_environment(&mut self, env: &Environment) {
        self.environment = *env;
    }

    pub fn environment(&self) -> Environment {
        self.environment
    }

    /// Sets the fog distances (blocks); call with
    /// [`atmosphere::fog_range`] whenever the render distance changes.
    pub fn set_atmosphere(&mut self, fog: (f32, f32)) {
        self.fog = fog;
    }

    /// Sets the full-detail fog (`atmosphere::fog_range(R)`): distant water
    /// turns opaque from its start, and when the fog ends beyond it (LOD)
    /// the aerial-perspective haze starts there. `None` follows the fog.
    pub fn set_full_detail_fog(&mut self, fog: Option<(f32, f32)>) {
        self.full_fog = fog;
    }

    /// Submits pending chunk uploads without drawing (e.g. after edits in a
    /// benchmark); `render` does this itself.
    pub fn flush_uploads(&mut self, queue: &wgpu::Queue) {
        self.chunks.flush(&self.device, queue);
    }

    /// Pre-sizes the quad pool; see [`ChunkStore::reserve_quads`].
    pub fn reserve_quads(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, quads: u64) {
        self.chunks.reserve_quads(device, queue, quads);
    }

    pub fn aspect(&self) -> f32 {
        self.size.0 as f32 / self.size.1.max(1) as f32
    }

    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        self.size = (width, height);
        self.depth_view = create_depth_view(device, width, height);
        self.post.resize(width, height);
    }

    /// Re-render shadow cascades only when they changed (play, fly-through
    /// benches); off, every cascade renders every frame (headless tools).
    /// `VOXEN_SHADOW_CACHE=0` keeps it off for A/B runs.
    pub fn set_shadow_cache(&mut self, on: bool) {
        self.shadow_cache = on && std::env::var("VOXEN_SHADOW_CACHE").map_or(true, |v| v != "0");
    }

    /// Stagger the far shadow cascades while they change (play and the
    /// fly-through benches; needs the cache). `VOXEN_SHADOW_STAGGER=0`
    /// keeps it off for A/B runs.
    pub fn set_shadow_stagger(&mut self, on: bool) {
        self.shadows
            .set_stagger(on && std::env::var("VOXEN_SHADOW_STAGGER").map_or(true, |v| v != "0"));
    }

    /// GPU bytes of the shadow maps.
    pub fn shadow_bytes(&self) -> u64 {
        self.shadows.bytes()
    }

    /// GPU bytes of the HDR target and the bloom chain.
    pub fn post_bytes(&self) -> u64 {
        self.post.bytes()
    }

    /// The shadow configuration the current settings and fog give.
    fn shadow_config(&self) -> Option<ShadowConfig> {
        let full_end = self.full_fog.map_or(self.fog.1, |f| f.1);
        ShadowConfig::for_quality(self.environment.settings.shadows, full_end)
    }

    /// Uploads (or replaces) one chunk's mesh. See [`ChunkStore::upsert`].
    pub fn upsert_chunk(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &ChunkMesh,
    ) -> Upsert {
        self.chunks.upsert(device, queue, mesh)
    }

    /// Unloads a chunk's mesh. See [`ChunkStore::remove`].
    pub fn remove_chunk(&mut self, pos: ChunkPos) -> bool {
        self.chunks.remove(pos)
    }

    pub fn chunk_store(&self) -> &ChunkStore {
        &self.chunks
    }

    pub fn chunk_store_mut(&mut self) -> &mut ChunkStore {
        &mut self.chunks
    }

    /// The block texture array and its sampler (hotbar icons sample them).
    pub fn block_textures(&self) -> (&wgpu::TextureView, &wgpu::Sampler) {
        (&self.block_view, &self.block_sampler)
    }

    /// Culls against `camera` and records the frame into `encoder`: the
    /// culls, shadow cascades, the world pass (with the `overlay`: outline,
    /// underwater fog) into the HDR target, bloom and the tonemap into
    /// `output` (an sRGB view). `timers` optionally timestamps each pass
    /// group.
    pub fn render(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output: &wgpu::TextureView,
        camera: &Camera,
        overlay: &WorldOverlay,
        timers: Option<PassTimers<'_>>,
    ) -> FrameInfo {
        self.render_with(queue, encoder, output, camera, overlay, timers, None)
    }

    /// An empty pass that writes timestamp pair `group` (a pass group that
    /// didn't run this frame).
    fn empty_timed_pass(&self, encoder: &mut wgpu::CommandEncoder, t: PassTimers<'_>, group: u32) {
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("timer"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.timer_dummy,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                query_set: t.set,
                beginning_of_pass_write_index: Some(t.base + 2 * group),
                end_of_pass_write_index: Some(t.base + 2 * group + 1),
            }),
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }

    /// [`Self::render`] with optional timestamps around the GPU path's cull
    /// pass too (bench).
    #[allow(clippy::too_many_arguments, reason = "render plus the cull timestamps")]
    pub fn render_with(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output: &wgpu::TextureView,
        camera: &Camera,
        overlay: &WorldOverlay,
        timers: Option<PassTimers<'_>>,
        cull_timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) -> FrameInfo {
        let view = self.view_cull(camera, overlay.underwater);
        let (view_proj, cam_block, cam_frac) = camera.relative_view_proj(self.aspect());
        let gpu = self.draw_path == DrawPath::Gpu;
        // Underwater: both sky colours become the water colour and the fog
        // is short and spherical (`fog.w = 1`), so the sky pass paints it too.
        let (fog_start, fog_end, fog_mode) = if overlay.underwater {
            (0.0, WATER_FOG_END, 1.0)
        } else {
            (self.fog.0, self.fog.1, 0.0)
        };
        let env = self.environment;
        let sky = SkyState::at(env.time);
        let gfx = env.settings;
        let (horizon, zenith) = if overlay.underwater {
            // Lit by the light at the eye (eased), like a surface there:
            // dark at night and in flooded caves, warm near glowstone.
            let w = atmosphere::underwater_fog(env.eye_light, &sky, gfx.brightness, gfx.ambient);
            (w, w)
        } else {
            (sky.horizon, sky.zenith)
        };
        let pixel_angle = 2.0 * (camera.fov_y * 0.5).tan() / self.size.1.max(1) as f32;
        let bodies = if overlay.underwater { 0.0 } else { 1.0 };
        let uniform = CameraUniform {
            view_proj: view_proj.to_cols_array(),
            inv_view_proj: view_proj.inverse().to_cols_array(),
            cam_block: cam_block.extend(0).to_array(),
            eye_frac: cam_frac.extend(0.0).to_array(),
            sky_horizon: horizon.extend(1.0).to_array(),
            sky_zenith: zenith.extend(1.0).to_array(),
            fog: [
                fog_start,
                fog_end,
                1.0 / (fog_end - fog_start).max(1e-3),
                fog_mode,
            ],
            sun_dir: sky.sun_dir.extend(sky.stars * bodies).to_array(),
            sky_light: sky.sky_light.extend(gfx.ambient).to_array(),
            block_light: [1.0, 1.0, 1.0, gfx.brightness],
            glow: (sky.glow * bodies).extend(sky.glow_g).to_array(),
            misc: [sky.night, pixel_angle, sky.celestial, bodies],
            water: atmosphere::window_sky(&sky)
                .extend((texture::WATER_FRAME_BASE + texture::water_frame(env.water_tick)) as f32)
                .to_array(),
            lod: [
                self.full_fog.map_or(fog_start, |f| f.0),
                self.tj_eps,
                if overlay.underwater || !self.haze {
                    0.0
                } else {
                    atmosphere::haze_scale(self.fog, self.full_fog)
                },
                0.0,
            ],
            hdr: [
                crate::hdr::EMISSIVE_GAIN,
                crate::hdr::SUN_GAIN,
                crate::hdr::MOON_GAIN,
                // 4 ticks per pixel of drift (5 px/s), wrapped to stay exact.
                ((env.water_tick / 4.0).floor() as i64).rem_euclid(1 << 24) as f32,
            ],
        };
        // Uniforms go with this frame's uploads (one belt copy each, not a
        // `queue.write_buffer`: each of those allocates a staging buffer).
        self.chunks.stage(
            &self.device,
            &self.camera_buffer,
            0,
            bytemuck::bytes_of(&uniform),
        );
        // Sun shadows: the fit (f64, quantised sun), each cascade's camera
        // uniform, the receivers' uniform; nothing when off or the sun is
        // too low (k = 0).
        let shadow_start = Instant::now();
        let config = self.shadow_config();
        self.shadows.configure(&self.cull, config);
        let theta = std::f64::consts::TAU * crate::sim::time::celestial_angle(env.time);
        let mut frame: Option<ShadowFrame> = config
            .map(|c| {
                crate::shadow::shadow_frame(
                    c,
                    theta,
                    &ShadowView {
                        eye: camera.pos,
                        fwd: camera.forward().as_dvec3(),
                        fov_y: camera.fov_y as f64,
                        aspect: self.aspect() as f64,
                        cam_block,
                    },
                )
            })
            .filter(|f| f.k > 0.0);
        let mut shadow_info = ShadowInfo::default();
        let version = self.chunks.content_version();
        let stale = frame.as_mut().map_or_else(Vec::new, |f| {
            self.shadows.plan(
                f,
                version,
                self.draw_path,
                self.shadow_cache,
                &mut shadow_info.staggered,
            )
        });
        let shadow_uniform = frame
            .as_ref()
            .map_or(ShadowUniform::off(), ShadowUniform::of);
        self.chunks.stage(
            &self.device,
            self.shadows.uniform_buffer(),
            0,
            bytemuck::bytes_of(&shadow_uniform),
        );
        if let Some(f) = &frame {
            shadow_info.cascades = f.cascades.len() as u8;
            for (i, c) in f.cascades.iter().enumerate() {
                if !stale[i] {
                    continue;
                }
                let cu = CameraUniform {
                    view_proj: c.view_proj.to_cols_array(),
                    // T-junction epsilon: half a texel, constant (no
                    // perspective term).
                    lod: [uniform.lod[0], 0.0, uniform.lod[2], 0.5 * c.texel],
                    ..uniform
                };
                self.chunks.stage(
                    &self.device,
                    self.shadows.camera_buffer(i),
                    0,
                    bytemuck::bytes_of(&cu),
                );
                if gpu {
                    let vc = ShadowMaps::view_cull(f, i, &view);
                    let p = self.shadows.prepare_cull(i, &self.cull, &self.chunks, &vc);
                    self.chunks.stage(
                        &self.device,
                        self.shadows.cull_params_buffer(i),
                        0,
                        bytemuck::bytes_of(&p),
                    );
                }
            }
        }
        shadow_info.cull_time = shadow_start.elapsed();
        let post = self.post.prepare(gfx.bloom_on(), gfx.bloom_strength);
        self.chunks.stage(
            &self.device,
            self.post.uniform_buffer(),
            0,
            bytemuck::bytes_of(&post),
        );
        if let Some(block) = overlay.outline {
            let o = OutlineUniform {
                block: (block - cam_block).extend(1).to_array(),
                params: [
                    OUTLINE_INFLATE,
                    outline_width_px(self.size.1),
                    self.size.0 as f32,
                    self.size.1 as f32,
                ],
            };
            self.chunks.stage(
                &self.device,
                &self.outline_buffer,
                0,
                bytemuck::bytes_of(&o),
            );
        }

        if gpu {
            let p = self
                .view
                .prepare(&self.device, &self.cull, &self.chunks, &view);
            self.chunks.stage(
                &self.device,
                self.view.params_buffer(),
                0,
                bytemuck::bytes_of(&p),
            );
        }
        // This frame's quad uploads, slot-table and meshlet entries, and the
        // uniforms above: one submission before the frame's commands.
        self.chunks.flush(&self.device, queue);
        if gpu {
            // One compute pass: the camera's cull, then each cascade to
            // re-render.
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cull"),
                timestamp_writes: cull_timestamps,
            });
            self.view.record_in(&mut pass, &self.cull);
            if frame.is_some() {
                for (i, &s) in stale.iter().enumerate() {
                    if s {
                        self.shadows.record_cull(i, &mut pass, &self.cull);
                    }
                }
            }
        }
        // Shadow cascades (depth only), before the world pass samples them.
        let pair = |g: u32| timers.map(|t| (t.set, t.base + 2 * g));
        match &frame {
            Some(f) if stale.iter().any(|&s| s) => self.shadows.record(
                encoder,
                f,
                &stale,
                &view,
                &self.chunks,
                &self.texture_bind_group,
                self.draw_path,
                version,
                pair(0),
                &mut shadow_info,
            ),
            _ => {
                if let Some(t) = timers {
                    self.empty_timed_pass(encoder, t, 0);
                }
            }
        }

        let cull_start = Instant::now();
        self.lists.clear();
        let mut stats = ViewStats::default();
        self.chunks
            .collect_draws(&view, !gpu, &mut self.lists, &mut stats);
        self.lists.sort();
        let quads_of = |d: &SortedDraw| (d.draw.indices.len() / 6) as u64;
        let sum = |v: &[SortedDraw]| v.iter().map(quads_of).sum::<u64>();
        let l = &self.lists;
        let water = l.translucent.len() + l.lod_water.len();
        let (water_quads, cutout_quads) = (sum(&l.translucent) + sum(&l.lod_water), sum(&l.cutout));
        let info = FrameInfo {
            fade_draws: l.fading.len() as u32,
            draw_calls: l.len() as u32,
            quads: sum(&l.opaque) + sum(&l.fading) + cutout_quads + water_quads,
            // Chunks in view (LOD tiles are counted apart: `view.lod_tiles`).
            visible_chunks: stats.chunks,
            cutout_draws: l.cutout.len() as u32,
            cutout_quads,
            translucent_draws: water as u32,
            translucent_quads: water_quads,
            cull_time: cull_start.elapsed(),
            shadow: shadow_info,
            bloom_levels: self.post.bloom_levels(gfx.bloom_on()),
            path: Some(self.draw_path),
            view: stats,
            meshlets: self.chunks.meshlet_count(),
            indirect_draws: if gpu {
                crate::meshlet::DRAW_LISTS as u32
            } else {
                0
            },
        };

        // The sky covers every empty pixel; the clear colour is a fallback.
        let Vec3 { x: r, y: g, z: b } = horizon;
        let (r, g, b) = (r as f64, g as f64, b as f64);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("world"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: self.post.hdr_view(),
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
            timestamp_writes: timers.map(|t| wgpu::RenderPassTimestampWrites {
                query_set: t.set,
                beginning_of_pass_write_index: Some(t.base + 2),
                end_of_pass_write_index: Some(t.base + 3),
            }),
            occlusion_query_set: None,
            multiview_mask: None,
        });

        pass.set_bind_group(0, self.view.view_bind_group(), &[]);
        pass.set_bind_group(1, self.chunks.bind_group(), &[]);
        pass.set_bind_group(2, &self.texture_bind_group, &[]);
        pass.set_bind_group(3, self.shadows.bind_group(), &[]);
        pass.set_index_buffer(
            self.chunks.index_buffer().slice(..),
            wgpu::IndexFormat::Uint32,
        );
        // base_vertex stays 0: the shader adds the chunk's pool offset.
        let draw_all = |pass: &mut wgpu::RenderPass, pipeline, draws: &[SortedDraw]| {
            if !draws.is_empty() {
                pass.set_pipeline(pipeline);
                for SortedDraw { draw: d, .. } in draws {
                    pass.draw_indexed(d.indices.clone(), 0, d.slot..d.slot + 1);
                }
            }
        };
        if gpu {
            // Each meshlet list, in table order: one indirect draw each
            // (opaque, fading, cutout, LOD water), all before the sky.
            for (k, list) in [
                DrawList::Opaque,
                DrawList::Fade,
                DrawList::Cutout,
                DrawList::LodWater,
            ]
            .into_iter()
            .enumerate()
            {
                pass.set_pipeline(&self.meshlet_pipelines[k]);
                pass.draw_indexed_indirect(self.view.args(), CullView::args_offset(list));
            }
        } else {
            draw_all(&mut pass, &self.pipeline, &self.lists.opaque);
            // Cross-fades: opaque state with a dither `discard`, kept out of
            // the main opaque pipeline (hidden-surface removal).
            draw_all(&mut pass, &self.fade_pipeline, &self.lists.fading);
            draw_all(&mut pass, &self.cutout_pipeline, &self.lists.cutout);
            draw_all(&mut pass, &self.lod_water_pipeline, &self.lists.lod_water);
        }
        pass.set_pipeline(&self.sky_pipeline);
        pass.draw(0..3, 0..1);
        draw_all(&mut pass, &self.water_pipeline, &self.lists.translucent);
        if overlay.outline.is_some() {
            pass.set_pipeline(&self.outline_pipeline);
            pass.set_bind_group(1, &self.outline_bind_group, &[]);
            pass.draw(0..72, 0..1);
        }
        drop(pass);
        // Bloom (if on, at a strength above 0), then the tonemap into the
        // output view.
        if gfx.bloom_on() {
            self.post.record_bloom(encoder, pair(2));
        } else if let Some(t) = timers {
            self.empty_timed_pass(encoder, t, 2);
        }
        self.post.record_tonemap(
            encoder,
            output,
            gfx.bloom_on(),
            timers.map(|t| wgpu::RenderPassTimestampWrites {
                query_set: t.set,
                beginning_of_pass_write_index: Some(t.base + 6),
                end_of_pass_write_index: Some(t.base + 7),
            }),
        );
        info
    }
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

/// The renderer as the streamer's GPU side: applies meshes to the
/// [`ChunkStore`] with the device and queue it needs.
pub struct RendererSink<'a> {
    pub renderer: &'a mut Renderer,
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
}

impl MeshSink for RendererSink<'_> {
    fn upsert(&mut self, mesh: &ChunkMesh) -> Upsert {
        self.renderer.upsert_chunk(self.device, self.queue, mesh)
    }

    fn remove(&mut self, pos: ChunkPos) {
        self.renderer.remove_chunk(pos);
    }

    fn upsert_lod(&mut self, mesh: &LodMesh) -> Upsert {
        self.renderer
            .chunk_store_mut()
            .upsert_lod(self.device, self.queue, mesh)
    }

    fn remove_lod(&mut self, key: LodKey) {
        self.renderer.chunk_store_mut().remove_lod(key);
    }

    fn set_lod_draw(&mut self, key: LodKey, state: DrawState) {
        self.renderer.chunk_store_mut().set_lod_draw(key, state);
    }

    fn set_column_draw(&mut self, col: crate::chunk::ColumnPos, state: ColumnDraw) {
        self.renderer.chunk_store_mut().set_column_draw(col, state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The WGSL `struct Camera` must list the same fields, in the same order,
    /// as `CameraUniform`; std140-style alignment then matches because every
    /// field is 16-byte sized.
    /// Field names of `struct {name} {` in WGSL source.
    fn wgsl_fields(src: &str, name: &str) -> Vec<String> {
        let start = src.find(&format!("struct {name} {{")).unwrap();
        let body = &src[start..start + src[start..].find("};").unwrap()];
        body.lines()
            .skip(1)
            .map(str::trim)
            .filter(|l| !l.starts_with("//") && l.contains(':'))
            .map(|l| l.split(':').next().unwrap().trim().to_string())
            .collect()
    }

    #[test]
    fn outline_uniform_matches_wgsl() {
        assert_eq!(size_of::<OutlineUniform>(), 32);
        let src = include_str!("outline.wgsl");
        assert_eq!(wgsl_fields(src, "Outline"), ["block", "params"]);
        // Its copy of the camera struct matches the main shader's.
        assert_eq!(
            wgsl_fields(src, "Camera"),
            wgsl_fields(include_str!("shader.wgsl"), "Camera")
        );
    }

    /// Every WGSL module parses and validates (naga, no GPU needed): a
    /// shader error otherwise only shows when a pipeline is created.
    #[test]
    fn shaders_validate() {
        for (name, src) in [
            ("shader.wgsl", include_str!("shader.wgsl")),
            ("cull.wgsl", include_str!("cull.wgsl")),
            ("outline.wgsl", include_str!("outline.wgsl")),
            ("ui.wgsl", include_str!("ui.wgsl")),
            ("post.wgsl", include_str!("post.wgsl")),
        ] {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::default(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        }
    }

    #[test]
    fn outline_width() {
        assert_eq!(outline_width_px(720), 2.0);
        assert_eq!(outline_width_px(1080), 2.0);
        assert_eq!(outline_width_px(1800), 3.0);
        assert_eq!(outline_width_px(100), 2.0);
    }

    #[test]
    fn camera_uniform_matches_wgsl() {
        assert_eq!(size_of::<CameraUniform>(), 336);
        let src = include_str!("shader.wgsl");
        let start = src.find("struct Camera {").unwrap();
        let body = &src[start..start + src[start..].find("};").unwrap()];
        let fields: Vec<&str> = body
            .lines()
            .map(str::trim)
            .filter(|l| !l.starts_with("//") && l.contains(':'))
            .map(|l| l.split(':').next().unwrap().trim())
            .collect();
        assert_eq!(
            fields,
            [
                "view_proj",
                "inv_view_proj",
                "cam_block",
                "eye_frac",
                "sky_horizon",
                "sky_zenith",
                "fog",
                "sun_dir",
                "sky_light",
                "block_light",
                "glow",
                "misc",
                "water",
                "lod",
                "hdr"
            ]
        );
    }

    /// The sky's texture layers and tilt in the shader match the Rust side.
    #[test]
    fn sky_constants_match_wgsl() {
        let src = include_str!("shader.wgsl");
        let sun = crate::texture::Tex::Sun as u32;
        let moon = crate::texture::Tex::Moon as u32;
        assert!(src.contains(&format!("const SUN_LAYER: i32 = {sun};")));
        assert!(src.contains(&format!("const MOON_LAYER: i32 = {moon};")));
        let water = crate::texture::Tex::Water as u32;
        assert!(src.contains(&format!("const WATER_TEX: u32 = {water};")));
        let t = (atmosphere::SUN_TILT_DEG as f64).to_radians();
        let num = |name: &str| -> f64 {
            let start = src.find(&format!("const {name}: f32 = ")).expect(name) + name.len() + 14;
            src[start..start + src[start..].find(';').unwrap()]
                .parse()
                .unwrap()
        };
        assert!((num("TILT_SIN") - t.sin()).abs() < 1e-7);
        assert!((num("TILT_COS") - t.cos()).abs() < 1e-7);
    }
}
