//! Headless GPU setup and offscreen rendering. Lets us check visuals (and
//! later run visual regression tests) and benchmark without a window.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context;

use crate::atmosphere::fog_range;
use crate::camera::{CamPose, Camera};
use crate::cli::{Scene, WorldOpts};
use crate::mesh::{MeshStats, build_meshes};
use crate::renderer::{FrameInfo, Renderer, RendererSink, device_descriptor};
use crate::stream::{StreamConfig, StreamView, Streamer, reserve_quads_for};
use crate::workers::WorkerPool;
use crate::world::World;
use crate::worldgen::{self, BIG_REGION_COLUMNS, Generator};

pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// A device with no surface.
pub struct Gpu {
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl Gpu {
    /// `timestamps` requests `TIMESTAMP_QUERY` if the adapter has it; check
    /// `device.features()` for whether it was granted.
    pub fn new(timestamps: bool) -> anyhow::Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .context("no GPU adapter found")?;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&device_descriptor(&adapter, timestamps)))?;
        Ok(Self {
            adapter,
            device,
            queue,
        })
    }
}

/// An sRGB color target plus a buffer to read it back into.
pub struct OffscreenTarget {
    texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    readback: wgpu::Buffer,
    padded_row: u32,
}

impl OffscreenTarget {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        // Texture→buffer copies need rows padded to 256 bytes.
        let padded_row = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("offscreen readback"),
            size: (padded_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self {
            view: texture.create_view(&Default::default()),
            texture,
            readback,
            padded_row,
        }
    }

    /// Copies the target to the CPU as tightly packed RGBA8 rows.
    pub fn read_pixels(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> anyhow::Result<Vec<u8>> {
        let size = self.texture.size();
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_row),
                    rows_per_image: Some(size.height),
                },
            },
            size,
        );
        queue.submit([encoder.finish()]);
        self.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("map readback buffer"));
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let pixels = {
            let data = self.readback.slice(..).get_mapped_range()?;
            data.chunks(self.padded_row as usize)
                .flat_map(|row| &row[..size.width as usize * 4])
                .copied()
                .collect()
        };
        self.readback.unmap();
        Ok(pixels)
    }
}

/// Builds a static scene's world (`big` or `phase1`).
pub fn build_scene(scene: Scene, g: &Generator) -> World {
    match scene {
        Scene::Big | Scene::Stream => worldgen::big_region(g),
        Scene::Phase1 => worldgen::phase1_scene(),
    }
}

/// The camera a scene starts with when none is given.
pub fn default_pose(scene: Scene, g: &Generator) -> CamPose {
    match scene {
        Scene::Big | Scene::Stream => worldgen::spawn_pose(g),
        Scene::Phase1 => worldgen::phase1_pose(),
    }
}

/// Fog for a static scene: the `big` region extends at least
/// `BIG_REGION_COLUMNS / 2 − 1` full columns on every side of the spawn
/// column, so fog ends there and its edges are never seen. The tiny Phase 1
/// scene uses the default.
pub fn static_fog(scene: Scene) -> (f32, f32) {
    match scene {
        Scene::Big | Scene::Stream => fog_range((BIG_REGION_COLUMNS / 2 - 1) as u32),
        Scene::Phase1 => fog_range(crate::stream::DEFAULT_RADIUS),
    }
}

/// Meshes every chunk of `world` and uploads it. Returns the meshing stats
/// and the upload time.
pub fn upload_world(
    renderer: &mut Renderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    world: &World,
) -> (MeshStats, Duration) {
    let (meshes, stats) = build_meshes(world);
    let start = Instant::now();
    for mesh in &meshes {
        renderer.upsert_chunk(device, queue, mesh);
    }
    (stats, start.elapsed())
}

/// A streamed world with its renderer: what the game runs each frame,
/// without a window. Shared by `--screenshot` and the bench fly-through.
pub struct StreamSession {
    pub world: World,
    pub streamer: Streamer,
    pub renderer: Renderer,
}

impl StreamSession {
    pub fn new(gpu: &Gpu, width: u32, height: u32, opts: WorldOpts) -> Self {
        let workers = WorkerPool::default_workers();
        let source = Arc::new(Generator::new(opts.seed));
        let streamer = Streamer::new(StreamConfig::new(opts.radius, workers), source, workers);
        let mut renderer = Renderer::new(&gpu.device, &gpu.queue, FORMAT, width, height);
        renderer.set_atmosphere(fog_range(opts.radius));
        renderer.reserve_quads(&gpu.device, &gpu.queue, reserve_quads_for(opts.radius));
        Self {
            world: World::new(),
            streamer,
            renderer,
        }
    }

    pub fn view(&self, camera: &Camera) -> StreamView {
        StreamView::new(camera, self.renderer.aspect())
    }

    /// One frame of streaming work (no rendering).
    pub fn tick(&mut self, gpu: &Gpu, view: &StreamView) {
        let mut sink = RendererSink {
            renderer: &mut self.renderer,
            device: &gpu.device,
            queue: &gpu.queue,
        };
        self.streamer.tick(&mut self.world, view, &mut sink);
    }

    /// Changes the render distance like the game's `-`/`=` keys (minus the
    /// fog, which the caller drives).
    pub fn set_radius(&mut self, gpu: &Gpu, radius: u32) {
        self.streamer.set_radius(radius);
        self.renderer
            .reserve_quads(&gpu.device, &gpu.queue, reserve_quads_for(radius));
    }

    /// Blocks until everything around `view` is meshed and uploaded.
    pub fn settle(&mut self, gpu: &Gpu, view: &StreamView) {
        let mut sink = RendererSink {
            renderer: &mut self.renderer,
            device: &gpu.device,
            queue: &gpu.queue,
        };
        self.streamer.settle(&mut self.world, view, &mut sink);
    }
}

/// Renders one 1280×720 frame of `scene` from `pose` (or the scene's default
/// camera) and saves it as a PNG. A streamed scene first settles: every
/// chunk around the camera is generated, meshed and uploaded, so the output
/// is deterministic.
pub fn screenshot(
    path: &str,
    pose: Option<CamPose>,
    scene: Scene,
    opts: WorldOpts,
) -> anyhow::Result<()> {
    const WIDTH: u32 = 1280;
    const HEIGHT: u32 = 720;
    let gpu = Gpu::new(false)?;
    let generator = Generator::new(opts.seed);
    let camera = Camera::from_pose(pose.unwrap_or_else(|| default_pose(scene, &generator)));

    let mut session;
    let mut static_renderer;
    let renderer: &mut Renderer = match scene {
        Scene::Stream => {
            session = StreamSession::new(&gpu, WIDTH, HEIGHT, opts);
            let view = session.view(&camera);
            let t = Instant::now();
            session.settle(&gpu, &view);
            let st = session.streamer.stats();
            log::info!(
                "settled in {:.0} ms: {} columns ({} chunks, {} dense) loaded, {} chunks meshed, {} empty",
                t.elapsed().as_secs_f64() * 1e3,
                st.loaded_columns,
                st.loaded_chunks,
                st.dense_chunks,
                st.chunks_meshed,
                st.empty_meshes,
            );
            if st.rejected > 0 {
                log::warn!(
                    "{} meshes refused by the GPU store: terrain is missing",
                    st.rejected
                );
            }
            &mut session.renderer
        }
        Scene::Big | Scene::Phase1 => {
            static_renderer = Renderer::new(&gpu.device, &gpu.queue, FORMAT, WIDTH, HEIGHT);
            static_renderer.set_atmosphere(static_fog(scene));
            let world = build_scene(scene, &generator);
            upload_world(&mut static_renderer, &gpu.device, &gpu.queue, &world);
            &mut static_renderer
        }
    };

    let target = OffscreenTarget::new(&gpu.device, WIDTH, HEIGHT);
    let info = render_once(&gpu, renderer, &target, &camera);
    let pixels = target.read_pixels(&gpu.device, &gpu.queue)?;
    image::save_buffer(path, &pixels, WIDTH, HEIGHT, image::ColorType::Rgba8)?;
    log::info!(
        "saved screenshot to {path} ({} of {} chunks, {} draws, {} quads, {} water quads)",
        info.visible_chunks,
        renderer.chunk_store().len(),
        info.draw_calls,
        info.quads,
        info.translucent_quads,
    );
    if info.visible_chunks == 0 && info.translucent_draws == 0 {
        log::warn!("no chunks in view: the image is only sky; check the --cam pose");
    }
    Ok(())
}

/// Records and submits one frame into `target`.
pub fn render_once(
    gpu: &Gpu,
    renderer: &mut Renderer,
    target: &OffscreenTarget,
    camera: &Camera,
) -> FrameInfo {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let info = renderer.render(&gpu.queue, &mut encoder, &target.view, camera, None);
    gpu.queue.submit([encoder.finish()]);
    info
}

/// `--poses`: prints the named poses as `name: x,y,z,yaw,pitch` lines.
pub fn print_poses(seed: u64) {
    let g = Generator::new(seed);
    for (name, p) in worldgen::named_poses(&g) {
        println!(
            "{name}: {:.2},{:.2},{:.2},{},{}",
            p.pos.x, p.pos.y, p.pos.z, p.yaw_deg, p.pitch_deg
        );
    }
}
