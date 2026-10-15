//! Headless GPU setup and offscreen rendering. Lets us check visuals (and
//! later run visual regression tests) and benchmark without a window.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};

use crate::atmosphere::fog_range;
use crate::camera::{CamPose, Camera};
use crate::cli::{SaveOpts, Scene, WorldOpts};
use crate::frame_log::FrameRing;
use crate::gpu_cull::DrawPath;
use crate::mesh::{MeshStats, build_meshes};
use crate::renderer::{
    Environment, FrameInfo, Renderer, RendererSink, WorldOverlay, device_descriptor,
};
use crate::script::{Actions, Expect, Line, MenuCmd, SourceKind, Step, TimeCmd, parse_script};
use crate::session::{FrameReport, SAVE_FLUSH_TIMEOUT, SaveState, Session, Spawn};
use crate::sim::Command;
use crate::sim::time::{DAY_TICKS, DayClock, HEADLESS_START};
use crate::stream::{StreamConfig, StreamView, Streamer, reserve_quads_with_lod};
use crate::ui::UiBatch;
use crate::ui::hud::{Hud, HudInput};
use crate::ui::menu::{Menu, MenuEffect, MenuEvent, MenuLimits};
use crate::user_settings::{Changes, SettingsStore, UserSettings};

/// Saves a script's settings file (if it has one).
fn save_settings(us: &SettingsStore) -> anyhow::Result<()> {
    if us.save().context("saving the settings file")? {
        log::info!(
            "settings saved to {}",
            us.path()
                .map_or_else(String::new, |p| p.display().to_string())
        );
    }
    Ok(())
}
use crate::ui_pass::UiRenderer;
use crate::workers::WorkerPool;
use crate::world::World;
use crate::worldgen::{self, BIG_REGION_COLUMNS, Generator};

pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// The gamma (non-sRGB) view format of [`FORMAT`], for the UI pass.
pub const GAMMA_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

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
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.flags = crate::renderer::instance_flags();
        let instance = wgpu::Instance::new(desc);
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
    /// The same texture as plain `Rgba8Unorm`, for the UI pass.
    pub gamma_view: wgpu::TextureView,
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
            view_formats: &[GAMMA_FORMAT],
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
            gamma_view: texture.create_view(&wgpu::TextureViewDescriptor {
                format: Some(GAMMA_FORMAT),
                ..Default::default()
            }),
            texture,
            readback,
            padded_row,
        }
    }

    pub fn size(&self) -> (u32, u32) {
        (self.texture.width(), self.texture.height())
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

/// Builds and lights a static scene's world (`big` or `phase1`).
pub fn build_scene(scene: Scene, g: &Generator) -> World {
    let mut world = match scene {
        Scene::Big | Scene::Stream => worldgen::big_region(g),
        Scene::Phase1 => worldgen::phase1_scene(),
    };
    crate::light::column::light_static(&mut world);
    world
}

/// The environment headless tools draw with: `--time` (default noon) and
/// the graphics flags.
pub fn headless_environment(opts: &WorldOpts) -> Environment {
    Environment {
        time: opts.time.unwrap_or(HEADLESS_START),
        settings: opts.gfx,
        ..Environment::default()
    }
}

/// The opaque draw path headless tools use: `--draw-path` resolved with
/// `Auto` = the direct reference (deterministic, sorted).
pub fn headless_draw_path(gpu: &Gpu, opts: &WorldOpts) -> crate::gpu_cull::DrawPath {
    crate::gpu_cull::resolve(
        opts.gfx.draw_path,
        crate::gpu_cull::gpu_path_supported(&gpu.adapter),
        false,
    )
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
    // Headroom for edits (the bench edits the static region).
    renderer.reserve_quads(device, queue, stats.quads + stats.quads / 4);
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
        Self::with_store(gpu, width, height, opts, None)
    }

    /// Like [`Self::new`], streaming through a world directory's store
    /// (`opts.seed` must be the world's).
    pub fn with_store(
        gpu: &Gpu,
        width: u32,
        height: u32,
        opts: WorldOpts,
        store: Option<crate::save::store::ColumnStore>,
    ) -> Self {
        let workers = WorkerPool::default_workers();
        let source = Arc::new(Generator::new(opts.seed));
        let mut streamer = Streamer::new(StreamConfig::new(opts.radius, workers), source, workers);
        if let Some(store) = store {
            streamer = streamer.with_store(store);
        }
        let mut renderer = Renderer::new(&gpu.device, &gpu.queue, FORMAT, width, height);
        renderer.set_atmosphere(fog_range(opts.radius));
        renderer.reserve_quads(
            &gpu.device,
            &gpu.queue,
            reserve_quads_with_lod(opts.radius, opts.gfx.lod_levels),
        );
        renderer.set_environment(&headless_environment(&opts));
        renderer.set_draw_path(headless_draw_path(gpu, &opts));
        let mut world = World::streamed();
        world.set_mesh_opts(opts.gfx.mesh_opts());
        streamer.request_lod_levels(opts.gfx.lod_levels);
        Self {
            world,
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
        self.renderer.reserve_quads(
            &gpu.device,
            &gpu.queue,
            reserve_quads_with_lod(radius, self.streamer.wanted_lod_levels()),
        );
    }

    /// The fog for a settled view: out to the LOD horizon (or the
    /// full-detail end without LOD), distant water opaque from the
    /// full-detail fog start.
    pub fn apply_view_fog(&mut self) {
        let r = self.streamer.config().radius;
        self.renderer
            .set_atmosphere(crate::atmosphere::view_fog(r, self.streamer.lod_levels()));
        self.renderer.set_full_detail_fog(Some(fog_range(r)));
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
    mut opts: WorldOpts,
    save: &SaveOpts,
) -> anyhow::Result<()> {
    const WIDTH: u32 = 1280;
    const HEIGHT: u32 = 720;
    let gpu = Gpu::new(false)?;
    // With --world: its seed, and (without --cam) its player's view.
    let opened = SaveState::open(save, &opts)?;
    let mut saved_pose = None;
    let store = opened.map(|(store, st)| {
        opts.seed = st.meta.seed;
        saved_pose = st.meta.player.map(|p| CamPose {
            pos: p.feet + glam::DVec3::Y * crate::sim::player::EYE,
            yaw_deg: p.yaw.to_degrees(),
            pitch_deg: p.pitch.to_degrees(),
        });
        store
    });
    let generator = Generator::new(opts.seed);
    let camera = Camera::from_pose(
        pose.or(saved_pose)
            .unwrap_or_else(|| default_pose(scene, &generator)),
    );

    let mut session;
    let mut static_renderer;
    let env = headless_environment(&opts);
    let mut overlay = WorldOverlay::default();
    let renderer: &mut Renderer = match scene {
        Scene::Stream => {
            session = StreamSession::with_store(&gpu, WIDTH, HEIGHT, opts, store);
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
            let lod = session.streamer.lod_stats();
            if lod.levels > 0 {
                log::info!(
                    "LOD: {} levels, tiles {:?}, {} quads, {} summaries",
                    lod.levels,
                    lod.tiles,
                    lod.quads,
                    session.streamer.summary_count()
                );
            }
            if st.rejected > 0 {
                log::warn!(
                    "{} meshes refused by the GPU store: terrain is missing",
                    st.rejected
                );
            }
            // Settled: every LOD ring is drawn, so the fog may end at the
            // horizon.
            session.apply_view_fog();
            overlay.underwater = eye_overlay(&session.world, &camera, env, &mut session.renderer);
            &mut session.renderer
        }
        Scene::Big | Scene::Phase1 => {
            static_renderer = Renderer::new(&gpu.device, &gpu.queue, FORMAT, WIDTH, HEIGHT);
            static_renderer.set_atmosphere(static_fog(scene));
            static_renderer.set_environment(&headless_environment(&opts));
            static_renderer.set_draw_path(headless_draw_path(&gpu, &opts));
            let mut world = build_scene(scene, &generator);
            world.set_mesh_opts(opts.gfx.mesh_opts());
            upload_world(&mut static_renderer, &gpu.device, &gpu.queue, &world);
            overlay.underwater = eye_overlay(&world, &camera, env, &mut static_renderer);
            &mut static_renderer
        }
    };

    let target = OffscreenTarget::new(&gpu.device, WIDTH, HEIGHT);
    let mut info = None;
    let (pixels, frames) = until_stable(|| {
        info = Some(render_once(&gpu, renderer, &target, &camera, &overlay));
        target.read_pixels(&gpu.device, &gpu.queue)
    })?;
    let info = info.expect("rendered at least once");
    log::debug!("screenshot output stable after {frames} frames");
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

/// A screenshot's view from under water gets the play view's underwater
/// overlay (short fog toward the water colour, lit by the eye's light), as
/// `--script` shots do; returns whether the eye is under water.
fn eye_overlay(world: &World, camera: &Camera, mut env: Environment, r: &mut Renderer) -> bool {
    let under = crate::sim::physics::eye_in_water(world, camera.pos);
    if under {
        if let Some((s, b)) = world.light_at(camera.pos.floor().as_ivec3()) {
            env.eye_light = glam::Vec2::new(s as f32, b as f32);
        }
        r.set_environment(&env);
    }
    under
}

/// Repeats needed before a shot is taken: the frame's pixels must come out
/// the same this many times in a row.
const STABLE_REPEATS: usize = 3;
/// Frames rendered at most while waiting for that (then the last is used,
/// with a warning).
const STABLE_MAX_FRAMES: usize = 16;

/// Renders `frame` (which records, submits and reads back one frame of an
/// unchanged scene) until its pixels repeat [`STABLE_REPEATS`] times in a
/// row, and returns them with the frames rendered.
///
/// Why: on Metal (Apple M5 Pro, measured 2026-10-15) identical inputs (the
/// same draw lists, uniforms and buffer contents, checked by readback) gave
/// 1-11 pixels off by one level in the first 2-4 frames of a process, then a
/// fixed image; which early variant a run got varied, so single-frame
/// screenshots weren't byte-identical across runs (most often with LOD,
/// whose larger scenes hit more edge pixels). The settled image is the same
/// in every run.
pub fn until_stable(
    mut frame: impl FnMut() -> anyhow::Result<Vec<u8>>,
) -> anyhow::Result<(Vec<u8>, usize)> {
    let mut last = frame()?;
    let (mut same, mut frames) = (1, 1);
    while same < STABLE_REPEATS {
        if frames == STABLE_MAX_FRAMES {
            log::warn!(
                "frame output still changing after {frames} identical frames; using the last"
            );
            break;
        }
        let next = frame()?;
        frames += 1;
        same = if next == last { same + 1 } else { 1 };
        last = next;
    }
    Ok((last, frames))
}

/// Records and submits one frame into `target`.
pub fn render_once(
    gpu: &Gpu,
    renderer: &mut Renderer,
    target: &OffscreenTarget,
    camera: &Camera,
    overlay: &WorldOverlay,
) -> FrameInfo {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let info = renderer.render(
        &gpu.queue,
        &mut encoder,
        &target.view,
        camera,
        overlay,
        None,
    );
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

/// The frame-time graph shown by F3 in script shots: a fixed synthetic
/// series (16.67 ms with one 33 ms spike), so PNGs are deterministic.
fn synthetic_frame_ring() -> FrameRing {
    let mut ring = FrameRing::default();
    for i in 0..FrameRing::CAP {
        let ms = if i == FrameRing::CAP - 40 {
            33.3
        } else {
            16.67
        };
        ring.push(i as f64 / 60.0, ms);
    }
    ring
}

/// `--script`: runs an input script on a headless session. Streaming
/// settles every tick and shots render the current tick (alpha 1), so two
/// runs give byte-identical PNGs. Fails (non-zero exit) on the first
/// `expect` that doesn't hold, naming its line.
/// A script's session: settling every update, paused at `--time` (default
/// noon), with the world directory if any (its player, tick and clock are
/// restored; scripts have no autosave timer).
fn script_session(opts: &WorldOpts, save: &SaveOpts) -> anyhow::Result<Session> {
    let opened = SaveState::open(save, opts)?;
    let seed = opened.as_ref().map_or(opts.seed, |(_, st)| st.meta.seed);
    let generator = Arc::new(Generator::new(seed));
    let (feet, surface) = worldgen::spawn_feet(&generator);
    let (store, state) = match opened {
        Some((store, st)) => (Some(store), Some(st)),
        None => (None, None),
    };
    let workers = WorkerPool::default_workers();
    let mut streamer = Streamer::new(
        StreamConfig::new(opts.radius, workers),
        generator.clone(),
        workers,
    );
    if let Some(store) = store {
        streamer = streamer.with_store(store);
    }
    let spawn = Spawn {
        feet,
        surface,
        yaw_deg: worldgen::spawn_pose(&generator).yaw_deg,
        pitch_deg: 0.0,
    };
    let mut resumed = false;
    let mut minutes = opts.day_minutes;
    let state = state.map(|mut st| {
        st.autosave_ticks = 0;
        resumed = !st.created;
        if resumed && !opts.day_minutes_given {
            minutes = st.meta.day_minutes;
        }
        st
    });
    let mut session = Session::new(streamer, spawn).with_generator(generator);
    if let Some(st) = state {
        session = session.with_save(st);
    }
    session.settle = true;
    session.set_graphics(opts.gfx);
    // Scripts run paused at `--time` (default noon, or a resumed world's
    // stored time): stable output.
    let stored = resumed.then_some(session.sim.day.ticks);
    let start = opts.time.or(stored).unwrap_or(HEADLESS_START);
    session.sim.day = DayClock::new(start, minutes);
    if let Some(t) = stored.filter(|_| opts.time.is_none()) {
        session.sim.day.ticks = t; // keep the day count too
    }
    session.sim.day.paused = true;
    if let Some(st) = &mut session.save {
        // Not saved: the world keeps its own clock state.
        st.day_paused_kept = Some(st.meta.day_paused);
    }
    Ok(session)
}

/// Settles the area around a fresh session and stands the player on the
/// ground (two ticks), as at script start and after `reload`.
fn script_start(session: &mut Session, aspect: f32, sink: &mut RendererSink) {
    session.update_view(1.0, aspect, sink, &mut FrameReport::default());
    run_ticks(session, &Actions::default(), 2, aspect, sink);
}

/// `expect paths_match`: per-channel tolerance (levels) and the share of
/// pixels allowed beyond it (draw order differs on the GPU path: depth
/// ties at shared edges, sub-pixel differences at T-junctions).
const PATHS_MATCH_LEVELS: u8 = 2;
const PATHS_MATCH_SHARE: f64 = 0.0005;

/// Pixels (RGBA8) whose RGB differ by more than `levels` in any channel,
/// and the pixel count.
fn pixels_off(a: &[u8], b: &[u8], levels: u8) -> (usize, usize) {
    let off = a
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        .filter(|(p, q)| (0..3).any(|c| p[c].abs_diff(q[c]) > levels))
        .count();
    (off, a.len() / 4)
}

/// A script shot's renderer state: the session's time and settings, the
/// settled fog (out to the LOD horizon), and the overlay to draw.
fn prepare_shot(renderer: &mut Renderer, session: &Session) -> WorldOverlay {
    renderer.set_environment(&session.environment(1.0));
    // Settled every tick: the fog may end at the LOD horizon.
    let r = session.streamer.config().radius;
    renderer.set_atmosphere(crate::atmosphere::view_fog(
        r,
        session.streamer.lod_levels(),
    ));
    renderer.set_full_detail_fog(Some(fog_range(r)));
    WorldOverlay {
        outline: session.target.map(|h| h.pos),
        underwater: session.eye_in_water,
    }
}

pub fn run_script(
    path: &str,
    mut opts: WorldOpts,
    ui_scale: Option<u32>,
    save: &SaveOpts,
    settings_file: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let src = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    let steps = parse_script(&src)?;
    let (mut width, mut height) = (1280u32, 720u32);
    let gpu = Gpu::new(false)?;
    let info = gpu.adapter.get_info();
    // A script's user settings (Phase 6b): the flags' view, or with
    // `--settings` the file under the flags, saved at `menu close` like
    // play.
    let mut us = crate::user_settings::SettingsStore::open(
        opts.user_settings(ui_scale, true),
        opts.overrides,
        settings_file,
    );
    opts.apply_user(&us.current);
    let mut session = script_session(&opts, save)?;
    session.apply_settings(&us.current);
    let gpu_supported = crate::gpu_cull::gpu_path_supported(&gpu.adapter);
    let mut menu = Menu::default();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue, FORMAT, width, height);
    renderer.set_atmosphere(fog_range(opts.radius));
    renderer.reserve_quads(
        &gpu.device,
        &gpu.queue,
        reserve_quads_with_lod(opts.radius, opts.gfx.lod_levels),
    );
    renderer.set_draw_path(headless_draw_path(&gpu, &opts));
    // Scripts use the shadow cache like play (deterministic: a cascade's
    // map is a function of its key and the store's contents), so
    // `shadow_edit.vxs` checks that an edit invalidates it.
    renderer.set_shadow_cache(true);
    let mut ui = UiRenderer::new(&gpu.device, &gpu.queue, GAMMA_FORMAT, &renderer);
    let (mut show_hud, mut show_f3) = (true, false);
    let mut batch = UiBatch::default();
    let mut hud = Hud::default();
    let ring = synthetic_frame_ring();
    let mut target: Option<OffscreenTarget> = None;
    let limits = |w: u32, h: u32| MenuLimits {
        max_ui_scale: crate::ui::ui_scale(w, h),
        gpu_path: gpu_supported,
        quit_label: if save.world.is_some() {
            "Save and Quit"
        } else {
            "Quit"
        },
    };

    // Settles the area and recomputes the view; one script tick.
    macro_rules! sink {
        () => {
            &mut RendererSink {
                renderer: &mut renderer,
                device: &gpu.device,
                queue: &gpu.queue,
            }
        };
    }
    let aspect = |w: u32, h: u32| w as f32 / h as f32;
    // Stand on the ground before the first command.
    script_start(&mut session, aspect(width, height), sink!());

    // World plus UI (HUD, then the menu) of the current tick, repeated
    // until the output holds still (`until_stable`).
    macro_rules! frame_pixels {
        ($t:expr) => {{
            let t: &OffscreenTarget = $t;
            let overlay = prepare_shot(&mut renderer, &session);
            until_stable(|| {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                let frame = renderer.render(
                    &gpu.queue,
                    &mut encoder,
                    &t.view,
                    &session.camera,
                    &overlay,
                    None,
                );
                let scale = crate::ui::effective_ui_scale(us.current.ui_scale, width, height);
                batch.begin(width, height, scale);
                let mut dbg = session.debug_info(frame.visible_chunks);
                let (fps, avg, max) = ring.last_second();
                dbg.fps = fps;
                dbg.avg_ms = avg;
                dbg.max_ms = max;
                dbg.period_ms = 1000.0 / 60.0;
                dbg.gpu = info.name.clone();
                dbg.backend = format!("{:?}", info.backend);
                dbg.present = "offscreen";
                dbg.latency = 1;
                dbg.display = (width, height);
                dbg.hz = 60.0;
                dbg.ui_scale = scale;
                frame.fill_debug(&mut dbg);
                dbg.fog_end = crate::lod::lod_fog_end(
                    session.streamer.config().radius,
                    session.streamer.lod_levels(),
                );
                hud.build(
                    &mut batch,
                    &HudInput {
                        hotbar: &session.sim.hotbar,
                        held_name_alpha: session.held_name_alpha(),
                        show_hud,
                        underwater: session.eye_in_water,
                        can_invert: ui.can_invert(),
                        menu_open: menu.is_open(),
                        debug: show_f3.then_some((&dbg, &ring)),
                    },
                );
                menu.draw(&us.current, &limits(width, height), &mut batch);
                let (quads, runs) = batch.finish();
                ui.prepare(&gpu.device, &gpu.queue, quads, runs, width, height);
                ui.draw(&mut encoder, &t.gamma_view, None);
                gpu.queue.submit([encoder.finish()]);
                t.read_pixels(&gpu.device, &gpu.queue)
            })
            .map(|(p, _)| p)
        }};
    }
    // Applies new user settings like play: the session's part, then the
    // renderer's (quad reserve, draw path), settled.
    macro_rules! apply_settings {
        ($new:expr) => {{
            let new: UserSettings = $new;
            let c = crate::user_settings::changes(&us.current, &new);
            us.current = new;
            if c.contains(Changes::RADIUS) || c.contains(Changes::LOD) {
                renderer.reserve_quads(
                    &gpu.device,
                    &gpu.queue,
                    reserve_quads_with_lod(new.render_distance, new.gfx.lod_levels),
                );
            }
            if c.contains(Changes::DRAW_PATH) {
                renderer.set_draw_path(crate::gpu_cull::resolve(
                    new.gfx.draw_path,
                    gpu_supported,
                    false,
                ));
            }
            session.apply_settings(&new);
            session.update_view(
                1.0,
                aspect(width, height),
                sink!(),
                &mut FrameReport::default(),
            );
        }};
    }
    // Feeds menu events and applies their effects.
    macro_rules! menu_events {
        ($evs:expr) => {{
            let (vw, vh) = {
                let s = crate::ui::effective_ui_scale(us.current.ui_scale, width, height);
                ((width / s) as i32, (height / s) as i32)
            };
            for ev in $evs {
                let mut next = us.current;
                let fx = menu.handle(ev, &mut next, &limits(width, height), vw, vh);
                for e in fx {
                    match e {
                        MenuEffect::Changed(k) | MenuEffect::Commit(k) => {
                            us.touched.insert(k);
                            apply_settings!(next);
                        }
                        MenuEffect::Resume | MenuEffect::Quit => {
                            menu.close();
                            session.paused = false;
                            save_settings(&us)?;
                        }
                    }
                }
                // Values a costly drag moved show in the labels before
                // they are applied.
                if us.current != next && menu.is_open() {
                    us.current = next;
                }
            }
        }};
    }

    for Line { line, step } in steps {
        let a = aspect(width, height);
        match step {
            Step::Size(w, h) => {
                (width, height) = (w, h);
                renderer.resize(&gpu.device, w, h);
                session.update_view(1.0, aspect(w, h), sink!(), &mut FrameReport::default());
            }
            Step::Spawn => {
                session.respawn();
                run_ticks(&mut session, &Actions::default(), 2, a, sink!());
            }
            Step::Tp(feet, look) => {
                if let Some((yaw, pitch)) = look {
                    session.camera.yaw = yaw.to_radians();
                    session.camera.pitch = pitch.to_radians();
                }
                session.sim.teleport(feet);
                session.update_view(1.0, a, sink!(), &mut FrameReport::default());
            }
            Step::Look(yaw, pitch) => {
                session.camera.yaw = yaw.to_radians();
                session.camera.pitch = pitch.to_radians();
                session.update_view(1.0, a, sink!(), &mut FrameReport::default());
            }
            Step::Mode(m) => session.sim.player.set_mode(m),
            Step::Hold(actions, n) => {
                if let Some(t) = session.target {
                    if actions.brk {
                        session.command(Command::Break(t), sink!());
                    } else if actions.place {
                        session.command(Command::Place(t), sink!());
                    }
                    session.update_view(1.0, a, sink!(), &mut FrameReport::default());
                }
                run_ticks(&mut session, &actions, n, a, sink!());
            }
            Step::Tick(n) => run_ticks(&mut session, &Actions::default(), n, a, sink!()),
            Step::Select(n) => {
                session.sim.hotbar.select(n - 1);
                session.sim.slot_changed_at = Some(session.sim.tick);
            }
            Step::Give(b) => {
                let i = session.sim.hotbar.selected as usize;
                session.sim.hotbar.slots[i] = b;
            }
            Step::Break | Step::Place | Step::Pick => {
                let Some(t) = session.target else {
                    log::warn!("script line {line}: no target to {step:?}");
                    continue;
                };
                let cmd = match step {
                    Step::Break => Command::Break(t),
                    Step::Place => Command::Place(t),
                    _ => Command::Pick(t),
                };
                if session.command(cmd, sink!()).is_none() && !matches!(cmd, Command::Pick(_)) {
                    log::info!("script line {line}: {step:?} refused");
                }
                session.update_view(1.0, a, sink!(), &mut FrameReport::default());
            }
            Step::Set(p, b) => {
                if !session.set_block(p, b, sink!()) {
                    bail!("script line {line}: set {p} {b:?} refused (not loaded?)");
                }
                session.update_view(1.0, a, sink!(), &mut FrameReport::default());
            }
            Step::Fill(a, b, block) => {
                let n = session.fill(a, b, block, sink!());
                log::info!("script line {line}: filled {n} blocks");
                session.update_view(
                    1.0,
                    aspect(width, height),
                    sink!(),
                    &mut FrameReport::default(),
                );
            }
            Step::Ui(on) => show_hud = on,
            Step::F3(on) => show_f3 = on,
            Step::Time(cmd) => match cmd {
                TimeCmd::Set(t) => session.sim.day.set_time_of_day(t),
                TimeCmd::Run | TimeCmd::Pause => {
                    session.sim.day.paused = cmd == TimeCmd::Pause;
                    // An explicit choice is saved.
                    if let Some(st) = &mut session.save {
                        st.day_paused_kept = None;
                    }
                }
            },
            Step::Brightness(b) => {
                let mut s = us.current;
                s.gfx.brightness = b;
                apply_settings!(s);
            }
            Step::Menu(cmd) => match cmd {
                MenuCmd::Open => {
                    menu.open();
                    session.paused = true;
                }
                MenuCmd::Close => {
                    menu.close();
                    session.paused = false;
                    save_settings(&us)
                        .with_context(|| format!("script line {line}: menu close"))?;
                }
                MenuCmd::Key(nav, shift) => menu_events!([MenuEvent::Nav(nav, shift)]),
                MenuCmd::Click(x, y) => menu_events!([
                    MenuEvent::Pointer(x, y),
                    MenuEvent::Press,
                    MenuEvent::Release
                ]),
                MenuCmd::Drag(x1, y1, x2, y2) => menu_events!([
                    MenuEvent::Pointer(x1, y1),
                    MenuEvent::Press,
                    MenuEvent::Pointer(x2, y2),
                    MenuEvent::Release
                ]),
            },
            Step::Setting(k, v) => {
                let mut s = us.current;
                s.set(k, &v).map_err(anyhow::Error::msg)?;
                us.touched.insert(k);
                apply_settings!(s);
            }
            Step::Expect(Expect::Menu(want)) => {
                if menu.screen() != want {
                    bail!(
                        "script line {line}: expect failed: menu is {:?}, expected {want:?}",
                        menu.screen()
                    );
                }
            }
            Step::Expect(Expect::Setting(k, v)) => {
                let got = us.current.value(k);
                if got != v {
                    bail!(
                        "script line {line}: expect failed: {} is {got}, expected {v}",
                        k.file_key()
                    );
                }
            }
            Step::Expect(Expect::Matches {
                path,
                levels,
                pixels,
            }) => {
                if target.as_ref().is_none_or(|t| t.size() != (width, height)) {
                    target = Some(OffscreenTarget::new(&gpu.device, width, height));
                }
                let now = frame_pixels!(target.as_ref().expect("created above"))?;
                let then = image::open(&path)
                    .with_context(|| format!("script line {line}: reading {path}"))?
                    .to_rgba8();
                if then.dimensions() != (width, height) {
                    bail!("script line {line}: {path} is not {width}x{height}");
                }
                let (off, total) = pixels_off(&now, then.as_raw(), levels);
                log::info!(
                    "script line {line}: {off} of {total} pixels differ from {path} by more than {levels} levels"
                );
                if off as u64 > pixels {
                    bail!(
                        "script line {line}: expect failed: {off} pixels differ from {path} by more than {levels} levels (allowed {pixels})"
                    );
                }
            }
            // Baked into meshes (or the LOD rings): remesh, settled like
            // any step.
            Step::Ao(_) | Step::Leaves(_) | Step::Greedy(_) | Step::Lod(_) => {
                let mut gfx = session.gfx;
                match step {
                    Step::Ao(on) => gfx.ao = on,
                    Step::Leaves(fancy) => gfx.fancy_leaves = fancy,
                    Step::Greedy(on) => gfx.greedy = on,
                    Step::Lod(n) => gfx.lod_levels = n,
                    _ => unreachable!(),
                }
                // Stored settings follow (greedy is debug-only).
                us.current.gfx.ao = gfx.ao;
                us.current.gfx.fancy_leaves = gfx.fancy_leaves;
                us.current.gfx.lod_levels = gfx.lod_levels;
                renderer.reserve_quads(
                    &gpu.device,
                    &gpu.queue,
                    reserve_quads_with_lod(session.streamer.config().radius, gfx.lod_levels),
                );
                session.set_graphics(gfx);
                session.update_view(1.0, a, sink!(), &mut FrameReport::default());
            }
            Step::Shot(path) => {
                if target.as_ref().is_none_or(|t| t.size() != (width, height)) {
                    target = Some(OffscreenTarget::new(&gpu.device, width, height));
                }
                let pixels = frame_pixels!(target.as_ref().expect("created above"))?;
                if let Some(dir) = std::path::Path::new(&path).parent()
                    && !dir.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(dir)?;
                }
                image::save_buffer(&path, &pixels, width, height, image::ColorType::Rgba8)?;
                log::info!(
                    "script line {line}: saved {path} (feet {:.3}, target {:?})",
                    session.sim.player.feet,
                    session.target.map(|h| h.pos)
                );
            }
            Step::DrawPath(choice) => {
                let supported = crate::gpu_cull::gpu_path_supported(&gpu.adapter);
                renderer.set_draw_path(crate::gpu_cull::resolve(choice, supported, false));
            }
            Step::Expect(Expect::PathsMatch) => {
                if !crate::gpu_cull::gpu_path_supported(&gpu.adapter) {
                    log::warn!("script line {line}: no GPU-driven path here; paths_match skipped");
                    continue;
                }
                if target.as_ref().is_none_or(|t| t.size() != (width, height)) {
                    target = Some(OffscreenTarget::new(&gpu.device, width, height));
                }
                let t = target.as_ref().expect("created above");
                let overlay = prepare_shot(&mut renderer, &session);
                let before = renderer.draw_path();
                let mut world_pixels = |path| -> anyhow::Result<Vec<u8>> {
                    renderer.set_draw_path(path);
                    let mut encoder = gpu.device.create_command_encoder(&Default::default());
                    renderer.render(
                        &gpu.queue,
                        &mut encoder,
                        &t.view,
                        &session.camera,
                        &overlay,
                        None,
                    );
                    gpu.queue.submit([encoder.finish()]);
                    t.read_pixels(&gpu.device, &gpu.queue)
                };
                let mut world_pixels = |path| until_stable(|| world_pixels(path)).map(|(p, _)| p);
                let direct = world_pixels(DrawPath::Direct)?;
                let indirect = world_pixels(DrawPath::Gpu)?;
                renderer.set_draw_path(before);
                let (off, total) = pixels_off(&direct, &indirect, PATHS_MATCH_LEVELS);
                log::info!(
                    "script line {line}: GPU path vs direct: {off} of {total} pixels off by more than {PATHS_MATCH_LEVELS} levels"
                );
                if off as f64 > total as f64 * PATHS_MATCH_SHARE {
                    bail!(
                        "script line {line}: expect failed: the GPU path differs from the direct path in {off} of {total} pixels (> {PATHS_MATCH_LEVELS} levels)"
                    );
                }
            }
            Step::Expect(Expect::QuadsBelow(n)) => {
                let store = renderer.chunk_store();
                let q = store.quad_count() - store.lod_quad_count();
                if q >= n {
                    bail!(
                        "script line {line}: expect failed: {q} full-detail quads, expected < {n}"
                    );
                }
            }
            Step::Expect(e) => {
                check(&session, &e).with_context(|| format!("script line {line}: expect failed"))?
            }
            Step::Save => {
                if session.save.is_none() {
                    bail!("script line {line}: save needs --world <dir>");
                }
                let n = session
                    .save(Some(SAVE_FLUSH_TIMEOUT))
                    .with_context(|| format!("script line {line}: save failed"))?;
                // Take the acknowledgements (one settled update).
                session.update_view(1.0, a, sink!(), &mut FrameReport::default());
                log::info!("script line {line}: saved {n} columns");
            }
            Step::Reload => {
                if session.save.is_none() {
                    bail!("script line {line}: reload needs --world <dir>");
                }
                // Save and drop everything (the lock is released), then
                // reopen the world from disk.
                session
                    .close(sink!())
                    .with_context(|| format!("script line {line}: saving before reload"))?;
                drop(session);
                session = script_session(&opts, save)
                    .with_context(|| format!("script line {line}: reopening the world"))?;
                session.apply_settings(&us.current);
                script_start(&mut session, a, sink!());
                log::info!(
                    "script line {line}: reloaded {}",
                    session.save.as_ref().unwrap().dir.display()
                );
            }
        }
    }
    if session.save.is_some() {
        session
            .close(sink!())
            .context("saving at the end of the script")?;
    }
    println!("script {path}: ok");
    Ok(())
}

/// Runs `n` ticks holding `actions` (press edges on the first), settling
/// the view after each.
fn run_ticks(
    session: &mut Session,
    actions: &Actions,
    n: u32,
    aspect: f32,
    sink: &mut RendererSink,
) {
    for i in 0..n {
        let mut ti = actions.tick_input(i == 0);
        ti.yaw = session.camera.yaw;
        ti.pitch = session.camera.pitch;
        ti.target = session.target;
        let mut r = FrameReport::default();
        session.step(&ti, sink, &mut r);
        session.update_view(1.0, aspect, sink, &mut r);
    }
}

fn check(s: &Session, e: &Expect) -> anyhow::Result<()> {
    let p = &s.sim.player;
    match *e {
        Expect::Block(pos, b) => {
            let got = s.world.block_if_loaded(pos);
            if got != Some(b) {
                bail!("block at {pos} is {got:?}, expected {b:?}");
            }
        }
        Expect::Feet(want, tol) => {
            if (p.feet - want).abs().max_element() > tol {
                bail!("feet at {:.4}, expected {want} ± {tol}", p.feet);
            }
        }
        Expect::Target(want) => {
            let got = s.target.map(|t| t.pos);
            if got != want {
                bail!("target is {got:?}, expected {want:?}");
            }
        }
        Expect::Mode(m) => {
            if p.mode != m {
                bail!("mode is {:?}, expected {m:?}", p.mode);
            }
        }
        Expect::Ground(g) => {
            if p.on_ground != g {
                bail!("on_ground is {}, expected {g}", p.on_ground);
            }
        }
        Expect::Light(pos, sky, block) => {
            let got = s.world.light_at(pos);
            if got != Some((sky, block)) {
                bail!("light at {pos} is {got:?} (sky, block), expected ({sky}, {block})");
            }
        }
        Expect::Source(x, z, want) => {
            let col = crate::chunk::ColumnPos::of_block(x, z);
            let got = s.streamer.column_source(col);
            let ok = match (want, got) {
                (_, None) => false,
                (SourceKind::Generated, Some(g)) => g == "generated",
                (SourceKind::Disk, Some(g)) => g == "disk",
                (SourceKind::Stored, Some(g)) => g == "disk" || g == "memory",
            };
            if !ok {
                bail!(
                    "column of ({x}, {z}) came from {}, expected {want:?}",
                    got.unwrap_or("nowhere (not loaded)")
                );
            }
        }
        Expect::Covered => {
            let view = StreamView::new(&s.camera, 16.0 / 9.0);
            let r = s.streamer.config().radius;
            let end = crate::lod::lod_fog_end(r, s.streamer.lod_levels());
            if let Some(d) = s.streamer.nearest_hole_all_around(&view)
                && d < end
            {
                bail!("uncovered ground {d:.0} blocks away, inside the fog end {end:.0}");
            }
        }
        Expect::QuadsBelow(_)
        | Expect::PathsMatch
        | Expect::Menu(_)
        | Expect::Setting(..)
        | Expect::Matches { .. } => unreachable!("checked by run_script"),
        Expect::Time(t) => {
            let now = s.sim.day.time_of_day();
            let d = (now - t).rem_euclid(DAY_TICKS);
            if d.min(DAY_TICKS - d) > 1.0 {
                bail!("time of day is {now:.1}, expected {t}");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds `until_stable` a scripted sequence of frames.
    fn stable_of(seq: &[u8]) -> (Vec<u8>, usize) {
        let mut it = seq.iter();
        until_stable(|| Ok(vec![*it.next().expect("ran past the script")])).unwrap()
    }

    #[test]
    fn until_stable_waits_for_repeats() {
        // Already stable: three frames.
        assert_eq!(stable_of(&[7, 7, 7]), (vec![7], 3));
        // Early variants (also flipping back) are skipped.
        assert_eq!(stable_of(&[1, 2, 2, 1, 2, 2, 2]), (vec![2], 7));
        // Never settles: stops at the cap with the last frame.
        let flip: Vec<u8> = (0..STABLE_MAX_FRAMES as u8).map(|i| i % 2).collect();
        assert_eq!(stable_of(&flip), (vec![1], STABLE_MAX_FRAMES));
    }

    #[test]
    fn pixels_off_counts_beyond_tolerance() {
        let a = [10, 20, 30, 255, 0, 0, 0, 255, 200, 200, 200, 255];
        let b = [12, 20, 30, 0, 3, 0, 0, 255, 200, 200, 197, 255];
        // Alpha is ignored; 2 levels pass, 3 don't.
        assert_eq!(pixels_off(&a, &b, 2), (2, 3));
        assert_eq!(pixels_off(&a, &b, 3), (0, 3));
    }
}
