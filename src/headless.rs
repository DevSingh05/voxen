//! Headless GPU setup and offscreen rendering. Lets us check visuals (and
//! later run visual regression tests) and benchmark without a window.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};

use crate::atmosphere::fog_range;
use crate::camera::{CamPose, Camera};
use crate::cli::{Scene, WorldOpts};
use crate::frame_log::FrameRing;
use crate::mesh::{MeshStats, build_meshes};
use crate::renderer::{
    Environment, FrameInfo, Renderer, RendererSink, WorldOverlay, device_descriptor,
};
use crate::script::{Actions, Expect, Line, Step, TimeCmd, parse_script};
use crate::session::{FrameReport, Session, Spawn};
use crate::sim::Command;
use crate::sim::time::{DAY_TICKS, DayClock, HEADLESS_START};
use crate::stream::{StreamConfig, StreamView, Streamer, reserve_quads_for};
use crate::ui::UiBatch;
use crate::ui::hud::{Hud, HudInput};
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
        let workers = WorkerPool::default_workers();
        let source = Arc::new(Generator::new(opts.seed));
        let streamer = Streamer::new(StreamConfig::new(opts.radius, workers), source, workers);
        let mut renderer = Renderer::new(&gpu.device, &gpu.queue, FORMAT, width, height);
        renderer.set_atmosphere(fog_range(opts.radius));
        renderer.reserve_quads(&gpu.device, &gpu.queue, reserve_quads_for(opts.radius));
        renderer.set_environment(&headless_environment(&opts));
        let mut world = World::streamed();
        world.set_mesh_opts(opts.gfx.mesh_opts());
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
            static_renderer.set_environment(&headless_environment(&opts));
            let mut world = build_scene(scene, &generator);
            world.set_mesh_opts(opts.gfx.mesh_opts());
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
    let info = renderer.render(
        &gpu.queue,
        &mut encoder,
        &target.view,
        camera,
        &WorldOverlay::default(),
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
pub fn run_script(path: &str, opts: WorldOpts, ui_scale: Option<u32>) -> anyhow::Result<()> {
    let src = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    let steps = parse_script(&src)?;
    let (mut width, mut height) = (1280u32, 720u32);
    let gpu = Gpu::new(false)?;
    let info = gpu.adapter.get_info();
    let generator = Arc::new(Generator::new(opts.seed));
    let (feet, surface) = worldgen::spawn_feet(&generator);
    let workers = WorkerPool::default_workers();
    let streamer = Streamer::new(
        StreamConfig::new(opts.radius, workers),
        generator.clone(),
        workers,
    );
    let spawn = Spawn {
        feet,
        surface,
        yaw_deg: worldgen::spawn_pose(&generator).yaw_deg,
        pitch_deg: 0.0,
    };
    let mut session = Session::new(streamer, spawn).with_generator(generator);
    session.settle = true;
    session.set_graphics(opts.gfx);
    // Scripts start paused at `--time` (default noon): stable output.
    session.sim.day = DayClock::new(opts.time.unwrap_or(HEADLESS_START), opts.day_minutes);
    session.sim.day.paused = true;
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue, FORMAT, width, height);
    renderer.set_atmosphere(fog_range(opts.radius));
    renderer.reserve_quads(&gpu.device, &gpu.queue, reserve_quads_for(opts.radius));
    let mut ui = UiRenderer::new(&gpu.device, &gpu.queue, GAMMA_FORMAT, &renderer);
    let (mut show_hud, mut show_f3) = (true, false);
    let mut batch = UiBatch::default();
    let mut hud = Hud::default();
    let ring = synthetic_frame_ring();
    let mut target: Option<OffscreenTarget> = None;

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
    session.update_view(
        1.0,
        aspect(width, height),
        sink!(),
        &mut FrameReport::default(),
    );
    // Stand on the ground before the first command.
    run_ticks(
        &mut session,
        &Actions::default(),
        2,
        aspect(width, height),
        sink!(),
    );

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
                TimeCmd::Run => session.sim.day.paused = false,
                TimeCmd::Pause => session.sim.day.paused = true,
            },
            Step::Brightness(b) => session.gfx.brightness = b,
            // Both are baked into meshes: remesh (settled like any step).
            Step::Ao(_) | Step::Leaves(_) => {
                let mut gfx = session.gfx;
                match step {
                    Step::Ao(on) => gfx.ao = on,
                    Step::Leaves(fancy) => gfx.fancy_leaves = fancy,
                    _ => unreachable!(),
                }
                session.set_graphics(gfx);
                session.update_view(1.0, a, sink!(), &mut FrameReport::default());
            }
            Step::Shot(path) => {
                if target.as_ref().is_none_or(|t| t.size() != (width, height)) {
                    target = Some(OffscreenTarget::new(&gpu.device, width, height));
                }
                let t = target.as_ref().expect("created above");
                renderer.set_environment(&session.environment(1.0));
                let overlay = WorldOverlay {
                    outline: session.target.map(|h| h.pos),
                    underwater: session.eye_in_water,
                };
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                let frame = renderer.render(
                    &gpu.queue,
                    &mut encoder,
                    &t.view,
                    &session.camera,
                    &overlay,
                    None,
                );
                let scale = crate::ui::effective_ui_scale(ui_scale, width, height);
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
                hud.build(
                    &mut batch,
                    &HudInput {
                        hotbar: &session.sim.hotbar,
                        held_name_alpha: session.held_name_alpha(),
                        show_hud,
                        underwater: session.eye_in_water,
                        can_invert: ui.can_invert(),
                        debug: show_f3.then_some((&dbg, &ring)),
                    },
                );
                let (quads, runs) = batch.finish();
                ui.prepare(&gpu.device, &gpu.queue, quads, runs, width, height);
                ui.draw(&mut encoder, &t.gamma_view, None);
                gpu.queue.submit([encoder.finish()]);
                let pixels = t.read_pixels(&gpu.device, &gpu.queue)?;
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
            Step::Expect(e) => {
                check(&session, &e).with_context(|| format!("script line {line}: expect failed"))?
            }
        }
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
