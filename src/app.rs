//! The window: event loop, surface, input dispatch (to the player, or to
//! the pause/settings menu while it is open), the play [`Session`], the
//! user settings (loaded at start, applied live, saved on resume and
//! exit), the frame's passes, and windowed frame timing
//! (`--log-frame-times`, `--autopilot`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

use anyhow::Context;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use crate::atmosphere::{fog_ending_at, fog_range, follow_fog_end};
use crate::cli::{PlayOpts, SaveOpts, SettingsFile, WorldOpts};
use crate::frame_log::{CSV_HEADER, FrameRing, FrameSample, summarize};
use crate::input::{Input, keys};
use crate::renderer::{FrameInfo, Renderer, RendererSink, WorldOverlay, device_descriptor};
use crate::session::{FrameReport, SaveState, Session, Spawn};
use crate::sim::Command;
use crate::stream::{MAX_RADIUS, MIN_RADIUS, StreamConfig, Streamer, reserve_quads_with_lod};
use crate::ui::hud::{Hud, HudInput};
use crate::ui::menu::{Menu, MenuEffect, MenuEvent, MenuLimits, Nav};
use crate::ui::{UiBatch, effective_ui_scale};
use crate::ui_pass::UiRenderer;
use crate::user_settings::{Changes, SettingKey, SettingsStore, UserSettings};
use crate::workers::WorkerPool;
use crate::worldgen::{self, Generator};

/// Radians of look per raw mouse count.
const MOUSE_SENSITIVITY: f32 = 0.002;

pub fn run(mut opts: WorldOpts, mut play: PlayOpts, save: SaveOpts) -> anyhow::Result<()> {
    // Settings: defaults < the per-user file < the flags (§9.2).
    let path = match &play.settings {
        SettingsFile::Default => crate::user_settings::default_path(),
        SettingsFile::Path(p) => Some(p.clone()),
        SettingsFile::Off => None,
    };
    let settings = SettingsStore::open(
        opts.user_settings(play.ui_scale, play.vsync),
        opts.overrides,
        path.as_deref(),
    );
    if let Some(p) = settings.path() {
        log::info!("settings: {}", p.display());
    }
    opts.apply_user(&settings.current);
    play.ui_scale = settings.current.ui_scale;
    play.vsync = settings.current.vsync;
    let event_loop = EventLoop::new()?;
    // Render continuously, like a game, instead of waiting for OS events.
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App {
        opts,
        play,
        save,
        settings: Some(settings),
        state: None,
        error: None,
    };
    event_loop.run_app(&mut app)?;
    app.error.map_or(Ok(()), Err)
}

struct App {
    opts: WorldOpts,
    play: PlayOpts,
    save: SaveOpts,
    /// Moved into the [`State`] when the window opens.
    settings: Option<SettingsStore>,
    state: Option<State>,
    error: Option<anyhow::Error>,
}

/// `1234567` → `"1,234,567"`, for the title bar.
fn thousands(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// GPU time of the frame's pass groups (shadows, world, bloom, tonemap:
/// `renderer::PassTimers`) from timestamp queries, read back without ever
/// blocking: a ring of 3 query sets. A slot's timestamps are written in
/// frame N, resolved into a buffer by frame N+1's command buffer (on Metal
/// an end-of-pass sample resolved in its own command buffer reads stale),
/// mapped asynchronously, and read a few frames later. A frame with no free
/// slot gets no GPU time.
struct GpuTimer {
    slots: Vec<TimerSlot>,
    /// Nanoseconds per timestamp tick.
    period: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Free,
    /// Timestamps written by this logged frame; resolve next frame.
    Written(u64),
    /// Resolved, waiting for the async map.
    Mapping(u64),
}

struct TimerSlot {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    stage: Stage,
    /// 0 = waiting for the map, 1 = mapped, 2 = map failed.
    mapped: Arc<AtomicU8>,
}

impl GpuTimer {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let slots = (0..3)
            .map(|_| {
                let buffer = |usage| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("frame timestamps"),
                        size: wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT,
                        usage,
                        mapped_at_creation: false,
                    })
                };
                TimerSlot {
                    queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: Some("frame timestamps"),
                        ty: wgpu::QueryType::Timestamp,
                        count: TIMER_QUERIES,
                    }),
                    resolve: buffer(
                        wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    ),
                    readback: buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ),
                    stage: Stage::Free,
                    mapped: Arc::new(AtomicU8::new(0)),
                }
            })
            .collect();
        Self {
            slots,
            period: queue.get_timestamp_period() as f64,
        }
    }

    fn free_slot(&self) -> Option<usize> {
        self.slots.iter().position(|s| s.stage == Stage::Free)
    }

    /// Records the resolve of every slot written last frame (call before
    /// this frame's passes are recorded into `encoder`).
    fn resolve_written(&mut self, encoder: &mut wgpu::CommandEncoder) -> Vec<usize> {
        let mut resolved = Vec::new();
        for (i, s) in self.slots.iter_mut().enumerate() {
            if let Stage::Written(frame) = s.stage {
                encoder.resolve_query_set(&s.queries, 0..TIMER_QUERIES, &s.resolve, 0);
                encoder.copy_buffer_to_buffer(&s.resolve, 0, &s.readback, 0, TIMER_BYTES);
                s.stage = Stage::Mapping(frame);
                resolved.push(i);
            }
        }
        resolved
    }

    /// Starts the async maps of the slots resolved in the submitted frame.
    fn map(&mut self, resolved: &[usize]) {
        for &i in resolved {
            let s = &mut self.slots[i];
            s.mapped.store(0, Ordering::Release);
            let flag = s.mapped.clone();
            s.readback
                .slice(..TIMER_BYTES)
                .map_async(wgpu::MapMode::Read, move |r| {
                    flag.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release);
                });
        }
    }

    /// GPU times (logged frame, ms per pass group) of slots whose maps
    /// finished.
    fn collect(&mut self, out: &mut Vec<(u64, [f64; 4])>) {
        for s in &mut self.slots {
            let Stage::Mapping(frame) = s.stage else {
                continue;
            };
            match s.mapped.load(Ordering::Acquire) {
                0 => continue,
                1 => {
                    if let Ok(data) = s.readback.slice(..TIMER_BYTES).get_mapped_range() {
                        let t: &[u64] = bytemuck::cast_slice(&data);
                        if t[2] != 0 && t[3] > t[2] {
                            let ms = |g: usize| {
                                t[2 * g + 1].saturating_sub(t[2 * g]) as f64 * self.period / 1e6
                            };
                            out.push((frame, [ms(0), ms(1), ms(2), ms(3)]));
                        }
                    }
                    s.readback.unmap();
                }
                _ => {}
            }
            s.stage = Stage::Free;
        }
    }
}

/// Timestamps per frame: begin/end pairs of the renderer's pass groups.
const TIMER_QUERIES: u32 = 2 * crate::renderer::PASS_GROUPS;
const TIMER_BYTES: u64 = 8 * TIMER_QUERIES as u64;

/// `--log-frame-times`: samples since logging started.
struct FrameLog {
    path: Option<String>,
    start: Instant,
    seconds: f64,
    samples: Vec<FrameSample>,
    startup_ms: f64,
    /// Frames that presented nothing (window occluded): a run with many of
    /// them didn't measure the display.
    skipped: u64,
    /// Written and summarised (logging stops, the game goes on).
    done: bool,
}

struct State {
    window: Arc<Window>,
    instance: wgpu::Instance,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
    /// The sRGB view format the world renders to, and the UI's (gamma when
    /// supported).
    world_format: wgpu::TextureFormat,
    ui_format: wgpu::TextureFormat,
    renderer: Renderer,
    ui: UiRenderer,
    batch: UiBatch,
    hud: Hud,
    session: Session,
    input: Input,
    play: PlayOpts,
    mouse_grabbed: bool,
    /// A Shift key is down (F6 goes back an hour); tracked whether or not
    /// the mouse is grabbed.
    shift: bool,
    show_hud: bool,
    show_debug: bool,
    last_frame: Instant,
    /// When the previous `get_current_texture` returned.
    last_acquire: Option<Instant>,
    epoch: Instant,
    ring: FrameRing,
    /// Display refresh period (ms).
    period_ms: f64,
    title_at: Instant,
    /// Stats of the most recent frame, shown in the title and F3.
    last_info: FrameInfo,
    /// Set until everything around the spawn has streamed in (logged once).
    startup: Option<Instant>,
    /// When the spawn area settled and how long that took, until the
    /// autopilot / frame log start (after `--log-warmup`).
    settled: Option<(Instant, f64)>,
    /// Where the fog ends now. Trails `fog_range(R)` after the render
    /// distance is raised, until the new ring is meshed.
    fog_end: f32,
    log: Option<FrameLog>,
    gpu_timer: Option<GpuTimer>,
    gpu_times: Vec<(u64, [f64; 4])>,
    meshes_seen: u64,
    /// Since when column writes have been pending (the title says so after
    /// a second).
    saving_since: Option<Instant>,
    /// The pause/settings menu (Phase 6b) and the settings it edits.
    menu: Menu,
    settings: SettingsStore,
    /// The cursor (physical px), for the menu's pointer.
    cursor: (f64, f64),
    /// Grab the mouse when the left button is released (Resume clicked: a
    /// grab on the press would turn the click into a block break).
    grab_on_release: bool,
    gpu_path_supported: bool,
    /// `VOXEN_VSYNC=0` forces vsync off whatever the setting.
    vsync_env_off: bool,
}

impl State {
    async fn new(
        event_loop: &ActiveEventLoop,
        mut opts: WorldOpts,
        play: PlayOpts,
        save: &SaveOpts,
        settings: SettingsStore,
    ) -> anyhow::Result<Self> {
        // The world directory first: a refused world opens no window.
        let opened = SaveState::open(save, &opts)?;
        let window = Arc::new(
            event_loop.create_window(
                Window::default_attributes()
                    .with_title("voxen")
                    .with_inner_size(winit::dpi::LogicalSize::new(1280, 720)),
            )?,
        );

        let mut desc = wgpu::InstanceDescriptor::new_with_display_handle(Box::new(
            event_loop.owned_display_handle(),
        ));
        desc.flags = crate::renderer::instance_flags();
        let instance = wgpu::Instance::new(desc);
        let surface = instance.create_surface(window.clone())?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await
            .context("no compatible GPU adapter")?;
        let adapter_info = adapter.get_info();
        log::info!("GPU: {adapter_info:?}");
        // GPU timestamps only when logging frame times.
        let (device, queue) = adapter
            .request_device(&device_descriptor(&adapter, play.log_frame_times.is_some()))
            .await?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats[0];
        let world_format = format.add_srgb_suffix();
        // The UI renders through a gamma (non-sRGB) view of the same
        // texture when the backend allows views in another sRGB-ness.
        let gamma_views = adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::SURFACE_VIEW_FORMATS);
        let ui_format = if gamma_views {
            format.remove_srgb_suffix()
        } else {
            world_format
        };
        // VOXEN_VSYNC=0 uncaps the frame rate for benchmarking.
        let vsync_env_off = std::env::var("VOXEN_VSYNC").is_ok_and(|v| v == "0");
        let vsync = play.vsync && !vsync_env_off;
        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            view_formats: if gamma_views {
                vec![world_format, ui_format]
            } else {
                vec![world_format]
            },
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            width: size.width.max(1),
            height: size.height.max(1),
            desired_maximum_frame_latency: play.frame_latency,
            present_mode: if vsync {
                wgpu::PresentMode::AutoVsync
            } else {
                wgpu::PresentMode::AutoNoVsync
            },
        };
        surface.configure(&device, &config);

        let mut renderer =
            Renderer::new(&device, &queue, world_format, config.width, config.height);
        // Play re-renders a shadow cascade only when it changed, and the
        // far ones every other frame while they change.
        renderer.set_shadow_cache(true);
        renderer.set_shadow_stagger(true);
        let gpu_path_supported = crate::gpu_cull::gpu_path_supported(&adapter);
        let ui = UiRenderer::new(&device, &queue, ui_format, &renderer);
        // No blocking world build: the first frames show sky while the
        // columns around the camera stream in, nearest first; the player
        // waits (frozen) until its column is loaded.
        let (store, saved) = match opened {
            Some((store, st)) => (Some(store), Some(st)),
            None => (None, None),
        };
        if let Some(st) = &saved {
            opts.seed = st.meta.seed;
        }
        let generator = Arc::new(Generator::new(opts.seed));
        let (feet, surface_h) = worldgen::spawn_feet(&generator);
        let workers = WorkerPool::default_workers();
        let mut streamer = Streamer::new(
            StreamConfig::new(opts.radius, workers),
            generator.clone(),
            workers,
        );
        if let Some(store) = store {
            streamer = streamer.with_store(store);
        }
        let radius = streamer.config().radius;
        let fog = fog_range(radius);
        renderer.set_atmosphere(fog);
        renderer.set_draw_path(crate::gpu_cull::resolve(
            opts.gfx.draw_path,
            crate::gpu_cull::gpu_path_supported(&adapter),
            true,
        ));
        renderer.reserve_quads(
            &device,
            &queue,
            reserve_quads_with_lod(radius, opts.gfx.lod_levels),
        );
        let spawn = Spawn {
            feet,
            surface: surface_h,
            yaw_deg: worldgen::spawn_pose(&generator).yaw_deg,
            pitch_deg: -10.0,
        };
        let mut session = Session::new(streamer, spawn).with_generator(generator);
        let resumed = saved.as_ref().is_some_and(|st| !st.created);
        if let Some(st) = saved {
            session = session.with_save(st);
        }
        if resumed {
            // The stored clock, unless --time/--day-minutes override it.
            if let Some(t) = opts.time {
                session.sim.day.set_time_of_day(t);
            }
            if opts.day_minutes_given {
                session.sim.day.rate = crate::sim::time::rate_for(opts.day_minutes);
            }
        } else {
            session.sim.day = crate::sim::time::DayClock::new(
                opts.time.unwrap_or(crate::sim::time::PLAY_START),
                opts.day_minutes,
            );
        }
        session.set_graphics(opts.gfx);
        session.camera.fov_y = (opts.fov_deg as f32).to_radians();
        let refresh_mhz = window
            .current_monitor()
            .and_then(|m| m.refresh_rate_millihertz())
            .unwrap_or(60_000);
        let gpu_timer = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| GpuTimer::new(&device, &queue));
        log::info!(
            "seed {:#x}, render distance {radius} chunks, {workers} workers, spawn at {feet:.1?}, {:.1} Hz display",
            opts.seed,
            refresh_mhz as f64 / 1000.0
        );

        Ok(Self {
            window,
            instance,
            surface,
            config,
            device,
            queue,
            adapter_info,
            world_format,
            ui_format,
            renderer,
            ui,
            batch: UiBatch::default(),
            hud: Hud::default(),
            session,
            input: Input::default(),
            play,
            mouse_grabbed: false,
            shift: false,
            show_hud: true,
            show_debug: false,
            last_frame: Instant::now(),
            last_acquire: None,
            epoch: Instant::now(),
            ring: FrameRing::default(),
            period_ms: 1e6 / refresh_mhz as f64,
            title_at: Instant::now(),
            last_info: FrameInfo::default(),
            startup: Some(Instant::now()),
            settled: None,
            fog_end: fog.1,
            log: None,
            gpu_timer,
            gpu_times: Vec::new(),
            meshes_seen: 0,
            saving_since: None,
            menu: Menu::default(),
            settings,
            cursor: (0.0, 0.0),
            grab_on_release: false,
            gpu_path_supported,
            vsync_env_off,
        })
    }

    /// The UI scale now (the setting, capped to fit).
    fn ui_scale(&self) -> u32 {
        effective_ui_scale(
            self.settings.current.ui_scale,
            self.config.width,
            self.config.height,
        )
    }

    fn menu_limits(&self) -> MenuLimits {
        MenuLimits {
            max_ui_scale: crate::ui::ui_scale(self.config.width, self.config.height),
            gpu_path: self.gpu_path_supported,
            quit_label: if self.session.save.is_some() {
                "Save and Quit"
            } else {
                "Quit"
            },
        }
    }

    /// Esc or focus loss in play: the pause screen, cursor released, the
    /// simulation paused (streaming and rendering go on).
    fn open_menu(&mut self) {
        if !self.menu.is_open() {
            self.menu.open();
            self.session.paused = true;
        }
        self.set_mouse_grab(false);
    }

    /// Feeds one event to the open menu and acts on its effects. Returns
    /// false to quit.
    fn menu_event(&mut self, ev: MenuEvent) -> bool {
        let s = self.ui_scale() as i32;
        let (vw, vh) = (self.config.width as i32 / s, self.config.height as i32 / s);
        let lim = self.menu_limits();
        let mut next = self.settings.current;
        let fx = self.menu.handle(ev, &mut next, &lim, vw, vh);
        let mut keep_running = true;
        for e in fx {
            match e {
                MenuEffect::Changed(k) | MenuEffect::Commit(k) => {
                    self.settings.touched.insert(k);
                    self.apply_settings(next);
                }
                MenuEffect::Resume => {
                    self.session.paused = false;
                    self.save_settings();
                    // A click's grab waits for the button's release.
                    if matches!(ev, MenuEvent::Press) {
                        self.grab_on_release = true;
                    } else {
                        self.set_mouse_grab(true);
                    }
                }
                MenuEffect::Quit => {
                    self.save_settings();
                    keep_running = false;
                }
            }
        }
        // `current` stays the applied settings: a costly slider's dragged
        // value lives in the menu (`Menu::shown`) until its `Commit`, so
        // the release applies it and the UI scale (read from `current`)
        // never changes under the pointer mid-drag.
        keep_running
    }

    /// Applies new settings live (§9.1 `Changes`): the session's part
    /// (graphics, radius, fov), the quad reserve, the draw path, vsync.
    /// The UI scale and the shadow/bloom uniforms are read each frame.
    fn apply_settings(&mut self, new: UserSettings) {
        let c = crate::user_settings::changes(&self.settings.current, &new);
        self.settings.current = new;
        if c.is_empty() {
            return;
        }
        if c.contains(Changes::RADIUS) || c.contains(Changes::LOD) {
            // Room for the new disc and rings before they stream in.
            self.renderer.reserve_quads(
                &self.device,
                &self.queue,
                reserve_quads_with_lod(new.render_distance, new.gfx.lod_levels),
            );
        }
        self.session.apply_settings(&new);
        if c.contains(Changes::DRAW_PATH) {
            self.renderer.set_draw_path(crate::gpu_cull::resolve(
                new.gfx.draw_path,
                self.gpu_path_supported,
                true,
            ));
        }
        if c.contains(Changes::SURFACE) {
            // Between frames: no surface texture is held here.
            self.config.present_mode = if new.vsync && !self.vsync_env_off {
                wgpu::PresentMode::AutoVsync
            } else {
                wgpu::PresentMode::AutoNoVsync
            };
            self.surface.configure(&self.device, &self.config);
        }
        log::info!("settings: {new:?}");
    }

    /// Writes the settings file (resume, quit, exit).
    fn save_settings(&self) {
        match self.settings.save() {
            Ok(true) => log::info!("settings saved"),
            Ok(false) => {}
            Err(e) => log::error!("saving settings failed: {e}"),
        }
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return; // minimized
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.renderer.resize(&self.device, width, height);
    }

    fn set_mouse_grab(&mut self, grab: bool) {
        if grab {
            // macOS supports Locked; other platforms may only support Confined.
            let result = self
                .window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| self.window.set_cursor_grab(CursorGrabMode::Confined));
            if let Err(e) = result {
                log::warn!("could not grab cursor: {e}");
                return;
            }
        } else {
            let _ = self.window.set_cursor_grab(CursorGrabMode::None);
            // Held keys and buttons would never see their release.
            self.input.clear();
        }
        self.window.set_cursor_visible(!grab);
        self.mouse_grabbed = grab;
    }

    /// `-`/`=` change the render distance by 2 chunks (a setting, so it
    /// persists). The fog follows in `frame` (see [`follow_fog_end`]).
    fn change_radius(&mut self, delta: i32) {
        let r = self.settings.current.render_distance as i32 + delta;
        let r = r.clamp(MIN_RADIUS as i32, MAX_RADIUS as i32) as u32;
        let mut s = self.settings.current;
        s.render_distance = r;
        self.settings.touched.insert(SettingKey::RenderDistance);
        self.apply_settings(s);
        log::info!("render distance {r} chunks ({} blocks)", r * 32);
    }

    /// A click's press edge: break/place/pick the shown target now, so the
    /// edit is on screen in this frame.
    fn click(&mut self, button: MouseButton) {
        let Some(t) = self.session.target else {
            return;
        };
        let cmd = match button {
            MouseButton::Left => Command::Break(t),
            MouseButton::Right => Command::Place(t),
            MouseButton::Middle => Command::Pick(t),
            _ => return,
        };
        let mut sink = RendererSink {
            renderer: &mut self.renderer,
            device: &self.device,
            queue: &self.queue,
        };
        self.session.command(cmd, &mut sink);
    }

    /// One frame: simulate and stream, render, record timing. Returns false
    /// when the app should exit (autopilot finished).
    fn frame(&mut self) -> bool {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f64();
        self.last_frame = now;
        let aspect = self.renderer.aspect();
        let report = {
            let mut sink = RendererSink {
                renderer: &mut self.renderer,
                device: &self.device,
                queue: &self.queue,
            };
            self.session.frame(dt, &mut self.input, aspect, &mut sink)
        };
        self.follow_fog();
        self.on_startup();
        let Some(times) = self.render() else {
            // Occluded or reconfiguring: nothing presented, but a timed run
            // must still end.
            if let Some(log) = &mut self.log {
                log.skipped += 1;
            }
            return self.check_log_end();
        };
        let st = self.session.streamer.stats();
        let meshes = st.chunks_meshed + st.empty_meshes;
        let applied = meshes - self.meshes_seen;
        self.meshes_seen = meshes;
        self.ring.push(
            (times.acquired - self.epoch).as_secs_f64(),
            times.interval_ms,
        );
        if let Some(t) = &mut self.gpu_timer {
            t.collect(&mut self.gpu_times);
        }
        let upload_bytes = self.renderer.chunk_store_mut().take_upload_bytes();
        if let Some(log) = &mut self.log
            && !log.done
        {
            for (frame, [shadow, world, bloom, tonemap]) in self.gpu_times.drain(..) {
                if let Some(s) = log.samples.get_mut(frame as usize) {
                    s.gpu_ms = Some(world);
                    s.shadow_gpu_ms = Some(shadow);
                    s.post_gpu_ms = Some(bloom + tonemap);
                }
            }
            log.samples.push(FrameSample {
                t: (times.acquired - log.start).as_secs_f64(),
                interval_ms: times.interval_ms,
                acquire_ms: times.acquire_ms,
                sim_ms: ms(report.sim),
                ticks: report.ticks,
                edit_ms: ms(report.edit),
                stream_ms: ms(report.stream),
                ui_ms: times.ui_ms,
                record_ms: times.record_ms,
                submit_ms: times.submit_ms,
                gpu_ms: None,
                shadow_gpu_ms: None,
                post_gpu_ms: None,
                upload_bytes,
                meshes_applied: applied as u32,
                pending: st.pending as u32,
                in_flight: st.in_flight as u32,
            });
        } else {
            self.gpu_times.clear();
        }
        self.update_title(&report);
        self.check_log_end()
    }

    fn follow_fog(&mut self) {
        let r = self.session.streamer.config().radius;
        let target = crate::lod::lod_fog_end(r, self.session.streamer.wanted_lod_levels());
        self.renderer.set_full_detail_fog(Some(fog_range(r)));
        if self.fog_end != target {
            let view = crate::stream::StreamView::new(&self.session.camera, self.renderer.aspect());
            let hole = (target > self.fog_end)
                .then(|| self.session.streamer.nearest_hole_all_around(&view))
                .flatten();
            let end = follow_fog_end(self.fog_end, target, hole);
            if end != self.fog_end {
                self.fog_end = end;
                self.renderer.set_atmosphere(fog_ending_at(end));
            }
        }
    }

    /// Once the area around the spawn has streamed in: log it, then (after
    /// `--log-warmup`) start the autopilot and the frame-time log if asked.
    fn on_startup(&mut self) {
        if let Some(t) = self.startup {
            if !self.session.streamer.is_settled() || !self.session.sim.player.spawned {
                return;
            }
            let st = self.session.streamer.stats();
            let startup_ms = ms(t.elapsed());
            log::info!(
                "initial area streamed in {startup_ms:.0} ms: {} columns, {} meshes",
                st.loaded_columns,
                st.chunks_meshed
            );
            self.startup = None;
            if self.play.autopilot || self.play.log_frame_times.is_some() {
                self.settled = Some((Instant::now(), startup_ms));
            }
        }
        let Some((at, startup_ms)) = self.settled else {
            return;
        };
        if at.elapsed().as_secs_f64() < self.play.log_warmup {
            return;
        }
        self.settled = None;
        if self.play.autopilot {
            self.session.start_autopilot();
            log::info!("autopilot: flying for {:.0} s", self.play.log_seconds);
        }
        if self.play.log_frame_times.is_some() || self.play.autopilot {
            self.log = Some(FrameLog {
                path: self.play.log_frame_times.clone(),
                start: Instant::now(),
                seconds: self.play.log_seconds,
                samples: Vec::with_capacity((self.play.log_seconds * 250.0) as usize),
                startup_ms,
                skipped: 0,
                done: false,
            });
        }
    }

    /// Writes the log when its time is up; with `--autopilot`, exits.
    fn check_log_end(&mut self) -> bool {
        let Some(log) = &mut self.log else {
            return true;
        };
        let elapsed = match self.session.autopilot_seconds() {
            Some(s) => s,
            None => log.start.elapsed().as_secs_f64(),
        };
        if log.done || elapsed < log.seconds {
            return true;
        }
        log.done = true;
        let mut summary = format!(
            "startup_ms: {:.1}\nwarmup_s: {}\nskipped_frames: {}\nradius: {}\nframe_latency: {}\nautopilot: {}\n",
            log.startup_ms,
            self.play.log_warmup,
            log.skipped,
            self.session.streamer.config().radius,
            self.play.frame_latency,
            self.play.autopilot
        );
        summary.push_str(&summarize(&log.samples, self.period_ms));
        print!("{summary}");
        if let Some(path) = &log.path {
            let mut csv = String::with_capacity(log.samples.len() * 120);
            csv.push_str(CSV_HEADER);
            csv.push('\n');
            for (i, s) in log.samples.iter().enumerate() {
                csv.push_str(&s.csv_line(i as u64));
                csv.push('\n');
            }
            let written = std::fs::write(path, csv)
                .and_then(|_| std::fs::write(format!("{path}.summary.txt"), &summary));
            match written {
                Ok(()) => log::info!(
                    "frame times written to {path} ({} frames)",
                    log.samples.len()
                ),
                Err(e) => log::error!("writing {path}: {e}"),
            }
        }
        !self.play.autopilot
    }

    fn update_title(&mut self, report: &FrameReport) {
        if std::env::var("VOXEN_NOTITLE").is_ok()
            || self.title_at.elapsed() < Duration::from_millis(500)
        {
            return;
        }
        self.title_at = Instant::now();
        let (fps, avg, _) = self.ring.last_second();
        let p = self.session.sim.player.feet;
        let st = self.session.streamer.stats();
        let player = &self.session.sim.player;
        let mode = if player.frozen || !player.spawned || report.frozen {
            "Loading terrain"
        } else {
            player.mode.name()
        };
        // Refused meshes are missing terrain; only shown when they happen.
        let mut rejected = if st.rejected > 0 {
            format!(" | {} meshes refused", st.rejected)
        } else {
            String::new()
        };
        // Column writes still pending after a second (slow disk, big save).
        if st.saves_pending > 0 {
            let since = *self.saving_since.get_or_insert_with(Instant::now);
            if since.elapsed() > Duration::from_secs(1) {
                rejected += &format!(" · saving {}", st.saves_pending);
            }
        } else {
            self.saving_since = None;
        }
        let lod = match self.session.streamer.lod_levels() {
            0 => String::new(),
            n => format!(" lod {n}"),
        };
        self.window.set_title(&format!(
            "voxen | {fps:.0} fps ({avg:.2} ms) | {mode} | rd {}{lod} | chunks {} drawn / {} loaded | jobs {} running, {} pending{rejected} | {:.1} {:.1} {:.1}",
            self.session.streamer.config().radius,
            thousands(self.last_info.visible_chunks as usize),
            thousands(st.loaded_chunks),
            st.in_flight,
            thousands(st.pending),
            p.x,
            p.y,
            p.z
        ));
    }

    /// Acquires, records the world and UI passes, submits and presents.
    fn render(&mut self) -> Option<RenderTimes> {
        let t_acquire = Instant::now();
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => frame,
            // Window hidden: skip this frame, without spinning the CPU.
            wgpu::CurrentSurfaceTexture::Occluded => {
                std::thread::sleep(Duration::from_millis(5));
                return None;
            }
            // GPU busy: skip this frame.
            wgpu::CurrentSurfaceTexture::Timeout => return None,
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                drop(frame);
                self.surface.configure(&self.device, &self.config);
                return None;
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.device, &self.config);
                return None;
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                match self.instance.create_surface(self.window.clone()) {
                    Ok(surface) => {
                        self.surface = surface;
                        self.surface.configure(&self.device, &self.config);
                    }
                    Err(e) => log::error!("failed to recreate surface: {e}"),
                }
                return None;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                log::error!("surface validation error");
                return None;
            }
        };
        let acquired = Instant::now();
        let interval_ms = self.last_acquire.map_or(0.0, |t| ms(acquired - t));
        self.last_acquire = Some(acquired);

        // UI batch.
        let t_ui = Instant::now();
        let (w, h) = (self.config.width, self.config.height);
        let scale = self.ui_scale();
        self.batch.begin(w, h, scale);
        let debug = self.show_debug.then(|| {
            let mut d = self.session.debug_info(self.last_info.visible_chunks);
            let (fps, avg, max) = self.ring.last_second();
            d.fps = fps;
            d.avg_ms = avg;
            d.max_ms = max;
            d.period_ms = self.period_ms;
            d.gpu = self.adapter_info.name.clone();
            d.backend = format!("{:?}", self.adapter_info.backend);
            d.present = match self.config.present_mode {
                wgpu::PresentMode::AutoNoVsync | wgpu::PresentMode::Immediate => "Immediate",
                _ => "Fifo",
            };
            d.latency = self.config.desired_maximum_frame_latency;
            d.display = (w, h);
            d.hz = 1000.0 / self.period_ms;
            d.ui_scale = scale;
            self.last_info.fill_debug(&mut d);
            d.fog_end = self.fog_end;
            d
        });
        self.hud.build(
            &mut self.batch,
            &HudInput {
                hotbar: &self.session.sim.hotbar,
                held_name_alpha: self.session.held_name_alpha(),
                show_hud: self.show_hud,
                underwater: self.session.eye_in_water,
                can_invert: self.ui.can_invert(),
                menu_open: self.menu.is_open(),
                debug: debug.as_ref().map(|d| (d, &self.ring)),
            },
        );
        let lim = self.menu_limits();
        self.menu
            .draw(&self.settings.current, &lim, &mut self.batch);
        let (quads, runs) = self.batch.finish();
        self.ui
            .prepare(&self.device, &self.queue, quads, runs, w, h);
        let ui_ms = ms(t_ui.elapsed());

        // World + UI passes.
        let t_record = Instant::now();
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(self.world_format),
            ..Default::default()
        });
        let ui_view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(self.ui_format),
            ..Default::default()
        });
        let overlay = WorldOverlay {
            outline: self
                .session
                .target
                .filter(|_| self.show_hud && !self.menu.is_open())
                .map(|t| t.pos),
            underwater: self.session.eye_in_water,
        };
        let logging = self.log.as_ref().is_some_and(|l| !l.done);
        let slot = self
            .gpu_timer
            .as_ref()
            .filter(|_| logging)
            .and_then(GpuTimer::free_slot);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let resolved = self
            .gpu_timer
            .as_mut()
            .map_or_else(Vec::new, |t| t.resolve_written(&mut encoder));
        let ts = slot.map(|i| crate::renderer::PassTimers {
            set: &self.gpu_timer.as_ref().unwrap().slots[i].queries,
            base: 0,
        });
        self.renderer
            .set_environment(&self.session.environment(self.session.clock.alpha()));
        self.last_info = self.renderer.render(
            &self.queue,
            &mut encoder,
            &view,
            &self.session.camera,
            &overlay,
            ts,
        );
        self.ui.draw(&mut encoder, &ui_view, None);
        let cmd = encoder.finish();
        let record_ms = ms(t_record.elapsed());

        let t_submit = Instant::now();
        self.queue.submit([cmd]);
        self.window.pre_present_notify();
        self.queue.present(frame);
        if let Some(t) = &mut self.gpu_timer {
            t.map(&resolved);
            if let Some(i) = slot {
                let frame_no = self.log.as_ref().map_or(0, |l| l.samples.len() as u64);
                t.slots[i].stage = Stage::Written(frame_no);
            }
        }
        // Non-blocking: runs completion callbacks, which return the upload
        // belt's staging chunks and finish timestamp maps.
        if let Err(e) = self.device.poll(wgpu::PollType::Poll) {
            log::warn!("device poll failed: {e}");
        }
        let submit_ms = ms(t_submit.elapsed());
        Some(RenderTimes {
            acquired,
            interval_ms,
            acquire_ms: ms(acquired - t_acquire),
            ui_ms,
            record_ms,
            submit_ms,
        })
    }
}

struct RenderTimes {
    acquired: Instant,
    interval_ms: f64,
    acquire_ms: f64,
    ui_ms: f64,
    record_ms: f64,
    submit_ms: f64,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let Some(settings) = self.settings.take() else {
            return;
        };
        match pollster::block_on(State::new(
            event_loop,
            self.opts,
            self.play.clone(),
            &self.save,
            settings,
        )) {
            Ok(state) => {
                state.window.request_redraw();
                self.state = Some(state);
            }
            Err(e) => {
                self.error = Some(e);
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => state.resize(size.width, size.height),
            // Pause on focus loss (like Minecraft), unless nothing was
            // being played (the cursor was already free).
            WindowEvent::Focused(false) => {
                if state.mouse_grabbed {
                    state.open_menu();
                } else {
                    state.set_mouse_grab(false);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                state.cursor = (position.x, position.y);
                if state.menu.is_open() {
                    let s = state.ui_scale() as f64;
                    let ev = MenuEvent::Pointer((position.x / s) as i32, (position.y / s) as i32);
                    state.menu_event(ev);
                }
            }
            WindowEvent::MouseInput {
                state: button_state,
                button,
                ..
            } => {
                if state.menu.is_open() {
                    if button == MouseButton::Left {
                        let ev = match button_state {
                            ElementState::Pressed => MenuEvent::Press,
                            ElementState::Released => MenuEvent::Release,
                        };
                        if !state.menu_event(ev) {
                            event_loop.exit();
                        }
                    }
                    return;
                }
                if state.grab_on_release {
                    if button == MouseButton::Left && button_state == ElementState::Released {
                        state.grab_on_release = false;
                        state.set_mouse_grab(true);
                    }
                    return;
                }
                if !state.mouse_grabbed {
                    // The click that grabs the mouse never reaches the game.
                    if button_state == ElementState::Pressed && button == MouseButton::Left {
                        state.set_mouse_grab(true);
                    }
                    return;
                }
                state.input.button(button, button_state);
                if button_state == ElementState::Pressed {
                    state.click(button);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if state.menu.is_open() {
                    let steps = match delta {
                        winit::event::MouseScrollDelta::LineDelta(_, y) => y.round() as i32,
                        winit::event::MouseScrollDelta::PixelDelta(p) => {
                            (p.y / crate::input::WHEEL_PIXELS_PER_STEP).round() as i32
                        }
                    };
                    if steps != 0 {
                        state.menu_event(MenuEvent::Wheel(steps));
                    }
                } else if state.mouse_grabbed {
                    let scale = state.window.scale_factor();
                    state.input.wheel(delta, scale);
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state: key_state,
                        repeat,
                        ..
                    },
                ..
            } => {
                if matches!(code, KeyCode::ShiftLeft | KeyCode::ShiftRight) {
                    state.shift = key_state == ElementState::Pressed;
                }
                // The open menu takes the keyboard (arrows may repeat);
                // F-keys keep working behind it.
                let f_key = matches!(
                    code,
                    keys::HIDE_HUD
                        | keys::DEBUG
                        | keys::TIME_SKIP
                        | keys::TIME_PAUSE
                        | keys::TOGGLE_AO
                        | keys::TOGGLE_LEAVES
                        | keys::BRIGHTNESS
                        | keys::CYCLE_LOD
                );
                if state.menu.is_open() && !f_key {
                    if key_state == ElementState::Pressed {
                        let nav = match code {
                            KeyCode::ArrowUp | KeyCode::KeyW => Some(Nav::Up),
                            KeyCode::ArrowDown | KeyCode::KeyS => Some(Nav::Down),
                            KeyCode::ArrowLeft | KeyCode::KeyA => Some(Nav::Left),
                            KeyCode::ArrowRight | KeyCode::KeyD => Some(Nav::Right),
                            KeyCode::Enter | KeyCode::NumpadEnter | KeyCode::Space if !repeat => {
                                Some(Nav::Activate)
                            }
                            KeyCode::Escape if !repeat => Some(Nav::Back),
                            _ => None,
                        };
                        if let Some(n) = nav
                            && !state.menu_event(MenuEvent::Nav(n, state.shift))
                        {
                            event_loop.exit();
                        }
                    }
                    return;
                }
                if key_state == ElementState::Pressed && !repeat {
                    match code {
                        KeyCode::Escape => state.open_menu(),
                        KeyCode::Minus | KeyCode::NumpadSubtract => state.change_radius(-2),
                        KeyCode::Equal | KeyCode::NumpadAdd => state.change_radius(2),
                        keys::HIDE_HUD => state.show_hud = !state.show_hud,
                        keys::DEBUG => state.show_debug = !state.show_debug,
                        keys::TIME_SKIP => {
                            let h = if state.shift { -1 } else { 1 };
                            state.session.sim.day.skip_hours(h);
                        }
                        keys::TIME_PAUSE => {
                            let day = &mut state.session.sim.day;
                            day.paused = !day.paused;
                        }
                        keys::TOGGLE_AO
                        | keys::TOGGLE_LEAVES
                        | keys::BRIGHTNESS
                        | keys::CYCLE_LOD => {
                            // The same settings the menu edits: they persist.
                            let mut s = state.settings.current;
                            let key = match code {
                                keys::TOGGLE_AO => {
                                    s.gfx.ao = !s.gfx.ao;
                                    SettingKey::Ao
                                }
                                keys::TOGGLE_LEAVES => {
                                    s.gfx.fancy_leaves = !s.gfx.fancy_leaves;
                                    SettingKey::Leaves
                                }
                                keys::CYCLE_LOD => {
                                    s.gfx.cycle_lod();
                                    SettingKey::Lod
                                }
                                _ => {
                                    s.gfx.cycle_brightness();
                                    SettingKey::Brightness
                                }
                            };
                            state.settings.touched.insert(key);
                            state.apply_settings(s);
                        }
                        _ => {}
                    }
                }
                // Game keys only drive the player while it has the mouse;
                // with the cursor released (Esc) W/Space must not walk or
                // jump. Releases need no routing: ungrabbing cleared Input.
                if state.mouse_grabbed {
                    state.input.key(code, key_state);
                }
            }
            WindowEvent::RedrawRequested => {
                if !state.frame() {
                    event_loop.exit();
                    return;
                }
                state.window.request_redraw();
            }
            _ => {}
        }
    }

    /// Every orderly exit (window close, ⌘Q, Quit, autopilot end) passes
    /// here: save the settings and the world, and wait for the writes.
    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        state.save_settings();
        if state.session.save.is_none() {
            return;
        }
        let t = Instant::now();
        let mut sink = RendererSink {
            renderer: &mut state.renderer,
            device: &state.device,
            queue: &state.queue,
        };
        match state.session.close(&mut sink) {
            Ok(()) => log::info!("world saved in {:.0} ms", ms(t.elapsed())),
            Err(e) => {
                log::error!("saving the world at exit failed: {e:#}");
                self.error.get_or_insert(e);
            }
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        // Raw mouse deltas: unaffected by OS acceleration or the cursor
        // hitting the screen edge. Look is per frame, never interpolated.
        if let (Some(state), DeviceEvent::MouseMotion { delta: (dx, dy) }) =
            (self.state.as_mut(), event)
            && state.mouse_grabbed
        {
            state
                .session
                .camera
                .rotate(dx as f32 * MOUSE_SENSITIVITY, dy as f32 * MOUSE_SENSITIVITY);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn thousands_separators() {
        assert_eq!(super::thousands(0), "0");
        assert_eq!(super::thousands(999), "999");
        assert_eq!(super::thousands(1000), "1,000");
        assert_eq!(super::thousands(1234567), "1,234,567");
    }
}
