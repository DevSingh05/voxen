use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use crate::atmosphere::{fog_ending_at, fog_range, follow_fog_end};
use crate::camera::{Camera, FlyController};
use crate::cli::WorldOpts;
use crate::input::Input;
use crate::renderer::{FrameInfo, Renderer, RendererSink, device_descriptor};
use crate::stream::{
    MAX_RADIUS, MIN_RADIUS, StreamConfig, StreamView, Streamer, reserve_quads_for,
};
use crate::workers::WorkerPool;
use crate::world::World;
use crate::worldgen::{self, Generator};

pub fn run(opts: WorldOpts) -> anyhow::Result<()> {
    let event_loop = EventLoop::new()?;
    // Render continuously, like a game, instead of waiting for OS events.
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App {
        opts,
        state: None,
        error: None,
    };
    event_loop.run_app(&mut app)?;
    app.error.map_or(Ok(()), Err)
}

struct App {
    opts: WorldOpts,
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

/// Counts frames and reports the average FPS and frame time twice a second.
struct FrameStats {
    frames: u32,
    since: Instant,
}

impl FrameStats {
    fn tick(&mut self) -> Option<(f64, f64)> {
        self.frames += 1;
        let elapsed = self.since.elapsed();
        (elapsed >= Duration::from_millis(500)).then(|| {
            let fps = self.frames as f64 / elapsed.as_secs_f64();
            let ms = elapsed.as_secs_f64() * 1000.0 / self.frames as f64;
            *self = FrameStats {
                frames: 0,
                since: Instant::now(),
            };
            (fps, ms)
        })
    }
}

struct State {
    window: Arc<Window>,
    instance: wgpu::Instance,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Renderer,
    world: World,
    streamer: Streamer,
    camera: Camera,
    controller: FlyController,
    input: Input,
    mouse_grabbed: bool,
    last_frame: Instant,
    stats: FrameStats,
    /// Stats of the most recent frame, shown in the title.
    last_info: FrameInfo,
    /// Set until everything around the spawn has streamed in (logged once).
    startup: Option<Instant>,
    /// Where the fog ends now. Trails `fog_range(R)` after the render
    /// distance is raised, until the new ring is meshed.
    fog_end: f32,
}

impl State {
    async fn new(event_loop: &ActiveEventLoop, opts: WorldOpts) -> anyhow::Result<Self> {
        let window = Arc::new(
            event_loop.create_window(
                Window::default_attributes()
                    .with_title("voxen")
                    .with_inner_size(winit::dpi::LogicalSize::new(1280, 720)),
            )?,
        );

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(
            Box::new(event_loop.owned_display_handle()),
        ));
        let surface = instance.create_surface(window.clone())?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await
            .context("no compatible GPU adapter")?;
        log::info!("GPU: {:?}", adapter.get_info());
        let (device, queue) = adapter
            .request_device(&device_descriptor(&adapter, false))
            .await?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats[0];
        // VOXEN_VSYNC=0 uncaps the frame rate for benchmarking.
        let vsync = std::env::var("VOXEN_VSYNC").map_or(true, |v| v != "0");
        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            // Render through an sRGB view so shader output is gamma-correct.
            view_formats: vec![format.add_srgb_suffix()],
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            width: size.width.max(1),
            height: size.height.max(1),
            desired_maximum_frame_latency: 2,
            present_mode: if vsync {
                wgpu::PresentMode::AutoVsync
            } else {
                wgpu::PresentMode::AutoNoVsync
            },
        };
        surface.configure(&device, &config);

        let mut renderer = Renderer::new(
            &device,
            &queue,
            format.add_srgb_suffix(),
            config.width,
            config.height,
        );
        // No blocking world build: the first frames show sky while the
        // columns around the camera stream in, nearest first.
        let generator = Arc::new(Generator::new(opts.seed));
        let spawn = worldgen::spawn_pose(&generator);
        let workers = WorkerPool::default_workers();
        let streamer = Streamer::new(StreamConfig::new(opts.radius, workers), generator, workers);
        let radius = streamer.config().radius;
        let fog = fog_range(radius);
        renderer.set_atmosphere(fog);
        renderer.reserve_quads(&device, &queue, reserve_quads_for(radius));
        log::info!(
            "seed {:#x}, render distance {radius} chunks, {workers} workers, spawn at {:.1?}",
            opts.seed,
            spawn.pos
        );

        Ok(Self {
            window,
            instance,
            surface,
            config,
            device,
            queue,
            renderer,
            world: World::new(),
            streamer,
            camera: Camera::from_pose(spawn),
            controller: FlyController::default(),
            input: Input::default(),
            mouse_grabbed: false,
            last_frame: Instant::now(),
            stats: FrameStats {
                frames: 0,
                since: Instant::now(),
            },
            last_info: FrameInfo::default(),
            startup: Some(Instant::now()),
            fog_end: fog.1,
        })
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
        }
        self.window.set_cursor_visible(!grab);
        self.mouse_grabbed = grab;
    }

    /// `-`/`=` change the render distance by 2 chunks. The fog follows in
    /// `update` (see [`follow_fog_end`]).
    fn change_radius(&mut self, delta: i32) {
        let r = self.streamer.config().radius as i32 + delta;
        let r = r.clamp(MIN_RADIUS as i32, MAX_RADIUS as i32) as u32;
        if r == self.streamer.config().radius {
            return;
        }
        self.streamer.set_radius(r);
        self.renderer
            .reserve_quads(&self.device, &self.queue, reserve_quads_for(r));
        log::info!("render distance {r} chunks ({} blocks)", r * 32);
    }

    fn update(&mut self) {
        let now = Instant::now();
        // Clamp so a long stall (window drag, breakpoint) doesn't teleport us.
        let dt = (now - self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;
        self.controller.update(&mut self.camera, &self.input, dt);

        let view = StreamView::new(&self.camera, self.renderer.aspect());
        let mut sink = RendererSink {
            renderer: &mut self.renderer,
            device: &self.device,
            queue: &self.queue,
        };
        self.streamer.tick(&mut self.world, &view, &mut sink);
        let target = fog_range(self.streamer.config().radius).1;
        if self.fog_end != target {
            let hole = (target > self.fog_end)
                .then(|| self.streamer.nearest_hole_all_around(&view))
                .flatten();
            let end = follow_fog_end(self.fog_end, target, hole);
            if end != self.fog_end {
                self.fog_end = end;
                self.renderer.set_atmosphere(fog_ending_at(end));
            }
        }
        if let Some(t) = self.startup
            && self.streamer.is_settled()
        {
            let st = self.streamer.stats();
            log::info!(
                "initial area streamed in {:.0} ms: {} columns, {} meshes",
                t.elapsed().as_secs_f64() * 1e3,
                st.loaded_columns,
                st.chunks_meshed
            );
            self.startup = None;
        }

        if let Some((fps, ms)) = self.stats.tick() {
            let p = self.camera.pos;
            let st = self.streamer.stats();
            // Refused meshes are missing terrain; only shown when they happen.
            let rejected = if st.rejected > 0 {
                format!(" | {} meshes refused", st.rejected)
            } else {
                String::new()
            };
            self.window.set_title(&format!(
                "voxen | {fps:.0} fps ({ms:.2} ms) | rd {} | chunks {} drawn / {} loaded | jobs {} running, {} pending{rejected} | {:.1} {:.1} {:.1}",
                self.streamer.config().radius,
                thousands(self.last_info.visible_chunks as usize),
                thousands(st.loaded_chunks),
                st.in_flight,
                thousands(st.pending),
                p.x,
                p.y,
                p.z
            ));
        }
    }

    fn render(&mut self) {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => frame,
            // Window hidden or GPU busy: skip this frame.
            wgpu::CurrentSurfaceTexture::Occluded | wgpu::CurrentSurfaceTexture::Timeout => return,
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                drop(frame);
                self.surface.configure(&self.device, &self.config);
                return;
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                match self.instance.create_surface(self.window.clone()) {
                    Ok(surface) => {
                        self.surface = surface;
                        self.surface.configure(&self.device, &self.config);
                    }
                    Err(e) => log::error!("failed to recreate surface: {e}"),
                }
                return;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                log::error!("surface validation error");
                return;
            }
        };

        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(self.config.format.add_srgb_suffix()),
            ..Default::default()
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.last_info = self
            .renderer
            .render(&self.queue, &mut encoder, &view, &self.camera, None);
        self.queue.submit([encoder.finish()]);
        self.window.pre_present_notify();
        self.queue.present(frame);
        // Non-blocking: runs completion callbacks, which return the upload
        // belt's staging chunks for reuse.
        if let Err(e) = self.device.poll(wgpu::PollType::Poll) {
            log::warn!("device poll failed: {e}");
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        match pollster::block_on(State::new(event_loop, self.opts)) {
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
            WindowEvent::Focused(false) => {
                state.input.clear();
                state.set_mouse_grab(false);
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if !state.mouse_grabbed {
                    state.set_mouse_grab(true);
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
                if key_state == ElementState::Pressed && !repeat {
                    match code {
                        KeyCode::Escape => state.set_mouse_grab(false),
                        KeyCode::Minus | KeyCode::NumpadSubtract => state.change_radius(-2),
                        KeyCode::Equal | KeyCode::NumpadAdd => state.change_radius(2),
                        _ => {}
                    }
                }
                state.input.key(code, key_state);
            }
            WindowEvent::RedrawRequested => {
                state.update();
                state.render();
                state.window.request_redraw();
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        // Raw mouse deltas: unaffected by OS acceleration or the cursor
        // hitting the screen edge.
        if let (Some(state), DeviceEvent::MouseMotion { delta: (dx, dy) }) =
            (self.state.as_mut(), event)
            && state.mouse_grabbed
        {
            state.controller.look(&mut state.camera, dx, dy);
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
