//! Headless GPU setup and offscreen rendering. Lets us check visuals (and
//! later run visual regression tests) and benchmark without a window.

use std::time::{Duration, Instant};

use anyhow::Context;

use crate::camera::{CamPose, Camera};
use crate::cli::Scene;
use crate::mesh::{MeshStats, build_meshes};
use crate::renderer::{Renderer, device_descriptor};
use crate::world::World;
use crate::worldgen;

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

/// Builds a scene's world.
pub fn build_scene(scene: Scene) -> World {
    match scene {
        Scene::Big => worldgen::big_world(),
        Scene::Phase1 => worldgen::phase1_scene(),
    }
}

/// The camera a scene starts with when none is given.
pub fn default_pose(scene: Scene) -> CamPose {
    match scene {
        Scene::Big => worldgen::spawn_pose(),
        Scene::Phase1 => worldgen::phase1_pose(),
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

/// Renders one 1280×720 frame of `scene` from `pose` (or the scene's default
/// camera) and saves it as a PNG.
pub fn screenshot(path: &str, pose: Option<CamPose>, scene: Scene) -> anyhow::Result<()> {
    const WIDTH: u32 = 1280;
    const HEIGHT: u32 = 720;
    let gpu = Gpu::new(false)?;
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue, FORMAT, WIDTH, HEIGHT);
    let world = build_scene(scene);
    upload_world(&mut renderer, &gpu.device, &gpu.queue, &world);
    let camera = Camera::from_pose(pose.unwrap_or_else(|| default_pose(scene)));

    let target = OffscreenTarget::new(&gpu.device, WIDTH, HEIGHT);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let info = renderer.render(&gpu.queue, &mut encoder, &target.view, &camera, None);
    gpu.queue.submit([encoder.finish()]);
    let pixels = target.read_pixels(&gpu.device, &gpu.queue)?;

    image::save_buffer(path, &pixels, WIDTH, HEIGHT, image::ColorType::Rgba8)?;
    log::info!(
        "saved screenshot to {path} ({} of {} chunks, {} draws, {} quads)",
        info.visible_chunks,
        renderer.chunk_store().len(),
        info.draw_calls,
        info.quads
    );
    if info.visible_chunks == 0 {
        log::warn!("no chunks in view: the image is only sky; check the --cam pose");
    }
    Ok(())
}
