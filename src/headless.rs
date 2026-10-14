//! Renders one frame offscreen and saves it as a PNG. Lets us check visuals
//! (and later, run visual regression tests) without opening a window.

use anyhow::Context;
use glam::Vec3;

use crate::camera::Camera;
use crate::mesh::build_world_mesh;
use crate::renderer::Renderer;
use crate::world::World;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

pub fn screenshot(path: &str, width: u32, height: u32) -> anyhow::Result<()> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
        .context("no GPU adapter found")?;
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))?;

    let mut renderer = Renderer::new(&device, &queue, FORMAT, width, height);
    renderer.upload_mesh(&device, &build_world_mesh(&World::test_scene()));
    let camera = default_camera();

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("screenshot"),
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
    let unpadded_row = width * 4;
    let padded_row = unpadded_row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("screenshot readback"),
        size: (padded_row * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&Default::default());
    renderer.render(
        &queue,
        &mut encoder,
        &target.create_view(&Default::default()),
        camera.view_proj(renderer.aspect()),
    );
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(height),
            },
        },
        target.size(),
    );
    queue.submit([encoder.finish()]);

    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map readback buffer"));
    device.poll(wgpu::PollType::wait_indefinitely())?;
    let data = readback.slice(..).get_mapped_range()?;
    let pixels: Vec<u8> = data
        .chunks(padded_row as usize)
        .flat_map(|row| &row[..unpadded_row as usize])
        .copied()
        .collect();

    image::save_buffer(path, &pixels, width, height, image::ColorType::Rgba8)?;
    log::info!("saved screenshot to {path}");
    Ok(())
}

/// Where the camera starts, both on screen and in screenshots.
pub fn default_camera() -> Camera {
    Camera::new(
        Vec3::new(-6.0, 20.0, -6.0),
        45.0_f32.to_radians(),
        -25.0_f32.to_radians(),
    )
}
