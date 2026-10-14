//! Procedurally generated 16x16 pixel-art block textures.
//!
//! Generating textures in code means no asset files or licensing to worry
//! about yet. They're uploaded as a 2D texture *array* (one layer per texture)
//! rather than an atlas: no bleeding between neighbors at low mip levels, and
//! UVs can repeat across a face, which greedy meshing will need later.

use crate::noise::hash32;

pub const TILE: u32 = 16;
const MIP_LEVELS: u32 = TILE.ilog2() + 1;

/// Texture layers, in upload order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum Tex {
    GrassTop,
    GrassSide,
    Dirt,
    Stone,
    Sand,
}

impl Tex {
    pub const ALL: [Tex; 5] = [
        Tex::GrassTop,
        Tex::GrassSide,
        Tex::Dirt,
        Tex::Stone,
        Tex::Sand,
    ];
}

/// Deterministic per-pixel noise in [0, 1), from the shared integer hash.
fn noise(x: u32, y: u32, seed: u32) -> f32 {
    (hash32(x, y, seed) >> 8) as f32 / (1u32 << 24) as f32
}

fn tint(base: [u8; 3], factor: f32) -> [u8; 4] {
    let c = |v: u8| (v as f32 * factor).clamp(0.0, 255.0) as u8;
    [c(base[0]), c(base[1]), c(base[2]), 255]
}

fn grass_pixel(x: u32, y: u32) -> [u8; 4] {
    tint([96, 160, 56], 0.82 + 0.3 * noise(x, y, 1))
}

fn dirt_pixel(x: u32, y: u32) -> [u8; 4] {
    let n = noise(x, y, 2);
    let speck = if noise(x, y, 3) > 0.9 { 0.75 } else { 1.0 };
    tint([134, 96, 67], (0.85 + 0.25 * n) * speck)
}

/// RGBA8 sRGB pixels for one tile.
pub fn generate_tile(tex: Tex) -> Vec<u8> {
    let mut out = Vec::with_capacity((TILE * TILE * 4) as usize);
    for y in 0..TILE {
        for x in 0..TILE {
            let px = match tex {
                Tex::GrassTop => grass_pixel(x, y),
                Tex::Dirt => dirt_pixel(x, y),
                Tex::GrassSide => {
                    // Green overhang with a ragged edge 3-4 pixels deep.
                    let depth = 3 + (noise(x, 0, 4) > 0.5) as u32;
                    if y < depth {
                        grass_pixel(x, y)
                    } else {
                        dirt_pixel(x, y)
                    }
                }
                Tex::Stone => {
                    // Blend fine noise with 2x2 blotches for a cracked look.
                    let blotch = noise(x / 2, y / 2, 5);
                    let fine = noise(x, y, 6);
                    tint([128, 128, 128], 0.78 + 0.18 * blotch + 0.14 * fine)
                }
                Tex::Sand => tint([219, 206, 160], 0.92 + 0.12 * noise(x, y, 7)),
            };
            out.extend_from_slice(&px);
        }
    }
    out
}

fn srgb_to_linear(v: u8) -> f32 {
    let c = v as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> u8 {
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Halves an RGBA8 sRGB image with a 2x2 box filter, averaging in linear space
/// so distant blocks don't get darker than they should.
pub fn downsample(src: &[u8], size: u32) -> Vec<u8> {
    let half = size / 2;
    let mut out = Vec::with_capacity((half * half * 4) as usize);
    for y in 0..half {
        for x in 0..half {
            let texel = |dx: u32, dy: u32, c: usize| {
                src[(((y * 2 + dy) * size + x * 2 + dx) * 4) as usize + c]
            };
            for c in 0..4 {
                let samples = [
                    texel(0, 0, c),
                    texel(1, 0, c),
                    texel(0, 1, c),
                    texel(1, 1, c),
                ];
                out.push(if c == 3 {
                    (samples.iter().map(|&v| v as u32).sum::<u32>() / 4) as u8
                } else {
                    linear_to_srgb(samples.iter().map(|&v| srgb_to_linear(v)).sum::<f32>() / 4.0)
                });
            }
        }
    }
    out
}

/// Creates the block texture array (with mipmaps) and its sampler.
pub fn create_block_textures(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::TextureView, wgpu::Sampler) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("block textures"),
        size: wgpu::Extent3d {
            width: TILE,
            height: TILE,
            depth_or_array_layers: Tex::ALL.len() as u32,
        },
        mip_level_count: MIP_LEVELS,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    for tex in Tex::ALL {
        let mut pixels = generate_tile(tex);
        let mut size = TILE;
        for mip in 0..MIP_LEVELS {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: mip,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: tex as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size * 4),
                    rows_per_image: Some(size),
                },
                wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
            );
            if size > 1 {
                pixels = downsample(&pixels, size);
                size /= 2;
            }
        }
    }

    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    // Nearest filtering keeps the crisp pixel-art look up close; linear blending
    // between mip levels avoids shimmering in the distance.
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("block sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    });
    (view, sampler)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_are_full_size_and_opaque() {
        for tex in Tex::ALL {
            let px = generate_tile(tex);
            assert_eq!(px.len(), (TILE * TILE * 4) as usize);
            assert!(px.chunks(4).all(|p| p[3] == 255));
        }
    }

    #[test]
    fn downsample_of_flat_color_is_unchanged() {
        let src: Vec<u8> = [200, 100, 50, 255].repeat(16);
        assert_eq!(downsample(&src, 4), [200, 100, 50, 255].repeat(4));
    }

    /// Snapshot of `noise` taken before it moved onto `noise::hash32`, so the
    /// refactor provably leaves every texture unchanged.
    #[test]
    fn noise_is_unchanged() {
        let cases = [
            ((0, 0, 1), 6_412_156),
            ((3, 7, 2), 13_429_662),
            ((15, 15, 7), 13_617_272),
            ((123_456, 987_654, 5), 10_339_099),
            ((u32::MAX, 1, 3), 14_586_250),
        ];
        for ((x, y, seed), bits) in cases {
            assert_eq!(noise(x, y, seed), bits as f32 / (1u32 << 24) as f32);
        }
    }

    #[test]
    fn layers_match_enum_order() {
        for (i, tex) in Tex::ALL.iter().enumerate() {
            assert_eq!(*tex as usize, i);
        }
    }
}
