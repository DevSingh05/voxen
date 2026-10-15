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
    Water,
    LogSide,
    LogTop,
    Leaves,
    Snow,
    SnowyGrassSide,
    Gravel,
    Clay,
    Glowstone,
    Lamp,
    /// Leaves with see-through gaps (alpha 0) for the fancy-leaves cutout
    /// pass; same colours as `Leaves`, whose opaque tile fast leaves keep.
    LeavesCutout,
    /// Sky only (read with `textureLoad` in `fs_sky`), never on a block.
    Sun,
    Moon,
}

impl Tex {
    pub const ALL: [Tex; 18] = [
        Tex::GrassTop,
        Tex::GrassSide,
        Tex::Dirt,
        Tex::Stone,
        Tex::Sand,
        Tex::Water,
        Tex::LogSide,
        Tex::LogTop,
        Tex::Leaves,
        Tex::Snow,
        Tex::SnowyGrassSide,
        Tex::Gravel,
        Tex::Clay,
        Tex::Glowstone,
        Tex::Lamp,
        Tex::LeavesCutout,
        Tex::Sun,
        Tex::Moon,
    ];
}

/// Alpha of every water pixel. The water shader takes its opacity from the
/// water's depth instead (Phase 5b), so this only marks the tile.
pub const WATER_ALPHA: u8 = 180;
/// Water's base colour (sRGB). Phase 5b made it less saturated (was
/// [30, 82, 200]): the blue of deep water now comes from depth, and at night
/// from the moonlight grade, not from a saturated tile times blue light.
pub const WATER_BASE: [u8; 3] = [56, 104, 172];
/// Frames of the animated water surface, appended to the texture array
/// after every [`Tex`] layer (layers `WATER_FRAME_BASE..+WATER_FRAMES`).
/// The animation is periodic: frame 32 would be frame 0.
pub const WATER_FRAMES: u32 = 32;
/// The texture-array layer of water frame 0.
pub const WATER_FRAME_BASE: u32 = Tex::ALL.len() as u32;
/// Sim ticks per water frame (Minecraft's rate: 10 frames a second).
pub const WATER_TICKS_PER_FRAME: u64 = 2;
/// Layers in the block texture array.
pub const LAYERS: u32 = WATER_FRAME_BASE + WATER_FRAMES;

/// The water frame shown at sim tick `tick` (fractional ticks round down):
/// snapped, never blended, so it stays pixel art.
pub fn water_frame(tick: f64) -> u32 {
    ((tick.max(0.0) as u64 / WATER_TICKS_PER_FRAME) % WATER_FRAMES as u64) as u32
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

fn snow_pixel(x: u32, y: u32) -> [u8; 4] {
    tint([240, 246, 250], 0.97 + 0.06 * noise(x, y, 20))
}

/// Smooth value noise in [0, 1), periodic in x, y and time: lattice
/// spacing `(sx, sy, st)` (pixels, pixels, frames) over the 16 × 16 × 32
/// period, values from `hash32` of the wrapped lattice point, smoothstep
/// interpolation. Pure integer hashing and f32 arithmetic: deterministic.
fn periodic_noise(x: u32, y: u32, f: u32, (sx, sy, st): (u32, u32, u32), seed: u32) -> f32 {
    let (nx, ny, nt) = (TILE / sx, TILE / sy, WATER_FRAMES / st);
    let at = |ix: u32, iy: u32, it: u32| {
        let (ix, iy, it) = (ix % nx, iy % ny, it % nt);
        (hash32(ix + it * nx, iy, seed) >> 8) as f32 / (1u32 << 24) as f32
    };
    let smooth = |t: f32| t * t * (3.0 - 2.0 * t);
    let (fx, fy, ft) = (x % TILE, y % TILE, f % WATER_FRAMES);
    let (ix, iy, it) = (fx / sx, fy / sy, ft / st);
    let u = smooth((fx % sx) as f32 / sx as f32);
    let v = smooth((fy % sy) as f32 / sy as f32);
    let w = smooth((ft % st) as f32 / st as f32);
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let plane = |it: u32| {
        lerp(
            lerp(at(ix, iy, it), at(ix + 1, iy, it), u),
            lerp(at(ix, iy + 1, it), at(ix + 1, iy + 1, it), u),
            v,
        )
    };
    lerp(plane(it), plane(it + 1), w)
}

/// Water pixel `(x, y)` of animation frame `f`: slow brightness swells and
/// small ripple crests, both periodic over the 32 frames and tileable.
/// Crests come from two square lattices (offset in space and time), so a
/// tile holds several small, round, low-contrast ones rather than one
/// bright elongated blob: that one highlight repeated every block read as a
/// dotted grid at mid distance, and as rain streaks seen along its length.
fn water_pixel(x: u32, y: u32, f: u32) -> [u8; 4] {
    let v = periodic_noise(x, y, f, (4, 4, 8), 10);
    let a = periodic_noise(x, y, f, (4, 4, 16), 11);
    let c = periodic_noise(x + 2, y + 2, f + 8, (4, 4, 16), 12);
    let crest = a.max(c) > 0.84;
    let b = 0.92 + 0.10 * v + if crest { 0.11 } else { 0.0 };
    let mut p = tint(WATER_BASE, b);
    p[3] = WATER_ALPHA;
    p
}

/// PCG integer hash (the shaders' `pcg`, wrapping u32 arithmetic).
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "CPU mirror of the shader; used by tests")
)]
pub fn pcg(v: u32) -> u32 {
    let s = v.wrapping_mul(747796405).wrapping_add(2891336453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737);
    (w >> 22) ^ w
}

/// The shader's `hash2i`: an integer pixel to [0, 1).
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "CPU mirror of the shader; used by tests")
)]
fn hash2i(x: i32, y: i32) -> f32 {
    let h = pcg((x as u32).wrapping_mul(0x8DA6B343) ^ (y as u32).wrapping_mul(0xD8163841));
    (h as f64 / 4_294_967_296.0) as f32
}

/// The shader's `vnoise`: value noise on a lattice of `cell` pixels with a
/// smoothstep blend, constant inside each pixel (the fraction comes from
/// the integer pixel), negative-safe.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "CPU mirror of the shader; used by tests")
)]
pub fn vnoise(x: i32, y: i32, cell: i32) -> f32 {
    let (cx, cy) = (x.div_euclid(cell), y.div_euclid(cell));
    let s = |t: f32| t * t * (3.0 - 2.0 * t);
    let fx = s((x - cx * cell) as f32 / cell as f32);
    let fy = s((y - cy * cell) as f32 / cell as f32);
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    lerp(
        lerp(hash2i(cx, cy), hash2i(cx + 1, cy), fx),
        lerp(hash2i(cx, cy + 1), hash2i(cx + 1, cy + 1), fx),
        fy,
    )
}

/// Ripple crest lattice cells (texture pixels): thin lines along the 0.5
/// contour of two drifting value-noise octaves, like caustic lines seen
/// from below. A crest is the pixel on the contour's nearer side wherever it
/// crosses between 4-neighbours, so lines are one pixel wide everywhere (a
/// fixed band in the noise value filled flat areas into blobs).
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "CPU mirror of the shader; used by tests")
)]
pub const RIPPLE_CELLS: (i32, i32) = (7, 13);
/// Crossings flatter than this (noise change per pixel) draw no crest:
/// where the noise hovers around 0.5 the contour meanders pixel by pixel.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "CPU mirror of the shader; used by tests")
)]
pub const RIPPLE_MIN_SLOPE: f32 = 0.008;
/// Brightness of a crest over the mean.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "CPU mirror of the shader; used by tests")
)]
pub const RIPPLE_CREST: f32 = 0.35;
/// The share of pixels on a crest (measured by `ripple_mean_is_one`), so the
/// pattern's mean brightness is 1 like the tile luma it replaced.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "CPU mirror of the shader; used by tests")
)]
pub const RIPPLE_CREST_MEAN: f32 = 0.1;

/// CPU mirror of `ripple()` in shader.wgsl (Phase 6b §7): the brightness of
/// the underwater surface at world texture pixel `(x, z)` (block × 16 +
/// pixel) and drift `t` (pixels, `floor(sim tick / 4)`). World-space, so
/// it has no period; the old per-block tile stamp repeated every 16 px.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "CPU mirror of the shader; used by tests")
)]
pub fn ripple_noise(x: i32, z: i32, t: i32) -> f32 {
    let (a, b) = RIPPLE_CELLS;
    let m = |x: i32, z: i32| 0.6 * vnoise(x + t, z, a) + 0.4 * vnoise(x - t / 2, z + t, b);
    let c = m(x, z) - 0.5;
    let crosses = [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().any(|&(dx, dz)| {
        let d = m(x + dx, z + dz) - 0.5;
        (c <= 0.0) != (d <= 0.0) && c.abs() <= d.abs() && (c - d).abs() >= RIPPLE_MIN_SLOPE
    });
    let crest = if crosses { 1.0 } else { 0.0 };
    let broad = vnoise(x, z, 96);
    (1.0 - RIPPLE_CREST * RIPPLE_CREST_MEAN + RIPPLE_CREST * crest) * (0.85 + 0.30 * broad)
}

/// RGBA8 sRGB pixels of water frame `f` (0..32; 32 equals 0).
pub fn water_frame_tile(f: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((TILE * TILE * 4) as usize);
    for y in 0..TILE {
        for x in 0..TILE {
            out.extend_from_slice(&water_pixel(x, y, f));
        }
    }
    out
}

fn log_side_pixel(x: u32, y: u32) -> [u8; 4] {
    // Vertical bark: a darker groove every 3-4 columns, jittered per column,
    // with grooves that wander a little along y.
    let groove = (x + (noise(x, 0, 12) > 0.6) as u32).is_multiple_of(4);
    let dark = if groove && noise(x, y / 3, 13) > 0.2 {
        0.68
    } else {
        1.0
    };
    tint([102, 76, 46], (0.88 + 0.2 * noise(x, y, 14)) * dark)
}

fn log_top_pixel(x: u32, y: u32) -> [u8; 4] {
    // Chebyshev distance from the centre gives square-ish growth rings.
    let d = (x as i32 * 2 - 15).abs().max((y as i32 * 2 - 15).abs()) / 2; // 0..=7
    if d == 7 {
        return log_side_pixel(x, y); // bark border
    }
    let ring = d == 2 || d == 5;
    let f = if ring { 0.78 } else { 1.0 };
    tint([160, 130, 84], f * (0.93 + 0.1 * noise(x, y, 15)))
}

/// Whether a leaves pixel is a gap: darker in the opaque tile, a hole in
/// the cutout one.
fn leaves_gap(x: u32, y: u32) -> bool {
    noise(x, y, 16) < 0.2
}

fn leaves_pixel(x: u32, y: u32) -> [u8; 4] {
    let f = if leaves_gap(x, y) {
        0.6
    } else {
        0.85 + 0.25 * noise(x, y, 17)
    };
    tint([58, 120, 40], f)
}

fn glowstone_pixel(x: u32, y: u32) -> [u8; 4] {
    // Warm crystal blotches (a tone per 2×2 cluster) split by thin dark
    // cracks that wander along jittered grid lines.
    const TONES: [[u8; 3]; 3] = [[255, 214, 120], [232, 170, 80], [255, 240, 180]];
    let crack_v = (x + hash32(0, y / 4, 24) % 2).is_multiple_of(5) && noise(x / 5, y, 25) > 0.4;
    let crack_h = (y + hash32(x / 4, 0, 26) % 2).is_multiple_of(5) && noise(x, y / 5, 27) > 0.4;
    if crack_v || crack_h {
        return tint([150, 100, 50], 0.9 + 0.15 * noise(x, y, 28));
    }
    let tone = TONES[(hash32(x / 2, y / 2, 23) % 3) as usize];
    tint(tone, 0.94 + 0.08 * noise(x, y, 29))
}

fn lamp_pixel(x: u32, y: u32) -> [u8; 4] {
    // A 2-px wood frame with a cross bar, framing 4 warm panes that are
    // brightest at their centres.
    let frame = !(2..14).contains(&x) || !(2..14).contains(&y);
    let bar = (7..9).contains(&x) || (7..9).contains(&y);
    if frame || bar {
        return tint([96, 62, 36], 0.88 + 0.2 * noise(x, y, 30));
    }
    let centre = |v: u32| if v < 8 { 4.5 } else { 10.5 };
    let (dx, dy) = (x as f32 - centre(x), y as f32 - centre(y));
    let d = ((dx * dx + dy * dy).sqrt() / 3.5).min(1.0);
    let lerp = |a: f32, b: f32| (a + (b - a) * d).round() as u8;
    [
        lerp(255.0, 255.0),
        lerp(225.0, 190.0),
        lerp(150.0, 90.0),
        255,
    ]
}

/// The sun: a square pixel-art disc on transparency, hottest in the middle:
/// concentric square rings (Chebyshev distance from the centre) from a
/// near-white core out to a 1-px orange rim, so it reads as a light source
/// rather than a flat sticker.
fn sun_pixel(x: u32, y: u32) -> [u8; 4] {
    // Distance 0 is the central 2×2.
    let d = (x as i32 * 2 - 15).abs().max((y as i32 * 2 - 15).abs()) / 2;
    match d {
        0..=1 => [255, 253, 240, 255],
        2..=3 => [255, 248, 215, 255],
        4 => [255, 236, 175, 255],
        5 => [255, 214, 130, 255],
        _ => [0, 0, 0, 0],
    }
}

/// The moon: a pale 10×10 disc with its corners cut and three craters.
fn moon_pixel(x: u32, y: u32) -> [u8; 4] {
    let inside = (3..13).contains(&x) && (3..13).contains(&y);
    let corner = (x == 3 || x == 12) && (y == 3 || y == 12);
    if !inside || corner {
        return [0, 0, 0, 0];
    }
    let crater = matches!((x, y), (5..=6, 5..=6) | (9..=10, 7..=8) | (6, 10) | (7, 10));
    if crater {
        [170, 175, 195, 255]
    } else {
        [220, 225, 240, 255]
    }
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
                // Frame 0 of the animation (layer for non-animated use).
                Tex::Water => water_pixel(x, y, 0),
                Tex::LogSide => log_side_pixel(x, y),
                Tex::LogTop => log_top_pixel(x, y),
                // Opaque "fast leaves": ~20% darker pixels read as gaps.
                Tex::Leaves => leaves_pixel(x, y),
                Tex::LeavesCutout => {
                    let mut p = leaves_pixel(x, y);
                    if leaves_gap(x, y) {
                        p[3] = 0;
                    }
                    p
                }
                Tex::Snow => snow_pixel(x, y),
                Tex::SnowyGrassSide => {
                    // Snow overhang 3-4 pixels deep with a ragged edge.
                    let depth = 3 + (noise(x, 0, 18) > 0.5) as u32;
                    if y < depth {
                        snow_pixel(x, y)
                    } else {
                        dirt_pixel(x, y)
                    }
                }
                Tex::Gravel => {
                    // Pebbles: 3 tones chosen per 2×2 cluster, plus fine grain.
                    const TONES: [[u8; 3]; 3] = [[128, 122, 118], [100, 94, 90], [150, 140, 128]];
                    let tone = TONES[(hash32(x / 2, y / 2, 19) % 3) as usize];
                    tint(tone, 0.9 + 0.15 * noise(x, y, 21))
                }
                Tex::Clay => tint([160, 166, 178], 0.96 + 0.08 * noise(x, y, 22)),
                Tex::Glowstone => glowstone_pixel(x, y),
                Tex::Lamp => lamp_pixel(x, y),
                Tex::Sun => sun_pixel(x, y),
                Tex::Moon => moon_pixel(x, y),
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

/// Fraction of texels an alpha test at 0.5 keeps (alpha ≥ 128).
pub fn coverage(rgba: &[u8]) -> f32 {
    let n = rgba.len() / 4;
    rgba.chunks(4).filter(|p| p[3] >= 128).count() as f32 / n.max(1) as f32
}

/// Halves a cutout (alpha-tested) RGBA8 sRGB image. Colour is averaged in
/// linear space weighted by alpha, so the transparent texels' colour never
/// bleeds in; alpha is averaged and then scaled (Castaño's coverage
/// preservation) so that the fraction of texels passing the 0.5 alpha test
/// stays `target`. A plain average would let distant leaves thin out to
/// nothing as the mips go.
pub fn downsample_cutout(src: &[u8], size: u32, target: f32) -> Vec<u8> {
    let half = size / 2;
    let mut rgb = Vec::with_capacity((half * half) as usize);
    let mut alpha = Vec::with_capacity((half * half) as usize);
    for y in 0..half {
        for x in 0..half {
            let mut sum = [0f32; 3];
            let (mut wsum, mut plain) = (0f32, [0f32; 3]);
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let i = (((y * 2 + dy) * size + x * 2 + dx) * 4) as usize;
                let a = src[i + 3] as f32 / 255.0;
                for c in 0..3 {
                    let l = srgb_to_linear(src[i + c]);
                    sum[c] += l * a;
                    plain[c] += l / 4.0;
                }
                wsum += a;
            }
            let c = if wsum > 0.0 {
                sum.map(|v| v / wsum)
            } else {
                plain
            };
            rgb.push(c);
            alpha.push(wsum / 4.0);
        }
    }
    // Averages of binary alpha tie a lot; a tiny deterministic jitter (0.1%)
    // ranks tied texels so exactly the wanted number passes.
    for (i, a) in alpha.iter_mut().enumerate() {
        *a *= 1.0 + 1e-3 * (hash32(i as u32, size, 31) >> 8) as f32 / (1u32 << 24) as f32;
    }
    // Scale alpha by k so the n = round(target · count) largest texels
    // reach 0.5: k = 0.5 / (the n-th largest alpha).
    let mut sorted: Vec<f32> = alpha.iter().copied().filter(|&a| a > 0.0).collect();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let n = (target * alpha.len() as f32).round() as usize;
    let k = match n {
        0 => 1.0,
        n => 0.5 / sorted.get(n - 1).or(sorted.last()).copied().unwrap_or(1.0),
    };
    let mut out = Vec::with_capacity(alpha.len() * 4);
    for (c, a) in rgb.iter().zip(&alpha) {
        out.extend(c.map(linear_to_srgb));
        // At the threshold, round up so the n-th texel passes (≥ 128).
        let v = (a * k).clamp(0.0, 1.0) * 255.0;
        out.push(if (a * k - 0.5).abs() < 1e-6 {
            128
        } else {
            v.round() as u8
        });
    }
    out
}

/// The mip chain of one layer, level 0 first.
pub fn mip_chain(tex: Tex) -> Vec<Vec<u8>> {
    mip_chain_of(generate_tile(tex), tex)
}

fn mip_chain_of(level0: Vec<u8>, tex: Tex) -> Vec<Vec<u8>> {
    let mut levels = vec![level0];
    let target = coverage(&levels[0]);
    let mut size = TILE;
    while size > 1 {
        let prev = levels.last().expect("level 0 exists");
        let next = if tex == Tex::LeavesCutout {
            downsample_cutout(prev, size, target)
        } else {
            downsample(prev, size)
        };
        levels.push(next);
        size /= 2;
    }
    levels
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
            depth_or_array_layers: LAYERS,
        },
        mip_level_count: MIP_LEVELS,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    let layers = Tex::ALL
        .iter()
        .map(|&t| (t as u32, mip_chain(t)))
        .chain((0..WATER_FRAMES).map(|f| {
            (
                WATER_FRAME_BASE + f,
                mip_chain_of(water_frame_tile(f), Tex::Water),
            )
        }));
    for (layer, chain) in layers {
        for (mip, pixels) in chain.iter().enumerate() {
            let mip = mip as u32;
            let size = TILE >> mip;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: mip,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                pixels,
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
    fn tiles_are_full_size_and_only_some_have_alpha() {
        for tex in Tex::ALL {
            let px = generate_tile(tex);
            assert_eq!(px.len(), (TILE * TILE * 4) as usize);
            match tex {
                Tex::Water => assert!(px.chunks(4).all(|p| (150..=190).contains(&p[3]))),
                // Cutout and sky tiles: fully opaque or fully transparent.
                Tex::LeavesCutout | Tex::Sun | Tex::Moon => {
                    assert!(px.chunks(4).all(|p| p[3] == 0 || p[3] == 255), "{tex:?}");
                    assert!(px.chunks(4).any(|p| p[3] == 0), "{tex:?}");
                }
                _ => assert!(px.chunks(4).all(|p| p[3] == 255), "{tex:?}"),
            }
        }
    }

    /// The cutout tile is the opaque leaves tile with holes, so fast leaves
    /// (which keep `Leaves`) look exactly like Phase 4.
    #[test]
    fn cutout_leaves_match_opaque_leaves() {
        let (a, b) = (generate_tile(Tex::Leaves), generate_tile(Tex::LeavesCutout));
        let holes = b.chunks(4).filter(|p| p[3] == 0).count();
        assert!((20..=90).contains(&holes), "{holes} holes");
        for (pa, pb) in a.chunks(4).zip(b.chunks(4)) {
            assert_eq!(pa[..3], pb[..3]);
        }
    }

    /// Coverage-preserving mips keep the alpha-tested fraction of the
    /// cutout leaves within one texel of level 0 at every level.
    #[test]
    fn cutout_mips_preserve_coverage() {
        let chain = mip_chain(Tex::LeavesCutout);
        assert_eq!(chain.len() as u32, MIP_LEVELS);
        let c0 = coverage(&chain[0]);
        for (level, px) in chain.iter().enumerate() {
            let texels = (px.len() / 4) as f32;
            let c = coverage(px);
            assert!(
                (c - c0).abs() <= 1.0 / texels + 1e-6,
                "level {level}: {c} vs {c0}"
            );
        }
        // Alpha-weighted colour: a 2×2 block with one opaque texel keeps
        // exactly that texel's colour (the holes' colour never bleeds in).
        let mut src = vec![0u8; 16];
        src[..4].copy_from_slice(&[200, 100, 50, 255]);
        let out = downsample_cutout(&src, 2, 1.0);
        assert_eq!(out[..3], [200, 100, 50]);
        assert!(out[3] >= 128, "coverage 1 keeps it");
    }

    /// One pixel per Phase 3 tile, so recipe changes are deliberate.
    #[test]
    fn new_tiles_match_snapshot() {
        let px = |tex: Tex, x: u32, y: u32| {
            let t = generate_tile(tex);
            let i = ((y * TILE + x) * 4) as usize;
            [t[i], t[i + 1], t[i + 2], t[i + 3]]
        };
        let snap: Vec<[u8; 4]> = [
            Tex::Water,
            Tex::LogSide,
            Tex::LogTop,
            Tex::Leaves,
            Tex::Snow,
            Tex::SnowyGrassSide,
            Tex::Gravel,
            Tex::Clay,
        ]
        .iter()
        .map(|&t| px(t, 5, 9))
        .collect();
        assert_eq!(snap, SNAPSHOT);
        // Phase 5a tiles: a hash of every pixel.
        let hash = |t: Tex| {
            generate_tile(t)
                .iter()
                .fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
                    (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
                })
        };
        let got: Vec<u64> = [Tex::Glowstone, Tex::Lamp, Tex::Sun, Tex::Moon]
            .map(hash)
            .to_vec();
        assert_eq!(got, PHASE5A_HASHES, "update deliberately: {got:#x?}");
    }

    const PHASE5A_HASHES: [u64; 4] = [
        0xed6e4ad23361cb59,
        0x4279371d54001c53,
        0x93605e24a856c0dd,
        0x0cf03d37cf036c0d,
    ];

    const SNAPSHOT: [[u8; 4]; 8] = [
        [55, 103, 171, 180],
        [96, 71, 43, 255],
        [122, 99, 64, 255],
        [50, 104, 34, 255],
        [241, 247, 252, 255],
        [146, 105, 73, 255],
        [116, 111, 107, 255],
        [160, 166, 178, 255],
    ];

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

    /// The water animation: periodic over 32 frames, moving between
    /// consecutive frames, tileable, every pixel at `WATER_ALPHA`.
    #[test]
    fn water_frames() {
        assert_eq!(water_frame_tile(32), water_frame_tile(0), "periodic");
        assert_eq!(generate_tile(Tex::Water), water_frame_tile(0));
        for f in 0..WATER_FRAMES {
            let (a, b) = (water_frame_tile(f), water_frame_tile(f + 1));
            let changed = a.chunks(4).zip(b.chunks(4)).filter(|(p, q)| p != q).count();
            assert!(
                changed * 10 >= (TILE * TILE) as usize,
                "frame {f}: {changed} pixels"
            );
            assert!(a.chunks(4).all(|p| p[3] == WATER_ALPHA));
            // Tileable: the lattice wraps, so pixel 16 equals pixel 0.
            for y in 0..TILE {
                assert_eq!(water_pixel(TILE, y, f), water_pixel(0, y, f));
                assert_eq!(water_pixel(y, TILE, f), water_pixel(y, 0, f));
            }
        }
        assert_eq!(LAYERS as usize, Tex::ALL.len() + 32);
        assert_eq!(
            (water_frame(0.0), water_frame(1.9), water_frame(2.0)),
            (0, 0, 1)
        );
        assert_eq!(water_frame(64.0), 0, "period: 32 frames × 2 ticks");
        assert_eq!(water_frame(63.5), 31);
    }

    #[test]
    fn layers_match_enum_order() {
        for (i, tex) in Tex::ALL.iter().enumerate() {
            assert_eq!(*tex as usize, i);
        }
    }

    /// The ripple's mean brightness is 1 (the constant is the measured
    /// crest share), over a big world area and several drift steps.
    #[test]
    fn ripple_mean_is_one() {
        let (mut sum, mut crest, mut n) = (0.0f64, 0u64, 0u64);
        for t in [0, 37, 1000] {
            for z in (-2048..2048).step_by(3) {
                for x in (-2048..2048).step_by(3) {
                    let v = ripple_noise(x, z, t);
                    sum += v as f64;
                    crest += (v > ripple_noise_base(x, z) + 0.1) as u64;
                    n += 1;
                }
            }
        }
        let share = crest as f64 / n as f64;
        assert!(
            (share - RIPPLE_CREST_MEAN as f64).abs() < 0.01,
            "crest share {share:.4}: update RIPPLE_CREST_MEAN"
        );
        assert!(
            (sum / n as f64 - 1.0).abs() < 0.02,
            "mean {}",
            sum / n as f64
        );
    }

    /// Crests are thin lines everywhere: no 3×3 pixel square is all crest
    /// (a fixed band in the noise value filled flat areas into blobs).
    #[test]
    fn ripple_crests_are_thin_lines() {
        let crest = |x: i32, z: i32| ripple_noise(x, z, 3) > ripple_noise_base(x, z) + 0.1;
        for z in -512..512 {
            for x in -512..512 {
                let full = (0..3).all(|dz| (0..3).all(|dx| crest(x + dx, z + dz)));
                assert!(!full, "a filled crest patch at ({x}, {z})");
            }
        }
    }

    /// The ripple without a crest at this pixel (test helper).
    fn ripple_noise_base(x: i32, z: i32) -> f32 {
        (1.0 - RIPPLE_CREST * RIPPLE_CREST_MEAN) * (0.85 + 0.30 * vnoise(x, z, 96))
    }

    /// No per-block period: shifting by one block (16 px) decorrelates the
    /// pattern (the old tile stamp correlated perfectly), and it is
    /// continuous across 0 and deterministic.
    #[test]
    fn ripple_has_no_block_period() {
        let corr = |dx: i32| {
            let (mut sxy, mut sx, mut sy, mut sxx, mut syy, mut n) =
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0f64);
            for z in 0..1024 {
                for x in 0..1024 {
                    let a = ripple_noise(x, z, 5) as f64;
                    let b = ripple_noise(x + dx, z, 5) as f64;
                    sxy += a * b;
                    sx += a;
                    sy += b;
                    sxx += a * a;
                    syy += b * b;
                    n += 1.0;
                }
            }
            let cov = sxy / n - sx / n * sy / n;
            cov / ((sxx / n - (sx / n).powi(2)) * (syy / n - (sy / n).powi(2))).sqrt()
        };
        let c16 = corr(16);
        assert!(c16 < 0.5, "correlation at one block: {c16}");
        assert!(corr(0) > 0.999);
        // Continuous across 0: neighbouring pixels of the smooth octaves
        // differ by a fraction of their range.
        for z in -8..8 {
            assert!((vnoise(-1, z, 7) - vnoise(0, z, 7)).abs() < 0.35);
        }
        assert_eq!(ripple_noise(-17, 33, 9), ripple_noise(-17, 33, 9));
    }

    #[test]
    fn ripple_constants_match_wgsl() {
        let src = include_str!("shader.wgsl");
        let (a, b) = RIPPLE_CELLS;
        assert!(src.contains(&format!("const RIPPLE_CELL_A: i32 = {a};")));
        assert!(src.contains(&format!("const RIPPLE_CELL_B: i32 = {b};")));
        assert!(src.contains(&format!("const RIPPLE_CREST: f32 = {RIPPLE_CREST:?};")));
        assert!(src.contains(&format!(
            "const RIPPLE_MIN_SLOPE: f32 = {RIPPLE_MIN_SLOPE:?};"
        )));
        assert!(src.contains(&format!(
            "const RIPPLE_CREST_MEAN: f32 = {RIPPLE_CREST_MEAN:?};"
        )));
        assert_eq!(pcg(0), 129708002);
    }
}
