//! Small deterministic noise functions shared by textures and terrain.
//!
//! The Phase 2 float value noise (`value2`, `fbm2`) is archived in
//! `archive/src/noise_value_phase2.rs`.
//!
//! Everything here is a pure function of its inputs (no global state, no
//! RNG), so worlds are reproducible from a seed and safe to generate on any
//! thread in any order.

use glam::{IVec2, IVec3, Vec2, Vec3};

/// Cheap, well-mixed integer hash (lowbias32 finaliser over a linear combine).
///
/// Signed lattice coordinates are hashed by casting `i32 as u32`, so negative
/// coordinates are just as deterministic as positive ones.
pub const fn hash32(x: u32, y: u32, seed: u32) -> u32 {
    let mut h =
        x.wrapping_mul(0x9E37_79B9) ^ y.wrapping_mul(0x85EB_CA6B) ^ seed.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    h
}

/// Quintic smoothstep: zero first and second derivative at the lattice points,
/// so stacked octaves don't show grid-aligned creases.
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

// ---------------------------------------------------------------------------
// Phase 3: integer-lattice gradient noise for world generation.
//
// Every generator input is an integer block coordinate plus a small f32
// offset (`LatticePos2/3`). A wavelength is always a power of two, so the
// cell is `i >> shift` and the position inside it is
// `((i & mask) + f) / 2^shift`, computed on numbers below 4096. There is no
// `x * freq` on large floats anywhere, so terrain at ±1,000,000 blocks has
// exactly the detail it has at the origin. See phase3-streaming.md §3.4.
// ---------------------------------------------------------------------------

/// SplitMix64 finaliser: turns the user's u64 world seed (and small layer
/// constants xor-ed into it) into well-mixed, independent sub-seeds.
pub const fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// One independent noise layer of the world generator. The discriminant is
/// mixed into the world seed, so adding a layer never changes the others.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum Layer {
    Continent = 1,
    Erosion,
    Weird,
    Warp,
    Hills,
    Detail,
    Temperature,
    Humidity,
    Cheese,
    SpagA,
    SpagB,
    SpagWidth,
    Trees,
    Surface,
    Ridge,
}

impl Layer {
    pub const ALL: [Layer; 15] = [
        Layer::Continent,
        Layer::Erosion,
        Layer::Weird,
        Layer::Warp,
        Layer::Hills,
        Layer::Detail,
        Layer::Temperature,
        Layer::Humidity,
        Layer::Cheese,
        Layer::SpagA,
        Layer::SpagB,
        Layer::SpagWidth,
        Layer::Trees,
        Layer::Surface,
        Layer::Ridge,
    ];
}

/// Per-layer u32 seed for [`hash32`]: `splitmix64(world ^ layer)`, folded.
/// Layers are append-only: a new one never changes the others' seeds.
pub const fn layer_seed(world: u64, layer: Layer) -> u32 {
    let h = splitmix64(world ^ ((layer as u64) << 32 | layer as u64));
    (h ^ (h >> 32)) as u32
}

/// A 2D sample point: integer block `i` plus an offset `f`. Kept normalised
/// (`f` in [0, 1)) by the constructors, so the lattice math is exact.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct LatticePos2 {
    pub i: IVec2,
    pub f: Vec2,
}

impl LatticePos2 {
    /// The corner of block (x, z): offset zero.
    pub fn at(x: i32, z: i32) -> Self {
        Self {
            i: IVec2::new(x, z),
            f: Vec2::ZERO,
        }
    }

    /// Moves by `d` blocks (domain warp), carrying whole blocks of the offset
    /// into the integer part. `d` is small (≤ a few hundred), so `f + d` is
    /// exact enough; the integer part never sees float rounding.
    pub fn offset(self, d: Vec2) -> Self {
        let f = self.f + d;
        let carry = f.floor();
        Self {
            i: self.i + carry.as_ivec2(),
            f: (f - carry).min(Vec2::splat(1.0 - f32::EPSILON / 2.0)),
        }
    }
}

/// A 3D sample point; see [`LatticePos2`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct LatticePos3 {
    pub i: IVec3,
    pub f: Vec3,
}

impl LatticePos3 {
    pub fn at(x: i32, y: i32, z: i32) -> Self {
        Self {
            i: IVec3::new(x, y, z),
            f: Vec3::ZERO,
        }
    }
}

/// Splits one coordinate into (cell, position in the cell in [0, 1)) for a
/// wavelength of `2^shift` blocks. `i & mask` is below 4096, so the division
/// is exact at any i32 coordinate.
#[inline]
fn cell(i: i32, f: f32, shift: u32) -> (i32, f32) {
    let mask = (1i32 << shift) - 1;
    (i >> shift, ((i & mask) as f32 + f) / (1u32 << shift) as f32)
}

/// Hash of a 3D lattice point (two rounds of [`hash32`]).
#[inline]
fn hash3(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    hash32(hash32(x as u32, y as u32, seed), z as u32, seed)
}

/// 8 gradient directions, every one of length √2 so the 2D noise is bounded
/// by exactly 1. No trig: the table is constant.
const GRAD2: [Vec2; 8] = {
    const S: f32 = std::f32::consts::SQRT_2;
    [
        Vec2::new(1.0, 1.0),
        Vec2::new(-1.0, 1.0),
        Vec2::new(1.0, -1.0),
        Vec2::new(-1.0, -1.0),
        Vec2::new(S, 0.0),
        Vec2::new(-S, 0.0),
        Vec2::new(0.0, S),
        Vec2::new(0.0, -S),
    ]
};

/// The 12 cube-edge gradients of improved Perlin noise (plus 4 repeats so a
/// 4-bit index needs no modulo).
const GRAD3: [Vec3; 16] = [
    Vec3::new(1.0, 1.0, 0.0),
    Vec3::new(-1.0, 1.0, 0.0),
    Vec3::new(1.0, -1.0, 0.0),
    Vec3::new(-1.0, -1.0, 0.0),
    Vec3::new(1.0, 0.0, 1.0),
    Vec3::new(-1.0, 0.0, 1.0),
    Vec3::new(1.0, 0.0, -1.0),
    Vec3::new(-1.0, 0.0, -1.0),
    Vec3::new(0.0, 1.0, 1.0),
    Vec3::new(0.0, -1.0, 1.0),
    Vec3::new(0.0, 1.0, -1.0),
    Vec3::new(0.0, -1.0, -1.0),
    Vec3::new(1.0, 1.0, 0.0),
    Vec3::new(-1.0, 1.0, 0.0),
    Vec3::new(0.0, -1.0, 1.0),
    Vec3::new(0.0, -1.0, -1.0),
];

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// 2D gradient (Perlin-style) noise in [-1, 1], wavelength `2^shift` blocks.
/// Zero at lattice points; quintic fade, so it is C2-continuous.
pub fn grad2(p: LatticePos2, shift: u32, seed: u32) -> f32 {
    let (cx, tx) = cell(p.i.x, p.f.x, shift);
    let (cz, tz) = cell(p.i.y, p.f.y, shift);
    let g = |dx: i32, dz: i32| {
        let h = hash32(cx.wrapping_add(dx) as u32, cz.wrapping_add(dz) as u32, seed);
        GRAD2[(h >> 29) as usize].dot(Vec2::new(tx - dx as f32, tz - dz as f32))
    };
    let (u, v) = (fade(tx), fade(tz));
    lerp(lerp(g(0, 0), g(1, 0), u), lerp(g(0, 1), g(1, 1), u), v)
}

/// 3D gradient noise, about [-1, 1], with separate horizontal and vertical
/// wavelengths (`2^shift_xz`, `2^shift_y`) so caves can be squashed.
pub fn grad3(p: LatticePos3, shift_xz: u32, shift_y: u32, seed: u32) -> f32 {
    let (cx, tx) = cell(p.i.x, p.f.x, shift_xz);
    let (cy, ty) = cell(p.i.y, p.f.y, shift_y);
    let (cz, tz) = cell(p.i.z, p.f.z, shift_xz);
    let g = |dx: i32, dy: i32, dz: i32| {
        let h = hash3(
            cx.wrapping_add(dx),
            cy.wrapping_add(dy),
            cz.wrapping_add(dz),
            seed,
        );
        GRAD3[(h >> 28) as usize].dot(Vec3::new(tx - dx as f32, ty - dy as f32, tz - dz as f32))
    };
    let (u, v, w) = (fade(tx), fade(ty), fade(tz));
    let y0 = lerp(
        lerp(g(0, 0, 0), g(1, 0, 0), u),
        lerp(g(0, 0, 1), g(1, 0, 1), u),
        w,
    );
    let y1 = lerp(
        lerp(g(0, 1, 0), g(1, 1, 0), u),
        lerp(g(0, 1, 1), g(1, 1, 1), u),
        w,
    );
    lerp(y0, y1, v)
}

/// Seed of fBm octave `k`: a different seed per octave keeps every octave
/// from having a lattice zero at the same points.
#[inline]
const fn octave_seed(seed: u32, k: u32) -> u32 {
    seed.wrapping_add(k.wrapping_mul(0x632B_E5AB))
}

/// fBm of [`grad2`]: octave k has wavelength `2^(shift-k)` (lacunarity 2) and
/// amplitude `0.5^k`, normalised to [-1, 1]. `octaves ≤ shift + 1`.
pub fn fbm2g(p: LatticePos2, shift: u32, octaves: u32, seed: u32) -> f32 {
    debug_assert!(octaves >= 1 && octaves <= shift + 1);
    let (mut sum, mut amp, mut norm) = (0.0, 1.0, 0.0);
    for k in 0..octaves {
        sum += amp * grad2(p, shift - k, octave_seed(seed, k));
        norm += amp;
        amp *= 0.5;
    }
    sum / norm
}

/// Ridged multifractal-style fBm in [0, 1]: each octave is `(1 − |n|)²`,
/// which turns the zero lines of gradient noise into sharp crests. Used for
/// mountain ridges.
pub fn ridged2(p: LatticePos2, shift: u32, octaves: u32, seed: u32) -> f32 {
    debug_assert!(octaves >= 1 && octaves <= shift + 1);
    let (mut sum, mut amp, mut norm) = (0.0, 1.0, 0.0);
    for k in 0..octaves {
        let r = 1.0 - grad2(p, shift - k, octave_seed(seed, k)).abs().min(1.0);
        sum += amp * r * r;
        norm += amp;
        amp *= 0.5;
    }
    sum / norm
}

/// fBm of [`grad3`]; both wavelengths halve per octave.
pub fn fbm3g(p: LatticePos3, shift_xz: u32, shift_y: u32, octaves: u32, seed: u32) -> f32 {
    debug_assert!(octaves >= 1 && octaves <= shift_xz.min(shift_y) + 1);
    let (mut sum, mut amp, mut norm) = (0.0, 1.0, 0.0);
    for k in 0..octaves {
        sum += amp * grad3(p, shift_xz - k, shift_y - k, octave_seed(seed, k));
        norm += amp;
        amp *= 0.5;
    }
    sum / norm
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3Swizzles;

    #[test]
    fn hash_matches_snapshot() {
        assert_eq!(hash32(0, 0, 1), 0x61d7_7ce2);
        assert_eq!(hash32(3, 7, 2), 0xcceb_9eaf);
    }

    #[test]
    fn splitmix_matches_snapshot() {
        // Reference values of the canonical SplitMix64 (seed state 0 and 1).
        assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
        assert_ne!(splitmix64(1), splitmix64(2));
        assert_ne!(
            layer_seed(7, Layer::Continent),
            layer_seed(7, Layer::Erosion)
        );
        assert_ne!(layer_seed(7, Layer::Hills), layer_seed(8, Layer::Hills));
    }

    fn sample(i: u32) -> LatticePos2 {
        let h = hash32(i, 0, 99);
        LatticePos2::at((h & 0xFFFF) as i32 - 30_000, (h >> 16) as i32 - 30_000)
            .offset(Vec2::new(noise01(i, 1), noise01(i, 2)))
    }

    fn noise01(i: u32, s: u32) -> f32 {
        (hash32(i, s, 5) >> 8) as f32 / (1u32 << 24) as f32
    }

    #[test]
    fn gradient_noise_is_bounded_and_deterministic() {
        let (mut lo2, mut hi2, mut lo3, mut hi3) = (0f32, 0f32, 0f32, 0f32);
        for i in 0..100_000 {
            let p = sample(i);
            let v = grad2(p, 4, 3);
            assert_eq!(v, grad2(p, 4, 3));
            lo2 = lo2.min(v);
            hi2 = hi2.max(v);
            let q = LatticePos3 {
                i: p.i.extend(i as i32 % 300).xzy(),
                f: Vec3::new(p.f.x, noise01(i, 3), p.f.y),
            };
            let w = grad3(q, 3, 2, 4);
            lo3 = lo3.min(w);
            hi3 = hi3.max(w);
        }
        assert!(lo2 >= -1.05 && hi2 <= 1.05, "2D {lo2}..{hi2}");
        assert!(lo3 >= -1.05 && hi3 <= 1.05, "3D {lo3}..{hi3}");
        // And it actually uses the range.
        assert!(hi2 > 0.6 && lo2 < -0.6, "2D {lo2}..{hi2}");
        assert!(hi3 > 0.6 && lo3 < -0.6, "3D {lo3}..{hi3}");
    }

    #[test]
    fn gradient_noise_is_continuous_and_zero_at_lattice_points() {
        for i in 0..2000 {
            let p = sample(i);
            let step = p.offset(Vec2::splat(1.0 / 64.0));
            assert!((grad2(p, 4, 1) - grad2(step, 4, 1)).abs() < 0.2);
            let corner = LatticePos2::at(p.i.x & !15, p.i.y & !15);
            assert_eq!(grad2(corner, 4, 1), 0.0);
            let c3 = LatticePos3::at(p.i.x & !7, (i as i32) & !3, p.i.y & !7);
            assert_eq!(grad3(c3, 3, 2, 1), 0.0);
        }
    }

    /// The noise is a function of the lattice, not of float magnitudes: a
    /// point 1,000,000 blocks out (a multiple of every wavelength used) gives
    /// the value of the matching point near the origin, re-seeded only by
    /// the cell index. So detail at 1e6 is never quantised.
    #[test]
    fn far_origin_is_exact() {
        let far = 1 << 20; // 1,048,576: a multiple of 2^k for k ≤ 20
        for i in 0..512 {
            let p = sample(i);
            let q = LatticePos2 {
                i: p.i + IVec2::new(far, -far),
                f: p.f,
            };
            // Same position in the cell...
            let (_, t0) = cell(p.i.x, p.f.x, 6);
            let (_, t1) = cell(q.i.x, q.f.x, 6);
            assert_eq!(t0, t1);
            // ...and the same smoothness: compare local differences.
            let d = |p: LatticePos2| grad2(p.offset(Vec2::new(0.25, 0.0)), 6, 9) - grad2(p, 6, 9);
            assert!(d(q).abs() < 0.1);
        }
        // No plateaus: 64 consecutive blocks at ±1e6 give distinct details.
        for base in [1_000_000, -1_000_000] {
            let mut v: Vec<u32> = (0..64)
                .map(|x| grad2(LatticePos2::at(base + x, 17), 4, 2).to_bits())
                .collect();
            v.sort_unstable();
            v.dedup();
            assert!(v.len() >= 60, "{} distinct at {base}", v.len());
        }
    }

    #[test]
    fn offset_carries_negative_fractions() {
        let p = LatticePos2::at(10, -10).offset(Vec2::new(-0.25, -3.5));
        assert_eq!(p.i, IVec2::new(9, -14));
        assert_eq!(p.f, Vec2::new(0.75, 0.5));
        let q = LatticePos2::at(0, 0).offset(Vec2::new(-1e-9, 2.0));
        assert!(q.f.x < 1.0 && q.f.x >= 0.0);
        assert_eq!(q.i.y, 2);
    }

    #[test]
    fn fbm_is_normalised() {
        for i in 0..5000 {
            let v = fbm2g(sample(i), 7, 5, 11);
            assert!((-1.0..=1.0).contains(&v), "{v}");
            let r = ridged2(sample(i), 6, 3, 11);
            assert!((0.0..=1.0).contains(&r), "{r}");
        }
    }
}
