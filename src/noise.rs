//! Small deterministic noise functions shared by textures and terrain.
//!
//! Everything here is a pure function of its inputs (no global state, no
//! RNG), so worlds are reproducible from a seed and safe to generate on any
//! thread in any order.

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

/// Hash of a lattice point mapped to [-1, 1].
fn lattice(x: i32, z: i32, seed: u32) -> f32 {
    (hash32(x as u32, z as u32, seed) >> 8) as f32 / ((1u32 << 24) - 1) as f32 * 2.0 - 1.0
}

/// Quintic smoothstep: zero first and second derivative at the lattice points,
/// so stacked octaves don't show grid-aligned creases.
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// 2D value noise in [-1, 1] with a period of one lattice unit.
pub fn value2(x: f32, z: f32, seed: u32) -> f32 {
    let (x0, z0) = (x.floor(), z.floor());
    let (tx, tz) = (fade(x - x0), fade(z - z0));
    let (ix, iz) = (x0 as i32, z0 as i32);
    let a = lattice(ix, iz, seed);
    let b = lattice(ix.wrapping_add(1), iz, seed);
    let c = lattice(ix, iz.wrapping_add(1), seed);
    let d = lattice(ix.wrapping_add(1), iz.wrapping_add(1), seed);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    top + (bottom - top) * tz
}

/// Fractal Brownian motion: `octaves` layers of [`value2`] with lacunarity 2
/// and gain 0.5, normalised by the total amplitude so it stays in [-1, 1].
pub fn fbm2(x: f32, z: f32, octaves: u32, seed: u32) -> f32 {
    let (mut sum, mut amp, mut freq, mut norm) = (0.0, 1.0, 1.0, 0.0);
    for octave in 0..octaves {
        // A different seed per octave avoids every octave having a lattice
        // point at the origin, which would make it suspiciously smooth.
        sum += amp
            * value2(
                x * freq,
                z * freq,
                seed.wrapping_add(octave.wrapping_mul(0x632B_E5AB)),
            );
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_matches_snapshot() {
        assert_eq!(hash32(0, 0, 1), 0x61d7_7ce2);
        assert_eq!(hash32(3, 7, 2), 0xcceb_9eaf);
    }

    #[test]
    fn noise_is_deterministic_and_bounded() {
        for i in -200..200 {
            let (x, z) = (i as f32 * 0.37, i as f32 * -0.61 + 3.3);
            let v = value2(x, z, 9);
            assert_eq!(v, value2(x, z, 9));
            assert!((-1.0..=1.0).contains(&v), "{v}");
            let f = fbm2(x, z, 5, 9);
            assert_eq!(f, fbm2(x, z, 5, 9));
            assert!((-1.0..=1.0).contains(&f), "{f}");
        }
    }

    #[test]
    fn value_noise_hits_lattice_values_and_is_continuous() {
        // At integer points the noise equals the lattice hash.
        assert_eq!(value2(-3.0, 5.0, 1), lattice(-3, 5, 1));
        // Small steps produce small changes (no seams at cell borders).
        let a = value2(-1.0 - 1e-4, 2.5, 4);
        let b = value2(-1.0 + 1e-4, 2.5, 4);
        assert!((a - b).abs() < 1e-3);
    }

    #[test]
    fn seeds_differ() {
        let differs =
            (0..32).any(|i| value2(i as f32 + 0.5, 0.5, 1) != value2(i as f32 + 0.5, 0.5, 2));
        assert!(differs);
    }
}
