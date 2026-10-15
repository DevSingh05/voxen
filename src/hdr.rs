//! HDR conventions, the tonemap curve and the bloom chain's maths. Pure: the
//! CPU mirror of `post.wgsl` (tests pin the shader constants to these) and
//! of the HDR gains in `shader.wgsl`. See `docs/design/phase6b-visuals.md`
//! §4-5.
//!
//! The world pass writes linear HDR into an `Rgba16Float` target. Only
//! emissive faces, the sun and the moon exceed 1; daylight terrain stays in
//! the tonemap's identity range, so the noon look is unchanged.

#![cfg_attr(
    not(test),
    allow(dead_code, reason = "CPU mirror of post.wgsl, pinned by the tests")
)]

use glam::Vec3;

/// Emissive faces (glowstone, lamp) are lit × this before fog: glowstone's
/// brightest texels reach about 1.9, so bloom picks emitters out at night,
/// while its darker texels stay in the tonemap's identity range (at 3.0,
/// the design's first value, the whole face rolled off to near-white and
/// the pixel pattern washed out).
pub const EMISSIVE_GAIN: f32 = 2.0;
/// The sun body is painted at × this (the sky under it, its halo and glow,
/// stays below 1 through [`sky_limit`], so only the disc blooms). 8.0 (the
/// design) bloomed the noon sky into a large white blot; 4.0 still blew the
/// disc's rings out to a white square under the bloom it added.
pub const SUN_GAIN: f32 = 1.6;
/// The moon body's gain.
pub const MOON_GAIN: f32 = 1.5;

/// Khronos PBR Neutral's compression start without its toe: every colour
/// whose largest channel is at most this passes through unchanged. 0.85
/// (the design's fallback; it started at 0.8): the noon sky's blue and
/// sunlit snow moved by up to 10 sRGB levels at 0.8, ≤ 5 here.
pub const TONEMAP_START: f32 = 0.85;
/// How strongly compressed highlights move toward white.
pub const TONEMAP_DESAT: f32 = 0.15;

/// Bloom's soft threshold (the brightest channel, linear) and its quadratic
/// knee half-width: nothing at or below 1 blooms (`T − K`), so daylight
/// terrain, the sky and fog never do. A knee from 0.5 (T 1, K 0.5) let the
/// noon sky's blue channel in, which `BLOOM_MAX` amplified into a lifted,
/// hazy sky and halos around every silhouette on the horizon.
pub const BLOOM_THRESHOLD: f32 = 1.2;
pub const BLOOM_KNEE: f32 = 0.2;
/// Where the sky's soft limit starts (`sky_limit`).
pub const SKY_LIMIT_START: f32 = 0.85;
/// Bloom at strength 1: the composite adds `mip0 · strength · BLOOM_MAX /
/// levels` (the upsample chain sums one contribution per level). Tuned on
/// `bloom_night.vxs`: at the default strength 0.5 a glowstone block 10
/// blocks away gets a soft glow about a block wide; 1.0 (the design's
/// first guess) was invisible. 14 (from 10) keeps that glow since the
/// knee moved up to start at 1.
pub const BLOOM_MAX: f32 = 14.0;
/// Bloom taps are clamped to this (fp16 overflow and NaN guard).
pub const BLOOM_CLAMP: f32 = 64.0;
/// Most bloom mip levels (each costs two render passes of CPU time; 5
/// reaches mips of 1/32 the size, a glow of a few blocks at 10 blocks).
pub const BLOOM_MAX_LEVELS: u32 = 5;
/// Bloom mips stop before their height drops below this.
pub const BLOOM_MIN_HEIGHT: u32 = 8;

/// Rec. 709 luma (the shaders' `LUMA`).
const LUMA: Vec3 = Vec3::new(0.2126, 0.7152, 0.0722);

/// The tonemap (`fs_tonemap`): Khronos PBR Neutral, highlight shoulder only.
/// The identity for `max(c) ≤ TONEMAP_START`; above it the peak rolls off
/// toward (never reaching) 1 with the hue kept, then desaturates a little
/// toward white. Rejected alternatives (ACES, AgX, Reinhard, auto exposure)
/// and why: design §4.3.
pub fn neutral(c: Vec3) -> Vec3 {
    let c = c.max(Vec3::ZERO);
    let pk = c.max_element();
    if pk <= TONEMAP_START {
        return c;
    }
    let d = 1.0 - TONEMAP_START;
    let np = 1.0 - d * d / (pk + d - TONEMAP_START);
    let c = c * (np / pk);
    let g = 1.0 - 1.0 / (TONEMAP_DESAT * (pk - np) + 1.0);
    c.lerp(Vec3::splat(np), g)
}

/// The sky's soft limit (`sky_limit` in shader.wgsl): the identity up to
/// [`SKY_LIMIT_START`], then a hue-preserving roll-off toward (never
/// reaching) 1, the bloom's zero point, so the sunset glow never blooms.
pub fn sky_limit(c: Vec3) -> Vec3 {
    let pk = c.max_element();
    if pk <= SKY_LIMIT_START {
        return c;
    }
    let d = 1.0 - SKY_LIMIT_START;
    c * ((1.0 - d * d / (pk + d - SKY_LIMIT_START)) / pk)
}

/// Bloom's soft threshold on the brightest channel `br`: 0 below
/// `T − K`, a quadratic knee up to `T + K`, then `br − T`. Returns the
/// factor the colour is scaled by.
pub fn soft_threshold(c: Vec3) -> f32 {
    let br = c.max_element();
    let k = BLOOM_KNEE;
    let q = (br - BLOOM_THRESHOLD + k).clamp(0.0, 2.0 * k);
    let q = q * q / (4.0 * k);
    q.max(br - BLOOM_THRESHOLD) / br.max(1e-4)
}

/// Karis average weight of one tap: bright single texels count less, so a
/// sun glint can't dominate its 4×4 box (no firefly flicker).
pub fn karis_weight(c: Vec3) -> f32 {
    1.0 / (1.0 + c.dot(LUMA))
}

/// Bloom mip sizes for an output of `w × h`: mip 0 is half size (rounded
/// up), each next mip halves again (rounded down, like a texture's mip
/// chain) while it stays at least [`BLOOM_MIN_HEIGHT`] tall, at most
/// [`BLOOM_MAX_LEVELS`]; always at least one level. Every step is a 2×
/// reduction (the 13-tap pattern then covers its footprint without gaps).
pub fn mip_sizes(w: u32, h: u32) -> Vec<(u32, u32)> {
    let mut out = vec![(w.div_ceil(2).max(1), h.div_ceil(2).max(1))];
    while out.len() < BLOOM_MAX_LEVELS as usize {
        let (pw, ph) = *out.last().unwrap();
        let (nw, nh) = ((pw / 2).max(1), ph / 2);
        if nh < BLOOM_MIN_HEIGHT {
            break;
        }
        out.push((nw, nh));
    }
    out
}

/// Bloom mip levels for an output `h` pixels tall.
pub fn bloom_levels(h: u32) -> u32 {
    mip_sizes(h, h).len() as u32
}

/// Exact sRGB encode of a linear value (the tonemap dithers in encoded
/// space, then decodes; the sRGB view re-encodes exactly).
pub fn srgb_oetf(x: f32) -> f32 {
    if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Exact sRGB decode.
pub fn srgb_eotf(x: f32) -> f32 {
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_identity_below_start() {
        for c in [
            Vec3::ZERO,
            Vec3::new(0.8, 0.2, 0.1),
            Vec3::new(0.5, 0.5, 0.5),
            Vec3::splat(TONEMAP_START),
        ] {
            assert_eq!(neutral(c), c);
        }
    }

    #[test]
    fn neutral_monotonic_bounded() {
        let mut last = 0.0;
        for i in 0..20_000 {
            let pk = i as f32 * 0.005;
            let out = neutral(Vec3::new(pk, pk * 0.5, pk * 0.25)).x;
            assert!(out >= last - 1e-6, "monotonic at {pk}");
            assert!(out < 1.0, "never clips: {pk} → {out}");
            last = out;
        }
        // Continuous at the start.
        let a = neutral(Vec3::splat(TONEMAP_START)).x;
        let b = neutral(Vec3::splat(TONEMAP_START + 1e-4)).x;
        assert!((a - b).abs() < 1e-3);
        assert!(neutral(Vec3::splat(1e3)).max_element() < 1.0);
    }

    /// Before the desaturation step the ratios between channels are kept.
    #[test]
    fn neutral_hue() {
        let c = Vec3::new(3.0, 1.5, 0.75);
        let out = neutral(c);
        // Desaturation pulls toward the peak, so order is kept and red
        // stays the largest.
        assert!(out.x > out.y && out.y > out.z);
        let pk = c.max_element();
        let d = 1.0 - TONEMAP_START;
        let np = 1.0 - d * d / (pk + d - TONEMAP_START);
        let pre = c * (np / pk);
        assert!((pre.y / pre.x - 0.5).abs() < 1e-6);
    }

    /// The noon keyframes' brightest sky and snow colours move by at most a
    /// few sRGB levels (design §4.3, recorded in §20).
    #[test]
    fn noon_shoulder_delta_is_small() {
        let enc = |v: f32| (srgb_oetf(v.clamp(0.0, 1.0)) * 255.0).round() as i32;
        let mut worst = 0;
        let horizon = crate::atmosphere::linear(crate::atmosphere::SKY_HORIZON_SRGB);
        let zenith = crate::atmosphere::linear(crate::atmosphere::SKY_ZENITH_SRGB);
        // Sunlit snow: the tile's base colour (`texture::snow_pixel`).
        let snow = crate::atmosphere::linear([240.0 / 255.0, 246.0 / 255.0, 250.0 / 255.0]);
        for c in [horizon, zenith, snow] {
            let t = neutral(c);
            for k in 0..3 {
                worst = worst.max((enc(c[k]) - enc(t[k])).abs());
            }
        }
        assert!(worst <= 5, "shoulder moved the noon sky by {worst} levels");
    }

    #[test]
    fn soft_threshold_continuous() {
        let f = |br: f32| soft_threshold(Vec3::new(br, 0.0, 0.0)) * br;
        assert_eq!(f(0.4), 0.0);
        assert_eq!(f(1.0), 0.0);
        let lo = BLOOM_THRESHOLD - BLOOM_KNEE;
        let hi = BLOOM_THRESHOLD + BLOOM_KNEE;
        assert!(f(lo + 1e-4) < 1e-6);
        // C¹ at the knee's top: value and slope meet `br − T`.
        assert!((f(hi) - (hi - BLOOM_THRESHOLD)).abs() < 1e-5);
        let slope = (f(hi + 1e-3) - f(hi - 1e-3)) / 2e-3;
        assert!((slope - 1.0).abs() < 1e-2, "{slope}");
        assert!((f(3.0) - (3.0 - BLOOM_THRESHOLD)).abs() < 1e-5);
    }

    /// The sky never reaches the bloom's zero point, at any brightness,
    /// and is untouched below the limit's start.
    #[test]
    fn sky_never_blooms() {
        assert_eq!(BLOOM_THRESHOLD - BLOOM_KNEE, 1.0);
        for i in 0..10_000 {
            let pk = i as f32 * 0.01;
            let c = sky_limit(Vec3::new(pk, pk * 0.7, pk * 0.4));
            assert!(c.max_element() < 1.0, "{pk}");
            assert_eq!(soft_threshold(c), 0.0, "{pk}");
            if pk <= SKY_LIMIT_START {
                assert_eq!(c, Vec3::new(pk, pk * 0.7, pk * 0.4));
            }
        }
        // Hue kept.
        let c = sky_limit(Vec3::new(3.0, 1.5, 0.75));
        assert!((c.y / c.x - 0.5).abs() < 1e-6);
        // Daylight-range colours (≤ 1) never bloom either.
        assert_eq!(soft_threshold(Vec3::splat(1.0)), 0.0);
        let src = include_str!("shader.wgsl");
        assert!(src.contains(&format!(
            "const SKY_LIMIT_START: f32 = {SKY_LIMIT_START:?};"
        )));
    }

    #[test]
    fn karis() {
        assert_eq!(karis_weight(Vec3::ZERO), 1.0);
        assert!(karis_weight(Vec3::splat(10.0)) < 0.1);
    }

    #[test]
    fn bloom_mips() {
        assert_eq!(bloom_levels(720), 5);
        assert_eq!(bloom_levels(1080), 5);
        assert_eq!(bloom_levels(64), 3);
        assert_eq!(bloom_levels(8), 1);
        let m = mip_sizes(1280, 720);
        assert_eq!(m[0], (640, 360));
        assert_eq!(m.last().unwrap().1, 22);
        for w in m.windows(2) {
            assert_eq!(w[1], (w[0].0 / 2, w[0].1 / 2));
        }
        for h in [240, 480, 720, 1080, 1440, 2160, 4320] {
            let m = mip_sizes(h * 16 / 9, h);
            assert!(m.len() <= BLOOM_MAX_LEVELS as usize);
            assert!(m.iter().all(|&(_, mh)| mh >= BLOOM_MIN_HEIGHT));
        }
    }

    #[test]
    fn srgb_round_trip() {
        for i in 0..=255 {
            let e = i as f32 / 255.0;
            assert!((srgb_oetf(srgb_eotf(e)) - e).abs() < 1e-5);
        }
    }
}
