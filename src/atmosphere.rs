//! Sky colours, distance fog, the day/night cycle and the light curve.
//! Pure, so the fog guarantee and the shader mirrors are unit tested.
//!
//! The sky is a vertical gradient from the horizon colour to the zenith
//! colour plus a sunset glow around the sun; the fog colour is the sky
//! colour along the same view ray, so fully fogged terrain matches the sky
//! behind it exactly. [`SkyState::at`] turns a time of day into every
//! uniform the shader needs (sun direction, keyframed sky colours, sky-light
//! level, glow, stars), so time never remeshes anything. See
//! `docs/design/phase5a-lighting.md` §10-11.

use glam::{Mat3, Vec3};

use crate::sim::time::celestial_angle;

/// sRGB sky colour at (and below) the horizon.
pub const SKY_HORIZON_SRGB: [f64; 3] = [0.72, 0.84, 0.96];
/// sRGB sky colour straight up.
pub const SKY_ZENITH_SRGB: [f64; 3] = [0.33, 0.56, 0.92];

pub fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear RGB of an sRGB constant (the render target is sRGB, so shader
/// inputs and outputs are linear).
pub fn linear(srgb: [f64; 3]) -> Vec3 {
    let [r, g, b] = srgb.map(srgb_to_linear);
    Vec3::new(r as f32, g as f32, b as f32)
}

/// Fog distances `(start, end)` in blocks for mesh radius `r` chunks.
///
/// Every point within `end` horizontally of any eye position in the camera's
/// column lies in a column within `r` of it (the worst case is the eye in a
/// cell corner: a √2-chunk offset, and 1.5 ≥ √2), so terrain that isn't
/// meshed is never visible unfogged. The fade is at least 32 blocks, or a
/// quarter of the distance, so it reads as haze rather than a wall.
pub fn fog_range(r: u32) -> (f32, f32) {
    fog_ending_at(((r as f32) - 1.5).max(0.5) * 32.0)
}

/// Fog distances `(start, end)` for a fog that ends at `end` blocks: the
/// same fade shape as [`fog_range`], for ends between two radii.
pub fn fog_ending_at(end: f32) -> (f32, f32) {
    ((end - (end / 4.0).max(32.0)).max(0.0), end)
}

/// Where the fog should end this frame while it follows a render distance
/// change toward `target` (the end of `fog_range(R)`).
///
/// `fog_range(R)` is only safe once the disc of radius R is meshed. When R
/// shrinks, the fog moves in at once; when it grows, the end moves out only
/// as far as the nearest unmeshed column in any direction (`hole`, `None` =
/// none left), never back in, until it reaches `target`. So a raised render
/// distance never shows the new ring's missing terrain through thin fog.
pub fn follow_fog_end(current: f32, target: f32, hole: Option<f32>) -> f32 {
    if target <= current {
        return target;
    }
    current.max(hole.map_or(target, |h| h.min(target)))
}

/// The sun path's tilt toward +Z (south), so the noon sun isn't overhead.
pub const SUN_TILT_DEG: f32 = 20.0;

/// One keyframe of the sky by sun elevation: colours as sRGB, sky light as
/// a perceptual multiplier (rgb × intensity).
struct Key {
    elevation: f32,
    zenith: [f64; 3],
    horizon: [f64; 3],
    sky_light: [f32; 3],
    intensity: f32,
}

/// Highest elevation first. Noon (≥ 0.40) is exactly the Phase 3 sky, so
/// the daytime look doesn't change; night keeps a blue moonlight floor.
const KEYS: [Key; 5] = [
    Key {
        elevation: 0.40,
        zenith: SKY_ZENITH_SRGB,
        horizon: SKY_HORIZON_SRGB,
        sky_light: [1.0, 1.0, 1.0],
        intensity: 1.0,
    },
    Key {
        elevation: 0.10,
        zenith: [0.30, 0.48, 0.80],
        horizon: [0.92, 0.78, 0.60],
        sky_light: [1.0, 0.93, 0.82],
        intensity: 0.85,
    },
    Key {
        elevation: 0.0,
        zenith: [0.20, 0.28, 0.52],
        horizon: [0.95, 0.55, 0.32],
        sky_light: [1.0, 0.75, 0.60],
        intensity: 0.55,
    },
    Key {
        elevation: -0.10,
        zenith: [0.08, 0.10, 0.24],
        horizon: [0.35, 0.22, 0.30],
        sky_light: [0.60, 0.62, 0.85],
        intensity: 0.32,
    },
    Key {
        elevation: -0.25,
        zenith: [0.012, 0.016, 0.040],
        horizon: [0.040, 0.050, 0.095],
        sky_light: [0.60, 0.68, 1.0],
        intensity: 0.24,
    },
];

/// Sunset glow colour (linear) at full strength, and its Henyey-Greenstein
/// anisotropy (how tightly it hugs the sun).
const GLOW_RGB: Vec3 = Vec3::new(1.0, 0.42, 0.12);
pub const GLOW_G: f32 = 0.76;

/// Everything the sky and the light curve need at one time of day.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyState {
    /// Unit vector toward the sun (the moon is opposite).
    pub sun_dir: Vec3,
    /// Linear sky colours.
    pub horizon: Vec3,
    pub zenith: Vec3,
    /// Perceptual multiplier of sky light (1 at noon, 0.24 blue at night).
    pub sky_light: Vec3,
    /// Linear sunset glow colour × strength (0 away from sunrise/sunset).
    pub glow: Vec3,
    pub glow_g: f32,
    /// Star brightness, 0 by day to 0.5 at night.
    pub stars: f32,
    /// The sky's rotation (radians, 0 at noon): the star field turns with it.
    pub celestial: f32,
}

impl SkyState {
    /// The sky at time of day `t` (day ticks). Computed in f64, once a frame.
    pub fn at(t: f64) -> SkyState {
        let a = celestial_angle(t);
        let theta = std::f64::consts::TAU * a;
        let s0 = Vec3::new(-theta.sin() as f32, theta.cos() as f32, 0.0);
        let sun_dir = (Mat3::from_rotation_x(SUN_TILT_DEG.to_radians()) * s0).normalize();
        let h = sun_dir.y;
        // Neighbouring keys and a smoothstep blend between them.
        let (hi, lo, w) = match KEYS.iter().position(|k| h >= k.elevation) {
            Some(0) => (&KEYS[0], &KEYS[0], 0.0),
            Some(i) => {
                let (hi, lo) = (&KEYS[i - 1], &KEYS[i]);
                let x = ((hi.elevation - h) / (hi.elevation - lo.elevation)).clamp(0.0, 1.0);
                (hi, lo, x * x * (3.0 - 2.0 * x))
            }
            None => (&KEYS[4], &KEYS[4], 0.0),
        };
        let mix = |a: Vec3, b: Vec3| a.lerp(b, w);
        let light = |k: &Key| Vec3::from(k.sky_light) * k.intensity;
        let c = theta.cos() as f32;
        let glow = if c.abs() < 0.4 {
            let q = c / 0.4 * 0.5 + 0.5;
            let alpha = (1.0 - (1.0 - (std::f32::consts::PI * q).sin()) * 0.99).powi(2);
            GLOW_RGB * alpha * 0.8
        } else {
            Vec3::ZERO
        };
        let s = (1.0 - (c * 2.0 + 0.25)).clamp(0.0, 1.0);
        SkyState {
            sun_dir,
            horizon: mix(linear(hi.horizon), linear(lo.horizon)),
            zenith: mix(linear(hi.zenith), linear(lo.zenith)),
            sky_light: mix(light(hi), light(lo)),
            glow,
            glow_g: GLOW_G,
            stars: s * s * 0.5,
            celestial: theta as f32,
        }
    }
}

/// Minecraft's light-level curve: 0..15 → 0..1, steep near full light.
#[allow(
    dead_code,
    reason = "CPU reference for the shader's bright(); used by tests"
)]
pub fn bright(level: f32) -> f32 {
    let f = level / 15.0;
    f / (4.0 - 3.0 * f)
}

/// Block light's warm tint (Minecraft's lightmap shape: red full, blue
/// drops off fastest at low levels).
#[allow(
    dead_code,
    reason = "CPU reference for the shader's warm(); used by tests"
)]
pub fn warm(b: f32) -> Vec3 {
    Vec3::new(
        b,
        b * ((b * 0.6 + 0.4) * 0.6 + 0.4),
        b * (b * b * 0.6 + 0.4),
    )
}

/// CPU mirror of `light_mult` in shader.wgsl: the linear multiplier for a
/// surface at sky level `sky` and block level `blk` (fractional levels).
/// Minecraft's order: each channel through the curve, sky scaled by the
/// time of day, block warm-tinted, summed and clamped, then the brightness
/// slider (`gamma`), then the ambient floor, all in perceptual space; then
/// linearised (the target is sRGB and albedo is linear).
#[allow(
    dead_code,
    reason = "CPU reference for the shader's light_mult(); used by tests"
)]
pub fn light_mult(
    sky: f32,
    blk: f32,
    sky_light: Vec3,
    block_tint: Vec3,
    gamma: f32,
    ambient: f32,
) -> Vec3 {
    let p = (bright(sky) * sky_light + warm(bright(blk)) * block_tint).clamp(Vec3::ZERO, Vec3::ONE);
    let lifted = Vec3::ONE - (Vec3::ONE - p).powf(4.0);
    let p = p.lerp(lifted, gamma);
    // A grey lift of the luminance up to the floor, which the slider scales.
    let floor = ambient * (0.75 + 0.5 * gamma);
    let luma = p.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    let p = (p + Vec3::splat((floor - luma).max(0.0))).min(Vec3::ONE);
    p.powf(2.2)
}

/// CPU mirror of `sky()` in shader.wgsl: the colour seen along `dir`.
#[allow(
    dead_code,
    reason = "CPU reference for the shader's sky(); used by tests"
)]
pub fn sky_color(dir: Vec3) -> Vec3 {
    let s = 1.0 - dir.normalize().y.clamp(0.0, 1.0);
    let t = 1.0 - s * s;
    linear(SKY_HORIZON_SRGB).lerp(linear(SKY_ZENITH_SRGB), t)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute force the guarantee: eyes on a 4×4 grid inside the camera
    /// column (including its far corner), points on the circle of radius
    /// `end` around each, every point's column within `r`.
    #[test]
    fn fog_end_never_reveals_unmeshed_columns() {
        for r in 2..=40u32 {
            let (_, end) = fog_range(r);
            for ex in [0.0, 10.7, 21.3, 31.999] {
                for ez in [0.0, 10.7, 21.3, 31.999] {
                    for k in 0..720 {
                        let a = (k as f32 / 720.0) * std::f32::consts::TAU;
                        let px = ex + end * a.cos();
                        let pz = ez + end * a.sin();
                        let dx = (px / 32.0).floor() as i32;
                        let dz = (pz / 32.0).floor() as i32;
                        assert!(
                            (dx * dx + dz * dz) as u32 <= r * r,
                            "r {r} eye {ex},{ez} angle {a}: column {dx},{dz}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fog_follows_a_raised_radius_only_as_far_as_the_holes() {
        let (old, new) = (fog_range(12).1, fog_range(14).1);
        // Shrinking: in at once.
        assert_eq!(follow_fog_end(new, old, Some(10.0)), old);
        // Growing: held at the nearest hole, never pulled back in.
        assert_eq!(follow_fog_end(old, new, Some(362.0)), 362.0);
        assert_eq!(follow_fog_end(362.0, new, Some(340.0)), 362.0);
        assert_eq!(follow_fog_end(old, new, Some(1000.0)), new);
        assert_eq!(follow_fog_end(362.0, new, None), new);
        assert_eq!(follow_fog_end(new, new, Some(0.0)), new);
    }

    #[test]
    fn fog_range_values() {
        assert_eq!(fog_range(12), (252.0, 336.0));
        assert_eq!(fog_range(24), (540.0, 720.0));
        assert_eq!(fog_ending_at(336.0), fog_range(12));
        for r in 2..=64 {
            let (s, e) = fog_range(r);
            assert!(s < e && s >= 0.0, "r {r}: {s} {e}");
        }
    }

    /// The shader's `sky()` is `mix(horizon, zenith, 1 − (1 − y)²)`; pin
    /// the formula at three directions so the two stay in step, and check
    /// the curve has no crease (bounded slope) at the horizon.
    #[test]
    fn sky_gradient() {
        let h = linear(SKY_HORIZON_SRGB);
        let z = linear(SKY_ZENITH_SRGB);
        assert!(sky_color(Vec3::X).abs_diff_eq(h, 1e-6));
        assert!(
            sky_color(-Vec3::Y + Vec3::X * 0.1).abs_diff_eq(h, 1e-6),
            "below"
        );
        assert!(sky_color(Vec3::Y).abs_diff_eq(z, 1e-6));
        let mid = sky_color(Vec3::new(3f32.sqrt() / 2.0, 0.5, 0.0));
        assert!(mid.abs_diff_eq(h.lerp(z, 0.75), 1e-5));
        // Slope in t per unit of dir.y just above the horizon: about 2.
        let y = 1e-3f32;
        let up = sky_color(Vec3::new((1.0 - y * y).sqrt(), y, 0.0));
        let dt = (up - h).length() / (z - h).length() / y;
        assert!((dt - 2.0).abs() < 0.01, "slope {dt}");
        let src = include_str!("shader.wgsl");
        assert!(src.contains("let s = 1.0 - clamp(dir.y, 0.0, 1.0);"));
        assert!(src.contains("let t = 1.0 - s * s;"));
        assert!(src.contains("mix(camera.sky_horizon.rgb, camera.sky_zenith.rgb, t)"));
    }

    /// Noon is exactly the Phase 3 sky with full sky light and no glow or
    /// stars; night keeps moonlight; the sun rises in the east.
    #[test]
    fn sky_state_keyframes() {
        let noon = SkyState::at(6000.0);
        assert_eq!(noon.horizon, linear(SKY_HORIZON_SRGB));
        assert_eq!(noon.zenith, linear(SKY_ZENITH_SRGB));
        assert_eq!(noon.sky_light, Vec3::ONE);
        assert_eq!((noon.glow, noon.stars), (Vec3::ZERO, 0.0));
        assert!(
            noon.sun_dir.y > 0.9 && noon.sun_dir.z > 0.0,
            "{}",
            noon.sun_dir
        );
        assert!(noon.sun_dir.x.abs() < 1e-6);
        let night = SkyState::at(18000.0);
        assert!(night.sun_dir.y < -0.9);
        assert!(night.sky_light.min_element() >= 0.14 && night.sky_light.z >= 0.2);
        assert!(night.sky_light.z > night.sky_light.x, "blue moonlight");
        assert!(night.stars > 0.4);
        let dawn = SkyState::at(0.0);
        assert!(dawn.sun_dir.x > 0.9, "east at 06:00: {}", dawn.sun_dir);
        assert!(dawn.glow.length() > 0.1);
        let dusk = SkyState::at(12000.0);
        assert!(dusk.sun_dir.x < -0.9, "west at 18:00");
    }

    /// Keyframes blend continuously: no jumps over a fine sweep of the day.
    #[test]
    fn sky_state_is_continuous() {
        let mut last = SkyState::at(0.0);
        for i in 1..=24_000 {
            let s = SkyState::at(i as f64);
            for (a, b) in [
                (s.horizon, last.horizon),
                (s.zenith, last.zenith),
                (s.sky_light, last.sky_light),
                (s.glow, last.glow),
            ] {
                assert!((a - b).abs().max_element() < 0.01, "t {i}: {a} vs {b}");
            }
            assert!((s.stars - last.stars).abs() < 0.01, "t {i}");
            last = s;
        }
    }

    /// The light curve, pinned at sample points, with its WGSL twin.
    #[test]
    fn light_curve() {
        let one = Vec3::ONE;
        let m = |s, b, g| light_mult(s, b, one, one, g, 0.15);
        // Full daylight is exactly 1 at every brightness: Phase 4 colours.
        for g in [0.0, 0.5, 1.0] {
            assert!(m(15.0, 0.0, g).abs_diff_eq(one, 1e-6), "g {g}");
        }
        // Darkness: the ambient floor (0.15 perceptual at the default
        // brightness), which the slider scales: brightness lifts caves too.
        assert!((m(0.0, 0.0, 0.5).x - 0.15f32.powf(2.2)).abs() < 1e-6);
        assert!(m(0.0, 0.0, 0.0).x < m(0.0, 0.0, 0.5).x);
        assert!(m(0.0, 0.0, 0.5).x < m(0.0, 0.0, 1.0).x);
        // The floor is grey: the warm edge of a block-light pool fades to
        // grey without a magenta step (red over green over blue throughout,
        // never green below blue).
        for l in 0..=40 {
            let c = m(0.0, l as f32 / 4.0, 0.5);
            assert!(c.x >= c.y && c.y >= c.z, "level {}: {c}", l as f32 / 4.0);
        }
        // Monotonic in level; brightness lifts the middle.
        let (lo, hi) = (m(7.0, 0.0, 0.0).x, m(7.0, 0.0, 1.0).x);
        assert!(lo < hi && hi < 1.0);
        assert!(m(14.0, 0.0, 0.5).x > m(7.0, 0.0, 0.5).x);
        assert!((bright(7.0) - 0.1795).abs() < 0.001);
        // Block light is warm: red over blue at mid levels.
        let b = m(0.0, 10.0, 0.5);
        assert!(b.x > b.y && b.y > b.z, "{b}");
        let src = include_str!("shader.wgsl");
        for line in [
            "let f = l / 15.0;",
            "return f / (4.0 - 3.0 * f);",
            "return vec3(b, b * ((b * 0.6 + 0.4) * 0.6 + 0.4), b * (b * b * 0.6 + 0.4));",
            "let q = (1.0 - p) * (1.0 - p);",
            "p = mix(p, 1.0 - q * q, g);",
            "let floor = camera.sky_light.w * (0.75 + 0.5 * g);",
            "p = min(p + max(floor - dot(p, LUMA), 0.0), vec3(1.0));",
            "const LUMA = vec3(0.2126, 0.7152, 0.0722);",
            "return pow(p, vec3(2.2));",
        ] {
            assert!(src.contains(line), "{line}");
        }
    }
}
