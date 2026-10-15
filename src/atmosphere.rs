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

use glam::{Mat3, Vec2, Vec3};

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

/// The fog with `levels` far-terrain LOD levels at render distance `r`:
/// it ends at `lod::lod_fog_end`, whose rings a test proves cover every
/// column the fog reveals; with no LOD, [`fog_range`].
pub fn view_fog(r: u32, levels: u8) -> (f32, f32) {
    fog_ending_at(crate::lod::lod_fog_end(r, levels))
}

/// Strongest aerial-perspective haze (at the horizon, before the fog's own
/// fade takes it to 1). The shader's `HAZE_MAX` (a test checks).
#[cfg_attr(not(test), allow(dead_code, reason = "the shader's mirror, tested"))]
pub const HAZE_MAX: f32 = 0.5;
/// Haze e-folding distance as a share of the hazy span (full-detail fog
/// start to the LOD fog end): ~0.25 at 1,000 blocks at R 12 with 3 levels.
pub const HAZE_SCALE: f32 = 0.45;

/// The haze scale (blocks) for the current `fog` when full detail fogs at
/// `full`: only when LOD pushes the fog end beyond full detail's (with LOD
/// the horizon is 8× farther, and terrain 500-2,000 blocks out drawn at
/// full contrast read as a flat cutout); 0 = no haze.
pub fn haze_scale(fog: (f32, f32), full: Option<(f32, f32)>) -> f32 {
    match full {
        Some((start, end)) if fog.1 > end + 1.0 => (fog.1 - start) * HAZE_SCALE,
        _ => 0.0,
    }
}

/// Aerial perspective at horizontal distance `d`: an exponential haze
/// toward the fog colour beginning at the full-detail fog start `start`
/// (so the full-detail view is unchanged), `scale` from [`haze_scale`].
/// The fog is `max(fog fade, haze)`, so its end still reaches 1 exactly
/// where `view_fog` says. Mirrored by `apply_fog` in shader.wgsl.
#[cfg_attr(not(test), allow(dead_code, reason = "the shader's mirror, tested"))]
pub fn haze(d: f32, start: f32, scale: f32) -> f32 {
    if scale <= 0.0 {
        return 0.0;
    }
    HAZE_MAX * (1.0 - (-(d - start).max(0.0) / scale).exp())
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
/// the daytime look doesn't change. Night moonlight is near-neutral (Phase
/// 5b; was (0.60, 0.68, 1.0) × 0.24): its blue now comes from the night
/// grade's tint, which no longer turns yellow sand neutral grey (it read as
/// snow) or blue water saturated. 0.19 keeps a grey surface's night
/// luminance within 5% of Phase 5a.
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
        sky_light: [0.85, 0.86, 1.0],
        intensity: 0.19,
    },
];

/// Rec. 709 luma weights (the shader's `LUMA`).
pub const LUMA: Vec3 = Vec3::new(0.2126, 0.7152, 0.0722);
/// Scotopic weights of linear sRGB (`SCOT` in the shader).
pub const SCOT: Vec3 = Vec3::new(0.033, 0.766, 0.202);
/// Moonlight's hue, luma 1 (`MOON_TINT`).
pub const MOON_TINT: Vec3 = Vec3::new(0.97, 0.99, 1.10);
/// The night grade's strength and its albedo contrast (`NIGHT_K`,
/// `NIGHT_CONTRAST`).
pub const NIGHT_K: f32 = 0.6;
pub const NIGHT_CONTRAST: f32 = 0.3;
/// How much of the albedo's own hue the graded colour keeps (`NIGHT_HUE`):
/// at 0 moonlit sand turned neutral grey concrete.
pub const NIGHT_HUE: f32 = 0.3;

/// The night factor: 0 while the sun is up (so day frames skip the grade
/// and stay bit-identical), 1 once it is 0.10 below the horizon.
pub fn night_factor(sun_y: f32) -> f32 {
    let t = (sun_y / -0.10).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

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
    /// [`night_factor`] of the sun's elevation.
    pub night: f32,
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
            night: night_factor(sun_dir.y),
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
    light_mult_sun(
        sky, blk, sky_light, block_tint, gamma, ambient, 0.0, 1.0, 1.0,
    )
}

/// Sky levels over which direct sun through gaps (a canopy, a window, a
/// cave mouth) fades in (shader `SUN_GAP_LO/HI`): below LO a spot is too
/// enclosed for the sun to add anything (and the shader skips its lookups).
pub const SUN_GAP_LO: f32 = 3.0;
pub const SUN_GAP_HI: f32 = 10.0;

/// The perceptual sky term (shader `sky_term`) for sky level `sky`, the
/// sun's share `k`, its visibility `vis` and the shadow fade `fade` (1: no
/// shadow information). A full shadow takes `k` off open sky (1 → 1 − k)
/// but never darkens below the flood fill's level, which already accounts
/// for the occlusion of indirect sky light (caves, overhangs, rooms lit
/// through an opening). Where the shadow map says the sun arrives, it adds
/// its share on top of that level, ramped in by openness (`SUN_GAP_*`):
/// sunflecks under a canopy, a sun patch through a window. Without shadow
/// information a lit fragment keeps the flood fill's level.
pub fn sky_term(sky: f32, k: f32, vis: f32, fade: f32) -> f32 {
    let b = bright(sky);
    let shade = b.min(1.0 - k);
    let t = ((sky - SUN_GAP_LO) / (SUN_GAP_HI - SUN_GAP_LO)).clamp(0.0, 1.0);
    let gap = t * t * (3.0 - 2.0 * t);
    let open = b.max(shade + k * gap);
    let lit = open + (b - open) * fade;
    shade + (lit - shade) * vis
}

/// [`light_mult`] with the Phase 6b sun term: `k` is the sun's share of the
/// sky term (`shadow::sun_share`, 0 when shadows are off or at night) and
/// `vis` the direct sun reaching the surface (N·L wrap × shadow), `fade` the
/// shadow fade (1: none). Only the sky term depends on them ([`sky_term`]).
#[allow(
    dead_code,
    reason = "CPU reference for the shader's light_mult(); used by tests"
)]
#[allow(clippy::too_many_arguments, reason = "mirrors the shader's inputs")]
pub fn light_mult_sun(
    sky: f32,
    blk: f32,
    sky_light: Vec3,
    block_tint: Vec3,
    gamma: f32,
    ambient: f32,
    k: f32,
    vis: f32,
    fade: f32,
) -> Vec3 {
    let p = (sky_term(sky, k, vis, fade) * sky_light + warm(bright(blk)) * block_tint)
        .clamp(Vec3::ZERO, Vec3::ONE);
    let lifted = Vec3::ONE - (Vec3::ONE - p).powf(4.0);
    let p = p.lerp(lifted, gamma);
    // A grey lift of the luminance up to the floor, which the slider scales.
    let floor = ambient * (0.75 + 0.5 * gamma);
    let luma = p.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    let p = (p + Vec3::splat((floor - luma).max(0.0))).min(Vec3::ONE);
    p.powf(2.2)
}

/// CPU mirror of `night_grade` in shader.wgsl: moves the sky-lit share of
/// colour `c` (albedo × light) toward its scotopic, moon-tinted version,
/// by `n` (the night factor). Block light stays photopic.
pub fn night_grade(albedo: Vec3, c: Vec3, sky: f32, blk: f32, n: f32, sky_light: Vec3) -> Vec3 {
    let ps = (bright(sky) * sky_light).dot(LUMA);
    let pb = warm(bright(blk)).dot(LUMA);
    let s = ps / (ps + pb).max(1e-4);
    let a = albedo.dot(SCOT);
    let lum = c.dot(LUMA) / albedo.dot(LUMA).max(1e-4) * a * (a / 0.5).powf(NIGHT_CONTRAST);
    let hue = albedo / albedo.dot(LUMA).max(1e-4);
    c.lerp(lum * MOON_TINT.lerp(hue, NIGHT_HUE), n * s * NIGHT_K)
}

/// CPU mirror of `lit()` without AO and face shade: a surface of linear
/// `albedo` at (fractional) sky and block levels under `sky`, with the
/// brightness slider `gamma` and the ambient floor.
pub fn shade(
    albedo: Vec3,
    sky_level: f32,
    blk: f32,
    sky: &SkyState,
    gamma: f32,
    ambient: f32,
) -> Vec3 {
    let c = albedo * light_mult(sky_level, blk, sky.sky_light, Vec3::ONE, gamma, ambient);
    if sky.night > 0.0 {
        night_grade(albedo, c, sky_level, blk, sky.night, sky.sky_light)
    } else {
        c
    }
}

/// sRGB colour of underwater fog in full daylight (and the sky seen from
/// below water outside Snell's window).
pub const WATER_FOG_SRGB: [f64; 3] = [0.07, 0.20, 0.42];

/// The underwater fog colour for an eye at (sky, block) light `eye`: the
/// water colour lit like a white surface there (sky light × time of day,
/// warm block light, the ambient floor, the night grade). Noon in open
/// water is exactly the Phase 5a colour; at night it darkens instead of
/// glowing, and a flooded cave falls to the ambient floor.
pub fn underwater_fog(eye: Vec2, sky: &SkyState, gamma: f32, ambient: f32) -> Vec3 {
    let s = water_scatter_level(eye.x);
    linear(WATER_FOG_SRGB) * shade(Vec3::ONE, s, eye.y, sky, gamma, ambient)
}

/// The sky level that lights the water *around* an eye whose cell has sky
/// level `s`. Sky light drops one level per block of water, which through
/// the full light curve made the fog near-black 3 blocks under a noon
/// surface (the volume scattering toward the eye is lit from the bright
/// water above it, not by the eye's cell alone). `15·(s/15)^0.25` keeps
/// open water bright for the first ~10 blocks (13 → 14.5, 9 → 13.2,
/// 4 → 10.8; noon luminance 87%, 64%, 36% of the surface's) and still
/// reaches 0 in flooded caves and the deep sea.
pub fn water_scatter_level(s: f32) -> f32 {
    15.0 * (s / 15.0).clamp(0.0, 1.0).powf(0.25)
}

/// The sky seen through the surface from below (Snell's window): the
/// above-water sky three quarters of the way up, plus some sunset glow.
pub fn window_sky(sky: &SkyState) -> Vec3 {
    sky.horizon.lerp(sky.zenith, 0.75) + sky.glow * 0.5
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
        assert!(night.sky_light.min_element() >= 0.14 && night.sky_light.z >= 0.18);
        assert!(night.sky_light.z > night.sky_light.x, "bluish moonlight");
        assert_eq!((noon.night, night.night), (0.0, 1.0));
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

    fn srgb(c: [u8; 3]) -> Vec3 {
        Vec3::from(c.map(|v| srgb_to_linear(v as f64 / 255.0) as f32))
    }

    fn sat(c: Vec3) -> f32 {
        (c.max_element() - c.min_element()) / c.max_element()
    }

    /// The night grade: day output is untouched; at midnight under open
    /// sky sand is clearly darker and warmer than snow, grey keeps its
    /// Phase 5a luminance, water isn't saturated; block-lit surfaces and
    /// caves are unchanged.
    #[test]
    fn night_grade_bounds() {
        let (g, amb) = (0.5, 0.25);
        // The sun up anywhere in the day: no grade, bit for bit.
        for t in (0..=12_000).step_by(50) {
            let st = SkyState::at(t as f64);
            if st.sun_dir.y >= 0.0 {
                assert_eq!(st.night, 0.0, "t {t}");
            }
        }
        let noon = SkyState::at(6000.0);
        for i in 0..1000u32 {
            let h = |k: u32| (crate::noise::hash32(i, k, 0x6A) >> 8) as f32 / (1 << 24) as f32;
            let albedo = Vec3::new(h(0), h(1), h(2));
            let (sky, blk) = (h(3) * 15.0, h(4) * 15.0);
            let plain = albedo * light_mult(sky, blk, noon.sky_light, Vec3::ONE, g, amb);
            assert_eq!(shade(albedo, sky, blk, &noon, g, amb), plain);
        }
        let night = SkyState::at(18_000.0);
        assert_eq!(night.night, 1.0);
        let sand = srgb([215, 202, 157]);
        let snow = srgb([240, 246, 250]);
        let (sa, sn) = (
            shade(sand, 15.0, 0.0, &night, g, amb),
            shade(snow, 15.0, 0.0, &night, g, amb),
        );
        assert!(sa.dot(LUMA) <= 0.60 * sn.dot(LUMA), "sand {sa} snow {sn}");
        assert!(sa.x / sa.z > sn.x / sn.z, "sand warmer than snow");
        // Still beige, not neutral grey (sRGB red over blue).
        let to_srgb = |v: Vec3| v.powf(1.0 / 2.2);
        let (r, b) = (to_srgb(sa).x, to_srgb(sa).z);
        assert!(r / b >= 1.08, "sand {} at night", r / b);
        // Grey within ±5% of Phase 5a's night (blue moonlight × 0.24).
        let old_light = Vec3::new(0.60, 0.68, 1.0) * 0.24;
        let grey = Vec3::splat(0.5);
        let old = (grey * light_mult(15.0, 0.0, old_light, Vec3::ONE, g, amb)).dot(LUMA);
        let new = shade(grey, 15.0, 0.0, &night, g, amb).dot(LUMA);
        assert!((new / old - 1.0).abs() <= 0.05, "grey {new} vs {old}");
        // Deep water (the shader's tint is 1 at depth 7).
        let water = srgb(crate::texture::WATER_BASE);
        let w = shade(water, 15.0, 0.0, &night, g, amb);
        let w_old = srgb([30, 82, 200]) * light_mult(15.0, 0.0, old_light, Vec3::ONE, g, amb);
        assert!(
            // (0.75 before NIGHT_HUE kept some of the albedo's hue.)
            sat(w) <= 0.80 && sat(w_old) > 0.95,
            "{} vs {}",
            sat(w),
            sat(w_old)
        );
        // Block light only (sky 0): unchanged at night.
        for blk in [4.0, 9.0, 15.0] {
            let plain = sand * light_mult(0.0, blk, night.sky_light, Vec3::ONE, g, amb);
            let got = shade(sand, 0.0, blk, &night, g, amb);
            assert!((got - plain).abs().max_element() < 1e-6, "blk {blk}");
        }
    }

    #[test]
    fn underwater_fog_follows_the_eye_light() {
        let (g, amb) = (0.5, 0.25);
        let noon = SkyState::at(6000.0);
        let fog = |eye: Vec2, st: &SkyState| underwater_fog(eye, st, g, amb);
        // Noon, open water: the Phase 5a colour exactly.
        assert_eq!(fog(Vec2::new(15.0, 0.0), &noon), linear(WATER_FOG_SRGB));
        let night = SkyState::at(18_000.0);
        let n = fog(Vec2::new(15.0, 0.0), &night);
        assert!(n.dot(LUMA) <= 0.2 * linear(WATER_FOG_SRGB).dot(LUMA), "{n}");
        // A flooded cave: the ambient floor, day or night.
        let floor =
            linear(WATER_FOG_SRGB) * light_mult(0.0, 0.0, noon.sky_light, Vec3::ONE, g, amb);
        assert_eq!(fog(Vec2::ZERO, &noon), floor);
        assert!((fog(Vec2::ZERO, &night) - floor).abs().max_element() < 1e-6);
        // A few blocks down at noon (sky 13 → 10): still bright, well
        // above half the surface colour, and darker with depth.
        let surf = linear(WATER_FOG_SRGB).dot(LUMA);
        let mut last = surf;
        for s in [13.0, 12.0, 11.0, 10.0] {
            let l = fog(Vec2::new(s, 0.0), &noon).dot(LUMA);
            assert!(l > 0.5 * surf && l <= last, "sky {s}: {l} vs {surf}");
            last = l;
        }
        // Next to glowstone: warm (red over blue relative to the water).
        let lit = fog(Vec2::new(0.0, 14.0), &night) / linear(WATER_FOG_SRGB);
        assert!(lit.x > lit.z);
    }

    /// The grade and its constants in the shader match this mirror.
    #[test]
    fn night_grade_matches_wgsl() {
        let src = include_str!("shader.wgsl");
        for line in [
            "const SCOT = vec3(0.033, 0.766, 0.202);",
            "const MOON_TINT = vec3(0.97, 0.99, 1.10);",
            "const NIGHT_K: f32 = 0.6;",
            "const NIGHT_CONTRAST: f32 = 0.3;",
            "let s = ps / max(ps + pb, 1e-4);",
            "let a = dot(albedo, SCOT);",
            "let lum = dot(c, LUMA) / max(dot(albedo, LUMA), 1e-4) * a * pow(a / 0.5, NIGHT_CONTRAST);",
            "let hue = albedo / max(dot(albedo, LUMA), 1e-4);",
            "return mix(c, lum * mix(MOON_TINT, hue, NIGHT_HUE), camera.misc.x * s * NIGHT_K);",
            "const NIGHT_HUE: f32 = 0.3;",
            "if camera.misc.x > 0.0 {",
        ] {
            assert!(src.contains(line), "{line}");
        }
        assert_eq!(SCOT, Vec3::new(0.033, 0.766, 0.202));
        assert_eq!((NIGHT_K, NIGHT_CONTRAST, NIGHT_HUE), (0.6, 0.3, 0.3));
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

    /// The haze leaves full detail untouched, adds about a third at 1,000
    /// blocks (R 12, 3 LOD levels), rises monotonically, and stays off
    /// without LOD. The shader mirrors the constant.
    #[test]
    fn haze_shape() {
        let full = fog_range(12);
        let lod = view_fog(12, 3);
        let k = haze_scale(lod, Some(full));
        assert!(k > 0.0);
        assert_eq!(haze_scale(full, Some(full)), 0.0, "no LOD: no haze");
        assert_eq!(haze_scale(lod, None), 0.0);
        assert_eq!(haze(full.0, full.0, k), 0.0);
        assert_eq!(haze(10.0, full.0, k), 0.0);
        let at_1000 = haze(1000.0, full.0, k);
        assert!((0.2..=0.35).contains(&at_1000), "{at_1000}");
        let mut prev = 0.0;
        for d in (0..3000).step_by(50) {
            let h = haze(d as f32, full.0, k);
            assert!(h >= prev && h < HAZE_MAX);
            prev = h;
        }
        let src = include_str!("shader.wgsl");
        assert!(src.contains(&format!("const HAZE_MAX: f32 = {HAZE_MAX:?};")));
    }

    /// The Phase 6a light function, kept as the oracle: the sun term with
    /// k = 0 (shadows off, night) must equal it bit for bit.
    fn light_mult_6a(sky: f32, blk: f32, sky_light: Vec3, gamma: f32, ambient: f32) -> Vec3 {
        let p = (bright(sky) * sky_light + warm(bright(blk))).clamp(Vec3::ZERO, Vec3::ONE);
        let lifted = Vec3::ONE - (Vec3::ONE - p).powf(4.0);
        let p = p.lerp(lifted, gamma);
        let floor = ambient * (0.75 + 0.5 * gamma);
        let luma = p.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        let p = (p + Vec3::splat((floor - luma).max(0.0))).min(Vec3::ONE);
        p.powf(2.2)
    }

    #[test]
    fn sun_term_keeps_6a_and_caves() {
        let noon = SkyState::at(6000.0);
        let m = |s, b, k, vis, fade| {
            light_mult_sun(s, b, noon.sky_light, Vec3::ONE, 0.5, 0.25, k, vis, fade)
        };
        for s in 0..=15 {
            for b in [0.0, 7.0, 15.0] {
                for vis in [0.0, 0.5, 1.0] {
                    let s = s as f32;
                    let old = light_mult_6a(s, b, noon.sky_light, 0.5, 0.25);
                    for fade in [0.0, 1.0] {
                        assert_eq!(m(s, b, 0.0, vis, fade), old, "k = 0 is Phase 6a exactly");
                    }
                    let lit = m(s, b, 0.4, 1.0, 1.0);
                    assert!(
                        lit.abs_diff_eq(old, 1e-6),
                        "a fully lit face without shadow information is unchanged"
                    );
                    // Lit by the shadow map: never darker than 6a, and the
                    // same under open sky.
                    let sunfleck = m(s, b, 0.4, 1.0, 0.0);
                    assert!(sunfleck.cmpge(old - 1e-6).all());
                    if s == 15.0 {
                        assert!(sunfleck.abs_diff_eq(old, 1e-6));
                    }
                }
            }
        }
        // Sky light 0 (caves): the shadow term changes nothing.
        for vis in [0.0, 0.3, 1.0] {
            for fade in [0.0, 0.5, 1.0] {
                assert_eq!(m(0.0, 9.0, 0.4, vis, fade), m(0.0, 9.0, 0.0, 1.0, 1.0));
            }
        }
        // Shadowed / lit in the perceptual sky term at noon: 1 − k.
        let k = crate::shadow::sun_share(noon.sun_dir.y);
        assert!((k - crate::shadow::SUN_SHARE).abs() < 1e-6);
        let term = |vis: f32| sky_term(15.0, k, vis, 0.0) * noon.sky_light.x;
        assert!((term(0.0) / term(1.0) - 0.6).abs() < 1e-6);
        let src = include_str!("shader.wgsl");
        assert!(src.contains(&format!("const SUN_GAP_LO: f32 = {SUN_GAP_LO:?};")));
        assert!(src.contains(&format!("const SUN_GAP_HI: f32 = {SUN_GAP_HI:?};")));
    }

    /// Indirect sky light (sky < 15: a room lit through a shaft, an
    /// overhang) is never darkened twice: a shadow brings any surface down
    /// to the open-sky shadow level at most, and sky levels already at or
    /// below it are untouched.
    #[test]
    fn shadow_never_darkens_indirect_sky_light_twice() {
        let k = 0.4;
        let shade = sky_term(15.0, k, 0.0, 0.0);
        assert!((shade - (1.0 - k)).abs() < 1e-6);
        for s in 0..=15 {
            let s = s as f32;
            let b = bright(s);
            for fade in [0.0, 0.5, 1.0] {
                let t = sky_term(s, k, 0.0, fade);
                assert!(t <= b + 1e-6, "a shadow only darkens");
                assert!(
                    t >= b.min(shade) - 1e-6,
                    "level {s}: below the shadow level"
                );
                if b <= 1.0 - k {
                    assert_eq!(t, b, "level {s}: shadowed indirect light unchanged");
                }
                // More sun, more light.
                let mut prev = t;
                for vis in [0.25, 0.5, 1.0] {
                    let t = sky_term(s, k, vis, fade);
                    assert!(t >= prev - 1e-6);
                    prev = t;
                }
            }
            if s <= SUN_GAP_LO && b <= 1.0 - k {
                // The shader's `needs_sun` skip is exact here.
                for (vis, fade) in [(0.0, 0.0), (1.0, 0.0), (0.4, 0.7), (1.0, 1.0)] {
                    assert_eq!(sky_term(s, k, vis, fade), b, "level {s}");
                }
            }
        }
    }

    /// Under a canopy (sky 6-13) the shadow map's sunflecks show: lit spots
    /// are clearly brighter than shadowed ones, which keep the flood fill's
    /// level (round 2: the clamp alone left canopy floors uniform).
    #[test]
    fn sunflecks_under_a_canopy() {
        let k = 0.4;
        for s in 6..=13 {
            let s = s as f32;
            let shadowed = sky_term(s, k, 0.0, 0.0);
            let fleck = sky_term(s, k, 1.0, 0.0);
            assert_eq!(shadowed, bright(s).min(1.0 - k));
            assert!(fleck >= shadowed + 0.15, "level {s}: {shadowed} → {fleck}");
            assert!(fleck <= 1.0);
            // Beyond the shadow distance: the flood fill's level, uniform.
            assert!((sky_term(s, k, 1.0, 1.0) - bright(s)).abs() < 1e-6);
        }
    }
}
