//! Sun shadow maths (Phase 6b, `docs/design/phase6b-visuals.md` §3): the
//! cascade splits, bounding spheres, the light basis tied to the sun path,
//! sun quantisation, texel-snapped cascade fits in f64, light-space
//! matrices relative to `cam_block`, cull frustums and cache keys. Pure (no
//! GPU); `shadow_pass.rs` turns a [`ShadowFrame`] into depth passes and the
//! shader's `Shadow` uniform.
//!
//! Conventions (reversed-Z like the camera): light-space depth is 1 nearest
//! the sun and 0 at the slab's far end; the maps clear to 0 and keep the
//! *greatest* depth (`Greater`); a receiver is lit when its depth is at
//! least the stored one (`GreaterEqual` comparison sampler). Only faces
//! pointing away from the sun cast (chunk meshes are closed surfaces, so
//! the back sheet lies at least a block behind every lit surface: no acne,
//! no peter-panning, no depth bias).

use glam::{DMat4, DVec3, DVec4, IVec3, Mat4, Vec3, Vec4, Vec4Swizzles};

use crate::frustum::Frustum;
use crate::settings::ShadowQuality;

/// Most cascades (the uniform's array size).
pub const MAX_CASCADES: usize = 4;
/// At most this share of the perceptual sky term is the direct sun (noon):
/// a shadowed sun-facing face keeps 1 − k of it.
pub const SUN_SHARE: f32 = 0.4;
/// The sun direction used for shadows and N·L moves in steps of this many
/// degrees of the sky's rotation: a paused clock never moves the maps, and
/// a running one re-renders them every ~0.8 s at a 20-minute day.
pub const SUN_STEP_DEG: f64 = 0.25;
/// Casters up to this far sunward of a cascade's sphere are drawn (beyond,
/// they are pancaked onto the near plane); bounds the depth slab so
/// `Depth16Unorm` stays precise (≤ 0.033 block at High, R ≤ 17).
pub const SHADOW_REACH: f64 = 1024.0;
/// The slab's far end snaps to multiples of this (blocks), so a cascade's
/// depth mapping (and its cache key) only changes every few blocks of
/// camera movement along the light.
pub const Z_STEP: f64 = 8.0;
/// Practical split scheme blend (logarithmic share).
pub const SPLIT_LAMBDA: f64 = 0.8;
/// Receivers fade to unshadowed between this share of the shadow distance
/// and its end.
pub const FADE_START: f32 = 0.85;
/// Width of the dithered blend band at a cascade's edge, as a share of its
/// half-size.
pub const BLEND_BAND: f32 = 0.1;
/// The world top (blocks): nothing casts above it.
const WORLD_TOP: f64 = 256.0;

/// What one quality level draws (`for_quality`, design §3.3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowConfig {
    pub cascades: usize,
    /// Map resolution (square, per cascade).
    pub res: u32,
    /// Shadow distance D (blocks, horizontal at the fade): cascades cover
    /// the view out to it.
    pub distance: f32,
    /// PCF taps: 1 (one hardware 2×2 compare) or 4 (a 3×3 tent).
    pub taps: u32,
}

impl ShadowConfig {
    /// `None` when shadows are off. `full_fog_end` is the full-detail fog
    /// end (`atmosphere::fog_range(R).1`): shadows cover full-detail
    /// terrain, LOD terrain beyond keeps its N·L sun and shade sides.
    pub fn for_quality(q: ShadowQuality, full_fog_end: f32) -> Option<Self> {
        match q {
            ShadowQuality::Off => None,
            ShadowQuality::Low => Some(Self {
                cascades: 2,
                res: 1024,
                distance: full_fog_end.clamp(32.0, 160.0),
                taps: 1,
            }),
            ShadowQuality::High => Some(Self {
                cascades: 4,
                res: 2048,
                distance: full_fog_end.clamp(32.0, 512.0),
                taps: 4,
            }),
        }
    }

    /// GPU bytes of the maps (`Depth16Unorm`).
    pub fn bytes(&self) -> u64 {
        self.cascades as u64 * self.res as u64 * self.res as u64 * 2
    }
}

/// Far ends of the cascades (blocks from the eye along the view), the
/// practical split scheme with near 1: `b_i = λ·D^(i/N) + (1 − λ)(1 + (D −
/// 1)·i/N)`. The last is D.
pub fn cascade_splits(n: usize, d: f64) -> Vec<f64> {
    (1..=n)
        .map(|i| {
            let f = i as f64 / n as f64;
            SPLIT_LAMBDA * d.powf(f) + (1.0 - SPLIT_LAMBDA) * (1.0 + (d - 1.0) * f)
        })
        .collect()
}

/// Radius (whole blocks) of a sphere around `eye + fwd·b` that holds the
/// view frustum from the eye out to depth `b`: `ceil(b·max(1, √(tan²h +
/// tan²v)))`. Depends only on b, fov and aspect, so turning the camera
/// never changes a cascade's texel size.
pub fn cascade_radius(b: f64, fov_y: f64, aspect: f64) -> f64 {
    let tv = (fov_y * 0.5).tan();
    let th = tv * aspect;
    (b * (th * th + tv * tv).sqrt().max(1.0)).ceil()
}

/// Rounds the sky rotation (radians) to the [`SUN_STEP_DEG`] grid.
pub fn quantise_sun(theta: f64) -> f64 {
    let step = SUN_STEP_DEG.to_radians();
    (theta / step).round() * step
}

/// The light basis for the sky rotation `theta`: `s` toward the sun (the
/// same direction as `atmosphere::SkyState::sun_dir`), `u` the sun path's
/// axis (constant: the maps never roll during the day), `r = u × s`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightBasis {
    pub r: DVec3,
    pub u: DVec3,
    pub s: DVec3,
}

impl LightBasis {
    pub fn at(theta: f64) -> Self {
        let t = (crate::atmosphere::SUN_TILT_DEG as f64).to_radians();
        let tilt = |v: DVec3| {
            DVec3::new(
                v.x,
                t.cos() * v.y - t.sin() * v.z,
                t.sin() * v.y + t.cos() * v.z,
            )
        };
        let s = tilt(DVec3::new(-theta.sin(), theta.cos(), 0.0)).normalize();
        let u = tilt(DVec3::Z);
        let r = u.cross(s);
        Self { r, u, s }
    }
}

/// `k` for a sun at elevation `sun_y`: [`SUN_SHARE`] while the sun is well
/// up, fading to 0 between 8.6° and 1.7° (long sunset shadows stay). 0 at
/// night: no moon shadows.
pub fn sun_share(sun_y: f32) -> f32 {
    let t = ((sun_y - 0.03) / (0.15 - 0.03)).clamp(0.0, 1.0);
    SUN_SHARE * t * t * (3.0 - 2.0 * t)
}

/// The N·L wrap (`sun_vis` step 1): 1 facing the sun, 0 facing away, a
/// smooth band ±0.2 around perpendicular.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "CPU mirror of sun_vis; used by tests")
)]
pub fn wrap(ndl: f32) -> f32 {
    let t = ((ndl + 0.2) / 0.4).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Faces that cast (bit per `Face`, +X −X +Y −Y +Z −Z): those whose normal
/// points away from the sun. Perpendicular faces have no area in the light
/// view and are skipped.
pub fn light_face_mask(sun: Vec3) -> u8 {
    let mut m = 0;
    for (f, face) in crate::block::Face::ALL.iter().enumerate() {
        if IVec3::from(face.normal()).as_vec3().dot(sun) < 0.0 {
            m |= 1 << f;
        }
    }
    m
}

/// CPU mirror of the receiver offset in `sun_vis`: a face pointing toward
/// the sun moves one texel along its normal (the wall-base edge texel); one
/// facing away moves half a block toward the sun (into its own block, where
/// nothing else can be), so it never compares against itself.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "CPU mirror of sun_vis; used by tests")
)]
pub fn receiver_offset(normal: Vec3, sun: Vec3, texel: f32) -> Vec3 {
    if normal.dot(sun) > 0.0 {
        normal * texel
    } else {
        sun * 0.5
    }
}

/// What identifies a cascade's map contents: the snapped world fit, the
/// sun step and the resolution. Equal keys (and an unchanged chunk store)
/// mean the map from an earlier frame is still exact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CascadeKey {
    pub cx: i64,
    pub cy: i64,
    pub z_far: i64,
    pub z_near_bits: u64,
    pub radius: i64,
    pub sun: i64,
    pub res: u32,
}

/// One cascade's fit for one frame.
#[derive(Clone, Copy, Debug)]
pub struct Cascade {
    /// Light view-projection relative to `cam_block` (x, y in [-1, 1]
    /// across the snapped square; z 0 at the far end, 1 at the near plane).
    pub view_proj: Mat4,
    /// Its planes (relative to `cam_block`): 4 sides and the far end; the
    /// near plane passes everything (pancaked casters still draw).
    pub frustum: Frustum,
    /// World size of one texel (blocks).
    pub texel: f32,
    /// Sphere radius (blocks).
    #[cfg_attr(not(test), allow(dead_code, reason = "used by tests"))]
    pub radius: f64,
    pub key: CascadeKey,
}

/// Fits cascade sphere (centre `eye + fwd·b`, radius `radius`) for map
/// resolution `res`, snapped to whole texels in f64 world space, with the
/// matrix made relative to `cam_block` before the cast to f32 (exact at
/// ±1e6, like `Camera::relative_view_proj`). `sun_step` is the quantised
/// sun's step index (part of the key).
#[allow(clippy::too_many_arguments, reason = "one cascade's fit inputs")]
pub fn fit_cascade(
    eye: DVec3,
    fwd: DVec3,
    b: f64,
    radius: f64,
    basis: &LightBasis,
    res: u32,
    cam_block: IVec3,
    sun_step: i64,
) -> Cascade {
    let LightBasis { r, u, s } = *basis;
    let c = eye + fwd * b;
    let t = 2.0 * radius / res as f64;
    let (ix, iy) = ((c.dot(r) / t).floor(), (c.dot(u) / t).floor());
    let (cx, cy) = (ix * t, iy * t);
    let zc = c.dot(s);
    let z_far = ((zc - radius) / Z_STEP).floor() * Z_STEP;
    // The largest `p·s` of the prism over the snapped square below the
    // world top: no caster lies sunward of it.
    let z_mid = z_far + radius;
    let centre_y = cx * r.y + cy * u.y + z_mid * s.y;
    let sy = s.y.max(0.02);
    let z_top = z_mid + (WORLD_TOP - centre_y + radius * (r.y.abs() + u.y.abs())) / sy;
    let z_near = z_top
        .min(z_far + 2.0 * radius + Z_STEP + SHADOW_REACH)
        .max(z_far + 1.0);
    let cb = cam_block.as_dvec3();
    let depth = z_near - z_far;
    // Rows: x, y, z, w of the orthographic map (w = 1).
    let row = |axis: DVec3, scale: f64, off: f64| {
        DVec4::new(axis.x, axis.y, axis.z, cb.dot(axis) - off) / scale
    };
    let rows = [
        row(r, radius, cx),
        row(u, radius, cy),
        row(s, depth, z_far),
        DVec4::new(0.0, 0.0, 0.0, 1.0),
    ];
    let m = DMat4::from_cols_array_2d(&[
        [rows[0].x, rows[1].x, rows[2].x, rows[3].x],
        [rows[0].y, rows[1].y, rows[2].y, rows[3].y],
        [rows[0].z, rows[1].z, rows[2].z, rows[3].z],
        [rows[0].w, rows[1].w, rows[2].w, rows[3].w],
    ]);
    let view_proj = m.as_mat4();
    Cascade {
        view_proj,
        frustum: planes_of(view_proj),
        texel: t as f32,
        radius,
        key: CascadeKey {
            cx: ix as i64,
            cy: iy as i64,
            z_far: z_far as i64,
            z_near_bits: z_near.to_bits(),
            radius: radius as i64,
            sun: sun_step,
            res,
        },
    }
}

/// The cull planes of an orthographic map: left, right, bottom, top, the
/// far end (z ≥ 0), and a pass-all near plane.
fn planes_of(m: Mat4) -> Frustum {
    let (r0, r1, r2, r3) = (m.row(0), m.row(1), m.row(2), m.row(3));
    let n = |p: Vec4| p / p.xyz().length();
    Frustum::from_planes([
        n(r3 + r0),
        n(r3 - r0),
        n(r3 + r1),
        n(r3 - r1),
        n(r2),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    ])
}

/// Everything the shadow passes and receivers need this frame.
#[derive(Clone, Debug)]
pub struct ShadowFrame {
    pub config: ShadowConfig,
    pub cascades: Vec<Cascade>,
    /// Unit vector toward the quantised sun.
    pub sun: Vec3,
    /// The sun share k (0: no passes, no lookups).
    pub k: f32,
}

/// The camera inputs of a fit.
#[derive(Clone, Copy, Debug)]
pub struct ShadowView {
    pub eye: DVec3,
    pub fwd: DVec3,
    pub fov_y: f64,
    pub aspect: f64,
    pub cam_block: IVec3,
}

/// Fits every cascade for `config` at sky rotation `theta` (radians,
/// unquantised). `k` is 0 below the sun-share cut-off: the caller skips the
/// passes then.
pub fn shadow_frame(config: ShadowConfig, theta: f64, view: &ShadowView) -> ShadowFrame {
    let q = quantise_sun(theta);
    let step = (q / SUN_STEP_DEG.to_radians()).round() as i64;
    let basis = LightBasis::at(q);
    let sun = basis.s.as_vec3();
    let k = sun_share(sun.y);
    let splits = cascade_splits(config.cascades, config.distance as f64);
    let cascades = splits
        .iter()
        .map(|&b| {
            let radius = cascade_radius(b, view.fov_y, view.aspect);
            fit_cascade(
                view.eye,
                view.fwd,
                b,
                radius,
                &basis,
                config.res,
                view.cam_block,
                step,
            )
        })
        .collect();
    ShadowFrame {
        config,
        cascades,
        sun,
        k,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_practical_scheme() {
        let s = cascade_splits(4, 336.0);
        let want = [20.4, 48.4, 113.2, 336.0];
        for (a, b) in s.iter().zip(want) {
            assert!((a - b).abs() < 0.1, "{s:?}");
        }
        let s = cascade_splits(2, 160.0);
        assert!(
            (s[0] - 26.2).abs() < 0.1 && (s[1] - 160.0).abs() < 1e-9,
            "{s:?}"
        );
        assert!(s.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn sphere_contains_slice() {
        for fov in [30.0f64, 70.0, 110.0] {
            for aspect in [4.0 / 3.0, 16.0 / 9.0, 21.0 / 9.0] {
                let b = 50.0;
                let r = cascade_radius(b, fov.to_radians(), aspect);
                let tv = (fov.to_radians() / 2.0).tan();
                let th = tv * aspect;
                // Eye at the origin looking down -z; centre at depth b.
                let c = DVec3::new(0.0, 0.0, -b);
                for d in [1.0, b * 0.3, b] {
                    for (sx, sy) in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
                        let p = DVec3::new(sx * th * d, sy * tv * d, -d);
                        assert!(p.distance(c) <= r + 1e-9, "fov {fov} aspect {aspect}");
                    }
                }
                assert!(DVec3::ZERO.distance(c) <= r);
            }
        }
        assert_eq!(cascade_radius(20.4, 70f64.to_radians(), 16.0 / 9.0), 30.0);
    }

    #[test]
    fn light_basis_never_rolls() {
        let u0 = LightBasis::at(0.0).u;
        for i in 0..100 {
            let b = LightBasis::at(i as f64 * 0.0731);
            assert!(b.u.abs_diff_eq(u0, 1e-12));
            assert!((b.r.dot(b.u)).abs() < 1e-12);
            assert!((b.r.dot(b.s)).abs() < 1e-12);
            assert!((b.u.dot(b.s)).abs() < 1e-12);
            assert!((b.r.length() - 1.0).abs() < 1e-12);
            assert!(b.r.cross(b.u).abs_diff_eq(b.s, 1e-12), "right-handed");
        }
        // The same sun as the sky.
        for t in [0.0, 3000.0, 6000.0, 11000.0] {
            let sky = crate::atmosphere::SkyState::at(t);
            let theta = std::f64::consts::TAU * crate::sim::time::celestial_angle(t);
            let s = LightBasis::at(theta).s.as_vec3();
            assert!(
                s.abs_diff_eq(sky.sun_dir, 1e-5),
                "{t}: {s} vs {}",
                sky.sun_dir
            );
        }
    }

    #[test]
    fn quantise_sun_steps() {
        let step = SUN_STEP_DEG.to_radians();
        for i in 0..1000 {
            let a = i as f64 * 0.0123;
            let q = quantise_sun(a);
            assert!((q - a).abs() <= step / 2.0 + 1e-12);
            assert_eq!(quantise_sun(q), q, "idempotent");
            assert!(((q / step).round() * step - q).abs() < 1e-12);
        }
    }

    fn view(eye: DVec3, yaw: f64, pitch: f64) -> ShadowView {
        let fwd = DVec3::new(
            yaw.cos() * pitch.cos(),
            pitch.sin(),
            yaw.sin() * pitch.cos(),
        );
        ShadowView {
            eye,
            fwd,
            fov_y: 70f64.to_radians(),
            aspect: 16.0 / 9.0,
            cam_block: eye.floor().as_ivec3(),
        }
    }

    /// Light-space texel coordinates (f64 reference) of a world point.
    fn texel_of(c: &Cascade, cam_block: IVec3, p: DVec3) -> (f64, f64) {
        let rel = (p - cam_block.as_dvec3()).as_vec3();
        let ndc = c.view_proj * rel.extend(1.0);
        let res = c.key.res as f64;
        (
            (ndc.x as f64 * 0.5 + 0.5) * res,
            (ndc.y as f64 * 0.5 + 0.5) * res,
        )
    }

    #[test]
    fn snapping_is_texel_stable() {
        let cfg = ShadowConfig::for_quality(ShadowQuality::High, 336.0).unwrap();
        let theta = 0.3;
        for base in [
            DVec3::new(10.3, 80.2, -5.7),
            DVec3::new(1_000_000.3, 90.0, -1_000_000.6),
            DVec3::new(-999_999.4, 70.0, 999_998.2),
        ] {
            let p = base + DVec3::new(3.25, -4.0, 6.5);
            let phase = |eye: DVec3, yaw: f64| {
                let v = view(eye, yaw, -0.2);
                let f = shadow_frame(cfg, theta, &v);
                let c = &f.cascades[1];
                let (x, y) = texel_of(c, v.cam_block, p);
                ((x.fract() + 1.0).fract(), (y.fract() + 1.0).fract())
            };
            let a = phase(base, 0.4);
            for (off, yaw) in [
                (DVec3::new(0.01, 0.0, 0.0), 0.4),
                (DVec3::new(0.0, 0.1, 0.03), 0.4),
                (DVec3::ZERO, 0.4 + 0.5f64.to_radians()),
                (DVec3::new(0.5, 0.0, 0.5), 0.4 + 5f64.to_radians()),
            ] {
                let b = phase(base + off, yaw);
                let d = |x: f64, y: f64| {
                    let e = (x - y).abs();
                    e.min(1.0 - e)
                };
                // f32 relative positions: ~1e-3 texel of slack.
                assert!(
                    d(a.0, b.0) < 2e-3 && d(a.1, b.1) < 2e-3,
                    "{base}: {a:?} vs {b:?}"
                );
            }
        }
    }

    #[test]
    fn slab_bounds() {
        let cfg = ShadowConfig::for_quality(ShadowQuality::High, 336.0).unwrap();
        for theta in [0.0, 0.6, -0.9, 1.3] {
            let v = view(DVec3::new(100.5, 90.0, -40.25), 0.7, -0.3);
            let f = shadow_frame(cfg, theta, &v);
            for c in &f.cascades {
                let LightBasis { s, .. } = LightBasis::at(quantise_sun(theta));
                // The receiver sphere (below the world top) maps into
                // [0, 1] depth.
                let centre = v.eye + v.fwd * (c.radius / 1.43).min(c.radius);
                for dir in [s, -s] {
                    let p = centre + dir * c.radius * 0.99;
                    if p.y >= WORLD_TOP {
                        continue; // nothing there to receive
                    }
                    let rel = (p - v.cam_block.as_dvec3()).as_vec3();
                    let z = (c.view_proj * rel.extend(1.0)).z;
                    assert!((-1e-3..=1.0 + 1e-3).contains(&z), "z {z}");
                }
                let depth = 1.0 / c.view_proj.row(2).xyz().length() as f64;
                assert!(depth <= 2.0 * c.radius + Z_STEP + SHADOW_REACH + 1.0);
                // A point at the world top over the centre is at or below
                // the near plane (z ≤ 1) or pancaked onto it.
                let top = DVec3::new(v.eye.x, 255.0, v.eye.z);
                let rel = (top - v.cam_block.as_dvec3()).as_vec3();
                let z = (c.view_proj * rel.extend(1.0)).z;
                assert!(z >= 0.0, "world top is never behind the far end");
            }
        }
    }

    #[test]
    fn cascade_planes_match_matrix() {
        let cfg = ShadowConfig::for_quality(ShadowQuality::Low, 336.0).unwrap();
        let v = view(DVec3::new(5.5, 70.0, 5.5), 1.0, -0.4);
        let f = shadow_frame(cfg, 0.5, &v);
        let mut rng = 0x1234_5678u32;
        let mut next = || {
            rng = crate::noise::hash32(rng, 7, 99);
            rng as f32 / u32::MAX as f32
        };
        for c in &f.cascades {
            for _ in 0..2000 {
                let p = Vec3::new(next() - 0.5, next() * 0.5, next() - 0.5) * 600.0;
                let ndc = c.view_proj * p.extend(1.0);
                let inside = ndc.x.abs() <= 1.0 && ndc.y.abs() <= 1.0 && ndc.z >= 0.0;
                let margin = ndc.x.abs().max(ndc.y.abs()) - 1.0;
                if margin.abs() < 1e-3 || ndc.z.abs() < 1e-3 {
                    continue;
                }
                assert_eq!(c.frustum.intersects_aabb(p, p), inside, "{p}: {ndc}");
            }
        }
    }

    #[test]
    fn face_masks() {
        use crate::block::Face;
        let noon = LightBasis::at(0.0).s.as_vec3();
        let m = light_face_mask(noon);
        assert_eq!(m & (1 << Face::NegY as u8), 1 << Face::NegY as u8);
        assert_eq!(m & (1 << Face::NegZ as u8), 1 << Face::NegZ as u8);
        assert_eq!(m & (1 << Face::PosY as u8), 0);
        // Exhaustive against the normals.
        for theta in [0.1, 0.9, -0.7, 1.4] {
            let sun = LightBasis::at(theta).s.as_vec3();
            let m = light_face_mask(sun);
            for (f, face) in Face::ALL.iter().enumerate() {
                let casts = IVec3::from(face.normal()).as_vec3().dot(sun) < 0.0;
                assert_eq!(m >> f & 1 == 1, casts);
            }
        }
    }

    #[test]
    fn sun_share_curve() {
        assert_eq!(sun_share(-0.5), 0.0);
        assert_eq!(sun_share(0.03), 0.0);
        assert_eq!(sun_share(0.15), SUN_SHARE);
        assert_eq!(sun_share(0.9), SUN_SHARE);
        assert!(sun_share(0.09) > 0.0 && sun_share(0.09) < SUN_SHARE);
        assert_eq!(wrap(1.0), 1.0);
        assert_eq!(wrap(-1.0), 0.0);
        assert_eq!(wrap(0.0), 0.5);
    }

    #[test]
    fn receiver_offsets() {
        let sun = LightBasis::at(0.4).s.as_vec3();
        let texel = 0.03;
        for face in crate::block::Face::ALL {
            let n = IVec3::from(face.normal()).as_vec3();
            let o = receiver_offset(n, sun, texel);
            if n.dot(sun) > 0.0 {
                assert!((o.length() - texel).abs() < 1e-6);
            } else {
                // Into the receiver's own block: the move along the inward
                // normal is positive and under a block.
                let inward = -n.dot(o);
                assert!((0.0..1.0).contains(&inward));
                assert!((o.length() - 0.5).abs() < 1e-6);
            }
        }
    }
}
