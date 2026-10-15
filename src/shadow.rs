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

#[cfg(test)]
use glam::Vec2;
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
/// Receivers this far beyond the shadow distance still count when culling
/// casters (blocks): the receiver offset (≤ half a block) and the PCF tent
/// (≤ 1.5 texels of the last cascade, under a block).
const FOOTPRINT_MARGIN: f64 = 2.0;
/// The receiver footprint's cull bounds snap outward to multiples of this
/// (blocks), so they (and the cache key) change only every few blocks of
/// camera movement.
const FOOTPRINT_STEP: f64 = 16.0;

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
    /// The cull square's sides where the receiver footprint narrows it
    /// (r lo, r hi, u lo, u hi, in [`FOOTPRINT_STEP`]s), `None` where the
    /// fit's own side holds.
    pub cull: [Option<i64>; 4],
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

/// The light-space interval (along unit `axis`) that receivers within
/// horizontal distance `d` of `eye` (any height in the world) project onto,
/// widened by [`FOOTPRINT_MARGIN`] and snapped outward to
/// [`FOOTPRINT_STEP`]s: `(lo, hi)` in steps.
fn receiver_span(eye: DVec3, axis: DVec3, d: f64) -> (i64, i64) {
    let c = DVec3::new(eye.x, WORLD_TOP * 0.5, eye.z).dot(axis);
    let e = (d + FOOTPRINT_MARGIN) * axis.x.hypot(axis.z) + WORLD_TOP * 0.5 * axis.y.abs();
    (
        ((c - e) / FOOTPRINT_STEP).floor() as i64,
        ((c + e) / FOOTPRINT_STEP).ceil() as i64,
    )
}

/// Fits cascade sphere (centre `eye + fwd·b`, radius `radius`) for map
/// resolution `res`, snapped to whole texels in f64 world space, with the
/// matrix made relative to `cam_block` before the cast to f32 (exact at
/// ±1e6, like `Camera::relative_view_proj`). `sun_step` is the quantised
/// sun's step index (part of the key).
///
/// `distance` is the shadow distance D: receivers beyond it (horizontally)
/// are never shadowed, so the cull planes (not the map) shrink to the part
/// of the square that receivers within D project onto. A caster outside
/// that footprint can only shade texels nothing reads. For the last
/// cascade (a sphere ≈ 1.43 D) this halves the caster area at noon.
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
    distance: f64,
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
    // The receiver footprint's sides where they narrow the square.
    let mut cull = [None; 4];
    for (a, (axis, centre)) in [(r, cx), (u, cy)].into_iter().enumerate() {
        let (lo, hi) = receiver_span(eye, axis, distance);
        if lo as f64 * FOOTPRINT_STEP > centre - radius {
            cull[2 * a] = Some(lo);
        }
        if (hi as f64 * FOOTPRINT_STEP) < centre + radius {
            cull[2 * a + 1] = Some(hi);
        }
    }
    let key = CascadeKey {
        cx: ix as i64,
        cy: iy as i64,
        z_far: z_far as i64,
        z_near_bits: z_near.to_bits(),
        radius: radius as i64,
        sun: sun_step,
        res,
        cull,
    };
    Cascade::of_key(key, basis, cam_block)
}

impl Cascade {
    /// The cascade a key describes, relative to `cam_block`: everything
    /// but the camera block is in the key, so a map rendered on an earlier
    /// frame is read with exactly the matrix it was rendered with (the
    /// cache and staggered cascades). `basis` must be the key's sun step's.
    pub fn of_key(key: CascadeKey, basis: &LightBasis, cam_block: IVec3) -> Self {
        let LightBasis { r, u, s } = *basis;
        let radius = key.radius as f64;
        let t = 2.0 * radius / key.res as f64;
        let (cx, cy) = (key.cx as f64 * t, key.cy as f64 * t);
        let z_far = key.z_far as f64;
        let z_near = f64::from_bits(key.z_near_bits);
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
        // Cull bounds in NDC: the square ([-1, 1]) narrowed by the
        // footprint.
        let to_ndc = |steps: i64, centre: f64| {
            (((steps as f64 * FOOTPRINT_STEP - centre) / radius) as f32).clamp(-1.0, 1.0)
        };
        let side = |i: usize, centre: f64, default: f32| {
            key.cull[i].map_or(default, |v| to_ndc(v, centre))
        };
        let ndc = [
            side(0, cx, -1.0),
            side(1, cx, 1.0),
            side(2, cy, -1.0),
            side(3, cy, 1.0),
        ];
        Cascade {
            view_proj,
            frustum: planes_of(view_proj, ndc),
            texel: t as f32,
            radius,
            key,
        }
    }
}

/// The cull planes of an orthographic map: `x ≥ b[0]`, `x ≤ b[1]`, `y ≥
/// b[2]`, `y ≤ b[3]` (NDC; the whole square is `[-1, 1, -1, 1]`), the far
/// end (z ≥ 0), and a pass-all near plane.
fn planes_of(m: Mat4, b: [f32; 4]) -> Frustum {
    let (r0, r1, r2, r3) = (m.row(0), m.row(1), m.row(2), m.row(3));
    let n = |p: Vec4| p / p.xyz().length();
    Frustum::from_planes([
        n(r0 - r3 * b[0]),
        n(r3 * b[1] - r0),
        n(r1 - r3 * b[2]),
        n(r3 * b[3] - r1),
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
    /// The quantised sun's basis and the camera block the matrices are
    /// relative to ([`Cascade::of_key`]).
    pub basis: LightBasis,
    pub cam_block: IVec3,
}

/// Cascades from this index on may be staggered (play): while they change
/// every frame (the camera moving), each re-renders every other frame,
/// alternating, and the off frame reads the map it rendered the frame
/// before through that map's own matrix ([`Cascade::of_key`]). That is one
/// depth pass fewer per frame (frame-thread time) and about a third less
/// shadow GPU time while flying; edits and streaming reach those far
/// cascades a frame late.
pub const STAGGER_FROM: usize = 2;
/// A staggered cascade's previous map stands in only while its square
/// moved at most this share of its half-size: the receivers that matter lie
/// well inside (the view slice touches the sphere only beyond the fade
/// start), so none of them leaves the old map's coverage.
pub const STAGGER_SHIFT: f64 = 0.05;

/// Whether cascade `i` (of `count`) sits out frame `n` when it could:
/// cascades 2 and 3 alternate (Low's two cascades never stagger).
pub fn stagger_turn(i: usize, count: usize, n: u64) -> bool {
    count > STAGGER_FROM + 1 && i >= STAGGER_FROM && (i as u64 + n).is_multiple_of(2)
}

/// Whether the map rendered with key `old` can be read in place of one
/// rendered with `new` for a frame: the same sun step, resolution and size,
/// with the square moved at most [`STAGGER_SHIFT`] of its half-size.
pub fn can_stand_in(old: &CascadeKey, new: &CascadeKey) -> bool {
    if (old.sun, old.res, old.radius) != (new.sun, new.res, new.radius) {
        return false;
    }
    let shift = (old.cx - new.cx).abs().max((old.cy - new.cy).abs()) as f64;
    // In texels: half-size = res / 2 texels.
    shift <= STAGGER_SHIFT * new.res as f64 * 0.5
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
                config.distance as f64,
            )
        })
        .collect();
    ShadowFrame {
        config,
        cascades,
        sun,
        k,
        basis,
        cam_block: view.cam_block,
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
        let d = cfg.distance;
        for c in &f.cascades {
            for _ in 0..2000 {
                let p = Vec3::new(next() - 0.5, next() * 0.5, next() - 0.5) * 600.0;
                let ndc = c.view_proj * p.extend(1.0);
                let inside = ndc.x.abs() <= 1.0 && ndc.y.abs() <= 1.0 && ndc.z >= 0.0;
                let margin = ndc.x.abs().max(ndc.y.abs()) - 1.0;
                if margin.abs() < 1e-3 || ndc.z.abs() < 1e-3 {
                    continue;
                }
                let culled_in = c.frustum.intersects_aabb(p, p);
                // Never wider than the map.
                assert!(!culled_in || inside, "{p}: {ndc}");
                // Every receiver within the shadow distance (any height in
                // the world) that the map covers is kept.
                let world_y = p.y + v.cam_block.y as f32;
                let receiver = Vec2::new(p.x, p.z).length() <= d && (0.0..256.0).contains(&world_y);
                if inside && receiver {
                    assert!(culled_in, "receiver {p} culled: {ndc}");
                }
            }
        }
    }

    #[test]
    fn footprint_narrows_last_cascade() {
        let cfg = ShadowConfig::for_quality(ShadowQuality::High, 336.0).unwrap();
        for (theta, eye) in [
            (0.0, DVec3::new(5.5, 70.0, 5.5)),
            (0.4, DVec3::new(1_000_000.5, 90.0, -1_000_000.5)),
            (1.3, DVec3::new(-77.0, 120.0, 31.0)),
        ] {
            let v = view(eye, 0.3, -0.2);
            let f = shadow_frame(cfg, theta, &v);
            // The near cascades lie inside the footprint: their keys never
            // carry footprint bounds at noon.
            if theta == 0.0 {
                assert!(f.cascades[..3].iter().all(|c| c.key.cull == [None; 4]));
            }
            let last = f.cascades.last().unwrap();
            assert!(last.key.cull.iter().any(Option::is_some), "{theta}");
            // Receivers on the ground ring at D stay inside the planes.
            for i in 0..64 {
                let a = i as f64 / 64.0 * std::f64::consts::TAU;
                for y in [0.5, 64.0, 255.0] {
                    let w = DVec3::new(eye.x + 336.0 * a.cos(), y, eye.z + 336.0 * a.sin());
                    let p = (w - v.cam_block.as_dvec3()).as_vec3();
                    let ndc = last.view_proj * p.extend(1.0);
                    if ndc.x.abs() <= 1.0 && ndc.y.abs() <= 1.0 && ndc.z >= 0.0 {
                        assert!(last.frustum.intersects_aabb(p, p), "{theta} {w}");
                    }
                }
            }
        }
        // Moving less than a footprint step keeps the key (cache hits).
        let a = shadow_frame(cfg, 0.0, &view(DVec3::new(0.25, 70.0, 0.25), 0.3, -0.2));
        let b = shadow_frame(cfg, 0.0, &view(DVec3::new(0.3, 70.0, 0.3), 0.3, -0.2));
        assert_eq!(a.cascades[3].key, b.cascades[3].key);
    }

    #[test]
    fn of_key_rebuilds_the_fit() {
        let cfg = ShadowConfig::for_quality(ShadowQuality::High, 336.0).unwrap();
        let v = view(DVec3::new(1_000_000.3, 90.0, -1_000_000.6), 0.4, -0.2);
        let f = shadow_frame(cfg, 0.7, &v);
        for c in &f.cascades {
            let r = Cascade::of_key(c.key, &f.basis, f.cam_block);
            assert_eq!(r.view_proj, c.view_proj);
            assert_eq!(r.texel, c.texel);
            assert_eq!(r.key, c.key);
        }
        // An old key read from a moved camera block maps the same world
        // points to the same texels (the map stays valid).
        let old = f.cascades[3];
        let moved = view(v.eye + DVec3::new(7.4, 0.0, -3.1), 0.45, -0.2);
        let r = Cascade::of_key(old.key, &f.basis, moved.cam_block);
        let p = v.eye + DVec3::new(30.25, -12.0, 41.5);
        let (a, b) = (
            texel_of(&old, v.cam_block, p),
            texel_of(&r, moved.cam_block, p),
        );
        assert!(
            (a.0 - b.0).abs() < 1e-2 && (a.1 - b.1).abs() < 1e-2,
            "{a:?} vs {b:?}"
        );
    }

    #[test]
    fn stagger_alternates_and_bounds_the_shift() {
        // Cascades 2 and 3 take turns; 0 and 1 never sit out.
        for n in 0..6u64 {
            assert!(!stagger_turn(0, 4, n) && !stagger_turn(1, 4, n));
            assert_ne!(stagger_turn(2, 4, n), stagger_turn(3, 4, n));
            assert!(!stagger_turn(1, 2, n), "Low never staggers");
        }
        let cfg = ShadowConfig::for_quality(ShadowQuality::High, 336.0).unwrap();
        let at = |eye: DVec3, yaw: f64| shadow_frame(cfg, 0.3, &view(eye, yaw, -0.2));
        let a = at(DVec3::new(0.5, 80.0, 0.5), 0.3);
        // 600 b/s at 60 Hz: 10 blocks a frame.
        let b = at(DVec3::new(7.6, 80.0, 7.6), 0.3);
        assert!(can_stand_in(&a.cascades[3].key, &b.cascades[3].key));
        // A fast turn moves the far cascade's square too far.
        let c = at(DVec3::new(0.5, 80.0, 0.5), 0.3 + 15f64.to_radians());
        assert!(!can_stand_in(&a.cascades[3].key, &c.cascades[3].key));
        // Another sun step: never.
        let d = shadow_frame(
            cfg,
            0.3 + SUN_STEP_DEG.to_radians(),
            &view(DVec3::new(0.5, 80.0, 0.5), 0.3, -0.2),
        );
        assert!(!can_stand_in(&a.cascades[3].key, &d.cascades[3].key));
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
