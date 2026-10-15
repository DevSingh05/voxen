//! Screen-space UI: a list of textured quads built on the CPU each frame and
//! drawn by `ui_pass.rs` in one pass after the world. Pure (no GPU), so the
//! layout is unit tested. See `docs/design/phase4-player.md` §7.
//!
//! Coordinates are physical pixels with the origin at the top left, y down.
//! Layout code works in *virtual* pixels multiplied by an integer UI scale,
//! so every glyph and icon pixel lands on whole screen pixels (crisp).
//! Colours are sRGB bytes: the UI pass renders through a non-sRGB (gamma)
//! view, so they blend like any 2D toolkit (and the crosshair inverts).

pub mod font;
pub mod hud;
pub mod menu;

use crate::block::{Block, Face};

/// One UI quad; must match `struct UiQuad` in ui.wgsl (a test parses the
/// WGSL fields). 48 bytes, the storage-buffer stride.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct UiQuad {
    /// Physical px, top-left origin, y down.
    pub origin: [f32; 2],
    /// corner(u, v) = origin + u · axis_u + v · axis_v, u, v ∈ {0, 1}.
    pub axis_u: [f32; 2],
    pub axis_v: [f32; 2],
    /// Source texels: font atlas pixels, or 0..16 block texels.
    pub uv_min: [f32; 2],
    pub uv_size: [f32; 2],
    /// sRGB RGBA8, red in the low byte (`unpack4x8unorm`).
    pub color: u32,
    /// Bits 0-1: [`MODE_SOLID`], [`MODE_GLYPH`] or [`MODE_BLOCK`];
    /// bits 8-15: the block texture layer.
    pub mode: u32,
}

pub const MODE_SOLID: u32 = 0;
pub const MODE_GLYPH: u32 = 1;
pub const MODE_BLOCK: u32 = 2;

/// An sRGB colour with alpha.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rgba(pub u8, pub u8, pub u8, pub u8);

impl Rgba {
    pub const WHITE: Rgba = Rgba(255, 255, 255, 255);

    pub fn pack(self) -> u32 {
        u32::from_le_bytes([self.0, self.1, self.2, self.3])
    }

    pub fn with_alpha(self, a: u8) -> Rgba {
        Rgba(self.0, self.1, self.2, a)
    }

    /// The colour darkened to `f` (shadows).
    pub fn scaled(self, f: f32) -> Rgba {
        let c = |v: u8| (v as f32 * f).round() as u8;
        Rgba(c(self.0), c(self.1), c(self.2), self.3)
    }
}

/// The integer UI scale for a physical window size: the largest `s` that
/// keeps a 320 × 240 virtual screen, at least 1.
pub fn ui_scale(width: u32, height: u32) -> u32 {
    (width / 320).min(height / 240).max(1)
}

/// The UI scale to use: `forced` (`--ui-scale`) capped at [`ui_scale`], so
/// the virtual screen never drops below 320 × 240 (a larger forced scale
/// pushed the F3 text off-screen and over the hotbar); else [`ui_scale`].
pub fn effective_ui_scale(forced: Option<u32>, width: u32, height: u32) -> u32 {
    let fit = ui_scale(width, height);
    forced.map_or(fit, |s| s.clamp(1, fit))
}

/// A run of consecutive quads drawn with one pipeline: quads up to (not
/// including) `end`, starting where the previous run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiRun {
    pub end: u32,
    /// Inverting (`1 − dst`) rather than alpha-blended.
    pub invert: bool,
}

/// Builds one frame's quads in submission order, as runs per pipeline, so
/// whatever is drawn later (a future menu over the crosshair) lands on top
/// whichever pipeline drew what is under it.
#[derive(Default)]
pub struct UiBatch {
    quads: Vec<UiQuad>,
    runs: Vec<UiRun>,
    /// UI scale: physical pixels per virtual pixel.
    pub scale: u32,
    /// Physical size of the target.
    pub width: u32,
    pub height: u32,
}

impl UiBatch {
    /// Starts a frame, keeping the allocations.
    pub fn begin(&mut self, width: u32, height: u32, scale: u32) {
        self.quads.clear();
        self.runs.clear();
        self.width = width;
        self.height = height;
        self.scale = scale.max(1);
    }

    /// Virtual size of the screen.
    pub fn virtual_size(&self) -> (i32, i32) {
        (
            (self.width / self.scale) as i32,
            (self.height / self.scale) as i32,
        )
    }

    /// Appends a quad, extending the last run or starting a new one.
    fn push(&mut self, q: UiQuad, invert: bool) {
        self.quads.push(q);
        let end = self.quads.len() as u32;
        match self.runs.last_mut() {
            Some(r) if r.invert == invert => r.end = end,
            _ => self.runs.push(UiRun { end, invert }),
        }
    }

    fn quad(x: f32, y: f32, w: f32, h: f32, color: Rgba) -> UiQuad {
        UiQuad {
            origin: [x, y],
            axis_u: [w, 0.0],
            axis_v: [0.0, h],
            uv_min: [0.0; 2],
            uv_size: [0.0; 2],
            color: color.pack(),
            mode: MODE_SOLID,
        }
    }

    /// A solid rectangle in physical pixels.
    pub fn rect_px(&mut self, x: i32, y: i32, w: i32, h: i32, color: Rgba) {
        if w > 0 && h > 0 {
            let q = Self::quad(x as f32, y as f32, w as f32, h as f32, color);
            self.push(q, false);
        }
    }

    /// A rectangle that inverts what is behind it (`1 − dst`), in physical
    /// pixels. Overlapping inverting rects cancel, so callers keep them
    /// disjoint.
    pub fn invert_rect_px(&mut self, x: i32, y: i32, w: i32, h: i32) {
        if w > 0 && h > 0 {
            let q = Self::quad(x as f32, y as f32, w as f32, h as f32, Rgba::WHITE);
            self.push(q, true);
        }
    }

    /// A solid rectangle in virtual pixels.
    pub fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: Rgba) {
        let s = self.scale as i32;
        self.rect_px(x * s, y * s, w * s, h * s, color);
    }

    /// Text at virtual (x, y) (top of the glyph cell); returns its width in
    /// virtual pixels. `shadow` draws it first at (+1, +1) in a quarter of
    /// the colour, as Minecraft does.
    pub fn text(&mut self, x: i32, y: i32, s: &str, color: Rgba, shadow: bool) -> i32 {
        if shadow {
            self.text_once(x + 1, y + 1, s, color.scaled(0.25));
        }
        self.text_once(x, y, s, color)
    }

    fn text_once(&mut self, x: i32, y: i32, s: &str, color: Rgba) -> i32 {
        let sc = self.scale as f32;
        let mut pen = x;
        for c in s.chars() {
            let i = font::glyph_index(c);
            let w = font::glyph_width(c);
            if i != 0 {
                let (ax, ay) = font::atlas_cell(i);
                self.push(
                    UiQuad {
                        origin: [pen as f32 * sc, y as f32 * sc],
                        axis_u: [w as f32 * sc, 0.0],
                        axis_v: [0.0, font::GLYPH_H as f32 * sc],
                        uv_min: [ax as f32, ay as f32],
                        uv_size: [w as f32, font::GLYPH_H as f32],
                        color: color.pack(),
                        mode: MODE_GLYPH,
                    },
                    false,
                );
            }
            pen += w as i32 + 1;
        }
        (pen - x - 1).max(0)
    }

    /// An isometric mini-cube of `block`, 16 virtual pixels square, at
    /// virtual (x, y): top, left (+Z face) and right (+X face) as three
    /// parallelograms sampling the block texture array, shaded 1.0/0.8/0.6.
    pub fn icon(&mut self, x: i32, y: i32, block: Block) {
        /// One face of the icon: texture face, shade, then origin and the
        /// two axes in 16-px icon space.
        type IconFace = (Face, u8, [f32; 2], [f32; 2], [f32; 2]);
        const FACES: [IconFace; 3] = [
            (Face::PosY, 255, [0.0, 4.0], [8.0, -4.0], [8.0, 4.0]),
            (Face::PosZ, 204, [0.0, 4.0], [8.0, 4.0], [0.0, 8.0]),
            (Face::PosX, 153, [8.0, 8.0], [8.0, -4.0], [0.0, 8.0]),
        ];
        let s = self.scale as f32;
        let (ox, oy) = (x as f32 * s, y as f32 * s);
        for (face, shade, o, u, v) in FACES {
            let Some(tex) = block.texture(face) else {
                continue;
            };
            self.push(
                UiQuad {
                    origin: [ox + o[0] * s, oy + o[1] * s],
                    axis_u: [u[0] * s, u[1] * s],
                    axis_v: [v[0] * s, v[1] * s],
                    uv_min: [0.0, 0.0],
                    uv_size: [16.0, 16.0],
                    color: Rgba(shade, shade, shade, 255).pack(),
                    mode: MODE_BLOCK | ((tex as u32) << 8),
                },
                false,
            );
        }
    }

    /// All quads in submission order and their pipeline runs.
    pub fn finish(&self) -> (&[UiQuad], &[UiRun]) {
        (&self.quads, &self.runs)
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.quads.len()
    }

    /// Quads of one pipeline, in order, for tests.
    #[cfg(test)]
    fn of_kind(&self, invert: bool) -> Vec<UiQuad> {
        let mut start = 0;
        let mut out = Vec::new();
        for r in &self.runs {
            if r.invert == invert {
                out.extend_from_slice(&self.quads[start as usize..r.end as usize]);
            }
            start = r.end;
        }
        out
    }

    /// Inverting quads, for tests.
    #[cfg(test)]
    pub fn inverted(&self) -> Vec<UiQuad> {
        self.of_kind(true)
    }

    #[cfg(test)]
    pub fn alpha_quads(&self) -> Vec<UiQuad> {
        self.of_kind(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_table() {
        assert_eq!(ui_scale(640, 480), 2);
        assert_eq!(ui_scale(1280, 720), 3);
        assert_eq!(ui_scale(1920, 1080), 4);
        assert_eq!(ui_scale(2880, 1800), 7);
        assert_eq!(ui_scale(100, 100), 1);
    }

    #[test]
    fn runs_keep_submission_order() {
        let mut b = UiBatch::default();
        b.begin(100, 100, 1);
        b.rect_px(0, 0, 4, 4, Rgba::WHITE);
        b.rect_px(0, 0, 4, 4, Rgba::WHITE);
        b.invert_rect_px(1, 1, 2, 2);
        b.rect_px(0, 0, 8, 8, Rgba::WHITE); // a later panel goes on top
        let (quads, runs) = b.finish();
        assert_eq!(quads.len(), 4);
        assert_eq!(
            runs,
            [
                UiRun {
                    end: 2,
                    invert: false
                },
                UiRun {
                    end: 3,
                    invert: true
                },
                UiRun {
                    end: 4,
                    invert: false
                },
            ]
        );
        b.begin(100, 100, 1);
        assert!(b.finish().1.is_empty());
    }

    #[test]
    fn forced_scale_is_capped_to_fit() {
        assert_eq!(effective_ui_scale(None, 1280, 720), 3);
        assert_eq!(effective_ui_scale(Some(2), 1280, 720), 2);
        assert_eq!(effective_ui_scale(Some(5), 1280, 720), 3);
        assert_eq!(effective_ui_scale(Some(7), 2880, 1800), 7);
        assert_eq!(effective_ui_scale(Some(16), 100, 100), 1);
    }

    /// `UiQuad` is 48 bytes and lists the same fields as the WGSL struct.
    #[test]
    fn quad_matches_wgsl() {
        assert_eq!(size_of::<UiQuad>(), 48);
        let src = include_str!("../ui.wgsl");
        let start = src.find("struct UiQuad {").unwrap();
        let body = &src[start..start + src[start..].find("};").unwrap()];
        let fields: Vec<&str> = body
            .lines()
            .skip(1)
            .map(str::trim)
            .filter(|l| !l.starts_with("//") && l.contains(':'))
            .map(|l| l.split(':').next().unwrap().trim())
            .collect();
        assert_eq!(
            fields,
            [
                "origin", "axis_u", "axis_v", "uv_min", "uv_size", "color", "mode"
            ]
        );
    }

    #[test]
    fn text_is_pixel_aligned_and_measured() {
        let mut b = UiBatch::default();
        b.begin(1280, 720, 3);
        let w = b.text(10, 20, "Hi !", Rgba::WHITE, false);
        assert_eq!(w as u32, font::text_width("Hi !"));
        // Space emits no quad.
        assert_eq!(b.len(), 3);
        for q in b.alpha_quads() {
            for v in q.origin.iter().chain(&q.axis_u).chain(&q.axis_v) {
                assert_eq!(v.fract(), 0.0, "integer pixels");
            }
            assert_eq!(q.axis_v[1], 24.0);
        }
        assert_eq!(b.alpha_quads()[0].origin, [30.0, 60.0]);
        b.text(0, 0, "x", Rgba::WHITE, true);
        assert_eq!(b.len(), 5, "shadow adds a copy");
        let (all, runs) = b.finish();
        assert_eq!(all.len(), 5);
        assert_eq!(
            runs,
            [UiRun {
                end: 5,
                invert: false
            }]
        );
    }

    #[test]
    fn colours_pack_red_low() {
        assert_eq!(Rgba(1, 2, 3, 4).pack(), 0x0403_0201);
        assert_eq!(Rgba(200, 100, 40, 255).scaled(0.25), Rgba(50, 25, 10, 255));
    }

    #[test]
    fn icons_use_the_face_textures() {
        let mut b = UiBatch::default();
        b.begin(640, 480, 2);
        b.icon(5, 5, Block::Grass);
        let q = b.alpha_quads();
        assert_eq!(q.len(), 3);
        let layer = |m: u32| m >> 8;
        assert_eq!(layer(q[0].mode), crate::texture::Tex::GrassTop as u32);
        assert_eq!(layer(q[1].mode), crate::texture::Tex::GrassSide as u32);
        assert_eq!(q[0].mode & 3, MODE_BLOCK);
        // The top face's diamond spans the icon's full 16 px width.
        assert_eq!(q[0].origin, [10.0, 18.0]);
        assert_eq!(q[0].axis_u[0] + q[0].axis_v[0], 32.0);
    }
}
