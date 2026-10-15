//! HUD layout: crosshair, hotbar with block icons, held-item name, the F3
//! debug overlay with its frame-time graph, and the underwater tint. Pure:
//! it only appends quads to a [`UiBatch`]. Layout is in virtual pixels
//! (see `docs/design/phase4-player.md` §7.5-7.8).

use std::fmt::Write as _;

use glam::DVec3;

use super::{Rgba, UiBatch, font};
use crate::frame_log::FrameRing;
use crate::sim::raycast::Hit;
use crate::sim::{HELD_NAME_TICKS, Hotbar};

/// Hotbar size in virtual pixels; slots are 20 apart.
pub const HOTBAR_W: i32 = 182;
pub const HOTBAR_H: i32 = 22;
const PANEL: Rgba = Rgba(80, 80, 80, 144);
const F3_TEXT: Rgba = Rgba(224, 224, 224, 255);
const UNDERWATER_TINT: Rgba = Rgba(18, 51, 107, 38);
/// Frame graph: 2 virtual px per ms, clipped at this height.
const GRAPH_MAX_H: i32 = 70;

/// Everything the F3 overlay shows.
#[derive(Clone, Debug, Default)]
pub struct DebugInfo {
    pub version: &'static str,
    pub tps: u32,
    pub fps: f64,
    pub avg_ms: f64,
    pub max_ms: f64,
    /// Display refresh period (graph colours and guide lines).
    pub period_ms: f64,
    pub feet: DVec3,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub biome: &'static str,
    pub mode: &'static str,
    pub sprinting: bool,
    pub sneaking: bool,
    pub on_ground: bool,
    pub in_water: bool,
    pub frozen: bool,
    pub target: Option<Hit>,
    pub radius: u32,
    pub drawn: u32,
    pub loaded_chunks: usize,
    pub columns: usize,
    pub saved_columns: usize,
    pub in_flight: usize,
    pub pending: usize,
    pub rejected: u64,
    pub edits: u64,
    pub last_remesh_ms: f64,
    pub last_remesh_chunks: u32,
    pub last_relight_ms: f64,
    pub last_light_chunks: u32,
    /// Time of day (total day ticks) and whether it's paused.
    pub day_ticks: f64,
    pub day_paused: bool,
    /// Effective (sky, block) light at the feet block and in the cell a
    /// placed block would fill; `None` when unlit.
    pub light_feet: Option<(u8, u8)>,
    pub light_target: Option<(u8, u8)>,
    pub gfx: crate::settings::GraphicsSettings,
    pub lit_columns: usize,
    pub light_jobs: usize,
    pub gpu: String,
    pub backend: String,
    pub present: &'static str,
    pub latency: u32,
    pub display: (u32, u32),
    pub hz: f64,
    pub ui_scale: u32,
    /// Phase 6a: visible faces and quads of the chunks in view (merge
    /// ratio), LOD levels, resident tiles per level and their quads, the
    /// fog end, and the draw path with its draw or meshlet count.
    pub view_faces: u64,
    pub view_quads: u64,
    pub lod_levels: u8,
    pub lod_tiles: [u32; 4],
    pub lod_quads: u64,
    pub fog_end: f32,
    pub draw_path: &'static str,
    pub draws: u32,
    pub meshlets: u32,
    /// Phase 6b: shadow cascades in use and re-rendered this frame (the
    /// rest cached), bloom mip levels (0 = off).
    pub shadow_cascades: u8,
    pub shadow_rendered: u8,
    pub bloom_levels: u8,
}

/// `1234567` → "1.2M", `61234` → "61k".
fn short(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 10_000 {
        format!("{}k", n / 1000)
    } else {
        n.to_string()
    }
}

/// What the HUD shows this frame.
pub struct HudInput<'a> {
    pub hotbar: &'a Hotbar,
    /// Alpha of the held-item name (0 = hidden).
    pub held_name_alpha: u8,
    /// F1 hides everything but F3.
    pub show_hud: bool,
    pub underwater: bool,
    /// Whether inverting quads work (a gamma view exists).
    pub can_invert: bool,
    /// A menu is open: no crosshair, hotbar or held-item name (the menu
    /// draws on top; F3 stays).
    pub menu_open: bool,
    pub debug: Option<(&'a DebugInfo, &'a FrameRing)>,
}

/// Minecraft's facing names: +X east, +Z south, −X west, −Z north.
pub fn facing(yaw_deg: f32) -> (&'static str, &'static str) {
    const F: [(&str, &str); 4] = [
        ("east", "+X"),
        ("south", "+Z"),
        ("west", "-X"),
        ("north", "-Z"),
    ];
    F[((yaw_deg / 90.0).round() as i32).rem_euclid(4) as usize]
}

/// Alpha of the held-item name `age` ticks after a slot change: full for
/// 30 ticks, then fading out over the last 10.
pub fn held_name_alpha(age: u64) -> u8 {
    if age >= HELD_NAME_TICKS {
        0
    } else if age + 10 > HELD_NAME_TICKS {
        ((HELD_NAME_TICKS - age) * 255 / 10) as u8
    } else {
        255
    }
}

/// The three crosshair rects (physical px) for a target and UI scale: a
/// 9-px bar and two 4-px arms, non-overlapping (inverting quads that
/// overlap would cancel).
pub fn crosshair_rects(width: u32, height: u32, s: u32) -> [(i32, i32, i32, i32); 3] {
    let (cx, cy, s) = ((width / 2) as i32, (height / 2) as i32, s as i32);
    [
        (cx - 4 * s, cy, 9 * s, s),
        (cx, cy - 4 * s, s, 4 * s),
        (cx, cy + s, s, 4 * s),
    ]
}

/// Darkening under the inverting crosshair: the plus grown by
/// `max(1, s / 2)` px as three disjoint rects (an overlap would darken
/// twice). Pure inversion maps mid-grey to mid-grey, so on stone and cave
/// walls (sRGB ≈ 128) the plus vanished; drawn first at alpha
/// [`CROSSHAIR_SHADE`], the outline stays dark and the inverted plus
/// inside it bright on every background.
pub fn crosshair_outline_rects(width: u32, height: u32, s: u32) -> [(i32, i32, i32, i32); 3] {
    let (cx, cy, s) = ((width / 2) as i32, (height / 2) as i32, s as i32);
    let o = (s / 2).max(1);
    [
        (cx - 4 * s - o, cy - o, 9 * s + 2 * o, s + 2 * o),
        (cx - o, cy - 4 * s - o, s + 2 * o, 4 * s),
        (cx - o, cy + s + o, s + 2 * o, 4 * s),
    ]
}

/// Black alpha of [`crosshair_outline_rects`]. With background `v`, the
/// outline is `v·k` and the inverted plus `255 − v·k` (`k = 1 − a`); at
/// 160, `k ≈ 0.37`, so the plus is always at least 65 brighter.
pub const CROSSHAIR_SHADE: u8 = 160;

/// Reused text buffers, so building the F3 batch allocates nothing per
/// frame after warm-up.
#[derive(Default)]
pub struct Hud {
    left: Vec<String>,
    right: Vec<String>,
    /// Panel widths of `left` / `right` (column collision check).
    left_w: Vec<i32>,
    right_w: Vec<i32>,
}

impl Hud {
    pub fn build(&mut self, b: &mut UiBatch, h: &HudInput) {
        let (w, hgt) = b.virtual_size();
        if h.underwater {
            b.rect_px(0, 0, b.width as i32, b.height as i32, UNDERWATER_TINT);
        }
        if h.show_hud && !h.menu_open {
            self.crosshair(b, h.can_invert);
            hotbar(b, h.hotbar, h.held_name_alpha, w, hgt);
        }
        if let Some((info, ring)) = h.debug {
            self.debug(b, info, w);
            graph(b, ring, info.period_ms, w, hgt);
        }
    }

    fn crosshair(&self, b: &mut UiBatch, can_invert: bool) {
        let rects = crosshair_rects(b.width, b.height, b.scale);
        if can_invert {
            // Alpha quads draw before inverting ones, so the shade is under.
            for (x, y, w, h) in crosshair_outline_rects(b.width, b.height, b.scale) {
                b.rect_px(x, y, w, h, Rgba(0, 0, 0, CROSSHAIR_SHADE));
            }
            for (x, y, w, h) in rects {
                b.invert_rect_px(x, y, w, h);
            }
        } else {
            // No gamma view: white with a 1-px dark outline instead.
            for (x, y, w, h) in rects {
                b.rect_px(x - 1, y - 1, w + 2, h + 2, Rgba(0, 0, 0, 160));
            }
            for (x, y, w, h) in rects {
                b.rect_px(x, y, w, h, Rgba::WHITE);
            }
        }
    }

    fn debug(&mut self, b: &mut UiBatch, d: &DebugInfo, w: i32) {
        let lines = &mut self.left;
        let mut n = 0;
        let mut line = |args: std::fmt::Arguments| {
            if lines.len() <= n {
                lines.push(String::new());
            }
            lines[n].clear();
            let _ = lines[n].write_fmt(args);
            n += 1;
        };
        line(format_args!("voxen {}  {} TPS", d.version, d.tps));
        line(format_args!(
            "{:.0} fps  {:.2} ms avg  {:.2} ms max (1 s)",
            d.fps, d.avg_ms, d.max_ms
        ));
        let p = d.feet;
        line(format_args!("XYZ: {:.3} / {:.3} / {:.3}", p.x, p.y, p.z));
        let bp = p.floor();
        let f = p - bp;
        let (bx, by, bz) = (bp.x as i64, bp.y as i64, bp.z as i64);
        line(format_args!(
            "Block: {bx} {by} {bz}  [{:.2} {:.2} {:.2}]",
            f.x, f.y, f.z
        ));
        line(format_args!(
            "Chunk: {} {} {}  local {} {} {}",
            bx >> 5,
            by >> 5,
            bz >> 5,
            bx & 31,
            by & 31,
            bz & 31
        ));
        let (name, axis) = facing(d.yaw_deg);
        line(format_args!(
            "Facing: {name} ({axis})  yaw {:.1} pitch {:.1}",
            d.yaw_deg, d.pitch_deg
        ));
        line(format_args!("Biome: {}", d.biome));
        line(format_args!(
            "Mode: {}{}{}{}{}{}",
            d.mode,
            if d.sprinting { " sprint" } else { "" },
            if d.sneaking { " sneak" } else { "" },
            if d.on_ground { " ground" } else { "" },
            if d.in_water { " water" } else { "" },
            if d.frozen { " LOADING TERRAIN" } else { "" }
        ));
        match d.target {
            Some(t) => {
                let face = t.face.map_or("inside", |f| match f {
                    crate::block::Face::PosX => "+X",
                    crate::block::Face::NegX => "-X",
                    crate::block::Face::PosY => "+Y",
                    crate::block::Face::NegY => "-Y",
                    crate::block::Face::PosZ => "+Z",
                    crate::block::Face::NegZ => "-Z",
                });
                line(format_args!(
                    "Target: {} {} {} {} face {face} {:.2} m",
                    t.pos.x,
                    t.pos.y,
                    t.pos.z,
                    t.block.name(),
                    t.t
                ))
            }
            None => line(format_args!("Target: none")),
        }
        line(format_args!(
            "Render distance: {} chunks ({} blocks)",
            d.radius,
            d.radius * 32
        ));
        line(format_args!(
            "Chunks: {} drawn / {} loaded, {} columns, {} saved",
            d.drawn, d.loaded_chunks, d.columns, d.saved_columns
        ));
        if d.rejected > 0 {
            line(format_args!(
                "Jobs: {} running, {} pending, {} refused",
                d.in_flight, d.pending, d.rejected
            ));
        } else {
            line(format_args!(
                "Jobs: {} running, {} pending",
                d.in_flight, d.pending
            ));
        }
        line(format_args!(
            "Edits: {}  last remesh {:.2} ms ({} chunks)",
            d.edits, d.last_remesh_ms, d.last_remesh_chunks
        ));
        use crate::sim::time::{DAY_TICKS, format_time};
        line(format_args!(
            "Time: {} ({:.0}) day {}{}",
            format_time(d.day_ticks),
            d.day_ticks.rem_euclid(DAY_TICKS),
            (d.day_ticks / DAY_TICKS).floor() as u64,
            if d.day_paused { " [paused]" } else { "" }
        ));
        let l = |v: Option<(u8, u8)>| match v {
            Some((s, b)) => format!("S{s} B{b}"),
            None => "--".to_string(),
        };
        line(format_args!(
            "Light: feet {}  target {}  relight {:.2} ms ({})",
            l(d.light_feet),
            l(d.light_target),
            d.last_relight_ms,
            d.last_light_chunks
        ));
        let g = d.gfx;
        line(format_args!(
            "Gfx: AO {}, {} leaves, bright {:.2}, amb {:.2}",
            if g.ao { "on" } else { "off" },
            if g.fancy_leaves { "fancy" } else { "fast" },
            g.brightness,
            g.ambient
        ));
        for (i, s) in self.left[..n].iter().enumerate() {
            panel_line(b, 2, 2 + font::LINE_H as i32 * i as i32, s, false);
        }

        let r = &mut self.right;
        r.resize(8, String::new());
        for s in r.iter_mut() {
            s.clear();
        }
        let _ = write!(r[0], "GPU: {}", d.gpu);
        let _ = write!(
            r[1],
            "Backend: {} {} latency {}",
            d.backend, d.present, d.latency
        );
        let _ = write!(
            r[2],
            "Display: {}x{} @ {:.0} Hz  UI scale {}",
            d.display.0, d.display.1, d.hz, d.ui_scale
        );
        let _ = write!(
            r[3],
            "Streaming: lit {} / loaded {}, light jobs {}",
            d.lit_columns, d.columns, d.light_jobs
        );
        let ratio = d.view_faces as f64 / d.view_quads.max(1) as f64;
        let _ = write!(
            r[4],
            "Mesh: {ratio:.2}x merged ({} quads in view)",
            short(d.view_quads)
        );
        if d.lod_levels == 0 {
            let _ = write!(r[5], "LOD: off, fog {:.0}", d.fog_end);
        } else {
            // Short enough to clear the frame graph at 4:3 and 16:9.
            let _ = write!(
                r[5],
                "LOD: {} lv, {} tiles, {} quads, fog {:.0}",
                d.lod_levels,
                d.lod_tiles.iter().sum::<u32>(),
                short(d.lod_quads),
                d.fog_end
            );
        }
        if d.draw_path == "gpu" {
            let _ = write!(
                r[6],
                "Draw: gpu, 1 opaque draw, {} meshlets",
                short(d.meshlets as u64)
            );
        } else {
            let _ = write!(r[6], "Draw: {}, {} draws", d.draw_path, d.draws);
        }
        let g = d.gfx;
        let shadows = if d.shadow_cascades == 0 {
            format!("{} (no sun)", g.shadows.name())
        } else {
            format!(
                "{} {}/{} drawn",
                g.shadows.name(),
                d.shadow_rendered,
                d.shadow_cascades
            )
        };
        let bloom = if d.bloom_levels == 0 {
            "off".to_string()
        } else {
            format!("{} mips {:.0}%", d.bloom_levels, g.bloom_strength * 100.0)
        };
        let _ = write!(r[7], "Shadow: {shadows}  Bloom: {bloom}");
        self.left_w.clear();
        self.left_w
            .extend(self.left[..n].iter().map(|s| panel_width(s)));
        self.right_w.clear();
        self.right_w
            .extend(self.right.iter().map(|s| panel_width(s)));
        let row0 = right_column_row(&self.left_w, &self.right_w, w);
        for (i, s) in self.right.iter().enumerate() {
            let y = 2 + font::LINE_H as i32 * (row0 + i) as i32;
            panel_line(b, w - 2, y, s, true);
        }
    }
}

/// Virtual width of an F3 line's panel.
fn panel_width(s: &str) -> i32 {
    font::text_width(s) as i32 + 2
}

/// The first F3 row at which the right column (panel widths `right`) can
/// start without touching the left column's panels (`left`, one per row)
/// on a `w`-wide virtual screen. 0 on wide screens; on 4:3 and narrower
/// the long left lines would run into it, so it moves down, at worst below
/// the whole left column.
pub fn right_column_row(left: &[i32], right: &[i32], w: i32) -> usize {
    /// Virtual px kept between a left and a right panel.
    const GAP: i32 = 2;
    let fits = |row: usize| {
        right.iter().enumerate().all(|(j, &rw)| {
            left.get(row + j)
                .is_none_or(|&lw| 2 + lw + GAP <= w - 2 - rw)
        })
    };
    (0..=left.len()).find(|&r| fits(r)).unwrap_or(left.len())
}

/// One F3 line on its own translucent panel; `right` aligns its right edge
/// to `x`.
fn panel_line(b: &mut UiBatch, x: i32, y: i32, s: &str, right: bool) {
    let tw = font::text_width(s) as i32;
    let x0 = if right { x - tw - 2 } else { x };
    b.rect(x0, y, tw + 2, font::LINE_H as i32, PANEL);
    b.text(x0 + 1, y + 1, s, F3_TEXT, false);
}

fn hotbar(b: &mut UiBatch, bar: &Hotbar, name_alpha: u8, w: i32, h: i32) {
    let x0 = (w - HOTBAR_W) / 2;
    let y0 = h - HOTBAR_H - 1;
    b.rect(x0, y0, HOTBAR_W, HOTBAR_H, Rgba(26, 26, 26, 180));
    for i in 0..9 {
        b.rect(x0 + 2 + 20 * i, y0 + 2, 18, 18, Rgba(64, 64, 64, 200));
    }
    for (i, &block) in bar.slots.iter().enumerate() {
        b.icon(x0 + 3 + 20 * i as i32, y0 + 3, block);
    }
    // Selection: a 24×24 ring, 2 px white outside, 1 px dark inside it.
    let (sx, sy) = (x0 - 1 + 20 * bar.selected as i32, y0 - 1);
    ring(b, sx, sy, 24, 2, Rgba::WHITE);
    ring(b, sx + 2, sy + 2, 20, 1, Rgba(0, 0, 0, 200));
    if name_alpha > 0 {
        let name = bar.held().name();
        let tw = font::text_width(name) as i32;
        b.text(
            (w - tw) / 2,
            y0 - 12,
            name,
            Rgba::WHITE.with_alpha(name_alpha),
            true,
        );
    }
}

/// A square ring of `size` with border `t`, as 4 non-overlapping rects.
fn ring(b: &mut UiBatch, x: i32, y: i32, size: i32, t: i32, c: Rgba) {
    b.rect(x, y, size, t, c);
    b.rect(x, y + size - t, size, t, c);
    b.rect(x, y + t, t, size - 2 * t, c);
    b.rect(x + size - t, y + t, t, size - 2 * t, c);
}

/// The frame-time graph, bottom left: 1 virtual px per frame, 2 px per ms,
/// green within the refresh period, yellow within 2×, red above, with guide
/// lines at 1× and 2× the period.
fn graph(b: &mut UiBatch, ring: &FrameRing, period_ms: f64, w: i32, h: i32) {
    let n = (FrameRing::CAP as i32).min((w - HOTBAR_W) / 2 - 4).max(0);
    if n == 0 {
        return;
    }
    let base = h - 2;
    b.rect(2, base - GRAPH_MAX_H, n, GRAPH_MAX_H, Rgba(0, 0, 0, 64));
    let count = ring.latest(n as usize).count() as i32;
    for (i, ms) in ring.latest(n as usize).enumerate() {
        let bar = ((ms * 2.0).round() as i32).clamp(1, GRAPH_MAX_H);
        // Vsync jitter puts intervals a little either side of the period;
        // green is "made it" (under the `over_1_5_period` threshold), yellow
        // one missed refresh, red more.
        let c = if ms < 1.5 * period_ms {
            Rgba(64, 200, 64, 255)
        } else if ms < 2.5 * period_ms {
            Rgba(230, 200, 40, 255)
        } else {
            Rgba(220, 60, 50, 255)
        };
        b.rect(2 + n - count + i as i32, base - bar, 1, bar, c);
    }
    for k in [1.0, 2.0] {
        let y = (period_ms * k * 2.0).round() as i32;
        if y <= GRAPH_MAX_H {
            b.rect(2, base - y, n, 1, Rgba(255, 255, 255, 160));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facing_names() {
        assert_eq!(facing(0.0), ("east", "+X"));
        assert_eq!(facing(90.0), ("south", "+Z"));
        assert_eq!(facing(180.0), ("west", "-X"));
        assert_eq!(facing(270.0), ("north", "-Z"));
        assert_eq!(facing(359.0), ("east", "+X"));
        assert_eq!(facing(-90.0), ("north", "-Z"));
    }

    #[test]
    fn crosshair_rects_do_not_overlap() {
        for (w, h, s) in [(1280, 720, 3), (1921, 1081, 4), (320, 240, 1)] {
            let r = crosshair_rects(w, h, s);
            let overlap = |a: (i32, i32, i32, i32), b: (i32, i32, i32, i32)| {
                a.0 < b.0 + b.2 && b.0 < a.0 + a.2 && a.1 < b.1 + b.3 && b.1 < a.1 + a.3
            };
            for i in 0..3 {
                for j in i + 1..3 {
                    assert!(!overlap(r[i], r[j]), "{i} {j} at {w}x{h}");
                }
            }
            // The plus is centred on the middle pixel column.
            assert_eq!(r[1].0, (w / 2) as i32);
            assert_eq!(r[0].2, 9 * s as i32);
        }
    }

    #[test]
    fn crosshair_outline_covers_the_plus_once() {
        let inside = |r: (i32, i32, i32, i32), x: i32, y: i32| {
            x >= r.0 && x < r.0 + r.2 && y >= r.1 && y < r.1 + r.3
        };
        for (w, h, s) in [
            (1280, 720, 3),
            (1921, 1081, 4),
            (320, 240, 1),
            (2880, 1800, 7),
        ] {
            let plus = crosshair_rects(w, h, s);
            let shade = crosshair_outline_rects(w, h, s);
            let o = (s as i32 / 2).max(1);
            let (cx, cy) = ((w / 2) as i32, (h / 2) as i32);
            for y in cy - 6 * s as i32..cy + 6 * s as i32 {
                for x in cx - 6 * s as i32..cx + 6 * s as i32 {
                    let n = shade.iter().filter(|r| inside(**r, x, y)).count();
                    assert!(n <= 1, "shaded twice at {x},{y} ({w}x{h} s{s})");
                    // Within `o` (Chebyshev) of the plus ⇔ shaded.
                    let near = plus
                        .iter()
                        .any(|r| inside((r.0 - o, r.1 - o, r.2 + 2 * o, r.3 + 2 * o), x, y));
                    assert_eq!(n == 1, near, "at {x},{y} ({w}x{h} s{s})");
                }
            }
        }
    }

    #[test]
    fn right_column_moves_below_long_left_lines() {
        // Wide: side by side from the top.
        assert_eq!(right_column_row(&[200, 150, 100], &[190, 190], 640), 0);
        // 320 wide: the right panels start at 320 - 2 - 190 = 128, so the
        // 200 and 150 rows collide and the column starts at row 2.
        assert_eq!(right_column_row(&[200, 150, 100, 60], &[190, 190], 320), 2);
        // Nothing fits beside any left line: below them all.
        assert_eq!(right_column_row(&[300, 300], &[190], 320), 2);
        assert_eq!(right_column_row(&[], &[190], 320), 0);
    }

    #[test]
    fn held_name_fades() {
        assert_eq!(held_name_alpha(0), 255);
        assert_eq!(held_name_alpha(30), 255);
        assert_eq!(held_name_alpha(35), 127);
        assert_eq!(held_name_alpha(40), 0);
        assert_eq!(held_name_alpha(1000), 0);
    }

    #[test]
    fn hud_builds_within_the_screen() {
        let mut b = UiBatch::default();
        b.begin(1280, 720, 3);
        let mut ring = FrameRing::default();
        for i in 0..300 {
            ring.push(i as f64 / 60.0, if i % 50 == 0 { 40.0 } else { 16.7 });
        }
        let info = DebugInfo {
            period_ms: 16.67,
            ..Default::default()
        };
        let mut hud = Hud::default();
        let hotbar = Hotbar::default();
        let input = HudInput {
            hotbar: &hotbar,
            held_name_alpha: 255,
            show_hud: true,
            underwater: true,
            can_invert: true,
            menu_open: false,
            debug: Some((&info, &ring)),
        };
        hud.build(&mut b, &input);
        let first_len = b.len();
        assert_eq!(b.inverted().len(), 3);
        for q in b.alpha_quads() {
            let (x, y) = (q.origin[0], q.origin[1]);
            assert!(x >= 0.0 && y >= 0.0 && x <= 1280.0 && y <= 720.0, "{q:?}");
        }
        // Rebuilding gives the same quads (no state leaks between frames).
        let before: Vec<_> = b.alpha_quads().to_vec();
        b.begin(1280, 720, 3);
        hud.build(&mut b, &input);
        assert_eq!(b.len(), first_len);
        assert_eq!(b.alpha_quads(), &before[..]);
    }
}
