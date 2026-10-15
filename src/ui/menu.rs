//! The pause and settings screens (Phase 6b, `docs/design/phase6b-visuals.md`
//! §9.3). Pure: a state machine over [`MenuEvent`]s that edits
//! [`UserSettings`] and reports [`MenuEffect`]s, with one layout shared by
//! drawing and hit-testing. The app (and the script runner) route input
//! here while a menu is open and apply the effects.
//!
//! Layout is in virtual pixels (the HUD's 320 × 240 minimum screen),
//! centred. Keyboard: Up/Down move the focus in reading order (wrapping),
//! Left/Right step a slider, cycle or toggle (Shift: coarse slider steps),
//! Enter/Space activate, Esc goes back (Settings → Pause → resume). Mouse:
//! hovering focuses, a press activates a button or toggle, or starts a
//! slider drag (the value follows the pointer); costly sliders (render
//! distance, LOD, UI scale) apply on release (or when a key ends the drag).
//!
//! The settings passed to [`Menu::handle`] are the *applied* ones: the
//! menu edits them only for changes the caller must apply now (it reports
//! [`MenuEffect::Changed`]/[`MenuEffect::Commit`]). A costly drag's value
//! lives in the menu until release ([`Menu::shown`] is what the labels
//! show), so the caller never sees it early: it would compare equal on
//! release and not apply, and a dragged UI scale would relayout the menu
//! under the pointer on every move.

use super::{Rgba, UiBatch, font};
use crate::settings::{DrawPathChoice, ShadowQuality};
use crate::user_settings::{SettingKey, UserSettings};

/// Which screen is up.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Screen {
    #[default]
    Closed,
    Pause,
    Settings,
}

/// A keyboard navigation step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nav {
    Up,
    Down,
    Left,
    Right,
    Activate,
    Back,
}

/// Input while a menu is open. Pointer positions are virtual pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuEvent {
    /// A key; `coarse` = Shift held (bigger slider steps).
    Nav(Nav, bool),
    Pointer(i32, i32),
    Press,
    Release,
    /// Wheel steps (up positive): steps the focused slider.
    Wheel(i32),
}

/// What the caller must do after an event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuEffect {
    /// Close the menu and resume play (save the settings).
    Resume,
    /// Save and quit.
    Quit,
    /// A setting changed: apply it now (cheap, or a keyboard step).
    Changed(SettingKey),
    /// A costly slider was released: apply it now.
    Commit(SettingKey),
}

/// What the menu needs to know about the machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MenuLimits {
    /// The largest UI scale that fits the window.
    pub max_ui_scale: u32,
    /// Whether the GPU-driven draw path is available.
    pub gpu_path: bool,
    /// "Save and Quit" with a world directory, else "Quit".
    pub quit_label: &'static str,
}

impl Default for MenuLimits {
    fn default() -> Self {
        Self {
            max_ui_scale: 3,
            gpu_path: true,
            quit_label: "Quit",
        }
    }
}

/// A pause-screen button.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Resume,
    OpenSettings,
    Quit,
    /// Settings → Pause.
    Done,
}

/// What a layout item is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Widget {
    Button(Action),
    /// A setting; its kind follows from the key ([`kind`]).
    Setting(SettingKey),
}

/// How a setting is edited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Slider,
    Cycle,
    Toggle,
}

pub fn kind(k: SettingKey) -> Kind {
    match k {
        SettingKey::RenderDistance
        | SettingKey::Lod
        | SettingKey::BloomStrength
        | SettingKey::Brightness
        | SettingKey::Fov
        | SettingKey::UiScale => Kind::Slider,
        SettingKey::Shadows | SettingKey::DrawPath => Kind::Cycle,
        SettingKey::Bloom | SettingKey::Ao | SettingKey::Leaves | SettingKey::Vsync => Kind::Toggle,
    }
}

/// Sliders whose change is expensive (reallocation, streaming, relayout):
/// applied on release, not while dragging.
pub fn costly(k: SettingKey) -> bool {
    matches!(
        k,
        SettingKey::RenderDistance | SettingKey::Lod | SettingKey::UiScale
    )
}

/// A rectangle in virtual pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl IRect {
    pub fn contains(&self, px: i32, py: i32) -> bool {
        px >= self.x && px < self.x + self.w && py >= self.y && py < self.y + self.h
    }

    fn overlaps(&self, o: &IRect) -> bool {
        self.x < o.x + o.w && o.x < self.x + self.w && self.y < o.y + o.h && o.y < self.y + self.h
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Item {
    pub rect: IRect,
    pub widget: Widget,
}

/// The settings grid, row by row (left, right).
pub const GRID: [[SettingKey; 2]; 6] = [
    [SettingKey::RenderDistance, SettingKey::Lod],
    [SettingKey::Shadows, SettingKey::Bloom],
    [SettingKey::BloomStrength, SettingKey::Brightness],
    [SettingKey::Fov, SettingKey::UiScale],
    [SettingKey::Ao, SettingKey::Leaves],
    [SettingKey::Vsync, SettingKey::DrawPath],
];

const BUTTON_W: i32 = 200;
const CELL_W: i32 = 150;
const ROW_H: i32 = 20;
const PITCH: i32 = 24;
/// Text must fit this inside a 150-px widget.
#[cfg_attr(not(test), allow(dead_code, reason = "used by tests"))]
pub const LABEL_MAX: u32 = 146;

const DIM: Rgba = Rgba(0, 0, 0, 128);
const FILL: Rgba = Rgba(64, 64, 64, 200);
const FILL_FOCUS: Rgba = Rgba(96, 96, 128, 220);
const BORDER: Rgba = Rgba(0, 0, 0, 160);
const TRACK: Rgba = Rgba(24, 24, 24, 200);
/// A slider handle: dark with a light edge, so the label drawn over it
/// keeps its contrast (a light grey handle hid the glyphs it crossed).
const HANDLE: Rgba = Rgba(72, 72, 72, 255);
const HANDLE_EDGE: Rgba = Rgba(176, 176, 176, 255);
const TEXT: Rgba = Rgba(224, 224, 224, 255);
/// A label's top inside its widget.
const TEXT_DY: i32 = 6;
/// Slider handle width.
const HANDLE_W: i32 = 8;

/// The box a label at (`x`, `y`), `w` pixels wide, covers: the glyphs and
/// their one-pixel shadow, plus a pixel of air on every side.
fn label_box(x: i32, y: i32, w: i32) -> IRect {
    IRect {
        x: x - 1,
        y: y - 1,
        w: w + 3,
        h: font::GLYPH_H as i32 + 3,
    }
}

/// The rects of a slider handle at `hx` in widget `r`, as (rect, is the
/// edge colour): an edge rect with the fill inset by a pixel. Where the
/// handle crosses the label it is split into the parts above and below
/// `label`, so its edges never cut through glyphs (a full-height handle
/// drew a bar between letters, "le|vels").
fn handle_pieces(r: IRect, hx: i32, label: IRect) -> Vec<(IRect, bool)> {
    let full = IRect {
        x: hx,
        y: r.y,
        w: HANDLE_W,
        h: r.h,
    };
    let mut bands = vec![(r.y, r.y + r.h)];
    if full.overlaps(&label) {
        bands = vec![(r.y, label.y), (label.y + label.h, r.y + r.h)];
    }
    let mut out = Vec::new();
    for (top, bottom) in bands {
        let h = bottom - top;
        if h <= 0 {
            continue;
        }
        out.push((
            IRect {
                x: hx,
                y: top,
                w: HANDLE_W,
                h,
            },
            true,
        ));
        // Inset by a pixel except along a cut (the edge stays outside).
        let y0 = top + (top == r.y) as i32;
        let y1 = bottom - (bottom == r.y + r.h) as i32;
        if y1 > y0 {
            out.push((
                IRect {
                    x: hx + 1,
                    y: y0,
                    w: HANDLE_W - 2,
                    h: y1 - y0,
                },
                false,
            ));
        }
    }
    out
}

/// The settings screen's vertical layout on a screen `vh` virtual pixels
/// tall: (title y, first row y, row pitch, Done y). Centred in a 240-px
/// block when it fits; shorter windows (the UI scale can't go below 1)
/// get a compact layout with a tighter pitch, so Done stays on screen down
/// to `SETTINGS_MIN_H`.
fn settings_rows(vh: i32) -> (i32, i32, i32, i32) {
    if vh >= 240 {
        let top = (vh - 240) / 2;
        return (top + 12, top + 36, PITCH, top + 196);
    }
    let pitch = ((vh - 32) / 6).clamp(ROW_H, PITCH);
    (2, 12, pitch, 12 + 6 * pitch)
}

/// The shortest virtual screen the settings screen fits.
#[cfg_attr(not(test), allow(dead_code, reason = "used by tests"))]
pub const SETTINGS_MIN_H: i32 = 12 + 6 * ROW_H + ROW_H;

/// A slider's integer range: (min, max, step, coarse step).
fn slider_range(k: SettingKey, lim: &MenuLimits) -> (i32, i32, i32, i32) {
    match k {
        SettingKey::RenderDistance => (
            *crate::cli::RENDER_DISTANCE_RANGE.start() as i32,
            *crate::cli::RENDER_DISTANCE_RANGE.end() as i32,
            1,
            4,
        ),
        SettingKey::Lod => (0, crate::lod::MAX_LEVELS as i32, 1, 1),
        SettingKey::BloomStrength | SettingKey::Brightness => (0, 100, 5, 10),
        SettingKey::Fov => (
            *crate::user_settings::FOV_RANGE.start() as i32,
            *crate::user_settings::FOV_RANGE.end() as i32,
            1,
            5,
        ),
        // 0 = auto.
        SettingKey::UiScale => (0, lim.max_ui_scale.max(1) as i32, 1, 1),
        _ => (0, 0, 1, 1),
    }
}

fn pct(v: f32) -> i32 {
    (v * 100.0).round() as i32
}

/// A slider's value on its integer scale.
pub fn slider_get(s: &UserSettings, k: SettingKey) -> i32 {
    match k {
        SettingKey::RenderDistance => s.render_distance as i32,
        SettingKey::Lod => s.gfx.lod_levels as i32,
        SettingKey::BloomStrength => pct(s.gfx.bloom_strength),
        SettingKey::Brightness => pct(s.gfx.brightness),
        SettingKey::Fov => s.fov_deg as i32,
        SettingKey::UiScale => s.ui_scale.map_or(0, |v| v as i32),
        _ => 0,
    }
}

/// Sets a slider (clamped and snapped to its step); returns whether the
/// value changed.
fn slider_set(s: &mut UserSettings, k: SettingKey, v: i32, lim: &MenuLimits) -> bool {
    let (lo, hi, step, _) = slider_range(k, lim);
    let v =
        (lo + ((v.clamp(lo, hi) - lo) as f32 / step as f32).round() as i32 * step).clamp(lo, hi);
    if v == slider_get(s, k) {
        return false;
    }
    match k {
        SettingKey::RenderDistance => s.render_distance = v as u32,
        SettingKey::Lod => s.gfx.lod_levels = v as u8,
        SettingKey::BloomStrength => s.gfx.bloom_strength = v as f32 / 100.0,
        SettingKey::Brightness => s.gfx.brightness = v as f32 / 100.0,
        SettingKey::Fov => s.fov_deg = v as u32,
        SettingKey::UiScale => s.ui_scale = (v > 0).then_some(v as u32),
        _ => return false,
    }
    true
}

/// Steps a cycle or flips a toggle (`dir` ±1).
fn step_choice(s: &mut UserSettings, k: SettingKey, dir: i32, lim: &MenuLimits) {
    let g = &mut s.gfx;
    match k {
        SettingKey::Shadows => {
            const Q: [ShadowQuality; 3] =
                [ShadowQuality::Off, ShadowQuality::Low, ShadowQuality::High];
            let i = Q.iter().position(|&q| q == g.shadows).unwrap_or(2) as i32;
            g.shadows = Q[(i + dir).rem_euclid(3) as usize];
        }
        SettingKey::DrawPath => {
            let opts: &[DrawPathChoice] = if lim.gpu_path {
                &[
                    DrawPathChoice::Auto,
                    DrawPathChoice::Direct,
                    DrawPathChoice::Gpu,
                ]
            } else {
                &[DrawPathChoice::Auto, DrawPathChoice::Direct]
            };
            let i = opts.iter().position(|&p| p == g.draw_path).unwrap_or(0) as i32;
            g.draw_path = opts[(i + dir).rem_euclid(opts.len() as i32) as usize];
        }
        SettingKey::Bloom => g.bloom = !g.bloom,
        SettingKey::Ao => g.ao = !g.ao,
        SettingKey::Leaves => g.fancy_leaves = !g.fancy_leaves,
        SettingKey::Vsync => s.vsync = !s.vsync,
        _ => {}
    }
}

fn on(b: bool) -> &'static str {
    if b { "On" } else { "Off" }
}

/// A widget's label at the current settings.
pub fn label(w: Widget, s: &UserSettings, lim: &MenuLimits) -> String {
    let g = &s.gfx;
    match w {
        Widget::Button(Action::Resume) => "Back to Game".into(),
        Widget::Button(Action::OpenSettings) => "Settings...".into(),
        Widget::Button(Action::Quit) => lim.quit_label.into(),
        Widget::Button(Action::Done) => "Done".into(),
        Widget::Setting(k) => match k {
            SettingKey::RenderDistance => format!("Render Distance: {}", s.render_distance),
            SettingKey::Lod => match g.lod_levels {
                0 => "LOD Distance: Off".into(),
                1 => "LOD Distance: 1 level".into(),
                n => format!("LOD Distance: {n} levels"),
            },
            SettingKey::Shadows => format!(
                "Shadows: {}",
                match g.shadows {
                    ShadowQuality::Off => "Off",
                    ShadowQuality::Low => "Low",
                    ShadowQuality::High => "High",
                }
            ),
            SettingKey::Bloom => format!("Bloom: {}", on(g.bloom)),
            SettingKey::BloomStrength => format!("Bloom Strength: {}%", pct(g.bloom_strength)),
            SettingKey::Brightness => format!("Brightness: {}%", pct(g.brightness)),
            SettingKey::Fov => format!("FOV: {}", s.fov_deg),
            SettingKey::UiScale => match s.ui_scale {
                None => "UI Scale: Auto".into(),
                Some(v) => format!("UI Scale: {v}"),
            },
            SettingKey::Ao => format!("Smooth Lighting: {}", on(g.ao)),
            SettingKey::Leaves => {
                format!("Leaves: {}", if g.fancy_leaves { "Fancy" } else { "Fast" })
            }
            SettingKey::Vsync => format!("VSync: {}", on(s.vsync)),
            SettingKey::DrawPath => format!(
                "Draw Path: {}",
                match g.draw_path {
                    DrawPathChoice::Auto => "Auto",
                    DrawPathChoice::Direct => "Direct",
                    DrawPathChoice::Gpu if lim.gpu_path => "GPU",
                    DrawPathChoice::Gpu => "GPU (n/a)",
                }
            ),
        },
    }
}

/// The menu's state.
#[derive(Clone, Debug, Default)]
pub struct Menu {
    screen: Screen,
    focus: usize,
    /// The slider being dragged (layout index).
    drag: Option<usize>,
    /// A costly slider's dragged value, not applied yet.
    pending: Option<(SettingKey, i32)>,
    /// Last pointer position (virtual px).
    pointer: (i32, i32),
}

impl Menu {
    pub fn screen(&self) -> Screen {
        self.screen
    }

    pub fn is_open(&self) -> bool {
        self.screen != Screen::Closed
    }

    /// Esc in play: the pause screen, first button focused.
    pub fn open(&mut self) {
        self.screen = Screen::Pause;
        self.focus = 0;
        self.drag = None;
        self.pending = None;
    }

    pub fn close(&mut self) {
        self.screen = Screen::Closed;
        self.drag = None;
        self.pending = None;
    }

    /// What the labels show: the applied settings `s` with a costly drag's
    /// value.
    pub fn shown(&self, s: &UserSettings, lim: &MenuLimits) -> UserSettings {
        let mut v = *s;
        if let Some((k, x)) = self.pending {
            slider_set(&mut v, k, x, lim);
        }
        v
    }

    #[cfg_attr(not(test), allow(dead_code, reason = "used by tests"))]
    pub fn focus(&self) -> usize {
        self.focus
    }

    /// The current screen's items on a `vw × vh` virtual screen, in reading
    /// order (the focus order).
    pub fn layout(&self, vw: i32, vh: i32) -> Vec<Item> {
        let top = ((vh - 240) / 2).max(0);
        let cx = vw / 2;
        match self.screen {
            Screen::Closed => Vec::new(),
            Screen::Pause => [Action::Resume, Action::OpenSettings, Action::Quit]
                .iter()
                .enumerate()
                .map(|(i, &a)| Item {
                    rect: IRect {
                        x: cx - BUTTON_W / 2,
                        y: top + 70 + PITCH * i as i32,
                        w: BUTTON_W,
                        h: ROW_H,
                    },
                    widget: Widget::Button(a),
                })
                .collect(),
            Screen::Settings => {
                let (_, y0, pitch, done_y) = settings_rows(vh);
                let mut v: Vec<Item> = GRID
                    .iter()
                    .enumerate()
                    .flat_map(|(r, row)| {
                        row.iter().enumerate().map(move |(c, &k)| Item {
                            rect: IRect {
                                x: cx - CELL_W - 5 + c as i32 * (CELL_W + 10),
                                y: y0 + pitch * r as i32,
                                w: CELL_W,
                                h: ROW_H,
                            },
                            widget: Widget::Setting(k),
                        })
                    })
                    .collect();
                v.push(Item {
                    rect: IRect {
                        x: cx - BUTTON_W / 2,
                        y: done_y,
                        w: BUTTON_W,
                        h: ROW_H,
                    },
                    widget: Widget::Button(Action::Done),
                });
                v
            }
        }
    }

    /// Handles one event on a `vw × vh` virtual screen, editing `s`.
    pub fn handle(
        &mut self,
        ev: MenuEvent,
        s: &mut UserSettings,
        lim: &MenuLimits,
        vw: i32,
        vh: i32,
    ) -> Vec<MenuEffect> {
        let items = self.layout(vw, vh);
        let mut out = Vec::new();
        if items.is_empty() {
            return out;
        }
        self.focus = self.focus.min(items.len() - 1);
        if matches!(ev, MenuEvent::Nav(..) | MenuEvent::Wheel(_)) {
            // A key or the wheel ends a drag (Esc mid-drag included): a
            // costly value applies first, never lost.
            self.end_drag(s, lim, &mut out);
        }
        match ev {
            MenuEvent::Nav(nav, coarse) => match nav {
                Nav::Up => self.focus = (self.focus + items.len() - 1) % items.len(),
                Nav::Down => self.focus = (self.focus + 1) % items.len(),
                Nav::Left | Nav::Right => {
                    let dir = if nav == Nav::Left { -1 } else { 1 };
                    if let Widget::Setting(k) = items[self.focus].widget {
                        self.step(k, dir, coarse, s, lim, &mut out);
                    }
                }
                Nav::Activate => self.activate(items[self.focus].widget, s, lim, &mut out),
                Nav::Back => self.back(&mut out),
            },
            MenuEvent::Pointer(x, y) => {
                self.pointer = (x, y);
                if let Some(i) = self.drag {
                    if let Widget::Setting(k) = items[i].widget {
                        self.drag_slider(&items[i], k, s, lim, &mut out);
                    }
                } else if let Some(i) = items.iter().position(|it| it.rect.contains(x, y)) {
                    self.focus = i;
                }
            }
            MenuEvent::Press => {
                let (x, y) = self.pointer;
                if let Some(i) = items.iter().position(|it| it.rect.contains(x, y)) {
                    self.focus = i;
                    match items[i].widget {
                        Widget::Setting(k) if kind(k) == Kind::Slider => {
                            self.drag = Some(i);
                            self.drag_slider(&items[i], k, s, lim, &mut out);
                        }
                        w => self.activate(w, s, lim, &mut out),
                    }
                }
            }
            MenuEvent::Release => self.end_drag(s, lim, &mut out),
            MenuEvent::Wheel(n) => {
                if let Widget::Setting(k) = items[self.focus].widget
                    && kind(k) == Kind::Slider
                    && n != 0
                {
                    self.step(k, n, false, s, lim, &mut out);
                }
            }
        }
        out
    }

    /// Moves the dragged slider `k` to the pointer: a cheap one applies at
    /// once (`Changed`), a costly one only moves the pending value.
    fn drag_slider(
        &mut self,
        it: &Item,
        k: SettingKey,
        s: &mut UserSettings,
        lim: &MenuLimits,
        out: &mut Vec<MenuEffect>,
    ) {
        if costly(k) {
            let mut v = self.shown(s, lim);
            self.drag_to(it, k, &mut v, lim);
            self.pending = Some((k, slider_get(&v, k)));
        } else if self.drag_to(it, k, s, lim) {
            out.push(MenuEffect::Changed(k));
        }
    }

    /// Ends a drag: a costly slider's pending value is applied to `s`
    /// (`Commit` if it changed).
    fn end_drag(&mut self, s: &mut UserSettings, lim: &MenuLimits, out: &mut Vec<MenuEffect>) {
        self.drag = None;
        if let Some((k, v)) = self.pending.take()
            && slider_set(s, k, v, lim)
        {
            out.push(MenuEffect::Commit(k));
        }
    }

    /// Moves slider `k` to the pointer; whether its value changed.
    fn drag_to(&self, it: &Item, k: SettingKey, s: &mut UserSettings, lim: &MenuLimits) -> bool {
        let (lo, hi, _, _) = slider_range(k, lim);
        let t = (self.pointer.0 - it.rect.x - 4) as f32 / (it.rect.w - 8) as f32;
        let v = lo as f32 + t.clamp(0.0, 1.0) * (hi - lo) as f32;
        slider_set(s, k, v.round() as i32, lim)
    }

    fn step(
        &mut self,
        k: SettingKey,
        dir: i32,
        coarse: bool,
        s: &mut UserSettings,
        lim: &MenuLimits,
        out: &mut Vec<MenuEffect>,
    ) {
        let changed = match kind(k) {
            Kind::Slider => {
                let (_, _, step, big) = slider_range(k, lim);
                let d = if coarse { big } else { step };
                slider_set(s, k, slider_get(s, k) + dir * d, lim)
            }
            Kind::Cycle | Kind::Toggle => {
                step_choice(s, k, dir.signum(), lim);
                true
            }
        };
        if changed {
            // Keyboard steps apply at once, costly or not.
            out.push(if costly(k) {
                MenuEffect::Commit(k)
            } else {
                MenuEffect::Changed(k)
            });
        }
    }

    fn activate(
        &mut self,
        w: Widget,
        s: &mut UserSettings,
        lim: &MenuLimits,
        out: &mut Vec<MenuEffect>,
    ) {
        match w {
            Widget::Button(Action::Resume) => {
                self.close();
                out.push(MenuEffect::Resume);
            }
            Widget::Button(Action::OpenSettings) => {
                self.screen = Screen::Settings;
                self.focus = 0;
            }
            Widget::Button(Action::Quit) => out.push(MenuEffect::Quit),
            Widget::Button(Action::Done) => self.back(out),
            Widget::Setting(k) => match kind(k) {
                Kind::Slider => {}
                _ => self.step(k, 1, false, s, lim, out),
            },
        }
    }

    fn back(&mut self, out: &mut Vec<MenuEffect>) {
        match self.screen {
            Screen::Settings => {
                self.screen = Screen::Pause;
                self.focus = 1;
                self.drag = None;
                self.pending = None;
            }
            Screen::Pause => {
                self.close();
                out.push(MenuEffect::Resume);
            }
            Screen::Closed => {}
        }
    }

    /// Draws the open screen over everything else in `b`.
    pub fn draw(&self, s: &UserSettings, lim: &MenuLimits, b: &mut UiBatch) {
        if !self.is_open() {
            return;
        }
        let shown = self.shown(s, lim);
        let s = &shown;
        let (vw, vh) = b.virtual_size();
        b.rect_px(0, 0, b.width as i32, b.height as i32, DIM);
        let top = ((vh - 240) / 2).max(0);
        let (title, ty) = match self.screen {
            Screen::Pause => ("Game Menu", top + 40),
            _ => ("Settings", settings_rows(vh).0),
        };
        b.text(
            vw / 2 - font::text_width(title) as i32 / 2,
            ty,
            title,
            Rgba::WHITE,
            true,
        );
        for (i, it) in self.layout(vw, vh).iter().enumerate() {
            let focused = i == self.focus;
            let r = it.rect;
            let border = if focused { Rgba::WHITE } else { BORDER };
            b.rect(r.x, r.y, r.w, r.h, border);
            let slider = matches!(it.widget, Widget::Setting(k) if kind(k) == Kind::Slider);
            let fill = if slider {
                TRACK
            } else if focused {
                FILL_FOCUS
            } else {
                FILL
            };
            b.rect(r.x + 1, r.y + 1, r.w - 2, r.h - 2, fill);
            let text = label(it.widget, s, lim);
            let w = font::text_width(&text) as i32;
            let tx = r.x + (r.w - w) / 2;
            if let Widget::Setting(k) = it.widget
                && slider
            {
                let (lo, hi, _, _) = slider_range(k, lim);
                let t = (slider_get(s, k) - lo) as f32 / (hi - lo).max(1) as f32;
                let hx = r.x + ((r.w - 8) as f32 * t).round() as i32;
                let (edge, fill) = if focused {
                    (Rgba::WHITE, FILL_FOCUS)
                } else {
                    (HANDLE_EDGE, HANDLE)
                };
                for (piece, outer) in handle_pieces(r, hx, label_box(tx, r.y + TEXT_DY, w)) {
                    let c = if outer { edge } else { fill };
                    b.rect(piece.x, piece.y, piece.w, piece.h, c);
                }
            }
            b.text(tx, r.y + TEXT_DY, &text, TEXT, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VW: i32 = 320;
    const VH: i32 = 240;

    fn menu(screen: Screen) -> Menu {
        Menu {
            screen,
            ..Default::default()
        }
    }

    #[test]
    fn slider_handles_never_cut_labels() {
        let r = IRect {
            x: 10,
            y: 30,
            w: 150,
            h: ROW_H,
        };
        let text = "LOD Distance: 3 levels";
        let w = font::text_width(text) as i32;
        let tx = r.x + (r.w - w) / 2;
        let label = label_box(tx, r.y + TEXT_DY, w);
        for hx in r.x..=r.x + r.w - HANDLE_W {
            let pieces = handle_pieces(r, hx, label);
            assert!(!pieces.is_empty(), "the handle always shows");
            for (p, _) in &pieces {
                assert!(!p.overlaps(&label), "{hx}: {p:?} cuts the label");
                assert!(p.x >= r.x && p.x + p.w <= r.x + r.w);
                assert!(p.y >= r.y && p.y + p.h <= r.y + r.h);
            }
            let crosses = hx < label.x + label.w && label.x < hx + HANDLE_W;
            assert_eq!(pieces.len(), if crosses { 4 } else { 2 }, "{hx}");
        }
    }

    #[test]
    fn layouts_fit_and_dont_overlap() {
        for (vw, vh) in [(320, 240), (426, 240), (640, 360), (480, 270)] {
            for sc in [Screen::Pause, Screen::Settings] {
                let items = menu(sc).layout(vw, vh);
                for (i, a) in items.iter().enumerate() {
                    let r = a.rect;
                    assert!(
                        r.x >= 0 && r.y >= 0 && r.x + r.w <= vw && r.y + r.h <= vh,
                        "{sc:?} {r:?}"
                    );
                    for b in &items[i + 1..] {
                        assert!(!a.rect.overlaps(&b.rect), "{a:?} {b:?}");
                    }
                }
            }
        }
    }

    /// Windows shorter than 240 virtual px (scale 1 under 240 physical px)
    /// get the compact settings layout: everything on screen, no overlaps,
    /// the title above the first row.
    #[test]
    fn short_windows_keep_settings_on_screen() {
        for vh in [SETTINGS_MIN_H, 160, 200, 216, 239, 240] {
            let items = menu(Screen::Settings).layout(320, vh);
            for (i, a) in items.iter().enumerate() {
                let r = a.rect;
                assert!(r.y >= 0 && r.y + r.h <= vh, "vh {vh}: {r:?}");
                for b in &items[i + 1..] {
                    assert!(!a.rect.overlaps(&b.rect), "vh {vh}: {a:?} {b:?}");
                }
            }
            let (title, y0, _, _) = settings_rows(vh);
            assert!(title >= 0 && title + 8 <= y0, "vh {vh}");
        }
    }

    #[test]
    fn labels_fit_at_their_longest() {
        let mut s = UserSettings::default();
        let lim = MenuLimits {
            max_ui_scale: 16,
            gpu_path: false,
            quit_label: "Save and Quit",
        };
        s.render_distance = 64;
        s.gfx.lod_levels = 4;
        s.gfx.bloom_strength = 1.0;
        s.gfx.brightness = 1.0;
        s.fov_deg = 110;
        s.ui_scale = Some(16);
        s.gfx.draw_path = DrawPathChoice::Gpu;
        s.gfx.shadows = ShadowQuality::High;
        s.gfx.fancy_leaves = true;
        for sc in [Screen::Pause, Screen::Settings] {
            for it in menu(sc).layout(VW, VH) {
                for variant in [s, UserSettings::default()] {
                    let t = label(it.widget, &variant, &lim);
                    assert!(
                        font::text_width(&t) <= LABEL_MAX.min(it.rect.w as u32 - 4),
                        "{t:?} is {} px",
                        font::text_width(&t)
                    );
                }
            }
        }
    }

    #[test]
    fn keyboard_reaches_every_widget_and_wraps() {
        let mut m = menu(Screen::Settings);
        let mut s = UserSettings::default();
        let lim = MenuLimits::default();
        let n = m.layout(VW, VH).len();
        assert_eq!(n, 13);
        let mut seen = vec![false; n];
        for _ in 0..n {
            seen[m.focus()] = true;
            m.handle(MenuEvent::Nav(Nav::Down, false), &mut s, &lim, VW, VH);
        }
        assert!(seen.iter().all(|&b| b));
        assert_eq!(m.focus(), 0, "wrapped");
        m.handle(MenuEvent::Nav(Nav::Up, false), &mut s, &lim, VW, VH);
        assert_eq!(m.focus(), n - 1);
    }

    #[test]
    fn sliders_clamp_and_step() {
        let mut m = menu(Screen::Settings);
        let mut s = UserSettings::default();
        let lim = MenuLimits::default();
        // Render distance (focus 0): Right steps 1, Shift-Right 4, clamped.
        let fx = m.handle(MenuEvent::Nav(Nav::Right, false), &mut s, &lim, VW, VH);
        assert_eq!(s.render_distance, 13);
        assert_eq!(fx, [MenuEffect::Commit(SettingKey::RenderDistance)]);
        m.handle(MenuEvent::Nav(Nav::Right, true), &mut s, &lim, VW, VH);
        assert_eq!(s.render_distance, 17);
        for _ in 0..30 {
            m.handle(MenuEvent::Nav(Nav::Right, true), &mut s, &lim, VW, VH);
        }
        assert_eq!(s.render_distance, 64);
        // Brightness (index 5): steps of 5%.
        m.focus = 5;
        let fx = m.handle(MenuEvent::Nav(Nav::Left, false), &mut s, &lim, VW, VH);
        assert!((s.gfx.brightness - 0.45).abs() < 1e-6);
        assert_eq!(fx, [MenuEffect::Changed(SettingKey::Brightness)]);
        // UI scale clamps to what fits.
        m.focus = 7;
        for _ in 0..10 {
            m.handle(MenuEvent::Nav(Nav::Right, false), &mut s, &lim, VW, VH);
        }
        assert_eq!(s.ui_scale, Some(lim.max_ui_scale));
        for _ in 0..10 {
            m.handle(MenuEvent::Nav(Nav::Left, false), &mut s, &lim, VW, VH);
        }
        assert_eq!(s.ui_scale, None, "0 = auto");
    }

    #[test]
    fn esc_esc_from_settings_resumes() {
        let mut m = Menu::default();
        let mut s = UserSettings::default();
        let lim = MenuLimits::default();
        m.open();
        assert_eq!(m.screen(), Screen::Pause);
        m.handle(MenuEvent::Nav(Nav::Down, false), &mut s, &lim, VW, VH);
        m.handle(MenuEvent::Nav(Nav::Activate, false), &mut s, &lim, VW, VH);
        assert_eq!(m.screen(), Screen::Settings);
        assert!(
            m.handle(MenuEvent::Nav(Nav::Back, false), &mut s, &lim, VW, VH)
                .is_empty()
        );
        assert_eq!(m.screen(), Screen::Pause);
        let fx = m.handle(MenuEvent::Nav(Nav::Back, false), &mut s, &lim, VW, VH);
        assert_eq!(fx, [MenuEffect::Resume]);
        assert!(!m.is_open());
    }

    #[test]
    fn clicks_hit_exactly_their_widget() {
        let lim = MenuLimits::default();
        for sc in [Screen::Pause, Screen::Settings] {
            let items = menu(sc).layout(VW, VH);
            for (i, it) in items.iter().enumerate() {
                let mut m = menu(sc);
                let mut s = UserSettings::default();
                let (x, y) = (it.rect.x + it.rect.w / 2, it.rect.y + it.rect.h / 2);
                m.handle(MenuEvent::Pointer(x, y), &mut s, &lim, VW, VH);
                assert_eq!(m.focus(), i);
                let before = s;
                let fx = m.handle(MenuEvent::Press, &mut s, &lim, VW, VH);
                m.handle(MenuEvent::Release, &mut s, &lim, VW, VH);
                match it.widget {
                    Widget::Button(Action::Resume) => assert_eq!(fx, [MenuEffect::Resume]),
                    Widget::Button(Action::Quit) => assert_eq!(fx, [MenuEffect::Quit]),
                    Widget::Button(Action::OpenSettings) => {
                        assert_eq!(m.screen(), Screen::Settings)
                    }
                    Widget::Button(Action::Done) => assert_eq!(m.screen(), Screen::Pause),
                    Widget::Setting(k) if kind(k) != Kind::Slider => {
                        assert_eq!(fx, [MenuEffect::Changed(k)]);
                        // Only that setting changed.
                        for other in SettingKey::ALL {
                            if other != k {
                                assert_eq!(
                                    before.value(other),
                                    s.value(other),
                                    "{k:?} moved {other:?}"
                                );
                            }
                        }
                    }
                    Widget::Setting(_) => {}
                }
            }
        }
    }

    #[test]
    fn drag_changes_live_and_commits_costly_on_release() {
        let lim = MenuLimits::default();
        let mut m = menu(Screen::Settings);
        let mut s = UserSettings::default();
        let items = m.layout(VW, VH);
        // Render distance: costly.
        let r = items[0].rect;
        m.handle(MenuEvent::Pointer(r.x + 4, r.y + 5), &mut s, &lim, VW, VH);
        let fx = m.handle(MenuEvent::Press, &mut s, &lim, VW, VH);
        assert!(fx.is_empty(), "costly: nothing until release");
        assert_eq!(s.render_distance, 12, "not applied while dragging");
        assert_eq!(m.shown(&s, &lim).render_distance, 4, "the label shows it");
        let fx = m.handle(
            MenuEvent::Pointer(r.x + r.w - 4, r.y + 5),
            &mut s,
            &lim,
            VW,
            VH,
        );
        assert!(fx.is_empty());
        assert_eq!(s.render_distance, 12);
        assert_eq!(m.shown(&s, &lim).render_distance, 64);
        let fx = m.handle(MenuEvent::Release, &mut s, &lim, VW, VH);
        assert_eq!(fx, [MenuEffect::Commit(SettingKey::RenderDistance)]);
        assert_eq!(s.render_distance, 64, "applied on release");
        // Brightness: cheap, Changed while dragging.
        let r = items[5].rect;
        m.handle(MenuEvent::Pointer(r.x + 4, r.y + 5), &mut s, &lim, VW, VH);
        let fx = m.handle(MenuEvent::Press, &mut s, &lim, VW, VH);
        assert_eq!(fx, [MenuEffect::Changed(SettingKey::Brightness)]);
        assert_eq!(s.gfx.brightness, 0.0);
        let fx = m.handle(
            MenuEvent::Pointer(r.x + r.w / 2, r.y + 5),
            &mut s,
            &lim,
            VW,
            VH,
        );
        assert_eq!(fx, [MenuEffect::Changed(SettingKey::Brightness)]);
        assert!(
            m.handle(MenuEvent::Release, &mut s, &lim, VW, VH)
                .is_empty()
        );
    }

    /// The play loop's contract (app.rs `menu_event`): each event gets a
    /// copy of the applied settings, which are replaced only on
    /// `Changed`/`Commit`. Returns the applied settings and how many
    /// applies changed something.
    fn play(m: &mut Menu, evs: &[MenuEvent], applied: &mut UserSettings, lim: &MenuLimits) -> u32 {
        let mut applies = 0;
        for &ev in evs {
            let mut next = *applied;
            for e in m.handle(ev, &mut next, lim, VW, VH) {
                if let MenuEffect::Changed(_) | MenuEffect::Commit(_) = e
                    && next != *applied
                {
                    *applied = next;
                    applies += 1;
                }
            }
        }
        applies
    }

    /// A mouse drag of a costly slider applies once, on release, with the
    /// dragged value (it used to never apply: the dragged value had been
    /// copied into the applied settings, so the release saw no change);
    /// Esc mid-drag applies it too.
    #[test]
    fn costly_drag_applies_on_release_in_play() {
        let lim = MenuLimits::default();
        let items = menu(Screen::Settings).layout(VW, VH);
        let r = items[0].rect; // render distance
        let (left, right) = (r.x + 4, r.x + r.w - 4);
        let mut m = menu(Screen::Settings);
        let mut applied = UserSettings::default();
        let n = play(
            &mut m,
            &[
                MenuEvent::Pointer(left, r.y + 5),
                MenuEvent::Press,
                MenuEvent::Pointer(right, r.y + 5),
            ],
            &mut applied,
            &lim,
        );
        assert_eq!((n, applied.render_distance), (0, 12), "nothing mid-drag");
        let n = play(&mut m, &[MenuEvent::Release], &mut applied, &lim);
        assert_eq!((n, applied.render_distance), (1, 64));
        // Esc mid-drag commits, then goes back.
        let mut m = menu(Screen::Settings);
        let mut applied = UserSettings::default();
        let n = play(
            &mut m,
            &[
                MenuEvent::Pointer(left, r.y + 5),
                MenuEvent::Press,
                MenuEvent::Nav(Nav::Back, false),
            ],
            &mut applied,
            &lim,
        );
        assert_eq!((n, applied.render_distance), (1, 4));
        assert_eq!(m.screen(), Screen::Pause);
    }

    /// Dragging the UI Scale slider never changes the applied scale (which
    /// sets the layout and the pointer's virtual position) until release:
    /// it used to flip the whole UI between scales on every mouse move.
    #[test]
    fn ui_scale_drag_keeps_scale_until_release() {
        let lim = MenuLimits::default(); // max scale 3
        let items = menu(Screen::Settings).layout(VW, VH);
        let r = items[7].rect;
        assert_eq!(items[7].widget, Widget::Setting(SettingKey::UiScale));
        let mut m = menu(Screen::Settings);
        let mut applied = UserSettings::default();
        play(
            &mut m,
            &[MenuEvent::Pointer(r.x + 4, r.y + 5), MenuEvent::Press],
            &mut applied,
            &lim,
        );
        for x in r.x..r.x + r.w {
            let n = play(
                &mut m,
                &[MenuEvent::Pointer(x, r.y + 5)],
                &mut applied,
                &lim,
            );
            assert_eq!((n, applied.ui_scale), (0, None), "x {x}");
        }
        assert_eq!(m.shown(&applied, &lim).ui_scale, Some(3));
        play(&mut m, &[MenuEvent::Release], &mut applied, &lim);
        assert_eq!(applied.ui_scale, Some(3));
    }

    #[test]
    fn gpu_path_unavailable_when_unsupported() {
        let lim = MenuLimits {
            gpu_path: false,
            ..Default::default()
        };
        let mut s = UserSettings::default();
        let mut m = menu(Screen::Settings);
        m.focus = 11;
        for _ in 0..5 {
            m.handle(MenuEvent::Nav(Nav::Right, false), &mut s, &lim, VW, VH);
            assert_ne!(s.gfx.draw_path, DrawPathChoice::Gpu);
        }
        s.gfx.draw_path = DrawPathChoice::Gpu;
        assert_eq!(
            label(Widget::Setting(SettingKey::DrawPath), &s, &lim),
            "Draw Path: GPU (n/a)"
        );
    }

    #[test]
    fn draw_emits_quads_only_when_open() {
        let mut b = UiBatch::default();
        b.begin(1280, 720, 3);
        let s = UserSettings::default();
        menu(Screen::Closed).draw(&s, &MenuLimits::default(), &mut b);
        assert!(b.finish().0.is_empty());
        menu(Screen::Settings).draw(&s, &MenuLimits::default(), &mut b);
        assert!(b.finish().0.len() > 50);
    }
}
