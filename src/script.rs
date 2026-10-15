//! `--script`: a small line-based language that drives a play session
//! headlessly (teleport, hold actions for N ticks, break, place, screenshot,
//! expectations), so gameplay and UI can be tested and captured without a
//! window. This module only parses; `headless::run_script` executes.
//!
//! One command per line, `#` starts a comment, words are separated by
//! whitespace, case-sensitive. See `docs/design/phase4-player.md` §9.2.

use anyhow::{Context, bail};
use glam::{DVec3, IVec3};

use crate::block::Block;
use crate::sim::TickInput;
use crate::sim::player::MoveMode;
use crate::ui::menu::{Nav, Screen};
use crate::user_settings::{SettingKey, UserSettings};

/// Actions held by `hold`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Actions {
    pub forward: bool,
    pub back: bool,
    pub left: bool,
    pub right: bool,
    pub jump: bool,
    pub sneak: bool,
    pub sprint: bool,
    pub turbo: bool,
    pub brk: bool,
    pub place: bool,
}

impl Actions {
    /// The tick input holding these actions; `first` adds the press edges.
    pub fn tick_input(&self, first: bool) -> TickInput {
        TickInput {
            forward: self.forward,
            back: self.back,
            left: self.left,
            right: self.right,
            jump: self.jump,
            sneak: self.sneak,
            sprint: self.sprint,
            turbo: self.turbo,
            forward_pressed: first && self.forward,
            jump_pressed: first && self.jump,
            break_held: self.brk,
            place_held: self.place,
            ..Default::default()
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Expect {
    Block(IVec3, Block),
    /// Feet within the tolerance (each axis).
    Feet(DVec3, f64),
    Target(Option<IVec3>),
    Mode(MoveMode),
    Ground(bool),
    /// Effective (sky, block) light at a block, exactly.
    Light(IVec3, u8, u8),
    /// Time of day in day ticks (±1).
    Time(f64),
    /// The column holding block (x, z) is loaded and came from there.
    Source(i32, i32, SourceKind),
    /// No uncovered ground (no full-detail column or LOD tile drawn over
    /// it) within the fog end, in any direction (Phase 6a).
    Covered,
    /// Resident full-detail quads (opaque + cutout + water) below N: catches
    /// merge regressions.
    QuadsBelow(u64),
    /// The world pass renders the same on the GPU-driven path as on the
    /// direct path (within 2 levels per channel, outside a tiny share of
    /// pixels): the GPU path is what play uses (Phase 6a review).
    PathsMatch,
    /// Which menu screen is up (Phase 6b).
    Menu(Screen),
    /// A setting's value, in the settings file's form.
    Setting(SettingKey, String),
    /// The current view renders like an earlier shot of this run: at most
    /// `pixels` pixels differ by more than `levels` in a channel.
    Matches {
        path: String,
        levels: u8,
        pixels: u64,
    },
}

/// The `menu` command (Phase 6b §9.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuCmd {
    /// Esc in play: the pause screen.
    Open,
    /// Resume (saves to `--settings` if given).
    Close,
    /// One key; `true` = with Shift.
    Key(Nav, bool),
    /// Pointer to (x, y) (virtual px), press, release.
    Click(i32, i32),
    /// Press at the first point, move to the second, release.
    Drag(i32, i32, i32, i32),
}

/// Where `expect source` wants a column to come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    Generated,
    /// The modified-column store: memory or disk (whether an unload write
    /// was acknowledged yet is timing-dependent).
    Stored,
    Disk,
}

/// The `time` command.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TimeCmd {
    /// Set the time of day (day ticks).
    Set(f64),
    /// Let time run (scripts start paused).
    Run,
    Pause,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    Size(u32, u32),
    Spawn,
    /// Feet, and optionally (yaw, pitch) in degrees.
    Tp(DVec3, Option<(f32, f32)>),
    Look(f32, f32),
    Mode(MoveMode),
    Hold(Actions, u32),
    Tick(u32),
    /// Hotbar slot 1-9.
    Select(u8),
    Give(Block),
    Break,
    Place,
    Pick,
    Set(IVec3, Block),
    /// Every block of a box (inclusive corners), remeshed once.
    Fill(IVec3, IVec3, Block),
    Ui(bool),
    F3(bool),
    Shot(String),
    Expect(Expect),
    Time(TimeCmd),
    /// Graphics settings: AO on/off, fancy (true) or fast leaves (remeshes
    /// and settles), brightness 0..=1.
    Ao(bool),
    Leaves(bool),
    Brightness(f32),
    /// Greedy merging on/off (remeshes and settles).
    Greedy(bool),
    /// Far-terrain LOD levels 0..=4 (settles).
    Lod(u8),
    /// The opaque draw path for shots.
    DrawPath(crate::settings::DrawPathChoice),
    /// Save the world (`--world`) and wait for the writes.
    Save,
    /// Save, drop all loaded state and reopen the world from disk.
    Reload,
    /// Drive the pause/settings menu.
    Menu(MenuCmd),
    /// Set a setting directly (file key and value), applied like a menu
    /// change.
    Setting(SettingKey, String),
}

/// A parsed step and its 1-based line number (for error messages).
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub line: usize,
    pub step: Step,
}

fn num<T: std::str::FromStr>(w: &str, what: &str) -> anyhow::Result<T> {
    w.parse().ok().with_context(|| format!("bad {what} {w:?}"))
}

fn finite(w: &str, what: &str) -> anyhow::Result<f64> {
    let v: f64 = num(w, what)?;
    if !v.is_finite() {
        bail!("{what} must be finite, got {w:?}");
    }
    Ok(v)
}

fn block(w: &str) -> anyhow::Result<Block> {
    Block::from_debug_name(w)
        .with_context(|| format!("unknown block {w:?} (use the Debug name, e.g. Stone)"))
}

fn on_off(w: &str) -> anyhow::Result<bool> {
    match w {
        "on" => Ok(true),
        "off" => Ok(false),
        _ => bail!("expected on or off, got {w:?}"),
    }
}

fn mode(w: &str) -> anyhow::Result<MoveMode> {
    match w {
        "walk" => Ok(MoveMode::Walk),
        "fly" => Ok(MoveMode::Fly),
        _ => bail!("expected walk or fly, got {w:?}"),
    }
}

fn ivec(w: &[&str]) -> anyhow::Result<IVec3> {
    Ok(IVec3::new(
        num(w[0], "x")?,
        num(w[1], "y")?,
        num(w[2], "z")?,
    ))
}

fn dvec(w: &[&str]) -> anyhow::Result<DVec3> {
    Ok(DVec3::new(
        finite(w[0], "x")?,
        finite(w[1], "y")?,
        finite(w[2], "z")?,
    ))
}

fn look(yaw: &str, pitch: &str) -> anyhow::Result<(f32, f32)> {
    let (y, p) = (finite(yaw, "yaw")?, finite(pitch, "pitch")?);
    if p.abs() >= 90.0 {
        bail!("pitch must be strictly between -90 and 90");
    }
    Ok((y as f32, p as f32))
}

fn actions(list: &str) -> anyhow::Result<Actions> {
    let mut a = Actions::default();
    for w in list.split(',') {
        match w {
            "forward" => a.forward = true,
            "back" => a.back = true,
            "left" => a.left = true,
            "right" => a.right = true,
            "jump" => a.jump = true,
            "sneak" => a.sneak = true,
            "sprint" => a.sprint = true,
            "turbo" => a.turbo = true,
            "break" => a.brk = true,
            "place" => a.place = true,
            _ => bail!("unknown action {w:?}"),
        }
    }
    Ok(a)
}

fn parse_line(words: &[&str]) -> anyhow::Result<Step> {
    let argc = |n: usize| -> anyhow::Result<()> {
        if words.len() - 1 != n {
            bail!(
                "{} takes {n} argument(s), got {}",
                words[0],
                words.len() - 1
            );
        }
        Ok(())
    };
    Ok(match words[0] {
        "size" => {
            argc(2)?;
            let (w, h): (u32, u32) = (num(words[1], "width")?, num(words[2], "height")?);
            if !(64..=8192).contains(&w) || !(64..=8192).contains(&h) {
                bail!("size must be within 64..=8192");
            }
            Step::Size(w, h)
        }
        "spawn" => {
            argc(0)?;
            Step::Spawn
        }
        "tp" => {
            if words.len() != 4 && words.len() != 6 {
                bail!("tp takes X Y Z [YAW PITCH]");
            }
            let l = if words.len() == 6 {
                Some(look(words[4], words[5])?)
            } else {
                None
            };
            Step::Tp(dvec(&words[1..4])?, l)
        }
        "look" => {
            argc(2)?;
            let (y, p) = look(words[1], words[2])?;
            Step::Look(y, p)
        }
        "mode" => {
            argc(1)?;
            Step::Mode(mode(words[1])?)
        }
        "hold" => {
            argc(2)?;
            Step::Hold(actions(words[1])?, num(words[2], "ticks")?)
        }
        "tick" => {
            argc(1)?;
            Step::Tick(num(words[1], "ticks")?)
        }
        "select" => {
            argc(1)?;
            let n: u8 = num(words[1], "slot")?;
            if !(1..=9).contains(&n) {
                bail!("select takes a slot 1-9");
            }
            Step::Select(n)
        }
        "give" => {
            argc(1)?;
            Step::Give(block(words[1])?)
        }
        "break" => {
            argc(0)?;
            Step::Break
        }
        "place" => {
            argc(0)?;
            Step::Place
        }
        "pick" => {
            argc(0)?;
            Step::Pick
        }
        "set" => {
            argc(4)?;
            Step::Set(ivec(&words[1..4])?, block(words[4])?)
        }
        "fill" => {
            argc(7)?;
            let (a, b) = (ivec(&words[1..4])?, ivec(&words[4..7])?);
            let size = (a - b).abs() + IVec3::ONE;
            if size.x as i64 * size.y as i64 * size.z as i64 > 65_536 {
                bail!("fill is limited to 65,536 blocks");
            }
            Step::Fill(a, b, block(words[7])?)
        }
        "ui" => {
            argc(1)?;
            Step::Ui(on_off(words[1])?)
        }
        "f3" => {
            argc(1)?;
            Step::F3(on_off(words[1])?)
        }
        "shot" => {
            argc(1)?;
            Step::Shot(words[1].to_string())
        }
        "time" => {
            argc(1)?;
            Step::Time(match words[1] {
                "run" => TimeCmd::Run,
                "pause" => TimeCmd::Pause,
                t => TimeCmd::Set(crate::sim::time::parse_time(t)?),
            })
        }
        "ao" => {
            argc(1)?;
            Step::Ao(on_off(words[1])?)
        }
        "greedy" => {
            argc(1)?;
            Step::Greedy(on_off(words[1])?)
        }
        "lod" => {
            argc(1)?;
            let n: u8 = num(words[1], "LOD levels")?;
            if n > crate::lod::MAX_LEVELS {
                bail!("lod takes 0-{} levels", crate::lod::MAX_LEVELS);
            }
            Step::Lod(n)
        }
        "drawpath" => {
            argc(1)?;
            Step::DrawPath(match words[1] {
                "direct" => crate::settings::DrawPathChoice::Direct,
                "gpu" => crate::settings::DrawPathChoice::Gpu,
                w => bail!("expected direct or gpu, got {w:?}"),
            })
        }
        "leaves" => {
            argc(1)?;
            Step::Leaves(match words[1] {
                "fancy" => true,
                "fast" => false,
                w => bail!("expected fancy or fast, got {w:?}"),
            })
        }
        "save" => {
            argc(0)?;
            Step::Save
        }
        "reload" => {
            argc(0)?;
            Step::Reload
        }
        "menu" => {
            let n = |w: &str| -> anyhow::Result<i32> { num(w, "menu coordinate") };
            Step::Menu(match words.get(1).copied() {
                Some("open") if words.len() == 2 => MenuCmd::Open,
                Some("close") if words.len() == 2 => MenuCmd::Close,
                Some("key") if words.len() == 3 || words.len() == 4 => {
                    let shift = match words.get(3).copied() {
                        None => false,
                        Some("shift") => true,
                        Some(w) => bail!("expected shift, got {w:?}"),
                    };
                    let nav = match words[2] {
                        "up" => Nav::Up,
                        "down" => Nav::Down,
                        "left" => Nav::Left,
                        "right" => Nav::Right,
                        "enter" => Nav::Activate,
                        "esc" => Nav::Back,
                        w => bail!("unknown menu key {w:?} (up down left right enter esc)"),
                    };
                    MenuCmd::Key(nav, shift)
                }
                Some("click") if words.len() == 4 => MenuCmd::Click(n(words[2])?, n(words[3])?),
                Some("drag") if words.len() == 6 => {
                    MenuCmd::Drag(n(words[2])?, n(words[3])?, n(words[4])?, n(words[5])?)
                }
                _ => bail!(
                    "menu takes: open | close | key up|down|left|right|enter|esc [shift] | click X Y | drag X1 Y1 X2 Y2"
                ),
            })
        }
        "setting" => {
            argc(2)?;
            let (k, v) = setting(words[1], words[2])?;
            Step::Setting(k, v)
        }
        "brightness" => {
            argc(1)?;
            let b = finite(words[1], "brightness")?;
            if !(0.0..=1.0).contains(&b) {
                bail!("brightness must be within 0..=1");
            }
            Step::Brightness(b as f32)
        }
        "expect" => {
            let rest = &words[2..];
            let e = match words.get(1).copied() {
                Some("block") if rest.len() == 4 => Expect::Block(ivec(rest)?, block(rest[3])?),
                Some("feet") if rest.len() == 4 => {
                    Expect::Feet(dvec(rest)?, finite(rest[3], "tolerance")?)
                }
                Some("target") if rest == ["none"] => Expect::Target(None),
                Some("target") if rest.len() == 3 => Expect::Target(Some(ivec(rest)?)),
                Some("mode") if rest.len() == 1 => Expect::Mode(mode(rest[0])?),
                Some("ground") if rest.len() == 1 => Expect::Ground(match rest[0] {
                    "true" => true,
                    "false" => false,
                    w => bail!("expected true or false, got {w:?}"),
                }),
                Some("light") if rest.len() == 5 => {
                    let level = |w: &str| -> anyhow::Result<u8> {
                        let v: u8 = num(w, "light level")?;
                        if v > 15 {
                            bail!("light levels are 0-15, got {v}");
                        }
                        Ok(v)
                    };
                    Expect::Light(ivec(rest)?, level(rest[3])?, level(rest[4])?)
                }
                Some("time") if rest.len() == 1 => {
                    Expect::Time(crate::sim::time::parse_time(rest[0])?)
                }
                Some("source") if rest.len() == 3 => Expect::Source(
                    num(rest[0], "x")?,
                    num(rest[1], "z")?,
                    match rest[2] {
                        "generated" => SourceKind::Generated,
                        "stored" => SourceKind::Stored,
                        "disk" => SourceKind::Disk,
                        w => bail!("expected generated, stored or disk, got {w:?}"),
                    },
                ),
                Some("covered") if rest.is_empty() => Expect::Covered,
                Some("quads") if rest.len() == 2 && rest[0] == "<" => {
                    Expect::QuadsBelow(num(rest[1], "quad count")?)
                }
                Some("paths_match") if rest.is_empty() => Expect::PathsMatch,
                Some("menu") if rest.len() == 1 => Expect::Menu(match rest[0] {
                    "closed" => Screen::Closed,
                    "pause" => Screen::Pause,
                    "settings" => Screen::Settings,
                    w => bail!("expected closed, pause or settings, got {w:?}"),
                }),
                Some("setting") if rest.len() == 2 => {
                    let (k, v) = setting(rest[0], rest[1])?;
                    Expect::Setting(k, v)
                }
                Some("matches") if !rest.is_empty() => {
                    let (mut levels, mut pixels) = (0u8, 0u64);
                    for o in rest[1..].chunks(2) {
                        match o {
                            ["levels", v] => levels = num(v, "levels")?,
                            ["pixels", v] => pixels = num(v, "pixels")?,
                            _ => bail!("expect matches PATH [levels N] [pixels M]"),
                        }
                    }
                    Expect::Matches {
                        path: rest[0].to_string(),
                        levels,
                        pixels,
                    }
                }
                _ => bail!(
                    "expect takes: block X Y Z BLOCK | feet X Y Z TOL | target X Y Z|none | mode walk|fly | ground true|false | light X Y Z SKY BLOCK | time T | source X Z generated|stored|disk | covered | quads < N | paths_match | menu closed|pause|settings | setting KEY VALUE | matches PATH [levels N] [pixels M]"
                ),
            };
            Step::Expect(e)
        }
        other => bail!("unknown command {other:?}"),
    })
}

/// A `setting KEY VALUE` pair, validated; the value normalised to the
/// file's form (`0.5` → `0.50`).
fn setting(key: &str, value: &str) -> anyhow::Result<(SettingKey, String)> {
    let k = SettingKey::from_file_key(key).with_context(|| {
        let keys: Vec<&str> = SettingKey::ALL.iter().map(|k| k.file_key()).collect();
        format!("unknown setting {key:?} (one of {})", keys.join(", "))
    })?;
    let mut s = UserSettings::default();
    s.set(k, value).map_err(anyhow::Error::msg)?;
    Ok((k, s.value(k)))
}

/// Parses a script. Errors name the line.
pub fn parse_script(src: &str) -> anyhow::Result<Vec<Line>> {
    let mut out = Vec::new();
    let mut shot_seen = false;
    for (i, raw) in src.lines().enumerate() {
        let line = i + 1;
        let text = raw.split('#').next().unwrap_or("");
        let words: Vec<&str> = text.split_whitespace().collect();
        if words.is_empty() {
            continue;
        }
        let step =
            parse_line(&words).with_context(|| format!("script line {line}: {}", raw.trim()))?;
        match step {
            Step::Size(..) if shot_seen => {
                bail!("script line {line}: size must come before the first shot")
            }
            Step::Shot(_) => shot_seen = true,
            _ => {}
        }
        out.push(Line { line, step });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_every_command() {
        let src = "\
# a comment
size 640 480
spawn
tp 0.5 70 -3.25
tp 1000000.3 80 0.5 90 -30   # trailing comment
look 45 -10
mode fly
hold forward,jump,sprint 20
tick 5
select 3
give SnowyGrass
break
place
pick
set -1 64 -1 Stone
fill 0 60 0 -3 61 2 Air
ui off
f3 on
shot out.png
expect block 1 2 3 Air
expect feet 0.5 64 10.5 0.25
expect target none
expect target 4 63 -2
expect mode walk
expect ground true
time 18:30
time run
time pause
ao off
leaves fast
brightness 0.75
expect light 1 2 3 15 0
expect time 00:00
save
reload
expect source -5 70 stored
greedy off
lod 4
drawpath gpu
expect covered
expect quads < 120000
expect paths_match
menu open
menu key down
menu key right shift
menu click 160 100
menu drag 10 20 30 40
menu close
setting shadows low
setting bloom_strength 0.5
expect menu settings
expect setting fov 90
expect matches a.png levels 2 pixels 10
expect matches b.png
";
        let steps = parse_script(src).unwrap();
        assert_eq!(steps.len(), 53);
        assert_eq!(steps[41].step, Step::Menu(MenuCmd::Open));
        assert_eq!(steps[42].step, Step::Menu(MenuCmd::Key(Nav::Down, false)));
        assert_eq!(steps[43].step, Step::Menu(MenuCmd::Key(Nav::Right, true)));
        assert_eq!(steps[44].step, Step::Menu(MenuCmd::Click(160, 100)));
        assert_eq!(steps[45].step, Step::Menu(MenuCmd::Drag(10, 20, 30, 40)));
        assert_eq!(steps[46].step, Step::Menu(MenuCmd::Close));
        assert_eq!(
            steps[47].step,
            Step::Setting(SettingKey::Shadows, "low".into())
        );
        assert_eq!(
            steps[48].step,
            Step::Setting(SettingKey::BloomStrength, "0.50".into())
        );
        assert_eq!(steps[49].step, Step::Expect(Expect::Menu(Screen::Settings)));
        assert_eq!(
            steps[50].step,
            Step::Expect(Expect::Setting(SettingKey::Fov, "90".into()))
        );
        assert_eq!(
            steps[51].step,
            Step::Expect(Expect::Matches {
                path: "a.png".into(),
                levels: 2,
                pixels: 10
            })
        );
        for bad in [
            "menu",
            "menu key sideways",
            "menu key up ctrl",
            "menu click 1",
            "setting shadows ultra",
            "setting colour red",
            "expect menu open",
            "expect matches a.png levels",
            "expect matches",
        ] {
            assert!(parse_script(bad).is_err(), "{bad}");
        }
        assert_eq!(steps[35].step, Step::Greedy(false));
        assert_eq!(steps[36].step, Step::Lod(4));
        assert_eq!(
            steps[37].step,
            Step::DrawPath(crate::settings::DrawPathChoice::Gpu)
        );
        assert_eq!(steps[38].step, Step::Expect(Expect::Covered));
        assert_eq!(steps[39].step, Step::Expect(Expect::QuadsBelow(120_000)));
        assert_eq!(steps[40].step, Step::Expect(Expect::PathsMatch));
        for bad in ["lod 5", "drawpath mdi", "expect quads 5", "greedy maybe"] {
            assert!(parse_script(bad).is_err(), "{bad}");
        }
        assert_eq!(steps[32].step, Step::Save);
        assert_eq!(steps[33].step, Step::Reload);
        assert_eq!(
            steps[34].step,
            Step::Expect(Expect::Source(-5, 70, SourceKind::Stored))
        );
        assert_eq!(steps[24].step, Step::Time(TimeCmd::Set(12_500.0)));
        assert_eq!(steps[25].step, Step::Time(TimeCmd::Run));
        assert_eq!(steps[26].step, Step::Time(TimeCmd::Pause));
        assert_eq!(steps[27].step, Step::Ao(false));
        assert_eq!(steps[28].step, Step::Leaves(false));
        assert_eq!(steps[29].step, Step::Brightness(0.75));
        assert_eq!(
            steps[30].step,
            Step::Expect(Expect::Light(IVec3::new(1, 2, 3), 15, 0))
        );
        assert_eq!(steps[31].step, Step::Expect(Expect::Time(18_000.0)));
        assert_eq!(
            steps[0],
            Line {
                line: 2,
                step: Step::Size(640, 480)
            }
        );
        assert_eq!(
            steps[3].step,
            Step::Tp(DVec3::new(1_000_000.3, 80.0, 0.5), Some((90.0, -30.0)))
        );
        let Step::Hold(a, 20) = steps[6].step else {
            panic!()
        };
        assert!(a.forward && a.jump && a.sprint && !a.brk);
        assert_eq!(steps[9].step, Step::Give(Block::SnowyGrass));
        assert_eq!(
            steps[13].step,
            Step::Set(IVec3::new(-1, 64, -1), Block::Stone)
        );
        assert_eq!(
            steps[14].step,
            Step::Fill(IVec3::new(0, 60, 0), IVec3::new(-3, 61, 2), Block::Air)
        );
        assert_eq!(
            steps[19].step,
            Step::Expect(Expect::Feet(DVec3::new(0.5, 64.0, 10.5), 0.25))
        );
        assert_eq!(
            steps[21].step,
            Step::Expect(Expect::Target(Some(IVec3::new(4, 63, -2))))
        );
    }

    #[test]
    fn hold_edges_only_on_the_first_tick() {
        let a = actions("forward,jump,break").unwrap();
        let first = a.tick_input(true);
        assert!(first.forward_pressed && first.jump_pressed && first.break_held);
        let later = a.tick_input(false);
        assert!(!later.forward_pressed && !later.jump_pressed && later.forward);
    }

    #[test]
    fn errors_name_the_line() {
        for (src, line) in [
            ("spawn\nwat", 2),
            ("tp 1 2", 1),
            ("\n\nhold forward,dance 3", 3),
            ("select 0", 1),
            ("give stone", 1),
            ("look 0 90", 1),
            ("expect block 1 2 3", 1),
            ("expect ground maybe", 1),
            ("shot a.png\nsize 100 100", 2),
            ("tick -1", 1),
            ("tp nan 1 2", 1),
            ("mode swim", 1),
            ("fill 0 0 0 1000 10 1000 Air", 1),
            ("time 25:00", 1),
            ("\ntime", 2),
            ("ao maybe", 1),
            ("leaves pretty", 1),
            ("brightness 3", 1),
            ("expect light 1 2 3 16 0", 1),
            ("expect light 1 2 3 15", 1),
            ("expect time noon", 1),
            ("save now", 1),
            ("\nreload 2", 2),
            ("expect source 1 2 somewhere", 1),
            ("expect source 1 generated", 1),
        ] {
            let e = parse_script(src).unwrap_err();
            let msg = format!("{e:#}");
            assert!(msg.contains(&format!("line {line}")), "{src:?}: {msg}");
        }
    }
}
