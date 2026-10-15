//! `world.meta`: a small versioned `key = value` text file with the world's
//! seed, generator version, clock and player. Hand-written, no serde. Pure;
//! see `docs/design/phase5b-persistence-water.md` §3.3.
//!
//! The first line is `voxen-world <format>`; `#` starts a comment line;
//! floats use Rust's shortest round-trip `Display`, so they read back bit
//! for bit; unknown keys are kept, in order, and written back (a newer
//! build's keys survive a round trip through this one).

use std::fmt::Write as _;

use glam::DVec3;

use crate::block::Block;
use crate::sim::Hotbar;
use crate::sim::player::MoveMode;

/// The metadata format this build writes and the newest it reads.
pub const WORLD_FORMAT: u32 = 1;
const MAGIC: &str = "voxen-world";

/// What a saved player looks like: the sim's own snapshot type (the save
/// format serializes the sim's state, never the other way round).
pub type PlayerMeta = crate::sim::PlayerState;

#[derive(Clone, Debug, PartialEq)]
pub struct WorldMeta {
    pub format: u32,
    pub seed: u64,
    pub generator: u32,
    /// Unix seconds; informational.
    pub created: u64,
    pub saved: u64,
    /// Sim ticks run (the water animation and autosave timer use it).
    pub tick: u64,
    pub day_ticks: f64,
    pub day_minutes: f64,
    pub day_paused: bool,
    /// `None`: a new world (spawn as usual).
    pub player: Option<PlayerMeta>,
    /// Keys this build doesn't know, in file order.
    pub extra: Vec<(String, String)>,
}

/// Unix seconds now (0 if the clock is before 1970).
pub fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

impl WorldMeta {
    pub fn new(seed: u64, generator: u32) -> Self {
        let now = unix_now();
        Self {
            format: WORLD_FORMAT,
            seed,
            generator,
            created: now,
            saved: now,
            tick: 0,
            day_ticks: crate::sim::time::PLAY_START,
            day_minutes: crate::sim::time::DEFAULT_DAY_MINUTES,
            day_paused: false,
            player: None,
            extra: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MetaError {
    /// Not a `voxen-world` file.
    Magic,
    /// Written by a newer build.
    Format(u32),
    /// A required key (`seed`, `generator`) is missing.
    Missing(&'static str),
    /// A line or value that doesn't parse.
    Bad { line: usize, what: String },
}

impl std::fmt::Display for MetaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MetaError::Magic => write!(f, "not a voxen world.meta (first line isn't `{MAGIC} N`)"),
            MetaError::Format(v) => {
                write!(
                    f,
                    "uses format {v}; this build reads format {WORLD_FORMAT} or older"
                )
            }
            MetaError::Missing(k) => write!(f, "world.meta has no `{k}`"),
            MetaError::Bad { line, what } => write!(f, "world.meta line {line}: {what}"),
        }
    }
}

fn mode_name(m: MoveMode) -> &'static str {
    m.name()
}

fn parse_mode(s: &str) -> Option<MoveMode> {
    match s {
        "walk" => Some(MoveMode::Walk),
        "fly" => Some(MoveMode::Fly),
        _ => None,
    }
}

pub fn format_meta(m: &WorldMeta) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "{MAGIC} {}", m.format);
    let _ = writeln!(
        s,
        "# written by voxen {}; unknown keys are kept",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(s, "seed = {:#X}", m.seed);
    let _ = writeln!(s, "generator = {}", m.generator);
    let _ = writeln!(s, "created = {}", m.created);
    let _ = writeln!(s, "saved = {}", m.saved);
    let _ = writeln!(s, "tick = {}", m.tick);
    let _ = writeln!(s, "day.ticks = {}", m.day_ticks);
    let _ = writeln!(s, "day.minutes = {}", m.day_minutes);
    let _ = writeln!(s, "day.paused = {}", m.day_paused);
    if let Some(p) = &m.player {
        let _ = writeln!(s, "player.feet = {},{},{}", p.feet.x, p.feet.y, p.feet.z);
        let _ = writeln!(s, "player.look = {},{}", p.yaw, p.pitch);
        let _ = writeln!(s, "player.mode = {}", mode_name(p.mode));
        let names: Vec<String> = p.hotbar.slots.iter().map(|b| format!("{b:?}")).collect();
        let _ = writeln!(s, "player.hotbar = {}", names.join(","));
        let _ = writeln!(s, "player.selected = {}", p.hotbar.selected);
    }
    for (k, v) in &m.extra {
        let _ = writeln!(s, "{k} = {v}");
    }
    s
}

pub fn parse_meta(text: &str) -> Result<WorldMeta, MetaError> {
    let mut lines = text.lines().enumerate();
    let first = lines.next().map(|(_, l)| l.trim()).unwrap_or("");
    let format = first
        .strip_prefix(MAGIC)
        .and_then(|r| r.trim().parse::<u32>().ok())
        .ok_or(MetaError::Magic)?;
    if format > WORLD_FORMAT {
        return Err(MetaError::Format(format));
    }
    let mut m = WorldMeta::new(0, 0);
    m.format = format;
    let (mut seed, mut generator) = (None, None);
    let mut feet = None;
    let mut look = None;
    let mut mode = None;
    let mut hotbar = None;
    let mut selected = None;
    for (i, raw) in lines {
        let line = i + 1;
        let l = raw.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let bad = |what: &str| MetaError::Bad {
            line,
            what: what.to_string(),
        };
        let (k, v) = l
            .split_once('=')
            .ok_or_else(|| bad("expected `key = value`"))?;
        let (k, v) = (k.trim(), v.trim());
        let num = |what: &str| {
            v.parse::<f64>()
                .ok()
                .filter(|x| x.is_finite())
                .ok_or_else(|| bad(what))
        };
        match k {
            "seed" => {
                let r = match v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
                    Some(h) => u64::from_str_radix(h, 16).ok(),
                    None => v.parse().ok(),
                };
                seed = Some(r.ok_or_else(|| bad("bad seed"))?);
            }
            "generator" => generator = Some(v.parse().map_err(|_| bad("bad generator"))?),
            "created" => m.created = v.parse().map_err(|_| bad("bad created"))?,
            "saved" => m.saved = v.parse().map_err(|_| bad("bad saved"))?,
            "tick" => m.tick = v.parse().map_err(|_| bad("bad tick"))?,
            "day.ticks" => m.day_ticks = num("bad day.ticks")?.max(0.0),
            "day.minutes" => {
                m.day_minutes = num("bad day.minutes")?.clamp(
                    *crate::sim::time::DAY_MINUTES_RANGE.start(),
                    *crate::sim::time::DAY_MINUTES_RANGE.end(),
                )
            }
            "day.paused" => m.day_paused = v.parse().map_err(|_| bad("bad day.paused"))?,
            "player.feet" => {
                let p: Vec<f64> = v
                    .split(',')
                    .map(|c| c.trim().parse::<f64>().ok().filter(|x| x.is_finite()))
                    .collect::<Option<_>>()
                    .ok_or_else(|| bad("bad player.feet"))?;
                let [x, y, z] = p[..] else {
                    return Err(bad("player.feet takes x,y,z"));
                };
                feet = Some(DVec3::new(x, y, z));
            }
            "player.look" => {
                let p: Vec<f32> = v
                    .split(',')
                    .map(|c| c.trim().parse::<f32>().ok().filter(|x| x.is_finite()))
                    .collect::<Option<_>>()
                    .ok_or_else(|| bad("bad player.look"))?;
                let [yaw, pitch] = p[..] else {
                    return Err(bad("player.look takes yaw,pitch"));
                };
                let lim = 89.9f32.to_radians();
                look = Some((yaw, pitch.clamp(-lim, lim)));
            }
            "player.mode" => mode = Some(parse_mode(v).ok_or_else(|| bad("bad player.mode"))?),
            "player.hotbar" => {
                let mut slots = [Block::Air; 9];
                for (i, name) in v.split(',').take(9).enumerate() {
                    slots[i] = Block::from_debug_name(name.trim()).unwrap_or_else(|| {
                        log::warn!("world.meta line {line}: unknown block {name:?} in the hotbar");
                        Block::Air
                    });
                }
                hotbar = Some(slots);
            }
            "player.selected" => {
                selected = Some(
                    v.parse::<u8>()
                        .ok()
                        .filter(|&s| s < 9)
                        .ok_or_else(|| bad("bad player.selected"))?,
                )
            }
            _ => m.extra.push((k.to_string(), v.to_string())),
        }
    }
    m.seed = seed.ok_or(MetaError::Missing("seed"))?;
    m.generator = generator.ok_or(MetaError::Missing("generator"))?;
    if let Some(feet) = feet {
        let (yaw, pitch) = look.unwrap_or((0.0, 0.0));
        let mut hb = Hotbar::default();
        if let Some(s) = hotbar {
            hb.slots = s;
        }
        hb.selected = selected.unwrap_or(0);
        m.player = Some(PlayerMeta {
            feet,
            yaw,
            pitch,
            mode: mode.unwrap_or(MoveMode::Walk),
            hotbar: hb,
        });
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> WorldMeta {
        let mut hotbar = Hotbar::default();
        hotbar.slots[3] = Block::Water;
        hotbar.selected = 6;
        WorldMeta {
            format: WORLD_FORMAT,
            seed: 0x5EED_0003,
            generator: 1,
            created: 1_792_000_000,
            saved: 1_792_000_123,
            tick: 12_345,
            day_ticks: 7345.5 + 1.0 / 3.0,
            day_minutes: 20.0,
            day_paused: true,
            player: Some(PlayerMeta {
                feet: DVec3::new(12.5 + 1e-9, 71.0, -1_000_000.123_456_789),
                yaw: std::f32::consts::FRAC_PI_2 + 1e-7,
                pitch: -0.1,
                mode: MoveMode::Fly,
                hotbar,
            }),
            extra: vec![
                ("future.key".into(), "some value".into()),
                ("another".into(), "x = y".into()),
            ],
        }
    }

    #[test]
    fn roundtrip_is_exact() {
        let m = sample();
        let text = format_meta(&m);
        assert!(text.starts_with("voxen-world 1\n"));
        assert!(text.contains("seed = 0x5EED0003\n"), "{text}");
        let back = parse_meta(&text).unwrap();
        assert_eq!(back, m);
        // Bit-exact floats.
        let (a, b) = (back.player.unwrap(), m.player.unwrap());
        assert_eq!(a.feet.z.to_bits(), b.feet.z.to_bits());
        assert_eq!(a.yaw.to_bits(), b.yaw.to_bits());
        assert_eq!(back.day_ticks.to_bits(), m.day_ticks.to_bits());
        assert_eq!(format_meta(&back), text);
    }

    #[test]
    fn unknown_keys_survive_in_order() {
        let text =
            "voxen-world 1\nzeta = 1\nseed = 5\n  # comment\n\n alpha=two words \ngenerator = 1\n";
        let m = parse_meta(text).unwrap();
        assert_eq!(m.seed, 5);
        assert_eq!(
            m.extra,
            [
                ("zeta".to_string(), "1".to_string()),
                ("alpha".into(), "two words".into())
            ]
        );
        let again = parse_meta(&format_meta(&m)).unwrap();
        assert_eq!(again.extra, m.extra);
    }

    #[test]
    fn defaults_and_errors() {
        let m = parse_meta("voxen-world 1\nseed = 0x10\ngenerator = 1\n").unwrap();
        assert_eq!(
            (m.seed, m.player),
            (16, None),
            "no player: a new-world spawn"
        );
        assert_eq!(m.day_ticks, crate::sim::time::PLAY_START);
        assert_eq!(
            parse_meta("voxen-world 2\nseed = 1\ngenerator = 1"),
            Err(MetaError::Format(2))
        );
        assert_eq!(parse_meta("hello\n"), Err(MetaError::Magic));
        assert_eq!(parse_meta(""), Err(MetaError::Magic));
        assert_eq!(
            parse_meta("voxen-world 1\ngenerator = 1"),
            Err(MetaError::Missing("seed"))
        );
        assert_eq!(
            parse_meta("voxen-world 1\nseed = 1"),
            Err(MetaError::Missing("generator"))
        );
        for bad in [
            "seed = zz",
            "player.feet = 1,2",
            "player.feet = 1,nan,3",
            "player.mode = swim",
            "player.selected = 9",
            "just words",
            "day.ticks = inf",
        ] {
            let text = format!("voxen-world 1\nseed = 1\ngenerator = 1\n{bad}\n");
            assert!(
                matches!(parse_meta(&text), Err(MetaError::Bad { line: 4, .. })),
                "{bad}"
            );
        }
        // An unknown hotbar block becomes air (with a warning).
        let m = parse_meta(
            "voxen-world 1\nseed = 1\ngenerator = 1\nplayer.feet = 0,70,0\nplayer.hotbar = Stone,Unobtainium\n",
        )
        .unwrap();
        let hb = m.player.unwrap().hotbar;
        assert_eq!(hb.slots[..2], [Block::Stone, Block::Air]);
        assert_eq!(
            MetaError::Format(2).to_string(),
            "uses format 2; this build reads format 1 or older"
        );
    }
}
