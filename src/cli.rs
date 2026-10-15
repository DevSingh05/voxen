//! Command-line parsing. Pure (no I/O) so every form is unit tested.

use anyhow::{Context, bail};
use glam::DVec3;

use crate::camera::CamPose;
use crate::settings::{
    AMBIENT_RANGE, BRIGHTNESS_RANGE, DrawPathChoice, GraphicsSettings, ShadowQuality,
};
use crate::sim::time::{DAY_MINUTES_RANGE, DEFAULT_DAY_MINUTES, parse_time};
use crate::user_settings::{FOV_RANGE, Overrides, SettingKey, UserSettings};

pub const USAGE: &str = "\
usage:
  voxen [--seed N] [--render-distance N] [--ui-scale N] [--frame-latency 1|2] [--autosave S]
        [--autopilot] [--log-frame-times <csv>] [--log-seconds S] [--log-warmup S]   play
  voxen --screenshot <path> [--cam x,y,z,yaw_deg,pitch_deg] [--scene stream|big|phase1]
        [--seed N] [--render-distance N]
  voxen --script <file> [--seed N] [--render-distance N] [--ui-scale N]   headless input script
  voxen --bench [--frames N] [--fly-seconds S] [--scene big|phase1] [--seed N] [--render-distance N]
  voxen --poses [--seed N]                                     print named --cam poses
every mode but --poses also takes:
  --world <dir>           load/save this world directory (created if missing; --bench
                          needs a missing or empty one)
  --time <0-24000|hh:mm>  time of day (play starts at 07:00; headless at noon, paused)
  --day-minutes N         real minutes per day (default 20)
  --no-ao  --fast-leaves  --brightness 0..1  --ambient 0..0.5   graphics settings
  --lod 0..4              far-terrain LOD levels (default 3; 0 = off)
  --no-greedy             no face merging (debug/comparison)
  --draw-path auto|direct|gpu   opaque culling: CPU draws or the GPU meshlet path
  --shadows off|low|high  --bloom on|off  --bloom-strength 0..1  --fov 30..110
playing also takes:
  --vsync on|off          --settings <file> (also --script)   --no-settings
settings: play loads and saves the per-user settings file (see README); flags
override it for the session and are not saved; headless tools never touch it
unless given --settings";

/// Default `--log-seconds`: the length of the autopilot flight.
pub const DEFAULT_LOG_SECONDS: f64 = crate::autopilot::SECONDS;

/// Default horizontal render distance in chunks.
pub const DEFAULT_RENDER_DISTANCE: u32 = 12;
/// Accepted render distances (chunks).
/// The minimum is `stream::MIN_RADIUS`: below 4 the fog hides everything.
pub const RENDER_DISTANCE_RANGE: std::ops::RangeInclusive<u32> =
    crate::stream::MIN_RADIUS..=crate::stream::MAX_RADIUS;

/// Which world to build.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Scene {
    /// The infinite world, streamed around the camera (screenshot default).
    Stream,
    /// The static 16×16-column region around spawn (bench default).
    Big,
    /// The small Phase 1 scene, for visual regression against Phase 1.
    Phase1,
}

/// World options shared by every mode.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct WorldOpts {
    pub seed: u64,
    /// Horizontal mesh radius in chunks.
    pub radius: u32,
    /// `--time` in day ticks; `None` = the mode's default (play 07:00,
    /// headless noon).
    pub time: Option<f64>,
    /// Real minutes per in-game day.
    pub day_minutes: f64,
    pub gfx: GraphicsSettings,
    /// `--seed` was given (a saved world's own seed wins otherwise).
    pub seed_given: bool,
    /// `--day-minutes` was given (a saved world's day length wins
    /// otherwise).
    pub day_minutes_given: bool,
    /// Vertical field of view (`--fov`, degrees).
    pub fov_deg: u32,
    /// The settings a flag set (they override the settings file and are
    /// not saved).
    pub overrides: Overrides,
}

impl Default for WorldOpts {
    fn default() -> Self {
        Self {
            seed: crate::worldgen::DEFAULT_SEED,
            radius: DEFAULT_RENDER_DISTANCE,
            time: None,
            day_minutes: DEFAULT_DAY_MINUTES,
            gfx: GraphicsSettings::default(),
            seed_given: false,
            day_minutes_given: false,
            fov_deg: crate::user_settings::DEFAULT_FOV,
            overrides: Overrides::default(),
        }
    }
}

/// Where play reads and writes the settings file.
#[derive(Clone, PartialEq, Debug, Default)]
pub enum SettingsFile {
    /// The per-user default path (`user_settings::default_path`).
    #[default]
    Default,
    /// `--settings PATH`.
    Path(std::path::PathBuf),
    /// `--no-settings`: neither read nor written.
    Off,
}

/// Default `--autosave`: seconds of game time between autosaves.
pub const DEFAULT_AUTOSAVE_S: f64 = 45.0;

/// Where a world is saved (`--world`) and how often (`--autosave`).
#[derive(Clone, PartialEq, Debug)]
pub struct SaveOpts {
    pub world: Option<std::path::PathBuf>,
    /// Seconds of game time between autosaves; 0 = off.
    pub autosave_s: f64,
}

impl Default for SaveOpts {
    fn default() -> Self {
        Self {
            world: None,
            autosave_s: DEFAULT_AUTOSAVE_S,
        }
    }
}

impl WorldOpts {
    /// Seed and radius with every other option at its default.
    #[cfg(test)]
    pub fn with(seed: u64, radius: u32) -> Self {
        let mut overrides = Overrides::default();
        if radius != DEFAULT_RENDER_DISTANCE {
            overrides.insert(SettingKey::RenderDistance);
        }
        Self {
            seed,
            radius,
            seed_given: seed != crate::worldgen::DEFAULT_SEED,
            overrides,
            ..Self::default()
        }
    }

    /// The user settings these options (and the play-only `ui_scale` and
    /// `vsync`) describe: what the flags set, on the defaults.
    pub fn user_settings(&self, ui_scale: Option<u32>, vsync: bool) -> UserSettings {
        UserSettings {
            gfx: self.gfx,
            render_distance: self.radius,
            fov_deg: self.fov_deg,
            ui_scale,
            vsync,
        }
    }

    /// Takes the stored settings `s` (render distance, graphics, fov) for
    /// this run; `greedy` and `ambient` stay as the flags set them.
    pub fn apply_user(&mut self, s: &UserSettings) {
        let (greedy, ambient) = (self.gfx.greedy, self.gfx.ambient);
        self.gfx = s.gfx;
        self.gfx.greedy = greedy;
        self.gfx.ambient = ambient;
        self.radius = s.render_distance;
        self.fov_deg = s.fov_deg;
    }
}

/// Parses a float flag value within `range`.
fn ranged(name: &str, v: &str, range: std::ops::RangeInclusive<f64>) -> anyhow::Result<f64> {
    let x: f64 = v.parse().with_context(|| format!("bad {name} {v:?}"))?;
    if !(x.is_finite() && range.contains(&x)) {
        bail!(
            "{name} must be within {}..={}, got {v}",
            range.start(),
            range.end()
        );
    }
    Ok(x)
}

/// Options of the windowed game.
#[derive(Clone, PartialEq, Debug)]
pub struct PlayOpts {
    /// Fixed UI scale (1..=16) instead of the size-based one.
    pub ui_scale: Option<u32>,
    /// `desired_maximum_frame_latency` (1 or 2).
    pub frame_latency: u32,
    /// Fly the fixed measurement path, then exit.
    pub autopilot: bool,
    /// Record windowed frame times to this CSV.
    pub log_frame_times: Option<String>,
    /// How long to log (and fly, with `--autopilot`).
    pub log_seconds: f64,
    /// Seconds to wait after the spawn area has streamed in before the
    /// autopilot and the log start (keeps window-open effects out of short
    /// runs).
    pub log_warmup: f64,
    /// `--vsync` (`VOXEN_VSYNC=0` still forces it off).
    pub vsync: bool,
    /// Where the settings file is.
    pub settings: SettingsFile,
}

impl Default for PlayOpts {
    fn default() -> Self {
        Self {
            ui_scale: None,
            frame_latency: 2,
            autopilot: false,
            log_frame_times: None,
            log_seconds: DEFAULT_LOG_SECONDS,
            log_warmup: 0.0,
            vsync: true,
            settings: SettingsFile::Default,
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
pub enum Command {
    Play {
        world: WorldOpts,
        play: PlayOpts,
        save: SaveOpts,
    },
    /// Run an input script headlessly (`script.rs`).
    Script {
        path: String,
        world: WorldOpts,
        ui_scale: Option<u32>,
        save: SaveOpts,
        /// `--settings`: load it (under the flags) and save it at `menu
        /// close`, like play (the persistence gates).
        settings: Option<std::path::PathBuf>,
    },
    Screenshot {
        path: String,
        cam: Option<CamPose>,
        scene: Scene,
        world: WorldOpts,
        save: SaveOpts,
    },
    Bench {
        frames: u32,
        scene: Scene,
        world: WorldOpts,
        /// Simulated seconds per fly-through speed.
        fly_seconds: f64,
        save: SaveOpts,
    },
    Poses {
        seed: u64,
    },
}

/// Parses a `u64` in decimal or `0x` hex.
/// Whether the windowed game may open. Agents run without a terminal on
/// stdin and with agent variables set; windows they open pop up over the
/// user's desktop. Two independent signals, so a harness that sets neither
/// variable is still refused (fail closed). `allow` (`VOXEN_ALLOW_WINDOW=1`)
/// is the human's override, e.g. when launching from an IDE.
pub fn window_allowed(agent_env: bool, interactive: bool, allow: bool) -> bool {
    allow || (interactive && !agent_env)
}

fn parse_seed(v: &str) -> anyhow::Result<u64> {
    let r = match v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(&hex.replace('_', ""), 16),
        None => v.replace('_', "").parse(),
    };
    r.with_context(|| format!("bad --seed {v:?}: expected a u64 (decimal or 0x hex)"))
}

/// Parses the arguments *after* the program name.
pub fn parse(args: &[String]) -> anyhow::Result<Command> {
    let mut screenshot: Option<String> = None;
    let mut bench = false;
    let mut poses = false;
    let mut cam = None;
    let mut scene = None;
    let mut frames = None;
    let mut seed = None;
    let mut radius = None;
    let mut fly_seconds = None;
    let mut script = None;
    let mut play = PlayOpts::default();
    let mut play_flags = Vec::new();
    let mut log_seconds = None;
    let mut log_warmup = None;
    let mut time = None;
    let mut day_minutes = None;
    let mut gfx = GraphicsSettings::default();
    let mut world_flags = Vec::new();
    let mut save = SaveOpts::default();
    let mut autosave = None;
    let mut ov = Overrides::default();
    let mut fov = None;
    let mut settings_path: Option<std::path::PathBuf> = None;
    let mut no_settings = false;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut value = |name: &str| {
            it.next()
                .cloned()
                .with_context(|| format!("{name} needs a value\n{USAGE}"))
        };
        match arg.as_str() {
            "--screenshot" => screenshot = Some(value("--screenshot")?),
            "--bench" => bench = true,
            "--poses" => poses = true,
            "--cam" => cam = Some(parse_cam(&value("--cam")?)?),
            "--scene" => {
                scene = Some(match value("--scene")?.as_str() {
                    "stream" => Scene::Stream,
                    "big" => Scene::Big,
                    "phase1" => Scene::Phase1,
                    other => {
                        bail!("unknown scene {other:?} (expected stream, big or phase1)\n{USAGE}")
                    }
                })
            }
            "--frames" => {
                let v = value("--frames")?;
                let n: u32 = v.parse().with_context(|| format!("bad --frames {v:?}"))?;
                if n == 0 {
                    bail!("--frames must be at least 1");
                }
                frames = Some(n);
            }
            "--seed" => seed = Some(parse_seed(&value("--seed")?)?),
            "--time" => {
                time = Some(parse_time(&value("--time")?)?);
                world_flags.push("--time");
            }
            "--day-minutes" => {
                day_minutes = Some(ranged(
                    "--day-minutes",
                    &value("--day-minutes")?,
                    DAY_MINUTES_RANGE,
                )?);
                world_flags.push("--day-minutes");
            }
            "--no-ao" => {
                gfx.ao = false;
                ov.insert(SettingKey::Ao);
                world_flags.push("--no-ao");
            }
            "--fast-leaves" => {
                gfx.fancy_leaves = false;
                ov.insert(SettingKey::Leaves);
                world_flags.push("--fast-leaves");
            }
            "--shadows" => {
                let v = value("--shadows")?;
                gfx.shadows = ShadowQuality::parse(&v)
                    .with_context(|| format!("bad --shadows {v:?} (off, low or high)"))?;
                ov.insert(SettingKey::Shadows);
                world_flags.push("--shadows");
            }
            "--bloom" => {
                let v = value("--bloom")?;
                gfx.bloom = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => bail!("bad --bloom {v:?} (on or off)"),
                };
                ov.insert(SettingKey::Bloom);
                world_flags.push("--bloom");
            }
            "--bloom-strength" => {
                gfx.bloom_strength =
                    ranged("--bloom-strength", &value("--bloom-strength")?, 0.0..=1.0)? as f32;
                ov.insert(SettingKey::BloomStrength);
                world_flags.push("--bloom-strength");
            }
            "--fov" => {
                let r = *FOV_RANGE.start() as f64..=*FOV_RANGE.end() as f64;
                let v = ranged("--fov", &value("--fov")?, r)?;
                if v.fract() != 0.0 {
                    bail!("--fov takes whole degrees (30..=110)");
                }
                fov = Some(v as u32);
                ov.insert(SettingKey::Fov);
                world_flags.push("--fov");
            }
            "--vsync" => {
                let v = value("--vsync")?;
                play.vsync = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => bail!("bad --vsync {v:?} (on or off)"),
                };
                ov.insert(SettingKey::Vsync);
                play_flags.push("--vsync");
            }
            "--settings" => {
                let v = value("--settings")?;
                if v.is_empty() {
                    bail!("--settings needs a file");
                }
                settings_path = Some(v.into());
            }
            "--no-settings" => {
                no_settings = true;
                play_flags.push("--no-settings");
            }
            "--no-greedy" => {
                gfx.greedy = false;
                world_flags.push("--no-greedy");
            }
            "--lod" => {
                let r = 0.0..=crate::lod::MAX_LEVELS as f64;
                let v = ranged("--lod", &value("--lod")?, r)?;
                if v.fract() != 0.0 {
                    bail!("--lod takes a whole number of levels (0..=4)");
                }
                gfx.lod_levels = v as u8;
                ov.insert(SettingKey::Lod);
                world_flags.push("--lod");
            }
            "--draw-path" => {
                let v = value("--draw-path")?;
                gfx.draw_path = DrawPathChoice::parse(&v)
                    .with_context(|| format!("bad --draw-path {v:?} (auto, direct or gpu)"))?;
                ov.insert(SettingKey::DrawPath);
                world_flags.push("--draw-path");
            }
            "--brightness" => {
                let r = *BRIGHTNESS_RANGE.start() as f64..=*BRIGHTNESS_RANGE.end() as f64;
                gfx.brightness = ranged("--brightness", &value("--brightness")?, r)? as f32;
                ov.insert(SettingKey::Brightness);
                world_flags.push("--brightness");
            }
            "--ambient" => {
                let r = *AMBIENT_RANGE.start() as f64..=*AMBIENT_RANGE.end() as f64;
                gfx.ambient = ranged("--ambient", &value("--ambient")?, r)? as f32;
                world_flags.push("--ambient");
            }
            "--script" => script = Some(value("--script")?),
            "--world" => {
                let v = value("--world")?;
                if v.is_empty() {
                    bail!("--world needs a directory");
                }
                save.world = Some(v.into());
                world_flags.push("--world");
            }
            "--autosave" => {
                let v = value("--autosave")?;
                let s: f64 = v.parse().with_context(|| format!("bad --autosave {v:?}"))?;
                if !(s.is_finite() && (s == 0.0 || (5.0..=3600.0).contains(&s))) {
                    bail!("--autosave must be 0 (off) or 5..=3600 seconds, got {v}");
                }
                autosave = Some(s);
            }
            "--ui-scale" => {
                let v = value("--ui-scale")?;
                let n: u32 = v.parse().with_context(|| format!("bad --ui-scale {v:?}"))?;
                if !(1..=16).contains(&n) {
                    bail!("--ui-scale must be in 1..=16, got {n}");
                }
                play.ui_scale = Some(n);
                ov.insert(SettingKey::UiScale);
            }
            "--frame-latency" => {
                let v = value("--frame-latency")?;
                play.frame_latency = match v.as_str() {
                    "1" => 1,
                    "2" => 2,
                    _ => bail!("--frame-latency must be 1 or 2, got {v:?}"),
                };
                play_flags.push("--frame-latency");
            }
            "--autopilot" => {
                play.autopilot = true;
                play_flags.push("--autopilot");
            }
            "--log-frame-times" => {
                play.log_frame_times = Some(value("--log-frame-times")?);
                play_flags.push("--log-frame-times");
            }
            "--log-warmup" => {
                let v = value("--log-warmup")?;
                let s: f64 = v
                    .parse()
                    .with_context(|| format!("bad --log-warmup {v:?}"))?;
                if !(s.is_finite() && s >= 0.0) {
                    bail!("--log-warmup must be a non-negative number");
                }
                log_warmup = Some(s);
            }
            "--log-seconds" => {
                let v = value("--log-seconds")?;
                let s: f64 = v
                    .parse()
                    .with_context(|| format!("bad --log-seconds {v:?}"))?;
                if !(s.is_finite() && s > 0.0) {
                    bail!("--log-seconds must be a positive number");
                }
                log_seconds = Some(s);
            }
            "--render-distance" => {
                let v = value("--render-distance")?;
                let n: u32 = v
                    .parse()
                    .with_context(|| format!("bad --render-distance {v:?}"))?;
                if !RENDER_DISTANCE_RANGE.contains(&n) {
                    bail!(
                        "--render-distance must be in {}..={} chunks, got {n}",
                        RENDER_DISTANCE_RANGE.start(),
                        RENDER_DISTANCE_RANGE.end()
                    );
                }
                radius = Some(n);
                ov.insert(SettingKey::RenderDistance);
            }
            "--fly-seconds" => {
                let v = value("--fly-seconds")?;
                let s: f64 = v
                    .parse()
                    .with_context(|| format!("bad --fly-seconds {v:?}"))?;
                if !(s.is_finite() && s > 0.0) {
                    bail!("--fly-seconds must be a positive number");
                }
                fly_seconds = Some(s);
            }
            other => bail!("unknown argument {other:?}\n{USAGE}"),
        }
    }

    if scene == Some(Scene::Phase1) && (seed.is_some() || radius.is_some()) {
        bail!("--seed and --render-distance don't apply to --scene phase1\n{USAGE}");
    }
    let world = WorldOpts {
        seed: seed.unwrap_or(crate::worldgen::DEFAULT_SEED),
        radius: radius.unwrap_or(DEFAULT_RENDER_DISTANCE),
        time,
        day_minutes: day_minutes.unwrap_or(DEFAULT_DAY_MINUTES),
        gfx,
        seed_given: seed.is_some(),
        day_minutes_given: day_minutes.is_some(),
        fov_deg: fov.unwrap_or(crate::user_settings::DEFAULT_FOV),
        overrides: ov,
    };
    if settings_path.is_some() && no_settings {
        bail!("--settings and --no-settings are exclusive\n{USAGE}");
    }
    if settings_path.is_some() && (screenshot.is_some() || bench || poses) {
        bail!("--settings only applies to playing and --script\n{USAGE}");
    }
    play.settings = match (&settings_path, no_settings) {
        (Some(p), _) => SettingsFile::Path(p.clone()),
        (None, true) => SettingsFile::Off,
        (None, false) => SettingsFile::Default,
    };
    if let Some(s) = autosave {
        if save.world.is_none() {
            bail!("--autosave needs --world\n{USAGE}");
        }
        save.autosave_s = s;
    }
    if save.world.is_some() && scene.is_some_and(|s| s != Scene::Stream) && screenshot.is_some() {
        bail!(
            "--world only applies to the streamed world (not --scene big/phase1 screenshots)\n{USAGE}"
        );
    }
    let modes = screenshot.is_some() as u32 + bench as u32 + poses as u32 + script.is_some() as u32;
    if modes > 1 {
        bail!("--screenshot, --script, --bench and --poses are exclusive\n{USAGE}");
    }
    let is_play = modes == 0;
    if let Some(flag) = play_flags.first()
        && !is_play
    {
        bail!("{flag} only applies to playing (no --screenshot/--script/--bench/--poses)\n{USAGE}");
    }
    if let Some(s) = log_seconds {
        if !is_play || !(play.autopilot || play.log_frame_times.is_some()) {
            bail!("--log-seconds needs --autopilot or --log-frame-times\n{USAGE}");
        }
        play.log_seconds = s;
    }
    if let Some(s) = log_warmup {
        if !is_play || !(play.autopilot || play.log_frame_times.is_some()) {
            bail!("--log-warmup needs --autopilot or --log-frame-times\n{USAGE}");
        }
        play.log_warmup = s;
    }
    if play.ui_scale.is_some() && !(is_play || script.is_some()) {
        bail!("--ui-scale only applies to playing and --script\n{USAGE}");
    }
    if frames.is_some() && !bench || fly_seconds.is_some() && !bench {
        bail!("--frames and --fly-seconds only apply to --bench\n{USAGE}");
    }
    if let Some(path) = screenshot {
        return Ok(Command::Screenshot {
            path,
            cam,
            scene: scene.unwrap_or(Scene::Stream),
            world,
            save,
        });
    }
    if cam.is_some() {
        bail!("--cam only applies to --screenshot (the bench uses fixed cameras)\n{USAGE}");
    }
    if let Some(path) = script {
        if scene.is_some() {
            bail!("--scene doesn't apply to --script\n{USAGE}");
        }
        return Ok(Command::Script {
            path,
            world,
            ui_scale: play.ui_scale,
            save,
            settings: settings_path,
        });
    }
    if bench {
        let scene = scene.unwrap_or(Scene::Big);
        if scene == Scene::Stream {
            bail!("--bench takes --scene big or phase1 (big includes the streaming fly-through)");
        }
        if save.world.is_some() && scene != Scene::Big {
            bail!("--world needs the big scene (its fly-throughs stream)\n{USAGE}");
        }
        return Ok(Command::Bench {
            frames: frames.unwrap_or(300),
            scene,
            world,
            fly_seconds: fly_seconds.unwrap_or(20.0),
            save,
        });
    }
    if scene.is_some() {
        bail!("--scene needs --screenshot or --bench\n{USAGE}");
    }
    if poses {
        if let Some(flag) = world_flags.first() {
            bail!("{flag} doesn't apply to --poses");
        }
        if radius.is_some() {
            bail!("--render-distance doesn't apply to --poses");
        }
        return Ok(Command::Poses { seed: world.seed });
    }
    Ok(Command::Play { world, play, save })
}

/// Parses `x,y,z,yaw_deg,pitch_deg`.
///
/// Rejects non-finite values (Rust's float parser accepts `nan` and `inf`)
/// and pitches of ±90° or beyond, where the view is degenerate or upside
/// down. Either would silently render an all-sky image and exit 0, which an
/// automated visual check could mistake for a renderer bug.
fn parse_cam(s: &str) -> anyhow::Result<CamPose> {
    // f64, so a pose at ±1,000,000 keeps its fractional digits.
    let v: Vec<f64> = s
        .split(',')
        .map(|p| p.trim().parse::<f64>())
        .collect::<Result<_, _>>()
        .with_context(|| format!("bad --cam {s:?}: expected x,y,z,yaw_deg,pitch_deg"))?;
    let [x, y, z, yaw_deg, pitch_deg] = v[..] else {
        bail!(
            "bad --cam {s:?}: expected 5 numbers x,y,z,yaw_deg,pitch_deg, got {}",
            v.len()
        );
    };
    if !v.iter().all(|c| c.is_finite()) {
        bail!("bad --cam {s:?}: every value must be a finite number");
    }
    if pitch_deg.abs() >= 90.0 {
        bail!("bad --cam {s:?}: pitch must be strictly between -90 and 90 degrees");
    }
    Ok(CamPose {
        pos: DVec3::new(x, y, z),
        yaw_deg: yaw_deg as f32,
        pitch_deg: pitch_deg as f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> anyhow::Result<Command> {
        let args: Vec<String> = s.split_whitespace().map(String::from).collect();
        parse(&args)
    }

    #[test]
    fn window_guard_fails_closed() {
        // A human in a terminal.
        assert!(window_allowed(false, true, false));
        // Agent shells: variables set, or no terminal, or both.
        assert!(!window_allowed(true, true, false));
        assert!(!window_allowed(false, false, false));
        assert!(!window_allowed(true, false, false));
        // The human's explicit override.
        assert!(window_allowed(false, false, true));
    }

    #[test]
    fn play_by_default() {
        assert_eq!(
            p("").unwrap(),
            Command::Play {
                world: WorldOpts::default(),
                play: PlayOpts::default(),
                save: SaveOpts::default(),
            }
        );
        assert_eq!(
            p("--seed 0x10 --render-distance 24").unwrap(),
            Command::Play {
                world: WorldOpts::with(16, 24),
                play: PlayOpts::default(),
                save: SaveOpts::default(),
            }
        );
    }

    #[test]
    fn play_options() {
        let Command::Play { play, .. } =
            p("--autopilot --log-frame-times f.csv --log-seconds 4 --log-warmup 1.5 --frame-latency 1 --ui-scale 3")
                .unwrap()
        else {
            panic!()
        };
        assert_eq!(
            play,
            PlayOpts {
                ui_scale: Some(3),
                frame_latency: 1,
                autopilot: true,
                log_frame_times: Some("f.csv".into()),
                log_seconds: 4.0,
                log_warmup: 1.5,
                ..PlayOpts::default()
            }
        );
        let Command::Play { play, world, .. } = p(
            "--vsync off --settings s.txt --shadows low --bloom off --bloom-strength 0.2 --fov 90",
        )
        .unwrap() else {
            panic!()
        };
        assert!(!play.vsync);
        assert_eq!(play.settings, SettingsFile::Path("s.txt".into()));
        assert_eq!(world.gfx.shadows, ShadowQuality::Low);
        assert!(!world.gfx.bloom);
        assert_eq!(world.gfx.bloom_strength, 0.2);
        assert_eq!(world.fov_deg, 90);
        for k in [
            SettingKey::Vsync,
            SettingKey::Shadows,
            SettingKey::Bloom,
            SettingKey::BloomStrength,
            SettingKey::Fov,
        ] {
            assert!(world.overrides.contains(k), "{k:?}");
        }
        assert!(!world.overrides.contains(SettingKey::Ao));
        let Command::Play { play, .. } = p("--no-settings").unwrap() else {
            panic!()
        };
        assert_eq!(play.settings, SettingsFile::Off);
        for bad in [
            "--shadows ultra",
            "--bloom maybe",
            "--bloom-strength 2",
            "--fov 20",
            "--fov 70.5",
            "--vsync sometimes",
            "--screenshot a.png --vsync off",
            "--screenshot a.png --settings s.txt",
            "--bench --no-settings",
            "--settings a --no-settings",
        ] {
            assert!(p(bad).is_err(), "{bad}");
        }
        let Command::Play { play, .. } = p("--log-frame-times x.csv").unwrap() else {
            panic!()
        };
        assert_eq!(play.log_seconds, DEFAULT_LOG_SECONDS);
    }

    #[test]
    fn script_forms() {
        assert_eq!(
            p("--script s.vxs --seed 7 --ui-scale 2").unwrap(),
            Command::Script {
                path: "s.vxs".into(),
                world: WorldOpts {
                    overrides: {
                        let mut o = Overrides::default();
                        o.insert(SettingKey::UiScale);
                        o
                    },
                    ..WorldOpts::with(7, DEFAULT_RENDER_DISTANCE)
                },
                ui_scale: Some(2),
                save: SaveOpts::default(),
                settings: None,
            }
        );
        let Command::Script { settings, .. } = p("--script s.vxs --settings /tmp/x.txt").unwrap()
        else {
            panic!()
        };
        assert_eq!(settings, Some("/tmp/x.txt".into()));
    }

    #[test]
    fn screenshot_forms() {
        assert_eq!(
            p("--screenshot a.png").unwrap(),
            Command::Screenshot {
                path: "a.png".into(),
                cam: None,
                scene: Scene::Stream,
                world: WorldOpts::default(),
                save: SaveOpts::default(),
            }
        );
        let Command::Screenshot { cam, scene, .. } =
            p("--screenshot a.png --cam -2.5,70,-3,45,-60 --scene phase1").unwrap()
        else {
            panic!()
        };
        assert_eq!(scene, Scene::Phase1);
        assert_eq!(
            cam,
            Some(CamPose {
                pos: DVec3::new(-2.5, 70.0, -3.0),
                yaw_deg: 45.0,
                pitch_deg: -60.0
            })
        );
        // Flag order doesn't matter.
        assert!(matches!(
            p("--scene big --screenshot b.png").unwrap(),
            Command::Screenshot {
                scene: Scene::Big,
                ..
            }
        ));
        let Command::Screenshot { world, .. } =
            p("--screenshot a.png --seed 12345 --render-distance 4").unwrap()
        else {
            panic!()
        };
        assert_eq!(world, WorldOpts::with(12345, 4));
    }

    /// Time and graphics flags, valid and not.
    #[test]
    fn time_and_graphics_flags() {
        let world = |s: &str| match p(s).unwrap() {
            Command::Screenshot { world, .. } | Command::Script { world, .. } => world,
            Command::Play { world, .. } | Command::Bench { world, .. } => world,
            Command::Poses { .. } => panic!(),
        };
        assert_eq!(
            world("--screenshot a.png --time 18:30").time,
            Some(12_500.0)
        );
        assert_eq!(world("--script s.vxs --time 13000").time, Some(13_000.0));
        assert_eq!(world("--bench --time 0").time, Some(0.0));
        assert_eq!(world("").time, None);
        let w = world("--no-ao --fast-leaves --brightness 1 --ambient 0.3 --day-minutes 5");
        assert_eq!(
            w.gfx,
            GraphicsSettings {
                ao: false,
                fancy_leaves: false,
                brightness: 1.0,
                ambient: 0.3,
                ..GraphicsSettings::default()
            }
        );
        assert_eq!(w.day_minutes, 5.0);
        let w = world("--no-greedy --lod 4 --draw-path gpu");
        assert!(!w.gfx.greedy);
        assert_eq!(w.gfx.lod_levels, 4);
        assert_eq!(w.gfx.draw_path, DrawPathChoice::Gpu);
        assert_eq!(world("--lod 0").gfx.lod_levels, 0);
        for bad in ["--lod 5", "--lod 1.5", "--lod", "--draw-path mdi"] {
            assert!(p(bad).is_err(), "{bad}");
        }
        for bad in [
            "--time 25:00",
            "--time -1",
            "--time",
            "--brightness 2",
            "--ambient 0.9",
            "--day-minutes 0",
            "--brightness nan",
            "--poses --time 12:00",
        ] {
            assert!(p(bad).is_err(), "{bad}");
        }
    }

    /// `--cam` keeps f64 digits far from the origin.
    #[test]
    fn cam_is_f64() {
        let Command::Screenshot { cam: Some(c), .. } =
            p("--screenshot a.png --cam 1000000.3,80,-1000000.7,0,0").unwrap()
        else {
            panic!()
        };
        assert_eq!(c.pos, DVec3::new(1_000_000.3, 80.0, -1_000_000.7));
    }

    #[test]
    fn cam_pitch_limits() {
        for ok in ["-89", "89.9", "0"] {
            let arg = format!("--screenshot a.png --cam 0,80,0,0,{ok}");
            assert!(p(&arg).is_ok(), "{ok}");
        }
    }

    #[test]
    fn bench_forms() {
        assert_eq!(
            p("--bench").unwrap(),
            Command::Bench {
                frames: 300,
                scene: Scene::Big,
                world: WorldOpts::default(),
                fly_seconds: 20.0,
                save: SaveOpts::default(),
            }
        );
        assert_eq!(
            p("--bench --frames 50 --scene phase1").unwrap(),
            Command::Bench {
                frames: 50,
                scene: Scene::Phase1,
                world: WorldOpts::default(),
                fly_seconds: 20.0,
                save: SaveOpts::default(),
            }
        );
        let Command::Bench {
            fly_seconds, world, ..
        } = p("--bench --fly-seconds 5.5 --render-distance 24").unwrap()
        else {
            panic!()
        };
        assert_eq!((fly_seconds, world.radius), (5.5, 24));
    }

    #[test]
    fn world_flags() {
        let save = |s: &str| match p(s).unwrap() {
            Command::Play { save, .. }
            | Command::Script { save, .. }
            | Command::Screenshot { save, .. }
            | Command::Bench { save, .. } => save,
            Command::Poses { .. } => panic!(),
        };
        let s = save("--world w --autosave 60");
        assert_eq!(s.world, Some("w".into()));
        assert_eq!(s.autosave_s, 60.0);
        assert_eq!(save("--world w --autosave 0").autosave_s, 0.0);
        assert_eq!(save("--script a.vxs --world d").world, Some("d".into()));
        assert_eq!(save("--screenshot a.png --world d").world, Some("d".into()));
        assert_eq!(save("--bench --world d").autosave_s, DEFAULT_AUTOSAVE_S);
        assert_eq!(save(""), SaveOpts::default());
        let Command::Play { world, .. } = p("--seed 5 --day-minutes 3").unwrap() else {
            panic!()
        };
        assert!(world.seed_given && world.day_minutes_given);
        let Command::Play { world, .. } = p("").unwrap() else {
            panic!()
        };
        assert!(!world.seed_given && !world.day_minutes_given);
        for bad in [
            "--autosave 60",
            "--world w --autosave 3",
            "--world w --autosave 4000",
            "--world w --autosave nan",
            "--world",
            "--poses --world w",
            "--bench --scene phase1 --world w",
            "--screenshot a.png --scene big --world w",
        ] {
            assert!(p(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn poses_and_seeds() {
        assert_eq!(
            p("--poses").unwrap(),
            Command::Poses {
                seed: crate::worldgen::DEFAULT_SEED
            }
        );
        assert_eq!(
            p("--poses --seed 18446744073709551615").unwrap(),
            Command::Poses { seed: u64::MAX }
        );
        assert_eq!(
            p("--poses --seed 0x5EED_0003").unwrap(),
            Command::Poses { seed: 0x5EED_0003 }
        );
    }

    #[test]
    fn errors() {
        for bad in [
            "--screenshot a.png --cam 1,2",
            "--screenshot a.png --cam 1,2,x,4,5",
            "--screenshot",
            "--bench --frames 0",
            "--bench --frames lots",
            "--scene mars --bench",
            "--wat",
            "--bench --screenshot a.png",
            "--frames 5",
            "--screenshot a.png --cam nan,80,0,0,-10",
            "--screenshot a.png --cam 0,inf,0,0,-10",
            "--screenshot a.png --cam 0,80,0,-inf,0",
            "--screenshot a.png --cam 0,80,0,0,90",
            "--screenshot a.png --cam -232,110,-232,45,120",
            "--seed -1",
            "--seed 0xZZ",
            "--render-distance 1",
            "--render-distance 3",
            "--render-distance 65",
            "--render-distance far",
            "--screenshot a.png --scene phase1 --seed 3",
            "--bench --scene phase1 --render-distance 8",
            "--bench --scene stream",
            "--screenshot a.png --fly-seconds 3",
            "--bench --fly-seconds 0",
            "--bench --fly-seconds -2",
            "--poses --bench",
            "--poses --render-distance 8",
            "--poses --cam 0,80,0,0,0",
            "--scene big",
            "--script a.vxs --screenshot b.png",
            "--script a.vxs --bench",
            "--script a.vxs --autopilot",
            "--script a.vxs --scene big",
            "--script a.vxs --cam 0,80,0,0,0",
            "--script",
            "--screenshot a.png --autopilot",
            "--bench --log-frame-times x.csv",
            "--log-seconds 5",
            "--autopilot --log-seconds 0",
            "--autopilot --log-seconds nan",
            "--log-warmup 1",
            "--autopilot --log-warmup -1",
            "--frame-latency 3",
            "--ui-scale 0",
            "--ui-scale 17",
            "--screenshot a.png --ui-scale 2",
        ] {
            assert!(p(bad).is_err(), "{bad}");
        }
    }
}
