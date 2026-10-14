//! Command-line parsing. Pure (no I/O) so every form is unit tested.

use anyhow::{Context, bail};
use glam::DVec3;

use crate::camera::CamPose;

pub const USAGE: &str = "\
usage:
  voxen [--seed N] [--render-distance N]                       play
  voxen --screenshot <path> [--cam x,y,z,yaw_deg,pitch_deg] [--scene stream|big|phase1]
        [--seed N] [--render-distance N]
  voxen --bench [--frames N] [--fly-seconds S] [--scene big|phase1] [--seed N] [--render-distance N]
  voxen --poses [--seed N]                                     print named --cam poses";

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
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WorldOpts {
    pub seed: u64,
    /// Horizontal mesh radius in chunks.
    pub radius: u32,
}

impl Default for WorldOpts {
    fn default() -> Self {
        Self {
            seed: crate::worldgen::DEFAULT_SEED,
            radius: DEFAULT_RENDER_DISTANCE,
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
pub enum Command {
    Play {
        world: WorldOpts,
    },
    Screenshot {
        path: String,
        cam: Option<CamPose>,
        scene: Scene,
        world: WorldOpts,
    },
    Bench {
        frames: u32,
        scene: Scene,
        world: WorldOpts,
        /// Simulated seconds per fly-through speed.
        fly_seconds: f64,
    },
    Poses {
        seed: u64,
    },
}

/// Parses a `u64` in decimal or `0x` hex.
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
    };
    let modes = screenshot.is_some() as u32 + bench as u32 + poses as u32;
    if modes > 1 {
        bail!("--screenshot, --bench and --poses are exclusive\n{USAGE}");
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
        });
    }
    if cam.is_some() {
        bail!("--cam only applies to --screenshot (the bench uses fixed cameras)\n{USAGE}");
    }
    if bench {
        let scene = scene.unwrap_or(Scene::Big);
        if scene == Scene::Stream {
            bail!("--bench takes --scene big or phase1 (big includes the streaming fly-through)");
        }
        return Ok(Command::Bench {
            frames: frames.unwrap_or(300),
            scene,
            world,
            fly_seconds: fly_seconds.unwrap_or(20.0),
        });
    }
    if scene.is_some() {
        bail!("--scene needs --screenshot or --bench\n{USAGE}");
    }
    if poses {
        if radius.is_some() {
            bail!("--render-distance doesn't apply to --poses");
        }
        return Ok(Command::Poses { seed: world.seed });
    }
    Ok(Command::Play { world })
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
    fn play_by_default() {
        assert_eq!(
            p("").unwrap(),
            Command::Play {
                world: WorldOpts::default()
            }
        );
        assert_eq!(
            p("--seed 0x10 --render-distance 24").unwrap(),
            Command::Play {
                world: WorldOpts {
                    seed: 16,
                    radius: 24
                }
            }
        );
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
        assert_eq!(
            world,
            WorldOpts {
                seed: 12345,
                radius: 4
            }
        );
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
            }
        );
        assert_eq!(
            p("--bench --frames 50 --scene phase1").unwrap(),
            Command::Bench {
                frames: 50,
                scene: Scene::Phase1,
                world: WorldOpts::default(),
                fly_seconds: 20.0,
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
        ] {
            assert!(p(bad).is_err(), "{bad}");
        }
    }
}
