//! Command-line parsing. Pure (no I/O) so every form is unit tested.

use anyhow::{Context, bail};
use glam::Vec3;

use crate::camera::CamPose;

pub const USAGE: &str = "\
usage:
  voxen                                    play
  voxen --screenshot <path> [--cam x,y,z,yaw_deg,pitch_deg] [--scene big|phase1]
  voxen --bench [--frames N] [--scene big|phase1]";

/// Which test world to build.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Scene {
    /// The 512×128×512 chunked terrain.
    #[default]
    Big,
    /// The small Phase 1 scene, for visual regression against Phase 1.
    Phase1,
}

#[derive(Clone, PartialEq, Debug)]
pub enum Command {
    Play,
    Screenshot {
        path: String,
        cam: Option<CamPose>,
        scene: Scene,
    },
    Bench {
        frames: u32,
        scene: Scene,
    },
}

/// Parses the arguments *after* the program name.
pub fn parse(args: &[String]) -> anyhow::Result<Command> {
    let mut screenshot: Option<String> = None;
    let mut bench = false;
    let mut cam = None;
    let mut scene = None;
    let mut frames = None;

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
            "--cam" => cam = Some(parse_cam(&value("--cam")?)?),
            "--scene" => {
                scene = Some(match value("--scene")?.as_str() {
                    "big" => Scene::Big,
                    "phase1" => Scene::Phase1,
                    other => bail!("unknown scene {other:?} (expected big or phase1)\n{USAGE}"),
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
            other => bail!("unknown argument {other:?}\n{USAGE}"),
        }
    }

    let scene = scene.unwrap_or_default();
    match (screenshot, bench) {
        (Some(_), true) => bail!("--screenshot and --bench are exclusive\n{USAGE}"),
        (Some(path), false) => {
            if frames.is_some() {
                bail!("--frames only applies to --bench\n{USAGE}");
            }
            Ok(Command::Screenshot { path, cam, scene })
        }
        (None, true) => {
            if cam.is_some() {
                bail!("--cam only applies to --screenshot (the bench uses fixed cameras)\n{USAGE}");
            }
            Ok(Command::Bench {
                frames: frames.unwrap_or(300),
                scene,
            })
        }
        (None, false) => {
            if cam.is_some() || frames.is_some() || args.iter().any(|a| a == "--scene") {
                bail!("--cam, --scene and --frames need --screenshot or --bench\n{USAGE}");
            }
            Ok(Command::Play)
        }
    }
}

/// Parses `x,y,z,yaw_deg,pitch_deg`.
///
/// Rejects non-finite values (Rust's float parser accepts `nan` and `inf`)
/// and pitches of ±90° or beyond, where the view is degenerate or upside
/// down. Either would silently render an all-sky image and exit 0, which an
/// automated visual check could mistake for a renderer bug.
fn parse_cam(s: &str) -> anyhow::Result<CamPose> {
    let v: Vec<f32> = s
        .split(',')
        .map(|p| p.trim().parse::<f32>())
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
        pos: Vec3::new(x, y, z),
        yaw_deg,
        pitch_deg,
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
        assert_eq!(p("").unwrap(), Command::Play);
    }

    #[test]
    fn screenshot_forms() {
        assert_eq!(
            p("--screenshot a.png").unwrap(),
            Command::Screenshot {
                path: "a.png".into(),
                cam: None,
                scene: Scene::Big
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
                pos: Vec3::new(-2.5, 70.0, -3.0),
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
                scene: Scene::Big
            }
        );
        assert_eq!(
            p("--bench --frames 50 --scene phase1").unwrap(),
            Command::Bench {
                frames: 50,
                scene: Scene::Phase1
            }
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
        ] {
            assert!(p(bad).is_err(), "{bad}");
        }
    }
}
