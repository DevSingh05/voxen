//! `--autopilot`: a fixed, deterministic 30 s flight used to measure real
//! windowed frame times (`--log-frame-times`). Pure: the pose is a function
//! of the tick, so every run flies exactly the same path and makes the same
//! edits. See `docs/design/phase4-player.md` §8.3.

use glam::DVec3;

use crate::sim::clock::TICK;

/// Length of the full run.
pub const SECONDS: f64 = 30.0;
/// Speed segments (blocks/s), 10 s each: fly, fly sprint, turbo.
pub const SPEEDS: [f64; 3] = [10.9, 21.8, 109.0];
/// Ticks between autopilot edits (break, then restore 10 ticks later).
pub const EDIT_EVERY: u64 = 10;

/// Where the autopilot is at a tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoPose {
    pub feet: DVec3,
    /// Radians.
    pub yaw: f32,
    pub pitch: f32,
}

/// One scheduled edit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoEdit {
    /// Break the top solid block of the column under the player.
    Break,
    /// Put the last broken block back.
    Restore,
}

/// Speed (blocks/s) at time `t` seconds.
pub fn speed_at(t: f64) -> f64 {
    SPEEDS[((t / 10.0) as usize).min(SPEEDS.len() - 1)]
}

/// Heading (radians) at time `t`: 30° ± 25°, weaving with a 10 s period.
pub fn yaw_at(t: f64) -> f64 {
    (30.0 + 25.0 * (std::f64::consts::TAU * t / 10.0).sin()).to_radians()
}

/// The pose at `tick` for a flight starting above `spawn` (feet) at
/// `min(spawn_h + 40, 240)`. Positions are the per-tick sum of the velocity
/// (exact and deterministic; the weave has no elementary closed form).
pub fn autopilot_pose(tick: u64, spawn: DVec3, spawn_h: i32) -> AutoPose {
    let y = ((spawn_h + 40).min(240)) as f64;
    let mut p = DVec3::new(spawn.x, y, spawn.z);
    for k in 0..tick {
        let t = k as f64 * TICK;
        let (s, c) = yaw_at(t).sin_cos();
        p += DVec3::new(c, 0.0, s) * speed_at(t) * TICK;
    }
    let t = tick as f64 * TICK;
    AutoPose {
        feet: p,
        yaw: yaw_at(t) as f32,
        pitch: (-20f32).to_radians(),
    }
}

/// The edit due at `tick`, if any: a break every 20 ticks, its restore 10
/// ticks later.
pub fn autopilot_edit(tick: u64) -> Option<AutoEdit> {
    if tick == 0 || !tick.is_multiple_of(EDIT_EVERY) {
        return None;
    }
    Some(if (tick / EDIT_EVERY) % 2 == 1 {
        AutoEdit::Break
    } else {
        AutoEdit::Restore
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_is_deterministic_and_paced() {
        let s = DVec3::new(0.5, 70.0, 0.5);
        let a = autopilot_pose(150, s, 66);
        assert_eq!(a, autopilot_pose(150, s, 66));
        assert_eq!(a.feet.y, 106.0);
        assert_eq!(autopilot_pose(0, s, 230).feet.y, 240.0, "capped");
        // Path length per segment matches its speed (the weave makes the
        // straight-line distance shorter).
        let d = |t0: u64, t1: u64| {
            (t0..t1)
                .map(|t| {
                    (autopilot_pose(t + 1, s, 66).feet - autopilot_pose(t, s, 66).feet).length()
                })
                .sum::<f64>()
        };
        assert!((d(0, 200) - 109.0).abs() < 1.0, "{}", d(0, 200));
        assert!((d(200, 400) - 218.0).abs() < 2.0);
        assert!((d(400, 600) - 1090.0).abs() < 10.0);
        // Heading stays within 30° ± 25°.
        for t in 0..600 {
            let y = autopilot_pose(t, s, 66).yaw.to_degrees();
            assert!((4.9..=55.1).contains(&y), "{y}");
        }
    }

    #[test]
    fn edit_schedule() {
        let e: Vec<_> = (0..45)
            .filter_map(|t| autopilot_edit(t).map(|e| (t, e)))
            .collect();
        assert_eq!(
            e,
            [
                (10, AutoEdit::Break),
                (20, AutoEdit::Restore),
                (30, AutoEdit::Break),
                (40, AutoEdit::Restore)
            ]
        );
        assert_eq!((SECONDS / TICK).round(), 600.0);
    }
}
