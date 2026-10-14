//! Fixed-timestep clock ("Fix Your Timestep"): the simulation advances in
//! 50 ms ticks whatever the frame rate, and rendering interpolates between
//! the last two ticks with [`FixedClock::alpha`].

/// Ticks per second. Every movement constant is per tick at 20 Hz
/// (Minecraft's rate), so they are used unchanged.
pub const TICK_HZ: u32 = 20;
pub const TICK: f64 = 1.0 / TICK_HZ as f64;
/// Longest frame the clock accepts; a longer stall (window drag, breakpoint)
/// is slowed down instead of fast-forwarded.
pub const MAX_FRAME: f64 = 0.25;
/// Ticks per frame at most; the rest of the backlog is dropped.
pub const MAX_TICKS_PER_FRAME: u32 = 5;

#[derive(Clone, Copy, Debug, Default)]
pub struct FixedClock {
    acc: f64,
}

impl FixedClock {
    /// Adds a frame's `dt` (seconds) and returns how many ticks to run now.
    pub fn advance(&mut self, dt: f64) -> u32 {
        self.acc += dt.clamp(0.0, MAX_FRAME);
        let due = (self.acc / TICK).floor();
        let n = (due as u32).min(MAX_TICKS_PER_FRAME);
        self.acc -= n as f64 * TICK;
        if due as u32 > MAX_TICKS_PER_FRAME {
            // Drop the backlog, keeping alpha below 1.
            self.acc = self.acc.min(TICK - f64::EPSILON);
        }
        // Float residue from `acc -= n·TICK` must not go negative.
        self.acc = self.acc.max(0.0);
        n
    }

    /// Interpolation factor in [0, 1] between the previous and current tick.
    pub fn alpha(&self) -> f64 {
        (self.acc / TICK).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixty_hz_frames_give_twenty_ticks_a_second() {
        let mut c = FixedClock::default();
        let ticks: u32 = (0..1000).map(|_| c.advance(1.0 / 60.0)).sum();
        // 1000 frames = 16.67 s → 333 ticks (± float rounding of the last).
        assert!((332..=334).contains(&ticks), "{ticks}");
        for _ in 0..600 {
            c.advance(1.0 / 60.0);
            assert!((0.0..1.0).contains(&c.alpha()));
        }
    }

    #[test]
    fn stalls_are_capped() {
        let mut c = FixedClock::default();
        assert_eq!(c.advance(1.0), MAX_TICKS_PER_FRAME);
        assert!(c.alpha() < 1.0);
        assert_eq!(c.advance(0.0), 0, "the backlog was dropped");
        assert_eq!(c.advance(-1.0), 0, "negative dt is ignored");
    }

    #[test]
    fn high_refresh_rates_tick_evenly() {
        let mut c = FixedClock::default();
        let ticks: u32 = (0..2400).map(|_| c.advance(1.0 / 240.0)).sum();
        assert!((199..=201).contains(&ticks), "{ticks}");
    }
}
