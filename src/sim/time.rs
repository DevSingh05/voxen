//! Time of day, in Minecraft ticks: 24,000 per day, 0 = 06:00 (sunrise),
//! 6,000 = noon, 18,000 = midnight. Part of the simulation (a server will
//! own and broadcast it); GPU-free. The renderer turns it into sky colours
//! and the sky-light level (`atmosphere::SkyState`), so changing the time
//! never remeshes. See `docs/design/phase5a-lighting.md` §11.

use anyhow::{Context, bail};

/// Day ticks per day.
pub const DAY_TICKS: f64 = 24_000.0;
/// Day ticks per hour.
pub const HOUR_TICKS: f64 = 1_000.0;
/// Default real-time length of a day.
pub const DEFAULT_DAY_MINUTES: f64 = 20.0;
/// Accepted `--day-minutes`.
pub const DAY_MINUTES_RANGE: std::ops::RangeInclusive<f64> = 1.0..=1440.0;
/// Where play starts: 07:00, just after sunrise.
pub const PLAY_START: f64 = 1_000.0;
/// Where headless runs start (paused): noon, so regression output is stable.
pub const HEADLESS_START: f64 = 6_000.0;

/// The day clock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DayClock {
    /// Day ticks since day 0 06:00 (fractional when the rate isn't 1).
    pub ticks: f64,
    /// Day ticks per 20 Hz sim tick: 1.0 for a 20-minute day.
    pub rate: f64,
    pub paused: bool,
}

impl DayClock {
    pub fn new(start: f64, day_minutes: f64) -> Self {
        Self {
            ticks: start.max(0.0),
            rate: rate_for(day_minutes),
            paused: false,
        }
    }

    /// One sim tick.
    pub fn tick(&mut self) {
        if !self.paused {
            self.ticks += self.rate;
        }
    }

    /// Ticks into the current day, 0..24,000.
    pub fn time_of_day(&self) -> f64 {
        self.ticks.rem_euclid(DAY_TICKS)
    }

    /// Days since day 0.
    pub fn day(&self) -> u64 {
        (self.ticks / DAY_TICKS).floor() as u64
    }

    /// The time to render at, `alpha` of the way to the next tick, so the
    /// sun moves smoothly between ticks.
    pub fn at(&self, alpha: f64) -> f64 {
        if self.paused {
            self.ticks
        } else {
            self.ticks + self.rate * alpha
        }
    }

    /// Moves the time by `h` hours (F6), never before day 0 06:00.
    pub fn skip_hours(&mut self, h: i32) {
        self.ticks = (self.ticks + h as f64 * HOUR_TICKS).max(0.0);
    }

    /// Sets the time of day, keeping the day count.
    pub fn set_time_of_day(&mut self, t: f64) {
        self.ticks = self.day() as f64 * DAY_TICKS + t.rem_euclid(DAY_TICKS);
    }
}

/// Day ticks per sim tick for a day lasting `day_minutes` real minutes.
pub fn rate_for(day_minutes: f64) -> f64 {
    DAY_TICKS / (day_minutes * 60.0 * crate::sim::clock::TICK_HZ as f64)
}

/// Parses `--time` and the script's `time`: day ticks `0..=24000`, or a
/// clock time `hh:mm` (00:00-23:59).
pub fn parse_time(s: &str) -> anyhow::Result<f64> {
    if let Some((h, m)) = s.split_once(':') {
        let h: u32 = h.parse().with_context(|| format!("bad hour in {s:?}"))?;
        let m: u32 = m.parse().with_context(|| format!("bad minute in {s:?}"))?;
        if h > 23 || m > 59 {
            bail!("time {s:?} must be within 00:00..23:59");
        }
        let hours = (h as i64 - 6).rem_euclid(24) as f64;
        return Ok(hours * HOUR_TICKS + (m as f64 * HOUR_TICKS / 60.0).round());
    }
    let t: f64 = s
        .parse()
        .ok()
        .filter(|t: &f64| t.is_finite())
        .with_context(|| format!("bad time {s:?}: expected 0-24000 or hh:mm"))?;
    if !(0.0..=DAY_TICKS).contains(&t) {
        bail!("time {s:?} must be within 0..=24000 (or hh:mm)");
    }
    Ok(t)
}

/// `hh:mm` of a time in day ticks.
pub fn format_time(t: f64) -> String {
    let minutes =
        ((t.rem_euclid(DAY_TICKS) * 60.0 / HOUR_TICKS).round() as i64 + 6 * 60) % (24 * 60);
    format!("{:02}:{:02}", minutes / 60, minutes % 60)
}

/// Minecraft's celestial angle in turns: 0 at noon, 0.5 at midnight, with
/// days a little longer than nights (the cosine ease).
pub fn celestial_angle(t: f64) -> f64 {
    let f = (t / DAY_TICKS - 0.25).rem_euclid(1.0);
    f + ((1.0 - ((std::f64::consts::PI * f).cos() + 1.0) / 2.0) - f) / 3.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_format() {
        for (s, t) in [
            ("06:00", 0.0),
            ("12:00", 6000.0),
            ("18:00", 12000.0),
            ("00:00", 18000.0),
            ("05:59", 23983.0),
            ("24000", 24000.0),
            ("13000", 13000.0),
            ("18:30", 12500.0),
        ] {
            assert_eq!(parse_time(s).unwrap(), t, "{s}");
        }
        for bad in ["25:00", "-1", "24001", "12:60", "noon", "1e400", "NaN"] {
            assert!(parse_time(bad).is_err(), "{bad}");
        }
        for s in ["06:00", "12:00", "18:30", "00:00", "05:59", "23:15"] {
            assert_eq!(format_time(parse_time(s).unwrap()), s);
        }
    }

    #[test]
    fn clock() {
        let mut c = DayClock::new(1000.0, 20.0);
        assert_eq!(c.rate, 1.0, "20-minute day: one day tick per sim tick");
        c.tick();
        assert_eq!(c.ticks, 1001.0);
        assert_eq!(c.at(0.5), 1001.5);
        c.paused = true;
        c.tick();
        assert_eq!((c.ticks, c.at(0.5)), (1001.0, 1001.0));
        c.skip_hours(-2);
        assert_eq!(c.ticks, 0.0, "clamped at day 0");
        c.skip_hours(30);
        assert_eq!((c.day(), c.time_of_day()), (1, 6000.0));
        c.set_time_of_day(18000.0);
        assert_eq!((c.day(), c.time_of_day()), (1, 18000.0));
        assert_eq!(DayClock::new(0.0, 10.0).rate, 2.0);
    }

    #[test]
    fn celestial() {
        assert!((celestial_angle(6000.0)).abs() < 1e-12);
        assert!((celestial_angle(18000.0) - 0.5).abs() < 1e-12);
        // Monotonic over a day.
        let mut last = celestial_angle(6000.0);
        for i in 1..240 {
            let a = celestial_angle(6000.0 + i as f64 * 100.0).rem_euclid(1.0);
            let a = if a < last - 0.5 { a + 1.0 } else { a };
            assert!(a > last, "{i}");
            last = a;
        }
    }
}
