//! Frame timing: a ring of recent frame times for the F3 overlay, and the
//! `--log-frame-times` CSV with its percentile summary and hitch attribution.
//! Pure; `app.rs` measures and feeds it. See `docs/design/phase4-player.md` §8.

use std::collections::VecDeque;
use std::fmt::Write as _;

/// One windowed frame. Times in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameSample {
    /// Seconds since logging started.
    pub t: f64,
    /// Acquire-return to acquire-return: the presented cadence proxy.
    pub interval_ms: f64,
    /// Time blocked in `get_current_texture` (vsync back-pressure, not a
    /// hitch by itself).
    pub acquire_ms: f64,
    pub sim_ms: f64,
    pub ticks: u32,
    pub edit_ms: f64,
    pub stream_ms: f64,
    /// Building the UI batch.
    pub ui_ms: f64,
    /// World and UI pass recording, `encoder.finish`.
    pub record_ms: f64,
    /// `queue.submit` + present.
    pub submit_ms: f64,
    /// World pass GPU time (timestamp queries), about 2 frames late.
    pub gpu_ms: Option<f64>,
    pub upload_bytes: u64,
    pub meshes_applied: u32,
    pub pending: u32,
    pub in_flight: u32,
    /// Phase 6b: shadow cascades' and post-processing's (bloom + tonemap)
    /// GPU time, from the same timestamp block as `gpu_ms`.
    pub shadow_gpu_ms: Option<f64>,
    pub post_gpu_ms: Option<f64>,
}

/// The CSV header, exactly.
pub const CSV_HEADER: &str = "frame,t,interval_ms,acquire_ms,sim_ms,ticks,edit_ms,stream_ms,ui_ms,record_ms,submit_ms,gpu_ms,upload_bytes,meshes_applied,pending,in_flight,shadow_gpu_ms,post_gpu_ms";

impl FrameSample {
    /// CPU work on the frame thread (everything but the acquire wait).
    pub fn cpu_ms(&self) -> f64 {
        self.sim_ms + self.edit_ms + self.stream_ms + self.ui_ms + self.record_ms + self.submit_ms
    }

    /// One CSV line (no newline); an unknown GPU time is an empty field.
    pub fn csv_line(&self, frame: u64) -> String {
        let opt = |v: Option<f64>| v.map_or(String::new(), |g| format!("{g:.3}"));
        let (gpu, shadow, post) = (
            opt(self.gpu_ms),
            opt(self.shadow_gpu_ms),
            opt(self.post_gpu_ms),
        );
        format!(
            "{frame},{:.4},{:.3},{:.3},{:.3},{},{:.3},{:.3},{:.3},{:.3},{:.3},{gpu},{},{},{},{},{shadow},{post}",
            self.t,
            self.interval_ms,
            self.acquire_ms,
            self.sim_ms,
            self.ticks,
            self.edit_ms,
            self.stream_ms,
            self.ui_ms,
            self.record_ms,
            self.submit_ms,
            self.upload_bytes,
            self.meshes_applied,
            self.pending,
            self.in_flight
        )
    }

    /// Named components, largest first: what a hitch was spent on.
    pub fn components(&self) -> Vec<(&'static str, f64)> {
        let mut v = vec![
            ("acquire", self.acquire_ms),
            ("sim", self.sim_ms),
            ("edit", self.edit_ms),
            ("stream", self.stream_ms),
            ("ui", self.ui_ms),
            ("record", self.record_ms),
            ("submit", self.submit_ms),
        ];
        if let Some(g) = self.gpu_ms {
            v.push(("gpu", g));
        }
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }
}

/// The last [`FrameRing::CAP`] frame times: the F3 graph and its 1 s stats.
#[derive(Default)]
pub struct FrameRing {
    /// (seconds since start, frame time ms), oldest first.
    samples: VecDeque<(f64, f64)>,
}

impl FrameRing {
    pub const CAP: usize = 240;

    pub fn push(&mut self, t: f64, ms: f64) {
        if self.samples.len() == Self::CAP {
            self.samples.pop_front();
        }
        self.samples.push_back((t, ms));
    }

    /// (fps, avg ms, max ms) over the frames of the last second.
    pub fn last_second(&self) -> (f64, f64, f64) {
        let Some(&(now, _)) = self.samples.back() else {
            return (0.0, 0.0, 0.0);
        };
        let (mut n, mut sum, mut max) = (0usize, 0.0, 0.0f64);
        for &(t, ms) in self.samples.iter().rev() {
            if now - t >= 1.0 {
                break;
            }
            n += 1;
            sum += ms;
            max = max.max(ms);
        }
        let avg = sum / n.max(1) as f64;
        (if avg > 0.0 { 1000.0 / avg } else { 0.0 }, avg, max)
    }

    /// The latest `n` frame times, oldest first.
    pub fn latest(&self, n: usize) -> impl Iterator<Item = f64> + '_ {
        let skip = self.samples.len().saturating_sub(n);
        self.samples.iter().skip(skip).map(|s| s.1)
    }
}

fn pick(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() as f64 * pct / 100.0) as usize).min(sorted.len() - 1);
    sorted[i]
}

fn sorted(v: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut v: Vec<f64> = v.collect();
    v.sort_by(f64::total_cmp);
    v
}

/// The `key: value` summary of a log (plus a `FRAMES_JSON {...}` line), with
/// the 10 worst intervals and their dominant components. `period_ms` is the
/// display refresh period.
pub fn summarize(samples: &[FrameSample], period_ms: f64) -> String {
    let mut out = String::new();
    let mut json = Vec::new();
    let mut kv = |out: &mut String, k: &str, v: f64| {
        let _ = writeln!(out, "{k}: {v:.3}");
        json.push(format!("\"{k}\":{v:.4}"));
    };
    let n = samples.len();
    kv(&mut out, "frames", n as f64);
    kv(&mut out, "period_ms", period_ms);
    let iv = sorted(samples.iter().map(|s| s.interval_ms));
    for (k, p) in [("p50", 50.0), ("p95", 95.0), ("p99", 99.0)] {
        kv(&mut out, &format!("interval.{k}"), pick(&iv, p));
    }
    kv(&mut out, "interval.max", iv.last().copied().unwrap_or(0.0));
    let over = samples
        .iter()
        .filter(|s| s.interval_ms > 1.5 * period_ms)
        .count();
    kv(&mut out, "over_1_5_period", over as f64);
    kv(
        &mut out,
        "over_1_5_period_pct",
        100.0 * over as f64 / n.max(1) as f64,
    );
    let cpu = sorted(samples.iter().map(FrameSample::cpu_ms));
    kv(&mut out, "cpu.p50", pick(&cpu, 50.0));
    kv(&mut out, "cpu.p99", pick(&cpu, 99.0));
    kv(&mut out, "cpu.max", cpu.last().copied().unwrap_or(0.0));
    let gpu = sorted(samples.iter().filter_map(|s| s.gpu_ms));
    if !gpu.is_empty() {
        kv(
            &mut out,
            "gpu.avg",
            gpu.iter().sum::<f64>() / gpu.len() as f64,
        );
        kv(&mut out, "gpu.p99", pick(&gpu, 99.0));
        kv(&mut out, "gpu.max", *gpu.last().unwrap());
    }
    for (name, v) in [
        (
            "shadow_gpu",
            sorted(samples.iter().filter_map(|s| s.shadow_gpu_ms)),
        ),
        (
            "post_gpu",
            sorted(samples.iter().filter_map(|s| s.post_gpu_ms)),
        ),
    ] {
        if !v.is_empty() {
            kv(
                &mut out,
                &format!("{name}.avg"),
                v.iter().sum::<f64>() / v.len() as f64,
            );
            kv(&mut out, &format!("{name}.p99"), pick(&v, 99.0));
        }
    }
    let acq = sorted(samples.iter().map(|s| s.acquire_ms));
    kv(&mut out, "acquire.p50", pick(&acq, 50.0));
    let edits = sorted(samples.iter().map(|s| s.edit_ms).filter(|&e| e > 0.0));
    if !edits.is_empty() {
        kv(&mut out, "edit.max", *edits.last().unwrap());
    }
    let _ = writeln!(out, "FRAMES_JSON {{{}}}", json.join(","));

    // The 10 worst intervals, with what each frame spent its time on.
    let mut worst: Vec<(usize, &FrameSample)> = samples.iter().enumerate().collect();
    worst.sort_by(|a, b| b.1.interval_ms.total_cmp(&a.1.interval_ms));
    for (i, s) in worst.into_iter().take(10) {
        let parts: Vec<String> = s
            .components()
            .into_iter()
            .filter(|c| c.1 >= 0.05)
            .map(|(k, v)| format!("{k} {v:.1}"))
            .collect();
        let _ = writeln!(
            out,
            "hitch: frame {i} t={:.2} interval {:.1} ms; {}",
            s.t,
            s.interval_ms,
            parts.join(", ")
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(t: f64, interval: f64) -> FrameSample {
        FrameSample {
            t,
            interval_ms: interval,
            acquire_ms: interval - 2.0,
            sim_ms: 0.1,
            stream_ms: 0.4,
            record_ms: 0.5,
            submit_ms: 0.2,
            ..Default::default()
        }
    }

    #[test]
    fn csv_format() {
        assert_eq!(CSV_HEADER.split(',').count(), 18);
        let s = FrameSample {
            gpu_ms: Some(1.25),
            ticks: 1,
            upload_bytes: 4096,
            ..sample(1.5, 16.7)
        };
        let line = s.csv_line(7);
        assert_eq!(line.split(',').count(), 18);
        assert!(
            line.starts_with("7,1.5000,16.700,14.700,0.100,1,"),
            "{line}"
        );
        assert!(line.contains(",1.250,4096,"));
        let none = sample(0.0, 16.7).csv_line(0);
        assert!(none.contains(",,0,0,0,0,,"), "{none}");
    }

    #[test]
    fn summary_percentiles_and_hitches() {
        // 100 frames at 16.7 ms and one 41.3 ms hitch spent acquiring.
        let mut v: Vec<FrameSample> = (0..100).map(|i| sample(i as f64 / 60.0, 16.7)).collect();
        v.push(FrameSample {
            acquire_ms: 38.9,
            ..sample(1.7, 41.3)
        });
        let s = summarize(&v, 16.667);
        assert!(s.contains("frames: 101.000"));
        assert!(s.contains("interval.p50: 16.700"));
        assert!(s.contains("interval.max: 41.300"));
        assert!(s.contains("over_1_5_period: 1.000"));
        assert!(s.contains("cpu.p99: 1.200"), "{s}");
        assert!(s.contains("FRAMES_JSON {\"frames\":101.0000"));
        let first = s.lines().find(|l| l.starts_with("hitch:")).unwrap();
        assert!(
            first.starts_with("hitch: frame 100 t=1.70 interval 41.3 ms; acquire 38.9, record 0.5"),
            "{first}"
        );
    }

    #[test]
    fn ring_stats() {
        let mut r = FrameRing::default();
        assert_eq!(r.last_second(), (0.0, 0.0, 0.0));
        // 128 frames per second (exact binary times).
        for i in 0..300 {
            r.push(i as f64 / 128.0, if i == 299 { 30.0 } else { 10.0 });
        }
        assert_eq!(r.latest(1000).count(), FrameRing::CAP);
        let (fps, avg, max) = r.last_second();
        assert_eq!(max, 30.0);
        assert!((avg - 10.15625).abs() < 1e-9, "{avg}");
        assert!((fps - 1000.0 / 10.15625).abs() < 1e-6);
        assert_eq!(r.latest(2).collect::<Vec<_>>(), [10.0, 30.0]);
    }
}
