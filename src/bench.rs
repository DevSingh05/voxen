//! `--bench`: headless world build, meshing, upload and rendering benchmark.
//!
//! Prints `key: value` lines, then one `BENCH_JSON {...}` line with the same
//! data so runs can be diffed by scripts. Only `--release` numbers mean
//! anything. See AGENTS.md and `docs/design/phase2-chunks.md` §12.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::time::{Duration, Instant};

use glam::IVec3;

use crate::block::Block;
use crate::camera::{CamPose, Camera};
use crate::cli::Scene;
use crate::headless::{FORMAT, Gpu, OffscreenTarget, build_scene, default_pose, upload_world};
use crate::mesh::{MeshScratch, remesh};
use crate::noise::hash32;
use crate::parallel::thread_count;
use crate::renderer::Renderer;
use crate::world::World;
use crate::worldgen::bench_cameras;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const WARMUP_FRAMES: u32 = 30;
const EDITS: u32 = 200;
/// Bytes per face in the Phase 1 format: 4 × 28-byte vertices + 6 u32 indices.
const PHASE1_BYTES_PER_FACE: u64 = 4 * 28 + 6 * 4;

/// Ordered report: printed as `key: value` lines and as one JSON object.
#[derive(Default)]
struct Report {
    entries: Vec<(String, String, String)>, // key, human text, JSON literal
}

impl Report {
    fn text(&mut self, key: &str, v: &str) {
        let json = format!("\"{}\"", v.replace('\\', "\\\\").replace('"', "\\\""));
        self.entries.push((key.into(), v.into(), json));
    }

    fn int(&mut self, key: &str, v: u64) {
        self.entries
            .push((key.into(), v.to_string(), v.to_string()));
    }

    fn float(&mut self, key: &str, v: f64) {
        self.entries
            .push((key.into(), format!("{v:.2}"), format!("{v:.4}")));
    }

    fn ms(&mut self, key: &str, d: Duration) {
        let ms = d.as_secs_f64() * 1e3;
        self.entries
            .push((format!("{key}_ms"), format!("{ms:.3}"), format!("{ms:.4}")));
    }

    fn stats(&mut self, key: &str, samples: &mut [Duration]) {
        if samples.is_empty() {
            self.text(key, "n/a");
            return;
        }
        let s = Summary::of(samples);
        self.ms(&format!("{key}.avg"), s.avg);
        self.ms(&format!("{key}.p50"), s.p50);
        self.ms(&format!("{key}.p99"), s.p99);
    }

    fn print(&self) {
        for (k, human, _) in &self.entries {
            println!("{k}: {human}");
        }
        let mut json = String::from("{");
        for (i, (k, _, v)) in self.entries.iter().enumerate() {
            let sep = if i == 0 { "" } else { "," };
            let _ = write!(json, "{sep}\"{k}\":{v}");
        }
        json.push('}');
        println!("BENCH_JSON {json}");
    }
}

struct Summary {
    avg: Duration,
    p50: Duration,
    p99: Duration,
}

impl Summary {
    fn of(samples: &mut [Duration]) -> Self {
        samples.sort_unstable();
        let n = samples.len();
        let pick = |pct: usize| samples[(n * pct / 100).min(n - 1)];
        Self {
            avg: samples.iter().sum::<Duration>() / n as u32,
            p50: pick(50),
            p99: pick(99),
        }
    }
}

pub fn run(frames: u32, scene: Scene) -> anyhow::Result<()> {
    if cfg!(debug_assertions) {
        eprintln!("WARNING: debug build; benchmark numbers are meaningless. Use --release.");
    }
    let gpu = Gpu::new(true)?;
    let timestamps = gpu
        .device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY);
    let info = gpu.adapter.get_info();
    let mut r = Report::default();
    r.text("adapter", &info.name);
    r.text("backend", &format!("{:?}", info.backend));
    r.text("resolution", &format!("{WIDTH}x{HEIGHT}"));
    r.text("timestamps", if timestamps { "yes" } else { "no" });
    r.int("threads", thread_count() as u64);
    r.text(
        "build",
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
    );
    r.text("scene", &format!("{scene:?}").to_lowercase());

    // World generation.
    let t = Instant::now();
    let mut world = build_scene(scene);
    r.ms("world.gen", t.elapsed());
    let (mut air, mut solid, mut dense) = (0, 0, 0);
    for (_, c) in world.chunks() {
        match c.uniform_block() {
            Some(Block::Air) => air += 1,
            Some(_) => solid += 1,
            None => dense += 1,
        }
    }
    r.int("world.chunks", world.len() as u64);
    r.int("world.uniform_air", air);
    r.int("world.uniform_solid", solid);
    r.int("world.dense", dense);

    // Meshing and upload.
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue, FORMAT, WIDTH, HEIGHT);
    let (mut stats, upload) = upload_world(&mut renderer, &gpu.device, &gpu.queue, &world);
    let q = stats.quads;
    r.ms("mesh.wall", stats.wall);
    r.ms("mesh.cpu_sum", stats.chunk_times.iter().sum());
    r.int("mesh.snapshotted_chunks", stats.chunk_times.len() as u64);
    r.stats("mesh.per_chunk", &mut stats.chunk_times);
    r.int("mesh.meshed_chunks", stats.meshed_chunks as u64);
    r.int("mesh.quads", q);
    r.int("mesh.vertices", 4 * q);
    r.int("mesh.indices", 6 * q);
    let store = renderer.chunk_store();
    let index_bytes = store.index_buffer().size();
    r.int("gpu.quad_bytes", 16 * store.quad_count());
    r.int("gpu.slot_bytes", 16 * store.len() as u64);
    r.int("gpu.index_bytes", index_bytes);
    r.int(
        "gpu.used_bytes",
        16 * q + 16 * store.len() as u64 + index_bytes,
    );
    r.int("gpu.allocated_bytes", store.gpu_bytes());
    r.int("gpu.phase1_format_equiv_bytes", PHASE1_BYTES_PER_FACE * q);
    r.ms("upload", upload);

    let target = OffscreenTarget::new(&gpu.device, WIDTH, HEIGHT);
    let cameras: Vec<(&str, CamPose)> = match scene {
        Scene::Big => bench_cameras().to_vec(),
        Scene::Phase1 => vec![("default", default_pose(scene))],
    };
    for (name, pose) in cameras {
        bench_camera(
            &gpu,
            &mut renderer,
            &target,
            name,
            pose,
            frames,
            timestamps,
            &mut r,
        )?;
    }

    bench_edits(&gpu, &mut renderer, &mut world, &mut r);
    r.print();
    Ok(())
}

/// Latency and throughput runs from one fixed camera.
#[allow(clippy::too_many_arguments)]
fn bench_camera(
    gpu: &Gpu,
    renderer: &mut Renderer,
    target: &OffscreenTarget,
    name: &str,
    pose: CamPose,
    frames: u32,
    timestamps: bool,
    r: &mut Report,
) -> anyhow::Result<()> {
    let (device, queue) = (&gpu.device, &gpu.queue);
    let camera = Camera::from_pose(pose);
    let key = |k: &str| format!("cam.{name}.{k}");

    let mut frame = |ts: Option<wgpu::RenderPassTimestampWrites<'_>>| {
        let t = Instant::now();
        let mut encoder = device.create_command_encoder(&Default::default());
        let info = renderer.render(queue, &mut encoder, &target.view, &camera, ts);
        let cmd = encoder.finish();
        let record = t.elapsed();
        let idx = queue.submit([cmd]);
        (t, record, idx, info)
    };

    for _ in 0..WARMUP_FRAMES {
        frame(None);
    }
    device.poll(wgpu::PollType::wait_indefinitely())?;

    // Latency mode: one frame in flight, wait for each to finish.
    let queries = if timestamps {
        frames.min(wgpu::QUERY_SET_MAX_QUERIES / 2)
    } else {
        0
    };
    let query_set = (queries > 0).then(|| {
        device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("bench timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: queries * 2,
        })
    });
    let mut record = Vec::with_capacity(frames as usize);
    let mut total = Vec::with_capacity(frames as usize);
    let mut last_info = Default::default();
    for i in 0..frames {
        let ts =
            query_set
                .as_ref()
                .filter(|_| i < queries)
                .map(|qs| wgpu::RenderPassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(2 * i),
                    end_of_pass_write_index: Some(2 * i + 1),
                });
        let (t, rec, idx, info) = frame(ts);
        device.poll(wgpu::PollType::Wait {
            submission_index: Some(idx),
            timeout: None,
        })?;
        total.push(t.elapsed());
        record.push(rec);
        last_info = info;
    }
    let mut gpu_times = match &query_set {
        Some(qs) => read_timestamps(device, queue, qs, queries)?,
        None => Vec::new(),
    };

    r.int(&key("visible_chunks"), last_info.visible_chunks as u64);
    r.int(&key("draw_calls"), last_info.draw_calls as u64);
    r.int(&key("quads"), last_info.quads);
    r.ms(&key("cull"), last_info.cull_time);
    r.stats(&key("cpu_record"), &mut record);
    r.stats(&key("frame"), &mut total);
    r.stats(&key("gpu"), &mut gpu_times);

    // Throughput mode: back-to-back submits, at most 2 frames in flight.
    let start = Instant::now();
    let mut in_flight = VecDeque::new();
    for _ in 0..frames {
        let (_, _, idx, _) = frame(None);
        in_flight.push_back(idx);
        if in_flight.len() > 2 {
            let oldest = in_flight.pop_front();
            device.poll(wgpu::PollType::Wait {
                submission_index: oldest,
                timeout: None,
            })?;
        }
    }
    device.poll(wgpu::PollType::wait_indefinitely())?;
    r.ms(&key("throughput_frame"), start.elapsed() / frames);
    Ok(())
}

/// Resolves `count` begin/end timestamp pairs into pass durations. Samples
/// that are zero or not monotonic (unsupported or disjoint counters) are dropped.
fn read_timestamps(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    qs: &wgpu::QuerySet,
    count: u32,
) -> anyhow::Result<Vec<Duration>> {
    let bytes = (count as u64 * 2 * wgpu::QUERY_SIZE as u64)
        .next_multiple_of(wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT);
    let resolve = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("timestamp resolve"),
        size: bytes,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("timestamp readback"),
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.resolve_query_set(qs, 0..count * 2, &resolve, 0);
    encoder.copy_buffer_to_buffer(&resolve, 0, &readback, 0, bytes);
    queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map timestamps"));
    device.poll(wgpu::PollType::wait_indefinitely())?;
    let period = queue.get_timestamp_period() as f64;
    let out = {
        let data = readback.slice(..).get_mapped_range()?;
        let ticks: &[u64] = bytemuck::cast_slice(&data);
        ticks[..count as usize * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .filter(|[start, end]| *start != 0 && end > start)
            .map(|[start, end]| Duration::from_nanos(((end - start) as f64 * period) as u64))
            .collect()
    };
    readback.unmap();
    Ok(out)
}

/// 200 deterministic single-block edits near the surface, each followed by a
/// remesh and upload of every dirty chunk. Alternates placing stone on top of
/// a column and removing a column's top block, exercising replace and remove.
fn bench_edits(gpu: &Gpu, renderer: &mut Renderer, world: &mut World, r: &mut Report) {
    let mut scratch = MeshScratch::default();
    let mut times = Vec::with_capacity(EDITS as usize);
    let mut dirty_total = 0;
    // Edit within the loaded area's horizontal bounds.
    let (min, max) = world
        .chunks()
        .fold((IVec3::MAX, IVec3::MIN), |(lo, hi), (p, _)| {
            (lo.min(p.origin()), hi.max(p.origin() + 31))
        });
    for i in 0..EDITS {
        let h = hash32(i, 1, 0xED17);
        let x = min.x + (h % (max.x - min.x + 1) as u32) as i32;
        let z = min.z + ((h >> 16) % (max.z - min.z + 1) as u32) as i32;
        let top = (min.y..=max.y)
            .rev()
            .find(|&y| world.get_block(IVec3::new(x, y, z)) != Block::Air)
            .unwrap_or(min.y);
        let (p, b) = if i % 2 == 0 {
            (IVec3::new(x, top + 1, z), Block::Stone)
        } else {
            (IVec3::new(x, top, z), Block::Air)
        };

        let t = Instant::now();
        let dirty = world
            .set_block(p, b)
            .expect("edits stay inside the loaded world");
        for &pos in dirty.as_slice() {
            // An empty mesh removes the chunk's geometry.
            let mesh = remesh(world, pos, &mut scratch);
            renderer.upsert_chunk(&gpu.device, &gpu.queue, &mesh);
        }
        times.push(t.elapsed());
        dirty_total += dirty.as_slice().len();
    }
    gpu.queue.submit([]);
    r.int("edit.count", EDITS as u64);
    r.stats("edit.remesh", &mut times);
    r.float("edit.avg_dirty_chunks", dirty_total as f64 / EDITS as f64);
}
