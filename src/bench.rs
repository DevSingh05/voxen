//! `--bench`: headless world build, meshing, upload, rendering and
//! streaming benchmark.
//!
//! Static part: the `big` region (or `phase1`) is generated, meshed and
//! uploaded up front, then rendered from fixed cameras. Streaming part (big
//! only): paced fly-throughs at 50 and 200 blocks/s along +X and at 600
//! blocks/s (Ctrl+Tab) diagonally, running the game's own per-frame loop; a
//! render-distance jump 12 → 24 timed until it is filled; then a
//! render-distance probe at R = 24 (and 32). `VOXEN_WORKERS=2` reruns it all
//! as a small machine would.
//!
//! Prints `key: value` lines, then one `BENCH_JSON {...}` line with the same
//! data so runs can be diffed by scripts. Only `--release` numbers mean
//! anything. See AGENTS.md and `docs/design/phase3-streaming.md` §10.3.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::time::{Duration, Instant};

use glam::{DVec3, IVec3};

use crate::atmosphere::{fog_range, follow_fog_end};
use crate::block::Block;
use crate::camera::{CamPose, Camera};
use crate::chunk::{CHUNK_VOLUME, Chunk};
use crate::cli::{Scene, WorldOpts};
use crate::frame_log::FrameRing;
use crate::headless::GAMMA_FORMAT;
use crate::headless::{
    FORMAT, Gpu, OffscreenTarget, StreamSession, build_scene, default_pose, headless_environment,
    static_fog, upload_world,
};
use crate::light::column::light_static;
use crate::light::edit::EditRecord;
use crate::mesh::{MeshScratch, remesh};
use crate::noise::hash32;
use crate::parallel::thread_count;
use crate::renderer::{Renderer, WorldOverlay};
use crate::sim::raycast::raycast;
use crate::sim::{REACH, Sim, TickInput};
use crate::stream::{EditReport, Streamer};
use crate::ui::UiBatch;
use crate::ui::hud::{DebugInfo, Hud, HudInput};
use crate::ui_pass::UiRenderer;
use crate::workers::WorkerPool;
use crate::world::World;
use crate::worldgen::{self, Generator, bench_cameras};

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const WARMUP_FRAMES: u32 = 30;
const EDITS: u32 = 200;
/// Bytes per face in the Phase 1 format: 4 × 28-byte vertices + 6 u32 indices.
const PHASE1_BYTES_PER_FACE: u64 = 4 * 28 + 6 * 4;
/// The fly-through runs at the display rate the game targets.
const FLY_HZ: f64 = 60.0;
/// A frame over this misses a 60 Hz vsync.
const FRAME_BUDGET: Duration = Duration::from_micros(16_667);
/// Fly-throughs: speed in blocks per second, and whether to fly diagonally
/// (+X+Z, so new columns arrive on two sides). 600 is the in-game Ctrl+Tab
/// speed.
const FLY_RUNS: [(f64, bool); 3] = [(50.0, false), (200.0, false), (600.0, true)];
/// The render-distance jump timed by [`jump_radius`].
const JUMP: (u32, u32) = (12, 24);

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

    /// Like [`Report::ms`] in microseconds, for very short operations.
    fn us(&mut self, key: &str, d: Duration) {
        let us = d.as_secs_f64() * 1e6;
        self.entries
            .push((format!("{key}_us"), format!("{us:.3}"), format!("{us:.4}")));
    }

    /// avg/p99/max in microseconds.
    fn stats_us(&mut self, key: &str, samples: &mut [Duration]) {
        let s = Summary::of(samples);
        self.us(&format!("{key}.avg"), s.avg);
        self.us(&format!("{key}.p99"), s.p99);
        self.us(&format!("{key}.max"), *samples.iter().max().unwrap());
    }

    /// avg/p50/p99 of a sample set (or `n/a` when empty).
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

    /// [`Report::stats`] plus the maximum.
    fn stats_max(&mut self, key: &str, samples: &mut [Duration]) {
        self.stats(key, samples);
        if let Some(max) = samples.iter().max() {
            self.ms(&format!("{key}.max"), *max);
        }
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

/// Block storage of a world: dense arrays, chunk headers and map entries.
fn block_bytes(world: &World) -> (u64, u64) {
    let dense = world
        .chunks()
        .filter(|(_, c)| c.as_dense().is_some())
        .count() as u64;
    let bytes = dense * CHUNK_VOLUME as u64
        + world.len() as u64 * size_of::<Chunk>() as u64
        + world.capacity() as u64 * 24;
    (dense, bytes)
}

pub fn run(frames: u32, scene: Scene, opts: WorldOpts, fly_seconds: f64) -> anyhow::Result<()> {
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
    r.int("workers", WorkerPool::default_workers() as u64);
    r.text(
        "build",
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
    );
    r.text("scene", &format!("{scene:?}").to_lowercase());
    r.text("seed", &format!("{:#x}", opts.seed));

    // World generation.
    let generator = Generator::new(opts.seed);
    let t = Instant::now();
    let mut world = match scene {
        Scene::Big | Scene::Stream => {
            let (mut world, mut per_column) = worldgen::big_region_timed(&generator);
            r.ms("world.gen", t.elapsed());
            r.int("gen.columns", per_column.len() as u64);
            r.stats_max("gen.per_column", &mut per_column);
            // Column light on all cores (each job's time includes contention
            // from the others: pessimistic, like gen.per_column).
            let mut lit = light_static(&mut world);
            r.ms("light.static", lit.wall);
            r.stats_max("light.per_column", &mut lit.per_column);
            report_visits("light.visits", &mut lit.visits, &mut r);
            world
        }
        Scene::Phase1 => {
            let world = build_scene(scene, &generator);
            r.ms("world.gen", t.elapsed());
            world
        }
    };
    world.set_mesh_opts(opts.gfx.mesh_opts());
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
    r.int("mem.static.block_bytes", block_bytes(&world).1);
    let (dense_sky, dense_block, light_bytes) = world.light_storage();
    r.int("light.dense_sky_chunks", dense_sky as u64);
    r.int("light.dense_block_chunks", dense_block as u64);
    r.int("mem.static.light_bytes", light_bytes);

    // Meshing and upload.
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue, FORMAT, WIDTH, HEIGHT);
    renderer.set_atmosphere(static_fog(scene));
    renderer.set_environment(&headless_environment(&opts));
    let (mut stats, upload) = upload_world(&mut renderer, &gpu.device, &gpu.queue, &world);
    let q = stats.quads;
    r.ms("mesh.wall", stats.wall);
    r.ms("mesh.cpu_sum", stats.chunk_times.iter().sum());
    r.int("mesh.snapshotted_chunks", stats.chunk_times.len() as u64);
    r.stats_max("mesh.per_chunk", &mut stats.chunk_times);
    r.int("mesh.meshed_chunks", stats.meshed_chunks as u64);
    r.int("mesh.quads", q);
    r.int("mesh.cutout_quads", stats.cutout_quads);
    r.int("mesh.translucent_quads", stats.translucent_quads);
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
        Scene::Big | Scene::Stream => bench_cameras(&generator),
        Scene::Phase1 => vec![("default", default_pose(scene, &generator))],
    };
    for (name, pose) in &cameras {
        bench_camera(
            &gpu,
            &mut renderer,
            &target,
            name,
            *pose,
            frames,
            timestamps,
            &mut r,
        )?;
    }
    bench_edits(&gpu, &mut renderer, &mut world, &mut r);
    if scene != Scene::Phase1 {
        bench_sim(&mut world, &generator, &mut r);
    }
    bench_ui(&gpu, &renderer, &target, frames, timestamps, &mut r)?;
    drop(renderer);
    drop(world);
    if scene != Scene::Phase1 {
        bench_stream_edits(&gpu, opts, &mut r);
    }

    if scene != Scene::Phase1 {
        for (speed, diagonal) in FLY_RUNS {
            fly(
                &gpu,
                &target,
                opts,
                speed,
                diagonal,
                fly_seconds,
                timestamps,
                &mut r,
            )?;
        }
        jump_radius(&gpu, &target, opts, JUMP, &mut r)?;
        let mut probes = vec![24];
        if opts.radius > 24 {
            probes.push(32.max(opts.radius).min(64));
        }
        for radius in probes {
            probe_radius(
                &gpu, &target, opts, radius, &cameras, frames, timestamps, &mut r,
            )?;
        }
    }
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
        let info = renderer.render(
            queue,
            &mut encoder,
            &target.view,
            &camera,
            &WorldOverlay::default(),
            ts,
        );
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
    r.int(&key("cutout_draws"), last_info.cutout_draws as u64);
    r.int(&key("cutout_quads"), last_info.cutout_quads);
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
    renderer.flush_uploads(&gpu.queue);
    r.int("edit.count", EDITS as u64);
    r.stats("edit.remesh", &mut times);
    r.float("edit.avg_dirty_chunks", dirty_total as f64 / EDITS as f64);
}

/// Phase 4/5a edits through the streamer: a settled `StreamSession` at
/// spawn, then 200 deterministic surface edits and 20 chunk-corner edits (8
/// dirty chunks each), each through `World::set_block` +
/// `Streamer::apply_edit` (incremental relight, synchronous remesh and
/// upload into the belt), as a click does in play; then the lighting worst
/// cases: opening and sealing a 1×1 shaft to y 10, and glowstone placed and
/// removed in a sealed cave room.
fn bench_stream_edits(gpu: &Gpu, opts: WorldOpts, r: &mut Report) {
    let mut session = StreamSession::new(gpu, WIDTH, HEIGHT, opts);
    let generator = Generator::new(opts.seed);
    let spawn = worldgen::spawn_column(&generator);
    let camera = Camera::from_pose(worldgen::spawn_pose(&generator));
    let view = session.view(&camera);
    session.settle(gpu, &view);
    let StreamSession {
        world,
        streamer,
        renderer,
    } = &mut session;
    // One edit (or a batch in one column) as play applies it.
    let edit = |cells: &[(IVec3, Block)],
                world: &mut World,
                streamer: &mut Streamer,
                renderer: &mut Renderer| {
        let t = Instant::now();
        let mut sink = crate::renderer::RendererSink {
            renderer,
            device: &gpu.device,
            queue: &gpu.queue,
        };
        let mut records = Vec::new();
        let mut dirty = Vec::new();
        for &(p, b) in cells {
            if let Some(d) = world.set_block(p, b) {
                records.push(EditRecord { pos: p, old: d.old });
                dirty.extend_from_slice(d.as_slice());
            }
        }
        dirty.sort_unstable();
        dirty.dedup();
        let rep = streamer.apply_edit(world, &records, &dirty, &mut sink);
        (t.elapsed(), rep)
    };
    // A frame of streaming: the urgent lane lands the fan-out.
    let frame = |world: &mut World, streamer: &mut Streamer, renderer: &mut Renderer| {
        let mut sink = crate::renderer::RendererSink {
            renderer,
            device: &gpu.device,
            queue: &gpu.queue,
        };
        streamer.tick(world, &view, &mut sink);
    };
    let settle = |world: &mut World, streamer: &mut Streamer, renderer: &mut Renderer| {
        let mut sink = crate::renderer::RendererSink {
            renderer,
            device: &gpu.device,
            queue: &gpu.queue,
        };
        streamer.settle(world, &view, &mut sink);
        renderer.flush_uploads(&gpu.queue);
    };
    #[derive(Default)]
    struct Edits {
        total: Vec<Duration>,
        relight: Vec<Duration>,
        light_chunks: u64,
        sync: u64,
        urgent: u64,
        fallback: u64,
    }
    impl Edits {
        fn add(&mut self, t: Duration, rep: EditReport) {
            self.total.push(t);
            self.relight.push(rep.relight);
            self.light_chunks += rep.light_chunks as u64;
            self.sync += rep.sync_chunks as u64;
            self.urgent += rep.urgent_chunks as u64;
            self.fallback += rep.fallback as u64;
        }
        fn avg(&self, v: u64) -> f64 {
            v as f64 / self.total.len().max(1) as f64
        }
    }
    let mut surface = Edits::default();
    for i in 0..EDITS {
        let h = hash32(i, 7, 0xED17);
        let x = spawn.x - 48 + (h % 97) as i32;
        let z = spawn.y - 48 + ((h >> 16) % 97) as i32;
        let Some(top) = world.highest_solid(x, z) else {
            continue;
        };
        let (p, b) = if i % 2 == 0 {
            (IVec3::new(x, top + 1, z), Block::Stone)
        } else {
            (IVec3::new(x, top, z), Block::Air)
        };
        let (t, rep) = edit(&[(p, b)], world, streamer, renderer);
        surface.add(t, rep);
        if i % 4 == 3 {
            frame(world, streamer, renderer);
        }
        if i % 16 == 15 {
            renderer.flush_uploads(&gpu.queue);
        }
    }
    renderer.flush_uploads(&gpu.queue);
    r.int("edit.stream_count", surface.total.len() as u64);
    r.stats_max("edit.stream_remesh", &mut surface.total.clone());
    r.float("edit.stream_avg_chunks", surface.avg(surface.sync));
    r.stats_us("edit.relight", &mut surface.relight);
    r.stats_max("edit.total_main", &mut surface.total);
    r.float("edit.light_chunks.avg", surface.avg(surface.light_chunks));
    r.float("edit.sync_chunks.avg", surface.avg(surface.sync));
    r.float("edit.urgent_chunks.avg", surface.avg(surface.urgent));
    r.int("edit.fallbacks", surface.fallback);
    settle(world, streamer, renderer);

    // Chunk corners: local (31, 0, 31) at y 64, i.e. 8 dirty chunks.
    let mut corner = Edits::default();
    for i in 0..10 {
        let c =
            glam::IVec2::new(spawn.x >> 5, spawn.y >> 5) + glam::IVec2::new(i % 4 - 2, i / 4 - 1);
        let p = IVec3::new(c.x * 32 + 31, 64, c.y * 32 + 31);
        let old = world.get_block(p);
        let new = if old == Block::Air {
            Block::Stone
        } else {
            Block::Air
        };
        for b in [new, old] {
            let (t, rep) = edit(&[(p, b)], world, streamer, renderer);
            corner.add(t, rep);
            frame(world, streamer, renderer);
        }
        renderer.flush_uploads(&gpu.queue);
    }
    r.float("edit.corner_avg_chunks", corner.avg(corner.sync));
    r.stats_max("edit.corner_remesh", &mut corner.total);
    settle(world, streamer, renderer);

    // The worst single edits: a 1×1 shaft from y 10 to the surface, capped
    // by its surface block, opened and sealed 20 times.
    let (sx, sz) = (spawn.x + 5, spawn.y + 5);
    if let Some(top) = world.highest_solid(sx, sz) {
        let dig: Vec<(IVec3, Block)> = (10..top)
            .map(|y| (IVec3::new(sx, y, sz), Block::Air))
            .collect();
        edit(&dig, world, streamer, renderer);
        settle(world, streamer, renderer);
        let cap = IVec3::new(sx, top, sz);
        let cap_block = world.get_block(cap);
        let (mut open, mut seal) = (Edits::default(), Edits::default());
        for _ in 0..20 {
            let (t, rep) = edit(&[(cap, Block::Air)], world, streamer, renderer);
            open.add(t, rep);
            settle(world, streamer, renderer);
            let (t, rep) = edit(&[(cap, cap_block)], world, streamer, renderer);
            seal.add(t, rep);
            settle(world, streamer, renderer);
        }
        r.stats_us("edit.shaft_open", &mut open.total);
        r.stats_us("edit.shaft_seal", &mut seal.total);
        r.stats_us(
            "edit.shaft_relight",
            &mut open
                .relight
                .iter()
                .chain(&seal.relight)
                .copied()
                .collect::<Vec<_>>(),
        );
        r.float(
            "edit.shaft_light_chunks.avg",
            open.avg(open.light_chunks + seal.light_chunks) / 2.0,
        );
    }

    // Glowstone in a sealed 9×5×9 room 24 blocks under the surface (inside
    // one column, so it relights incrementally).
    let (cx, cz) = ((spawn.x & !31) + 16, (spawn.y & !31) + 16);
    if let Some(top) = world.highest_solid(cx, cz).filter(|&t| t > 40) {
        let y0 = top - 24;
        let mut room = Vec::new();
        for y in y0..y0 + 5 {
            for z in cz - 4..=cz + 4 {
                for x in cx - 4..=cx + 4 {
                    room.push((IVec3::new(x, y, z), Block::Air));
                }
            }
        }
        edit(&room, world, streamer, renderer);
        settle(world, streamer, renderer);
        let lamp = IVec3::new(cx, y0 + 2, cz);
        let (mut place, mut remove) = (Edits::default(), Edits::default());
        for _ in 0..20 {
            let (t, rep) = edit(&[(lamp, Block::Glowstone)], world, streamer, renderer);
            place.add(t, rep);
            settle(world, streamer, renderer);
            let (t, rep) = edit(&[(lamp, Block::Air)], world, streamer, renderer);
            remove.add(t, rep);
            settle(world, streamer, renderer);
        }
        r.stats_us("edit.glow_place", &mut place.total);
        r.stats_us("edit.glow_remove", &mut remove.total);
        r.float(
            "edit.glow_light_chunks.avg",
            place.avg(place.light_chunks + remove.light_chunks) / 2.0,
        );
    }
    // The cross-column cases (review round 1: the shaft and the room stay
    // inside one column, so they never reached the sync budget, the urgent
    // lane or a 4 × 4 relight view): a 30 × 60 × 30 cavern centred on a
    // column corner under a 1-block cap, opened and sealed; then glowstone
    // at a column and chunk-y corner inside it. Each edit is followed by
    // frames paced at 60 Hz until its urgent work has landed.
    let (kx, kz) = (spawn.x & !31, spawn.y & !31);
    let area = || (kx - 15..kx + 15).flat_map(|x| (kz - 15..kz + 15).map(move |z| (x, z)));
    let floor_top = area().filter_map(|(x, z)| world.highest_solid(x, z)).min();
    if let Some(top) = floor_top.filter(|&t| t > 40) {
        let (y0, y1) = ((top - 61).max(2), top - 1);
        let mut cave: Vec<(IVec3, Block)> = Vec::new();
        for (x, z) in area() {
            for y in y0..y1 {
                cave.push((IVec3::new(x, y, z), Block::Air));
            }
        }
        // A shaft from the cavern roof up to (not through) the surface.
        let cap_top = world.highest_solid(kx, kz).unwrap_or(top);
        for y in y1..cap_top {
            cave.push((IVec3::new(kx, y, kz), Block::Air));
        }
        edit(&cave, world, streamer, renderer);
        settle(world, streamer, renderer);
        let paced = |world: &mut World, streamer: &mut Streamer, renderer: &mut Renderer| {
            let mut frames = 0u32;
            while streamer.urgent_pending() && frames < 600 {
                let t = Instant::now();
                frame(world, streamer, renderer);
                renderer.flush_uploads(&gpu.queue);
                frames += 1;
                if let Some(rest) = Duration::from_micros(16_667).checked_sub(t.elapsed()) {
                    std::thread::sleep(rest);
                }
            }
            frames
        };
        let mut case = |name: &str,
                        cells: [(IVec3, Block); 2],
                        world: &mut World,
                        streamer: &mut Streamer,
                        renderer: &mut Renderer| {
            let (mut first, mut second) = (Edits::default(), Edits::default());
            let mut frames: Vec<u32> = Vec::new();
            for _ in 0..10 {
                for (k, &cell) in cells.iter().enumerate() {
                    let (t, rep) = edit(&[cell], world, streamer, renderer);
                    if k == 0 { &mut first } else { &mut second }.add(t, rep);
                    frames.push(paced(world, streamer, renderer));
                    settle(world, streamer, renderer);
                }
            }
            let n = (first.total.len() + second.total.len()).max(1) as f64;
            let both = |a: u64, b: u64| (a + b) as f64 / n;
            r.float(
                &format!("edit.{name}_light_chunks.avg"),
                both(first.light_chunks, second.light_chunks),
            );
            r.float(
                &format!("edit.{name}_sync_chunks.avg"),
                both(first.sync, second.sync),
            );
            r.float(
                &format!("edit.{name}_urgent_chunks.avg"),
                both(first.urgent, second.urgent),
            );
            r.int(
                &format!("edit.{name}_fallbacks"),
                first.fallback + second.fallback,
            );
            let mut relight: Vec<Duration> = first
                .relight
                .iter()
                .chain(&second.relight)
                .copied()
                .collect();
            r.stats_us(&format!("edit.{name}"), &mut first.total);
            r.stats_us(&format!("edit.{name}_undo"), &mut second.total);
            r.stats_us(&format!("edit.{name}_relight"), &mut relight);
            // Paced frames after the edit until its urgent work landed (0:
            // everything was done synchronously).
            r.float(
                &format!("edit.{name}_frames_to_land.avg"),
                frames.iter().sum::<u32>() as f64 / frames.len().max(1) as f64,
            );
            r.int(
                &format!("edit.{name}_frames_to_land.max"),
                frames.iter().copied().max().unwrap_or(0) as u64,
            );
        };
        let cap = IVec3::new(kx, cap_top, kz);
        let cap_block = world.get_block(cap);
        case(
            "cavern_open",
            [(cap, Block::Air), (cap, cap_block)],
            world,
            streamer,
            renderer,
        );
        // A chunk-y boundary inside the cavern, at the column corner.
        let yc = ((y0 + 32) & !31).min(y1 - 2);
        let lamp = IVec3::new(kx, yc, kz);
        case(
            "corner_glow",
            [(lamp, Block::Glowstone), (lamp, Block::Air)],
            world,
            streamer,
            renderer,
        );
    }
    let st = streamer.stats();
    r.int("light.discarded", st.light_discarded);
    r.int("light.relight_jobs", st.relight_jobs);
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
}

/// The 20 Hz simulation and the raycast on the static region: 10,000
/// walking ticks with jumps (turning now and then), and 10,000 rays from
/// the spawn eye in deterministic directions.
fn bench_sim(world: &mut World, g: &Generator, r: &mut Report) {
    let (feet, _) = worldgen::spawn_feet(g);
    let mut sim = Sim::new(feet, 0.0, 0.0);
    let mut times = Vec::with_capacity(10_000);
    for i in 0..10_000u32 {
        let ti = TickInput {
            forward: true,
            jump: i % 40 < 20,
            sprint: i % 600 < 300,
            yaw: (i / 200) as f32 * 1.1,
            ..Default::default()
        };
        let t = Instant::now();
        sim.tick(world, &ti);
        times.push(t.elapsed());
    }
    r.stats_us("sim.tick", &mut times);
    let eye = feet + DVec3::new(0.0, crate::sim::player::EYE, 0.0);
    let mut hits = 0u64;
    let t = Instant::now();
    for i in 0..10_000u32 {
        let h = hash32(i, 3, 0x5A7);
        let yaw = (h & 0xFFFF) as f64 / 65536.0 * std::f64::consts::TAU;
        let pitch = ((h >> 16) as f64 / 65536.0 - 0.75) * std::f64::consts::PI * 0.5;
        let dir = DVec3::new(
            yaw.cos() * pitch.cos(),
            pitch.sin(),
            yaw.sin() * pitch.cos(),
        );
        hits += raycast(&*world, eye, dir, REACH).is_some() as u64;
    }
    r.us("raycast.avg", t.elapsed() / 10_000);
    r.int("raycast.hits", hits);
}

/// Building the F3-on HUD batch (CPU) and the UI pass on the GPU at the
/// bench resolution.
fn bench_ui(
    gpu: &Gpu,
    renderer: &Renderer,
    target: &OffscreenTarget,
    frames: u32,
    timestamps: bool,
    r: &mut Report,
) -> anyhow::Result<()> {
    let mut ui = UiRenderer::new(&gpu.device, &gpu.queue, GAMMA_FORMAT, renderer);
    let mut batch = UiBatch::default();
    let mut hud = Hud::default();
    let mut ring = FrameRing::default();
    for i in 0..FrameRing::CAP {
        ring.push(i as f64 / 60.0, 16.0 + (i % 7) as f64);
    }
    let hotbar = crate::sim::Hotbar::default();
    let info = DebugInfo {
        version: "bench",
        period_ms: 16.67,
        gpu: "bench".into(),
        ..Default::default()
    };
    let scale = crate::ui::ui_scale(WIDTH, HEIGHT);
    let mut build = Vec::with_capacity(frames as usize);
    for _ in 0..frames {
        let t = Instant::now();
        batch.begin(WIDTH, HEIGHT, scale);
        hud.build(
            &mut batch,
            &HudInput {
                hotbar: &hotbar,
                held_name_alpha: 255,
                show_hud: true,
                underwater: false,
                can_invert: true,
                debug: Some((&info, &ring)),
            },
        );
        let (quads, runs) = batch.finish();
        let n = quads.len();
        std::hint::black_box(n);
        build.push(t.elapsed());
        if build.len() == 1 {
            r.int("ui.quads", n as u64);
            ui.prepare(&gpu.device, &gpu.queue, quads, runs, WIDTH, HEIGHT);
        }
    }
    r.stats("ui.build", &mut build);
    if timestamps {
        let n = frames.min(wgpu::QUERY_SET_MAX_QUERIES / 2);
        let qs = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("ui timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: n * 2,
        });
        for i in 0..n {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            ui.draw(
                &mut encoder,
                &target.gamma_view,
                Some(wgpu::RenderPassTimestampWrites {
                    query_set: &qs,
                    beginning_of_pass_write_index: Some(2 * i),
                    end_of_pass_write_index: Some(2 * i + 1),
                }),
            );
            gpu.queue.submit([encoder.finish()]);
        }
        let mut t = read_timestamps(&gpu.device, &gpu.queue, &qs, n)?;
        r.stats("ui.gpu", &mut t);
    }
    Ok(())
}

/// avg and p99 of flood-fill visit counts.
fn report_visits(key: &str, visits: &mut [u32], r: &mut Report) {
    if visits.is_empty() {
        return;
    }
    visits.sort_unstable();
    let avg = visits.iter().map(|&v| v as f64).sum::<f64>() / visits.len() as f64;
    r.float(&format!("{key}.avg"), avg);
    r.int(
        &format!("{key}.p99"),
        visits[(visits.len() * 99 / 100).min(visits.len() - 1)] as u64,
    );
}

/// Where the fly-throughs start: above the spawn column, looking along +X
/// (the direction of flight), slightly down.
fn fly_start(g: &Generator) -> CamPose {
    let p = worldgen::spawn_column(g);
    CamPose {
        pos: DVec3::new(p.x as f64 + 0.5, 180.0, p.y as f64 + 0.5),
        yaw_deg: 0.0,
        pitch_deg: -10.0,
    }
}

/// Memory of a streaming session, as `{prefix}mem.*` keys.
fn report_memory(s: &StreamSession, prefix: &str, r: &mut Report) {
    let st = s.streamer.stats();
    let store = s.renderer.chunk_store();
    r.int(
        &format!("{prefix}mem.loaded_columns"),
        st.loaded_columns as u64,
    );
    r.int(
        &format!("{prefix}mem.loaded_chunks"),
        st.loaded_chunks as u64,
    );
    r.int(&format!("{prefix}mem.dense_chunks"), st.dense_chunks as u64);
    r.int(&format!("{prefix}mem.block_bytes"), st.block_bytes);
    let (dense_sky, dense_block, light_bytes) = s.world.light_storage();
    r.int(&format!("{prefix}light.dense_sky_chunks"), dense_sky as u64);
    r.int(
        &format!("{prefix}light.dense_block_chunks"),
        dense_block as u64,
    );
    r.int(&format!("{prefix}mem.light_bytes"), light_bytes);
    r.int(
        &format!("{prefix}mem.gpu_quad_bytes"),
        16 * store.quad_count(),
    );
    r.int(
        &format!("{prefix}mem.gpu_allocated_bytes"),
        store.gpu_bytes(),
    );
    r.int(&format!("{prefix}mem.resident_meshes"), store.len() as u64);
    let per_col = store.quad_count() as f64 / st.loaded_columns.max(1) as f64;
    r.float(&format!("{prefix}mem.quads_per_column"), per_col);
    // Per column of the mesh disc (what `QUADS_PER_COLUMN_EST` estimates).
    let disc = crate::stream::columns_within(s.streamer.config().radius);
    r.float(
        &format!("{prefix}mem.quads_per_disc_column"),
        store.quad_count() as f64 / disc as f64,
    );
    r.int(
        &format!("{prefix}mem.total_bytes"),
        st.block_bytes + light_bytes + store.gpu_bytes(),
    );
}

/// A paced streaming fly-through at `speed` blocks/s for `seconds` of
/// simulated time, from a fresh session. Each frame does what the game does:
/// stream tick (FRAME budget), render, submit, then waits for the GPU so its
/// cost is inside the frame. Frames are paced to 60 Hz wall clock (like
/// vsync), so the camera moves at real speed relative to the workers; an
/// overrunning frame starts the next one immediately with no catch-up.
///
/// `frame`/`frames_over_16_6` include a blocking wait for the GPU, which the
/// game (2 frames in flight) never does; `frame_cpu` is what blocks the
/// game's main thread and `gpu_pass` what the GPU spends, so compare those
/// against the 16.6 ms budget.
#[allow(clippy::too_many_arguments)]
fn fly(
    gpu: &Gpu,
    target: &OffscreenTarget,
    opts: WorldOpts,
    speed: f64,
    diagonal: bool,
    seconds: f64,
    timestamps: bool,
    r: &mut Report,
) -> anyhow::Result<()> {
    let k = |s: &str| format!("fly{}.{s}", speed as u32);
    let mut session = StreamSession::new(gpu, WIDTH, HEIGHT, opts);
    let mut start_pose = fly_start(&Generator::new(opts.seed));
    let dir = if diagonal {
        start_pose.yaw_deg = 45.0;
        DVec3::new(1.0, 0.0, 1.0).normalize()
    } else {
        DVec3::X
    };
    let mut camera = Camera::from_pose(start_pose);
    let (fog_start, fog_end) = fog_range(session.streamer.config().radius);

    let t = Instant::now();
    let view = session.view(&camera);
    session.settle(gpu, &view);
    r.ms(&k("settle"), t.elapsed());
    let mut settle_light = session.streamer.take_light_samples();
    r.int(&k("radius"), session.streamer.config().radius as u64);
    r.float(&k("speed_blocks_per_s"), speed);

    let frames = (seconds * FLY_HZ).round() as usize;
    let period = Duration::from_secs_f64(1.0 / FLY_HZ);
    let mut frame_times = Vec::with_capacity(frames);
    let mut tick_times = Vec::with_capacity(frames);
    let mut apply_times = Vec::with_capacity(frames);
    let mut lags = Vec::with_capacity(frames);
    let mut render_times = Vec::with_capacity(frames);
    let mut cpu_times = Vec::with_capacity(frames);
    let mut sweep_times = Vec::new();
    let mut schedule_times = Vec::with_capacity(frames);
    let mut recv_times = Vec::with_capacity(frames);
    let mut cpu_over_budget = 0u64;
    let mut gpu_waits = Vec::with_capacity(frames);
    let (mut over_budget, mut holes_in_view, mut pending_sum, mut pending_max, mut flight_sum) =
        (0u64, 0u64, 0u64, 0usize, 0u64);
    let before = session.streamer.stats();
    let wall = Instant::now();
    let mut deadline = wall;
    // GPU pass timestamps separate GPU execution from wake-up and clock
    // ramp latency in `gpu_wait`.
    let queries = if timestamps {
        (frames as u32).min(wgpu::QUERY_SET_MAX_QUERIES / 2)
    } else {
        0
    };
    let query_set = (queries > 0).then(|| {
        gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("fly timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: queries * 2,
        })
    });
    for i in 0..frames as u32 {
        let start = Instant::now();
        camera.pos += dir * (speed / FLY_HZ);
        let view = session.view(&camera);
        session.tick(gpu, &view);
        let tick = start.elapsed();
        let st = session.streamer.stats();
        let ts =
            query_set
                .as_ref()
                .filter(|_| i < queries)
                .map(|qs| wgpu::RenderPassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(2 * i),
                    end_of_pass_write_index: Some(2 * i + 1),
                });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        session.renderer.render(
            &gpu.queue,
            &mut encoder,
            &target.view,
            &camera,
            &WorldOverlay::default(),
            ts,
        );
        gpu.queue.submit([encoder.finish()]);
        let submitted = start.elapsed();
        gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        let work = start.elapsed();
        render_times.push(submitted - tick);
        cpu_times.push(submitted);
        cpu_over_budget += (submitted > FRAME_BUDGET) as u64;
        schedule_times.push(st.schedule_time);
        recv_times.push(st.recv_time);
        if !st.sweep_time.is_zero() {
            sweep_times.push(st.sweep_time);
        }
        gpu_waits.push(work - submitted);

        frame_times.push(work);
        apply_times.push(st.apply_time);
        tick_times.push(tick.saturating_sub(st.apply_time));
        over_budget += (work > FRAME_BUDGET) as u64;
        pending_sum += st.pending as u64;
        pending_max = pending_max.max(st.pending);
        flight_sum += st.in_flight as u64;
        // How far loading lags: 0 while every hole is beyond the fog end.
        let hole = session.streamer.nearest_hole(&view);
        lags.push(hole.map_or(0.0, |h| (fog_end - h).max(0.0)) as f64);
        holes_in_view += hole.is_some_and(|h| h < fog_start) as u64;

        // Pace to the next 60 Hz boundary, like vsync.
        deadline += period;
        let now = Instant::now();
        if deadline > now {
            std::thread::sleep(deadline - now);
        } else {
            deadline = now; // overran: no catch-up
        }
    }
    let wall = wall.elapsed().as_secs_f64();
    let after = session.streamer.stats();

    r.int(&k("frames"), frames as u64);
    r.float(&k("wall_s"), wall);
    r.stats_max(&k("frame"), &mut frame_times);
    r.int(&k("frames_over_16_6"), over_budget);
    r.stats_max(&k("stream.tick"), &mut tick_times);
    r.stats_max(&k("stream.apply"), &mut apply_times);
    r.stats_max(&k("stream.schedule"), &mut schedule_times);
    r.stats_max(&k("stream.recv"), &mut recv_times);
    r.stats_max(&k("stream.sweep"), &mut sweep_times);
    // What blocks the main thread when frames are pipelined (the game keeps
    // 2 in flight and never waits for the GPU).
    r.stats_max(&k("frame_cpu"), &mut cpu_times);
    r.int(&k("frames_cpu_over_16_6"), cpu_over_budget);
    r.stats_max(&k("render_submit"), &mut render_times);
    r.stats_max(&k("gpu_wait"), &mut gpu_waits);
    let mut gpu_pass = match &query_set {
        Some(qs) => read_timestamps(&gpu.device, &gpu.queue, qs, queries)?,
        None => Vec::new(),
    };
    r.int(
        &k("gpu_pass_over_16_6"),
        gpu_pass.iter().filter(|d| **d > FRAME_BUDGET).count() as u64,
    );
    r.stats_max(&k("gpu_pass"), &mut gpu_pass);
    let per_s = |a: u64, b: u64| (a - b) as f64 / wall;
    r.float(
        &k("columns_generated_per_s"),
        per_s(after.columns_generated, before.columns_generated),
    );
    r.float(
        &k("chunks_generated_per_s"),
        8.0 * per_s(after.columns_generated, before.columns_generated),
    );
    r.float(
        &k("chunks_meshed_per_s"),
        per_s(after.chunks_meshed, before.chunks_meshed),
    );
    r.float(
        &k("empty_meshes_per_s"),
        per_s(after.empty_meshes, before.empty_meshes),
    );
    r.float(
        &k("lit_per_s"),
        per_s(after.light_applied, before.light_applied),
    );
    // Column light jobs: the settle plus the flight.
    settle_light.extend(session.streamer.take_light_samples());
    let (mut times, mut visits): (Vec<Duration>, Vec<u32>) = settle_light.into_iter().unzip();
    r.stats_max(&k("light.per_column"), &mut times);
    report_visits(&k("light.visits"), &mut visits, r);
    r.int(&k("light.discarded"), after.light_discarded);
    let workers = session.streamer.workers() as f64;
    r.float(
        &k("worker_util"),
        (after.busy_ns - before.busy_ns) as f64 / (workers * wall * 1e9),
    );
    if after.columns_generated > 0 {
        r.float(
            &k("gen.per_column_avg_ms"),
            after.gen_ns as f64 / after.columns_generated as f64 / 1e6,
        );
    }
    lags.sort_by(f64::total_cmp);
    let pick = |pct: usize| lags[(lags.len() * pct / 100).min(lags.len() - 1)];
    r.float(&k("lag_blocks.p50"), pick(50));
    r.float(&k("lag_blocks.max"), *lags.last().unwrap_or(&0.0));
    r.int(&k("hole_inside_fog_start_frames"), holes_in_view);
    r.float(&k("pending.avg"), pending_sum as f64 / frames as f64);
    r.int(&k("pending.max"), pending_max as u64);
    r.float(&k("in_flight.avg"), flight_sum as f64 / frames as f64);
    r.int(&k("stale_dropped"), after.stale_dropped);
    r.int(&k("rejected"), after.rejected);
    report_memory(&session, &k(""), r);
    Ok(())
}

/// Settles at radius `from`, raises it to `to` the way the `=` key does,
/// then runs paced 60 Hz frames (stream tick + render) until the new disc
/// is settled. Reports how long the fill takes, when the in-game fog
/// (which trails the holes, see `follow_fog_end`) reaches its new end, and
/// the frame cost meanwhile.
fn jump_radius(
    gpu: &Gpu,
    target: &OffscreenTarget,
    opts: WorldOpts,
    (from, to): (u32, u32),
    r: &mut Report,
) -> anyhow::Result<()> {
    let k = |s: &str| format!("jump{from}_{to}.{s}");
    let mut session = StreamSession::new(
        gpu,
        WIDTH,
        HEIGHT,
        WorldOpts {
            radius: from,
            ..opts
        },
    );
    let camera = Camera::from_pose(fly_start(&Generator::new(opts.seed)));
    let view = session.view(&camera);
    session.settle(gpu, &view);
    session.set_radius(gpu, to);
    let target_end = fog_range(to).1;
    let mut fog_end = fog_range(from).1;
    let period = Duration::from_secs_f64(1.0 / FLY_HZ);
    let (mut ticks, mut cpu) = (Vec::new(), Vec::new());
    let mut fog_done = None;
    let start = Instant::now();
    let mut deadline = start;
    // Bounded so a regression that never settles still ends the bench.
    while start.elapsed() < Duration::from_secs(60) {
        let t = Instant::now();
        session.tick(gpu, &view);
        ticks.push(t.elapsed());
        fog_end = follow_fog_end(
            fog_end,
            target_end,
            session.streamer.nearest_hole_all_around(&view),
        );
        if fog_done.is_none() && fog_end >= target_end {
            fog_done = Some(start.elapsed());
        }
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        session.renderer.render(
            &gpu.queue,
            &mut encoder,
            &target.view,
            &camera,
            &WorldOverlay::default(),
            None,
        );
        gpu.queue.submit([encoder.finish()]);
        cpu.push(t.elapsed());
        if session.streamer.is_settled() {
            break;
        }
        deadline += period;
        let now = Instant::now();
        if deadline > now {
            std::thread::sleep(deadline - now);
        } else {
            deadline = now;
        }
        // Keep the GPU from queueing unboundedly far behind.
        gpu.device.poll(wgpu::PollType::Poll)?;
    }
    r.ms(&k("fill"), start.elapsed());
    r.int(&k("frames"), ticks.len() as u64);
    if let Some(d) = fog_done {
        r.ms(&k("fog_out"), d);
    }
    r.stats_max(&k("stream.tick"), &mut ticks);
    r.stats_max(&k("frame_cpu"), &mut cpu);
    r.int(&k("rejected"), session.streamer.stats().rejected);
    gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
    Ok(())
}

/// Settles a fresh session at render distance `radius` around the fly
/// start, then times static frames from the bench cameras that lie near it.
#[allow(clippy::too_many_arguments)]
fn probe_radius(
    gpu: &Gpu,
    target: &OffscreenTarget,
    opts: WorldOpts,
    radius: u32,
    cameras: &[(&str, CamPose)],
    frames: u32,
    timestamps: bool,
    r: &mut Report,
) -> anyhow::Result<()> {
    let prefix = format!("r{radius}.");
    let opts = WorldOpts { radius, ..opts };
    let mut session = StreamSession::new(gpu, WIDTH, HEIGHT, opts);
    let spawn = cameras
        .iter()
        .find(|(n, _)| *n == "spawn")
        .map_or_else(|| fly_start(&Generator::new(opts.seed)), |c| c.1);
    let t = Instant::now();
    let view = session.view(&Camera::from_pose(spawn));
    session.settle(gpu, &view);
    r.ms(&format!("{prefix}settle"), t.elapsed());
    report_memory(&session, &prefix, r);
    for (name, pose) in cameras
        .iter()
        .filter(|(n, _)| matches!(*n, "spawn" | "horizon"))
    {
        // The horizon camera stands on the spawn column, so the settled set
        // covers it; settle again anyway in case its chunk y differs.
        let view = session.view(&Camera::from_pose(*pose));
        session.settle(gpu, &view);
        bench_camera(
            gpu,
            &mut session.renderer,
            target,
            &format!("{prefix}{name}"),
            *pose,
            frames,
            timestamps,
            r,
        )?;
    }
    Ok(())
}
