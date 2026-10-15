//! `--bench`: headless world build, meshing, upload, rendering and
//! streaming benchmark.
//!
//! Static part: the `big` region (or `phase1`) is generated, meshed and
//! uploaded up front, then rendered from fixed cameras. Streaming part (big
//! only): paced fly-throughs at 50 and 200 blocks/s along +X and at 600
//! blocks/s (Ctrl+Tab) diagonally, running the game's own per-frame loop; a
//! render-distance jump 12 → 24 timed until it is filled; then a
//! render-distance probe at R = 24 (and 32). `VOXEN_WORKERS=2` reruns it all
//! as a small machine would. With `--world <missing or empty dir>` it also
//! measures saving and loading (`save.*`, `load.*`; scratch worlds are
//! written there, never into an existing world) and flies with a disk store
//! and a 2 s autosave.
//!
//! Phase 6a adds the merge ratio (`mesh.merge_ratio*`, greedy off as
//! `mesh_nogreedy.*`), each camera on the GPU-driven path
//! (`cam.X.gpu_path.*`, with `gpu_cull` and a `cull_mismatch` check against
//! the CPU reference), the edit worst case meshed serially
//! (`edit.corner_glow_serial*`), far-terrain LOD (`lod.*`, the
//! `lod_horizon` camera, `lod_jump0_3`), and fly-throughs without LOD and
//! per draw path (`fly200_nolod`, `fly600_direct`, `fly600_gpu`).
//!
//! Prints `key: value` lines, then one `BENCH_JSON {...}` line with the same
//! data so runs can be diffed by scripts. Only `--release` numbers mean
//! anything. See AGENTS.md and `docs/design/phase3-streaming.md` §10.3.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use glam::{DVec3, IVec3};

use crate::atmosphere::{fog_range, follow_fog_end, view_fog};
use crate::block::Block;
use crate::camera::{CamPose, Camera};
use crate::chunk::{CHUNK_VOLUME, Chunk};
use crate::cli::{SaveOpts, Scene, WorldOpts};
use crate::frame_log::FrameRing;
use crate::gpu_cull::{DrawPath, gpu_path_supported};
use crate::headless::GAMMA_FORMAT;
use crate::headless::{
    FORMAT, Gpu, OffscreenTarget, StreamSession, build_scene, default_pose, headless_environment,
    static_fog, upload_world,
};
use crate::light::column::light_static;
use crate::light::edit::EditRecord;
use crate::mesh::{MeshScratch, remesh};
use crate::meshlet::{DRAW_LISTS, DrawList, SlotView, meshlet_list};
use crate::noise::hash32;
use crate::parallel::thread_count;
use crate::renderer::{Environment, Renderer, RendererSink, WorldOverlay};
use crate::save::WorldDir;
use crate::save::codec::{Encoding, compress, decode_column, decompress, encode_column_with};
use crate::sim::raycast::raycast;
use crate::sim::{REACH, Sim, TickInput};
use crate::stream::{EditReport, Streamer};
use crate::sync_mesh::SyncMesher;
use crate::ui::UiBatch;
use crate::ui::hud::{DebugInfo, Hud, HudInput};
use crate::ui_pass::UiRenderer;
use crate::workers::WorkerPool;
use crate::world::World;
use crate::worldgen::{self, Generator, bench_cameras};

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
/// The play window's physical size on a 2× display (`cam.spawn_native`).
const NATIVE_SIZE: (u32, u32) = (2560, 1440);
/// A low western sun (`cam.sunset_spawn`, `lod_horizon_sunset`): 17:40 in
/// day ticks (0 = 06:00).
const SUNSET_TIME: f64 = 11_667.0;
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

/// `VOXEN_BENCH_ONLY=a,b`: run only these sections (static, edits, fly,
/// jump, lod, probe), for development; unset runs everything.
fn section(name: &str) -> bool {
    std::env::var("VOXEN_BENCH_ONLY").map_or(true, |v| v.split(',').any(|s| s == name))
}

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

/// The `--world` directory the bench may write scratch worlds into: it
/// must be missing or empty, so the bench can never touch a real world.
fn bench_world_dir(save: &SaveOpts) -> anyhow::Result<Option<PathBuf>> {
    let Some(dir) = &save.world else {
        return Ok(None);
    };
    if dir.exists() && std::fs::read_dir(dir)?.next().is_some() {
        anyhow::bail!(
            "--bench --world needs a missing or empty directory (it writes scratch worlds there), and {} isn't empty",
            dir.display()
        );
    }
    std::fs::create_dir_all(dir)?;
    Ok(Some(dir.clone()))
}

pub fn run(
    frames: u32,
    scene: Scene,
    opts: WorldOpts,
    fly_seconds: f64,
    save: &SaveOpts,
) -> anyhow::Result<()> {
    if cfg!(debug_assertions) {
        eprintln!("WARNING: debug build; benchmark numbers are meaningless. Use --release.");
    }
    let world_dir = bench_world_dir(save)?;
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
    let feats = gpu.adapter.features();
    let gpu_ok = gpu_path_supported(&gpu.adapter);
    r.text(
        "features",
        &format!(
            "indirect_first_instance={} multi_draw_indirect_count={} gpu_path={} bloom_chain={} shadow_format={:?} hdr={:?}",
            feats.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
            feats.contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT),
            gpu_ok,
            crate::post::BloomChain::for_device(&gpu.device).name(),
            crate::shadow_pass::SHADOW_FORMAT,
            crate::post::HDR_FORMAT,
        ),
    );
    r.text(
        "draw_path.auto_in_play",
        crate::gpu_cull::resolve(opts.gfx.draw_path, gpu_ok, true).name(),
    );
    r.int("lod.default_levels", opts.gfx.lod_levels as u64);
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
    let unit: u64 = stats.unit_faces.iter().sum();
    r.int("mesh.unit_faces", unit);
    r.float("mesh.merge_ratio", unit as f64 / q.max(1) as f64);
    for (k, name) in ["opaque", "cutout", "translucent"].into_iter().enumerate() {
        r.float(
            &format!("mesh.merge_ratio.{name}"),
            stats.unit_faces[k] as f64 / stats.quads_by_output[k].max(1) as f64,
        );
    }
    r.float(
        "mesh.dark_share",
        stats.dark_quads as f64 / stats.quads_by_output[0].max(1) as f64,
    );
    {
        // The same pass with merging off (same bitmask culling and light).
        let opts_on = world.mesh_opts();
        world.set_mesh_opts(crate::settings::MeshOpts {
            greedy: false,
            ..opts_on
        });
        let (_, mut ng) = crate::mesh::build_meshes(&world);
        r.int("mesh_nogreedy.quads", ng.quads);
        r.stats_max("mesh_nogreedy.per_chunk", &mut ng.chunk_times);
        world.set_mesh_opts(opts_on);
    }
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
    for (name, pose) in cameras.iter().filter(|_| section("static")) {
        bench_camera(
            &gpu,
            &mut renderer,
            &target,
            name,
            *pose,
            frames,
            timestamps,
            false,
            &mut r,
        )?;
        if gpu_ok {
            renderer.set_draw_path(DrawPath::Gpu);
            bench_camera(
                &gpu,
                &mut renderer,
                &target,
                name,
                *pose,
                frames,
                timestamps,
                false,
                &mut r,
            )?;
            renderer.set_draw_path(DrawPath::Direct);
        }
    }
    if scene != Scene::Phase1 && section("static") {
        // Phase 6b: looking at the noon sun (its bloom), and the shadow
        // and bloom quality sweep at spawn.
        let spawn = worldgen::spawn_pose(&generator);
        bench_camera(
            &gpu,
            &mut renderer,
            &target,
            "noon_up",
            CamPose {
                yaw_deg: 90.0,
                pitch_deg: 65.0,
                ..spawn
            },
            frames,
            timestamps,
            false,
            &mut r,
        )?;
        quality_sweep(
            &gpu,
            &mut renderer,
            &target,
            "spawn",
            spawn,
            frames,
            timestamps,
            &mut r,
        )?;
        // Phase 5b: the night grade's cost (spawn at 00:00), and the
        // underwater path (fog, Snell's window) in the static region.
        let day = headless_environment(&opts);
        renderer.set_environment(&Environment {
            time: 18_000.0,
            ..day
        });
        bench_camera(
            &gpu,
            &mut renderer,
            &target,
            "night_spawn",
            worldgen::spawn_pose(&generator),
            frames,
            timestamps,
            false,
            &mut r,
        )?;
        // Water at night: the night grade on top of the water path.
        if let Some((_, pose)) = cameras.iter().find(|(n, _)| *n == "ocean_down") {
            bench_camera(
                &gpu,
                &mut renderer,
                &target,
                "night_ocean_down",
                *pose,
                frames,
                timestamps,
                false,
                &mut r,
            )?;
        }
        renderer.set_environment(&day);
        if let Some(pose) = underwater_pose(&generator) {
            bench_camera(
                &gpu,
                &mut renderer,
                &target,
                "underwater",
                pose,
                frames,
                timestamps,
                true,
                &mut r,
            )?;
        }
        // Phase 6b: the sun low in the west (17:40), where the light mask
        // picks side faces and shadows stretch (cascade 3's casters about
        // double), on both paths.
        renderer.set_environment(&Environment {
            time: SUNSET_TIME,
            ..day
        });
        for gpu_side in [false, true].into_iter().filter(|&g| !g || gpu_ok) {
            renderer.set_draw_path(if gpu_side {
                DrawPath::Gpu
            } else {
                DrawPath::Direct
            });
            bench_camera(
                &gpu,
                &mut renderer,
                &target,
                "sunset_spawn",
                spawn,
                frames,
                timestamps,
                false,
                &mut r,
            )?;
        }
        renderer.set_draw_path(DrawPath::Direct);
        renderer.set_environment(&day);
        // And at the game window's physical size on a Retina display
        // (1280×720 logical): receivers and post passes scale with pixels.
        let (nw, nh) = NATIVE_SIZE;
        renderer.resize(&gpu.device, nw, nh);
        let native = OffscreenTarget::new(&gpu.device, nw, nh);
        bench_camera(
            &gpu,
            &mut renderer,
            &native,
            "spawn_native",
            spawn,
            frames,
            timestamps,
            false,
            &mut r,
        )?;
        r.text("cam.spawn_native.resolution", &format!("{nw}x{nh}"));
        renderer.resize(&gpu.device, WIDTH, HEIGHT);
    }
    if section("static") {
        bench_edits(&gpu, &mut renderer, &mut world, &mut r);
    }
    if scene != Scene::Phase1 && section("static") {
        bench_sim(&mut world, &generator, &mut r);
        match &world_dir {
            Some(dir) => {
                bench_codec(&mut world, &generator, &mut r);
                bench_save(&gpu, opts, dir, &mut r)?;
            }
            None => r.text("save.skipped", "needs --world <empty dir>"),
        }
    }
    if section("static") {
        bench_ui(&gpu, &renderer, &target, frames, timestamps, &mut r)?;
    }
    drop(renderer);
    drop(world);
    if scene != Scene::Phase1 && section("edits") {
        bench_stream_edits(&gpu, opts, &mut r);
    }

    if scene != Scene::Phase1 {
        for (speed, diagonal) in FLY_RUNS.into_iter().filter(|_| section("fly")) {
            let world = world_dir
                .as_ref()
                .map(|d| d.join(format!("fly{}", speed as u32)));
            let run = FlyRun {
                key: format!("fly{}", speed as u32),
                speed,
                diagonal,
                edits: world.is_some(),
                world,
                reverse: false,
                lod: None,
                path: None,
            };
            fly(&gpu, &target, opts, &run, fly_seconds, timestamps, &mut r)?;
        }
        // Phase 6a A/B runs: without LOD, and each opaque draw path.
        let mut ab = vec![("fly200_nolod", 200.0, false, Some(0), None)];
        if !section("fly") {
            ab.clear();
        } else if gpu_ok {
            ab.push(("fly600_direct", 600.0, true, None, Some(DrawPath::Direct)));
            ab.push(("fly600_gpu", 600.0, true, None, Some(DrawPath::Gpu)));
        }
        for (key, speed, diagonal, lod, path) in ab {
            let run = FlyRun {
                key: key.into(),
                speed,
                diagonal,
                world: None,
                edits: false,
                reverse: false,
                lod,
                path,
            };
            fly(&gpu, &target, opts, &run, fly_seconds, timestamps, &mut r)?;
        }
        if let Some(d) = world_dir.as_ref().filter(|_| section("fly")) {
            // The with-world run above mixes two costs; separate them, and
            // stream the saved columns back from disk.
            let runs = [
                // World I/O (autosaves) without edits.
                (
                    "fly200_world_noedit",
                    Some(d.join("fly200_noedit")),
                    false,
                    false,
                ),
                // Edits (sync remesh + relight) without a world.
                ("fly200_edit_noworld", None, true, false),
                // Back along fly200's edited path: its columns load from disk.
                ("fly200_back", Some(d.join("fly200")), false, true),
            ];
            for (key, world, edits, reverse) in runs {
                let run = FlyRun {
                    key: key.into(),
                    speed: 200.0,
                    diagonal: false,
                    world,
                    edits,
                    reverse,
                    lod: None,
                    path: None,
                };
                fly(&gpu, &target, opts, &run, fly_seconds, timestamps, &mut r)?;
            }
        }
        if section("jump") {
            jump_radius(&gpu, &target, opts, JUMP, &mut r)?;
            lod_jump(&gpu, &target, opts, &mut r)?;
        }
        if section("lod") {
            bench_lod(&gpu, &target, opts, frames, timestamps, &mut r)?;
        }
        let mut probes = vec![24];
        if !section("probe") {
            probes.clear();
        }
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
    underwater: bool,
    r: &mut Report,
) -> anyhow::Result<()> {
    let (device, queue) = (&gpu.device, &gpu.queue);
    let camera = Camera::from_pose(pose);
    let gpu_path = renderer.draw_path() == DrawPath::Gpu;
    let path = if gpu_path { "gpu_path." } else { "" };
    let key = |k: &str| format!("cam.{name}.{path}{k}");
    let overlay = WorldOverlay {
        underwater,
        ..Default::default()
    };

    let mut frame = |ts: Option<crate::renderer::PassTimers<'_>>,
                     cts: Option<wgpu::ComputePassTimestampWrites<'_>>| {
        let t = Instant::now();
        let mut encoder = device.create_command_encoder(&Default::default());
        let info = renderer.render_with(
            queue,
            &mut encoder,
            &target.view,
            &camera,
            &overlay,
            ts,
            cts,
        );
        let cmd = encoder.finish();
        let record = t.elapsed();
        let idx = queue.submit([cmd]);
        (t, record, idx, info)
    };

    for _ in 0..WARMUP_FRAMES {
        frame(None, None);
    }
    device.poll(wgpu::PollType::wait_indefinitely())?;

    // Latency mode: one frame in flight, wait for each to finish.
    let queries = if timestamps {
        frames.min(wgpu::QUERY_SET_MAX_QUERIES / PASS_QUERIES)
    } else {
        0
    };
    let query_set = (queries > 0).then(|| {
        device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("bench timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: queries * PASS_QUERIES,
        })
    });
    // The GPU path's cull pass, timed separately.
    let cull_set = (queries > 0 && gpu_path).then(|| {
        device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("bench cull timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: queries * 2,
        })
    });
    let mut record = Vec::with_capacity(frames as usize);
    let mut total = Vec::with_capacity(frames as usize);
    let mut last_info = Default::default();
    for i in 0..frames {
        let ts = query_set
            .as_ref()
            .filter(|_| i < queries)
            .map(|qs| crate::renderer::PassTimers {
                set: qs,
                base: PASS_QUERIES * i,
            });
        let cts =
            cull_set
                .as_ref()
                .filter(|_| i < queries)
                .map(|qs| wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(2 * i),
                    end_of_pass_write_index: Some(2 * i + 1),
                });
        let (t, rec, idx, info) = frame(ts, cts);
        device.poll(wgpu::PollType::Wait {
            submission_index: Some(idx),
            timeout: None,
        })?;
        total.push(t.elapsed());
        record.push(rec);
        last_info = info;
    }
    let mut groups = match &query_set {
        Some(qs) => read_pass_timestamps(device, queue, qs, queries)?,
        None => Default::default(),
    };
    let mut cull_times = match &cull_set {
        Some(qs) => read_timestamps(device, queue, qs, queries)?,
        None => Vec::new(),
    };
    let v: crate::chunk_store::ViewStats = last_info.view;
    r.float(
        &key("merge_ratio"),
        v.unit_faces as f64 / v.quads.max(1) as f64,
    );
    r.float(
        &key("dark_share"),
        v.dark_quads as f64 / v.opaque_quads.max(1) as f64,
    );
    r.int(&key("meshlets"), last_info.meshlets as u64);

    r.int(&key("visible_chunks"), last_info.visible_chunks as u64);
    r.int(&key("draw_calls"), last_info.draw_calls as u64);
    r.int(&key("quads"), last_info.quads);
    r.int(&key("cutout_draws"), last_info.cutout_draws as u64);
    r.int(&key("cutout_quads"), last_info.cutout_quads);
    r.ms(&key("cull"), last_info.cull_time);
    r.stats(&key("cpu_record"), &mut record);
    r.stats(&key("frame"), &mut total);
    report_pass_groups(&key(""), &mut groups, r);
    let sh = last_info.shadow;
    r.int(&key("shadow_cascades"), sh.cascades as u64);
    if !gpu_path {
        for (c, q) in sh.quads.iter().take(sh.cascades as usize).enumerate() {
            r.int(&key(&format!("shadow_quads.c{c}")), *q);
        }
        r.ms(&key("shadow_cull_ms"), sh.cull_time);
    }

    // Throughput mode: back-to-back submits, at most 2 frames in flight.
    let start = Instant::now();
    let mut in_flight = VecDeque::new();
    for _ in 0..frames {
        let (_, _, idx, _) = frame(None, None);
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
    if gpu_path {
        r.stats(&key("gpu_cull"), &mut cull_times);
        // The GPU's visible meshlet counts per list against the CPU
        // reference.
        let view = renderer.view_cull(&camera, underwater);
        let (ms, slots, info) = renderer.chunk_store().cull_mirror();
        let mut cpu = [0u64; DRAW_LISTS];
        for e in ms {
            let s = e[0] as usize;
            let o = slots[s];
            let slot = SlotView {
                origin: IVec3::new(o[0], o[1], o[2]),
                owner: info[s][0],
                fades: info[s][1],
            };
            if let Some(l) = meshlet_list(e, &slot, &view) {
                cpu[l as usize] += 1;
            }
        }
        let (mut gpu_count, mut mismatch) = (0u64, 0u64);
        for (k, list) in [
            DrawList::Opaque,
            DrawList::Fade,
            DrawList::Cutout,
            DrawList::LodWater,
        ]
        .into_iter()
        .enumerate()
        {
            let off = crate::gpu_cull::CullView::args_offset(list) + 4;
            let n = read_u32(device, queue, renderer.cull_args(), off)? as u64;
            gpu_count += n;
            mismatch += n.abs_diff(cpu[k]);
        }
        r.int(&key("meshlets_visible"), gpu_count);
        r.int(
            &key("meshlets_visible.cutout"),
            cpu[DrawList::Cutout as usize],
        );
        r.int(
            &key("meshlets_visible.lod_water"),
            cpu[DrawList::LodWater as usize],
        );
        r.int(&key("cull_mismatch"), mismatch);
    }
    Ok(())
}

/// Reads one `u32` at `offset` of `buf` (needs `COPY_SRC`), blocking.
fn read_u32(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buf: &wgpu::Buffer,
    offset: u64,
) -> anyhow::Result<u32> {
    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("u32 readback"),
        size: 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buf, offset, &rb, 0, 4);
    queue.submit([encoder.finish()]);
    rb.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map readback"));
    device.poll(wgpu::PollType::wait_indefinitely())?;
    let v = {
        let data = rb.slice(..).get_mapped_range()?;
        u32::from_le_bytes([data[0], data[1], data[2], data[3]])
    };
    rb.unmap();
    Ok(v)
}

/// Phase 6b quality sweep at one camera (direct path): shadows off, low and
/// high (`cam.X.shadows_{q}.*`), then bloom off (`cam.X.bloom_off.*`),
/// and the memory of the maps and the post chain at the default settings.
#[allow(clippy::too_many_arguments)]
fn quality_sweep(
    gpu: &Gpu,
    renderer: &mut Renderer,
    target: &OffscreenTarget,
    name: &str,
    pose: CamPose,
    frames: u32,
    timestamps: bool,
    r: &mut Report,
) -> anyhow::Result<()> {
    use crate::settings::ShadowQuality;
    let base = renderer.environment();
    let path = renderer.draw_path();
    renderer.set_draw_path(DrawPath::Direct);
    let n = (frames / 2).max(10);
    for q in [ShadowQuality::Off, ShadowQuality::Low, ShadowQuality::High] {
        let mut env = base;
        env.settings.shadows = q;
        renderer.set_environment(&env);
        let key = format!("{name}.shadows_{}", q.name());
        bench_camera(gpu, renderer, target, &key, pose, n, timestamps, false, r)?;
        r.int(
            &format!("cam.{key}.mem.shadow_bytes"),
            renderer.shadow_bytes(),
        );
    }
    let mut env = base;
    env.settings.bloom = false;
    renderer.set_environment(&env);
    bench_camera(
        gpu,
        renderer,
        target,
        &format!("{name}.bloom_off"),
        pose,
        n,
        timestamps,
        false,
        r,
    )?;
    renderer.set_environment(&base);
    // One default frame to allocate what the defaults use.
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    renderer.render(
        &gpu.queue,
        &mut encoder,
        &target.view,
        &Camera::from_pose(pose),
        &WorldOverlay::default(),
        None,
    );
    gpu.queue.submit([encoder.finish()]);
    r.int("mem.shadow_bytes", renderer.shadow_bytes());
    r.int("mem.post_bytes", renderer.post_bytes());
    renderer.set_draw_path(path);
    Ok(())
}

/// Queries per frame of a `PassTimers` block.
const PASS_QUERIES: u32 = 2 * crate::renderer::PASS_GROUPS;

/// GPU timings of a run's frames, from their `PassTimers` blocks.
#[derive(Default)]
struct PassTimes {
    /// Per pass group (shadow, world, bloom, tonemap), each pass's
    /// begin-to-end interval. On tile-based GPUs (Apple) these overlap: a
    /// pass's begin is stamped before its dependency on the previous pass's
    /// fragment work resolves, so an empty pass can read 0.2 ms when frames
    /// are pipelined, and their sum overcounts (it exceeded the frame's wall
    /// time). Compare passes by throughput deltas instead.
    groups: [Vec<Duration>; 4],
    /// Per frame, the first begin to the last end: the frame's GPU span,
    /// which can't double count (`total_gpu`).
    span: Vec<Duration>,
}

/// The GPU span of one frame's timestamp pairs (`[begin, end]` per pass
/// group, in ticks): the earliest written begin to the latest end; `None`
/// when no pair was written. Unwritten (0) or non-monotonic pairs are
/// skipped.
fn frame_span(pairs: &[[u64; 2]]) -> Option<u64> {
    let valid = pairs.iter().filter(|[a, b]| *a != 0 && b >= a);
    let start = valid.clone().map(|p| p[0]).min()?;
    let end = valid.map(|p| p[1]).max()?;
    Some(end - start)
}

/// Resolves `frames` frames' `PassTimers` blocks (see [`PassTimes`]).
/// Unwritten or non-monotonic pairs are dropped (empty passes give 0).
fn read_pass_timestamps(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    qs: &wgpu::QuerySet,
    frames: u32,
) -> anyhow::Result<PassTimes> {
    let n = frames * PASS_QUERIES;
    let bytes =
        (n as u64 * wgpu::QUERY_SIZE as u64).next_multiple_of(wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT);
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
    encoder.resolve_query_set(qs, 0..n, &resolve, 0);
    encoder.copy_buffer_to_buffer(&resolve, 0, &readback, 0, bytes);
    queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map timestamps"));
    device.poll(wgpu::PollType::wait_indefinitely())?;
    let period = queue.get_timestamp_period() as f64;
    let dur = |t: u64| Duration::from_nanos((t as f64 * period) as u64);
    let mut out = PassTimes::default();
    {
        let data = readback.slice(..).get_mapped_range()?;
        let ticks: &[u64] = bytemuck::cast_slice(&data);
        let pairs = ticks[..n as usize].as_chunks::<2>().0;
        for (i, [start, end]) in pairs.iter().enumerate() {
            if *start != 0 && end >= start {
                out.groups[i % 4].push(dur(end - start));
            }
        }
        for frame in pairs.chunks(4) {
            out.span.extend(frame_span(frame).map(dur));
        }
    }
    readback.unmap();
    Ok(out)
}

/// Reports pass-group GPU times under `prefix`: `gpu` (the world pass, the
/// Phase 6a key), `shadow_gpu`, `bloom_gpu`, `tonemap_gpu` (intervals that
/// overlap on tile-based GPUs, see [`PassTimes`]) and `total_gpu` (the
/// frame's GPU span, not their sum).
fn report_pass_groups(prefix: &str, t: &mut PassTimes, r: &mut Report) {
    let [shadow, world, bloom, tone] = &mut t.groups;
    r.stats(&format!("{prefix}gpu"), world);
    r.stats(&format!("{prefix}shadow_gpu"), shadow);
    r.stats(&format!("{prefix}bloom_gpu"), bloom);
    r.stats(&format!("{prefix}tonemap_gpu"), tone);
    r.stats(&format!("{prefix}total_gpu"), &mut t.span);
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
fn bench_stream_edits(gpu: &Gpu, mut opts: WorldOpts, r: &mut Report) {
    // Edits are full-detail work: no LOD rings to settle around them.
    opts.gfx.lod_levels = 0;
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
        // The same edit meshed serially (`VOXEN_SYNC_MESH=0`): what the
        // parallel SyncMesher saves.
        streamer.set_sync_mesher(SyncMesher::new(0));
        case(
            "corner_glow_serial",
            [(lamp, Block::Glowstone), (lamp, Block::Air)],
            world,
            streamer,
            renderer,
        );
        streamer.set_sync_mesher(SyncMesher::new(SyncMesher::default_helpers()));
        r.int("edit.sync_helpers", SyncMesher::default_helpers() as u64);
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
                menu_open: false,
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
        &format!("{prefix}mem.shadow_bytes"),
        s.renderer.shadow_bytes(),
    );
    r.int(&format!("{prefix}mem.post_bytes"), s.renderer.post_bytes());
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
    // Blocks, light and every GPU allocation the renderer holds: the quad
    // pool and slots, the shadow maps and the HDR target with its bloom
    // chain.
    r.int(
        &format!("{prefix}mem.total_bytes"),
        st.block_bytes
            + light_bytes
            + store.gpu_bytes()
            + s.renderer.shadow_bytes()
            + s.renderer.post_bytes(),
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
/// One fly-through: its report key, speed and direction, the world
/// directory if any (autosaves every 2 s of game time), whether to edit
/// (a block every 10 frames), and whether to fly the path backwards from
/// its end (over a forward run's saved columns).
struct FlyRun {
    key: String,
    speed: f64,
    diagonal: bool,
    world: Option<std::path::PathBuf>,
    edits: bool,
    reverse: bool,
    /// LOD levels (`None`: the options' default).
    lod: Option<u8>,
    /// Opaque draw path (`None`: what `auto` picks in play).
    path: Option<DrawPath>,
}

fn fly(
    gpu: &Gpu,
    target: &OffscreenTarget,
    opts: WorldOpts,
    run: &FlyRun,
    seconds: f64,
    timestamps: bool,
    r: &mut Report,
) -> anyhow::Result<()> {
    let speed = run.speed;
    let k = |s: &str| format!("{}.{s}", run.key);
    let store = match &run.world {
        Some(d) => {
            let (wd, _) = WorldDir::open(d, opts.seed, false)?;
            Some(wd.into_store()?)
        }
        None => None,
    };
    let with_world = store.is_some();
    let mut opts = opts;
    if let Some(l) = run.lod {
        opts.gfx.lod_levels = l;
    }
    let mut session = StreamSession::with_store(gpu, WIDTH, HEIGHT, opts, store);
    let path = run.path.unwrap_or_else(|| {
        crate::gpu_cull::resolve(opts.gfx.draw_path, gpu_path_supported(&gpu.adapter), true)
    });
    session.renderer.set_draw_path(path);
    // Like play: cascades re-render only when they change, the far ones
    // staggered.
    session.renderer.set_shadow_cache(true);
    session.renderer.set_shadow_stagger(true);
    let mut start_pose = fly_start(&Generator::new(opts.seed));
    let mut dir = if run.diagonal {
        start_pose.yaw_deg = 45.0;
        DVec3::new(1.0, 0.0, 1.0).normalize()
    } else {
        DVec3::X
    };
    if run.reverse {
        start_pose.pos += dir * speed * seconds;
        start_pose.yaw_deg += 180.0;
        dir = -dir;
    }
    let mut camera = Camera::from_pose(start_pose);
    let (fog_start, fog_end) = view_fog(session.streamer.config().radius, opts.gfx.lod_levels);
    // Full detail's own fog: its lag and holes, comparable with Phase 5b
    // whatever LOD covers.
    let (full_start, full_end) = crate::atmosphere::fog_range(session.streamer.config().radius);

    let t = Instant::now();
    let view = session.view(&camera);
    session.settle(gpu, &view);
    session.apply_view_fog();
    r.ms(&k("settle"), t.elapsed());
    r.text(&k("draw_path"), path.name());
    r.int(&k("lod.levels"), session.streamer.lod_levels() as u64);
    let lod_before = session.streamer.lod_stats();
    let mut dark = (0u64, 0u64);
    let (mut fade_draws, mut fades_max) = (0u64, 0usize);
    let mut settle_light = session.streamer.take_light_samples();
    r.int(&k("radius"), session.streamer.config().radius as u64);
    r.float(&k("speed_blocks_per_s"), speed);

    let frames = (seconds * FLY_HZ).round() as usize;
    let period = Duration::from_secs_f64(1.0 / FLY_HZ);
    let mut frame_times = Vec::with_capacity(frames);
    let mut tick_times = Vec::with_capacity(frames);
    let mut apply_times = Vec::with_capacity(frames);
    let mut lags = Vec::with_capacity(frames);
    let mut full_lags = Vec::with_capacity(frames);
    let (mut full_holes, mut full_lag_frames) = (0u64, 0u64);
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
        (frames as u32).min(wgpu::QUERY_SET_MAX_QUERIES / PASS_QUERIES)
    } else {
        0
    };
    let query_set = (queries > 0).then(|| {
        gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("fly timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: queries * PASS_QUERIES,
        })
    });
    let mut save_times = Vec::new();
    let (mut cascades_rendered, mut shadow_prep) = (0u64, Vec::with_capacity(frames));
    let mut cascades_staggered = 0u64;
    for i in 0..frames as u32 {
        let start = Instant::now();
        camera.pos += dir * (speed / FLY_HZ);
        {
            if run.edits && i % 10 == 5 {
                // A block on the surface below the camera.
                let (x, z) = (camera.pos.x.floor() as i32, camera.pos.z.floor() as i32);
                if let Some(y) = session.world.highest_solid(x, z) {
                    let p = IVec3::new(x, y + 1, z);
                    if let Some(d) = session.world.set_block(p, Block::Log) {
                        let mut sink = RendererSink {
                            renderer: &mut session.renderer,
                            device: &gpu.device,
                            queue: &gpu.queue,
                        };
                        let rec = [EditRecord { pos: p, old: d.old }];
                        session.streamer.apply_edit(
                            &mut session.world,
                            &rec,
                            d.as_slice(),
                            &mut sink,
                        );
                    }
                }
            }
            if with_world && i % 120 == 119 {
                let t = Instant::now();
                session.streamer.snapshot_dirty(&session.world);
                save_times.push(t.elapsed());
            }
        }
        let view = session.view(&camera);
        session.tick(gpu, &view);
        let tick = start.elapsed();
        let st = session.streamer.stats();
        let ts = query_set
            .as_ref()
            .filter(|_| i < queries)
            .map(|qs| crate::renderer::PassTimers {
                set: qs,
                base: PASS_QUERIES * i,
            });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let info = session.renderer.render(
            &gpu.queue,
            &mut encoder,
            &target.view,
            &camera,
            &WorldOverlay::default(),
            ts,
        );
        dark.0 += info.view.dark_quads;
        dark.1 += info.view.opaque_quads;
        cascades_rendered += info.shadow.rendered as u64;
        cascades_staggered += info.shadow.staggered as u64;
        shadow_prep.push(info.shadow.cull_time);
        fade_draws += info.fade_draws as u64;
        fades_max = fades_max.max(session.streamer.lod_stats().fades_active);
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
        let full = session.streamer.nearest_full_detail_hole(&view);
        let full_lag = full.map_or(0.0, |h| (full_end - h).max(0.0)) as f64;
        full_lag_frames += (full_lag > 0.0) as u64;
        full_lags.push(full_lag);
        full_holes += full.is_some_and(|h| h < full_start) as u64;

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
    let mut groups = match &query_set {
        Some(qs) => read_pass_timestamps(&gpu.device, &gpu.queue, qs, queries)?,
        None => Default::default(),
    };
    {
        let n = groups.groups.iter().map(Vec::len).min().unwrap_or(0);
        // Bloom + tonemap intervals (they can overlap the world pass's
        // tail; `total_gpu` is the frame's span, never a sum).
        let mut post: Vec<Duration> = (0..n)
            .map(|i| groups.groups[2][i] + groups.groups[3][i])
            .collect();
        let mut total = std::mem::take(&mut groups.span);
        let groups = &mut groups.groups;
        let gpu_pass = &mut groups[1];
        r.int(
            &k("gpu_pass_over_16_6"),
            gpu_pass.iter().filter(|d| **d > FRAME_BUDGET).count() as u64,
        );
        // The world pass (the Phase 6a key), then the new groups.
        r.stats_max(&k("gpu_pass"), gpu_pass);
        r.stats_max(&k("shadow_gpu"), &mut groups[0]);
        r.stats_max(&k("post_gpu"), &mut post);
        r.stats_max(&k("total_gpu"), &mut total);
    }
    r.float(
        &k("shadow.cascades_per_frame"),
        cascades_rendered as f64 / frames.max(1) as f64,
    );
    r.float(
        &k("shadow.staggered_per_frame"),
        cascades_staggered as f64 / frames.max(1) as f64,
    );
    r.stats_max(&k("shadow.prepare_ms"), &mut shadow_prep);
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
    full_lags.sort_by(f64::total_cmp);
    let pick = |pct: usize| full_lags[(full_lags.len() * pct / 100).min(full_lags.len() - 1)];
    r.float(&k("full_lag_blocks.p50"), pick(50));
    r.float(&k("full_lag_blocks.max"), *full_lags.last().unwrap_or(&0.0));
    r.int(&k("full_lag_blocks.frames_nonzero"), full_lag_frames);
    r.int(&k("full_hole_inside_fog_start_frames"), full_holes);
    r.float(&k("pending.avg"), pending_sum as f64 / frames as f64);
    r.int(&k("pending.max"), pending_max as u64);
    r.float(&k("in_flight.avg"), flight_sum as f64 / frames as f64);
    r.int(&k("stale_dropped"), after.stale_dropped);
    r.int(&k("rejected"), after.rejected);
    if with_world {
        r.int(&k("io_loads"), after.columns_from_disk);
        let (mut loads, _) = session.streamer.take_io_samples();
        let mut loads: Vec<Duration> = loads
            .drain(..)
            .map(|us| Duration::from_micros(us as u64))
            .collect();
        r.stats_max(&k("io_load.per_column"), &mut loads);
        r.int(&k("saves"), after.saves_sent);
        r.stats_max(&k("autosave_main"), &mut save_times);
        session
            .streamer
            .store_mut()
            .flush_blocking(Duration::from_secs(60))
            .map_err(|e| anyhow::anyhow!("flush: {e:?}"))?;
    }
    let lod_after = session.streamer.lod_stats();
    if lod_after.levels > 0 {
        r.float(
            &k("lod.tiles_per_s"),
            per_s(lod_after.applied, lod_before.applied),
        );
        r.int(&k("lod.tiles"), lod_after.tiles.iter().sum::<u32>() as u64);
        r.int(&k("lod.quads"), lod_after.quads);
        r.int(&k("lod.rejected"), lod_after.rejected);
        r.float(&k("lod.fade_draws.avg"), fade_draws as f64 / frames as f64);
        r.int(&k("lod.fades_active.max"), fades_max as u64);
    }
    r.float(&k("dark_share"), dark.0 as f64 / dark.1.max(1) as f64);
    report_memory(&session, &k(""), r);
    Ok(())
}

/// Far-terrain LOD at spawn (R from the options) with 3 and 4 levels: tile
/// counts, job costs, quads and memory, the settle after full detail, and
/// the `lod_horizon` camera on both draw paths.
#[allow(clippy::too_many_arguments)]
fn bench_lod(
    gpu: &Gpu,
    target: &OffscreenTarget,
    opts: WorldOpts,
    frames: u32,
    timestamps: bool,
    r: &mut Report,
) -> anyhow::Result<()> {
    let g = Generator::new(opts.seed);
    let spawn = worldgen::spawn_pose(&g);
    for levels in [3u8, 4] {
        let pre = if levels == 3 { "lod" } else { "lod4" };
        let k = |s: &str| format!("{pre}.{s}");
        let mut o = opts;
        o.gfx.lod_levels = 0;
        let mut session = StreamSession::new(gpu, WIDTH, HEIGHT, o);
        let camera = Camera::from_pose(spawn);
        let view = session.view(&camera);
        let t = Instant::now();
        session.settle(gpu, &view);
        r.ms(&k("full_detail_settle"), t.elapsed());
        let radius = session.streamer.config().radius;
        session.renderer.reserve_quads(
            &gpu.device,
            &gpu.queue,
            crate::stream::reserve_quads_with_lod(radius, levels),
        );
        session.streamer.request_lod_levels(levels);
        let t = Instant::now();
        session.settle(gpu, &view);
        r.ms(&k("settle"), t.elapsed());
        let st = session.streamer.lod_stats();
        r.int(&k("levels"), st.levels as u64);
        r.int(&k("ring_tiles"), crate::lod::ring_tiles(radius) as u64);
        r.float(
            &k("fog_end"),
            crate::lod::lod_fog_end(radius, levels) as f64,
        );
        for l in 0..levels as usize {
            r.int(&format!("{pre}.tiles.L{}", l + 1), st.tiles[l] as u64);
            r.int(&format!("{pre}.quads.L{}", l + 1), st.quads_by_level[l]);
        }
        r.int(&k("quads"), st.quads);
        r.float(
            &k("merge_ratio"),
            st.unit_faces as f64 / st.quads.max(1) as f64,
        );
        let samples = session.streamer.take_lod_samples();
        let (mut gen_t, mut mesh_t): (Vec<Duration>, Vec<Duration>) =
            samples.iter().copied().unzip();
        let mut job: Vec<Duration> = samples.iter().map(|(a, b)| *a + *b).collect();
        r.stats_max(&k("gen_per_tile"), &mut gen_t);
        r.stats_max(&k("mesh_per_tile"), &mut mesh_t);
        r.stats_max(&k("job"), &mut job);
        let tiles: u64 = st.tiles.iter().map(|&n| n as u64).sum();
        r.int(&k("gpu_bytes"), 16 * st.quads + 32 * tiles * 6);
        // Tile records (hash map entries) and modified-column summaries.
        r.int(
            &k("cpu_bytes"),
            tiles * 64
                + session.streamer.summary_count() as u64
                    * crate::lod::sample::ColumnSummary::BYTES as u64,
        );
        r.int(&k("summaries"), session.streamer.summary_count() as u64);
        r.int(&k("rejected"), st.rejected);
        session.apply_view_fog();
        // The spawn view toward the horizon, and the fly-throughs' start
        // (180 blocks up, looking 10° down over every ring).
        let views = [
            (
                format!("{pre}_horizon"),
                CamPose {
                    pitch_deg: -5.0,
                    ..spawn
                },
            ),
            (format!("{pre}_fly_view"), fly_start(&g)),
        ];
        for (name, pose) in views {
            let view = session.view(&Camera::from_pose(pose));
            session.settle(gpu, &view);
            session.renderer.set_draw_path(DrawPath::Direct);
            bench_camera(
                gpu,
                &mut session.renderer,
                target,
                &name,
                pose,
                frames,
                timestamps,
                false,
                r,
            )?;
            if name.ends_with("_horizon") {
                quality_sweep(
                    gpu,
                    &mut session.renderer,
                    target,
                    &name,
                    pose,
                    frames,
                    timestamps,
                    r,
                )?;
            }
            if gpu_path_supported(&gpu.adapter) {
                session.renderer.set_draw_path(DrawPath::Gpu);
                bench_camera(
                    gpu,
                    &mut session.renderer,
                    target,
                    &name,
                    pose,
                    frames,
                    timestamps,
                    false,
                    r,
                )?;
            }
            if name.ends_with("_horizon") {
                // The low sun: the most casters (the shadow budget's
                // worst case, design §20.3).
                let day = session.renderer.environment();
                session.renderer.set_environment(&Environment {
                    time: SUNSET_TIME,
                    ..day
                });
                for g in [false, true] {
                    if g && !gpu_path_supported(&gpu.adapter) {
                        continue;
                    }
                    session.renderer.set_draw_path(if g {
                        DrawPath::Gpu
                    } else {
                        DrawPath::Direct
                    });
                    bench_camera(
                        gpu,
                        &mut session.renderer,
                        target,
                        &format!("{name}_sunset"),
                        pose,
                        frames,
                        timestamps,
                        false,
                        r,
                    )?;
                }
                session.renderer.set_environment(&day);
            }
        }
    }
    Ok(())
}

/// Turning LOD on (0 → 3 levels) in a settled session at the fly start:
/// paced frames until the rings are settled (`fill`) and the fog has
/// followed them out to the LOD horizon (`fog_out`).
fn lod_jump(
    gpu: &Gpu,
    target: &OffscreenTarget,
    opts: WorldOpts,
    r: &mut Report,
) -> anyhow::Result<()> {
    let k = |s: &str| format!("lod_jump0_3.{s}");
    let mut o = opts;
    o.gfx.lod_levels = 0;
    let mut session = StreamSession::new(gpu, WIDTH, HEIGHT, o);
    let camera = Camera::from_pose(fly_start(&Generator::new(opts.seed)));
    let view = session.view(&camera);
    session.settle(gpu, &view);
    let radius = session.streamer.config().radius;
    session.renderer.reserve_quads(
        &gpu.device,
        &gpu.queue,
        crate::stream::reserve_quads_with_lod(radius, 3),
    );
    session.streamer.request_lod_levels(3);
    let target_end = crate::lod::lod_fog_end(radius, 3);
    let mut fog_end = fog_range(radius).1;
    let period = Duration::from_secs_f64(1.0 / FLY_HZ);
    let (mut ticks, mut cpu) = (Vec::new(), Vec::new());
    let mut fog_done = None;
    let start = Instant::now();
    let mut deadline = start;
    while start.elapsed() < Duration::from_secs(60) {
        let t = Instant::now();
        session.tick(gpu, &view);
        ticks.push(t.elapsed());
        fog_end = follow_fog_end(
            fog_end,
            target_end,
            session.streamer.nearest_hole_all_around(&view),
        );
        session
            .renderer
            .set_atmosphere(crate::atmosphere::fog_ending_at(fog_end));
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
        if session.streamer.is_settled() && fog_done.is_some() {
            break;
        }
        deadline += period;
        let now = Instant::now();
        if deadline > now {
            std::thread::sleep(deadline - now);
        } else {
            deadline = now;
        }
        gpu.device.poll(wgpu::PollType::Poll)?;
    }
    r.ms(&k("fill"), start.elapsed());
    r.int(&k("frames"), ticks.len() as u64);
    if let Some(d) = fog_done {
        r.ms(&k("fog_out"), d);
    }
    r.stats_max(&k("stream.tick"), &mut ticks);
    r.stats_max(&k("frame_cpu"), &mut cpu);
    gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
    Ok(())
}

/// The static region's ocean, 3 blocks under the surface looking along it:
/// the underwater fog and the surface seen from below.
fn underwater_pose(g: &Generator) -> Option<CamPose> {
    use crate::worldgen::terrain::SEA_LEVEL;
    let p = worldgen::spawn_column(g);
    let w = worldgen::find_column_step(g, p, 8, |c, _, _| c.h <= SEA_LEVEL - 8, 200)?;
    Some(CamPose {
        pos: DVec3::new(w.x as f64 + 0.5, SEA_LEVEL as f64 - 2.0, w.y as f64 + 0.5),
        yaw_deg: 0.0,
        pitch_deg: 20.0,
    })
}

/// Column payload costs on 200 surface-edited columns of the static
/// region: encode + compress and decompress + decode per column, and sizes
/// with the palette encoding and with raw ids (design §4.1).
fn bench_codec(world: &mut World, g: &Generator, r: &mut Report) {
    let cols = worldgen::big_region_columns(g);
    let (mut enc, mut dec) = (Vec::new(), Vec::new());
    let (mut bytes, mut raw_bytes, mut rawid_bytes) = (Vec::new(), Vec::new(), Vec::new());
    let mut raw = Vec::new();
    for &col in cols.iter().take(200) {
        let o = col.origin();
        let (x, z) = (o.x + 16, o.y + 16);
        if let Some(y) = world.highest_solid(x, z) {
            world.set_block(IVec3::new(x, y + 1, z), Block::Log);
        }
        let chunks: Vec<_> = (0..8)
            .map(|cy| world.chunk_arc(col.chunk(cy)).cloned().expect("loaded"))
            .collect();
        let chunks: [std::sync::Arc<Chunk>; 8] = chunks.try_into().expect("8 chunks");
        let t = Instant::now();
        raw.clear();
        encode_column_with(&chunks, &mut raw, Encoding::Palette);
        let (codec, packed) = compress(&raw);
        enc.push(t.elapsed());
        let t = Instant::now();
        let back = decompress(codec, &packed, raw.len()).and_then(|b| decode_column(&b));
        dec.push(t.elapsed());
        assert!(back.is_ok());
        bytes.push(packed.len() as u64);
        raw_bytes.push(raw.len() as u64);
        let mut ids = Vec::new();
        encode_column_with(&chunks, &mut ids, Encoding::RawIds);
        rawid_bytes.push(compress(&ids).1.len() as u64);
    }
    r.stats_us("save.encode", &mut enc);
    r.us("save.encode.p50", Summary::of(&mut enc).p50);
    r.stats_us("save.decode", &mut dec);
    r.us("save.decode.p50", Summary::of(&mut dec).p50);
    let avg = |v: &[u64]| v.iter().sum::<u64>() / v.len().max(1) as u64;
    r.int("save.bytes_per_col.avg", avg(&bytes));
    r.int("save.bytes_per_col.max", *bytes.iter().max().unwrap_or(&0));
    r.int("save.raw_bytes_per_col.avg", avg(&raw_bytes));
    r.int("save.bytes_per_col_rawids.avg", avg(&rawid_bytes));
}

/// Saving and loading through the game's own path, in scratch worlds
/// under `dir`: autosave main-thread cost and flush time for 200 dirty
/// columns (5 rounds), region writes, the open-time index scan, and the R
/// settle at the fly start with every disc column edited, from disk vs
/// generated.
fn bench_save(gpu: &Gpu, opts: WorldOpts, dir: &Path, r: &mut Report) -> anyhow::Result<()> {
    let world_path = dir.join("load");
    let g = Generator::new(opts.seed);
    let camera = Camera::from_pose(fly_start(&g));
    let disc: Vec<crate::chunk::ColumnPos> = {
        let c = crate::chunk::ColumnPos::of_block(camera.pos.x as i32, camera.pos.z as i32);
        let rr = opts.radius as i32;
        let mut v = Vec::new();
        for dz in -rr..=rr {
            for dx in -rr..=rr {
                if dx * dx + dz * dz <= rr * rr {
                    v.push(crate::chunk::ColumnPos(c.0 + glam::IVec2::new(dx, dz)));
                }
            }
        }
        v
    };
    let edit_columns = |session: &mut StreamSession, cols: &[crate::chunk::ColumnPos], b: Block| {
        for col in cols {
            let o = col.origin();
            let (x, z) = (o.x + 16, o.y + 16);
            let Some(y) = session.world.highest_solid(x, z) else {
                continue;
            };
            // Replace the block placed last round, or place on the surface.
            let top = session.world.get_block(IVec3::new(x, y, z));
            let p = if matches!(top, Block::Log | Block::Gravel) {
                IVec3::new(x, y, z)
            } else {
                IVec3::new(x, y + 1, z)
            };
            if let Some(d) = session.world.set_block(p, b) {
                let mut sink = RendererSink {
                    renderer: &mut session.renderer,
                    device: &gpu.device,
                    queue: &gpu.queue,
                };
                let rec = [EditRecord { pos: p, old: d.old }];
                session
                    .streamer
                    .apply_edit(&mut session.world, &rec, d.as_slice(), &mut sink);
            }
        }
    };
    {
        let (wd, _) = WorldDir::open(&world_path, opts.seed, false)?;
        let mut session =
            StreamSession::with_store(gpu, WIDTH, HEIGHT, opts, Some(wd.into_store()?));
        let view = session.view(&camera);
        session.settle(gpu, &view);
        let (mut main, mut flush) = (Vec::new(), Vec::new());
        for round in 0..5 {
            let b = if round % 2 == 0 {
                Block::Log
            } else {
                Block::Gravel
            };
            edit_columns(&mut session, &disc[..200.min(disc.len())], b);
            let t = Instant::now();
            let n = session.streamer.snapshot_dirty(&session.world);
            main.push(t.elapsed());
            session
                .streamer
                .store_mut()
                .flush_blocking(Duration::from_secs(60))
                .map_err(|e| anyhow::anyhow!("flush: {e:?}"))?;
            flush.push(t.elapsed());
            session.tick(gpu, &view);
            if round == 0 {
                r.int("save.autosave_columns", n as u64);
            }
        }
        r.stats_us("save.autosave_main", &mut main);
        r.stats_max("save.flush", &mut flush);
        // Every disc column edited and saved, for the load comparison.
        edit_columns(&mut session, &disc, Block::Log);
        session.streamer.snapshot_dirty(&session.world);
        session
            .streamer
            .store_mut()
            .flush_blocking(Duration::from_secs(60))
            .map_err(|e| anyhow::anyhow!("flush: {e:?}"))?;
        session.tick(gpu, &view);
        let (_, regions) = session.streamer.take_io_samples();
        let mut writes: Vec<Duration> = regions
            .iter()
            .map(|&(_, w, _)| Duration::from_micros(w as u64))
            .collect();
        r.int("save.region_writes", writes.len() as u64);
        r.stats_max("save.region_write", &mut writes);
        let region_bytes: u64 = regions.iter().map(|&(_, _, b)| b as u64).sum();
        r.int(
            "save.region_bytes.avg",
            region_bytes / regions.len().max(1) as u64,
        );
    }
    // Load from disk.
    let (wd, _) = WorldDir::open(&world_path, opts.seed, false)?;
    r.ms("save.index", wd.index_time);
    r.int("save.indexed_columns", wd.on_disk.len() as u64);
    let mut session = StreamSession::with_store(gpu, WIDTH, HEIGHT, opts, Some(wd.into_store()?));
    let view = session.view(&camera);
    let t = Instant::now();
    session.settle(gpu, &view);
    r.ms("load.settle.disk", t.elapsed());
    let st = session.streamer.stats();
    r.int("load.columns_from_disk", st.columns_from_disk);
    r.int("load.columns_generated", st.columns_generated);
    r.int("load.disk_fallbacks", st.disk_fallbacks);
    let (loads, _) = session.streamer.take_io_samples();
    let mut per_col: Vec<Duration> = loads
        .iter()
        .map(|&u| Duration::from_micros(u as u64))
        .collect();
    if !per_col.is_empty() {
        r.stats_us("load.per_column", &mut per_col);
    }
    let light: Duration = session
        .streamer
        .take_light_samples()
        .iter()
        .map(|l| l.0)
        .sum();
    r.ms("load.light_sum.disk", light);
    drop(session);
    // The same settle generated (no store).
    let mut session = StreamSession::new(gpu, WIDTH, HEIGHT, opts);
    let t = Instant::now();
    session.settle(gpu, &view);
    r.ms("load.settle.gen", t.elapsed());
    let light: Duration = session
        .streamer
        .take_light_samples()
        .iter()
        .map(|l| l.0)
        .sum();
    r.ms("load.light_sum.gen", light);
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
    let levels = opts.gfx.lod_levels;
    let target_end = crate::lod::lod_fog_end(to, levels);
    let mut fog_end = crate::lod::lod_fog_end(from, levels);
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
            false,
            r,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `total_gpu` is the frame's span: overlapping pass intervals (tile-
    /// based GPUs) are not double counted, unwritten pairs are skipped.
    #[test]
    fn frame_span_never_sums_overlaps() {
        // Shadow 100..400, world 300..900 (overlapping), bloom unwritten,
        // tonemap 850..1000.
        let f = [[100, 400], [300, 900], [0, 0], [850, 1000]];
        assert_eq!(frame_span(&f), Some(900));
        let sum: u64 = f.iter().filter(|p| p[0] != 0).map(|p| p[1] - p[0]).sum();
        assert!(sum > 900, "the old sum overcounted: {sum}");
        assert_eq!(frame_span(&[[0, 0]; 4]), None);
        assert_eq!(
            frame_span(&[[5, 3], [10, 20]]),
            Some(10),
            "non-monotonic pair skipped"
        );
    }

    #[test]
    fn sunset_time_is_17_40() {
        assert_eq!(SUNSET_TIME, crate::sim::time::parse_time("17:40").unwrap());
    }
}
