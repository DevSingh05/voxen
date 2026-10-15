//! A play session: world, streamer, simulation, clock and camera, glued
//! together the same way for the window (`app.rs`) and headless input
//! scripts (`headless::run_script`). GPU-free: it reaches the GPU only
//! through a [`MeshSink`]. See `docs/design/phase4-player.md` §3.4.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use glam::{DVec3, IVec2, IVec3, Vec2};

use crate::autopilot::{AutoEdit, autopilot_edit, autopilot_pose, yaw_at};
use crate::block::Block;
use crate::camera::Camera;
use crate::cli::{SaveOpts, WorldOpts};
use crate::input::Input;
use crate::light::edit::EditRecord;
use crate::renderer::Environment;
use crate::save::WorldDir;
use crate::save::meta::{PlayerMeta, WorldMeta, format_meta, unix_now};
use crate::save::store::ColumnStore;
use crate::settings::GraphicsSettings;
use crate::sim::clock::{FixedClock, TICK, TICK_HZ};
use crate::sim::physics::eye_in_water;
use crate::sim::raycast::{Hit, raycast};
use crate::sim::time::{DAY_TICKS, DayClock, rate_for};
use crate::sim::{AppliedEdit, Command, REACH, ScriptedPose, Sim, TickInput};
use crate::stream::{MeshSink, StreamView, Streamer};
use crate::ui::hud::{DebugInfo, held_name_alpha};
use crate::world::World;
use crate::worldgen::Generator;
use crate::worldgen::terrain::sample_column;

/// Where and how the player starts.
#[derive(Clone, Copy, Debug)]
pub struct Spawn {
    /// Feet guess; the sim stands the player on the loaded column.
    pub feet: DVec3,
    /// Surface height of the spawn column (autopilot altitude).
    pub surface: i32,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
}

/// What one frame of the session did, for the frame-time log and F3.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameReport {
    pub ticks: u32,
    /// Ticks (movement, held repeats) minus edit remeshing.
    pub sim: Duration,
    /// Synchronous edit remeshes.
    pub edit: Duration,
    pub stream: Duration,
    /// Autosave's main-thread part (snapshotting dirty columns).
    pub save: Duration,
    pub remeshed: u32,
    pub frozen: bool,
}

/// How long exit and script saves wait for the I/O thread.
pub const SAVE_FLUSH_TIMEOUT: Duration = Duration::from_secs(30);

/// A world directory behind the session (`--world`).
pub struct SaveState {
    pub dir: PathBuf,
    /// The world's metadata as opened: seed, generator, creation time and
    /// unknown keys are written back as they are.
    pub meta: WorldMeta,
    /// The directory had no world yet.
    pub created: bool,
    /// Sim ticks between autosaves; 0 = off.
    pub autosave_ticks: u64,
    /// Written as the world's `day.paused` instead of the sim's: scripts
    /// pause the clock for stable output, which mustn't freeze the world's
    /// day in later play. `None` (play, or a script's `time run|pause`):
    /// the sim's.
    pub day_paused_kept: Option<bool>,
    next_autosave: u64,
}

impl SaveState {
    /// Opens (or creates) the world of `save.world`, if any: the column
    /// store to stream with and the save state. A conflicting `--seed`, a
    /// different generator version, a newer format or a world in use are
    /// errors with their message.
    pub fn open(
        save: &SaveOpts,
        opts: &WorldOpts,
    ) -> anyhow::Result<Option<(ColumnStore, SaveState)>> {
        let Some(dir) = &save.world else {
            return Ok(None);
        };
        let (wd, meta) = WorldDir::open(dir, opts.seed, opts.seed_given)?;
        let (created, index_time) = (wd.created, wd.index_time);
        let store = wd
            .into_store()
            .with_context(|| format!("starting the I/O thread for {}", dir.display()))?;
        log::info!(
            "world {}: {} (seed {:#x}), {} stored columns indexed in {:.1} ms",
            dir.display(),
            if created { "created" } else { "opened" },
            meta.seed,
            store.stored_on_disk(),
            index_time.as_secs_f64() * 1e3
        );
        Ok(Some((
            store,
            SaveState {
                dir: dir.clone(),
                meta,
                created,
                autosave_ticks: (save.autosave_s * TICK_HZ as f64).round() as u64,
                next_autosave: 0,
                day_paused_kept: None,
            },
        )))
    }
}

struct Autopilot {
    spawn: DVec3,
    surface: i32,
    /// Sim tick at which the flight started.
    start: u64,
    /// The last block broken, to restore.
    broken: Option<(IVec3, Block)>,
}

pub struct Session {
    pub world: World,
    pub streamer: Streamer,
    pub sim: Sim,
    pub clock: FixedClock,
    /// Rendered view: the interpolated eye, with the look (owned by the
    /// camera, applied per frame from mouse deltas).
    pub camera: Camera,
    /// The block under the crosshair, from the rendered eye (what you see is
    /// what you edit).
    pub target: Option<Hit>,
    pub eye_in_water: bool,
    /// Settle streaming on every update instead of a budgeted tick: scripts
    /// run deterministically this way.
    pub settle: bool,
    /// Graphics settings (F8-F10); the leaves mode goes through
    /// [`Session::set_graphics`], which remeshes.
    pub gfx: GraphicsSettings,
    /// A menu is open (Phase 6b): no ticks (player, day and water
    /// animation hold still) and no commands, while streaming and
    /// rendering go on so setting changes fill in behind the menu.
    pub paused: bool,
    spawn: Spawn,
    autopilot: Option<Autopilot>,
    /// For the F3 biome: the generator, and the last lookup (recomputed only
    /// when the player's block column changes).
    generator: Option<Arc<Generator>>,
    biome: Option<(IVec2, &'static str)>,
    /// The world directory, if any (`--world`).
    pub save: Option<SaveState>,
    /// Effective (sky, block) light at the eye, eased per tick: the
    /// underwater fog's colour.
    eye_light: Vec2,
    /// Tick and eye position of the last easing step (a jump snaps).
    eye_light_at: Option<(u64, DVec3)>,
}

impl Session {
    pub fn new(streamer: Streamer, spawn: Spawn) -> Self {
        let eye = spawn.feet + DVec3::new(0.0, crate::sim::player::EYE, 0.0);
        let (yaw, pitch) = (spawn.yaw_deg.to_radians(), spawn.pitch_deg.to_radians());
        Self {
            world: World::streamed(),
            streamer,
            sim: Sim::new(spawn.feet, yaw, pitch),
            clock: FixedClock::default(),
            camera: Camera::new(eye, yaw, pitch),
            target: None,
            eye_in_water: false,
            settle: false,
            gfx: GraphicsSettings::default(),
            paused: false,
            spawn,
            autopilot: None,
            generator: None,
            biome: None,
            save: None,
            eye_light: Vec2::new(15.0, 0.0),
            eye_light_at: None,
        }
    }

    /// Attaches a world directory and restores what it saved: the player
    /// (a new world spawns as usual), the sim tick and the day clock.
    pub fn with_save(mut self, mut save: SaveState) -> Self {
        let m = &save.meta;
        if let Some(p) = &m.player {
            self.sim.restore(p);
            self.camera.yaw = p.yaw;
            self.camera.pitch = p.pitch;
            self.camera.pos = self.sim.render_eye(1.0);
        }
        self.sim.tick = m.tick;
        self.sim.day = DayClock {
            ticks: m.day_ticks,
            rate: rate_for(m.day_minutes),
            paused: m.day_paused,
        };
        save.next_autosave = m.tick + save.autosave_ticks;
        self.streamer.set_sim_tick(m.tick);
        self.save = Some(save);
        self
    }

    /// The metadata to write now: the opened world's, with the current
    /// clock and player.
    pub fn meta_now(&self) -> Option<WorldMeta> {
        let st = self.save.as_ref()?;
        let mut m = st.meta.clone();
        m.saved = unix_now();
        m.tick = self.sim.tick;
        m.day_ticks = self.sim.day.ticks;
        m.day_minutes = DAY_TICKS / (self.sim.day.rate * 60.0 * TICK_HZ as f64);
        m.day_paused = st.day_paused_kept.unwrap_or(self.sim.day.paused);
        m.player = Some(PlayerMeta {
            // Mouse look is per frame: the camera's angles are the latest.
            yaw: self.camera.yaw,
            pitch: self.camera.pitch,
            ..self.sim.player_state()
        });
        Some(m)
    }

    /// Saves: snapshots every dirty column (written on the I/O thread) and
    /// the metadata. `flush` waits for the writes (exit, scripts); `None`
    /// returns at once (autosave: the main thread only clones `Arc`s).
    /// Returns the columns sent. An error without a world directory.
    pub fn save(&mut self, flush: Option<Duration>) -> anyhow::Result<usize> {
        let Some(meta) = self.meta_now() else {
            bail!("no world to save (run with --world <dir>)");
        };
        let n = self.streamer.snapshot_dirty(&self.world);
        let store = self.streamer.store_mut();
        store.write_meta(format_meta(&meta));
        if let Some(t) = flush {
            store
                .flush_blocking(t)
                .map_err(|_| anyhow::anyhow!("saving timed out after {t:?}"))?;
            self.streamer.poll_io();
            let failed = self.streamer.unsaved_count();
            if failed > 0 {
                bail!(
                    "{failed} edited columns couldn't be written (see the errors above); they stay in memory and are retried by the next save"
                );
            }
        }
        Ok(n)
    }

    /// Ends the session: every column unloads (dirty ones are stored, like
    /// any unload), the metadata is written and the writes are waited for.
    /// Every chunk leaves `sink`. Without a world directory only the
    /// unload happens. An error if any edited column couldn't be written
    /// (after one retry), so the loss reaches the exit status.
    pub fn close(&mut self, sink: &mut impl MeshSink) -> anyhow::Result<()> {
        let meta = self.meta_now();
        self.streamer.unload_all(&mut self.world, sink);
        let Some(meta) = meta else {
            return Ok(());
        };
        let store = self.streamer.store_mut();
        store.write_meta(format_meta(&meta));
        store
            .flush_blocking(SAVE_FLUSH_TIMEOUT)
            .map_err(|_| anyhow::anyhow!("saving timed out after {SAVE_FLUSH_TIMEOUT:?}"))?;
        self.streamer.poll_io();
        // Failed writes are `Unsaved` store entries now (every column is
        // unloaded): one retry, then the loss is an error, not a log line.
        if self.streamer.unsaved_count() > 0 {
            let tick = self.sim.tick;
            let store = self.streamer.store_mut();
            store.retry_unsaved(tick);
            store
                .flush_blocking(SAVE_FLUSH_TIMEOUT)
                .map_err(|_| anyhow::anyhow!("saving timed out after {SAVE_FLUSH_TIMEOUT:?}"))?;
            self.streamer.poll_io();
        }
        let failed = self.streamer.unsaved_count();
        if failed > 0 {
            bail!(
                "{failed} edited columns couldn't be written (see the errors above); their edits are lost when this session ends"
            );
        }
        Ok(())
    }

    /// Enables the F3 biome lookup.
    pub fn with_generator(mut self, g: Arc<Generator>) -> Self {
        self.generator = Some(g);
        self
    }

    /// Puts the player back at the spawn guess, to be stood on the ground
    /// by the next tick (walk mode).
    pub fn respawn(&mut self) {
        let yaw = self.camera.yaw;
        let pitch = self.camera.pitch;
        let hotbar = self.sim.hotbar;
        let tick = self.sim.tick;
        let day = self.sim.day;
        self.sim = Sim::new(self.spawn.feet, yaw, pitch);
        self.sim.hotbar = hotbar;
        self.sim.tick = tick;
        self.sim.day = day;
    }

    /// Applies graphics settings; a leaves-mode or AO change remeshes
    /// everything in the background.
    pub fn set_graphics(&mut self, gfx: GraphicsSettings) {
        self.gfx = gfx;
        self.streamer
            .set_mesh_opts(&mut self.world, gfx.mesh_opts());
        self.streamer.request_lod_levels(gfx.lod_levels);
    }

    /// What the renderer needs this frame: the time of day `alpha` of the
    /// way to the next tick, and the settings.
    pub fn environment(&self, alpha: f64) -> Environment {
        Environment {
            time: self.sim.day.at(alpha),
            settings: self.gfx,
            water_tick: self.sim.tick as f64 + alpha,
            eye_light: self.eye_light,
        }
    }

    /// Alpha of the held-item name now.
    pub fn held_name_alpha(&self) -> u8 {
        self.sim
            .slot_changed_at
            .map_or(0, |t| held_name_alpha(self.sim.tick.saturating_sub(t)))
    }

    /// The gameplay and streaming fields of the F3 overlay; the caller adds
    /// timing and GPU fields.
    pub fn debug_info(&mut self, drawn: u32) -> DebugInfo {
        let p = &self.sim.player;
        let col = IVec2::new(p.feet.x.floor() as i32, p.feet.z.floor() as i32);
        let biome = match (&self.generator, self.biome) {
            (_, Some((at, name))) if at == col => name,
            (Some(g), _) => {
                let name = sample_column(g, col.x, col.y).biome.name();
                self.biome = Some((col, name));
                name
            }
            (None, _) => "-",
        };
        let st = self.streamer.stats();
        DebugInfo {
            version: env!("CARGO_PKG_VERSION"),
            tps: crate::sim::clock::TICK_HZ,
            feet: p.feet,
            yaw_deg: self.camera.yaw.to_degrees(),
            pitch_deg: self.camera.pitch.to_degrees(),
            biome,
            mode: p.mode.name(),
            sprinting: p.sprinting,
            sneaking: p.sneaking,
            on_ground: p.on_ground,
            in_water: p.in_water,
            frozen: p.frozen || !p.spawned,
            target: self.target,
            radius: self.streamer.config().radius,
            drawn,
            loaded_chunks: st.loaded_chunks,
            columns: st.loaded_columns,
            saved_columns: st.saved_columns,
            in_flight: st.in_flight,
            pending: st.pending,
            rejected: st.rejected,
            edits: self.sim.edits,
            last_remesh_ms: st.last_edit_time.as_secs_f64() * 1e3,
            last_remesh_chunks: st.last_edit_chunks,
            last_relight_ms: st.last_relight.as_secs_f64() * 1e3,
            last_light_chunks: st.last_light_chunks,
            day_ticks: self.sim.day.ticks,
            day_paused: self.sim.day.paused,
            light_feet: self.world.light_at(p.feet.floor().as_ivec3()),
            light_target: self
                .target
                .map(|t| t.pos + t.face.map_or(glam::IVec3::ZERO, |f| f.normal().into()))
                .and_then(|q| self.world.light_at(q)),
            gfx: self.gfx,
            lit_columns: st.lit_columns,
            light_jobs: st.light_jobs,
            lod_levels: self.streamer.lod_levels(),
            lod_tiles: self.streamer.lod_stats().tiles,
            lod_quads: self.streamer.lod_stats().quads,
            ..Default::default()
        }
    }

    /// One frame: run the ticks due, then update the view (interpolated
    /// eye, streaming, target).
    pub fn frame(
        &mut self,
        dt: f64,
        input: &mut Input,
        aspect: f32,
        sink: &mut impl MeshSink,
    ) -> FrameReport {
        let mut r = FrameReport::default();
        // Paused: the clock holds (alpha too), no ticks run.
        let n = if self.paused {
            0
        } else {
            self.clock.advance(dt)
        };
        r.ticks = n;
        let t = Instant::now();
        for _ in 0..n {
            let ti = input.take_tick_input(self.camera.yaw, self.camera.pitch, self.target);
            self.step(&ti, sink, &mut r);
        }
        r.sim = t.elapsed().saturating_sub(r.edit);
        if let Some(st) = &mut self.save
            && st.autosave_ticks > 0
            && self.sim.tick >= st.next_autosave
        {
            // Tick-based: deterministic, and paused with the sim.
            st.next_autosave = self.sim.tick + st.autosave_ticks;
            let t = Instant::now();
            if let Err(e) = self.save(None) {
                log::error!("autosave failed: {e:#}");
            }
            r.save = t.elapsed();
        }
        self.update_view(self.clock.alpha(), aspect, sink, &mut r);
        r
    }

    /// One tick with `ti`; edits are remeshed at once.
    pub fn step(&mut self, ti: &TickInput, sink: &mut impl MeshSink, r: &mut FrameReport) {
        if self.paused {
            return;
        }
        if self.autopilot.is_some() {
            self.autopilot_tick(sink, r);
            return;
        }
        let ev = self.sim.tick(&mut self.world, ti);
        self.streamer.set_sim_tick(self.sim.tick);
        r.frozen |= ev.frozen;
        for e in ev.edits {
            self.remesh(&e, sink, r);
        }
    }

    /// Places the camera at the interpolated eye, streams around it and
    /// recomputes the target.
    pub fn update_view(
        &mut self,
        alpha: f64,
        aspect: f32,
        sink: &mut impl MeshSink,
        r: &mut FrameReport,
    ) {
        self.camera.pos = self.sim.render_eye(alpha);
        if let Some(a) = &self.autopilot {
            // Smooth look between ticks: the heading is a function of time.
            let t = ((self.sim.tick - a.start) as f64 - 1.0 + alpha).max(0.0) * TICK;
            self.camera.yaw = yaw_at(t) as f32;
        }
        let t = Instant::now();
        let view = StreamView::new(&self.camera, aspect);
        if self.settle {
            self.streamer.settle(&mut self.world, &view, sink);
        } else {
            self.streamer.tick(&mut self.world, &view, sink);
        }
        r.stream = t.elapsed();
        self.target = raycast(
            &self.world,
            self.camera.pos,
            self.camera.forward().as_dvec3(),
            REACH,
        );
        self.eye_in_water = eye_in_water(&self.world, self.camera.pos);
        self.ease_eye_light();
    }

    /// Eases the eye's light toward the light of the block it is in, 30% per
    /// tick (tick-based, so scripts are deterministic); a jump of more than
    /// 8 blocks (spawn, teleport, reload) snaps. Unloaded or above the
    /// world: full sky.
    fn ease_eye_light(&mut self) {
        let target = self
            .world
            .light_at(self.camera.pos.floor().as_ivec3())
            .map_or(Vec2::new(15.0, 0.0), |(s, b)| Vec2::new(s as f32, b as f32));
        match self.eye_light_at {
            Some((tick, pos)) if pos.distance(self.camera.pos) <= 8.0 => {
                for _ in 0..self.sim.tick.saturating_sub(tick).min(40) {
                    self.eye_light += (target - self.eye_light) * 0.3;
                }
            }
            _ => self.eye_light = target,
        }
        self.eye_light_at = Some((self.sim.tick, self.camera.pos));
    }

    /// Applies the GPU-free part of new user settings (Phase 6b §9.1):
    /// graphics (remesh, LOD rings), the render distance and the field of
    /// view. The caller handles its renderer (quad reserve, draw path,
    /// fog), the surface and the UI scale.
    pub fn apply_settings(&mut self, s: &crate::user_settings::UserSettings) {
        let mut gfx = s.gfx;
        // Debug-only settings stay as the session has them.
        gfx.greedy = self.gfx.greedy;
        gfx.ambient = self.gfx.ambient;
        if gfx != self.gfx {
            self.set_graphics(gfx);
        }
        if s.render_distance != self.streamer.config().radius {
            self.streamer.set_radius(s.render_distance);
        }
        self.camera.fov_y = (s.fov_deg as f32).to_radians();
    }

    /// A press-edge command (click), applied and remeshed now.
    pub fn command(&mut self, cmd: Command, sink: &mut impl MeshSink) -> Option<AppliedEdit> {
        if self.paused {
            return None;
        }
        let e = self.sim.command(&mut self.world, cmd)?;
        self.remesh(&e, sink, &mut FrameReport::default());
        Some(e)
    }

    /// A direct edit through the same path as play (scripts' `set`).
    pub fn set_block(&mut self, p: IVec3, b: Block, sink: &mut impl MeshSink) -> bool {
        let Some(dirty) = self.world.set_block(p, b) else {
            return false;
        };
        let e = AppliedEdit {
            pos: p,
            block: b,
            dirty,
        };
        self.remesh(&e, sink, &mut FrameReport::default());
        true
    }

    /// Sets every block of the box `a..=b` (scripts' `fill`), then remeshes
    /// all affected chunks once. Returns the blocks changed; unloaded ones
    /// are skipped.
    pub fn fill(&mut self, a: IVec3, b: IVec3, block: Block, sink: &mut impl MeshSink) -> usize {
        let (lo, hi) = (a.min(b), a.max(b));
        let mut dirty = Vec::new();
        let mut edits = Vec::new();
        // y outermost, from the bottom: one relight batch either way.
        for y in lo.y..=hi.y {
            for z in lo.z..=hi.z {
                for x in lo.x..=hi.x {
                    let p = IVec3::new(x, y, z);
                    if let Some(d) = self.world.set_block(p, block) {
                        dirty.extend_from_slice(d.as_slice());
                        edits.push(EditRecord { pos: p, old: d.old });
                    }
                }
            }
        }
        dirty.sort_unstable();
        dirty.dedup();
        if !edits.is_empty() {
            self.streamer
                .apply_edit(&mut self.world, &edits, &dirty, sink);
        }
        edits.len()
    }

    fn remesh(&mut self, e: &AppliedEdit, sink: &mut impl MeshSink, r: &mut FrameReport) {
        log::debug!("edit: {:?} at {}", e.block, e.pos);
        let t = Instant::now();
        let edits = [EditRecord {
            pos: e.pos,
            old: e.dirty.old,
        }];
        r.remeshed += self
            .streamer
            .apply_edit(&mut self.world, &edits, e.dirty.as_slice(), sink)
            .sync_chunks;
        r.edit += t.elapsed();
    }

    /// Starts the scripted flight from the spawn (`--autopilot`).
    pub fn start_autopilot(&mut self) {
        self.autopilot = Some(Autopilot {
            spawn: self.spawn.feet,
            surface: self.spawn.surface,
            start: self.sim.tick,
            broken: None,
        });
        let pose = autopilot_pose(0, self.spawn.feet, self.spawn.surface);
        self.sim.teleport(pose.feet);
        self.camera.pitch = pose.pitch;
        self.camera.yaw = pose.yaw;
    }

    /// Seconds flown by the autopilot, if it runs.
    pub fn autopilot_seconds(&self) -> Option<f64> {
        self.autopilot
            .as_ref()
            .map(|a| (self.sim.tick - a.start) as f64 * TICK)
    }

    fn autopilot_tick(&mut self, sink: &mut impl MeshSink, r: &mut FrameReport) {
        let a = self.autopilot.as_ref().expect("autopilot runs");
        let rel = self.sim.tick - a.start + 1;
        let pose = autopilot_pose(rel, a.spawn, a.surface);
        self.sim.set_scripted(ScriptedPose {
            feet: pose.feet,
            yaw: pose.yaw,
            pitch: pose.pitch,
        });
        self.camera.pitch = pose.pitch;
        let edit = match autopilot_edit(rel) {
            Some(AutoEdit::Break) => {
                let (x, z) = (pose.feet.x.floor() as i32, pose.feet.z.floor() as i32);
                self.world.highest_solid(x, z).filter(|&y| y >= 0).map(|y| {
                    let p = IVec3::new(x, y, z);
                    let b = self.world.get_block(p);
                    self.autopilot.as_mut().unwrap().broken = Some((p, b));
                    (p, Block::Air)
                })
            }
            Some(AutoEdit::Restore) => self.autopilot.as_mut().unwrap().broken.take(),
            None => None,
        };
        if let Some((p, b)) = edit
            && let Some(dirty) = self.world.set_block(p, b)
        {
            let e = AppliedEdit {
                pos: p,
                block: b,
                dirty,
            };
            self.remesh(&e, sink, r);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::player::MoveMode;
    use crate::stream::{StreamConfig, Upsert};
    use crate::worldgen::{ColumnSource, GenScratch, GeneratedColumn};
    use std::sync::Arc;

    /// Flat stone up to y 63 everywhere: feet rest at 64.
    struct Flat;
    impl ColumnSource for Flat {
        fn generate_column(
            &self,
            _: crate::chunk::ColumnPos,
            _: &mut GenScratch,
        ) -> GeneratedColumn {
            let chunks = std::array::from_fn(|cy| {
                let b = if cy < 2 { Block::Stone } else { Block::Air };
                Arc::new(crate::chunk::Chunk::uniform(b))
            });
            GeneratedColumn { chunks }
        }
    }

    #[derive(Default)]
    struct NullSink;
    impl MeshSink for NullSink {
        fn upsert(&mut self, _: &crate::mesh::ChunkMesh) -> Upsert {
            Upsert::Applied
        }
        fn remove(&mut self, _: crate::chunk::ChunkPos) {}
    }

    fn session() -> (Session, NullSink) {
        let streamer = Streamer::new(StreamConfig::new(4, 2), Arc::new(Flat), 2);
        let spawn = Spawn {
            feet: DVec3::new(0.5, 80.0, 0.5),
            surface: 63,
            yaw_deg: 0.0,
            pitch_deg: 0.0,
        };
        let mut s = Session::new(streamer, spawn);
        s.settle = true;
        let mut sink = NullSink;
        s.update_view(1.0, 1.0, &mut sink, &mut FrameReport::default());
        (s, sink)
    }

    fn ticks(s: &mut Session, sink: &mut NullSink, ti: TickInput, n: u32) {
        for _ in 0..n {
            let mut r = FrameReport::default();
            s.step(&ti, sink, &mut r);
            s.update_view(1.0, 1.0, sink, &mut r);
        }
    }

    /// A menu pauses the simulation (Phase 6b): no ticks, the day and the
    /// player hold still, commands are refused, while streaming still
    /// follows a new render distance.
    #[test]
    fn paused_freezes_the_sim_but_streams() {
        let (mut s, mut sink) = session();
        ticks(&mut s, &mut sink, TickInput::default(), 3);
        s.sim.day.paused = false;
        let (tick, day, feet) = (s.sim.tick, s.sim.day.ticks, s.sim.player.feet);
        s.paused = true;
        let mut input = Input::default();
        for _ in 0..10 {
            let r = s.frame(0.1, &mut input, 1.0, &mut sink);
            assert_eq!(r.ticks, 0);
        }
        let walk = TickInput {
            forward: true,
            ..Default::default()
        };
        ticks(&mut s, &mut sink, walk, 5);
        assert_eq!(
            (s.sim.tick, s.sim.day.ticks, s.sim.player.feet),
            (tick, day, feet)
        );
        s.camera.pitch = (-60f32).to_radians();
        s.update_view(1.0, 1.0, &mut sink, &mut FrameReport::default());
        let t = s.target.expect("looking at the floor");
        assert!(
            s.command(Command::Break(t), &mut sink).is_none(),
            "no edits while paused"
        );
        // The radius changes and the stream fills in behind the menu.
        let us = crate::user_settings::UserSettings {
            render_distance: 6,
            fov_deg: 90,
            ..Default::default()
        };
        s.apply_settings(&us);
        s.update_view(1.0, 1.0, &mut sink, &mut FrameReport::default());
        assert_eq!(s.streamer.config().radius, 6);
        assert!((s.camera.fov_y - 90f32.to_radians()).abs() < 1e-6);
        assert!(s.streamer.is_settled());
        s.paused = false;
        let r = s.frame(0.1, &mut input, 1.0, &mut sink);
        assert!(r.ticks >= 1);
    }

    #[test]
    fn spawns_on_the_ground_and_walks() {
        let (mut s, mut sink) = session();
        ticks(&mut s, &mut sink, TickInput::default(), 3);
        assert_eq!(s.sim.player.feet.y, 64.0);
        assert!(s.sim.player.on_ground);
        let walk = TickInput {
            forward: true,
            ..Default::default()
        };
        ticks(&mut s, &mut sink, walk, 100);
        // ≈ 21.6 blocks in 100 ticks (accelerating from rest).
        assert!(
            (s.sim.player.feet.x - 0.5 - 21.3).abs() < 0.6,
            "{}",
            s.sim.player.feet.x
        );
    }

    #[test]
    fn click_edits_show_through_the_session() {
        let (mut s, mut sink) = session();
        ticks(&mut s, &mut sink, TickInput::default(), 3);
        s.camera.pitch = (-60f32).to_radians();
        s.update_view(1.0, 1.0, &mut sink, &mut FrameReport::default());
        let t = s.target.expect("looking at the floor");
        assert_eq!(t.block, Block::Stone);
        let e = s.command(Command::Break(t), &mut sink).expect("broken");
        assert_eq!(s.world.get_block(e.pos), Block::Air);
        assert!(s.streamer.stats().last_edit_chunks >= 1);
        // Fly toggle via F.
        let f = TickInput {
            toggle_fly: true,
            ..Default::default()
        };
        ticks(&mut s, &mut sink, f, 1);
        assert_eq!(s.sim.player.mode, MoveMode::Fly);
    }

    #[test]
    fn autopilot_flies_and_edits() {
        let (mut s, mut sink) = session();
        s.start_autopilot();
        ticks(&mut s, &mut sink, TickInput::default(), 25);
        assert!((s.autopilot_seconds().unwrap() - 1.25).abs() < 1e-9);
        assert!(s.sim.player.feet.y > 100.0);
        assert!(
            s.sim.edits == 0,
            "autopilot edits bypass the sim's counters"
        );
        // Tick 10 broke a block, tick 20 restored it: the floor is whole.
        assert!(s.streamer.stats().edit_remeshed >= 2);
    }

    fn press(f: impl FnOnce(&mut TickInput)) -> TickInput {
        let mut t = TickInput::default();
        f(&mut t);
        t
    }

    /// The `place_pillar` script's moves, without a GPU: jump, place under
    /// the feet near the top of the jump, land; five times.
    #[test]
    fn pillar_up() {
        let (mut s, mut sink) = session();
        ticks(&mut s, &mut sink, TickInput::default(), 3);
        s.camera.pitch = (-89.9f32).to_radians();
        s.update_view(1.0, 1.0, &mut sink, &mut FrameReport::default());
        let t = s.target.unwrap();
        assert!(
            s.command(Command::Place(t), &mut sink).is_none(),
            "inside the player"
        );
        for i in 0..5 {
            let jump = press(|t| {
                t.jump = true;
                t.jump_pressed = true;
            });
            ticks(&mut s, &mut sink, jump, 1);
            ticks(&mut s, &mut sink, TickInput::default(), 3);
            let t = s.target.unwrap();
            assert!(
                s.command(Command::Place(t), &mut sink).is_some(),
                "jump {i}"
            );
            ticks(&mut s, &mut sink, TickInput::default(), 12);
            assert_eq!(s.sim.player.feet.y, 65.0 + i as f64);
        }
        assert!(s.sim.player.on_ground);
    }

    /// The `fly_toggle` script: double-tap jump flies, landing walks.
    #[test]
    fn double_tap_flies_and_landing_walks() {
        let (mut s, mut sink) = session();
        ticks(&mut s, &mut sink, TickInput::default(), 3);
        let tap = press(|t| {
            t.jump = true;
            t.jump_pressed = true;
        });
        ticks(&mut s, &mut sink, tap, 1);
        ticks(&mut s, &mut sink, TickInput::default(), 2);
        ticks(&mut s, &mut sink, tap, 1);
        assert_eq!(s.sim.player.mode, MoveMode::Fly);
        ticks(&mut s, &mut sink, press(|t| t.jump = true), 10);
        assert!(s.sim.player.feet.y > 66.0);
        ticks(&mut s, &mut sink, press(|t| t.sneak = true), 60);
        assert_eq!(s.sim.player.mode, MoveMode::Walk);
        assert_eq!(s.sim.player.feet.y, 64.0);
    }

    /// The `edit_persist` script: an edit survives unloading its column.
    #[test]
    fn edits_persist_across_unload() {
        let (mut s, mut sink) = session();
        ticks(&mut s, &mut sink, TickInput::default(), 3);
        let p = IVec3::new(2, 64, 0);
        assert!(s.set_block(p, Block::Log, &mut sink));
        s.sim.teleport(DVec3::new(600.5, 100.0, 0.5));
        s.sim.player.set_mode(MoveMode::Fly);
        ticks(&mut s, &mut sink, TickInput::default(), 2);
        assert_eq!(s.world.block_if_loaded(p), None, "unloaded");
        assert_eq!(s.streamer.stats().saved_columns, 1);
        s.sim.teleport(DVec3::new(0.5, 64.0, 0.5));
        ticks(&mut s, &mut sink, TickInput::default(), 2);
        assert_eq!(s.world.get_block(p), Block::Log);
    }
}
