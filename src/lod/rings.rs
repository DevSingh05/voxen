//! The LOD tile state machine (pure, generic over `MeshSink`; owned by the
//! `Streamer`; `docs/design/phase6a-performance.md` §7.8).
//!
//! Per tile: absent → requested (a ticket in flight) → ready (a mesh
//! applied). A ready tile marked `refresh` keeps drawing its old mesh while
//! a newer request is in flight (mesh options changed, a modified column's
//! summary arrived). Each frame, after the full-detail work:
//! 1. finished tiles are applied under a small budget;
//! 2. owner masks of the tiles whose coverage changed are recomputed and
//!    sent to the sink (event-driven: a change dirties a chain of tiles);
//! 3. tiles past `keep` retire once something else covers their ground;
//! 4. missing wanted tiles are requested, finest level and nearest first,
//!    up to [`LOD_IN_FLIGHT`] outstanding.

use std::time::{Duration, Instant};

use glam::IVec2;
use rustc_hash::{FxHashMap, FxHashSet};

use super::coverage::{CoverageInput, chain_of_column, chain_of_tile, covered, owner_mask};
use super::mesh::LodMesh;
use super::{Footprint, LodKey, keep, ring_offsets, ring_tiles, wanted};
use crate::chunk::ColumnPos;
use crate::stream::{DrawState, FADE_SECONDS, MeshSink, Upsert, fade_code};

/// LOD jobs outstanding at most (per pool: `max(2 × workers, 16)`).
pub fn lod_in_flight(workers: usize) -> usize {
    (2 * workers).max(16)
}

/// Per-frame apply budget for finished tiles.
pub const LOD_APPLY_TILES: usize = 16;
pub const LOD_APPLY_TIME: Duration = Duration::from_micros(500);
pub const LOD_APPLY_BYTES: usize = 2 << 20;

#[derive(Clone, Copy, Debug, Default)]
struct Tile {
    /// The request whose job is outstanding, if any.
    ticket: Option<u64>,
    /// A finished request waiting in `results` to be applied (budgeted):
    /// no new request until it lands, or an older result could replace a
    /// newer one.
    landed: Option<u64>,
    /// A mesh is applied.
    ready: bool,
    /// Wants a newer mesh (requested when a slot is free).
    refresh: bool,
    /// Last owner mask sent to the sink.
    mask: u8,
    quads: u32,
    unit_faces: u32,
    /// Its job panicked or the source can't sample it: never retried.
    failed: bool,
    /// Per quadrant: an active cross-fade (in = true) and its age (s).
    fades: [Option<(bool, f32)>; 4],
    /// Retired: fading out, then removed. Coverage no longer counts it, so
    /// whatever replaces it fades in at the same time.
    dying: bool,
    /// Its owner mask has been computed since it became ready.
    shown: bool,
}

impl Tile {
    /// What the sink draws: owned quadrants plus those still fading out,
    /// with their fade codes.
    fn draw_state(&self) -> DrawState {
        let mut st = DrawState {
            owned: self.mask,
            fades: [0; 4],
        };
        for (q, f) in self.fades.iter().enumerate() {
            if let Some((fade_in, age)) = *f {
                st.owned |= 1 << q;
                st.fades[q] = fade_code(fade_in, age);
            }
        }
        st
    }
}

/// Counters for the title, F3 and the bench.
#[derive(Clone, Copy, Debug, Default)]
pub struct LodStats {
    pub levels: u8,
    /// Resident tiles and ready ones, per level 1..=4 (index level − 1).
    pub tiles: [u32; 4],
    pub ready: [u32; 4],
    pub quads: u64,
    /// Quads per level, and visible faces before merging (merge ratio).
    pub quads_by_level: [u64; 4],
    pub unit_faces: u64,
    pub in_flight: usize,
    /// Wanted tiles not requested yet.
    pub pending: usize,
    pub applied: u64,
    pub stale: u64,
    pub rejected: u64,
    /// Tiles waiting for a modified column's summary.
    pub waiting: usize,
    pub retiring: usize,
    /// Tiles cross-fading (or fading out to retire).
    pub fades_active: usize,
}

/// What the rings ask the streamer for.
pub trait RingsHost {
    /// The full-detail column is shown.
    fn drawn(&self, col: ColumnPos) -> bool;
}

struct Cover<'a, H: RingsHost> {
    tiles: &'a FxHashMap<LodKey, Tile>,
    host: &'a H,
}

impl<H: RingsHost> CoverageInput for Cover<'_, H> {
    fn drawn(&self, col: ColumnPos) -> bool {
        self.host.drawn(col)
    }
    fn ready(&self, key: LodKey) -> bool {
        self.tiles.get(&key).is_some_and(|t| t.ready && !t.dying)
    }
}

/// A tile request the streamer turns into a job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub key: LodKey,
    pub ticket: u64,
    /// Covers ground near the camera that full detail doesn't show yet.
    pub urgent: bool,
}

pub struct LodRings {
    levels: u8,
    /// Full-detail radius (chunks) and the ring radius (tiles).
    radius: u32,
    r: i32,
    offsets: Vec<IVec2>,
    tiles: FxHashMap<LodKey, Tile>,
    next_ticket: u64,
    in_flight: usize,
    max_in_flight: usize,
    results: Vec<LodMesh>,
    /// Tiles whose owner mask may have changed.
    dirty: FxHashSet<LodKey>,
    /// Camera tile per level at the last sweep (index level − 1).
    centers: [Option<LodKey>; 4],
    /// Tiles past `keep`, waiting for their ground to be covered.
    retiring: FxHashSet<LodKey>,
    /// Nothing to request until something changes.
    idle: bool,
    /// Tiles with an active fade or dying.
    fading: FxHashSet<LodKey>,
    stats: LodStats,
    /// Sum of resident tiles' quads.
    quads: u64,
}

impl LodRings {
    pub fn new(levels: u8, radius: u32, workers: usize) -> Self {
        let mut s = Self::empty(radius, workers);
        s.levels = levels.min(super::MAX_LEVELS);
        s.set_radius(radius);
        s
    }

    /// No levels and no ring offsets: allocation-free, a stand-in while
    /// the streamer lends its rings out (it schedules them every frame;
    /// computing the offsets there was a sort of thousands of offsets per
    /// frame).
    pub fn empty(radius: u32, workers: usize) -> Self {
        Self {
            levels: 0,
            radius,
            r: 0,
            offsets: Vec::new(),
            tiles: FxHashMap::default(),
            next_ticket: 1,
            in_flight: 0,
            max_in_flight: lod_in_flight(workers),
            results: Vec::new(),
            dirty: FxHashSet::default(),
            centers: [None; 4],
            retiring: FxHashSet::default(),
            idle: false,
            fading: FxHashSet::default(),
            stats: LodStats::default(),
            quads: 0,
        }
    }

    pub fn levels(&self) -> u8 {
        self.levels
    }

    pub fn set_radius(&mut self, radius: u32) {
        self.radius = radius;
        self.r = ring_tiles(radius);
        self.offsets = ring_offsets(self.r);
        self.centers = [None; 4];
        self.idle = false;
    }

    /// Changes the number of levels: dropped levels' tiles go at once (the
    /// fog moves in with them), new ones are requested.
    pub fn set_levels(&mut self, levels: u8, sink: &mut impl MeshSink) {
        let levels = levels.min(super::MAX_LEVELS);
        if levels == self.levels {
            return;
        }
        let drop: Vec<LodKey> = self
            .tiles
            .keys()
            .filter(|k| k.level > levels)
            .copied()
            .collect();
        for k in drop {
            self.remove(k, sink);
        }
        self.retiring.retain(|k| k.level <= levels);
        self.levels = levels;
        self.centers = [None; 4];
        self.idle = false;
    }

    /// Every tile wants a new mesh (mesh options changed); old meshes stay
    /// until the new ones land.
    pub fn refresh_all(&mut self) {
        for t in self.tiles.values_mut() {
            t.refresh = true;
        }
        self.idle = false;
    }

    /// Tiles whose samples read column `col` want new meshes (its summary
    /// changed).
    pub fn refresh_column(&mut self, col: ColumnPos) {
        let o = col.origin();
        for level in 1..=self.levels {
            let cell = 1 << level;
            for (dx, dz) in [
                (-cell, -cell),
                (32 + cell, -cell),
                (-cell, 32 + cell),
                (32 + cell, 32 + cell),
                (0, 0),
            ] {
                let k = LodKey::containing(level, o.x + dx, o.y + dz);
                for x in k.x - 1..=k.x + 1 {
                    for z in k.z - 1..=k.z + 1 {
                        let kk = LodKey::new(level, x, z);
                        if super::sample::sampled_columns(kk).any(|c| c == col)
                            && let Some(t) = self.tiles.get_mut(&kk)
                        {
                            t.refresh = true;
                            self.idle = false;
                        }
                    }
                }
            }
        }
    }

    /// Whether tile `key` is drawn from a current mesh (ready, no refresh
    /// pending or in flight).
    pub fn current(&self, key: LodKey) -> bool {
        self.tiles.get(&key).is_some_and(|t| {
            t.ready && !t.dying && !t.refresh && t.ticket.is_none() && t.landed.is_none()
        })
    }

    /// Whether `ticket` is tile `key`'s request in flight.
    pub fn has_ticket(&self, key: LodKey, ticket: u64) -> bool {
        self.tiles
            .get(&key)
            .is_some_and(|t| t.ticket == Some(ticket))
    }

    pub fn ready(&self, key: LodKey) -> bool {
        self.tiles.get(&key).is_some_and(|t| t.ready && !t.dying)
    }

    /// A finished job: queued for [`Self::apply`].
    pub fn accept(&mut self, key: LodKey, ticket: u64, mesh: Option<LodMesh>) {
        if let Some(t) = self.tiles.get_mut(&key)
            && t.ticket == Some(ticket)
        {
            self.in_flight -= 1;
            t.ticket = None;
            match mesh {
                Some(m) => {
                    t.landed = Some(ticket);
                    self.results.push(m);
                }
                None => {
                    t.failed = true;
                    self.stats.rejected += 1;
                }
            }
            self.idle = false;
        } else {
            self.stats.stale += 1;
        }
    }

    /// A request was dropped before running (its job pulled off the board).
    pub fn forget(&mut self, key: LodKey, ticket: u64) {
        if let Some(t) = self.tiles.get_mut(&key)
            && t.ticket == Some(ticket)
        {
            t.ticket = None;
            self.in_flight -= 1;
            if !t.ready {
                self.tiles.remove(&key);
            }
            self.idle = false;
        }
    }

    /// Column `col`'s `drawn` changed: its containing tiles' masks.
    pub fn column_changed(&mut self, col: ColumnPos) {
        self.dirty.extend(chain_of_column(col, self.levels));
    }

    fn remove(&mut self, key: LodKey, sink: &mut impl MeshSink) {
        if let Some(t) = self.tiles.remove(&key) {
            if t.ticket.is_some() {
                self.in_flight -= 1;
            }
            if t.ready {
                sink.remove_lod(key);
                self.quads -= t.quads as u64;
            }
            self.dirty.extend(chain_of_tile(key, self.levels).skip(1));
        }
        self.retiring.remove(&key);
        self.fading.remove(&key);
        self.idle = false;
    }

    /// Applies finished tiles (all of them when `unlimited`), then retires
    /// and recomputes owner masks. `cams[l − 1]` is the camera tile at
    /// level l.
    pub fn apply(
        &mut self,
        host: &impl RingsHost,
        cams: &[LodKey; 4],
        unlimited: bool,
        sink: &mut impl MeshSink,
    ) {
        let start = Instant::now();
        let mut bytes = 0;
        let mut n = 0;
        // Nearest (finest) first.
        self.results.sort_unstable_by_key(|m| {
            let c = cams[m.key.level as usize - 1];
            std::cmp::Reverse((
                m.key.level,
                (m.key.x - c.x).pow(2) + (m.key.z - c.z).pow(2),
                m.key,
            ))
        });
        while let Some(m) = self.results.pop() {
            let Some(t) = self
                .tiles
                .get_mut(&m.key)
                .filter(|t| t.landed == Some(m.ticket))
            else {
                self.stats.stale += 1;
                continue;
            };
            t.landed = None;
            match sink.upsert_lod(&m) {
                Upsert::Applied => {
                    self.quads = self.quads - t.quads as u64 + m.quads.len() as u64;
                    t.quads = m.quads.len() as u32;
                    t.unit_faces = m.unit_faces;
                    if !t.ready {
                        t.ready = true;
                        t.mask = 0;
                        self.dirty.extend(chain_of_tile(m.key, self.levels));
                    } else {
                        // A refreshed mesh replaces the old one in place:
                        // the same quadrants, no fade.
                        sink.set_lod_draw(m.key, t.draw_state());
                    }
                    self.stats.applied += 1;
                }
                Upsert::Stale => self.stats.stale += 1,
                Upsert::Refused => self.stats.rejected += 1,
            }
            n += 1;
            bytes += m.quads.len() * 16;
            if !unlimited
                && (n >= LOD_APPLY_TILES
                    || bytes >= LOD_APPLY_BYTES
                    || start.elapsed() >= LOD_APPLY_TIME)
            {
                break;
            }
        }
        self.retire(host, cams, sink);
        self.update_masks(host, sink);
        if unlimited {
            // Settling: no fade is ever seen.
            self.advance_fades(f32::INFINITY, host, sink);
        }
    }

    /// Ages every cross-fade by `dt` seconds: finished fade-outs stop
    /// drawing their quadrant, dying tiles whose fades ended are removed.
    pub fn advance_fades(&mut self, dt: f32, host: &impl RingsHost, sink: &mut impl MeshSink) {
        if self.fading.is_empty() {
            return;
        }
        // In set order (each tile's draw state is independent; this runs
        // every frame for hundreds of tiles at speed, so no sort), except
        // the removals, which free slots: sorted, for a reproducible
        // residency.
        let mut gone = Vec::new();
        let tiles = &mut self.tiles;
        self.fading.retain(|&k| {
            let Some(t) = tiles.get_mut(&k) else {
                return false;
            };
            let mut active = false;
            for f in &mut t.fades {
                if let Some((_, age)) = f {
                    *age += dt;
                    if *age >= FADE_SECONDS {
                        *f = None;
                    } else {
                        active = true;
                    }
                }
            }
            sink.set_lod_draw(k, t.draw_state());
            if !active && t.dying {
                gone.push(k);
            }
            active
        });
        gone.sort_unstable();
        for k in gone {
            self.remove(k, sink);
        }
        let _ = host;
    }

    /// Fading tiles (bench, F3).
    pub fn fades_active(&self) -> usize {
        self.fading.len()
    }

    /// Removes retiring tiles whose ground something else now covers.
    fn retire(&mut self, host: &impl RingsHost, cams: &[LodKey; 4], sink: &mut impl MeshSink) {
        if self.retiring.is_empty() {
            return;
        }
        let mut gone = Vec::new();
        {
            let cover = Cover {
                tiles: &self.tiles,
                host,
            };
            for &k in &self.retiring {
                let c = cams[k.level as usize - 1];
                let d2 = (k.x - c.x).pow(2) + (k.z - c.z).pow(2);
                if keep(k.level, d2, self.r) {
                    gone.push((k, false)); // wanted again: stays
                    continue;
                }
                let outer = d2 > self.r * self.r;
                // Whether a tile at another level will be kept there (if
                // not, nothing is coming to replace it: a teleport).
                let kept = |t: LodKey| {
                    t.level <= self.levels && {
                        let c = cams[t.level as usize - 1];
                        keep(t.level, (t.x - c.x).pow(2) + (t.z - c.z).pow(2), self.r)
                    }
                };
                let ok = if !self.tiles.get(&k).is_some_and(|t| t.ready) {
                    true
                } else if outer {
                    // Beyond the ring: the coarser level covers it (or it is
                    // the last level, past the fog).
                    k.level == self.levels || cover.ready(k.parent()) || !kept(k.parent())
                } else {
                    (0..4).all(|q| match k.footprint(q) {
                        Footprint::Tile(t) => covered(&cover, Footprint::Tile(t)) || !kept(t),
                        f => covered(&cover, f),
                    })
                };
                if ok {
                    gone.push((k, true));
                }
            }
        }
        for (k, remove) in gone {
            self.retiring.remove(&k);
            if !remove {
                continue;
            }
            match self.tiles.get_mut(&k) {
                // Fade out what it draws (its replacement fades in), then go.
                Some(t) if t.ready && t.mask != 0 => {
                    t.dying = true;
                    self.dirty.extend(chain_of_tile(k, self.levels));
                    self.fading.insert(k);
                }
                _ => self.remove(k, sink),
            }
        }
    }

    fn update_masks(&mut self, host: &impl RingsHost, sink: &mut impl MeshSink) {
        if self.dirty.is_empty() {
            return;
        }
        let dirty: Vec<LodKey> = self.dirty.drain().collect();
        let levels = self.levels;
        let masks: Vec<(LodKey, u8, bool)> = {
            let cover = Cover {
                tiles: &self.tiles,
                host,
            };
            dirty
                .into_iter()
                .filter(|k| self.tiles.get(k).is_some_and(|t| t.ready))
                .map(|k| {
                    let t = &self.tiles[&k];
                    let m = if t.dying { 0 } else { owner_mask(&cover, k) };
                    // A tile showing for the first time with no coarser
                    // tile drawn there has no partner to fade against (the
                    // outer edge of the last ring): it appears at once.
                    let partner = t.shown || (k.level < levels && cover.ready(k.parent()));
                    (k, m, partner)
                })
                .collect()
        };
        for (k, m, partner) in masks {
            let t = self.tiles.get_mut(&k).expect("filtered");
            t.shown = true;
            if t.mask == m {
                continue;
            }
            if !partner {
                t.mask = m;
                sink.set_lod_draw(k, t.draw_state());
                continue;
            }
            // Every quadrant that changes hands cross-fades. A reversal
            // mid-fade continues from the same coverage.
            for q in 0..4 {
                let (was, now) = (t.mask >> q & 1 == 1, m >> q & 1 == 1);
                if was != now {
                    let age = match t.fades[q] {
                        Some((_, a)) => FADE_SECONDS - a,
                        None => 0.0,
                    };
                    t.fades[q] = Some((now, age));
                }
            }
            t.mask = m;
            self.fading.insert(k);
            sink.set_lod_draw(k, t.draw_state());
        }
    }

    /// Unloads (or starts retiring) tiles past `keep` around new camera
    /// tiles, then collects requests for missing or refreshing wanted
    /// tiles, finest level and nearest first, up to the in-flight cap.
    /// `overrides_ready(key)` says whether the tile's modified-column
    /// summaries are current (else it waits).
    pub fn schedule(
        &mut self,
        cams: &[LodKey; 4],
        near_blocks: i32,
        overrides_ready: &mut impl FnMut(LodKey) -> bool,
        sink: &mut impl MeshSink,
    ) -> Vec<Request> {
        for level in 1..=self.levels {
            let c = cams[level as usize - 1];
            if self.centers[level as usize - 1] != Some(c) {
                self.centers[level as usize - 1] = Some(c);
                self.idle = false;
                let far: Vec<LodKey> = self
                    .tiles
                    .keys()
                    .filter(|k| k.level == level)
                    .filter(|k| !keep(level, (k.x - c.x).pow(2) + (k.z - c.z).pow(2), self.r))
                    .copied()
                    .collect();
                for k in far {
                    if self.tiles[&k].ready {
                        self.retiring.insert(k);
                    } else {
                        self.remove(k, sink);
                    }
                }
            }
        }
        self.stats.retiring = self.retiring.len();
        if self.idle || self.levels == 0 {
            return Vec::new();
        }
        let mut free = self.max_in_flight.saturating_sub(self.in_flight);
        let mut out = Vec::new();
        let mut pending = 0;
        let mut waiting = 0;
        for level in 1..=self.levels {
            let c = cams[level as usize - 1];
            for &d in &self.offsets {
                let d2 = d.length_squared();
                if !wanted(level, d2, self.r) {
                    continue;
                }
                let key = LodKey::new(level, c.x + d.x, c.z + d.y);
                let t = self.tiles.get(&key).copied().unwrap_or_default();
                if t.ticket.is_some() || t.landed.is_some() || t.failed || (t.ready && !t.refresh) {
                    continue;
                }
                if !overrides_ready(key) {
                    waiting += 1;
                    continue;
                }
                if free == 0 {
                    pending += 1;
                    continue;
                }
                free -= 1;
                let ticket = self.next_ticket;
                self.next_ticket += 1;
                let e = self.tiles.entry(key).or_default();
                e.ticket = Some(ticket);
                e.refresh = false;
                self.in_flight += 1;
                let size = key.size();
                let urgent = level == 1 && d2 * size * size <= near_blocks * near_blocks;
                out.push(Request {
                    key,
                    ticket,
                    urgent,
                });
            }
        }
        self.stats.pending = pending;
        self.stats.waiting = waiting;
        if out.is_empty() && pending == 0 && waiting == 0 {
            self.idle = true;
        }
        out
    }

    /// Whether every wanted tile is drawn from a current mesh, nothing is
    /// in flight or waiting, and nothing retires.
    pub fn is_settled(&self, cams: &[LodKey; 4]) -> bool {
        if !self.results.is_empty()
            || self.in_flight > 0
            || !self.retiring.is_empty()
            || !self.fading.is_empty()
        {
            return false;
        }
        (1..=self.levels).all(|level| {
            let c = cams[level as usize - 1];
            self.offsets.iter().all(|d| {
                let k = LodKey::new(level, c.x + d.x, c.z + d.y);
                !wanted(level, d.length_squared(), self.r)
                    || self.current(k)
                    || self.tiles.get(&k).is_some_and(|t| t.failed)
            })
        })
    }

    /// The nearest uncovered ground (blocks) around `eye`, over the
    /// coarsest level's tiles, recursing into finer tiles and columns;
    /// `skip(min, size)` rejects squares (e.g. outside the view).
    pub fn nearest_uncovered(
        &self,
        host: &impl RingsHost,
        cams: &[LodKey; 4],
        eye: glam::Vec2,
        skip: &impl Fn(IVec2, i32) -> bool,
    ) -> Option<f32> {
        if self.levels == 0 {
            return None;
        }
        let cover = Cover {
            tiles: &self.tiles,
            host,
        };
        let c = cams[self.levels as usize - 1];
        let mut best = None;
        for &d in &self.offsets {
            if d.length_squared() > self.r * self.r {
                break;
            }
            let key = LodKey::new(self.levels, c.x + d.x, c.z + d.y);
            best = super::coverage::nearest_uncovered_in(
                &cover,
                Footprint::Tile(key),
                eye,
                best,
                skip,
            );
        }
        best
    }

    pub fn in_flight(&self) -> usize {
        self.in_flight
    }

    pub fn stats(&self) -> LodStats {
        let mut s = self.stats;
        s.levels = self.levels;
        s.tiles = [0; 4];
        s.ready = [0; 4];
        s.quads_by_level = [0; 4];
        s.unit_faces = 0;
        for (k, t) in &self.tiles {
            s.tiles[k.level as usize - 1] += 1;
            s.ready[k.level as usize - 1] += t.ready as u32;
            s.quads_by_level[k.level as usize - 1] += t.quads as u64;
            s.unit_faces += t.unit_faces as u64;
        }
        s.quads = self.quads;
        s.in_flight = self.in_flight;
        s.fades_active = self.fades_active();
        s
    }

    /// Unloads everything (reload, close, LOD off).
    pub fn clear(&mut self, sink: &mut impl MeshSink) {
        let keys: Vec<LodKey> = self.tiles.keys().copied().collect();
        for k in keys {
            self.remove(k, sink);
        }
        self.results.clear();
        self.retiring.clear();
        self.fading.clear();
        self.dirty.clear();
        self.in_flight = 0;
        self.centers = [None; 4];
    }
}

/// The camera tile of every level for an eye in block column (x, z).
pub fn camera_tiles(x: i32, z: i32) -> [LodKey; 4] {
    std::array::from_fn(|l| LodKey::containing(l as u8 + 1, x, z))
}
