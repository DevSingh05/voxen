//! GPU residency for chunk meshes.
//!
//! All chunk quads live in one pooled storage buffer, sub-allocated with a
//! [`RangeAllocator`]. Each resident chunk owns a *slot* in a small table of
//! `vec4<i32>` (`xyz` = chunk origin in blocks, `w` = first quad in the pool).
//! A draw passes the slot as `first_instance`, so the vertex shader reads it
//! from `instance_index`. One bind group and one shared index buffer serve
//! every chunk, which maps 1:1 onto multi-draw-indirect later (Phase 6).
//!
//! Streaming (Phase 3) applies dozens of meshes per frame, so quad uploads
//! go through a reused [`StagingBelt`] into one upload encoder per frame,
//! and the pool is pre-sized from the render distance
//! ([`ChunkStore::reserve_quads`]) so the doubling-plus-copy growth stays
//! out of flight. The slot table, slot info and meshlet table are CPU
//! mirrors whose dirty ranges [`ChunkStore::flush`] copies through the same
//! belt (a `queue.write_buffer` allocates a new staging buffer per call:
//! measured as more than half of the render CPU while LOD streams) and
//! submits with the quads before the frame is drawn.
//!
//! The store's bind group holds only geometry (quads, slots, slot info,
//! meshlets), shared by every view; each view binds its own camera and
//! visible lists (`gpu_cull::CullView`).

use std::ops::Range;

use glam::{IVec3, Vec3};
use rustc_hash::FxHashMap;
use wgpu::util::{DeviceExt, StagingBelt};

use crate::alloc::RangeAllocator;
use crate::chunk::{CHUNK_SIZE, ChunkPos, ColumnPos};
use crate::frustum::{FaceCull, ViewCull};
use crate::lod::LodKey;
use crate::lod::mesh::{self as lod_mesh, LodMesh};
use crate::mesh::{CUTOUT, ChunkMesh, MAX_QUADS_PER_CHUNK, QUAD_INDEX_PATTERN, Quad, TRANSLUCENT};
use crate::meshlet::{self, GpuMeshlet, MeshletLocal};
use crate::stream::{ColumnDraw, DrawState, Upsert};

const QUAD_BYTES: u64 = size_of::<Quad>() as u64;
const SLOT_BYTES: u64 = 16;
/// 16 MiB of quads to start with; grows by doubling.
const INITIAL_QUADS: u32 = 1 << 20;
const INITIAL_SLOTS: u32 = 4096;
const SLOT_INFO_BYTES: u64 = 8;
const MESHLET_BYTES: u64 = size_of::<GpuMeshlet>() as u64;
/// Meshlets to start with (512 KiB); grows by doubling.
const INITIAL_MESHLETS: u32 = 1 << 14;
/// `slot_info.x` of a chunk slot: every "quadrant" owned.
const CHUNK_OWNER: u32 = 0xF;
/// Staging chunk size: one frame's upload budget fits in one chunk.
const BELT_CHUNK: u64 = 4 << 20;

/// One draw: an index range within the shared quad index buffer, drawn with
/// `first_instance = slot`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Draw {
    pub indices: Range<u32>,
    pub slot: u32,
}

/// A draw plus its chunk's sort key: squared distance from the eye to the
/// chunk centre. The renderer draws opaque chunks front to back (early-z,
/// and a fixed order: draw order otherwise follows mesh arrival from the
/// workers, which decides depth ties at shared edges) and water back to
/// front, ties broken by position, then by the index range (one chunk or
/// tile can add several draws to a list).
#[derive(Clone, Debug, PartialEq)]
pub struct SortedDraw {
    pub key: f32,
    pub pos: ChunkPos,
    pub draw: Draw,
}

impl SortedDraw {
    /// The total draw order: nearest first (or farthest with `back_to_front`),
    /// then position, then index range. Never depends on the input order
    /// (which follows mesh arrival and swap-removal), so the direct path is
    /// byte-deterministic even where draws overlap (merged LOD water).
    fn order(a: &Self, b: &Self, back_to_front: bool) -> std::cmp::Ordering {
        let by_key = if back_to_front {
            b.key.total_cmp(&a.key)
        } else {
            a.key.total_cmp(&b.key)
        };
        by_key
            .then(a.pos.cmp(&b.pos))
            .then(a.draw.indices.start.cmp(&b.draw.indices.start))
    }
}

/// The CPU draw lists of one view, in pass order.
#[derive(Default)]
pub struct DrawLists {
    /// Opaque ranges (direct path only).
    pub opaque: Vec<SortedDraw>,
    /// Opaque ranges cross-fading between representations (direct path).
    pub fading: Vec<SortedDraw>,
    /// Fancy leaves (direct path).
    pub cutout: Vec<SortedDraw>,
    /// LOD water, drawn opaque front to back (direct path).
    pub lod_water: Vec<SortedDraw>,
    /// Chunk water, blended back to front (both paths).
    pub translucent: Vec<SortedDraw>,
}

impl DrawLists {
    pub fn clear(&mut self) {
        self.opaque.clear();
        self.fading.clear();
        self.cutout.clear();
        self.lod_water.clear();
        self.translucent.clear();
    }

    /// Opaque, fading, cutout and LOD water front to back, chunk water back
    /// to front; see [`SortedDraw::order`].
    pub fn sort(&mut self) {
        for v in [
            &mut self.opaque,
            &mut self.fading,
            &mut self.cutout,
            &mut self.lod_water,
        ] {
            v.sort_unstable_by(|a, b| SortedDraw::order(a, b, false));
        }
        self.translucent
            .sort_unstable_by(|a, b| SortedDraw::order(a, b, true));
    }

    /// Draws in all lists.
    pub fn len(&self) -> usize {
        self.opaque.len()
            + self.fading.len()
            + self.cutout.len()
            + self.lod_water.len()
            + self.translucent.len()
    }
}

/// Counters over the chunks in the frustum (whole chunks, before the
/// face-direction split): merge ratio, unlit share, meshlets.
#[derive(Clone, Copy, Debug, Default)]
pub struct ViewStats {
    pub chunks: u32,
    pub quads: u64,
    pub opaque_quads: u64,
    pub dark_quads: u64,
    pub unit_faces: u64,
    pub meshlets: u64,
    /// LOD tiles with an owned quadrant in view.
    pub lod_tiles: u32,
}

/// What a resident mesh is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ResKey {
    Chunk(ChunkPos),
    Lod(LodKey),
}

/// A resident LOD tile's draw data.
#[derive(Clone, Copy, Debug)]
struct LodRes {
    ranges: [u32; lod_mesh::BUCKETS + 1],
    boxes: [Option<([u16; 3], [u16; 3])>; 4],
    /// Drawn quadrants (bit q: owned or fading out) and their fade codes,
    /// from `set_lod_draw`.
    owned: u8,
    fades: [u8; 4],
}

struct Resident {
    key: ResKey,
    /// Sort tie-break: the chunk position, or (x, −level, z) for a tile.
    pos: ChunkPos,
    slot: u32,
    lod: Option<LodRes>,
    quads: Range<u32>,
    face_ranges: [u32; 9],
    /// Its entries in the meshlet table.
    meshlets: Range<u32>,
    /// Opaque quads with no light at any corner (bench `dark_share`).
    dark_quads: u32,
    /// Visible faces before merging, per output (bench merge ratio).
    unit_faces: [u32; 3],
}

/// Ranges written since the last flush, coalesced into at most
/// [`DirtyRanges::MAX_WRITES`] uploads: gaps under `merge_gap` entries are
/// bridged, then the smallest remaining gaps until the cap holds (merging
/// everything into one span re-uploaded most of a 2 MB table per frame
/// while LOD streamed).
#[derive(Default, Clone, Debug, PartialEq)]
pub struct DirtyRanges(Vec<Range<u32>>);

impl DirtyRanges {
    /// Copies are cheap belt commands; the cap only bounds their count.
    pub const MAX_WRITES: usize = 64;

    pub fn add(&mut self, r: Range<u32>) {
        if !r.is_empty() {
            self.0.push(r);
        }
    }

    /// The coalesced ranges, sorted; resets.
    pub fn take(&mut self, merge_gap: u32) -> Vec<Range<u32>> {
        let mut v = std::mem::take(&mut self.0);
        v.sort_unstable_by_key(|r| r.start);
        let mut out: Vec<Range<u32>> = Vec::with_capacity(v.len());
        for r in v {
            match out.last_mut() {
                Some(last) if r.start <= last.end.saturating_add(merge_gap) => {
                    last.end = last.end.max(r.end)
                }
                _ => out.push(r),
            }
        }
        let excess = out.len().saturating_sub(Self::MAX_WRITES);
        if excess > 0 {
            // Bridge the `excess` smallest gaps (ties: the lower one).
            let mut gaps: Vec<(u32, usize)> = out
                .windows(2)
                .enumerate()
                .map(|(i, w)| (w[1].start - w[0].end, i))
                .collect();
            gaps.select_nth_unstable(excess - 1);
            let mut bridge = vec![false; out.len()];
            for &(_, i) in &gaps[..excess] {
                bridge[i] = true;
            }
            let mut merged: Vec<Range<u32>> = Vec::with_capacity(Self::MAX_WRITES);
            for (i, r) in out.into_iter().enumerate() {
                match merged.last_mut() {
                    Some(last) if i > 0 && bridge[i - 1] => last.end = r.end,
                    _ => merged.push(r),
                }
            }
            out = merged;
        }
        out
    }
}

/// The smallest index range covering every slot written since the last
/// flush. Slots written in one frame are usually close together (freed slots
/// are reused LIFO), so one span is close to the minimal upload.
#[derive(Default, Clone, Debug, PartialEq)]
pub struct DirtySpan(Option<Range<u32>>);

impl DirtySpan {
    pub fn add(&mut self, i: u32) {
        self.add_range(i..i + 1);
    }

    pub fn add_range(&mut self, r: Range<u32>) {
        if r.is_empty() {
            return;
        }
        self.0 = Some(match self.0.take() {
            Some(d) => d.start.min(r.start)..d.end.max(r.end),
            None => r,
        });
    }

    pub fn take(&mut self) -> Option<Range<u32>> {
        self.0.take()
    }
}

pub struct ChunkStore {
    layout: wgpu::BindGroupLayout,
    quad_buf: wgpu::Buffer,
    quad_alloc: RangeAllocator,
    slot_buf: wgpu::Buffer,
    slot_capacity: u32,
    /// CPU copy of the slot table; written by `upsert`, uploaded by `flush`.
    slots: Vec<[i32; 4]>,
    dirty_slots: DirtySpan,
    free_slots: Vec<u32>,
    next_slot: u32,
    index_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// Dense list for cache-friendly culling; `by_pos` maps into it.
    resident: Vec<Resident>,
    by_pos: FxHashMap<ResKey, usize>,
    /// Newest LOD ticket applied per tile (stale results are dropped).
    lod_tickets: FxHashMap<LodKey, u64>,
    lod_quads: u64,
    /// Columns whose chunk meshes are hidden or fading (LOD covers them).
    column_draw: FxHashMap<ColumnPos, ColumnDraw>,
    epochs: MeshEpochs,
    quad_count: u64,
    /// Reused mapped staging memory for quad uploads (a `queue.write_buffer`
    /// per mesh allocates a staging buffer each time; measured as submit
    /// spikes while streaming).
    belt: StagingBelt,
    /// Copies from the belt recorded since the last flush.
    uploads: Option<wgpu::CommandEncoder>,
    /// Largest buffer we may bind as storage on this device.
    max_binding: u64,
    /// See [`ChunkStore::take_upload_bytes`].
    upload_bytes: u64,
    /// Per slot: x = quadrant owner mask, y = 4 fade bytes (LOD, Phase 6a
    /// §4.1); CPU mirror and dirty span like the slots.
    slot_info: Vec<[u32; 2]>,
    slot_info_buf: wgpu::Buffer,
    dirty_info: DirtySpan,
    /// The meshlet table (GPU-driven path): CPU mirror, buffer, allocator.
    meshlets: Vec<GpuMeshlet>,
    meshlet_buf: wgpu::Buffer,
    meshlet_alloc: RangeAllocator,
    dirty_meshlets: DirtyRanges,
    /// Bumped whenever a buffer bound by a bind group is replaced, so
    /// dependents (the cull pass) rebuild theirs.
    generation: u64,
    /// Bumped whenever what is drawn changes (a mesh placed or removed, an
    /// ownership or fade change): the shadow cascades' cache key (Phase 6b
    /// §3.10). Separate from `generation`.
    content_version: u64,
}

impl ChunkStore {
    /// `layout` is the geometry group's layout: quads (0), slots (1), slot
    /// info (2), meshlets (3).
    pub fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> Self {
        let limits = device.limits();
        let max_binding = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let quad_cap = INITIAL_QUADS.min((max_binding / QUAD_BYTES) as u32);
        let quad_buf = storage_buffer(device, "chunk quads", quad_cap as u64 * QUAD_BYTES);
        let slot_buf = storage_buffer(device, "chunk slots", INITIAL_SLOTS as u64 * SLOT_BYTES);

        // Quad q uses vertices 4q..4q+4; the shader adds the chunk's pool offset.
        let indices: Vec<u32> = (0..MAX_QUADS_PER_CHUNK)
            .flat_map(|q| QUAD_INDEX_PATTERN.map(|i| 4 * q + i))
            .collect();
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("quad indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let slot_info_buf = storage_buffer(
            device,
            "chunk slot info",
            INITIAL_SLOTS as u64 * SLOT_INFO_BYTES,
        );
        let meshlet_buf =
            storage_buffer(device, "meshlets", INITIAL_MESHLETS as u64 * MESHLET_BYTES);
        let bind_group = make_bind_group(
            device,
            layout,
            [&quad_buf, &slot_buf, &slot_info_buf, &meshlet_buf],
        );
        Self {
            layout: layout.clone(),
            quad_buf,
            quad_alloc: RangeAllocator::new(quad_cap),
            slot_buf,
            slot_capacity: INITIAL_SLOTS,
            slots: vec![[0; 4]; INITIAL_SLOTS as usize],
            dirty_slots: DirtySpan::default(),
            free_slots: Vec::new(),
            next_slot: 0,
            index_buf,
            bind_group,
            resident: Vec::new(),
            by_pos: FxHashMap::default(),
            lod_tickets: FxHashMap::default(),
            lod_quads: 0,
            column_draw: FxHashMap::default(),
            epochs: MeshEpochs::default(),
            quad_count: 0,
            belt: StagingBelt::new(device.clone(), BELT_CHUNK),
            uploads: None,
            max_binding,
            upload_bytes: 0,
            slot_info: vec![[0; 2]; INITIAL_SLOTS as usize],
            slot_info_buf,
            dirty_info: DirtySpan::default(),
            meshlets: vec![meshlet::FREE; INITIAL_MESHLETS as usize],
            meshlet_buf,
            meshlet_alloc: RangeAllocator::new(INITIAL_MESHLETS),
            dirty_meshlets: {
                let mut d = DirtyRanges::default();
                d.add(0..INITIAL_MESHLETS);
                d
            },
            generation: 0,
            content_version: 0,
        }
    }

    /// Inserts or replaces a chunk's mesh; an empty mesh removes it.
    ///
    /// Changes nothing and returns [`Upsert::Stale`] when the mesh's epoch is
    /// older than the last mesh or removal applied at that position, or
    /// [`Upsert::Refused`] when it has more quads than the shared index
    /// buffer covers or the pool can't grow any further.
    pub fn upsert(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &ChunkMesh,
    ) -> Upsert {
        if self.epochs.is_stale(mesh.pos, mesh.epoch) {
            return Upsert::Stale;
        }
        let key = ResKey::Chunk(mesh.pos);
        if mesh.quads.is_empty() {
            self.remove_resident(key);
            self.epochs.record(mesh.pos, mesh.epoch);
            return Upsert::Applied;
        }
        let o = mesh.pos.origin();
        let col = self
            .column_draw
            .get(&ColumnPos::of_chunk(mesh.pos))
            .copied()
            .unwrap_or(ColumnDraw::SHOWN);
        let r = self.place(
            device,
            queue,
            Resident {
                key,
                pos: mesh.pos,
                slot: 0,
                lod: None,
                quads: 0..0,
                face_ranges: mesh.face_ranges,
                meshlets: 0..0,
                dark_quads: mesh.dark_quads,
                unit_faces: mesh.unit_faces,
            },
            [o.x, o.y, o.z],
            &mesh.quads,
            &mesh.meshlets,
            column_info(col),
        );
        if r == Upsert::Applied {
            self.epochs.record(mesh.pos, mesh.epoch);
        }
        r
    }

    /// Inserts or replaces a LOD tile's mesh (owning no quadrant until
    /// [`Self::set_lod_draw`]); stale if an equal or newer ticket was
    /// applied.
    pub fn upsert_lod(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &LodMesh,
    ) -> Upsert {
        let k = mesh.key;
        if self.lod_tickets.get(&k).is_some_and(|&t| mesh.ticket < t) {
            return Upsert::Stale;
        }
        let key = ResKey::Lod(k);
        if mesh.quads.is_empty() {
            self.remove_resident(key);
            self.lod_tickets.insert(k, mesh.ticket);
            return Upsert::Applied;
        }
        let o = k.origin();
        let r = self.place(
            device,
            queue,
            Resident {
                key,
                pos: ChunkPos::new(k.x, -(k.level as i32), k.z),
                slot: 0,
                lod: Some(LodRes {
                    ranges: mesh.ranges,
                    boxes: mesh.boxes,
                    owned: 0,
                    fades: [0; 4],
                }),
                quads: 0..0,
                face_ranges: [0; 9],
                meshlets: 0..0,
                dark_quads: 0,
                unit_faces: [mesh.unit_faces, 0, 0],
            },
            [o.x, -(k.level as i32), o.y],
            &mesh.quads,
            &mesh.meshlets,
            [0, 0],
        );
        if r == Upsert::Applied {
            self.lod_tickets.insert(k, mesh.ticket);
        }
        r
    }

    /// Unloads a LOD tile and forgets its ticket.
    pub fn remove_lod(&mut self, key: LodKey) -> bool {
        self.lod_tickets.remove(&key);
        self.remove_resident(ResKey::Lod(key))
    }

    /// Which quadrants of a resident LOD tile are drawn (bit q), and their
    /// fade codes.
    pub fn set_lod_draw(&mut self, key: LodKey, st: DrawState) {
        if let Some(&i) = self.by_pos.get(&ResKey::Lod(key)) {
            let r = &mut self.resident[i];
            if let Some(l) = &mut r.lod {
                if l.owned != st.owned || l.fades != st.fades {
                    self.content_version += 1;
                }
                l.owned = st.owned;
                l.fades = st.fades;
                self.slot_info[r.slot as usize] = [st.owned as u32, st.packed_fades()];
                self.dirty_info.add(r.slot);
            }
        }
    }

    /// Whether a column's chunk meshes are drawn, and their fade; applies
    /// to its resident chunks and to chunks uploaded later.
    pub fn set_column_draw(&mut self, col: ColumnPos, st: ColumnDraw) {
        let old = self
            .column_draw
            .get(&col)
            .copied()
            .unwrap_or(ColumnDraw::SHOWN);
        if old != st {
            self.content_version += 1;
        }
        if st == ColumnDraw::SHOWN {
            self.column_draw.remove(&col);
        } else {
            self.column_draw.insert(col, st);
        }
        for cy in 0..crate::world::COLUMN_CHUNKS as i32 {
            if let Some(&i) = self.by_pos.get(&ResKey::Chunk(col.chunk(cy))) {
                let slot = self.resident[i].slot;
                self.slot_info[slot as usize] = column_info(st);
                self.dirty_info.add(slot);
            }
        }
    }

    /// Quads of resident LOD tiles.
    pub fn lod_quad_count(&self) -> u64 {
        self.lod_quads
    }

    /// Uploads `quads` into the pool and installs `entry` (its slot, quad
    /// and meshlet ranges filled in here), replacing any resident with the
    /// same key. `origin` is the slot's xyz, `owner` its initial mask.
    #[allow(clippy::too_many_arguments, reason = "one resident's parts")]
    fn place(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut entry: Resident,
        origin: [i32; 3],
        quads: &[Quad],
        meshlets: &[MeshletLocal],
        info: [u32; 2],
    ) -> Upsert {
        let len = quads.len() as u32;
        self.content_version += 1;
        if quads.len() > MAX_QUADS_PER_CHUNK as usize {
            // Drawing it would read past the shared index buffer.
            log::error!(
                "{:?} has {} quads, over MAX_QUADS_PER_CHUNK; not drawn",
                entry.key,
                quads.len()
            );
            return Upsert::Refused;
        }
        let existing = self.by_pos.get(&entry.key).copied();
        let range = match self.quad_alloc.alloc(len) {
            Some(r) => r,
            None => {
                self.grow_quads(device, queue, len);
                match self.quad_alloc.alloc(len) {
                    Some(r) => r,
                    None => {
                        log::error!(
                            "chunk quad pool is at the device limit; dropping {:?}",
                            entry.key
                        );
                        return Upsert::Refused;
                    }
                }
            }
        };
        // Reusing a just-freed range is safe: the copy is submitted with the
        // next flush, after every earlier submission that might still read
        // the old data, and copies within a frame apply in order.
        let bytes: &[u8] = bytemuck::cast_slice(quads);
        let encoder = self.uploads.get_or_insert_with(|| {
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("chunk uploads"),
            })
        });
        stage(
            &mut self.belt,
            encoder,
            &self.quad_buf,
            range.start as u64 * QUAD_BYTES,
            bytes,
        );

        let slot = match existing {
            Some(i) => self.resident[i].slot,
            None => self.alloc_slot(device),
        };
        self.slots[slot as usize] = [origin[0], origin[1], origin[2], range.start as i32];
        self.dirty_slots.add(slot);
        self.slot_info[slot as usize] = info;
        self.dirty_info.add(slot);
        entry.meshlets = self.alloc_meshlets(device, slot, range.start, meshlets);
        entry.slot = slot;
        entry.quads = range;
        let is_lod = entry.lod.is_some();
        self.quad_count += len as u64;
        if is_lod {
            self.lod_quads += len as u64;
        }
        match existing {
            Some(i) => {
                let old = std::mem::replace(&mut self.resident[i], entry);
                self.quad_count -= old.quads.len() as u64;
                if old.lod.is_some() {
                    self.lod_quads -= old.quads.len() as u64;
                }
                self.quad_alloc.free(old.quads);
                self.free_meshlets(old.meshlets);
            }
            None => {
                self.by_pos.insert(entry.key, self.resident.len());
                self.resident.push(entry);
            }
        }
        debug_assert_eq!(self.quad_alloc.used() as u64, self.quad_count);
        self.upload_bytes += bytes.len() as u64;
        Upsert::Applied
    }

    /// Quad bytes written to the staging belt since the last call (frame
    /// timing log).
    pub fn take_upload_bytes(&mut self) -> u64 {
        std::mem::take(&mut self.upload_bytes)
    }

    /// Unloads a chunk: drops its mesh and forgets its epoch, so the next
    /// mesh for this position is accepted whatever its epoch. Returns false
    /// if it wasn't resident.
    ///
    /// Phase 3: results still in flight for an unloaded position must be
    /// discarded by the scheduler (the chunk is gone from the `World`), not
    /// uploaded. To remove geometry because a chunk lost its faces, upsert an
    /// empty mesh instead, which keeps the epoch ordering.
    #[allow(dead_code, reason = "Phase 3 unloads chunks")]
    pub fn remove(&mut self, pos: ChunkPos) -> bool {
        self.epochs.forget(pos);
        self.remove_resident(ResKey::Chunk(pos))
    }

    /// Copies the slot-table, slot-info and meshlet entries written since
    /// the last flush through the staging belt, then submits them with this
    /// frame's quad uploads (one command buffer). Called once per frame
    /// before drawing.
    pub fn flush(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let slots = self.dirty_slots.take();
        let info = self.dirty_info.take();
        // Gaps under 4 KiB are uploaded rather than split into more copies.
        let meshlets = self.dirty_meshlets.take((4096 / MESHLET_BYTES) as u32);
        if slots.is_some() || info.is_some() || !meshlets.is_empty() {
            let encoder = self.uploads.get_or_insert_with(|| {
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("chunk uploads"),
                })
            });
            if let Some(r) = slots {
                stage(
                    &mut self.belt,
                    encoder,
                    &self.slot_buf,
                    r.start as u64 * SLOT_BYTES,
                    bytemuck::cast_slice(&self.slots[r.start as usize..r.end as usize]),
                );
            }
            if let Some(r) = info {
                stage(
                    &mut self.belt,
                    encoder,
                    &self.slot_info_buf,
                    r.start as u64 * SLOT_INFO_BYTES,
                    bytemuck::cast_slice(&self.slot_info[r.start as usize..r.end as usize]),
                );
            }
            for r in meshlets {
                stage(
                    &mut self.belt,
                    encoder,
                    &self.meshlet_buf,
                    r.start as u64 * MESHLET_BYTES,
                    bytemuck::cast_slice(&self.meshlets[r.start as usize..r.end as usize]),
                );
            }
        }
        self.submit_uploads(queue);
    }

    /// Copies `bytes` into `target` at `offset` with this frame's uploads
    /// (submitted by the next [`Self::flush`], before the frame's commands):
    /// per-frame uniforms without a `queue.write_buffer` each.
    pub fn stage(
        &mut self,
        device: &wgpu::Device,
        target: &wgpu::Buffer,
        offset: u64,
        bytes: &[u8],
    ) {
        let encoder = self.uploads.get_or_insert_with(|| {
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("chunk uploads"),
            })
        });
        stage(&mut self.belt, encoder, target, offset, bytes);
    }

    /// Allocates and fills meshlet entries for a mesh in `slot` whose quads
    /// start at pool quad `base`; grows the table if needed.
    fn alloc_meshlets(
        &mut self,
        device: &wgpu::Device,
        slot: u32,
        base: u32,
        ms: &[MeshletLocal],
    ) -> Range<u32> {
        let n = ms.len() as u32;
        if n == 0 {
            return 0..0;
        }
        let r = match self.meshlet_alloc.alloc(n) {
            Some(r) => r,
            None => {
                let cap = self.meshlet_alloc.capacity();
                let new_cap = (cap * 2).max(cap + n);
                self.meshlet_buf =
                    storage_buffer(device, "meshlets", new_cap as u64 * MESHLET_BYTES);
                self.meshlets.resize(new_cap as usize, meshlet::FREE);
                self.meshlet_alloc.grow(new_cap);
                // The mirror holds everything: re-upload it to the new buffer.
                self.dirty_meshlets.add(0..new_cap);
                self.rebuild_bind_group(device);
                self.meshlet_alloc.alloc(n).expect("grown to fit")
            }
        };
        for (e, m) in self.meshlets[r.start as usize..r.end as usize]
            .iter_mut()
            .zip(ms)
        {
            *e = meshlet::pack(slot, base, m);
        }
        self.dirty_meshlets.add(r.clone());
        r
    }

    fn free_meshlets(&mut self, r: Range<u32>) {
        if r.is_empty() {
            return;
        }
        for e in &mut self.meshlets[r.start as usize..r.end as usize] {
            *e = meshlet::FREE;
        }
        self.dirty_meshlets.add(r.clone());
        self.meshlet_alloc.free(r);
    }

    /// Meshlet table entries the cull pass must test (its capacity: free
    /// entries are skipped).
    pub fn meshlet_capacity(&self) -> u32 {
        self.meshlet_alloc.capacity()
    }

    /// Meshlets in use.
    pub fn meshlet_count(&self) -> u32 {
        self.meshlet_alloc.used()
    }

    /// See the `generation` field.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// See the `content_version` field.
    pub fn content_version(&self) -> u64 {
        self.content_version
    }

    pub fn meshlet_buffer(&self) -> &wgpu::Buffer {
        &self.meshlet_buf
    }

    pub fn slot_buffer(&self) -> &wgpu::Buffer {
        &self.slot_buf
    }

    pub fn slot_info_buffer(&self) -> &wgpu::Buffer {
        &self.slot_info_buf
    }

    /// CPU mirrors for the cull reference (tests and the bench's mismatch
    /// check): the meshlet table, slot origins and slot info.
    pub fn cull_mirror(&self) -> (&[GpuMeshlet], &[[i32; 4]], &[[u32; 2]]) {
        (&self.meshlets, &self.slots, &self.slot_info)
    }

    /// Submits the recorded belt copies. The belt's chunks are re-mapped for
    /// reuse once the GPU is done with them (on a later device poll).
    fn submit_uploads(&mut self, queue: &wgpu::Queue) {
        if let Some(encoder) = self.uploads.take() {
            self.belt.finish_and_recall_on_submit(&encoder);
            queue.submit([encoder.finish()]);
        }
    }

    /// Grows the quad pool once, if needed, so `quads` fit without growing
    /// mid-stream. Called when the render distance is set.
    pub fn reserve_quads(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, quads: u64) {
        let cap = self.quad_alloc.capacity() as u64;
        let max_quads = self.max_binding / QUAD_BYTES;
        let want = quads.min(max_quads);
        if want > cap {
            self.resize_quads(device, queue, want);
        }
    }

    fn remove_resident(&mut self, key: ResKey) -> bool {
        let Some(i) = self.by_pos.remove(&key) else {
            return false;
        };
        self.content_version += 1;
        let old = self.resident.swap_remove(i);
        if let Some(moved) = self.resident.get(i) {
            self.by_pos.insert(moved.key, i);
        }
        self.quad_count -= old.quads.len() as u64;
        if old.lod.is_some() {
            self.lod_quads -= old.quads.len() as u64;
        }
        self.quad_alloc.free(old.quads);
        self.free_meshlets(old.meshlets);
        self.slot_info[old.slot as usize] = [0, 0];
        self.dirty_info.add(old.slot);
        self.free_slots.push(old.slot);
        debug_assert_eq!(self.quad_alloc.used() as u64, self.quad_count);
        true
    }

    pub fn len(&self) -> usize {
        self.resident.len()
    }

    pub fn quad_count(&self) -> u64 {
        self.quad_count
    }

    /// Bytes of GPU memory held: quad pool, slot table and index buffer
    /// (allocated capacity, not just the used part).
    pub fn gpu_bytes(&self) -> u64 {
        self.quad_buf.size()
            + self.slot_buf.size()
            + self.index_buf.size()
            + self.slot_info_buf.size()
            + self.meshlet_buf.size()
    }

    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    pub fn index_buffer(&self) -> &wgpu::Buffer {
        &self.index_buf
    }

    /// Appends the draws of chunks and LOD tiles inside `view` to `lists`
    /// (unsorted; [`DrawLists::sort`] orders them). Within a chunk only
    /// face directions that can face the camera are drawn, and adjacent
    /// visible face ranges merge into one draw.
    ///
    /// Chunks with fancy leaves add one cutout draw (no per-direction
    /// split: leaves are a minority), and chunks with water one translucent
    /// draw. Water is drawn without back-face culling, so it gets no
    /// face-direction mask.
    ///
    /// With `cpu_lists` false (the GPU path draws every meshletised range:
    /// opaque, fading, cutout and LOD water) only chunk water is listed.
    /// `stats` sums the merge and darkness counters of the chunks in view.
    pub fn collect_draws(
        &self,
        view: &ViewCull,
        cpu_lists: bool,
        lists: &mut DrawLists,
        stats: &mut ViewStats,
    ) {
        let size = Vec3::splat(CHUNK_SIZE as f32);
        for r in &self.resident {
            if let Some(l) = &r.lod {
                Self::collect_lod(r, l, view, cpu_lists, lists, stats);
                continue;
            }
            let [owner, fade] = self.slot_info[r.slot as usize];
            if owner == 0 {
                continue; // hidden: a LOD tile covers the column
            }
            // Integer subtraction first: exact at any distance from the origin.
            let min = (r.pos.origin() - view.cam_block).as_vec3();
            let max = min + size;
            // Wholly past the fog end: sky-coloured, not drawn.
            if !view.box_visible(min, max) {
                continue;
            }
            stats.chunks += 1;
            stats.opaque_quads += r.face_ranges[CUTOUT] as u64;
            stats.dark_quads += r.dark_quads as u64;
            stats.unit_faces += r.unit_faces.iter().map(|&n| n as u64).sum::<u64>();
            stats.quads += r.quads.len() as u64;
            stats.meshlets += r.meshlets.len() as u64;
            let key = (min + size * 0.5 - view.cam_frac).length_squared();
            let draw = |q: Range<u32>| SortedDraw {
                key,
                pos: r.pos,
                draw: Draw {
                    indices: q.start * 6..q.end * 6,
                    slot: r.slot,
                },
            };
            let (ta, tb) = (r.face_ranges[TRANSLUCENT], r.face_ranges[TRANSLUCENT + 1]);
            if ta < tb {
                lists.translucent.push(draw(ta..tb));
            }
            if !cpu_lists {
                continue;
            }
            let (ca, cb) = (r.face_ranges[CUTOUT], r.face_ranges[CUTOUT + 1]);
            if ca < cb {
                lists.cutout.push(draw(ca..cb));
            }
            // A fading chunk's opaque faces dither in the fade pipeline.
            let mask = view.face_mask(min, max);
            let dest = if fade != 0 {
                &mut lists.fading
            } else {
                &mut lists.opaque
            };
            let bridge = matches!(view.faces, FaceCull::Light(_));
            face_runs(&r.face_ranges, mask, bridge, |q| dest.push(draw(q)));
        }
    }

    /// The shadow casters of several cascades (`views`, light face masks)
    /// in one walk over the residents, into `lists[i]` (opaque, fading,
    /// cutout; unsorted: depth-only output doesn't depend on order). The
    /// same draws as [`Self::collect_draws`] with `cpu_lists` per view; one
    /// walk instead of one per cascade, since the walk (thousands of
    /// residents, most outside every cascade) dominated the direct path's
    /// shadow preparation.
    pub fn collect_casters(&self, views: &[ViewCull], lists: &mut [DrawLists]) {
        debug_assert_eq!(views.len(), lists.len());
        let size = Vec3::splat(CHUNK_SIZE as f32);
        let mut stats = ViewStats::default();
        for r in &self.resident {
            if let Some(l) = &r.lod {
                for (view, out) in views.iter().zip(lists.iter_mut()) {
                    Self::collect_lod(r, l, view, true, out, &mut stats);
                }
                continue;
            }
            let [owner, fade] = self.slot_info[r.slot as usize];
            if owner == 0 {
                continue;
            }
            let (ca, cb) = (r.face_ranges[CUTOUT], r.face_ranges[CUTOUT + 1]);
            let draw = |q: Range<u32>| SortedDraw {
                key: 0.0,
                pos: r.pos,
                draw: Draw {
                    indices: q.start * 6..q.end * 6,
                    slot: r.slot,
                },
            };
            for (view, out) in views.iter().zip(lists.iter_mut()) {
                let min = (r.pos.origin() - view.cam_block).as_vec3();
                let max = min + size;
                if !view.frustum.intersects_aabb(min, max) {
                    continue;
                }
                if ca < cb {
                    out.cutout.push(draw(ca..cb));
                }
                let dest = if fade != 0 {
                    &mut out.fading
                } else {
                    &mut out.opaque
                };
                face_runs(&r.face_ranges, view.face_mask(min, max), true, |q| {
                    dest.push(draw(q))
                });
            }
        }
    }

    /// A LOD tile's draws: per owned quadrant in view, its face ranges
    /// that can face the eye (adjacent ranges merge into one draw), and its
    /// water (adjacent quadrants' ranges merge). Keyed by the tile centre's
    /// distance; the GPU path lists none of it.
    fn collect_lod(
        r: &Resident,
        l: &LodRes,
        view: &ViewCull,
        cpu_lists: bool,
        lists: &mut DrawLists,
        stats: &mut ViewStats,
    ) {
        if l.owned == 0 {
            return;
        }
        let ResKey::Lod(key) = r.key else {
            return;
        };
        let s = key.cell() as f32;
        let scale = Vec3::new(s, 1.0, s);
        let o = key.origin();
        let origin = (IVec3::new(o.x, 0, o.y) - view.cam_block).as_vec3();
        let half = key.size() as f32 * 0.5;
        let key_d = (origin + Vec3::new(half, 64.0, half) - view.cam_frac).length_squared();
        let draw = |q: Range<u32>| SortedDraw {
            key: key_d,
            pos: r.pos,
            draw: Draw {
                indices: q.start * 6..q.end * 6,
                slot: r.slot,
            },
        };
        let mut masks = [0u8; 4];
        let mut any = false;
        let mut water: Option<Range<u32>> = None;
        for (q, b) in l.boxes.iter().enumerate() {
            let Some((lo, hi)) = *b else { continue };
            if l.owned >> q & 1 == 0 {
                continue;
            }
            let min = origin + Vec3::from(lo.map(|v| v as f32)) * scale;
            let max = origin + Vec3::from(hi.map(|v| v as f32)) * scale;
            if !view.box_visible(min, max) {
                continue;
            }
            any = true;
            masks[q] = view.face_mask(min, max);
            // Water of consecutive quadrants is one range: one draw (each
            // vertex reads its own quadrant's fade code).
            let w = 4 * lod_mesh::WATER_CLASS + q;
            let (wa, wb) = (l.ranges[w], l.ranges[w + 1]);
            if cpu_lists && wa < wb {
                match &mut water {
                    Some(c) if c.end == wa => c.end = wb,
                    _ => lists.lod_water.extend(water.replace(wa..wb).map(draw)),
                }
            }
        }
        lists.lod_water.extend(water.map(draw));
        if !any {
            return;
        }
        stats.lod_tiles += 1;
        if !cpu_lists {
            return;
        }
        // Two runs of adjacent ranges: plain and fading (each vertex reads
        // its own quadrant's fade code, so one draw may span quadrants).
        let (mut run, mut fade_run): (Option<Range<u32>>, Option<Range<u32>>) = (None, None);
        for b in 0..24 {
            let (f, q) = (b / 4, b % 4);
            let (a, e) = (l.ranges[b], l.ranges[b + 1]);
            if masks[q] & (1 << f) == 0 || a == e {
                continue;
            }
            let (r, dest) = if l.fades[q] != 0 {
                (&mut fade_run, &mut lists.fading)
            } else {
                (&mut run, &mut lists.opaque)
            };
            match r {
                Some(c) if c.end == a => c.end = e,
                _ => dest.extend(r.replace(a..e).map(draw)),
            }
        }
        lists.opaque.extend(run.map(draw));
        lists.fading.extend(fade_run.map(draw));
    }

    fn alloc_slot(&mut self, device: &wgpu::Device) -> u32 {
        if let Some(s) = self.free_slots.pop() {
            return s;
        }
        if self.next_slot == self.slot_capacity {
            // The mirror holds every slot, so the new buffer is filled from it
            // at the next flush; no GPU copy needed.
            let new_cap = self.slot_capacity * 2;
            self.slot_buf = storage_buffer(device, "chunk slots", new_cap as u64 * SLOT_BYTES);
            self.slots.resize(new_cap as usize, [0; 4]);
            self.dirty_slots.add_range(0..self.next_slot);
            self.slot_info_buf =
                storage_buffer(device, "chunk slot info", new_cap as u64 * SLOT_INFO_BYTES);
            self.slot_info.resize(new_cap as usize, [0; 2]);
            self.dirty_info.add_range(0..self.next_slot);
            self.slot_capacity = new_cap;
            self.rebuild_bind_group(device);
        }
        self.next_slot += 1;
        self.next_slot - 1
    }

    /// Grows the quad pool (doubling) so `needed` more quads fit, up to the
    /// device's storage binding limit.
    fn grow_quads(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, needed: u32) {
        let old = self.quad_alloc.capacity() as u64;
        let used = self.quad_alloc.used() as u64;
        let max_quads = self.max_binding / QUAD_BYTES;
        let want = (old * 2).max(old + needed as u64).min(max_quads);
        if want <= old {
            return;
        }
        self.resize_quads(device, queue, want);
        // A grow costs a full-pool GPU copy; while streaming that's a frame
        // spike, meaning `reserve_quads` under-estimated.
        log::warn!(
            "chunk quad pool grew to {} MiB mid-stream ({used} of {old} quads used by {} meshes, {needed} wanted; raise QUADS_PER_COLUMN_EST?)",
            (want * QUAD_BYTES) >> 20,
            self.resident.len()
        );
    }

    fn resize_quads(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, quads: u64) {
        // Pending copies target the old buffer: land them before copying it.
        self.submit_uploads(queue);
        let new_buf = storage_buffer(device, "chunk quads", quads * QUAD_BYTES);
        if self.quad_alloc.used() > 0 {
            copy_into(device, queue, &self.quad_buf, &new_buf);
        }
        self.quad_buf = new_buf;
        self.quad_alloc.grow(quads as u32);
        self.rebuild_bind_group(device);
        log::info!(
            "chunk quad pool sized to {} MiB",
            (quads * QUAD_BYTES) >> 20
        );
    }

    fn rebuild_bind_group(&mut self, device: &wgpu::Device) {
        self.bind_group = make_bind_group(
            device,
            &self.layout,
            [
                &self.quad_buf,
                &self.slot_buf,
                &self.slot_info_buf,
                &self.meshlet_buf,
            ],
        );
        self.generation += 1;
    }
}

/// The newest snapshot epoch applied (uploaded or removed) per position.
///
/// Snapshots are taken on the main thread in epoch order, and a higher epoch
/// means the snapshot saw newer data for the chunk and all 26 neighbours. So
/// a mesh older than the recorded epoch is a late result and must not replace
/// newer geometry. Equal epochs are the same world state, so they're accepted.
/// Pure, so the rule is unit tested without a GPU.
#[derive(Default)]
struct MeshEpochs(FxHashMap<ChunkPos, u64>);

impl MeshEpochs {
    fn is_stale(&self, pos: ChunkPos, epoch: u64) -> bool {
        self.0.get(&pos).is_some_and(|&seen| epoch < seen)
    }

    fn record(&mut self, pos: ChunkPos, epoch: u64) {
        let seen = self.0.entry(pos).or_insert(epoch);
        *seen = (*seen).max(epoch);
    }

    fn forget(&mut self, pos: ChunkPos) {
        self.0.remove(&pos);
    }
}

/// A chunk slot's `slot_info` for its column's draw state.
fn column_info(st: ColumnDraw) -> [u32; 2] {
    [if st.shown { CHUNK_OWNER } else { 0 }, st.fade as u32]
}

fn storage_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

/// Copies `old` into the start of `new` in its own submission. Pending
/// `write_buffer`s to `old` flush before this submit, so nothing is lost.
fn copy_into(device: &wgpu::Device, queue: &wgpu::Queue, old: &wgpu::Buffer, new: &wgpu::Buffer) {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("pool growth"),
    });
    encoder.copy_buffer_to_buffer(old, 0, new, 0, old.size());
    queue.submit([encoder.finish()]);
}

/// The geometry group: quads, slots, slot info, meshlets (bindings 0-3).
fn make_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: [&wgpu::Buffer; 4],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("chunks"),
        layout,
        entries: &entries,
    })
}

/// The opaque draws of a chunk with `face_ranges` for face `mask`: each
/// run of adjacent wanted, non-empty face ranges is one draw. With
/// `bridge` (shadow casters, a light mask) it is one draw from the first
/// wanted range to the last: the faces in between face the sun, and the
/// caster pipeline's front-face culling drops them in the rasteriser. Up to
/// 2× the vertices of a depth-only pass for a third of the draw calls,
/// which bound the direct path's CPU time (≈ 3 draws per chunk per cascade,
/// 4 cascades).
fn face_runs(face_ranges: &[u32], mask: u8, bridge: bool, mut emit: impl FnMut(Range<u32>)) {
    let mut run: Option<Range<u32>> = None;
    for f in 0..6 {
        let (a, b) = (face_ranges[f], face_ranges[f + 1]);
        if mask & (1 << f) == 0 || a == b {
            continue;
        }
        match &mut run {
            Some(c) if c.end == a || bridge => c.end = b,
            _ => {
                if let Some(c) = run.replace(a..b) {
                    emit(c);
                }
            }
        }
    }
    if let Some(c) = run {
        emit(c);
    }
}

/// Records a copy of `bytes` (non-empty, 4-byte aligned) into `target` at
/// `offset` through the belt.
fn stage(
    belt: &mut StagingBelt,
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::Buffer,
    offset: u64,
    bytes: &[u8],
) {
    belt.write_buffer(
        encoder,
        target,
        offset,
        wgpu::BufferSize::new(bytes.len() as u64).expect("non-empty upload"),
    )
    .copy_from_slice(bytes);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::Block;
    use crate::chunk::Chunk;
    use crate::mesh::{MeshScratch, remesh};
    use crate::world::World;

    /// Applies a mesh the way `upsert` does, returning whether it was taken.
    fn apply(e: &mut MeshEpochs, m: &ChunkMesh) -> bool {
        if e.is_stale(m.pos, m.epoch) {
            return false;
        }
        e.record(m.pos, m.epoch);
        true
    }

    /// A chunk replaced wholesale (regenerated, reloaded) must not have its
    /// new meshes rejected because the old chunk had been edited more.
    #[test]
    fn replaced_chunk_mesh_is_accepted() {
        let mut w = World::new();
        let mut e = MeshEpochs::default();
        let mut s = MeshScratch::default();
        let pos = ChunkPos::new(0, 1, 0);
        w.insert_chunk(pos, Chunk::uniform(Block::Air));
        for x in 0..5 {
            w.set_block(pos.origin() + IVec3::new(x, 4, 4), Block::Stone);
        }
        assert!(apply(&mut e, &remesh(&w, pos, &mut s)));
        w.insert_chunk(pos, Chunk::uniform(Block::Air));
        w.set_block(pos.origin() + IVec3::new(9, 9, 9), Block::Sand);
        let fresh = remesh(&w, pos, &mut s);
        assert_eq!(fresh.quads.len(), 6);
        assert!(apply(&mut e, &fresh), "replacement mesh must win");
    }

    /// A late mesh from before a neighbour's edit must not overwrite the mesh
    /// built after it, even though the chunk itself didn't change.
    #[test]
    fn late_mesh_from_before_neighbour_edit_is_stale() {
        let mut w = World::new();
        let mut e = MeshEpochs::default();
        let mut s = MeshScratch::default();
        let a = ChunkPos::new(0, 1, 0);
        let edge = a.origin() + IVec3::new(31, 4, 4);
        w.set_block_or_load(edge, Block::Stone);
        w.set_block_or_load(edge + IVec3::X, Block::Stone);
        let old = remesh(&w, a, &mut s);
        w.set_block(edge + IVec3::X, Block::Air); // exposes a's +X face
        let new = remesh(&w, a, &mut s);
        assert_eq!((old.quads.len(), new.quads.len()), (5, 6));
        assert!(apply(&mut e, &new));
        assert!(!apply(&mut e, &old), "older snapshot arrived late");
    }

    /// Removal by empty mesh is ordered too: a late non-empty mesh from an
    /// older snapshot can't resurrect geometry. Unloading forgets the record.
    #[test]
    fn removal_is_ordered_and_unload_forgets() {
        let mut w = World::new();
        let mut e = MeshEpochs::default();
        let mut s = MeshScratch::default();
        let pos = ChunkPos::new(0, 1, 0);
        let p = pos.origin() + IVec3::new(3, 3, 3);
        w.set_block_or_load(p, Block::Stone);
        let old = remesh(&w, pos, &mut s);
        w.set_block(p, Block::Air);
        let gone = remesh(&w, pos, &mut s);
        assert!(gone.quads.is_empty() && gone.epoch > old.epoch);
        assert!(apply(&mut e, &gone));
        assert!(!apply(&mut e, &old));
        e.forget(pos);
        assert!(apply(&mut e, &old), "after unload, any mesh is accepted");
    }

    #[test]
    fn dirty_span_merges() {
        let mut d = DirtySpan::default();
        assert_eq!(d.take(), None);
        d.add(7);
        d.add(3);
        d.add_range(10..12);
        d.add_range(5..5); // empty: ignored
        assert_eq!(d.take(), Some(3..12));
        assert_eq!(d.take(), None, "take resets");
        d.add(0);
        assert_eq!(d.take(), Some(0..1));
    }

    #[test]
    fn dirty_ranges_coalesce_and_cap() {
        let mut d = DirtyRanges::default();
        d.add(10..12);
        d.add(0..2);
        d.add(13..20);
        d.add(5..5);
        d.add(100..101);
        assert_eq!(d.take(4), vec![0..2, 10..20, 100..101]);
        assert_eq!(d.take(4), vec![], "take resets");
        // Over the cap: the smallest gaps are bridged first.
        for i in 0..DirtyRanges::MAX_WRITES as u32 - 1 {
            d.add(i * 100..i * 100 + 1);
        }
        d.add(10_000..10_001);
        d.add(10_050..10_051);
        let got = d.take(0);
        assert_eq!(got.len(), DirtyRanges::MAX_WRITES);
        assert_eq!(got.last(), Some(&(10_000..10_051)), "gap 49 bridged");
        assert_eq!(got[0], 0..1, "gaps of 99 kept");
        let mut d = DirtyRanges::default();
        for i in 0..200u32 {
            d.add(i * 10..i * 10 + 1 + (i % 3));
        }
        let got = d.take(0);
        assert_eq!(got.len(), DirtyRanges::MAX_WRITES);
        assert_eq!(
            (got[0].start, got.last().unwrap().end),
            (0, 1990 + 1 + 199 % 3)
        );
        assert!(
            got.windows(2).all(|w| w[0].end < w[1].start),
            "sorted, disjoint"
        );
    }

    #[test]
    #[allow(clippy::single_range_in_vec_init, reason = "lists of draw ranges")]
    fn face_runs_merge_adjacent_and_bridge_for_casters() {
        // Faces 0..6 hold 10 quads each; the cutout range follows.
        let ranges = [0, 10, 20, 30, 40, 50, 60, 60];
        let runs = |mask: u8, bridge: bool| {
            let mut v = Vec::new();
            face_runs(&ranges, mask, bridge, |r| v.push(r));
            v
        };
        // -X, -Y, -Z (a sun up in +X/+Y/+Z): three separate ranges.
        assert_eq!(runs(0b10_1010, false), [10..20, 30..40, 50..60]);
        // Casters: one draw spanning them (front faces culled on the GPU).
        assert_eq!(runs(0b10_1010, true), [10..60]);
        assert_eq!(runs(0b00_0011, false), [0..20], "adjacent ranges merge");
        assert_eq!(runs(0, true), Vec::<Range<u32>>::new());
        // Empty ranges never start or end a draw.
        let sparse = [0, 0, 5, 5, 5, 9, 9, 9];
        let mut v = Vec::new();
        face_runs(&sparse, 0b11_1111, true, |r| v.push(r));
        assert_eq!(v, [0..9]);
        v.clear();
        face_runs(&sparse, 0b10_0001, true, |r| v.push(r));
        assert!(v.is_empty(), "wanted faces all empty");
    }

    #[test]
    fn equal_epochs_are_accepted() {
        let mut e = MeshEpochs::default();
        let pos = ChunkPos::new(2, 0, -3);
        e.record(pos, 7);
        assert!(!e.is_stale(pos, 7));
        assert!(e.is_stale(pos, 6));
        assert!(!e.is_stale(ChunkPos::new(0, 0, 0), 0), "unknown position");
    }

    /// Draws with equal keys and positions (a LOD tile's water runs, a
    /// tile's fade runs) sort by their index range: the order never depends
    /// on the input order (mesh arrival, swap-removal), so overlapping draws
    /// blend the same way every run.
    #[test]
    fn draw_order_is_total() {
        let d = |key: f32, x: i32, start: u32| SortedDraw {
            key,
            pos: ChunkPos::new(x, -1, 0),
            draw: Draw {
                indices: start..start + 6,
                slot: 0,
            },
        };
        let items = [
            d(5.0, 0, 60),
            d(5.0, 0, 0),
            d(5.0, 0, 30),
            d(1.0, 2, 12),
            d(5.0, -1, 6),
            d(9.0, 0, 0),
        ];
        let mut want: Option<(Vec<SortedDraw>, Vec<SortedDraw>)> = None;
        // Every rotation and its reverse of the input.
        for r in 0..items.len() {
            for rev in [false, true] {
                let mut v = items.to_vec();
                v.rotate_left(r);
                if rev {
                    v.reverse();
                }
                let mut lists = DrawLists {
                    lod_water: v.clone(),
                    translucent: v,
                    ..Default::default()
                };
                lists.sort();
                let got = (lists.lod_water, lists.translucent);
                match &want {
                    None => want = Some(got),
                    Some(w) => assert_eq!(&got, w),
                }
            }
        }
        let (front, back) = want.unwrap();
        let starts = |v: &[SortedDraw]| v.iter().map(|d| d.draw.indices.start).collect::<Vec<_>>();
        assert_eq!(starts(&front), [12, 6, 0, 30, 60, 0]);
        assert_eq!(starts(&back), [0, 6, 0, 30, 60, 12]);
    }
}
