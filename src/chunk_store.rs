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
//! slot writes go to a CPU mirror flushed as one `write_buffer`, and the pool
//! is pre-sized from the render distance ([`ChunkStore::reserve_quads`]) so
//! the doubling-plus-copy growth stays out of flight. [`ChunkStore::flush`]
//! submits both before the frame is drawn.

use std::ops::Range;

use glam::{IVec3, Vec3};
use rustc_hash::FxHashMap;
use wgpu::util::{DeviceExt, StagingBelt};

use crate::alloc::RangeAllocator;
use crate::chunk::{CHUNK_SIZE, ChunkPos};
use crate::frustum::{Frustum, visible_face_mask};
use crate::mesh::{CUTOUT, ChunkMesh, MAX_QUADS_PER_CHUNK, QUAD_INDEX_PATTERN, Quad, TRANSLUCENT};
use crate::stream::Upsert;

const QUAD_BYTES: u64 = size_of::<Quad>() as u64;
const SLOT_BYTES: u64 = 16;
/// 16 MiB of quads to start with; grows by doubling.
const INITIAL_QUADS: u32 = 1 << 20;
const INITIAL_SLOTS: u32 = 4096;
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
/// front, ties broken by position.
#[derive(Clone, Debug, PartialEq)]
pub struct SortedDraw {
    pub key: f32,
    pub pos: ChunkPos,
    pub draw: Draw,
}

struct Resident {
    pos: ChunkPos,
    slot: u32,
    quads: Range<u32>,
    face_ranges: [u32; 9],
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
    camera_buf: wgpu::Buffer,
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
    by_pos: FxHashMap<ChunkPos, usize>,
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
}

impl ChunkStore {
    /// `layout` is the group 0 layout: camera uniform (0), quads (1), slots (2).
    pub fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        camera_buf: &wgpu::Buffer,
    ) -> Self {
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

        let bind_group = make_bind_group(device, layout, camera_buf, &quad_buf, &slot_buf);
        Self {
            camera_buf: camera_buf.clone(),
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
            epochs: MeshEpochs::default(),
            quad_count: 0,
            belt: StagingBelt::new(device.clone(), BELT_CHUNK),
            uploads: None,
            max_binding,
            upload_bytes: 0,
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
        if mesh.quads.is_empty() {
            self.remove_resident(mesh.pos);
            self.epochs.record(mesh.pos, mesh.epoch);
            return Upsert::Applied;
        }
        let len = mesh.quads.len() as u32;
        if mesh.quads.len() > MAX_QUADS_PER_CHUNK as usize {
            // Drawing it would read past the shared index buffer.
            log::error!(
                "chunk {:?} has {} quads, over MAX_QUADS_PER_CHUNK; not drawn",
                mesh.pos,
                mesh.quads.len()
            );
            return Upsert::Refused;
        }
        let existing = self.by_pos.get(&mesh.pos).copied();

        let range = match self.quad_alloc.alloc(len) {
            Some(r) => r,
            None => {
                self.grow_quads(device, queue, len);
                match self.quad_alloc.alloc(len) {
                    Some(r) => r,
                    None => {
                        // Phase 6 adds multi-page pools; until then, skip.
                        log::error!(
                            "chunk quad pool is at the device limit; dropping {:?}",
                            mesh.pos
                        );
                        return Upsert::Refused;
                    }
                }
            }
        };
        // Reusing a just-freed range is safe: the copy is submitted with the
        // next flush, after every earlier submission that might still read
        // the old data, and copies within a frame apply in order.
        let bytes: &[u8] = bytemuck::cast_slice(&mesh.quads);
        let encoder = self.uploads.get_or_insert_with(|| {
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("chunk uploads"),
            })
        });
        self.belt
            .write_buffer(
                encoder,
                &self.quad_buf,
                range.start as u64 * QUAD_BYTES,
                wgpu::BufferSize::new(bytes.len() as u64).expect("non-empty mesh"),
            )
            .copy_from_slice(bytes);

        let slot = match existing {
            Some(i) => self.resident[i].slot,
            None => self.alloc_slot(device),
        };
        let o = mesh.pos.origin();
        self.slots[slot as usize] = [o.x, o.y, o.z, range.start as i32];
        self.dirty_slots.add(slot);

        let entry = Resident {
            pos: mesh.pos,
            slot,
            quads: range,
            face_ranges: mesh.face_ranges,
        };
        self.quad_count += len as u64;
        match existing {
            Some(i) => {
                let old = std::mem::replace(&mut self.resident[i], entry);
                self.quad_count -= old.quads.len() as u64;
                self.quad_alloc.free(old.quads);
            }
            None => {
                self.by_pos.insert(mesh.pos, self.resident.len());
                self.resident.push(entry);
            }
        }
        self.epochs.record(mesh.pos, mesh.epoch);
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
        self.remove_resident(pos)
    }

    /// Submits this frame's quad uploads and the slot-table entries written
    /// since the last flush (one `write_buffer`). Called once per frame
    /// before drawing.
    pub fn flush(&mut self, queue: &wgpu::Queue) {
        self.submit_uploads(queue);
        if let Some(r) = self.dirty_slots.take() {
            queue.write_buffer(
                &self.slot_buf,
                r.start as u64 * SLOT_BYTES,
                bytemuck::cast_slice(&self.slots[r.start as usize..r.end as usize]),
            );
        }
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

    fn remove_resident(&mut self, pos: ChunkPos) -> bool {
        let Some(i) = self.by_pos.remove(&pos) else {
            return false;
        };
        let old = self.resident.swap_remove(i);
        if let Some(moved) = self.resident.get(i) {
            self.by_pos.insert(moved.pos, i);
        }
        self.quad_count -= old.quads.len() as u64;
        self.quad_alloc.free(old.quads);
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
        self.quad_buf.size() + self.slot_buf.size() + self.index_buf.size()
    }

    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    pub fn index_buffer(&self) -> &wgpu::Buffer {
        &self.index_buf
    }

    /// Appends draws for chunks inside the frustum. Within a chunk only face
    /// directions that can face the camera are drawn, and adjacent visible
    /// face ranges merge into one draw. `frustum` and `cam_frac` are relative
    /// to `cam_block`, matching the shader's camera-relative positions.
    ///
    /// Chunks with fancy leaves add one cutout draw (no per-direction
    /// split: leaves are a minority), and chunks with water one translucent
    /// draw. Water is drawn without back-face culling, so it gets no
    /// face-direction mask. The lists are unsorted; the renderer sorts them.
    pub fn collect_draws(
        &self,
        frustum: &Frustum,
        cam_block: IVec3,
        cam_frac: Vec3,
        out: &mut Vec<SortedDraw>,
        cutout: &mut Vec<SortedDraw>,
        translucent: &mut Vec<SortedDraw>,
    ) {
        let size = Vec3::splat(CHUNK_SIZE as f32);
        for r in &self.resident {
            // Integer subtraction first: exact at any distance from the origin.
            let min = (r.pos.origin() - cam_block).as_vec3();
            let max = min + size;
            if !frustum.intersects_aabb(min, max) {
                continue;
            }
            let key = (min + size * 0.5 - cam_frac).length_squared();
            let (ca, cb) = (r.face_ranges[CUTOUT], r.face_ranges[CUTOUT + 1]);
            if ca < cb {
                cutout.push(SortedDraw {
                    key,
                    pos: r.pos,
                    draw: Draw {
                        indices: ca * 6..cb * 6,
                        slot: r.slot,
                    },
                });
            }
            let (ta, tb) = (r.face_ranges[TRANSLUCENT], r.face_ranges[TRANSLUCENT + 1]);
            if ta < tb {
                translucent.push(SortedDraw {
                    key,
                    pos: r.pos,
                    draw: Draw {
                        indices: ta * 6..tb * 6,
                        slot: r.slot,
                    },
                });
            }
            let mask = visible_face_mask(cam_frac, min, max);
            let draw = |q: Range<u32>| SortedDraw {
                key,
                pos: r.pos,
                draw: Draw {
                    indices: q.start * 6..q.end * 6,
                    slot: r.slot,
                },
            };
            let mut run: Option<Range<u32>> = None;
            for f in 0..6 {
                let (a, b) = (r.face_ranges[f], r.face_ranges[f + 1]);
                if mask & (1 << f) == 0 || a == b {
                    continue;
                }
                match &mut run {
                    Some(c) if c.end == a => c.end = b,
                    _ => out.extend(run.replace(a..b).map(draw)),
                }
            }
            out.extend(run.map(draw));
        }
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
            &self.camera_buf,
            &self.quad_buf,
            &self.slot_buf,
        );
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

fn make_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    camera: &wgpu::Buffer,
    quads: &wgpu::Buffer,
    slots: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("chunks"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: camera.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: quads.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: slots.as_entire_binding(),
            },
        ],
    })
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
    fn equal_epochs_are_accepted() {
        let mut e = MeshEpochs::default();
        let pos = ChunkPos::new(2, 0, -3);
        e.record(pos, 7);
        assert!(!e.is_stale(pos, 7));
        assert!(e.is_stale(pos, 6));
        assert!(!e.is_stale(ChunkPos::new(0, 0, 0), 0), "unknown position");
    }
}
