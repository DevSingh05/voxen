# Phase 5b design: saving and loading worlds, water polish, night grade

Status: implemented (2026-10-14). Owner: lead engineer. Numbers marked *estimate* below are the design's; measured `--release` numbers, tuned constants and deviations are in §21.

Scope:
- a world directory (`--world <dir>`) with versioned metadata and region files that store only modified columns;
- all disk I/O on one dedicated I/O thread, plugged into the streamer's existing ticket/epoch machinery (a column loaded from disk is never generated);
- dirty tracking, periodic autosave, a save on every clean exit, crash-safe writes, corruption detection with fallback to regeneration, and never deleting user data;
- `.vxs` `save`/`reload` commands and persistence gate scripts;
- water polish: an animated surface, shoreline depth, a better underwater view (fog lit by the eye's light, the surface seen from below), and less saturated night water;
- a night colour grade that stops moonlit sand reading as snow, with day output bit-identical;
- bench fields for save/load costs, plus regression checks against Phase 5a.

This builds on Phases 2-5a and keeps them in place:
- `Arc<Chunk>` copy-on-write;
- the world epoch, column tickets and `load_epoch`;
- the column state machine `Generating → Loaded → Lit`;
- the synchronous edit path in `Streamer::apply_edit`;
- the 16-byte quad;
- the light curve;
- the pass order.

The Phase 4 modified-column store (`Streamer::saved`) is the seam the disk store plugs into.

Water flow is **deferred** to Phase 5c (§13), with its rules and bit reservations written down here.

Everything below is decided. "Rejected" notes give the reason, so later phases don't reopen a choice without new data.

---

## 1. Decisions at a glance

| Area | Decision |
|---|---|
| World directory | `--world <dir>` for play, `--script`, `--screenshot`, `--bench`. The directory holds `world.meta` (text, versioned), `region/r.<rx>.<rz>.vxr` and `session.lock`. A missing directory is created. An existing non-empty directory without `world.meta` is refused, so voxen never writes into an unrelated folder. With no `--world` nothing changes: no I/O thread exists, nothing is written, and output is byte-identical apart from the deliberate water and night changes (§17.2). |
| Metadata | Hand-written `key = value` text whose first line is `voxen-world 1`. No serde. It stores the seed, `generator` (`worldgen::GENERATOR_VERSION`), sim tick, day clock, day length, player pose/mode/hotbar, and unknown keys, which are kept and written back. Refused with a clear message when: a CLI `--seed` conflicts; the generator version differs; the format is newer than this build reads; the lock is held. |
| What is stored | Only columns whose blocks differ from generation, i.e. edited at least once. The unit is the **whole column** (8 chunks), matching the streamer's per-column readiness and the `[Arc<Chunk>; 8]` store. |
| Column payload | Per chunk: `Uniform(id)`, a ≤16-entry palette with **nibble-packed** indices, or raw ids. Then the whole column is compressed with **lz4_flex 0.14.0** (block format). Block ids are stored raw: they are append-only, so no remap table is needed. Decoding is fallible everywhere, and an unknown id is corruption. |
| Region file | 32×32 columns per file. A 24-byte header, a sparse table of 32-byte entries sorted by index, a **CRC32 over header + table**, then payloads. Each entry carries a **CRC32 of its compressed payload** (`crc32fast 1.5.2`). Little-endian, format version 1. |
| Write strategy | The whole region file is rewritten on every save: no in-place patching, no free-space management. Unchanged payloads are copied as bytes, not recompressed. Each write goes `tmp → sync_all (F_FULLFSYNC on macOS) → rename(final → .bak) → rename(tmp → final) → fsync(dir)`. One rolling `.bak` per file. |
| Corruption | Bad header or table: the file is **renamed aside** to `.corrupt-<unix_ts>` and its columns regenerate. Bad payload (CRC, codec, decode): the file is **copied** to `.corrupt-<unix_ts>` once, the entry is dropped from the table, and that column regenerates. Warnings are logged. Never a panic, never an abort from a corrupt length, never a deletion. |
| Light | **Not stored; recomputed on load** by the normal `Lit` stage. It is exact and deterministic: a column's light is a pure function of its 3×3 blocks (Phase 5a §5.1). This costs 0.35 ms avg per column on workers, against 2-3× the payload bytes plus a second consistency rule if it were stored (§10). |
| Threading | One I/O thread (`voxen-io`, utility QoS on macOS) owns every file access, compression and decompression. Requests go over an `mpsc` channel. Results come back in a `Mutex<Vec<IoDone>>` that the frame thread only `try_lock`s (the Phase 5a lesson). The frame thread never blocks on disk during a frame. It blocks only at exit, in a script `save`/`reload`, and in the bench's measured flush. |
| Streamer integration | `Streamer::saved` becomes a `ColumnStore` with an in-memory map and an on-disk index. The lookup order on generate is memory, then disk, then generation. A disk load keeps the column `Generating { ticket }` and returns through `ready_columns` with the same ticket and staleness rules. **Every save puts its snapshot into the memory map until the write is acknowledged**, which gives read-your-writes with no races. |
| Dirty tracking | Per column: `saved_epoch` plus an `unsaved` flag. A column is dirty when `world.last_edit_epoch(col) > saved_epoch || unsaved`. Columns restored clean from disk are never rewritten. |
| Durability | Autosave every **45 s of game time** (900 ticks; `--autosave S`, 0 = off). Exit saves come from `ApplicationHandler::exiting` (window close, ⌘Q, autopilot end), the end of `--script`, and `reload`. Main-thread autosave cost = cloning 8 `Arc`s per dirty column (*estimate* ≤ 0.1 ms for 200 columns). |
| Scripts | `save`, `reload` (save + flush, drop the whole session, reopen from disk), and `expect source <x> <z> generated\|stored\|disk`. A second `--script` run against the same `--world` also works. There are 4 new gate scripts. |
| Water animation | **32 frames** of a periodic procedural water tile, appended to the texture array after the `Tex` layers. The frame changes every 2 sim ticks (Minecraft's rate) and is snapped, with no blending, so it stays pixel-art. The frame index comes from the sim tick, so a given tick is deterministic; tick 0 is frame 0. It is selected in a new `vs_water` vertex entry. |
| Shoreline | **Water depth baked into the mesh.** Each corner of a water quad gets a 3-bit depth (0-7 blocks) in quad word 1, bits 18-29. The fragment shader derives alpha and a shallow tint from it, so the sand shows through at the shore and deep water reads dark. No pass split and no depth-texture read. |
| Underwater | Fog colour = water colour × the **light at the eye** (sky and block, eased per tick) × the night grade. It is no longer the global sky brightness. Fog shape changes to exponential. The **surface seen from below** shows a Snell's window: the real sky inside 48.6°, total internal reflection outside it. |
| Night grade | A scotopic (Purkinje) grade on the sky-lit part of the light, weighted by night factor `n` (0 while the sun is up, 1 below elevation −0.10). It is applied in `lit()` behind a uniform branch, so day frames are bit-identical. Moonlight becomes near-neutral (0.80, 0.86, 1.0) × 0.18, with the blue moved into the grade's tint. This fixes moonlit sand reading as snow and night water's saturated blue. |
| New dependencies | `lz4_flex = { version = "=0.14.0", default-features = false, features = ["std", "safe-encode", "safe-decode"] }` (released 2026-07-14, checked on crates.io). `crc32fast = "1.5.2"` is already in the lock tree via png. |
| Rejected | **zstd**: its 0.14.2 release is too new, and the crate is a C build. **miniz_oxide** (deflate): about 5-10× slower to compress, and lz4 decode speed matters more for the load path. **SQLite**: a C dependency, and more than we need. **Anvil-style in-place sectors**: torn writes and fragmentation. **Storing light**: §10. **Scene-depth water** (a depth-texture read and a world-pass split): deferred to Phase 6 with SSR/refraction (§11.3). **Water flow**: §13. |

---

## 2. Module layout

| File | Change |
|---|---|
| `src/save/mod.rs` (new) | `WorldDir` (paths, open/create, lock, index scan), `OpenError`, `SaveOpts`, `resolve_seed`. Re-exports. |
| `src/save/meta.rs` (new) | `WorldMeta`, `PlayerMeta`, `parse_meta`, `format_meta`. Pure. |
| `src/save/codec.rs` (new) | `encode_column`, `decode_column`, `compress`, `decompress`, `DecodeError`, payload constants. Pure. |
| `src/save/region.rs` (new) | `RegionPos`, `RegionFile`, `Entry`, `parse_region`, `serialize_region`, `RegionError`. Pure (bytes in, bytes out). |
| `src/save/atomic.rs` (new) | `write_atomic(path, bytes, FailPoint)`, `copy_aside`, `rename_aside`, `recover_backup`. The only code that renames files. |
| `src/save/io.rs` (new) | `SaveIo` (thread handle), `IoRequest`, `IoDone`, the I/O thread loop and region cache. |
| `src/save/store.rs` (new) | `ColumnStore` (memory map + disk index + optional `SaveIo`), `Lookup`, `MemState`. GPU-free; used by `stream.rs`. |
| `src/stream.rs` | `saved` → `store: ColumnStore`; `Column` gains `source`, `saved_epoch`, `unsaved`; disk loads in `schedule_one`; `poll_store` in `tick`; `snapshot_dirty` (autosave); `unload_all`; new stats. `Streamer::with_store`. |
| `src/session.rs` | `Session::open(...)` from a `WorldDir`; `save(flush)`; autosave timer; `close(sink)`; eye-light easing for the underwater fog; `water_tick` for the environment. |
| `src/sim/mod.rs`, `src/sim/player.rs` | `Sim::restore(&PlayerMeta, …)`, `PlayerMeta` conversion; restored players are `spawned = true`. |
| `src/worldgen/mod.rs` | `pub const GENERATOR_VERSION: u32 = 1`, and a pinning test (hash of generated columns). |
| `src/block.rs` | `Block::from_id(u8) -> Option<Block>` (fallible, table-driven), `Block::COUNT`. |
| `src/cli.rs` | `--world <dir>`, `--autosave S`; `WorldOpts::seed_given`; `SaveOpts` on `Play`/`Script`/`Screenshot`/`Bench`. |
| `src/script.rs`, `src/headless.rs` | `Step::Save`, `Step::Reload`, `Expect::Source`; `run_script` and `screenshot` open the world; the script ends with save + flush. |
| `src/app.rs` | Opens the world in `State::new`; `exiting()` saves and flushes; the title shows `saving…` while saves are pending. |
| `src/qos.rs` | `set_io_thread_qos()` (utility). |
| `src/mesh.rs` | Water corner depth (`QuadDesc::depth: [u8; 4]`, w1 bits 18-29), in `merge_key`. |
| `src/texture.rs` | The new water base colour, `WATER_FRAMES = 32` periodic frames appended after the `Tex` layers, `WATER_FRAME_BASE`. |
| `src/shader.wgsl` | `vs_water` + `WaterOut`, the new `fs_water` (depth alpha, shallow tint, Snell's window), the night grade in `lit()`, exponential underwater fog. |
| `src/renderer.rs` | Uniform: `misc.x` = night factor, new `water: vec4` (Snell's window colour, animated layer). `Environment` gains `water_tick` and `eye_light`. Water pipeline uses `vs_water`. Underwater fog colour from the eye light. |
| `src/atmosphere.rs` | Night key change, `night_factor(h)`, `night_grade` (CPU mirror), `shade` (light × grade, CPU mirror of `lit`), `underwater_fog(eye_sky, eye_blk, sky)`. |
| `src/bench.rs` | `save.*`, `load.*` fields; an `underwater` camera; fly-throughs with an attached store when `--world` is given. |
| `scripts/` | `save_reload.vxs`, `save_unload.vxs`, `save_persist_a.vxs`, `save_persist_b.vxs`, `water_shore.vxs`, `water_night.vxs`. |

No file becomes obsolete. If an implementation step supersedes a script or doc, it is moved to `archive/` with a line in `archive/README.md`, per the archive rule.

---

## 3. World directory and metadata (`save/mod.rs`, `save/meta.rs`)

### 3.1 Layout

```
<dir>/world.meta            metadata (text)
<dir>/world.meta.bak        previous version (rolling, one generation)
<dir>/session.lock          advisory lock (File::try_lock), holds the PID as text
<dir>/region/r.<rx>.<rz>.vxr          region files (only regions with ≥ 1 stored column)
<dir>/region/r.<rx>.<rz>.vxr.bak      previous version of each region
<dir>/region/*.tmp                    a write in progress (or a crashed one; ignored, overwritten)
<dir>/region/*.corrupt-<unix_ts>      corrupt data set aside (never read, never deleted)
```

`rx = col.x >> 5`, `rz = col.z >> 5` (arithmetic shift, so it is correct for negative columns). Index in the region: `(col.x & 31) + (col.z & 31) * 32`.

### 3.2 Open/create (`WorldDir::open(path, opts: &WorldOpts) -> Result<(WorldDir, WorldMeta), OpenError>`)

1. If `<dir>` is missing, `create_dir_all`. If it exists, has no `world.meta`, and is not empty, error `NotAWorld`. A `world.meta` missing while `world.meta.bak` exists counts as a world: recover the backup first (step 3).
2. Lock: open or create `session.lock` and call `File::try_lock()` (std, Rust ≥ 1.89; this crate uses 1.99). If it fails, error `InUse`. The OS releases the lock on a crash, so a stale file is harmless. Write the PID into it for humans to read. The `WorldDir` keeps the `File` open for its lifetime.
3. `recover_backup`: for `world.meta` and every `region/*.vxr.bak` whose final file is missing, `rename(bak → final)`. That state only exists after a crash between the two renames (§6.1).
4. Parse `world.meta` if present (§3.3). A new world gets `WorldMeta::new(seed, GENERATOR_VERSION)`, which is written immediately with `write_atomic`.
5. `resolve_seed(existing, cli_seed, seed_given)` (pure, tested):
   - new world: CLI seed (default `DEFAULT_SEED`);
   - existing world without `--seed`: the stored seed;
   - existing world with an equal `--seed`: fine;
   - a different one: `SeedConflict`.
6. Stored `generator` ≠ `GENERATOR_VERSION`: error `GeneratorMismatch`. Unmodified neighbours would regenerate differently from stored columns and leave seams at every stored column.
7. Index scan (§5.4) → `FxHashSet<ColumnPos>`. This runs synchronously before the first frame. It is startup, not a frame, and is measured as `save.index_ms`.

Error messages (exact wording is in the tests):
- `world <dir> has seed 0x5EED0003, but --seed 0x1 was given (drop --seed, or use another --world)`
- `world <dir> was generated by generator version 1; this build is version 2, so its unmodified terrain would not match its saved columns (use the matching build or a new --world)`
- `world <dir> uses format 2; this build reads format 1 or older`
- `world <dir> is in use by another voxen process (session.lock is locked)`
- `<dir> is not empty and has no world.meta; refusing to create a world there`

### 3.3 `world.meta`

```
voxen-world 1
# written by voxen 0.1.0; unknown keys are kept
seed = 0x5EED0003
generator = 1
created = 1792000000
saved = 1792000123
tick = 12345
day.ticks = 7345.5
day.minutes = 20
day.paused = false
player.feet = 12.5,71,-3.25
player.look = 1.5707964,-0.1
player.mode = walk
player.hotbar = grass,dirt,stone,sand,log,leaves,gravel,glowstone,lamp
player.selected = 0
```

Rules:
- The first line is `voxen-world <format>`. A format above `WORLD_FORMAT = 1` is refused. Later lines are `key = value`; `#` starts a comment line; whitespace around `=` is trimmed.
- **Floats** are written with Rust's shortest round-trip `Display` (`{}` on `f64`/`f32`), so parse(format(x)) == x bit for bit. This is pinned by a test. Look angles are radians (f32). The seed is written in hex.
- Missing optional keys take defaults: no `player.*` means spawn as a new world; no `day.*` means `PLAY_START`. A missing or unparseable `seed` or `generator` is `MetaError` (the world is refused, nothing is overwritten).
- Unknown keys go to `extra: Vec<(String, String)>` and are written back in their original order. A future version's keys survive a round trip through this build.
- Hotbar names use `Block::from_debug_name`. An unknown name becomes `Air`, and a warning is logged.

```rust
pub const WORLD_FORMAT: u32 = 1;
pub struct WorldMeta {
    pub format: u32, pub seed: u64, pub generator: u32,
    pub created: u64, pub saved: u64,           // unix seconds, informational
    pub tick: u64,
    pub day_ticks: f64, pub day_minutes: f64, pub day_paused: bool,
    pub player: Option<PlayerMeta>,
    pub extra: Vec<(String, String)>,
}
pub struct PlayerMeta { pub feet: DVec3, pub yaw: f32, pub pitch: f32, pub mode: MoveMode, pub hotbar: Hotbar }
pub fn parse_meta(text: &str) -> Result<WorldMeta, MetaError>;
pub fn format_meta(m: &WorldMeta) -> String;
```

What belongs to the world, and what doesn't:
- **World:** seed, generator version, sim tick, day clock and day length, player state.
- **Not the world:** render distance, graphics settings, UI scale and autosave interval. Those are per user or per run and stay on the CLI.

### 3.4 How each mode uses `--world`

| Mode | Behaviour |
|---|---|
| play | Open or create. Restore the player and clock from the meta (a new world spawns as today). Autosave every `--autosave` seconds of game time, and save on exit. An explicit `--time` overrides the stored time; `--day-minutes` overrides the stored day length and is saved. |
| `--script` | Open or create. Restore the player and the tick. The clock is paused as today, at the explicit `--time` if given, else the stored time. No autosave timer (scripts are deterministic); save explicitly with `save`, `reload`, and at the end. |
| `--screenshot` | Open or create, render, close. Nothing is edited, so nothing is saved apart from the meta of a newly created world. Without `--cam`, the pose is the stored player eye and look, or the spawn. |
| `--bench` | The directory **must be missing or empty**. The bench writes a scratch world there and never opens an existing world, so it can never touch user data. Without `--world` the `save.*`/`load.*` cases are skipped and print `save.skipped: needs --world <empty dir>`. |

`SaveOpts { world: Option<PathBuf>, autosave_s: f64 }` sits beside `WorldOpts` in each `Command` variant. `WorldOpts` stays `Copy` and gains `seed_given: bool`.

---

## 4. Column payload (`save/codec.rs`)

### 4.1 Raw layout (before compression), little-endian

```
offset  size  field
0       1     PAYLOAD_FORMAT = 1
1       1     reserved (0)
2       …     8 chunk records, cy = 0..7 in order
```

Chunk record:

| tag | name | body | size |
|---|---|---|---|
| 0 | Uniform | `id u8` | 2 B |
| 1 | Palette | `n u8` (2..=16), `ids[n] u8` (in first-appearance order along the storage index), then `16384` bytes of 4-bit indices: voxel `i` (storage order `x + z*32 + y*1024`) is the low nibble of byte `i/2` when `i` is even, the high nibble when odd | 2 + n + 16,384 B |
| 2 | Raw | `32768` ids in storage order (when more than 16 distinct ids, which cannot happen with today's 14 blocks; kept so new ids need no format bump) | 1 + 32,768 B |

- `MAX_RAW_LEN = 2 + 8 × (1 + 32768) = 262,154`. Every length is checked against it before allocating.
- The encoder picks **Uniform** when every voxel is the same (a `Dense` chunk that was never compacted included), **Palette** when there are ≤ 16 distinct ids, and **Raw** otherwise.
- The palette is in first-appearance order, so the output is deterministic: equal chunks give equal bytes.
- Why nibbles under lz4: they halve the input lz4 sees. Y-outermost order turns strata into long equal-byte runs in both representations, so the ratio survives.
- The bench records both `raw+lz4` and `palette+lz4` sizes and times on the same columns (`save.bytes_per_col` vs `save.bytes_per_col_rawids`). If raw ids compress more than 10% smaller at similar speed, the encoder switches by changing only the selection rule (tag 2 already exists), and the deviation is noted in §21.

### 4.2 Compression

- Codec byte in the region entry: `0 = stored` (uncompressed), `1 = lz4 block`. `2-127` are reserved (zstd later).
- `compress(raw) -> (codec, Vec<u8>)` uses `lz4_flex::block::compress_into` with `get_maximum_output_size`. If the result isn't smaller than the input, it stores the raw bytes with codec 0.
- `decompress(codec, data, raw_len)` allocates exactly `raw_len` (already checked ≤ `MAX_RAW_LEN`) and calls `lz4_flex::block::decompress_into`. A short or long output is `DecodeError::Length`.

### 4.3 Decode (never panics)

```rust
pub enum DecodeError { Length, Format(u8), Tag(u8), Palette, BlockId(u8), Index, Trailing, Codec(u8), Lz4 }
pub fn decode_column(raw: &[u8]) -> Result<[Arc<Chunk>; COLUMN_CHUNKS], DecodeError>;
pub fn encode_column(chunks: &[Arc<Chunk>; COLUMN_CHUNKS], out: &mut Vec<u8>);
```

- The decoder reads through a cursor with checked `get`; no indexing can panic.
- Ids go through `Block::from_id` (a `[Option<Block>; 256]` const table built from `Block::ALL`; no transmute). An unknown id is `BlockId`.
- A palette needs `n` in 2..=16 with distinct ids, and every index below `n`. Trailing bytes after chunk 7 are an error.
- Chunks are built with `chunk::dense_filled` + `Chunk::from_dense`, which recomputes the counters and face bits, then `compact()`. A Uniform record becomes `Chunk::uniform`.
- A payload's own version above `PAYLOAD_FORMAT` is `Format(v)` (corruption fallback). A newer world is already refused at the meta level, so this only fires on real corruption.

---

## 5. Region file (`save/region.rs`)

### 5.1 Layout (format 1, little-endian)

```
offset          size     field
0               4        magic b"VXRG"
4               2        REGION_FORMAT = 1
6               2        flags (0; nonzero → unsupported)
8               4        rx (i32)
12              4        rz (i32)
16              4        n = entry count (u32, ≤ 1024)
20              4        reserved (0)
24              32 × n   entries, strictly increasing idx
24 + 32n        4        table_crc = crc32(bytes[0 .. 24 + 32n])
28 + 32n        …        payloads (in entry order, contiguous)
```

Entry (32 bytes):

```
0   2  idx u16       (col.x & 31) + (col.z & 31) * 32, < 1024
2   1  codec u8      0 stored, 1 lz4 block
3   1  reserved (0)
4   4  offset u32    from file start, ≥ 28 + 32n
8   4  len u32       compressed length
12  4  raw_len u32   ≤ MAX_RAW_LEN
16  4  crc u32       crc32 of the compressed bytes
20  4  reserved (0)
24  8  save_tick u64 sim tick of the snapshot (informational only)
```

Size: a region with 50 stored columns has a 1.6 KB table plus payloads (*estimate* 4-16 KiB per column), so well under 1 MiB. That makes rewriting the whole file cheap. *Measured (review):* fully built regions reach 2-3.4 MB (up to ~7 MB at 1024 columns), so the I/O thread coalesces saves per region (§8) instead of rewriting a region per column.

### 5.2 Parse

```rust
pub struct RegionPos(pub IVec2);
pub struct Entry { pub codec: u8, pub raw_len: u32, pub crc: u32, pub save_tick: u64, pub data: Vec<u8> }
pub struct RegionFile { pub pos: RegionPos, pub entries: BTreeMap<u16, Entry> }
pub enum RegionError { Short, Magic, Version(u16), Flags, Pos, Count, TableCrc, Order, Bounds }
/// Ok((file, bad)): `bad` lists entries whose payload failed its CRC or has
/// an unknown codec (dropped from `file`). Err: header/table unusable.
pub fn parse_region(pos: RegionPos, bytes: &[u8]) -> Result<(RegionFile, Vec<u16>), RegionError>;
pub fn serialize_region(r: &RegionFile) -> Vec<u8>;
```

**Header and table checks** (any failure is `Err`, and the whole file is set aside):
- `len ≥ 28`;
- magic;
- version ≤ 1;
- flags = 0;
- `rx/rz` match the file name;
- `n ≤ 1024`;
- `28 + 32n ≤ len`;
- `table_crc`;
- `idx` strictly increasing and < 1024.

**Per-entry checks** (a failure drops only that column, which is reported in `bad`):
- `offset ≥ 28 + 32n`;
- `offset + len ≤ file_len` (checked add);
- `raw_len ≤ MAX_RAW_LEN`;
- codec known;
- `crc32(payload) == crc`.

Decoding the payload itself happens on load. A decode error there is handled like `bad` (§6.2).

`serialize_region` is deterministic: entries in `idx` order, payloads contiguous, and no gaps.

### 5.3 Why a CRC at both levels

- The table CRC catches torn or garbage headers before any offset is trusted.
- The per-payload CRC lets one bad column regenerate without losing the region's other columns.
- With atomic writes, torn files should be impossible. The CRCs exist for disk faults, other tools and our own bugs, and they make the corruption tests meaningful.

### 5.4 Index scan (at open)

- For every `region/r.<rx>.<rz>.vxr` (the name parsed strictly; other names are ignored), read **only the header and table** (`read_table_prefix`: 24 bytes, then `32n + 4`) and run the header/table checks.
- Every listed entry goes into `on_disk`. Payload CRCs are not checked here: that is deferred to load, keeping the scan to header reads in cost.
- A file failing the header checks is renamed aside and its `.bak` restored if that passes the same checks (§6.2).
- A file that exists but **can't be read** (permissions, EIO) is listed as unreadable: never written this session (§6.2).

*Estimate*: 100 regions × a few KiB in ≤ 20 ms.

---

## 6. Crash safety, corruption, never deleting (`save/atomic.rs`)

### 6.1 `write_atomic(path, bytes, fail: FailPoint) -> io::Result<()>`

1. Open `path.tmp` with `create + truncate + write`, `write_all(bytes)`, then **`sync_all()`**. On Apple targets Rust's `sync_all` uses `fcntl(F_FULLFSYNC)`; plain `fsync` does not reach stable storage on macOS.
2. If `path` exists, `rename(path → path.bak)`. This atomically replaces the previous `.bak`, keeping one rolling generation.
3. `rename(path.tmp → path)`, atomic within the directory.
4. `File::open(dir)?.sync_all()` persists the renames. An error here is logged and ignored, since some filesystems refuse a directory fsync.

What a crash leaves behind at each step:

| Crash after | On disk | Next open |
|---|---|---|
| 1 (partial tmp) | `path` old, `path.tmp` garbage | `path` used; tmp ignored and overwritten next save |
| 1 (tmp synced) | `path` old, `path.tmp` complete | same (the newest save is lost, as with any crash before the save) |
| 2 | `path` missing, `path.bak` old, `path.tmp` new | `recover_backup` renames `.bak → path` (the old version) |
| 3 | `path` new, `path.bak` old | `path` used |

A half-written file is therefore never at `path`. Disk I/O cost on the I/O thread was two F_FULLFSYNCs per file write (temp file and directory, ~4 ms each on the M5 Pro, measured as `save.region_write_ms`).

**Durability modes (review round 1).** `write_atomic` (world.meta, restores) is `Durability::Full`. The I/O thread's region writes use `write_atomic_with(.., Durability::Ordered)`: `F_BARRIERFSYNC` on the temp file and directory, which orders the temp data before the renames (so each replace stays atomic across a power loss) without flushing the drive cache. After a pass of region writes one `full_sync(region dir)` (`F_FULLFSYNC`) makes them all durable, and only then are their saves acknowledged. Elsewhere both modes are `fsync`.

`FailPoint { None, AfterTmpWrite, AfterTmpSync, AfterBackup, AfterRename }` makes `write_atomic` return an injected `io::Error` at that point. Tests drive every crash state and check the table above. The production call passes `FailPoint::None`; the parameter is `pub(crate)` and costs nothing.

### 6.2 Corruption handling (I/O thread)

**Header or table bad** (on scan, or when a region is loaded for a read or a rewrite), `save::recover_region`:
- `rename_aside(path)` renames it to `path.corrupt-<unix_ts>`, adding `-1`, `-2` … if that name exists;
- if `path.bak` passes the header/table checks it is written back to `path` (the previous save) and used;
- otherwise the `.bak` is set aside too (so later writes can't rotate it away), the region's columns leave `on_disk`, and the region starts empty in the cache;
- if a rename or read fails, the region is treated as unreadable (below).

**Region unreadable** (the file exists but `read` fails: permissions, EIO, EMFILE, an evicted cloud file): never "empty", because the next save would replace every column stored in it, and the save after that its `.bak`. The region is marked unreadable for the session: its loads answer `LoadError::Unreadable` (the column regenerates for now but stays indexed), its saves answer `SaveFailed` (kept in memory as `Unsaved`, retried by autosaves, and reported by `close`, §9.1). The open-time scan passes the regions it couldn't read to the I/O thread.

**`world.meta` damaged** (not a newer format): if `world.meta.bak` parses, the damaged file is set aside and the backup restored; otherwise the error names both files.

**Bad payload** (CRC or codec at region load, or `DecodeError` at decode):
- `copy_aside(path)` is called once per region per session: `fs::copy` to `.corrupt-<ts>`, since the other columns are fine;
- a warning naming the column;
- the entry is removed from the cached `RegionFile`, so the next rewrite of that region doesn't carry corrupt bytes forward (the copy keeps them);
- the load is answered `Corrupt`.

The main thread then:
- generates that column with the **same ticket**;
- marks it `regenerated_after_corruption`, so that at insert its 8 neighbours' light goes `Lit → Stale` (urgent relight). They may have been lit against the column's old, edited blocks while it was unloaded;
- counts it in `StreamStats::disk_fallbacks`.

Never: `remove_file`, `remove_dir`, truncating a user file in place, or overwriting a `.corrupt-*` file. A `--world` directory only ever gains files, except the rolling `.bak` replacement and the `.tmp` overwrite.

---

## 7. Column store and streaming (`save/store.rs`, `stream.rs`)

### 7.1 Types

```rust
pub enum MemState {
    /// No durable copy exists (no --world, or the write failed): restoring
    /// takes the entry out and makes the column `unsaved`.
    Unsaved,
    /// A write with this sequence number is queued or running.
    InFlight(u64),
}
struct MemEntry { chunks: [Arc<Chunk>; COLUMN_CHUNKS], state: MemState }

pub struct ColumnStore {
    mem: FxHashMap<ColumnPos, MemEntry>,
    on_disk: FxHashSet<ColumnPos>,
    io: Option<SaveIo>,
    next_seq: u64,
    loads_in_flight: usize,
}
pub enum Lookup {
    /// Restore now. `clean`: a write of exactly these chunks is in flight.
    Memory { chunks: [Arc<Chunk>; COLUMN_CHUNKS], clean: bool },
    /// Ask the I/O thread.
    Disk,
    Generate,
}
impl ColumnStore {
    pub fn memory() -> Self;                                  // no --world: today's behaviour
    pub fn disk(io: SaveIo, on_disk: FxHashSet<ColumnPos>) -> Self;
    pub fn lookup(&mut self, col: ColumnPos) -> Lookup;
    pub fn load(&mut self, col: ColumnPos, ticket: u64);      // → IoRequest::Load
    /// Keeps `chunks` until durable; with I/O, sends them. Returns nothing:
    /// the result arrives in `poll`.
    pub fn store(&mut self, col: ColumnPos, chunks: [Arc<Chunk>; COLUMN_CHUNKS], tick: u64);
    pub fn poll(&mut self, out: &mut Vec<IoDone>);           // try_lock, never blocks
    pub fn write_meta(&mut self, text: String);
    pub fn flush_blocking(&mut self, timeout: Duration) -> Result<(), FlushError>;
    pub fn retry_unsaved(&mut self, tick: u64);               // re-sends Unsaved entries (with I/O)
}
```

`lookup` semantics:
- **A `mem` entry exists**:
  - `InFlight` → `Memory { clean: true }`, and the entry is **kept** until its ack;
  - `Unsaved` → the entry is removed and `Memory { clean: false }` is returned.
- **Else, `on_disk` contains the column**: `Disk`, unless `loads_in_flight ≥ IO_LOAD_CAP` (64). Then the lookup returns nothing and `schedule_one` leaves the column absent, so the scan retries next frame. Implemented as an early `can_load()` check before lookup.
- **Else**: `Generate`.

Without I/O, `lookup` and `store` reduce exactly to today's `saved` behaviour: `store` inserts `Unsaved`, and a restore removes it. The existing tests `edits_survive_unload_and_reload`, `raw_world_edits_survive_unload` and `restore_queued_then_unloaded_keeps_the_edit` keep passing unchanged.

### 7.2 `Column` additions

```rust
enum Source { Generated, Memory, Disk }
struct Column {
    // … existing fields; `modified` stays (stats, tests) …
    source: Source,
    /// World epoch when the column's current content was last known to be
    /// reproducible (generated) or handed to a write (disk/in-flight).
    saved_epoch: u64,
    /// Content not reproducible from disk or generation even without new
    /// edits (restored from an `Unsaved` memory entry, or a write failed).
    unsaved: bool,
    /// Regenerated because its stored copy was corrupt: neighbours' light
    /// must be recomputed at insert (§6.2).
    regenerated: bool,
}
fn dirty(c: &Column, world: &World, col: ColumnPos) -> bool {
    c.unsaved || world.last_edit_epoch(col) > c.saved_epoch
}
```

Invariant (tested): an edit's recorded epoch is strictly greater than any `world.epoch()` read before that edit. `edited_columns` records the epoch **after** the bump.

### 7.3 Flows

**Schedule (`schedule_one`, kind 2):**

```
ticket = next_ticket++
match store.lookup(col):
  Memory{chunks, clean} → column = Generating{ticket}, source Memory, modified;
                           ready_columns.push((ticket, col, chunks, 0, Restored{unsaved: !clean}))
  Disk                  → column = Generating{ticket}, source Disk; store.load(col, ticket)
  Generate              → as today (worker job), source Generated
```

**Poll (start of `Streamer::tick`, before `apply_columns`):** `store.poll(&mut done)`, then for each result:
- `Loaded { col, ticket, Ok(chunks) }`: if the column is still `Generating { ticket }`, push it to `ready_columns` as `Restored { unsaved: false }`. Otherwise count it in `stale_dropped`.
- `Loaded { col, ticket, Err(e) }`: if it is still `Generating { ticket }`, warn, set `regenerated = true`, `source = Generated`, and submit `Job::Generate { ticket, col }` in the interactive lane. Otherwise ignore it.
- `Saved { col, seq }`: if `mem[col].state == InFlight(seq)`, remove the entry. Always `on_disk.insert(col)`. A later write with a higher seq is still pending in mem, so the column is stored either way.
- `SaveFailed { col, seq, err }` (error log, rate-limited to one line per region per 10 s):
  - if `mem[col]` is `InFlight(seq)` and the column is not loaded: state becomes `Unsaved`, kept for the retry;
  - if it is loaded: remove the entry and set `columns[col].unsaved = true`.
- `MetaFailed(err)` is logged. `Flushed(token)` wakes `flush_blocking`.

**Insert (`apply_columns`):**
- `saved_epoch = world.epoch()` (after insertion), and `unsaved` is taken from the `ReadyColumn`.
- A `regenerated` column marks each loaded neighbour with `has_light` as `Stale` and queues it in `urgent_light`.
- The memory store **no longer removes the entry at insert**. `lookup` already took `Unsaved` entries, and `InFlight` ones stay until the ack.

**Unload (`unload`):** evaluate `dirty` **before** `take_column_edited`. Then:
- dirty → `store.store(col, chunks, tick)`;
- clean → drop the chunks. They are reproducible from generation, the disk, or a pending in-flight entry.

The Phase 4 rule "a restored column swept away while queued restores again" holds:
- `Unsaved` entries are taken at lookup, and the column then becomes `unsaved`, so a sweep before insert drops a `Generating` column with no chunks. That would lose the edits.
- So `lookup` returns `Memory` **without removing `Unsaved` entries** until `apply_columns` inserts the column, exactly as today's `saved` does: the removal moves to insert, for `Unsaved` only.
- Rule in one line: **the entry leaves `mem` when the column is inserted (Unsaved) or when its write is acknowledged (InFlight), never earlier.**

**Autosave snapshot (`Streamer::snapshot_dirty(&mut self, world: &World, tick: u64) -> usize`):**
- Candidates are `world.edited_columns` keys (a small set) plus loaded columns with `unsaved` (tracked in a small `FxHashSet` to avoid scanning every loaded column).
- For each loaded dirty column:
  - clone its 8 `Arc`s and call `store.store`, which inserts `mem` as `InFlight(seq)` and sends `Save`;
  - set `saved_epoch = world.epoch()` and `unsaved = false`.
- Then `store.retry_unsaved(tick)`.
- Main-thread cost: hash lookups plus 8 refcount bumps per dirty column. A later edit of a snapshotted chunk is `Arc::make_mut` copy-on-write (one 32 KiB copy per chunk, at most once per save interval).

**Settle:** `is_settled` already waits for `Generating` columns. The settle loop alternates `pool.recv_timeout(…)` with `store.poll`. When only I/O is outstanding (`store.loads_in_flight > 0` and the pool is idle), it waits on the store's condvar for 5 ms instead of the pool. This is headless-only, as today.

**`unload_all(world, sink)`** (reload, close): every column goes through `unload`, so dirty ones are stored. Then `ready_columns` are dropped (their `mem` entries stay), and in-flight worker results are dropped by staleness.

### 7.4 New stats (`StreamStats`)

- `columns_from_disk`, `columns_from_memory`;
- `disk_loads_in_flight`, `disk_fallbacks`;
- `saves_pending` (mem entries `InFlight`), `unsaved_columns`;
- `saved_columns` keeps its name and meaning: all `mem` entries.

The title shows ` · saving N` while `saves_pending > 0` for more than one second.

---

## 8. The I/O thread (`save/io.rs`)

```rust
pub enum IoRequest {
    Load { col: ColumnPos, ticket: u64 },
    Save { col: ColumnPos, seq: u64, tick: u64, chunks: [Arc<Chunk>; COLUMN_CHUNKS] },
    Meta(String),
    Flush(u64),
    Shutdown,
}
pub enum IoDone {
    Loaded { col: ColumnPos, ticket: u64, result: Result<[Arc<Chunk>; COLUMN_CHUNKS], LoadError>, micros: u32 },
    Saved { col: ColumnPos, seq: u64 },
    SaveFailed { col: ColumnPos, seq: u64, err: String },
    MetaFailed(String),
    Flushed(u64),
    /// Per region write, for the bench: (encode µs total, write+fsync µs, bytes).
    RegionWritten { encode_us: u32, write_us: u32, bytes: u32 },
}
pub struct SaveIo {
    tx: mpsc::Sender<IoRequest>,
    done: Arc<(Mutex<Vec<IoDone>>, Condvar)>,
    thread: Option<JoinHandle<()>>,
    next_flush: u64,
}
```

The thread is named `voxen-io` and calls `qos::set_io_thread_qos()` (utility) first.

**Loop:**
1. `rx.recv()` blocks (this is the I/O thread). Then drain all requests available with `try_recv` into:
   - `loads: VecDeque`;
   - `saves: BTreeMap<RegionPos, BTreeMap<u16, (seq, tick, chunks)>>`, where for the same column the latest seq wins and the superseded seq is acknowledged as `Saved`, since the newer write covers it;
   - `meta: Option<String>`, latest wins;
   - `flushes: Vec<u64>`.
2. **Loads first.** For each load:
   - get the region from the cache (read and parse it on a miss, §6.2 on errors);
   - take the entry: missing → `LoadError::Missing`, which the main thread handles as a fallback without the corruption flag (the index was stale; this should be impossible);
   - decompress, then decode.
3. **Saves, one region at a time, coalesced.** Saves are held per region for `SAVE_COALESCE` = 5 s after the region's first queued save (the thread waits with `recv_timeout` until the oldest held region is due); a `Flush` or `Shutdown` writes everything at once. A region therefore costs at most one rewrite per window, however many of its columns unload in it (measured before: 120 column saves → 76 region writes, 173 MB in 20 s at fly600). Held saves are safe to read back: the store keeps each in memory (`InFlight`) until acknowledged. The window adds at most 5 s to what a crash can lose beyond the autosave interval. For each due region:
   - ensure it is cached;
   - encode and compress each new column, replacing its entry;
   - `serialize_region`, then `write_atomic`;
   - on success, queue `Saved` for each column (sent after the pass's single `full_sync`, §6.1); on error, send `SaveFailed` for each and **evict the region from the cache**, so the next access rereads the durable file. An unreadable region (§6.2) is never written: its saves fail at once.
   - Between regions, do another non-blocking drain and serve any new loads first. A large save batch therefore delays a streaming load by at most one region write.
4. `meta` → `write_atomic(world.meta)`, **after** the region writes of the same batch.
5. Send `Flushed(token)` for each flush, then `notify_all`.
6. `Shutdown` (from `Drop`) processes everything queued, then exits. `Drop` joins with no timeout; `flush_blocking` before drop is the bounded wait.

**Region cache:** `FxHashMap<RegionPos, RegionFile>` with an LRU bound of 64 regions or 64 MiB of payload bytes, evicting least recently used first. Every cached region is clean, since writes are synchronous within the loop.

**`flush_blocking(timeout)`:** send `Flush(token)`, then wait on the condvar until `Flushed(token)` appears or the timeout passes. Results other than the token are left in the vec for the next `poll`. On timeout, return `FlushError::Timeout` and log the pending count. The caller still exits; the data is in whatever state the atomic writes reached, never torn.

Encoding on the I/O thread costs a *estimated* 0.1-0.3 ms per column. That is fine at autosave rates (tens of columns). Bulk unloads during fast flight with many modified columns only queue work on this thread, never on the frame thread.

Rejected: encoding on the worker pool. Fewer moving parts matter more than parallel encode at these rates. Revisit if `save.flush_ms` for 200 columns exceeds 1 s.

---

## 9. Session, autosave, exit, CLI, scripts

### 9.1 Session

- `Session::open(streamer: Streamer, spawn: Spawn, meta: Option<&WorldMeta>, save: Option<SaveHandle>) -> Session`. `SaveHandle` holds the `WorldDir` (lock), the meta template and `autosave_ticks`.
- With a meta that has `player`: `Sim::restore(meta)` sets the feet, the yaw/pitch (also the camera's), the mode, the hotbar, `sim.tick = meta.tick`, and the day clock. `player.spawned = true`, so the first tick doesn't stand the player on the surface (they may have saved in a cave). Physics freezes until the area loads, as today.
- `Session::save(&mut self, flush: Option<Duration>)`:
  1. `streamer.snapshot_dirty(&world, sim.tick)`;
  2. `store.write_meta(format_meta(&self.meta_now()))`;
  3. if `flush` is set, `store.flush_blocking(t)`.
- Autosave: in `Session::frame` after the ticks, `if autosave_ticks > 0 && sim.tick >= next_autosave { save(None); next_autosave = sim.tick + autosave_ticks }`. It is tick-based, so it is deterministic and paused with the sim. Main-thread cost goes in the `FrameReport` as `save`.
- `Session::close(&mut self, sink)`:
  1. `streamer.unload_all(world, sink)`, which stores every dirty column, including unload-time edits;
  2. write the meta;
  3. `flush_blocking(10 s)`;
  4. if any edited column is still unsaved (failed writes are `Unsaved` store entries), `retry_unsaved` and flush once more; if some still failed, **return an error** (the window logs it, scripts exit non-zero, `reload` stops). `save(Some(t))` (script `save`) errors the same way;
  5. drop (the I/O thread joins and the lock is released).
- Scripts pause the day clock for stable output; that forced pause is not saved (`SaveState::day_paused_kept`): the world keeps its own `day.paused` unless the script runs `time run|pause`.

### 9.2 Exit paths

| Path | What happens |
|---|---|
| Window close, ⌘Q, `event_loop.exit()` (autopilot end, frame error) | `App::exiting()` → `session.close(sink)`. winit 0.30 calls `exiting` on every orderly exit. |
| `--script` end | `close` after the last step. |
| `reload` | `close`, then reopen (§9.4). |
| SIGINT/crash | No save. The last autosave and the atomic writes bound the loss to ≤ 45 s of edits. Documented in README; no signal handler in 5b. |

Esc only releases the mouse in this game; there is no Esc-quit, so nothing to hook.

### 9.3 CLI

- `--world <dir>` is accepted by play, `--script`, `--screenshot` and `--bench`; it is a parse error with `--poses`.
- `--autosave S`: seconds of game time, `0` or `5..=3600`, default 45. Valid only with `--world` (a parse error otherwise). Converted to ticks.
- `--seed` sets `seed_given = true`.

Usage text and parse tests are updated.

### 9.4 Script language additions (`script.rs`, `headless::run_script`)

| Command | Meaning |
|---|---|
| `save` | `session.save(Some(30 s))`. Error at the line if there is no `--world`. |
| `reload` | `session.close(sink)`; reopen `WorldDir` and meta from the same path; build a new `Streamer` + `Session` from them; `update_view` + settle; run 2 standing ticks, as at script start. Error without `--world`. The renderer's chunk store is emptied by `close` (every chunk removed through the sink). |
| `expect source <x> <z> generated\|stored\|disk` | The column holding block (x, z) is loaded and came from that source. `stored` means memory or disk, for scripts where an unload write may or may not have been acknowledged yet. |

The existing `expect block`, `expect light`, `expect feet`, `expect mode` and `expect time` cover what reloads must preserve.

---

## 10. Light: recompute on load (decision and numbers)

**Correctness.**
- The light of column C is a pure function of the blocks of C and its 8 neighbours (Phase 5a §5.1, tested: `light_is_load_order_independent`).
- A stored column reloads with identical blocks, and its unmodified neighbours regenerate identically (same seed and generator version, which §3.2 enforces). So recomputed light equals the light before saving, bit for bit.
- Reload equivalence (§17.1, `reload_is_equivalent`) checks this directly.

**Cost of recomputing:**
- `light.per_column` is 0.35 ms avg / 1.21 ms p99 on workers (5a §20.1). It runs in the existing `Lit` stage with no new code.
- Restored columns already pass through `LightState::Needed` in `apply_columns`.
- A whole R12 disc of stored columns (≈ 500) costs the same light work as generating it. Only generation (0.72 ms per column) is replaced by read + decode (*estimate* 0.05-0.2 ms).

**Cost of storing:**
- up to 2 × 16 KiB nibbles per dense-light chunk, about 2-3× the block payload;
- a second staleness rule: stored light next to a neighbour that changed since would be wrong;
- a "light from disk" path through the column stage machine.

**Rejected.** Revisit only if `load.settle_ms.disk` exceeds 1.5 × `load.settle_ms.gen` because of the light stage, which the bench breaks out.

---

## 11. Water polish

### 11.1 Base colour and tile

- `water_pixel` keeps its structure (noise brightness, light streaks) with a less saturated base: **sRGB [56, 104, 172]** (was [30, 82, 200]).
- The blue shift that the old tile carried now comes from the depth tint (§11.3) and, at night, the moon tint (§12).
- `WATER_ALPHA` stays 180 for the tile. The water fragment shader no longer uses texture alpha (§11.3).
- Tuning within ±12 per channel on screenshots is allowed; the final value is recorded in §21.

### 11.2 Animation (`texture.rs`, `vs_water`)

**Frames:**
- `WATER_FRAMES = 32` layers are appended after every `Tex` layer: `WATER_FRAME_BASE = Tex::ALL.len()`. `Tex` stays append-only and gets no new variants.
- Frame 0 is also written to `Tex::Water`, for any non-animated use.

**Frame `f`, pixel `(x, y)`:**
- `v = periodic_noise(x, y, f)`: smooth value noise on a lattice with spacing (4 px, 4 px, 8 frames), wrapped modulo (16, 16, 32). Lattice values come from `hash32(seed_const, ix mod 4, iy mod 4, it mod 4)` with smoothstep interpolation. It is periodic in x, y and time by construction.
- `streak = periodic_noise2(x, y, f) > 0.80`, a second lattice (8 px, 2 px, 16 frames), which gives horizontal ripple highlights.
- `brightness = streak ? 1.22 : 0.90 + 0.14·v`. Then `tint(WATER_BASE, brightness)`, rounded to u8, with alpha `WATER_ALPHA`.
- It is a pure integer/f32 function with no trig, so it is deterministic. Mips per layer, as for other layers.

**Frame selection:**
- `Environment::water_tick: f64` = `sim.tick + alpha`. Headless screenshots use 0; scripts use the session's tick.
- The renderer computes `frame = (floor(water_tick / 2) as u64 % 32)` and writes `camera.water.w = (WATER_FRAME_BASE + frame) as f32`.
- `vs_water`: `if layer == WATER_TEX { layer = u32(camera.water.w) }`. `WATER_TEX` is a WGSL const pinned to `Tex::Water as u32` by a unit test, like `CORNERS`/`SHADE`.
- The water clock runs while the day clock is paused (F7), because the sim tick keeps advancing.

The cost is ≈ 44 KB of texture and one select per water vertex. Rejected: UV scrolling or distortion, which smears texels or reads as a sliding tile; and crossfading, which is not pixel-art.

### 11.3 Shoreline depth in the mesh (`mesh.rs`, quad word 1 bits 18-29)

**Depth of a water cell** (in the padded `MeshInput`): the number of consecutive water cells from it straight down, itself included. It is capped at 7, and capped by the snapshot: if the count reaches the padding layer (local y = −1) and it is still water, the depth is 7.
- This is a pure function of the `MeshInput`, so the edit dirty set covers it with no new rule.
- The surface at sea level (y 62, local 30 of chunk y 1) always has 31 cells of room, so the cap only affects water surfaces within 6 blocks above a chunk's bottom.

**Corner depth of a water top quad** (`+Y` face of a water cell with non-water above): for each of the 4 corners, average the depth of the 4 cells at the quad's y that share that corner vertically. A non-water cell counts 0. Then round to the nearest integer in 0..=7. This is the same 4-cell footprint as smooth light's corner samples, so shores fade across the last block toward the sand.

**Other water quads** (sides, bottom): depth 7 on all corners. They render as they do today, except that alpha comes from depth.

**Bits (word 1):**

| bits | field |
|---|---|
| 0-15 | texture layer (unchanged) |
| 16 | `FLAG_LOWERED_TOP` (unchanged) |
| 17 | `FLAG_EMISSIVE` (unchanged) |
| **18 + 3k .. 20 + 3k** (k = 0..3) | **corner k water depth 0-7** (water quads only; 0 elsewhere) |
| 30-31 | reserved |

- `QuadDesc` gains `depth: [u8; 4]`; `pack`/`unpack` and `merge_key` include it (bits 74-85 of the u128 key).
- Phase 2 §7 and Phase 5a §8.5 tables get a pointer to this table.
- A test pins `vs_water`'s decode to `Quad::pack`.

**`vs_water`** (the water pipeline's vertex entry; `vs_main` is unchanged for the other pipelines) outputs `WaterOut`, which is `VertexOut` plus:
- `@location(4) depth: f32`: the corner's depth, interpolated;
- `@location(5) @interpolate(flat) top: u32`: 1 for a `+Y` face.

Shared work goes through a helper `fn vertex(slot, vi) -> VertexOut` used by both entries.

**`fs_water`** (eye above water, or front face):

```
let k     = 1.0 - exp(-in.depth / 2.5);                  // 0 at the shore, 0.94 at 7
let alpha = mix(0.42, 0.88, k);
let tint  = mix(vec3(1.10, 1.16, 1.00), vec3(1.0), k);   // shallow: lighter, slightly green
let c     = lit(tex.rgb * tint, in);                     // same light curve and night grade as terrain
far-opacity and fog: unchanged (`far` mixes alpha → 1 before the fog start; not underwater)
```

- Sky and block light come through `lit()` exactly as for terrain. The mesher already gives water light (no AO), so water at night, in caves and near glowstone is lit consistently with Phase 5a.
- No foam band: a sub-texel gradient doesn't fit the pixel-art direction.

**Rejected for 5b:** scene-depth thickness (Option B of the research report). It needs depth `StoreOp::Store`, `TEXTURE_BINDING` on the depth texture, a world-pass split with a read-only depth attachment, and a `gpu_pass` bracket change. It only pays off together with screen-space refraction/reflection, which is Phase 6, where it becomes the HDR target's job. Vertical depth matches the blocky look; its limit is that a steep drop-off seen at a grazing angle reads as its vertical depth.

### 11.4 Underwater view

**Fog colour:**
- `Session` computes the eye block's effective `(sky, block)` light each tick (`world.light_at(eye.floor())`, `(15, 0)` if unloaded or above the top). It eases a stored `eye_light: Vec2` toward it: `eye += (target − eye) × 0.3` per tick, snapped at spawn, teleport, reload and the first frame. Tick-based, so it is deterministic.
- `Environment::eye_light` carries it.
- The renderer sets both sky colours to `atmosphere::underwater_fog(eye_light, sky)` = `linear(WATER_FOG_SRGB) × shade(grey 1.0, eye_sky, eye_blk, sky_state)`, where `shade` is the CPU mirror of `light_mult` plus the night grade (§12).
- Results: at noon in open water (sky 15) this is exactly today's colour. At night it darkens with the moonlight and is graded, so it no longer glows. In a flooded cave it falls to the ambient floor; next to glowstone it is warm.

**Fog shape:**
- Underwater (`fog.w = 1`), `apply_fog` uses `f = 1 − exp(−d · 4 / fog.y)` with `fog.y = WATER_FOG_END = 24`, i.e. a scale of 6 blocks: 0.49 at 4 blocks, 0.98 at 24. Above water nothing changes.
- The sky pass already paints the fog colour underwater, so the fog meets the "sky" seamlessly.

**Surface from below (Snell's window), in `fs_water` when `camera.fog.w > 0.5 && !front_facing && in.top == 1`:**

```
let c_up   = normalize(in.view).y;                        // > 0 looking up at the surface
let window = smoothstep(0.64, 0.69, c_up);                // critical angle 48.6° → cos 0.661
let sky_c  = camera.water.rgb;                            // the real sky (not the fog colour)
let tir    = camera.sky_horizon.rgb * 0.85;               // reflected deep water
let rgb    = mix(tir, sky_c * tex_brightness, window);
let a      = mix(1.0, 0.60, window);
→ apply_fog(rgb, view) with alpha a
```

- `camera.water.rgb` is computed on the CPU as `mix(horizon, zenith, 0.75)` of the **above-water** `SkyState`, plus `glow × 0.5`, scaled by the night grade's luminance. It is set every frame; above water it is unused.
- `tex_brightness = dot(tex.rgb, LUMA) / dot(WATER_BASE_LINEAR, LUMA)` lets the ripple pattern show in the window.
- Non-top faces seen from inside water, and every face when the eye is above water, take the normal path.
- `eye_in_water` (the 14/16 surface) stays the single source of truth for `overlay.underwater`, which drives `fog.w`. That keeps the TIR branch and the fog in agreement when the eye sits exactly at the surface.

### 11.5 Uniform changes (`CameraUniform`, 288 B → 304 B)

| Field | Before | After |
|---|---|---|
| `misc.x` | reserved | **night factor `n`** (0..1) |
| `water` (new vec4, appended after `misc`) | | rgb = Snell's window sky colour (linear), w = animated water layer |

The WGSL field-order test is updated.

---

## 12. Night grade (`shader.wgsl` `lit()`, `atmosphere.rs`)

**Cause (Phase 5a gate):**
- Night `sky_light` was (0.60, 0.68, 1.0) × 0.24 per channel. Multiplied into sand's yellow albedo, it gives an exactly neutral grey: linear ≈ (0.050, 0.058, 0.060).
- Snow becomes clearly blue (0.062, 0.085, 0.16), so in a blue frame the eye reads the sand as white.
- Water: blue tile × blue light gives a saturated blue.

**Changes:**
1. **Night keys** (`atmosphere::KEYS`): the elevation −0.25 key's `sky_light` becomes **(0.80, 0.86, 1.0)** with intensity **0.18**. This keeps the luminance of a grey surface within ±5% of Phase 5a: luma 0.64 × 0.24 ≈ 0.86 × 0.18. The −0.10 key and all keys above are unchanged, so sunsets and sunrises are identical.
2. **Night factor** `n = smoothstep(0.0, −0.10, sun_dir.y)` (`atmosphere::night_factor`), into `misc.x`. It is 0 whenever the sun is up.
3. **Grade in `lit()`**, behind `if camera.misc.x > 0.0`. This is a uniform branch, so day frames run exactly the old arithmetic and are bit-identical:

```
c      = albedo * light_mult(sky, blk) * ao_shade            // as in 5a
// share of sky light in the perceptual sum (block light stays photopic)
ps     = dot(bright(sky) * camera.sky_light.rgb, LUMA)
pb     = dot(warm(bright(blk)) * camera.block_light.rgb, LUMA)
s      = ps / max(ps + pb, 1e-4)
// scotopic albedo, rods barely see red/yellow (Jensen et al. 2000, V on sRGB primaries)
a      = dot(albedo, SCOT)                                    // SCOT = (0.033, 0.766, 0.202)
target = dot(c, LUMA) / max(dot(albedo, LUMA), 1e-4)          // light luminance reaching the surface
       * a * pow(a / 0.5, NIGHT_CONTRAST)                     // NIGHT_CONTRAST = 0.3: bright yellows drop vs. whites
c_n    = target * MOON_TINT                                   // MOON_TINT = (0.94, 1.00, 1.15), luma 1
c      = mix(c, c_n, camera.misc.x * s * NIGHT_K)             // NIGHT_K = 0.6
```

`atmosphere::night_grade(albedo, c, sky, blk, n, sky_light) -> Vec3` mirrors it. `atmosphere::shade(albedo, sky, blk, &SkyState, gamma, ambient)` is the full CPU mirror of `lit()` (without AO), used by the tests and the underwater fog.

**Expected effect** (hand-worked from the formulas, confirmed by the §17.1 tests):
- at midnight, sand luminance ≈ 0.55 × snow (was 0.67);
- sand stays warmer than snow (r/b ratio), so the two separate in both brightness and hue;
- night water saturation falls from ≈ 0.99 to ≈ 0.65 (linear `(max − min) / max`);
- torch- and glowstone-lit areas (sky 0) are unchanged at night;
- caves are unaffected: `s = 0` without sky light, and the ambient floor stays grey.

The constants (`NIGHT_K`, `NIGHT_CONTRAST`, `MOON_TINT`) may be tuned on screenshots within the §17.1 tests' bounds. The final values go in §21.

---

## 13. Water flow: deferred to Phase 5c

It touches block ids, the mesher, the quad format, the face rule, the `MAX_QUADS_PER_CHUNK` bound, physics, a tick scheduler and edit batching (*estimate* 1.5-2k lines with tests). It does not fit beside persistence in one phase. Decided now so that 5b doesn't block it:

**Rules** (Minecraft Java, `FlowingFluid`):
- amounts: source 8, flowing 7..1, falling = 8 with water above;
- updates every 5 ticks;
- down first; sideways only from a source or over a non-passable floor;
- the sideways direction is the shortest path (≤ 4) to a drop, with ties all taken, at amount − 1;
- infinite source: ≥ 2 horizontal sources and a solid or source floor;
- a scheduled-tick queue `BTreeMap<u64, Vec<IVec3>>` with a dedup set, in fixed order. Never `HashMap` order.

**Ids:**
- `FlowingWater1..7` and `FallingWater` appended after `Lamp`;
- every water predicate treats them as water;
- `face_visible` treats any two water variants as the same fluid, but draws the strip of a side face above a lower neighbour's surface. Recheck the quad bound then.

**Quad bits:** water quads have no AO, so `vs_water` will read flow corner heights (4 × 4 bits, 1/16 steps) from **w2 bits 0-7 (the AO slot) and 24-31**. Word 1 bits 30-31 stay free. The depth bits (18-29) don't move.

**Persistence:**
- region payloads store raw ids, so the new ids round-trip with no format change;
- pending ticks are not stored: when a stored column is restored, its flowing cells are scanned and rescheduled;
- generated columns hold only stable sources and never need a scan.

**Sim:** `src/sim/fluid.rs`, pure and tested on the `Fake` world. Fluid writes are batched per tick into one `Streamer::apply_edit`. A target whose column isn't loaded parks its tick until the column is inserted, since unloaded terrain is solid.

---

## 14. Threading model and determinism

| Thread | Work | QoS |
|---|---|---|
| frame (main) | sim, stream bookkeeping, edits, store bookkeeping (hash maps, `Arc` clones), rendering | user-interactive (unchanged) |
| workers | generation, light, meshing (unchanged lanes) | per-lane (unchanged) |
| `voxen-io` (new, only with `--world`) | file reads and writes, region parse and serialize, lz4, CRC, column encode and decode | utility |

**Communication:**
- Main → I/O: `mpsc::Sender::send`, which never blocks.
- I/O → main: the `Mutex<Vec<IoDone>>` that the main thread only `try_lock`s; a contended frame takes its results next frame. The `Condvar` is used only by headless `flush_blocking` and the settle wait.

**Determinism:**
- Byte-identical outputs for two runs with the same inputs: encode is deterministic (palette order, entry order), so the same world state gives the same region bytes. This is tested.
- Screenshots and scripts: disk loads complete before `settle` returns, and the water frame and eye light are tick-based. Two `--script` runs from the same starting world directory produce identical PNGs; this is a gate (copy the directory first).
- Reload equivalence: blocks are identical by the codec round trip; light is identical by Phase 5a determinism (§10).
- Nondeterministic and allowed: *when* an unload write is acknowledged, i.e. whether a column comes back from memory or from disk. Scripts use `expect source … stored` for that case.

---

## 15. Compatibility with later phases

- **Phase 5c (flow):** §13. Ids round-trip; the reserved bits are listed; no persistence change.
- **Phase 6 (greedy/binary meshing, LOD, GPU culling, HDR, shadows, SSR):**
  - `merge_key` includes the water depth, so merged water keeps its shore gradient only across equal depths;
  - LOD meshes are derived and never stored. **Source rule (decided now):** an LOD job for a column resolves its blocks through the same `ColumnStore::lookup` as the near field (memory → disk → generation), never by calling `generate_column` directly, or a player's builds would vanish or reappear at the LOD boundary. To keep far LOD cheap for edited columns, `PAYLOAD_FORMAT 2` adds an optional per-column summary section (heightmap + top block per x, z, written at save time) that an LOD read takes without decoding blocks (decode is ~80-140 µs per column on the I/O thread); the entry's reserved u32 can flag it. `lookup` becomes `pub(crate)` for that path;
  - SSR/refraction will add the scene-depth read (§11.3 rejected option) on top of the HDR pass; the baked depth stays as the cheap tier ("quality toggle: Low");
  - the night grade moves into the tonemapper if the HDR pass lands, as the same function with the same tests.
- **Palette storage in memory (notes backlog):** `codec.rs`'s palette and nibble code is the in-memory format's prototype. `ChunkData::Palette` could reuse it.
- **Multiplayer (Phase 7+):**
  - the I/O thread and `ColumnStore` belong to the authoritative server;
  - clients get columns over the network through the same `Lookup::Disk`-style asynchronous path, keyed by ticket;
  - `world.meta`'s player section becomes per-player files (`players/<id>.meta`) with the same key/value format; the `extra` passthrough keeps old worlds loadable;
  - entities get their own region payload section in format 2.
- **Bigger worlds:** the region index is a hash set of stored columns, which only grows with edits, not with exploration.

---

## 16. Bench additions (`bench.rs`; `key: value` and `BENCH_JSON`)

These need `--world <empty dir>`; without it they print `save.skipped`.

| Key | What |
|---|---|
| `save.encode_us` avg/p50/p99 | `encode_column` + `compress` per column, over 200 edited columns from the static region |
| `save.decode_us` avg/p50/p99 | `decompress` + `decode_column` per column |
| `save.bytes_per_col` avg/max, `save.raw_bytes_per_col`, `save.bytes_per_col_rawids` | compressed bytes (palette path), raw payload bytes, and compressed bytes if raw ids were used (§4.1) |
| `save.autosave_main_us` avg/max | main-thread time of `snapshot_dirty` with 200 dirty columns (8 `Arc` clones each) |
| `save.region_write_ms` avg/max | per region: serialize + `write_atomic` incl. F_FULLFSYNC (I/O thread) |
| `save.flush_ms` | wall time from `save` to `Flushed` for 200 columns |
| `save.index_ms` | open-time index scan of the written world |
| `load.settle_ms.gen` / `load.settle_ms.disk` | R12 settle at the fly start with every disc column edited (a `Log` block on each surface) saved vs. regenerated: the same scene from disk after reopening, vs. a fresh generated settle of the identical edits applied in memory |
| `load.per_column_us` avg/p99 | I/O thread read + decode per loaded column (from `IoDone::Loaded::micros`) |
| `load.light_ms` | light stage share of the disk settle (sum of light job time) |
| `fly50/200/600.*` | unchanged keys; with `--world` the session runs with a disk store, autosave every 2 s of game time (stress), and edits from the edit cases; adds `fly*.io_loads`, `fly*.saves` |
| `gpu_pass` cameras | adds `underwater` (from `--poses`), and runs `spawn` at 00:00 (`night_spawn`) for the grade's cost |

---

## 17. Test plan

### 17.1 Unit tests (`cargo test`, pure)

**Codec (`save/codec.rs`):**
- round trip of random dense chunks: 1, 2, 16 and 17 distinct ids, Uniform, all 14 blocks, every chunk kind in one column;
- round trip of real generated columns (spawn, ocean, mountain, cave);
- `compact()` behaviour preserved (a Uniform-equivalent dense chunk decodes as Uniform);
- counters and face bits equal those of a freshly built chunk;
- encoding is deterministic;
- palette indices ≥ n are rejected;
- unknown block id → `BlockId`;
- trailing bytes → `Trailing`;
- truncation at **every** byte offset of a small payload gives `Err`, never a panic;
- 10,000 seeded random byte flips across the compressed payload give `Ok(identical)` or `Err`, never a panic, and never an allocation over `MAX_RAW_LEN` (asserted by checking `raw_len` before decompress).

**Region (`save/region.rs`):**
- serialize/parse round trip, including 0 entries, 1 entry and 1024 entries;
- every header check triggers its error (magic, version, flags, pos, count, table CRC, order, bounds);
- one bad payload CRC drops only that entry;
- `offset + len` overflow and out-of-file ranges are caught;
- negative region coordinates in names and in `>> 5` / `& 31`.

**Atomic writes (`save/atomic.rs`)**, in a temp dir under `std::env::temp_dir()` (never the repo):
- each `FailPoint` leaves the state in the §6.1 table;
- after `recover_backup` + read, the content equals the old or the new version, never a mix;
- a stale `.tmp` is overwritten;
- `rename_aside` never overwrites an existing `.corrupt-*` file (suffixes);
- no test path calls `remove_file`. Checked by a grep test over `src/save/` for `remove_file`/`remove_dir`, so the rule is enforced in code.

**Meta (`save/meta.rs`):**
- round trip, including the exact floats (f64 feet, f32 look) and the seed in hex;
- unknown keys are preserved in order;
- a missing `player` gives a new-world spawn;
- format 2 is refused;
- comments and whitespace are handled;
- `resolve_seed` covers all four cases;
- a generator mismatch error carries the exact message;
- `NotAWorld` for a non-empty folder;
- the lock: a second `WorldDir::open` in the same process fails `InUse` while the first is alive, and succeeds after drop.

**Generator pin:** `GENERATOR_VERSION` matches a hash of 6 generated columns (default seed, fixed positions). A worldgen change fails this test with "bump GENERATOR_VERSION".

**Store and streamer** (`stream.rs` tests, fake generator, temp dir):
- `disk_load_is_never_generated`: a stored column comes back with `source == Disk`, and the generator's call counter shows no call for it;
- `reload_is_equivalent`: edit (surface, chunk corner, glowstone in a cave, a sealed shaft), `save`, flush, drop the streamer and world, then reopen and settle. Blocks and **light** of every chunk in the 5×5 columns around the edits must equal the pre-reload state **and** a from-scratch `Reference` light;
- `clean_reloaded_columns_are_not_rewritten`: reload, unload without edits; the I/O request count stays 0 and the region file mtime/bytes are unchanged;
- `write_in_flight_then_reload_reads_memory`: an I/O thread paused by a test gate gets a save, then the column unloads and is re-requested; it is restored from memory, not regenerated;
- `ack_of_older_seq_keeps_newer_entry`;
- `save_failure_marks_unsaved_and_retries` (a read-only region dir, or an injected fail point);
- `corrupt_payload_regenerates_and_relights_neighbours`: flip a byte, reload; the column is `Generated`, `disk_fallbacks == 1`, neighbours are relit and exact, `.corrupt-*` exists, and the original bytes are preserved there;
- `corrupt_header_set_aside`;
- `no_world_is_unchanged`: the three existing persistence tests pass with `ColumnStore::memory()`;
- `edit_after_snapshot_is_dirty` (epoch strictness, §7.2);
- `autosave_snapshot_is_consistent_under_copy_on_write`: edit after the snapshot; the written column equals the snapshot, not the edit.

**Mesh:**
- water depth corners: a 1-deep shore on sand gives 0 at the sand corners and 1 inside; open sea gives 7; capped at the snapshot bottom;
- the depth is in `merge_key`;
- `pack`/`unpack` round trip with depth;
- `vs_water`'s depth decode is pinned like `CORNERS`;
- `WATER_TEX` const = `Tex::Water`.

**Texture:**
- 32 frames are periodic: frame 32 would equal frame 0 (generate f = 32 and compare);
- consecutive frames differ in ≥ 10% of pixels;
- each frame is tileable (wrapped lattice);
- alpha is `WATER_ALPHA`;
- the layer count is `Tex::ALL.len() + 32`.

**Night grade** (`atmosphere::shade`):
- noon output is bit-equal to the 5a formula for 1,000 random (albedo, sky, blk);
- `n = 0` for every time with the sun up;
- at midnight, open sky:
  - luma(sand) ≤ **0.60** × luma(snow);
  - sand r/b > snow r/b;
  - grey-albedo luminance within ±5% of 5a;
  - water saturation ≤ **0.75** (5a: 0.99);
- block-lit (sky 0) at midnight is unchanged within 1e-6;
- the underwater fog colour at noon with sky 15 equals the 5a colour, at midnight it is ≤ 0.2 × noon, and at sky 0 / blk 0 it is the ambient floor.

**CLI:** `--world`, `--autosave` (range; needs `--world`), `--world` with `--poses` is an error, `seed_given`.

**Script:** `save`, `reload`, `expect source` parse; `reload`/`save` without `--world` give an error with the line number.

### 17.2 Visual checks (headless, release, read every PNG)

All from the scratchpad (`…/scratchpad/phase5b/`). Each is compared against the Phase 5a binary's output for the same command (build it from the pre-5b commit into the scratchpad).

| Shot | Expectation |
|---|---|
| `forest`, `cave`, `mountain` poses at noon | **byte-identical** to 5a (no water in view, `n = 0`) |
| `spawn` noon | differs from 5a **only in water pixels**: a diff mask overlaid on the shot shows only the sea; the shore visibly fades to sand |
| `spawn`/`coast` at 00:00 | sand reads beige-grey, clearly darker and warmer than snow; water blue-grey, not saturated |
| `snowy` at 00:00 next to a beach (`--cam` found with `--poses`) | snow vs sand side by side |
| `underwater` at noon, 00:00, and in a flooded cave (script) | fog darkens at night and in caves, no glow; exponential falloff |
| `underwater` looking up (pitch +60 and +20) | Snell's window: sky disc overhead, mirror-dark outside it, soft edge |
| shore close-up, tick 0 vs tick 2 vs tick 64 | ticks 0 and 64 identical (period 32 frames × 2 ticks); ticks 0 and 2 differ only in water pixels |
| `--world D` screenshot twice | byte-identical; and identical to the same edits replayed in memory (script) |
| far_pos/far_neg | water depth and animation are the same as at the origin |

### 17.3 Gate scripts (`scripts/`, run from the scratchpad with a fresh `--world` dir each)

- `save_reload.vxs`: edits (surface break/place, chunk-corner `fill`, glowstone in a dug room, water placed on sand), `expect light`, `save`, `reload`, `expect source … disk`, the same `expect block`/`expect light` lines, a shot. Then a **second run** of a check-only script against the same dir.
- `save_unload.vxs`: edits, `tp` 1,000 blocks away (unload), `tp` back, `expect source … stored`, the blocks.
- `save_persist_a.vxs` / `save_persist_b.vxs`: A edits, sets the time, flies, selects slot 7 and ends (exit save). B (same `--world`) expects the blocks, `expect feet`, `expect mode fly`, `expect time`, and a shot identical to A's last shot.
- `water_shore.vxs`: noon shore shots at ticks 0, 2 and 64.
- `water_night.vxs`: 00:00 above and below water, looking up.
- All 20 existing gate scripts pass (without `--world`, unchanged except water and night pixels).

### 17.4 Bench acceptance (release, M5 Pro, 1080p)

Run an A/B against a Phase 5a build in the same session, because paced numbers drift between days (5a §20.4).

| Metric | Target |
|---|---|
| `save.encode_us` | p99 ≤ 1,000 µs |
| `save.decode_us` | p99 ≤ 500 µs |
| `save.bytes_per_col` (surface-edited columns) | avg ≤ 16 KiB |
| `save.autosave_main_us` (200 dirty) | max ≤ 100 µs |
| `load.settle_ms.disk` | ≤ 1.5 × `load.settle_ms.gen` |
| `save.flush_ms` (200 columns) | ≤ 1 s (I/O thread; informational for the main thread) |
| fly `frame_cpu` p99, no `--world` | ≤ 5a A/B + 0.1 ms |
| fly `frame_cpu` p99, `--world` with 2 s autosave | ≤ 5a A/B + 0.2 ms |
| fly holes inside fog start | 0 |
| fly600 `lag_blocks.max` | no worse than the 5a A/B run + 3 blocks |
| `edit.total_main` p99, `edit.*` max | ≤ 5a A/B + 0.05 ms |
| `gpu_pass` spawn/horizon/down/cave | ≤ 1.03 × 5a (water shader only) |
| `gpu_pass` underwater, night_spawn | ≤ 1.10 × 5a |
| `mem.*` without `--world` | unchanged |

---

## 18. Risks and decisions under watch

- **F_FULLFSYNC latency** (tens of ms) is fine on the I/O thread. If autosave batches grow large, the next disk load waits up to one region write, and `fly*` would show it as lag at modified columns. The lever is `F_BARRIERFSYNC` for autosaves (libc `fcntl`; no crate in 5b) with F_FULLFSYNC kept for exit saves.
- **Memory of in-flight snapshots:** bounded by unacknowledged writes, and shared with the world through `Arc` until edited. If `saves_pending` stays high (slow disk), the main thread keeps working; nothing blocks.
- **Generator-version strictness** locks old worlds to old builds. That is intended, since seams are data corruption. A conversion tool is out of scope.
- **The night grade's look** is judged on screenshots. The tests bound it so tuning can't silently break the day.
- **`exiting()` on macOS ⌘Q:** verified by unit-testing `Session::close`. The windowed path is the human's to try (no agent windows). Report it as deferred.
- **Snapshot-limited water depth** (§11.3) can mis-report depth 4-6 as 7 near chunk-y bottoms. It is invisible at sea level and documented.

---

## 19. Implementation checklist (in order; tests with each step)

1. `Block::from_id` and `Block::COUNT`; `GENERATOR_VERSION` and its pinning test.
2. `save/codec.rs` with the palette/raw encoder, lz4 (add `lz4_flex =0.14.0`, `crc32fast 1.5.2`), and the decode error paths. Tests §17.1 codec.
3. `save/region.rs` parse/serialize. Tests.
4. `save/atomic.rs` (`write_atomic` + `FailPoint`, `rename_aside`, `copy_aside`, `recover_backup`) and the no-`remove_file` grep test. Tests.
5. `save/meta.rs` and `WorldDir::open` (lock, recover, seed and generator checks, index scan). Tests.
6. `save/io.rs` I/O thread (loop, cache, load-first, region batching, flush) and `qos::set_io_thread_qos`. Tests through a temp dir.
7. `save/store.rs` `ColumnStore` (memory mode first). Swap `Streamer::saved` for it; the existing persistence tests pass unchanged.
8. Streamer disk path: `Source`, `saved_epoch`, `unsaved`, `regenerated`, lookup and load in `schedule_one`, `poll_store`, ack handling, dirty unload, `snapshot_dirty`, `unload_all`, the settle wait, stats. All §17.1 store tests.
9. CLI `--world`/`--autosave`/`seed_given`. `Session::open`/`save`/`close`, autosave timer, `Sim::restore`.
10. Wiring: `app.rs` (`State::new`, `exiting`, title), `headless::screenshot`, `run_script` (end-of-script save), `bench` (empty-dir rule).
11. Scripts: `save`, `reload`, `expect source`, and the 4 `save_*` gate scripts. Run them, plus the two-run determinism check.
12. Bench `save.*`/`load.*` and fly with `--world`. Record numbers.
13. Night keys, `night_factor`, `misc.x`, the grade in `lit()`, `atmosphere::shade`/`night_grade`. Tests; noon and forest shots byte-identical; tune at 00:00.
14. Water tile colour, 32 periodic frames, `WATER_FRAME_BASE`, `camera.water.w`, `Environment::water_tick`, `vs_water` + `WATER_TEX`. Tests and shots.
15. Water depth in the mesher (w1 bits 18-29, `merge_key`), `fs_water` alpha and tint. Tests and shore shots.
16. Underwater: eye-light easing in `Session`, `underwater_fog`, exponential fog, Snell's window (`water.rgb`, `top` flag, `front_facing`). Shots.
17. `water_shore.vxs`, `water_night.vxs`; rerun all gate scripts and read every PNG.
18. Full bench A/B vs 5a (R12 and R24). Fill in §21.
19. Docs:
    - AGENTS.md: `--world`/`--autosave` in Commands; `src/save/` rows in Layout; conventions on what is stored, the I/O thread rule, never deleting world data, `GENERATOR_VERSION` bumps, quad w1 bits 18-29, `vs_water`, the night grade;
    - README: controls, saving and the exit behaviour;
    - notes.md: decisions, bench, session log;
    - Phase 2 §7 and Phase 5a §8.5 pointers to §11.3's bit table;
    - archive anything superseded.

---

## 20. Resolved differences from the research reports

- **Report 1** (persistence) is adopted almost entirely: lz4_flex, crc32fast, the whole-file atomic rewrite, the sparse table, recomputed light, one I/O thread, memory → disk → generate, and setting corrupt files aside. Changes:
  - the table is 32-byte entries plus a separate `table_crc` after it (was 24 B entries with `header_crc`), leaving a reserved word per entry;
  - **every** save, not only unload saves, keeps its snapshot in memory until acknowledged. This closes the autosave-then-unload-then-reload race the report's design left open;
  - the lock uses std `File::try_lock` (released on crash) instead of a PID file;
  - a payload CRC failure **copies** the region aside and drops only that entry, rather than renaming the whole region;
  - `.bak` is made by renaming before the final rename, not by `hard_link`, which would need deleting an old `.bak` first;
  - `--bench --world` requires an empty directory.
- **Report 2** (water): the frame strip, Option A (baked depth) and the Snell's window are adopted. Changes:
  - depth is stored **per corner, 3 bits** in w1 18-29 (the report suggested 4 bits), leaving w2's water-only AO bits and 24-31 for flow heights, so the two features don't compete for bits;
  - the frame index comes from the sim tick, not `env.time` (day ticks), so water keeps moving while the day clock is paused;
  - no foam band (pixel art);
  - the animation selects layers in a separate `vs_water` instead of branching in `vs_main`;
  - `misc.x` carries the night factor, and the animated layer goes in the new `water.w`.
- **Report 3** (flow, night): flow is deferred as recommended, with its rules recorded. The scotopic grade is adopted with two changes:
  - a contrast exponent on the scotopic albedo (`NIGHT_CONTRAST`), because the plain grade only moved sand/snow luminance from 0.67 to about 0.62 by hand calculation, which is not enough to stop sand reading as white;
  - the night intensity is lowered to 0.18 to keep grey-surface luminance when moonlight is made neutral.

---

## 21. Implementation notes and deviations

Implemented 2026-10-14. Release builds, Apple M5 Pro, Metal, 1920×1080, 16 workers, seed 0x5EED0003, R 12. Logs in the session scratchpad `phase5b/bench/`: `impl_bench_5a_r12.txt` (the Phase 5a binary, same session), `impl_bench_5b_r12.txt` (no `--world`), `impl_bench_5b_world_r12.txt` (`--world` on an empty scratch dir).

### 21.1 Measured (§16, §17.4)

| Metric | Target | Measured |
|---|---|---|
| `save.encode_us` p99 | ≤ 1,000 µs | 96 µs (avg 54) |
| `save.decode_us` p99 | ≤ 500 µs | 143 µs (avg 82) |
| `save.bytes_per_col` avg (surface-edited) | ≤ 16 KiB | 2,661 B (max 7,228; raw payload 47,460 B) |
| `save.bytes_per_col_rawids` | compare | 3,691 B: raw ids + lz4 are 39% *bigger*, so the palette encoding stays |
| `save.autosave_main_us` (200 dirty) | max ≤ 100 µs | avg 34, max 43 µs |
| `save.flush_ms` (200 columns) | ≤ 1 s | 26.4 ms avg (5 rounds) |
| `save.region_write_ms` | info | 7.2 avg / 7.9 max (incl. F_FULLFSYNC), 287 KB avg file |
| `save.index_ms` | info | 0.11 ms for 441 stored columns |
| `load.settle_ms.disk` vs `.gen` | ≤ 1.5× | 55.3 vs 51.2 ms (1.08×); 441 columns from disk, 0 fallbacks |
| `load.per_column_us` | info | 109 avg / 302 p99 (I/O thread read + decode) |
| `load.light_sum` disk / gen | info | 157 / 161 ms worker time: light isn't the disk path's cost |
| fly `frame_cpu` p99, no `--world` (5a → 5b) | ≤ +0.1 ms | 50: 1.42 → 1.55; 200: 1.67 → 1.72; 600: 2.59 → 1.66 (paced-run noise of ±0.5 ms is usual, 5a §20.4) |
| fly holes inside fog start, no `--world` | 0 | 0 / 0 / 0 |
| fly600 `lag_blocks.max` | ≤ 5a + 3 | 26.5 → 25.7 |
| `edit.total_main` p99 | ≤ 5a + 0.05 ms | 0.502 → 0.472 ms |
| `gpu_pass` spawn/horizon/down/cave/forest | ≤ 1.03× | 1.03 / 0.96 / 1.03 / 1.03 / 1.00 |
| `gpu_pass` night_spawn, underwater | ≤ 1.10× 5a | 0.36 and 0.30 ms (new cameras; night_spawn vs day spawn 0.24 also carries the starry sky's cost, which 5a had too) |
| `mem.*` without `--world` | unchanged | fly `mem.total_bytes` identical to 5a |

With `--world` the fly-throughs also place a block every 10 frames and autosave every 2 s: `autosave_main` max 36-70 µs, 39-120 column writes per run, `frame_cpu` p99 2.6-3.7 ms (the edits' synchronous remeshes, as in `edit.*`). fly200 reported one frame with `lag_blocks` 335 / a "hole" inside the fog start: an edit's light-only fan-out marks neighbouring chunks `Needed` for a frame while their old meshes stay on screen, which `nearest_hole` counts; no-edit runs show none. Not a visible hole.

### 21.2 Final constants

- Water tile base sRGB **[56, 104, 172]** (as designed). Streak lattice **(4 px, 2 px, 16 frames)** instead of (8, 2, 16): the wider cells drew one regular stripe per block.
- Shore alpha **mix(0.50, 0.88, k)** (was 0.42 at the shore: shallow water read as a film over the sand) and shallow tint **(1.02, 1.10, 1.04)** (was (1.10, 1.16, 1.00): too grey).
- Night key sky light **(0.85, 0.86, 1.0) × 0.19** (design 0.80 × 0.18: 0.18 left grey surfaces 11.6% darker than 5a, outside ±5%; red 0.85 keeps sand beige). `MOON_TINT` **(0.97, 0.99, 1.10)**, `NIGHT_K` 0.6, `NIGHT_CONTRAST` 0.3. Bounds checked by `atmosphere::tests::night_grade_bounds`: midnight sand luma 0.54 × snow (5a 0.62), sand r/b 1.09 vs snow 0.81, grey −0.3% vs 5a, deep water saturation 0.67 (5a 0.99). On screen: moonlit sand is a warm grey, snow a cool grey, water blue-grey, grass dark and desaturated.
- Snell's window: the mirrored part outside the window keeps half the ripple pattern (`tir × mix(1, ripple, 0.5)`); a flat colour read as a featureless ceiling.

### 21.3 Deviations

- **`vs_main` keeps its own inline body.** Routing it through the shared `vertex()` helper (§11.3) changed 71 desert / 3 mountain pixels by 1-2 levels on Metal (instruction scheduling), breaking the byte-identical noon gate. `vs_water` calls `vertex()`; `mesh::tests::vertex_bodies_match` keeps the two bodies textually equal. Likewise `apply_fog` uses `select` for the fog mode (an `if` changed 3 pixels).
- Shore corner depth rounds halves **down** (`(sum + 1) / 4`), so a 1-deep shore reaches 0 exactly at the sand (§17.1's expectation).
- Hotbar names in `world.meta` are the `Debug` names (`Grass,Dirt,…`), like `--script`; `day.minutes` is clamped into 1..=1440 on read.
- `Session::save` / `close` call `Streamer::poll_io` after the flush so acknowledgements are taken at once (otherwise `saves_pending` reported phantom failures at exit).
- `--world` is refused with `--scene big|phase1` screenshots and with `--bench --scene phase1` (static scenes don't stream).
- Bench: `load.settle_ms.gen` is the plain generated settle at the same pose (the edits' remesh cost isn't part of either path's settle); the underwater bench camera is an ocean column inside the static region found near spawn, 2 blocks under the sea surface looking 20° up.
- Script determinism: `reload` and a second run start with 2 standing ticks, so a resumed world's water frame is 2 ticks later; `save_persist_*` shots look down at the platform (no water) so A and B match byte for byte.
- Tests write temp worlds under `std::env::temp_dir()/voxen-test-*` and leave them for the OS to clean (nothing in `save/` deletes files).

### 21.4 Gates run

- `cargo test`: 300 tests; clippy `-D warnings` and fmt clean.
- Noon screenshots vs the 5a binary: cave, mountain, snowy, desert, far_pos **byte-identical**; forest, spawn, coast, far_neg differ only in water pixels (diff masks checked).
- All 20 earlier gate scripts pass; new `save_reload` + `save_reload_check`, `save_unload`, `save_persist_a` + `_b` (identical shots across processes, and identical across two runs from copies of the same world), `water_shore` (tick 0 vs 2: only water pixels differ; tick 0 vs 64: identical), `water_night`. `--screenshot --world` twice: identical.
- Windowed checks (⌘Q / window-close save, autosave in play) are the human's to run; `Session::close` is exercised by every `--world` script.

### 21.5 Misses and levers

- Paced `frame_cpu` p99 at fly50 +0.13 ms over 5a in this run (fly600 0.9 ms better): within run-to-run noise; rerun A/B on an idle machine if it persists.
- `edit.corner_glow` max 5.7 ms (5a run: 4.6, 5a review: 3.3-4): unchanged code path (8 synchronous cavern remeshes, 5a §20.4 lever: parallel sync remesh).
- Water flow stays deferred to Phase 5c (§13).

### 21.6 Review round 1 (2026-10-14)

Persistence:
- **Unreadable region files are never overwritten** (§6.2): sticky per session, saves fail and stay in memory, loads regenerate without dropping the index entry. `ColumnStore::load_done` drops a column from `on_disk` only for `Corrupt`. Test: `stream::tests::unreadable_region_is_never_overwritten` (chmod 000; original bytes and no `.bak` after two saves; edits load once readable).
- **A write failing between the memory lookup and the insert** no longer loses the edit: `ColumnStore::restored` reports whether the entry was `Unsaved`, and the column is flagged `unsaved` at insert time. Test: `save_failing_between_lookup_and_insert_keeps_the_edit`.
- **Failed writes are errors** at `close` (after one retry) and at script `save` (§9.1). `Streamer::unsaved_count` counts both kinds.
- **Backups are used:** a damaged `world.meta` or region header falls back to its valid `.bak`; a bad `.bak` is set aside (§6.2).
- **Coalesced region writes and one drive flush per pass** (§6.1, §8).
- **Index scan reads headers and tables only** (§5.4).
- Scripts no longer save their forced `day.paused` (§9.1).
- `Sim` owns `PlayerState`; `save::meta::PlayerMeta` is an alias (the save format serializes the sim's type).
- `generator_version_is_pinned` hashes the 6 fixed columns plus every named pose's column and a neighbour for 3 seeds. A `GENERATOR_VERSION` bump still makes old worlds unopenable (`GeneratorMismatch`); the upgrade path (a per-entry or per-region generator version, keeping the old generator for touched areas) is a decision for the first bump, recorded in §18.

Water and night:
- **Underwater fog** uses `atmosphere::water_scatter_level(s) = 15·(s/15)^0.25` instead of the eye cell's raw sky level (sky light drops a level per block of water, which made the fog near-black 3 blocks under a noon surface). Noon fog luminance: 87% of the surface colour at sky 13, 64% at 9, 36% at 4, the ambient floor at 0. Outside Snell's window the surface mirrors the fog colour at full strength (was × 0.85), so it still reads as a ceiling.
- **Ripple crests:** two square lattices (4×4 px, offset in space and time), threshold 0.84, +0.11 brightness over `0.92 + 0.10·v` (was one 4×2 lattice > 0.80 at 1.22 against 0.90 + 0.14·v): several small, low-contrast crests per tile instead of one bright elongated blob, which tiled into a dotted grid at mid distance and read as rain seen along its length.
- **Sky reflection:** `fs_water` mixes the reflected `sky_base` into top faces seen from above by Schlick's Fresnel (F0 0.02), scaled by `smoothstep(8, 15, sky light)` so roofed water doesn't mirror the sky; alpha rises with it. The sea now takes the sunset colours and meets the sky without a seam.
- **Block light in water** adds `warm(bright(blk))^2.2 × WATER_GLOW (0.45)` instead of only multiplying the blue albedo, so a submerged glowstone gives a warm-grey pool.
- **Night hue:** the graded colour keeps `NIGHT_HUE = 0.3` of the albedo's own hue (`lum × mix(MOON_TINT, albedo / luma(albedo), 0.3)`): moonlit sand is a warm grey (sRGB r/b ≥ 1.08, tested) instead of neutral concrete. Deep-water night saturation bound relaxed 0.75 → 0.80.
- `--screenshot` applies the underwater overlay (fog lit by the eye cell's light) when the camera is in water, like `--script` shots.
- Bench: `ocean_down` (and `night_ocean_down`) cameras put open water in view; with `--world`, `fly200_world_noedit` (I/O only), `fly200_edit_noworld` (edits only) and `fly200_back` (back along fly200's saved path, columns streamed from disk, with `io_load.per_column`) separate the costs the with-world runs mixed.

Deferred, with reasons:
- Decoding loads on the worker pool: one serial I/O thread decodes ~9,000 columns/s at the measured 109 µs average, far above streaming demand; with coalescing, loads no longer queue behind per-column region rewrites. Revisit if `fly200_back.lag_blocks` or `io_load.per_column` p99 grows.
- Rare 2.5-11 ms main-thread spikes when streaming from disk: not reproduced in isolation; needs a per-frame trace (candidates: allocator/page-fault interaction with the I/O thread's buffers).
- Moving `night_grade`'s light-only terms to the vertex stage: measure `night_ocean_down` first.
