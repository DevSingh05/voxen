//! Deterministic terrain generation for the test worlds.
//!
//! `generate_chunk` is a pure function of the chunk position (and the fixed
//! seed), so Phase 3 can call it from worker threads in any order.

use glam::{IVec3, UVec3, Vec3};

use crate::block::Block;
use crate::camera::CamPose;
use crate::chunk::{CHUNK_SIZE, Chunk, ChunkPos, dense_filled, local_index};
use crate::noise::{fbm2, value2};
use crate::parallel::par_map;
use crate::world::World;

pub const SEED: u32 = 0x5EED_0002;
/// No water yet; columns whose surface is at or below `SEA_LEVEL + 2` are sand.
pub const SEA_LEVEL: i32 = 52;
const MIN_HEIGHT: i32 = 4;
const MAX_HEIGHT: i32 = 120;

/// Horizontal chunk range of the big test world (x and z), and its height in
/// chunks. 16×4×16 chunks = 512×128×512 blocks centred on the origin.
pub const BIG_WORLD_CHUNKS_XZ: std::ops::Range<i32> = -8..8;
pub const BIG_WORLD_CHUNKS_Y: std::ops::Range<i32> = 0..4;

/// Terrain surface height (the y of the topmost solid block) of a column.
pub fn surface_height(x: i32, z: i32) -> i32 {
    let (fx, fz) = (x as f32, z as f32);
    let continent = fbm2(fx / 320.0, fz / 320.0, 4, SEED); // broad shape
    let hills = fbm2(fx / 96.0, fz / 96.0, 4, SEED ^ 1); // rolling hills
    let detail = value2(fx / 24.0, fz / 24.0, SEED ^ 2); // small bumps
    let amp = 0.5 + 0.5 * continent.clamp(-1.0, 1.0); // hills stronger inland
    ((60.0 + 48.0 * continent + 34.0 * hills * amp + 3.0 * detail).round() as i32)
        .clamp(MIN_HEIGHT, MAX_HEIGHT)
}

/// The block at height `y` in a column whose surface is at `h`: grass over
/// 3 dirt over stone inland, 4 layers of sand on beaches.
pub fn column_block(y: i32, h: i32) -> Block {
    if y > h {
        Block::Air
    } else if y > h - 4 {
        if h <= SEA_LEVEL + 2 {
            Block::Sand
        } else if y == h {
            Block::Grass
        } else {
            Block::Dirt
        }
    } else {
        Block::Stone
    }
}

/// Generates one chunk of the big test world.
pub fn generate_chunk(pos: ChunkPos) -> Chunk {
    let origin = pos.origin();
    let n = CHUNK_SIZE as usize;
    let mut heights = [[0i32; CHUNK_SIZE as usize]; CHUNK_SIZE as usize];
    let (mut lo, mut hi) = (i32::MAX, i32::MIN);
    for (z, row) in heights.iter_mut().enumerate() {
        for (x, h) in row.iter_mut().enumerate() {
            *h = surface_height(origin.x + x as i32, origin.z + z as i32);
            lo = lo.min(*h);
            hi = hi.max(*h);
        }
    }
    // Whole chunk above every column, or below every column's soil layer.
    if origin.y > hi {
        return Chunk::uniform(Block::Air);
    }
    if origin.y + CHUNK_SIZE - 1 <= lo - 4 {
        return Chunk::uniform(Block::Stone);
    }

    let mut blocks = dense_filled(Block::Air);
    for y in 0..n {
        let wy = origin.y + y as i32;
        for z in 0..n {
            for x in 0..n {
                blocks[local_index(UVec3::new(x as u32, y as u32, z as u32))] =
                    column_block(wy, heights[z][x]);
            }
        }
    }
    Chunk::from_dense(blocks)
}

/// The 512×128×512 benchmark world, generated in parallel.
pub fn big_world() -> World {
    let mut positions = Vec::new();
    for y in BIG_WORLD_CHUNKS_Y {
        for z in BIG_WORLD_CHUNKS_XZ {
            for x in BIG_WORLD_CHUNKS_XZ {
                positions.push(ChunkPos::new(x, y, z));
            }
        }
    }
    let chunks = par_map(&positions, |&p| generate_chunk(p));
    let mut world = World::new();
    for (pos, chunk) in positions.into_iter().zip(chunks) {
        world.insert_chunk(pos, chunk);
    }
    world
}

/// The exact Phase 1 48×24×48 test scene (rolling hills with a sandy pond),
/// written into chunks. Used to check rendering didn't change.
pub fn phase1_scene() -> World {
    let mut world = World::new();
    for x in 0..48 {
        for z in 0..48 {
            let (fx, fz) = (x as f32, z as f32);
            let h = 8.0
                + 3.0 * (fx * 0.15).sin()
                + 2.5 * (fz * 0.11).cos()
                + 1.5 * ((fx + fz) * 0.23).sin();
            let h = h as i32;
            for y in 0..=h {
                let block = if y == h {
                    if h <= 6 { Block::Sand } else { Block::Grass }
                } else if y > h - 3 {
                    if h <= 6 { Block::Sand } else { Block::Dirt }
                } else {
                    Block::Stone
                };
                world.set_block_or_load(IVec3::new(x, y, z), block);
            }
        }
    }
    world
}

/// Camera pose for the Phase 1 scene (unchanged from Phase 1).
pub fn phase1_pose() -> CamPose {
    CamPose {
        pos: Vec3::new(-6.0, 20.0, -6.0),
        yaw_deg: 45.0,
        pitch_deg: -25.0,
    }
}

/// Spawn camera for the big world: above the beach near the (-x, -z) corner,
/// looking diagonally across the world toward the central hills.
pub fn spawn_pose() -> CamPose {
    CamPose {
        pos: Vec3::new(-232.0, (surface_height(-232, -232) + 26) as f32, -232.0),
        yaw_deg: 45.0,
        pitch_deg: -18.0,
    }
}

/// Fixed views used by `--bench` and the screenshot checks. A function, not a
/// const, because the poses depend on the terrain height.
pub fn bench_cameras() -> [(&'static str, CamPose); 4] {
    let h = |x, z| surface_height(x, z) as f32;
    [
        ("spawn", spawn_pose()),
        (
            "horizon",
            CamPose {
                pos: Vec3::new(-250.0, h(-250, 0) + 6.0, 0.0),
                yaw_deg: 0.0,
                pitch_deg: -5.0,
            },
        ),
        (
            "down",
            CamPose {
                pos: Vec3::new(0.0, 220.0, 0.0),
                yaw_deg: 0.0,
                pitch_deg: -89.0,
            },
        ),
        // Inside solid stone (the surface here is ~95). With no caves, nothing
        // near is visible and the frame is mostly sky with distant slivers:
        // it measures the per-frame floor cost (culling, draw setup) when
        // hidden-face culling removes everything close. Not a cave view;
        // replace it with one once caves exist.
        (
            "buried",
            CamPose {
                pos: Vec3::new(0.0, 20.0, 0.0),
                yaw_deg: 30.0,
                pitch_deg: 0.0,
            },
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heights_are_bounded_and_deterministic() {
        let (mut lo, mut hi) = (i32::MAX, i32::MIN);
        for x in (-300..300).step_by(7) {
            for z in (-300..300).step_by(11) {
                let h = surface_height(x, z);
                assert_eq!(h, surface_height(x, z));
                assert!((MIN_HEIGHT..=MAX_HEIGHT).contains(&h), "{h} at {x},{z}");
                lo = lo.min(h);
                hi = hi.max(h);
            }
        }
        // Not flat: there's real relief in the sampled area.
        assert!(hi - lo > 20, "relief {lo}..{hi}");
    }

    #[test]
    fn columns_have_no_holes() {
        for h in [MIN_HEIGHT, SEA_LEVEL, SEA_LEVEL + 3, 90, MAX_HEIGHT] {
            for y in 0..=h {
                assert_ne!(column_block(y, h), Block::Air, "y {y} h {h}");
            }
            assert_eq!(column_block(h + 1, h), Block::Air);
        }
        assert_eq!(column_block(60, 60), Block::Grass);
        assert_eq!(column_block(50, 50), Block::Sand);
    }

    #[test]
    fn generated_chunk_matches_column_formula() {
        let pos = ChunkPos::new(-3, 1, 2);
        let chunk = generate_chunk(pos);
        for (x, z) in [(0u32, 0u32), (31, 5), (17, 31)] {
            let w = pos.origin() + IVec3::new(x as i32, 0, z as i32);
            let h = surface_height(w.x, w.z);
            for y in 0..32u32 {
                let expected = column_block(pos.origin().y + y as i32, h);
                assert_eq!(chunk.get(UVec3::new(x, y, z)), expected);
            }
        }
        assert_eq!(
            generate_chunk(ChunkPos::new(0, 5, 0)).uniform_block(),
            Some(Block::Air)
        );
    }

    #[test]
    fn phase1_scene_matches_old_formula() {
        let w = phase1_scene();
        // Spot checks against the Phase 1 height formula.
        assert_eq!(w.get_block(IVec3::new(0, 0, 0)), Block::Stone);
        assert_eq!(w.get_block(IVec3::new(0, 30, 0)), Block::Air);
        assert_eq!(w.get_block(IVec3::new(48, 0, 0)), Block::Air);
        assert_eq!(w.len(), 4);
    }
}
