use crate::block::Block;

/// A small fixed-size block grid. Placeholder until chunks arrive in Phase 2.
pub struct World {
    size: [usize; 3],
    blocks: Vec<Block>,
}

impl World {
    pub fn new(size: [usize; 3]) -> Self {
        Self {
            size,
            blocks: vec![Block::Air; size[0] * size[1] * size[2]],
        }
    }

    pub fn size(&self) -> [usize; 3] {
        self.size
    }

    fn index(&self, x: i32, y: i32, z: i32) -> Option<usize> {
        let [sx, sy, sz] = self.size;
        let in_bounds = |v: i32, s: usize| v >= 0 && (v as usize) < s;
        (in_bounds(x, sx) && in_bounds(y, sy) && in_bounds(z, sz))
            .then(|| (y as usize * sz + z as usize) * sx + x as usize)
    }

    /// Returns `Air` outside the world bounds.
    pub fn get(&self, x: i32, y: i32, z: i32) -> Block {
        self.index(x, y, z).map_or(Block::Air, |i| self.blocks[i])
    }

    pub fn set(&mut self, x: i32, y: i32, z: i32, block: Block) {
        if let Some(i) = self.index(x, y, z) {
            self.blocks[i] = block;
        }
    }

    /// Rolling hills with a sandy pond, so Phase 1 has something to look at.
    pub fn test_scene() -> Self {
        let mut world = World::new([48, 24, 48]);
        let [sx, _, sz] = world.size;
        for x in 0..sx as i32 {
            for z in 0..sz as i32 {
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
                    world.set(x, y, z, block);
                }
            }
        }
        world
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn out_of_bounds_is_air() {
        let mut w = World::new([2, 2, 2]);
        w.set(5, 0, 0, Block::Stone); // ignored
        assert_eq!(w.get(-1, 0, 0), Block::Air);
        assert_eq!(w.get(5, 0, 0), Block::Air);
        w.set(1, 1, 1, Block::Stone);
        assert_eq!(w.get(1, 1, 1), Block::Stone);
        assert_eq!(w.get(0, 1, 1), Block::Air);
    }
}
