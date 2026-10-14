use crate::texture::Tex;

/// A block type. Stored as one byte per voxel, so keep this `u8`-sized.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(u8)]
pub enum Block {
    #[default]
    Air,
    Grass,
    Dirt,
    Stone,
    Sand,
}

/// The six faces of a block, named by the axis direction they point toward.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Face {
    PosX,
    NegX,
    PosY,
    NegY,
    PosZ,
    NegZ,
}

impl Face {
    pub const ALL: [Face; 6] = [
        Face::PosX,
        Face::NegX,
        Face::PosY,
        Face::NegY,
        Face::PosZ,
        Face::NegZ,
    ];

    /// Offset to the neighboring block this face touches.
    pub const fn normal(self) -> [i32; 3] {
        match self {
            Face::PosX => [1, 0, 0],
            Face::NegX => [-1, 0, 0],
            Face::PosY => [0, 1, 0],
            Face::NegY => [0, -1, 0],
            Face::PosZ => [0, 0, 1],
            Face::NegZ => [0, 0, -1],
        }
    }

    /// Fixed per-face brightness, Minecraft-style. Gives blocks readable shape
    /// before we have real lighting.
    pub const fn shade(self) -> f32 {
        match self {
            Face::PosY => 1.0,
            Face::NegY => 0.5,
            Face::PosZ | Face::NegZ => 0.8,
            Face::PosX | Face::NegX => 0.6,
        }
    }

    /// Corners of this face on a unit cube, ordered bottom-left, bottom-right,
    /// top-right, top-left as seen from outside the cube (counter-clockwise).
    pub const fn corners(self) -> [[f32; 3]; 4] {
        match self {
            Face::PosX => [[1., 0., 1.], [1., 0., 0.], [1., 1., 0.], [1., 1., 1.]],
            Face::NegX => [[0., 0., 0.], [0., 0., 1.], [0., 1., 1.], [0., 1., 0.]],
            Face::PosY => [[0., 1., 1.], [1., 1., 1.], [1., 1., 0.], [0., 1., 0.]],
            Face::NegY => [[0., 0., 0.], [1., 0., 0.], [1., 0., 1.], [0., 0., 1.]],
            Face::PosZ => [[0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]],
            Face::NegZ => [[1., 0., 0.], [0., 0., 0.], [0., 1., 0.], [1., 1., 0.]],
        }
    }
}

impl Block {
    pub fn is_opaque(self) -> bool {
        self != Block::Air
    }

    /// Texture layer to use for the given face. `None` for invisible blocks.
    pub fn texture(self, face: Face) -> Option<Tex> {
        Some(match self {
            Block::Air => return None,
            Block::Grass => match face {
                Face::PosY => Tex::GrassTop,
                Face::NegY => Tex::Dirt,
                _ => Tex::GrassSide,
            },
            Block::Dirt => Tex::Dirt,
            Block::Stone => Tex::Stone,
            Block::Sand => Tex::Sand,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every face's corners must wind counter-clockwise when viewed from
    /// outside, i.e. (b - a) x (c - a) points along the face normal.
    #[test]
    fn face_winding_matches_normal() {
        for face in Face::ALL {
            let [a, b, c, _] = face.corners().map(glam::Vec3::from);
            let n = (b - a).cross(c - a).normalize();
            let expected = glam::IVec3::from(face.normal()).as_vec3();
            assert!(n.abs_diff_eq(expected, 1e-6), "{face:?}: {n} vs {expected}");
        }
    }
}
