use crate::texture::Tex;

/// A block type. Stored as one byte per voxel, so keep this `u8`-sized.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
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
///
/// The discriminant order is load-bearing: it's the 3-bit face id packed into
/// GPU quads and the index of the shader's corner/shade tables.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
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

    pub const fn index(self) -> usize {
        self as usize
    }

    /// Inverse of [`Face::index`]. Panics on values above 5.
    pub const fn from_index(i: usize) -> Face {
        Face::ALL[i]
    }

    /// The face pointing the other way. Faces come in (+, -) pairs, so this
    /// flips the low bit of the index.
    pub const fn opposite(self) -> Face {
        Face::from_index(self.index() ^ 1)
    }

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
    /// before we have real lighting. The GPU uses a copy (`SHADE` in
    /// shader.wgsl); a test keeps the two in sync.
    #[allow(dead_code, reason = "CPU reference for the shader's SHADE table")]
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
    /// Mirrored by `CORNERS` in shader.wgsl; a test keeps the two in sync.
    #[allow(dead_code, reason = "CPU reference for the shader's CORNERS table")]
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

    #[test]
    fn opposite_negates_the_normal() {
        for f in Face::ALL {
            assert_eq!(f.opposite().normal(), f.normal().map(|v| -v), "{f:?}");
            assert_eq!(f.opposite().opposite(), f);
        }
    }

    #[test]
    fn face_index_roundtrips() {
        for (i, face) in Face::ALL.into_iter().enumerate() {
            assert_eq!(face.index(), i);
            assert_eq!(Face::from_index(i), face);
        }
    }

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
