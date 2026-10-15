use crate::texture::Tex;

/// A block type. Stored as one byte per voxel, so keep this `u8`-sized.
/// Ids are append-only (saves in Phase 5 will store them).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
#[repr(u8)]
pub enum Block {
    #[default]
    Air,
    Grass,
    Dirt,
    Stone,
    Sand,
    Water,
    Log,
    /// Cutout: drawn alpha-tested with see-through holes ("fancy leaves")
    /// or, with the fast-leaves setting, culled like an opaque block. Not
    /// opaque either way: it lets light through at a cost of 1 per block.
    Leaves,
    Snow,
    SnowyGrass,
    Gravel,
    Clay,
    /// Emits block light 15 (Phase 5a).
    Glowstone,
    /// Emits block light 14 (Phase 5a).
    Lamp,
}

/// Which pass draws a block, and how it culls its neighbours.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RenderLayer {
    /// Never drawn (air).
    Invisible,
    /// Drawn in the opaque pass; hides faces behind it.
    Opaque,
    /// Alpha-tested (leaves): drawn after the opaque pass with `discard`.
    /// Doesn't hide its neighbours' faces in the fancy-leaves mode.
    Cutout,
    /// Drawn in the alpha-blended pass after the opaque one (water).
    Translucent,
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
    /// Every block, in id order (ids are append-only).
    pub const ALL: [Block; 14] = [
        Block::Air,
        Block::Grass,
        Block::Dirt,
        Block::Stone,
        Block::Sand,
        Block::Water,
        Block::Log,
        Block::Leaves,
        Block::Snow,
        Block::SnowyGrass,
        Block::Gravel,
        Block::Clay,
        Block::Glowstone,
        Block::Lamp,
    ];

    /// Number of block ids in use (ids are `0..COUNT`).
    pub const COUNT: usize = Block::ALL.len();

    /// The block with id `id`, or `None` for an id no block has: saved
    /// payloads go through this (never a transmute), so an unknown id is
    /// detected as corruption.
    pub const fn from_id(id: u8) -> Option<Block> {
        if (id as usize) < Block::COUNT {
            Some(Block::ALL[id as usize])
        } else {
            None
        }
    }

    /// Collides with the player (everything but air and water). Kept apart
    /// from [`Block::is_opaque`]: cutout leaves (Phase 5/6) stay solid.
    pub const fn is_solid(self) -> bool {
        !matches!(self, Block::Air | Block::Water)
    }

    /// The crosshair raycast stops on it (air and water are looked through).
    pub const fn is_targetable(self) -> bool {
        self.is_solid()
    }

    /// A placed block may replace it.
    pub const fn is_replaceable(self) -> bool {
        matches!(self, Block::Air | Block::Water)
    }

    /// Display name for the F3 overlay and the held-item label.
    pub const fn name(self) -> &'static str {
        match self {
            Block::Air => "Air",
            Block::Grass => "Grass",
            Block::Dirt => "Dirt",
            Block::Stone => "Stone",
            Block::Sand => "Sand",
            Block::Water => "Water",
            Block::Log => "Log",
            Block::Leaves => "Leaves",
            Block::Snow => "Snow",
            Block::SnowyGrass => "Snowy Grass",
            Block::Gravel => "Gravel",
            Block::Clay => "Clay",
            Block::Glowstone => "Glowstone",
            Block::Lamp => "Lamp",
        }
    }

    /// Parses the `Debug` name (`"SnowyGrass"`), as used by `--script`.
    pub fn from_debug_name(s: &str) -> Option<Block> {
        Block::ALL.into_iter().find(|b| format!("{b:?}") == s)
    }

    pub const fn layer(self) -> RenderLayer {
        match self {
            Block::Air => RenderLayer::Invisible,
            Block::Water => RenderLayer::Translucent,
            Block::Leaves => RenderLayer::Cutout,
            _ => RenderLayer::Opaque,
        }
    }

    /// Hides the faces of neighbours behind it. Water doesn't (the seabed
    /// shows through it), and neither do leaves (fast leaves hide each
    /// other through the mesher's face rule, not through this).
    pub const fn is_opaque(self) -> bool {
        matches!(self.layer(), RenderLayer::Opaque)
    }

    /// Light opacity, Minecraft Java rules: entering this block costs
    /// `max(1, light_opacity)` levels, and 15 blocks light entirely. Leaves
    /// and water cost 1, so they stop the free 15-down sky light and
    /// darken with depth. See `docs/design/phase5a-lighting.md` §3.
    pub const fn light_opacity(self) -> u8 {
        match self {
            Block::Air => 0,
            Block::Water | Block::Leaves => 1,
            _ => 15,
        }
    }

    /// Block-light level this block emits; its own cell holds it.
    pub const fn emission(self) -> u8 {
        match self {
            Block::Glowstone => 15,
            Block::Lamp => 14,
            _ => 0,
        }
    }

    /// A full solid cube for vertex AO (vanilla's rule): leaves occlude,
    /// water doesn't.
    pub const fn occludes_ao(self) -> bool {
        self.is_solid()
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
            Block::Water => Tex::Water,
            Block::Log => match face {
                Face::PosY | Face::NegY => Tex::LogTop,
                _ => Tex::LogSide,
            },
            Block::Leaves => Tex::Leaves,
            Block::Snow => Tex::Snow,
            Block::SnowyGrass => match face {
                Face::PosY => Tex::Snow,
                Face::NegY => Tex::Dirt,
                _ => Tex::SnowyGrassSide,
            },
            Block::Gravel => Tex::Gravel,
            Block::Clay => Tex::Clay,
            Block::Glowstone => Tex::Glowstone,
            Block::Lamp => Tex::Lamp,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_and_opacity() {
        assert_eq!(Block::Air.layer(), RenderLayer::Invisible);
        assert_eq!(Block::Water.layer(), RenderLayer::Translucent);
        assert_eq!(Block::Leaves.layer(), RenderLayer::Cutout);
        assert!(!Block::Water.is_opaque() && !Block::Air.is_opaque());
        assert!(!Block::Leaves.is_opaque(), "cutout leaves");
        for b in [
            Block::Stone,
            Block::Log,
            Block::Snow,
            Block::Clay,
            Block::Glowstone,
            Block::Lamp,
        ] {
            assert!(b.is_opaque(), "{b:?}");
        }
        // Ids are append-only: the Phase 2 ids must not move.
        assert_eq!(Block::Sand as u8, 4);
        assert_eq!(Block::Water as u8, 5);
        assert_eq!(Block::Clay as u8, 11);
        assert_eq!(Block::Glowstone as u8, 12);
        assert_eq!(Block::Lamp as u8, 13);
    }

    /// Light rules pinned by the Phase 5a design (§3).
    #[test]
    fn light_properties() {
        assert_eq!(Block::Air.light_opacity(), 0);
        assert_eq!(Block::Water.light_opacity(), 1);
        assert_eq!(Block::Leaves.light_opacity(), 1);
        assert_eq!(Block::Glowstone.emission(), 15);
        assert_eq!(Block::Lamp.emission(), 14);
        for b in Block::ALL {
            // Opaque blocks block light; nothing else does.
            assert_eq!(b.light_opacity() == 15, b.is_opaque(), "{b:?}");
            assert_eq!(b.occludes_ao(), b.is_solid(), "{b:?}");
            if !matches!(b, Block::Glowstone | Block::Lamp) {
                assert_eq!(b.emission(), 0, "{b:?}");
            }
        }
        assert!(Block::Leaves.occludes_ao() && !Block::Water.occludes_ao());
    }

    #[test]
    fn gameplay_predicates() {
        for (i, b) in Block::ALL.into_iter().enumerate() {
            assert_eq!(b as usize, i, "ALL is in id order");
            assert_eq!(Block::from_debug_name(&format!("{b:?}")), Some(b));
            assert!(!b.name().is_empty() && b.name().is_ascii());
            // Exactly the replaceable blocks are non-solid.
            assert_eq!(b.is_solid(), !b.is_replaceable(), "{b:?}");
            assert_eq!(b.is_targetable(), b.is_solid(), "{b:?}");
        }
        assert!(!Block::Air.is_solid() && !Block::Water.is_solid());
        assert!(Block::Leaves.is_solid(), "leaves collide");
        assert_eq!(Block::SnowyGrass.name(), "Snowy Grass");
        assert_eq!(Block::from_debug_name("stone"), None, "case-sensitive");
        for id in 0..=255u8 {
            match Block::from_id(id) {
                Some(b) => assert_eq!(b as u8, id),
                None => assert!(id as usize >= Block::COUNT),
            }
        }
        assert_eq!(Block::COUNT, 14);
    }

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
