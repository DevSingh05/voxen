use crate::block::Face;
use crate::world::World;

/// One vertex of a block face. 28 bytes; Phase 2 will pack this much tighter.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub uv: [f32; 2],
    pub layer: u32,
    pub shade: f32,
}

impl Vertex {
    const ATTRIBS: [wgpu::VertexAttribute; 4] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x2, 2 => Uint32, 3 => Float32];

    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBS,
        }
    }
}

#[derive(Default)]
pub struct MeshData {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

/// UVs matching `Face::corners` order: BL, BR, TR, TL (texture v points down).
const FACE_UVS: [[f32; 2]; 4] = [[0., 1.], [1., 1.], [1., 0.], [0., 0.]];

/// Builds a mesh containing only faces that touch a non-opaque neighbor.
/// Hidden faces between solid blocks are skipped, which removes most geometry.
pub fn build_world_mesh(world: &World) -> MeshData {
    let mut mesh = MeshData::default();
    let [sx, sy, sz] = world.size().map(|s| s as i32);
    for y in 0..sy {
        for z in 0..sz {
            for x in 0..sx {
                let block = world.get(x, y, z);
                for face in Face::ALL {
                    let Some(tex) = block.texture(face) else {
                        continue;
                    };
                    let [nx, ny, nz] = face.normal();
                    if world.get(x + nx, y + ny, z + nz).is_opaque() {
                        continue;
                    }
                    let base = mesh.vertices.len() as u32;
                    for (corner, uv) in face.corners().iter().zip(FACE_UVS) {
                        mesh.vertices.push(Vertex {
                            pos: [
                                x as f32 + corner[0],
                                y as f32 + corner[1],
                                z as f32 + corner[2],
                            ],
                            uv,
                            layer: tex as u32,
                            shade: face.shade(),
                        });
                    }
                    mesh.indices.extend_from_slice(&[
                        base,
                        base + 1,
                        base + 2,
                        base,
                        base + 2,
                        base + 3,
                    ]);
                }
            }
        }
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::Block;

    #[test]
    fn single_block_has_six_faces() {
        let mut w = World::new([3, 3, 3]);
        w.set(1, 1, 1, Block::Stone);
        let m = build_world_mesh(&w);
        assert_eq!(m.vertices.len(), 24);
        assert_eq!(m.indices.len(), 36);
    }

    #[test]
    fn touching_blocks_hide_shared_faces() {
        let mut w = World::new([3, 3, 3]);
        w.set(0, 0, 0, Block::Stone);
        w.set(1, 0, 0, Block::Stone);
        // 12 faces minus the 2 that face each other.
        assert_eq!(build_world_mesh(&w).indices.len(), 10 * 6);
    }
}
