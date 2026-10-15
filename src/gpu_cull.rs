//! The GPU-driven path (Phase 6a, `docs/design/phase6a-performance.md`
//! §6): a compute pass culls the meshlet table (`cull.wgsl`) and compacts
//! the visible meshlets in order into four lists (opaque, cross-fading,
//! cutout leaves, LOD water: [`DrawList`]), each drawn with one
//! `draw_indexed_indirect`. The CPU direct path
//! (`ChunkStore::collect_draws`) stays as the sorted, deterministic
//! reference and the fallback.
//!
//! Why one indirect draw per list instead of `multi_draw_indexed_indirect`:
//! on Metal wgpu 30 runs multi-draw as a CPU loop over every entry and has
//! no `MULTI_DRAW_INDIRECT_COUNT`; a single instanced draw is O(1) CPU on
//! every backend and needs no `INDIRECT_FIRST_INSTANCE`.
//!
//! [`GpuCull`] holds what every view shares (pipelines and layouts);
//! [`CullView`] one view's parameters, scratch, visible lists, draw
//! arguments and its render bind group (the view's camera uniform plus the
//! lists). The camera is one view; a Phase 6b shadow cascade is another
//! `CullView` with its own [`ViewCull`] (6 planes, no face test, no
//! distance cull), recorded into the same encoder.

use wgpu::util::DeviceExt;

use crate::chunk_store::ChunkStore;
use crate::frustum::{FaceCull, ViewCull};
use crate::meshlet::{DRAW_LISTS, DrawList, MESHLET_INDICES};

/// Which path draws opaque terrain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawPath {
    /// CPU frustum and face culling, sorted direct draws (the reference).
    Direct,
    /// Compute culling of meshlets, one indirect draw per list.
    Gpu,
}

impl DrawPath {
    pub fn name(self) -> &'static str {
        match self {
            DrawPath::Direct => "direct",
            DrawPath::Gpu => "gpu",
        }
    }
}

/// Whether the adapter can run the GPU path: compute shaders, indirect
/// execution, and not a software rasteriser.
pub fn gpu_path_supported(adapter: &wgpu::Adapter) -> bool {
    let d = adapter.get_downlevel_capabilities().flags;
    d.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS | wgpu::DownlevelFlags::INDIRECT_EXECUTION)
        && adapter.get_info().device_type != wgpu::DeviceType::Cpu
}

/// Resolves `--draw-path`: `Auto` picks the GPU path in play when it is
/// supported, and the direct path in the headless tools (screenshots and
/// scripts need the deterministic, sorted reference). See §6.4 for the rule
/// that keeps `Auto` on the GPU path.
pub fn resolve(choice: crate::settings::DrawPathChoice, supported: bool, play: bool) -> DrawPath {
    use crate::settings::DrawPathChoice as C;
    match choice {
        C::Gpu if supported => DrawPath::Gpu,
        C::Auto if supported && play => DrawPath::Gpu,
        _ => DrawPath::Direct,
    }
}

/// Must match `struct CullParams` in cull.wgsl (a test checks the order).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CullParams {
    planes: [[f32; 4]; 6],
    cam_block: [i32; 4],
    cam_frac: [f32; 4],
    counts: [u32; 4],
}

impl CullParams {
    fn new(view: &ViewCull, count: u32, list_stride: u32) -> Self {
        Self {
            planes: view.frustum.planes().map(|v| v.to_array()),
            cam_block: view.cam_block.extend(0).to_array(),
            // w = 0: no distance cull.
            cam_frac: view
                .cam_frac
                .extend(if view.max_dist.is_finite() {
                    view.max_dist
                } else {
                    0.0
                })
                .to_array(),
            counts: [
                count,
                count.div_ceil(WG).max(1),
                match view.faces {
                    FaceCull::Eye => 0,
                    FaceCull::Off => 1,
                },
                list_stride,
            ],
        }
    }
}

const WG: u32 = 256;
/// Bytes of one `DrawIndexedIndirectArgs`.
const ARGS_BYTES: u64 = 20;
/// Visible-list stride granularity (entries): storage binding offsets must
/// be multiples of 256 bytes.
const LIST_ALIGN: u32 = 64;

/// The pipelines and layouts every view shares.
pub struct GpuCull {
    /// Compute group 0: params, the store's tables, the view's scratch.
    layout: wgpu::BindGroupLayout,
    /// Render group 0 (`shader.wgsl`): the camera uniform, then the 4
    /// visible lists.
    view_layout: wgpu::BindGroupLayout,
    local: wgpu::ComputePipeline,
    scan: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
}

fn storage(device: &wgpu::Device, label: &str, bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

impl GpuCull {
    pub fn new(device: &wgpu::Device) -> Self {
        let entry = |binding, ty: wgpu::BufferBindingType, vis| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let c = wgpu::ShaderStages::COMPUTE;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cull"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform, c),
                entry(1, ro, c),
                entry(2, ro, c),
                entry(3, ro, c),
                entry(4, rw, c),
                entry(5, rw, c),
                entry(6, rw, c),
                entry(7, rw, c),
            ],
        });
        let v = wgpu::ShaderStages::VERTEX;
        let view_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("view"),
            entries: &[
                // The fragment stages read the sky and fog fields.
                entry(
                    0,
                    wgpu::BufferBindingType::Uniform,
                    wgpu::ShaderStages::VERTEX_FRAGMENT,
                ),
                entry(1, ro, v),
                entry(2, ro, v),
                entry(3, ro, v),
                entry(4, ro, v),
            ],
        });
        let shader = device.create_shader_module(wgpu::include_wgsl!("cull.wgsl"));
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cull"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            layout,
            view_layout,
            local: pipe("cull_local"),
            scan: pipe("cull_scan"),
            scatter: pipe("cull_scatter"),
        }
    }

    /// The render pipelines' group 0 layout (camera + visible lists).
    pub fn view_layout(&self) -> &wgpu::BindGroupLayout {
        &self.view_layout
    }
}

/// One view: its camera uniform (owned by the caller, bound here), cull
/// parameters, scratch sized for the meshlet table, the visible lists and
/// the indirect arguments.
pub struct CullView {
    camera: wgpu::Buffer,
    params: wgpu::Buffer,
    /// `DRAW_LISTS` × `DrawIndexedIndirectArgs`.
    args: wgpu::Buffer,
    /// Per-meshlet scratch, the per-group sums (vec4 per group) and the
    /// visible lists (list k at entries `k · stride ..`).
    local_buf: wgpu::Buffer,
    sums: wgpu::Buffer,
    visible: wgpu::Buffer,
    capacity: u32,
    stride: u32,
    /// Workgroups of this frame's dispatches (`prepare`).
    groups: u32,
    bind_group: Option<wgpu::BindGroup>,
    view_bind_group: wgpu::BindGroup,
    /// `ChunkStore::generation` the compute bind group was built for.
    seen: u64,
}

impl CullView {
    pub fn new(device: &wgpu::Device, cull: &GpuCull, camera: &wgpu::Buffer) -> Self {
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cull params"),
            size: size_of::<CullParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Every field but the instance count is fixed: 768 indices from the
        // start of the shared index buffer, base vertex and first instance 0.
        let one = [MESHLET_INDICES, 0, 0, 0, 0u32];
        let args = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("meshlet draw args"),
            contents: bytemuck::cast_slice(&[one; DRAW_LISTS]),
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let stride = LIST_ALIGN;
        let visible = storage(
            device,
            "visible meshlets",
            (stride * DRAW_LISTS as u32) as u64 * 4,
        );
        let view_bind_group = Self::make_view_group(device, cull, camera, &visible, stride);
        Self {
            camera: camera.clone(),
            params,
            args,
            local_buf: storage(device, "cull local", 4),
            sums: storage(device, "cull sums", 16),
            visible,
            capacity: 0,
            stride,
            groups: 1,
            bind_group: None,
            view_bind_group,
            seen: u64::MAX,
        }
    }

    fn make_view_group(
        device: &wgpu::Device,
        cull: &GpuCull,
        camera: &wgpu::Buffer,
        visible: &wgpu::Buffer,
        stride: u32,
    ) -> wgpu::BindGroup {
        let list = |k: u64| {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: visible,
                offset: k * stride as u64 * 4,
                size: wgpu::BufferSize::new(stride as u64 * 4),
            })
        };
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("view"),
            layout: &cull.view_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: list(0),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: list(1),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: list(2),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: list(3),
                },
            ],
        })
    }

    /// Resizes the scratch for the store's meshlet table and rebuilds the
    /// bind groups when its buffers changed.
    fn ensure(&mut self, device: &wgpu::Device, cull: &GpuCull, store: &ChunkStore) {
        let cap = store.meshlet_capacity();
        if cap > self.capacity {
            self.capacity = cap;
            self.stride = cap.next_multiple_of(LIST_ALIGN);
            self.local_buf = storage(device, "cull local", cap as u64 * 4);
            self.sums = storage(device, "cull sums", cap.div_ceil(WG) as u64 * 16);
            self.visible = storage(
                device,
                "visible meshlets",
                (self.stride as u64) * DRAW_LISTS as u64 * 4,
            );
            self.view_bind_group =
                Self::make_view_group(device, cull, &self.camera, &self.visible, self.stride);
            self.seen = u64::MAX;
        }
        if self.seen == store.generation() {
            return;
        }
        self.seen = store.generation();
        fn bind(binding: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: buf.as_entire_binding(),
            }
        }
        self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cull"),
            layout: &cull.layout,
            entries: &[
                bind(0, &self.params),
                bind(1, store.meshlet_buffer()),
                bind(2, store.slot_buffer()),
                bind(3, store.slot_info_buffer()),
                bind(4, &self.local_buf),
                bind(5, &self.sums),
                bind(6, &self.visible),
                bind(7, &self.args),
            ],
        }));
    }

    /// Sizes the scratch for the store's meshlet table and returns this
    /// frame's parameters for culling against `view`, to be written into
    /// [`CullView::params_buffer`] before the cull runs (the renderer copies
    /// them with the store's uploads: a `queue.write_buffer` allocates a
    /// staging buffer per call).
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        cull: &GpuCull,
        store: &ChunkStore,
        view: &ViewCull,
    ) -> CullParams {
        self.ensure(device, cull, store);
        let p = CullParams::new(view, store.meshlet_capacity(), self.stride);
        self.groups = p.counts[1];
        p
    }

    pub fn params_buffer(&self) -> &wgpu::Buffer {
        &self.params
    }

    /// Records the three cull dispatches into `encoder` (in their own
    /// compute pass), after `prepare` and once its parameters are uploaded.
    pub fn record(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cull: &GpuCull,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let groups = self.groups;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cull"),
            timestamp_writes: timestamps,
        });
        pass.set_bind_group(0, self.bind_group.as_ref(), &[]);
        pass.set_pipeline(&cull.local);
        pass.dispatch_workgroups(groups, 1, 1);
        pass.set_pipeline(&cull.scan);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&cull.scatter);
        pass.dispatch_workgroups(groups, 1, 1);
    }

    /// The indirect draws' arguments, list k at byte
    /// [`CullView::args_offset`]`(k)`.
    pub fn args(&self) -> &wgpu::Buffer {
        &self.args
    }

    pub fn args_offset(list: DrawList) -> u64 {
        list as u64 * ARGS_BYTES
    }

    /// Render group 0: the camera uniform and the visible lists.
    pub fn view_bind_group(&self) -> &wgpu::BindGroup {
        &self.view_bind_group
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::DrawPathChoice as C;

    #[test]
    fn cull_params_match_wgsl() {
        assert_eq!(size_of::<CullParams>(), 144);
        let src = include_str!("cull.wgsl");
        let start = src.find("struct CullParams {").unwrap();
        let body = &src[start..start + src[start..].find("};").unwrap()];
        let fields: Vec<&str> = body
            .lines()
            .map(str::trim)
            .filter(|l| !l.starts_with("//") && l.contains(':'))
            .map(|l| l.split(':').next().unwrap().trim())
            .collect();
        assert_eq!(fields, ["planes", "cam_block", "cam_frac", "counts"]);
        assert!(src.contains("array<vec4<f32>, 6>"));
        assert!(src.contains(&format!("const LISTS: u32 = {DRAW_LISTS}u;")));
        assert_eq!(ARGS_BYTES, 4 * 5);
    }

    #[test]
    fn auto_picks_gpu_only_in_play() {
        assert_eq!(resolve(C::Auto, true, true), DrawPath::Gpu);
        assert_eq!(resolve(C::Auto, true, false), DrawPath::Direct);
        assert_eq!(resolve(C::Auto, false, true), DrawPath::Direct);
        assert_eq!(resolve(C::Gpu, true, false), DrawPath::Gpu);
        assert_eq!(
            resolve(C::Gpu, false, false),
            DrawPath::Direct,
            "unsupported"
        );
        assert_eq!(resolve(C::Direct, true, true), DrawPath::Direct);
    }
}
