//! Graphics settings: the quality toggles and light-curve sliders. Pure.
//!
//! Most settings are shader uniforms and cost nothing to change. The leaves
//! mode and AO change geometry (AO also decides each quad's diagonal and
//! splits greedy merges), so the mesher sees [`MeshOpts`], the subset that
//! is baked into meshes. See `docs/design/phase5a-lighting.md`
//! §12.

/// What the player can toggle (F8-F10) or pass on the command line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraphicsSettings {
    /// Vertex ambient occlusion. Baked into meshes: off means every corner
    /// unoccluded and the diagonal chosen by light alone (a light-only
    /// crease otherwise), so a change remeshes in the background.
    pub ao: bool,
    /// Fancy (cutout, see-through) leaves; fast leaves cull like opaque
    /// blocks. Changing it remeshes everything in the background.
    pub fancy_leaves: bool,
    /// Minecraft's brightness ("gamma") slider, 0..=1.
    pub brightness: f32,
    /// Minimum light, perceptual 0..=0.5: caves are dark, never black
    /// (0.25: stone at level 0 reads about sRGB 25/255; 0.15 was black).
    pub ambient: f32,
    /// Greedy merging of coplanar faces with identical shading (Phase 6a).
    /// Off (`--no-greedy`, script `greedy off`) every face is its own quad,
    /// for comparison and debugging; the image is the same either way.
    pub greedy: bool,
    /// Far-terrain LOD levels beyond the full-detail disc, 0..=4 (`--lod`,
    /// F4, script `lod N`); 0 = no LOD (the Phase 5b view).
    pub lod_levels: u8,
    /// How opaque terrain is culled and drawn (`--draw-path`).
    pub draw_path: DrawPathChoice,
}

/// `--draw-path`: the CPU-sorted direct draws, the GPU-culled meshlet draw,
/// or `Auto` (GPU in play where supported, direct in the headless tools,
/// which need the deterministic reference). See
/// `docs/design/phase6a-performance.md` §6.4.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DrawPathChoice {
    #[default]
    Auto,
    Direct,
    Gpu,
}

impl DrawPathChoice {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "auto" => Self::Auto,
            "direct" => Self::Direct,
            "gpu" => Self::Gpu,
            _ => return None,
        })
    }
}

impl Default for GraphicsSettings {
    fn default() -> Self {
        Self {
            ao: true,
            fancy_leaves: true,
            brightness: 0.5,
            ambient: 0.25,
            greedy: true,
            lod_levels: crate::lod::DEFAULT_LEVELS,
            draw_path: DrawPathChoice::Auto,
        }
    }
}

/// Accepted `--brightness` values.
pub const BRIGHTNESS_RANGE: std::ops::RangeInclusive<f32> = 0.0..=1.0;
/// Accepted `--ambient` values.
pub const AMBIENT_RANGE: std::ops::RangeInclusive<f32> = 0.0..=0.5;

impl GraphicsSettings {
    /// What the mesher needs to know.
    pub fn mesh_opts(&self) -> MeshOpts {
        MeshOpts {
            fancy_leaves: self.fancy_leaves,
            ao: self.ao,
            greedy: self.greedy,
        }
    }

    /// F4: LOD levels 3 → 4 → 0 → 1 → 2 → 3.
    pub fn cycle_lod(&mut self) {
        self.lod_levels = (self.lod_levels + 1) % (crate::lod::MAX_LEVELS + 1);
    }

    /// F10: brightness 0 → 0.5 → 1 → 0.
    pub fn cycle_brightness(&mut self) {
        self.brightness = if self.brightness < 0.25 {
            0.5
        } else if self.brightness < 0.75 {
            1.0
        } else {
            0.0
        };
    }
}

/// The settings baked into meshes; part of every mesh snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshOpts {
    pub fancy_leaves: bool,
    pub ao: bool,
    /// Merge coplanar faces that shade identically (`mesh::greedy`).
    pub greedy: bool,
}

impl Default for MeshOpts {
    fn default() -> Self {
        GraphicsSettings::default().mesh_opts()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_cycle() {
        let mut g = GraphicsSettings::default();
        assert!(g.ao && g.fancy_leaves);
        assert_eq!((g.brightness, g.ambient), (0.5, 0.25));
        assert!(MeshOpts::default().fancy_leaves);
        let seen: Vec<f32> = (0..4)
            .map(|_| {
                g.cycle_brightness();
                g.brightness
            })
            .collect();
        assert_eq!(seen, [1.0, 0.0, 0.5, 1.0]);
        assert!(g.greedy && MeshOpts::default().greedy);
        let lods: Vec<u8> = (0..5)
            .map(|_| {
                g.cycle_lod();
                g.lod_levels
            })
            .collect();
        assert_eq!(lods, [4, 0, 1, 2, 3]);
        assert_eq!(g.lod_levels, crate::lod::DEFAULT_LEVELS);
        assert_eq!(DrawPathChoice::parse("gpu"), Some(DrawPathChoice::Gpu));
        assert_eq!(
            DrawPathChoice::parse("direct"),
            Some(DrawPathChoice::Direct)
        );
        assert_eq!(DrawPathChoice::parse("auto"), Some(DrawPathChoice::Auto));
        assert_eq!(DrawPathChoice::parse("mdi"), None);
    }
}
