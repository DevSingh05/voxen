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
    /// Sun shadows (Phase 6b): cascaded shadow maps, or off (`--shadows`).
    /// A uniform plus the maps' allocation: no remesh.
    pub shadows: ShadowQuality,
    /// HDR bloom around emitters and the sun (`--bloom`).
    pub bloom: bool,
    /// Bloom strength 0..=1 (`--bloom-strength`), a uniform.
    pub bloom_strength: f32,
}

impl GraphicsSettings {
    /// Whether the bloom chain runs: on, at a strength above 0 (at 0 the
    /// composite ignores it, so its passes would be wasted).
    pub fn bloom_on(&self) -> bool {
        self.bloom && self.bloom_strength > 0.0
    }
}

/// Sun shadow quality (`docs/design/phase6b-visuals.md` §3.3): Off draws no
/// shadow maps and leaves terrain lighting bit-identical to Phase 6a; Low is
/// 2 cascades of 1024² out to 160 blocks with one hardware PCF tap; High 4
/// cascades of 2048² out to 512 blocks with a 4-tap tent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Hash)]
pub enum ShadowQuality {
    Off,
    Low,
    #[default]
    High,
}

impl ShadowQuality {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "off" => Self::Off,
            "low" => Self::Low,
            "high" => Self::High,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
        }
    }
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

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Direct => "direct",
            Self::Gpu => "gpu",
        }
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
            shadows: ShadowQuality::High,
            bloom: true,
            bloom_strength: DEFAULT_BLOOM_STRENGTH,
        }
    }
}

/// Default bloom strength (`docs/design/phase6b-visuals.md` §5.2, tuned on
/// `bloom_night.vxs`).
pub const DEFAULT_BLOOM_STRENGTH: f32 = 0.5;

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
        for q in [ShadowQuality::Off, ShadowQuality::Low, ShadowQuality::High] {
            assert_eq!(ShadowQuality::parse(q.name()), Some(q));
        }
        let d = GraphicsSettings::default();
        assert_eq!((d.shadows, d.bloom), (ShadowQuality::High, true));
        assert!(d.bloom_on());
        let zero = GraphicsSettings {
            bloom_strength: 0.0,
            ..d
        };
        assert!(!zero.bloom_on(), "strength 0 skips the bloom passes");
    }
}
