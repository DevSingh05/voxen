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
}

impl Default for GraphicsSettings {
    fn default() -> Self {
        Self {
            ao: true,
            fancy_leaves: true,
            brightness: 0.5,
            ambient: 0.25,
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
        }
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
    }
}
