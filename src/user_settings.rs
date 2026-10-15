//! The player's settings (Phase 6b, `docs/design/phase6b-visuals.md` §9):
//! what the settings menu edits, the versioned per-user settings file, the
//! command-line override mask, and which subsystems a change touches.
//!
//! Precedence: defaults < the file < command-line flags. A key a flag set
//! is "overridden": it is never written back unless the player changed it
//! in the menu during the session, so `--render-distance 4` once never
//! becomes permanent. Only windowed play reads and writes the file
//! (headless tools only with an explicit `--settings PATH`), so agents and
//! tests never touch the real one and headless output stays deterministic.
//!
//! The file is `key = value` text (`#` comments) with `version = 1`, hand
//! parsed: unknown keys are warned about and ignored, a bad value warns and
//! keeps its default; the game always starts. A file with any such problem
//! (or unreadable) is first copied to `settings.txt.corrupt-<time>`, since
//! the next save rewrites it. A file from a newer version
//! loads best-effort and is never written back (an older build can't
//! downgrade it).

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::settings::{DrawPathChoice, GraphicsSettings, ShadowQuality};

/// The current file format version.
pub const VERSION: u32 = 1;
/// The settings file's name inside the config directory.
pub const FILE_NAME: &str = "settings.txt";
/// Accepted field of view (degrees, vertical).
pub const FOV_RANGE: std::ops::RangeInclusive<u32> = 30..=110;
pub const DEFAULT_FOV: u32 = 70;

/// Everything the menu edits and the file stores.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UserSettings {
    /// Graphics (the shader/mesher settings; `greedy` and `ambient` stay
    /// debug flags, never stored).
    pub gfx: GraphicsSettings,
    /// Render distance in chunks.
    pub render_distance: u32,
    /// Vertical field of view in degrees.
    pub fov_deg: u32,
    /// Fixed UI scale, or `None` = the largest that fits.
    pub ui_scale: Option<u32>,
    pub vsync: bool,
}

impl Default for UserSettings {
    fn default() -> Self {
        Self {
            gfx: GraphicsSettings::default(),
            render_distance: crate::stream::DEFAULT_RADIUS,
            fov_deg: DEFAULT_FOV,
            ui_scale: None,
            vsync: true,
        }
    }
}

/// One setting (menu widget, file key, override bit).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, PartialOrd, Ord)]
pub enum SettingKey {
    RenderDistance,
    Lod,
    Ao,
    Leaves,
    Shadows,
    Bloom,
    BloomStrength,
    Brightness,
    Fov,
    UiScale,
    Vsync,
    DrawPath,
}

impl SettingKey {
    pub const ALL: [SettingKey; 12] = [
        Self::RenderDistance,
        Self::Lod,
        Self::Ao,
        Self::Leaves,
        Self::Shadows,
        Self::Bloom,
        Self::BloomStrength,
        Self::Brightness,
        Self::Fov,
        Self::UiScale,
        Self::Vsync,
        Self::DrawPath,
    ];

    /// Its key in the file and in script `setting` commands.
    pub fn file_key(self) -> &'static str {
        match self {
            Self::RenderDistance => "render_distance",
            Self::Lod => "lod_levels",
            Self::Ao => "ao",
            Self::Leaves => "leaves",
            Self::Shadows => "shadows",
            Self::Bloom => "bloom",
            Self::BloomStrength => "bloom_strength",
            Self::Brightness => "brightness",
            Self::Fov => "fov",
            Self::UiScale => "ui_scale",
            Self::Vsync => "vsync",
            Self::DrawPath => "draw_path",
        }
    }

    pub fn from_file_key(k: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.file_key() == k)
    }

    fn bit(self) -> u16 {
        1 << self as u16
    }
}

fn on_off(v: bool) -> &'static str {
    if v { "on" } else { "off" }
}

fn parse_on_off(v: &str) -> Option<bool> {
    match v {
        "on" | "true" => Some(true),
        "off" | "false" => Some(false),
        _ => None,
    }
}

/// A percentage slider value 0..=1, stored with two decimals.
fn parse_unit(v: &str) -> Option<f32> {
    let x: f32 = v.parse().ok()?;
    (x.is_finite() && (0.0..=1.0).contains(&x)).then_some(x)
}

impl UserSettings {
    /// The file value of `key` (also what `expect setting` compares).
    pub fn value(&self, key: SettingKey) -> String {
        let g = &self.gfx;
        match key {
            SettingKey::RenderDistance => self.render_distance.to_string(),
            SettingKey::Lod => g.lod_levels.to_string(),
            SettingKey::Ao => on_off(g.ao).into(),
            SettingKey::Leaves => if g.fancy_leaves { "fancy" } else { "fast" }.into(),
            SettingKey::Shadows => g.shadows.name().into(),
            SettingKey::Bloom => on_off(g.bloom).into(),
            SettingKey::BloomStrength => format!("{:.2}", g.bloom_strength),
            SettingKey::Brightness => format!("{:.2}", g.brightness),
            SettingKey::Fov => self.fov_deg.to_string(),
            SettingKey::UiScale => self.ui_scale.map_or("auto".into(), |s| s.to_string()),
            SettingKey::Vsync => on_off(self.vsync).into(),
            SettingKey::DrawPath => g.draw_path.name().into(),
        }
    }

    /// Sets `key` from its file value; an error names the accepted values
    /// (the setting is unchanged then).
    pub fn set(&mut self, key: SettingKey, v: &str) -> Result<(), String> {
        let g = &mut self.gfx;
        let bad = |what: &str| Err(format!("{} takes {what}, got {v:?}", key.file_key()));
        match key {
            SettingKey::RenderDistance => match v.parse::<u32>() {
                Ok(n) if crate::cli::RENDER_DISTANCE_RANGE.contains(&n) => self.render_distance = n,
                _ => return bad("4..=64"),
            },
            SettingKey::Lod => match v.parse::<u8>() {
                Ok(n) if n <= crate::lod::MAX_LEVELS => g.lod_levels = n,
                _ => return bad("0..=4"),
            },
            SettingKey::Ao => match parse_on_off(v) {
                Some(b) => g.ao = b,
                None => return bad("on|off"),
            },
            SettingKey::Leaves => match v {
                "fancy" => g.fancy_leaves = true,
                "fast" => g.fancy_leaves = false,
                _ => return bad("fancy|fast"),
            },
            SettingKey::Shadows => match ShadowQuality::parse(v) {
                Some(q) => g.shadows = q,
                None => return bad("off|low|high"),
            },
            SettingKey::Bloom => match parse_on_off(v) {
                Some(b) => g.bloom = b,
                None => return bad("on|off"),
            },
            SettingKey::BloomStrength => match parse_unit(v) {
                Some(x) => g.bloom_strength = x,
                None => return bad("0..=1"),
            },
            SettingKey::Brightness => match parse_unit(v) {
                Some(x) => g.brightness = x,
                None => return bad("0..=1"),
            },
            SettingKey::Fov => match v.parse::<u32>() {
                Ok(n) if FOV_RANGE.contains(&n) => self.fov_deg = n,
                _ => return bad("30..=110"),
            },
            SettingKey::UiScale => match v {
                "auto" => self.ui_scale = None,
                _ => match v.parse::<u32>() {
                    Ok(n) if (1..=16).contains(&n) => self.ui_scale = Some(n),
                    _ => return bad("auto|1..=16"),
                },
            },
            SettingKey::Vsync => match parse_on_off(v) {
                Some(b) => self.vsync = b,
                None => return bad("on|off"),
            },
            SettingKey::DrawPath => match DrawPathChoice::parse(v) {
                Some(p) => g.draw_path = p,
                None => return bad("auto|direct|gpu"),
            },
        }
        Ok(())
    }

    /// `self` with every key in `mask` taken from `other`.
    pub fn with(&self, other: &UserSettings, mask: Overrides) -> UserSettings {
        let mut out = *self;
        for k in SettingKey::ALL {
            if mask.contains(k) {
                out.set(k, &other.value(k))
                    .expect("a valid value round-trips");
            }
        }
        out
    }
}

/// A set of [`SettingKey`]s: the keys a command-line flag set, or the keys
/// the player changed in the menu.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Overrides(u16);

impl Overrides {
    pub fn insert(&mut self, k: SettingKey) {
        self.0 |= k.bit();
    }

    pub fn contains(self, k: SettingKey) -> bool {
        self.0 & k.bit() != 0
    }

    pub fn without(self, other: Overrides) -> Overrides {
        Overrides(self.0 & !other.0)
    }
}

/// What a settings change needs (a hand-rolled bit set).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Changes(u16);

impl Changes {
    /// Brightness, bloom on/off and strength: uniforms, next frame.
    pub const UNIFORM: Self = Self(1);
    /// AO, leaves: baked into meshes, background remesh.
    pub const REMESH: Self = Self(2);
    /// Render distance: radius, quad reserve, fog follow.
    pub const RADIUS: Self = Self(4);
    /// LOD levels: reserve, then the rings.
    pub const LOD: Self = Self(8);
    /// Vsync: the surface's present mode.
    pub const SURFACE: Self = Self(16);
    /// Shadow quality: the maps' allocation.
    pub const SHADOWS: Self = Self(32);
    /// Field of view.
    pub const PROJECTION: Self = Self(64);
    /// UI scale: relayout.
    pub const UI_SCALE: Self = Self(128);
    /// The draw path.
    pub const DRAW_PATH: Self = Self(256);

    pub fn contains(self, o: Self) -> bool {
        self.0 & o.0 == o.0 && o.0 != 0
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    fn add(&mut self, o: Self) {
        self.0 |= o.0;
    }
}

/// What changing one key needs.
pub fn key_changes(k: SettingKey) -> Changes {
    match k {
        SettingKey::RenderDistance => Changes::RADIUS,
        SettingKey::Lod => Changes::LOD,
        SettingKey::Ao | SettingKey::Leaves => Changes::REMESH,
        SettingKey::Shadows => Changes::SHADOWS,
        SettingKey::Bloom | SettingKey::BloomStrength | SettingKey::Brightness => Changes::UNIFORM,
        SettingKey::Fov => Changes::PROJECTION,
        SettingKey::UiScale => Changes::UI_SCALE,
        SettingKey::Vsync => Changes::SURFACE,
        SettingKey::DrawPath => Changes::DRAW_PATH,
    }
}

/// What moving from `old` to `new` needs.
pub fn changes(old: &UserSettings, new: &UserSettings) -> Changes {
    let mut c = Changes::default();
    for k in SettingKey::ALL {
        if old.value(k) != new.value(k) {
            c.add(key_changes(k));
        }
    }
    c
}

/// A parsed settings file.
#[derive(Clone, Debug, PartialEq)]
pub struct Loaded {
    pub settings: UserSettings,
    /// The file's version (0 = none given).
    pub version: u32,
    /// Problems found (logged as warnings); the game starts anyway.
    pub warnings: Vec<String>,
}

impl Loaded {
    /// A file written by a newer build: read best-effort, never written
    /// back.
    pub fn is_newer(&self) -> bool {
        self.version > VERSION
    }
}

/// Upgrades the raw key/value map of a version-`v` file to the current
/// version, one step at a time (none yet: version 1 is the first).
pub fn migrate(mut v: u32, map: &mut BTreeMap<String, String>) -> u32 {
    while v < VERSION {
        match v {
            // Version 0 (a hand-written file without `version`) used the
            // same keys.
            0 => {}
            _ => unreachable!("every older version has a step"),
        }
        let _ = &map;
        v += 1;
    }
    v
}

/// Parses a settings file's text over the defaults.
pub fn parse(text: &str) -> Loaded {
    let mut warnings = Vec::new();
    let mut map = BTreeMap::new();
    let mut version = 0;
    for (i, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            warnings.push(format!("line {}: expected key = value, got {raw:?}", i + 1));
            continue;
        };
        let (k, v) = (k.trim(), v.trim());
        if k == "version" {
            match v.parse() {
                Ok(n) => version = n,
                Err(_) => warnings.push(format!("line {}: bad version {v:?}", i + 1)),
            }
            continue;
        }
        map.insert(k.to_string(), v.to_string());
    }
    let effective = if version > VERSION {
        warnings.push(format!(
            "settings file version {version} is newer than this build's {VERSION}: read best-effort and not saved"
        ));
        version
    } else {
        migrate(version, &mut map)
    };
    let _ = effective;
    let mut settings = UserSettings::default();
    for (k, v) in &map {
        match SettingKey::from_file_key(k) {
            Some(key) => {
                if let Err(e) = settings.set(key, v) {
                    warnings.push(format!("{e}; using the default"));
                }
            }
            None => warnings.push(format!("unknown setting {k:?} ignored")),
        }
    }
    Loaded {
        settings,
        version,
        warnings,
    }
}

/// The file's text for `s`.
pub fn serialize(s: &UserSettings) -> String {
    let mut out = format!(
        "# voxen settings, written by voxen {}\nversion = {VERSION}\n",
        env!("CARGO_PKG_VERSION")
    );
    for k in SettingKey::ALL {
        out.push_str(&format!("{} = {}\n", k.file_key(), s.value(k)));
    }
    out
}

/// What to write on save: the current settings, except that keys a flag
/// overrode keep the file's value unless the player changed them in the
/// menu (`touched`).
pub fn to_save(
    file: &UserSettings,
    current: &UserSettings,
    overrides: Overrides,
    touched: Overrides,
) -> UserSettings {
    let keep = overrides.without(touched);
    current.with(file, keep)
}

/// Where the settings file lives, from environment lookups (pure: tests
/// pass a fake `env`): `VOXEN_CONFIG_DIR` if set; else the platform config
/// directory (macOS `~/Library/Application Support/voxen`, Linux/BSD
/// `$XDG_CONFIG_HOME/voxen` if absolute else `~/.config/voxen`, Windows
/// `%APPDATA%\voxen`). Not next to the binary: `cargo clean` wipes
/// `target/`, and installs are read-only.
pub fn settings_path(env: &dyn Fn(&str) -> Option<OsString>, os: &str) -> Option<PathBuf> {
    let dir = |v: Option<OsString>| v.filter(|s| !s.is_empty()).map(PathBuf::from);
    if let Some(d) = dir(env("VOXEN_CONFIG_DIR")) {
        return Some(d.join(FILE_NAME));
    }
    let base = match os {
        "macos" => dir(env("HOME"))?.join("Library/Application Support"),
        "windows" => dir(env("APPDATA"))?,
        _ => match dir(env("XDG_CONFIG_HOME")).filter(|p| p.is_absolute()) {
            Some(x) => x,
            None => dir(env("HOME"))?.join(".config"),
        },
    };
    Some(base.join("voxen").join(FILE_NAME))
}

/// A session's settings and where they persist: the current values (the
/// file under the flags), what the file held, the flags' override mask and
/// the keys the player changed in the menu. Shared by play and `--script
/// --settings`.
#[derive(Clone, Debug)]
pub struct SettingsStore {
    pub current: UserSettings,
    /// The file, its values when loaded, and whether it is from a newer
    /// build (then never written).
    file: Option<(PathBuf, UserSettings, bool)>,
    overrides: Overrides,
    /// Keys changed through the menu (or F-keys, script `setting`): saved
    /// even when a flag overrode them.
    pub touched: Overrides,
}

impl SettingsStore {
    /// `cli` is what the flags describe (defaults where none was given),
    /// `overrides` which keys a flag set; `path` the file (`None`: the
    /// flags alone, nothing persisted).
    pub fn open(cli: UserSettings, overrides: Overrides, path: Option<&Path>) -> Self {
        let file = path.map(|p| {
            let l = load(p);
            for w in &l.warnings {
                log::warn!("{}: {w}", p.display());
            }
            if !l.warnings.is_empty() && !l.is_newer() {
                set_aside(p);
            }
            (p.to_path_buf(), l.settings, l.is_newer())
        });
        let current = match &file {
            Some((_, f, _)) => f.with(&cli, overrides),
            None => cli,
        };
        Self {
            current,
            file,
            overrides,
            touched: Overrides::default(),
        }
    }

    pub fn path(&self) -> Option<&Path> {
        self.file.as_ref().map(|(p, _, _)| p.as_path())
    }

    /// Writes the file (with the override rule); `Ok(false)` when there is
    /// none or it is from a newer build.
    pub fn save(&self) -> std::io::Result<bool> {
        let Some((path, file, newer)) = &self.file else {
            return Ok(false);
        };
        if *newer {
            log::warn!("{}: written by a newer build, not saved", path.display());
            return Ok(false);
        }
        save(
            path,
            &to_save(file, &self.current, self.overrides, self.touched),
        )?;
        Ok(true)
    }
}

/// Copies a settings file that didn't parse cleanly (unreadable, a typo'd
/// value, an unknown key) to a unique `.corrupt-<time>` name before the
/// next save rewrites it from the defaults: one rolling `.bak` would lose
/// the original after a second save. Nothing to do if it doesn't exist.
fn set_aside(path: &Path) {
    if !path.exists() {
        return;
    }
    match crate::save::atomic::copy_aside(path) {
        Ok(to) => log::warn!(
            "{}: kept a copy of the file as found at {}",
            path.display(),
            to.display()
        ),
        Err(e) => log::error!("{}: could not copy it aside: {e}", path.display()),
    }
}

/// The real path for this process.
pub fn default_path() -> Option<PathBuf> {
    settings_path(&|k| std::env::var_os(k), std::env::consts::OS)
}

/// Loads `path`; a missing file is the defaults (version 0, no warnings).
pub fn load(path: &Path) -> Loaded {
    match std::fs::read_to_string(path) {
        Ok(text) => parse(&text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Loaded {
            settings: UserSettings::default(),
            version: 0,
            warnings: Vec::new(),
        },
        Err(e) => Loaded {
            settings: UserSettings::default(),
            version: 0,
            warnings: vec![format!("reading {}: {e}; using defaults", path.display())],
        },
    }
}

/// Writes `s` to `path` crash-safely (tmp, rename, `.bak`), creating the
/// directory. A few hundred bytes, on the main thread at menu close.
pub fn save(path: &Path, s: &UserSettings) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    crate::save::atomic::write_atomic_with(
        path,
        serialize(s).as_bytes(),
        crate::save::atomic::FailPoint::None,
        crate::save::atomic::Durability::Ordered,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> UserSettings {
        let mut s = UserSettings {
            render_distance: 20,
            fov_deg: 90,
            ui_scale: Some(2),
            vsync: false,
            ..Default::default()
        };
        s.gfx.lod_levels = 2;
        s.gfx.ao = false;
        s.gfx.fancy_leaves = false;
        s.gfx.shadows = ShadowQuality::Low;
        s.gfx.bloom = false;
        s.gfx.bloom_strength = 0.75;
        s.gfx.brightness = 0.25;
        s.gfx.draw_path = DrawPathChoice::Direct;
        s
    }

    #[test]
    fn round_trip() {
        let s = sample();
        let text = serialize(&s);
        assert!(text.contains("version = 1\n"));
        let l = parse(&text);
        assert_eq!(l.settings, s);
        assert!(l.warnings.is_empty(), "{:?}", l.warnings);
        assert_eq!(l.version, VERSION);
        assert_eq!(
            parse(&serialize(&UserSettings::default())).settings,
            UserSettings::default()
        );
    }

    #[test]
    fn garbage_unknown_and_bad_values() {
        let l = parse(
            "# comment\nversion = 1\nnot a pair\nwhat = 3\nfov = 500\nrender_distance = 8 # inline\nshadows = ultra\nbloom_strength = 2\n",
        );
        assert_eq!(l.settings.render_distance, 8);
        assert_eq!(
            l.settings.fov_deg, DEFAULT_FOV,
            "bad value keeps the default"
        );
        assert_eq!(l.settings.gfx.shadows, ShadowQuality::High);
        assert_eq!(
            l.settings.gfx.bloom_strength,
            crate::settings::DEFAULT_BLOOM_STRENGTH
        );
        assert_eq!(l.warnings.len(), 5, "{:?}", l.warnings);
        assert!(!l.is_newer());
    }

    #[test]
    fn newer_version_loads_best_effort() {
        let l = parse("version = 7\nfov = 80\nfuture_key = 1\n");
        assert!(l.is_newer());
        assert_eq!(l.settings.fov_deg, 80);
    }

    #[test]
    fn migrate_hook() {
        let mut m = BTreeMap::new();
        m.insert("fov".to_string(), "60".to_string());
        assert_eq!(migrate(0, &mut m), VERSION);
        assert_eq!(migrate(VERSION, &mut m), VERSION);
        // A version-0 file (no `version` line) still loads.
        assert_eq!(parse("fov = 60").settings.fov_deg, 60);
    }

    #[test]
    fn precedence_and_override_mask() {
        let file = sample();
        let cli = UserSettings {
            render_distance: 4,
            ..Default::default()
        };
        let mut ov = Overrides::default();
        ov.insert(SettingKey::RenderDistance);
        // defaults < file < CLI
        let start = file.with(&cli, ov);
        assert_eq!(start.render_distance, 4);
        assert_eq!(start.fov_deg, 90);
        // Saving keeps the file's render distance unless touched.
        let mut cur = start;
        cur.fov_deg = 100;
        let saved = to_save(&file, &cur, ov, Overrides::default());
        assert_eq!(saved.render_distance, 20);
        assert_eq!(saved.fov_deg, 100);
        let mut touched = Overrides::default();
        touched.insert(SettingKey::RenderDistance);
        cur.render_distance = 6;
        assert_eq!(to_save(&file, &cur, ov, touched).render_distance, 6);
    }

    #[test]
    fn paths_per_os() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |k: &str| {
                pairs
                    .iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| OsString::from(*v))
            }
        };
        let e = env(&[("HOME", "/Users/a")]);
        assert_eq!(
            settings_path(&e, "macos").unwrap(),
            PathBuf::from("/Users/a/Library/Application Support/voxen/settings.txt")
        );
        let e = env(&[("HOME", "/home/a"), ("XDG_CONFIG_HOME", "/x/cfg")]);
        assert_eq!(
            settings_path(&e, "linux").unwrap(),
            PathBuf::from("/x/cfg/voxen/settings.txt")
        );
        let e = env(&[("HOME", "/home/a"), ("XDG_CONFIG_HOME", "relative")]);
        assert_eq!(
            settings_path(&e, "linux").unwrap(),
            PathBuf::from("/home/a/.config/voxen/settings.txt")
        );
        let e = env(&[("APPDATA", "C:/Users/a/AppData/Roaming")]);
        assert_eq!(
            settings_path(&e, "windows").unwrap(),
            PathBuf::from("C:/Users/a/AppData/Roaming/voxen/settings.txt")
        );
        let e = env(&[("VOXEN_CONFIG_DIR", "/tmp/v"), ("HOME", "/Users/a")]);
        assert_eq!(
            settings_path(&e, "macos").unwrap(),
            PathBuf::from("/tmp/v/settings.txt")
        );
        assert_eq!(settings_path(&env(&[]), "linux"), None);
    }

    #[test]
    fn change_table() {
        let a = UserSettings::default();
        assert!(changes(&a, &a).is_empty());
        let cases: [(SettingKey, &str, Changes); 12] = [
            (SettingKey::RenderDistance, "20", Changes::RADIUS),
            (SettingKey::Lod, "1", Changes::LOD),
            (SettingKey::Ao, "off", Changes::REMESH),
            (SettingKey::Leaves, "fast", Changes::REMESH),
            (SettingKey::Shadows, "low", Changes::SHADOWS),
            (SettingKey::Bloom, "off", Changes::UNIFORM),
            (SettingKey::BloomStrength, "0.9", Changes::UNIFORM),
            (SettingKey::Brightness, "1", Changes::UNIFORM),
            (SettingKey::Fov, "90", Changes::PROJECTION),
            (SettingKey::UiScale, "2", Changes::UI_SCALE),
            (SettingKey::Vsync, "off", Changes::SURFACE),
            (SettingKey::DrawPath, "direct", Changes::DRAW_PATH),
        ];
        for (k, v, c) in cases {
            let mut b = a;
            b.set(k, v).unwrap();
            assert_eq!(changes(&a, &b), c, "{k:?}");
        }
    }

    /// A file with problems (here invalid UTF-8, and a typo'd value) is
    /// copied aside when opened, so saves never lose the original; a clean
    /// file isn't.
    #[test]
    fn problem_file_is_set_aside_before_saving() {
        let dir = crate::save::atomic::tests::temp_dir("user_settings_corrupt");
        let asides = || {
            std::fs::read_dir(&dir)
                .unwrap()
                .filter(|e| {
                    e.as_ref()
                        .unwrap()
                        .file_name()
                        .to_string_lossy()
                        .contains(".corrupt-")
                })
                .count()
        };
        let path = dir.join(FILE_NAME);
        let bad = b"\xff\xfe\x00shadows = low\n";
        std::fs::write(&path, bad).unwrap();
        let store = SettingsStore::open(UserSettings::default(), Overrides::default(), Some(&path));
        assert_eq!(store.current, UserSettings::default());
        assert_eq!(asides(), 1);
        // Two saves (the rolling .bak turns over): the original survives.
        store.save().unwrap();
        store.save().unwrap();
        let kept: Vec<Vec<u8>> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.to_string_lossy().contains(".corrupt-"))
            .map(|p| std::fs::read(p).unwrap())
            .collect();
        assert_eq!(kept, [bad.to_vec()]);
        // Now clean: opening it again copies nothing.
        SettingsStore::open(UserSettings::default(), Overrides::default(), Some(&path));
        assert_eq!(asides(), 1);
        // A typo'd value is a problem too.
        std::fs::write(&path, "version = 1\nshadows = ultra\n").unwrap();
        SettingsStore::open(UserSettings::default(), Overrides::default(), Some(&path));
        assert_eq!(asides(), 2);
    }

    #[test]
    fn save_and_load_file() {
        let dir = crate::save::atomic::tests::temp_dir("user_settings");
        let path = dir.join("cfg").join(FILE_NAME);
        assert_eq!(load(&path).settings, UserSettings::default());
        save(&path, &sample()).unwrap();
        assert_eq!(load(&path).settings, sample());
        save(&path, &UserSettings::default()).unwrap();
        assert!(crate::save::atomic::with_suffix(&path, ".bak").exists());
    }
}
