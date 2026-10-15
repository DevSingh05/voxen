//! The game simulation: GPU-free and window-free.
//!
//! [`Sim`] owns the player, the hotbar and the edit rules. It advances in
//! fixed 20 Hz ticks ([`clock`]) from a [`TickInput`] (actions, not keys:
//! what a network client would send), and edits the world only through
//! [`EditTarget`]. Rendering reads it only through [`Sim::render_eye`], which
//! interpolates between the last two ticks. Press edges of break/place/pick
//! are [`Command`]s applied at once ([`Sim::command`]), so an edit shows in
//! the frame of the click; held repeats are paced in ticks.
//! See `docs/design/phase4-player.md` §3.

pub mod clock;
pub mod physics;
pub mod player;
pub mod raycast;
pub mod time;

use glam::{DVec3, IVec3};

use crate::block::Block;
use crate::world::{DirtyChunks, World};
use physics::{Aabb, BlockSource, EPS};
use player::{MoveMode, Player, PlayerTick};
use raycast::Hit;

/// How far the player reaches (blocks, inclusive).
pub const REACH: f64 = 5.0;
/// A held break repeats every this many ticks (250 ms).
pub const BREAK_REPEAT_TICKS: u64 = 5;
/// A held place repeats every this many ticks (200 ms).
pub const PLACE_REPEAT_TICKS: u64 = 4;
/// Ticks the held-item name stays up after a slot change.
pub const HELD_NAME_TICKS: u64 = 40;

/// The whole input of one tick, in actions.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct TickInput {
    pub forward: bool,
    pub back: bool,
    pub left: bool,
    pub right: bool,
    pub jump: bool,
    pub sneak: bool,
    pub sprint: bool,
    pub turbo: bool,
    /// Press edges since the previous tick (latched; consumed by one tick).
    pub forward_pressed: bool,
    pub jump_pressed: bool,
    pub toggle_fly: bool,
    pub break_held: bool,
    pub place_held: bool,
    /// Hotbar slot 0..9 picked with keys 1-9.
    pub slot: Option<u8>,
    /// Wheel steps: + = next slot (wheel down), − = previous.
    pub wheel: i32,
    pub yaw: f32,
    pub pitch: f32,
    /// The target shown on screen at the last frame.
    pub target: Option<Hit>,
}

/// A press edge, applied immediately (not on the next tick).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Command {
    Break(Hit),
    Place(Hit),
    /// Middle click: select (or put in the held slot) the targeted block.
    Pick(Hit),
}

/// What the sim needs from the world: reads and edits.
pub trait EditTarget: BlockSource {
    /// Sets a loaded block; `None` (and no change) if it can't.
    fn set_block(&mut self, p: IVec3, b: Block) -> Option<DirtyChunks>;
}

impl EditTarget for World {
    fn set_block(&mut self, p: IVec3, b: Block) -> Option<DirtyChunks> {
        World::set_block(self, p, b)
    }
}

/// An edit the sim applied; the session remeshes `dirty` at once.
#[derive(Clone, Copy, Debug)]
pub struct AppliedEdit {
    pub pos: IVec3,
    pub block: Block,
    pub dirty: DirtyChunks,
}

#[derive(Clone, Debug, Default)]
pub struct TickEvents {
    /// Edits from held repeats (usually 0 or 1).
    pub edits: Vec<AppliedEdit>,
    pub frozen: bool,
}

/// The nine hotbar slots and the selection. Lives in the sim: a server would
/// know the held item.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hotbar {
    pub slots: [Block; 9],
    pub selected: u8,
}

impl Default for Hotbar {
    fn default() -> Self {
        Self {
            slots: [
                Block::Grass,
                Block::Dirt,
                Block::Stone,
                Block::Sand,
                Block::Gravel,
                Block::Log,
                Block::Leaves,
                Block::Glowstone,
                Block::Lamp,
            ],
            selected: 0,
        }
    }
}

impl Hotbar {
    pub fn select(&mut self, i: u8) {
        self.selected = i.min(8);
    }

    /// Moves the selection by `steps`, wrapping around.
    pub fn scroll(&mut self, steps: i32) {
        self.selected = (self.selected as i32 + steps).rem_euclid(9) as u8;
    }

    pub fn held(&self) -> Block {
        self.slots[self.selected as usize]
    }
}

/// Render state of one tick.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Snapshot {
    feet: DVec3,
    eye_height: f64,
}

/// A pose set from outside the physics (autopilot).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScriptedPose {
    pub feet: DVec3,
    pub yaw: f32,
    pub pitch: f32,
}

/// The persistent player state, owned by the sim: position, look (radians),
/// movement mode and hotbar. Saves serialize it (`save::meta`); velocity
/// and the frozen/spawned flags are transient and not part of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayerState {
    pub feet: DVec3,
    pub yaw: f32,
    pub pitch: f32,
    pub mode: MoveMode,
    pub hotbar: Hotbar,
}

pub struct Sim {
    /// Ticks run so far.
    pub tick: u64,
    pub player: Player,
    pub hotbar: Hotbar,
    prev: Snapshot,
    cur: Snapshot,
    /// Tick at which a held break (place) repeats; `None` when not held.
    next_break: Option<u64>,
    next_place: Option<u64>,
    /// Applied edits (stats, F3).
    pub edits: u64,
    /// Tick of the last hotbar change (held-item name fade).
    pub slot_changed_at: Option<u64>,
    /// Time of day; advanced by [`Sim::tick`].
    pub day: time::DayClock,
}

impl Sim {
    /// A sim with the player at `spawn_guess`; the player is placed on the
    /// ground once that column loads (`Player::spawned`).
    pub fn new(spawn_guess: DVec3, yaw: f32, pitch: f32) -> Self {
        let mut player = Player::new(spawn_guess);
        player.yaw = yaw;
        player.pitch = pitch;
        let snap = Snapshot {
            feet: spawn_guess,
            eye_height: player.eye_height(),
        };
        Self {
            tick: 0,
            player,
            hotbar: Hotbar::default(),
            prev: snap,
            cur: snap,
            next_break: None,
            next_place: None,
            edits: 0,
            slot_changed_at: None,
            day: time::DayClock::new(time::PLAY_START, time::DEFAULT_DAY_MINUTES),
        }
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot {
            feet: self.player.feet,
            eye_height: self.player.eye_height(),
        }
    }

    /// One 50 ms step: hotbar, player movement and toggles, held repeats.
    pub fn tick(&mut self, world: &mut impl EditTarget, input: &TickInput) -> TickEvents {
        self.prev = self.cur;
        let mut events = TickEvents::default();

        let before = self.hotbar.selected;
        if let Some(s) = input.slot {
            self.hotbar.select(s);
        }
        if input.wheel != 0 {
            self.hotbar.scroll(input.wheel);
        }
        if self.hotbar.selected != before {
            self.slot_changed_at = Some(self.tick);
        }

        let PlayerTick { frozen, snap } = self.player.tick(world, input, self.tick);
        events.frozen = frozen;
        self.cur = self.snapshot();
        if frozen || snap {
            self.prev = self.cur;
        }

        // Held repeats, paced in ticks. The target is last frame's, so a
        // second repeat on a block already broken fails validation.
        if input.break_held {
            let due = *self.next_break.get_or_insert(self.tick);
            if self.tick >= due {
                if let Some(e) = input.target.and_then(|t| self.break_block(world, t)) {
                    events.edits.push(e);
                }
                self.next_break = Some(self.tick + BREAK_REPEAT_TICKS);
            }
        } else {
            self.next_break = None;
        }
        if input.place_held {
            let due = *self.next_place.get_or_insert(self.tick);
            if self.tick >= due {
                if let Some(e) = input.target.and_then(|t| self.place_block(world, t)) {
                    events.edits.push(e);
                }
                self.next_place = Some(self.tick + PLACE_REPEAT_TICKS);
            }
        } else {
            self.next_place = None;
        }

        self.day.tick();
        self.tick += 1;
        events
    }

    /// A press edge, validated against the current tick state and applied
    /// now. Arms the held repeat.
    pub fn command(&mut self, world: &mut impl EditTarget, cmd: Command) -> Option<AppliedEdit> {
        match cmd {
            Command::Break(hit) => {
                self.next_break = Some(self.tick + BREAK_REPEAT_TICKS);
                self.break_block(world, hit)
            }
            Command::Place(hit) => {
                self.next_place = Some(self.tick + PLACE_REPEAT_TICKS);
                self.place_block(world, hit)
            }
            Command::Pick(hit) => {
                let before = self.hotbar.selected;
                match self.hotbar.slots.iter().position(|&b| b == hit.block) {
                    Some(i) => self.hotbar.select(i as u8),
                    None => self.hotbar.slots[self.hotbar.selected as usize] = hit.block,
                }
                if self.hotbar.selected != before {
                    self.slot_changed_at = Some(self.tick);
                }
                None
            }
        }
    }

    /// Whether `hit` is within reach of the current tick's eye (with a block
    /// of slack, as a server checks: the shown target comes from the
    /// interpolated eye).
    fn in_reach(&self, hit: &Hit) -> bool {
        let centre = hit.pos.as_dvec3() + DVec3::splat(0.5);
        self.player.eye().distance(centre) <= REACH + 1.0
    }

    fn break_block(&mut self, world: &mut impl EditTarget, hit: Hit) -> Option<AppliedEdit> {
        let now = world.block(hit.pos)?;
        if now != hit.block || !now.is_targetable() || !self.in_reach(&hit) {
            return None;
        }
        let dirty = world.set_block(hit.pos, Block::Air)?;
        self.edits += 1;
        Some(AppliedEdit {
            pos: hit.pos,
            block: Block::Air,
            dirty,
        })
    }

    fn place_block(&mut self, world: &mut impl EditTarget, hit: Hit) -> Option<AppliedEdit> {
        let face = hit.face?;
        if world.block(hit.pos) != Some(hit.block) || !self.in_reach(&hit) {
            return None;
        }
        let p = hit.pos + IVec3::from(face.normal());
        if !world.block(p)?.is_replaceable() {
            return None;
        }
        if overlaps_player(&self.player.aabb(), p) {
            return None;
        }
        let block = self.hotbar.held();
        let dirty = world.set_block(p, block)?;
        self.edits += 1;
        Some(AppliedEdit {
            pos: p,
            block,
            dirty,
        })
    }

    /// The eye to render: lerp of the last two ticks' feet and eye heights.
    pub fn render_eye(&self, alpha: f64) -> DVec3 {
        let feet = self.prev.feet.lerp(self.cur.feet, alpha);
        let h = self.prev.eye_height + (self.cur.eye_height - self.prev.eye_height) * alpha;
        feet + DVec3::new(0.0, h, 0.0)
    }

    /// Moves the player without interpolating across the jump.
    pub fn teleport(&mut self, feet: DVec3) {
        self.player.feet = feet;
        self.player.vel = DVec3::ZERO;
        self.player.spawned = true;
        self.player.on_ground = false;
        self.cur = self.snapshot();
        self.prev = self.cur;
    }

    /// The persistent part of the player: what a save (and later a server
    /// snapshot) stores. `yaw`/`pitch` are the last tick's; a session with
    /// per-frame mouse look passes its camera's instead.
    pub fn player_state(&self) -> PlayerState {
        PlayerState {
            feet: self.player.feet,
            yaw: self.player.yaw,
            pitch: self.player.pitch,
            mode: self.player.mode,
            hotbar: self.hotbar,
        }
    }

    /// Puts a saved player back: position, look, mode and hotbar. Marked
    /// spawned, so the first tick doesn't stand it on the surface (it may
    /// have saved in a cave); physics waits for its terrain as usual.
    pub fn restore(&mut self, p: &PlayerState) {
        self.teleport(p.feet);
        self.player.yaw = p.yaw;
        self.player.pitch = p.pitch;
        self.player.set_mode(p.mode);
        self.hotbar = p.hotbar;
        self.cur = self.snapshot();
        self.prev = self.cur;
    }

    /// Sets the pose from outside the physics (autopilot): `cur` moves and
    /// `prev` keeps the last tick, so rendering interpolates as in play.
    pub fn set_scripted(&mut self, pose: ScriptedPose) {
        self.prev = self.cur;
        self.player.feet = pose.feet;
        self.player.vel = DVec3::ZERO;
        self.player.yaw = pose.yaw;
        self.player.pitch = pose.pitch;
        self.player.spawned = true;
        self.player.frozen = false;
        self.player.set_mode(MoveMode::Fly);
        self.cur = self.snapshot();
        self.tick += 1;
    }
}

/// Whether the unit cell `p` strictly overlaps the player box shrunk by
/// [`EPS`]: touching faces don't count, so with the exact Y snap a player
/// standing at `feet.y = 64.0` may place at y 63 (pillar jumping).
fn overlaps_player(player: &Aabb, p: IVec3) -> bool {
    let cell = Aabb {
        min: p.as_dvec3(),
        max: p.as_dvec3() + DVec3::ONE,
    };
    player.inflate(-EPS).intersects(&cell)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::Face;
    use crate::sim::physics::tests::Fake;
    use crate::sim::raycast::raycast;
    use glam::IVec2;

    /// The fake world as an edit target (dirty sets are irrelevant here).
    impl EditTarget for Fake {
        fn set_block(&mut self, p: IVec3, b: Block) -> Option<DirtyChunks> {
            if self.block(p).is_none() || !(0..256).contains(&p.y) {
                return None;
            }
            self.set(p, b);
            let mut w = World::new();
            w.set_block_or_load(p, b)
        }
    }

    fn flat_sim() -> (Fake, Sim) {
        let mut w = Fake::default();
        w.floor(63, -10, 10, -10, 10, Block::Stone);
        let mut sim = Sim::new(DVec3::new(0.5, 80.0, 0.5), 0.0, 0.0);
        sim.tick(&mut w, &TickInput::default());
        assert!(sim.player.spawned && sim.player.feet.y == 64.0);
        (w, sim)
    }

    fn look(sim: &Sim, w: &Fake, dir: DVec3) -> Option<Hit> {
        raycast(w, sim.player.eye(), dir, REACH)
    }

    #[test]
    fn hotbar_wraps() {
        let mut h = Hotbar::default();
        h.scroll(-1);
        assert_eq!(h.selected, 8);
        h.scroll(1);
        assert_eq!(h.selected, 0);
        h.scroll(10);
        assert_eq!(h.selected, 1);
        h.scroll(-10);
        assert_eq!(h.selected, 0);
        h.select(4);
        assert_eq!(h.held(), Block::Gravel);
        h.select(200);
        assert_eq!(h.selected, 8);
    }

    #[test]
    fn break_and_place_validate() {
        let (mut w, mut sim) = flat_sim();
        let down = look(&sim, &w, DVec3::new(1.0, -1.0, 0.0)).unwrap();
        assert_eq!(down.block, Block::Stone);
        // Place on the top face: the cell above the floor, beside the player.
        let placed = sim.command(&mut w, Command::Place(down)).expect("placed");
        assert_eq!(placed.pos, down.pos + IVec3::Y);
        assert_eq!(w.block(placed.pos), Some(Block::Grass));
        // A stale hit (the block changed) is refused.
        let stale = Hit {
            block: Block::Dirt,
            ..down
        };
        assert!(sim.command(&mut w, Command::Break(stale)).is_none());
        let br = sim.command(&mut w, Command::Break(down)).expect("broken");
        assert_eq!(w.block(br.pos), Some(Block::Air));
        assert_eq!(sim.edits, 2);
        // Out of reach: a hit far away is refused.
        let far = Hit {
            pos: IVec3::new(9, 63, 9),
            block: Block::Stone,
            face: Some(Face::PosY),
            t: 3.0,
        };
        assert!(sim.command(&mut w, Command::Break(far)).is_none());
    }

    #[test]
    fn placement_never_inside_the_player() {
        let (mut w, mut sim) = flat_sim();
        let floor_hit = |x: i32| Hit {
            pos: IVec3::new(x, 63, 0),
            block: Block::Stone,
            face: Some(Face::PosY),
            t: 2.0,
        };
        // The cell the player stands in: refused.
        assert!(sim.command(&mut w, Command::Place(floor_hit(0))).is_none());
        // Mid-jump (feet above 65.0), placing under the feet is allowed.
        sim.teleport(DVec3::new(0.5, 65.1, 0.5));
        assert!(sim.command(&mut w, Command::Place(floor_hit(0))).is_some());
        // With the feet exactly at 64.0 the cell at y 63 is free.
        sim.teleport(DVec3::new(0.5, 64.0, 0.5));
        w.set(IVec3::new(0, 63, 0), Block::Air);
        let side = Hit {
            pos: IVec3::new(1, 63, 0),
            block: Block::Stone,
            face: Some(Face::NegX),
            t: 2.0,
        };
        assert!(sim.command(&mut w, Command::Place(side)).is_some());
        // Into unloaded or above the top: refused.
        w.unloaded.insert(IVec2::new(2, 0));
        let into_unloaded = Hit {
            pos: IVec3::new(1, 64, 0),
            block: Block::Stone,
            face: Some(Face::PosX),
            t: 2.0,
        };
        w.set(IVec3::new(1, 64, 0), Block::Stone);
        assert!(sim.command(&mut w, Command::Place(into_unloaded)).is_none());
        w.set(IVec3::new(0, 255, 0), Block::Stone);
        sim.teleport(DVec3::new(0.5, 250.0, 2.5));
        let top = Hit {
            pos: IVec3::new(0, 255, 0),
            block: Block::Stone,
            face: Some(Face::PosY),
            t: 2.0,
        };
        assert!(sim.command(&mut w, Command::Place(top)).is_none());
    }

    #[test]
    fn held_break_repeats_every_five_ticks() {
        let (mut w, mut sim) = flat_sim();
        for x in 2..=5 {
            w.set(IVec3::new(x, 64, 0), Block::Dirt);
            w.set(IVec3::new(x, 65, 0), Block::Dirt);
        }
        let mut breaks = Vec::new();
        let first = look(&sim, &w, DVec3::new(1.0, -0.2, 0.0)).unwrap();
        sim.command(&mut w, Command::Break(first)).unwrap();
        for _ in 0..12 {
            let target = look(&sim, &w, DVec3::new(1.0, -0.2, 0.0));
            let ev = sim.tick(
                &mut w,
                &TickInput {
                    break_held: true,
                    target,
                    ..Default::default()
                },
            );
            breaks.extend(ev.edits.iter().map(|_| sim.tick));
        }
        // Armed at tick 1 + 5 by the command; then every 5 ticks.
        assert_eq!(breaks.len(), 2, "{breaks:?}");
        assert_eq!(breaks[1] - breaks[0], BREAK_REPEAT_TICKS);
    }

    #[test]
    fn pick_selects_or_replaces() {
        let (mut w, mut sim) = flat_sim();
        let h = Hit {
            pos: IVec3::new(1, 63, 0),
            block: Block::Stone,
            face: Some(Face::PosY),
            t: 1.0,
        };
        sim.command(&mut w, Command::Pick(h));
        assert_eq!(sim.hotbar.selected, 2);
        let h = Hit {
            block: Block::SnowyGrass,
            ..h
        };
        sim.command(&mut w, Command::Pick(h));
        assert_eq!(sim.hotbar.held(), Block::SnowyGrass);
    }

    #[test]
    fn interpolation_and_teleport() {
        let (mut w, mut sim) = flat_sim();
        let walk = TickInput {
            forward: true,
            ..Default::default()
        };
        for _ in 0..5 {
            sim.tick(&mut w, &walk);
        }
        let a = sim.render_eye(0.0);
        let b = sim.render_eye(1.0);
        assert!(b.x > a.x, "moving: prev < cur");
        assert!((sim.render_eye(0.5).x - (a.x + b.x) / 2.0).abs() < 1e-12);
        assert_eq!(b, sim.player.eye());
        sim.teleport(DVec3::new(5.5, 64.0, 5.5));
        assert_eq!(sim.render_eye(0.0), sim.render_eye(1.0));
    }

    #[test]
    fn wheel_and_keys_change_slots() {
        let (mut w, mut sim) = flat_sim();
        sim.tick(
            &mut w,
            &TickInput {
                slot: Some(4),
                ..Default::default()
            },
        );
        assert_eq!(sim.hotbar.selected, 4);
        sim.tick(
            &mut w,
            &TickInput {
                wheel: -6,
                ..Default::default()
            },
        );
        assert_eq!(sim.hotbar.selected, 7);
        assert_eq!(sim.slot_changed_at, Some(sim.tick - 1));
    }
}
