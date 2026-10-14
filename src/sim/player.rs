//! The player: movement rules per 20 Hz tick (walk, swim, fly), toggles and
//! spawn placement. Constants are Minecraft Java's, per tick, so speeds and
//! jump heights are checkable against known numbers (tests pin them).
//! See `docs/design/phase4-player.md` §4.

use glam::{DVec2, DVec3};

use super::TickInput;
use super::physics::{
    Aabb, BlockSource, box_free, in_water, move_box, region_loaded, sneak_back_off,
};

/// Half the AABB's width: the box is 0.6 × 1.8 × 0.6.
pub const HALF_WIDTH: f64 = 0.3;
pub const HEIGHT: f64 = 1.8;
pub const EYE: f64 = 1.62;
/// Eye height while sneaking. The box stays 1.8 tall (1.8-era rule), so
/// standing up never needs a "can stand" check.
pub const EYE_SNEAK: f64 = 1.54;
pub const GRAVITY: f64 = 0.08;
/// `vy = (vy − g) · 0.98`, after the move.
pub const VERTICAL_DRAG: f64 = 0.98;
/// Jump velocity: apex 1.2522 blocks, a flat jump lands after 12 ticks.
pub const JUMP_VY: f64 = 0.42;
/// A sprint jump also pushes this much along the facing.
pub const SPRINT_JUMP_BOOST: f64 = 0.2;
/// Per-axis input magnitude (a diagonal is normalised to 1).
pub const INPUT_SCALE: f64 = 0.98;
pub const SNEAK_INPUT: f64 = 0.3;
/// Ground acceleration: `0.1 · (0.6 / slip)³` with the default slip 0.6.
pub const GROUND_ACCEL: f64 = 0.1;
pub const AIR_ACCEL: f64 = 0.02;
pub const AIR_ACCEL_SPRINT: f64 = 0.026;
pub const SPRINT_MULT: f64 = 1.3;
/// Horizontal drag on the ground: slip 0.6 × 0.91.
pub const GROUND_DRAG: f64 = 0.546;
pub const AIR_DRAG: f64 = 0.91;
/// Per-axis speeds below this become 0 (stops endless creeping).
pub const CUTOFF: f64 = 0.003;
pub const WATER_ACCEL: f64 = 0.02;
/// Water drag on all three axes.
pub const WATER_DRAG: f64 = 0.8;
pub const WATER_GRAVITY: f64 = 0.005;
/// Added to `vy` per tick while Space is held in water.
pub const WATER_SWIM_UP: f64 = 0.04;
/// Vertical speed of the hop out of water at a ledge.
pub const WATER_EXIT_HOP: f64 = 0.3;
/// Fly acceleration: ×2 sprinting, ×10 turbo.
pub const FLY_ACCEL: f64 = 0.05;
pub const FLY_DRAG: f64 = 0.91;
/// Added to `vy` per tick while Space (or Shift, negative) is held.
pub const FLY_VERTICAL: f64 = 0.15;
pub const FLY_VERTICAL_DRAG: f64 = 0.6;
pub const TURBO: f64 = 10.0;
/// Two presses within this many ticks (350 ms) are a double tap.
pub const DOUBLE_TAP_TICKS: u64 = 7;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MoveMode {
    Walk,
    /// Creative flight, with collision.
    Fly,
}

impl MoveMode {
    pub fn name(self) -> &'static str {
        match self {
            MoveMode::Walk => "walk",
            MoveMode::Fly => "fly",
        }
    }
}

/// What a tick did that the sim's interpolation must know about.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlayerTick {
    /// Waiting for terrain: no physics ran.
    pub frozen: bool,
    /// The position jumped (spawn placement): don't interpolate across it.
    pub snap: bool,
}

#[derive(Clone, Debug)]
pub struct Player {
    /// Bottom centre of the AABB.
    pub feet: DVec3,
    /// Blocks per tick.
    pub vel: DVec3,
    pub yaw: f32,
    pub pitch: f32,
    pub mode: MoveMode,
    pub on_ground: bool,
    pub in_water: bool,
    pub horizontal_collision: bool,
    pub sprinting: bool,
    pub sneaking: bool,
    /// Waiting for the terrain around the player to load.
    pub frozen: bool,
    /// False until the spawn column is loaded and the player stands on it.
    pub spawned: bool,
    last_forward_press: Option<u64>,
    last_jump_press: Option<u64>,
}

impl Player {
    pub fn new(feet: DVec3) -> Self {
        Self {
            feet,
            vel: DVec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            mode: MoveMode::Walk,
            on_ground: false,
            in_water: false,
            horizontal_collision: false,
            sprinting: false,
            sneaking: false,
            frozen: true,
            spawned: false,
            last_forward_press: None,
            last_jump_press: None,
        }
    }

    /// The collision box, rebuilt from the f64 feet.
    pub fn aabb(&self) -> Aabb {
        Aabb::from_feet(self.feet, HALF_WIDTH, HEIGHT)
    }

    pub fn eye_height(&self) -> f64 {
        if self.sneaking { EYE_SNEAK } else { EYE }
    }

    pub fn eye(&self) -> DVec3 {
        self.feet + DVec3::new(0.0, self.eye_height(), 0.0)
    }

    /// Switches walk/fly; entering fly stops vertical motion.
    pub fn set_mode(&mut self, mode: MoveMode) {
        if mode == MoveMode::Fly && self.mode != MoveMode::Fly {
            self.vel.y = 0.0;
            self.on_ground = false;
        }
        self.mode = mode;
    }

    /// One 50 ms step. `tick` is the sim's tick counter (double taps).
    pub fn tick(&mut self, src: &impl BlockSource, input: &TickInput, tick: u64) -> PlayerTick {
        self.yaw = input.yaw;
        self.pitch = input.pitch;
        let mut out = PlayerTick::default();

        // 0. Press edges first: `Input` has already consumed them, so a
        //    freeze below must not drop an F press or a double tap.
        let double_forward = self.press_edges(input, tick);

        // 1. Spawn: stand on the highest solid block once its column loads.
        if !self.spawned {
            let (x, z) = (self.feet.x.floor() as i32, self.feet.z.floor() as i32);
            match src.highest_solid(x, z) {
                Some(h) => {
                    self.feet.y = (h + 1) as f64;
                    self.vel = DVec3::ZERO;
                    self.spawned = true;
                    out.snap = true;
                }
                None => {
                    self.frozen = true;
                    out.frozen = true;
                    return out;
                }
            }
        }

        // 2. Freeze until the terrain the move could touch is loaded.
        let swept = self.aabb().expand_towards(self.vel).inflate(1.0);
        if !region_loaded(src, &swept) {
            self.frozen = true;
            self.vel = DVec3::ZERO;
            out.frozen = true;
            return out;
        }
        self.frozen = false;

        // 3. Sprint and sneak (the fly toggle ran in step 0).
        let walking = self.mode == MoveMode::Walk;
        self.sneaking = input.sneak && walking;
        if (input.sprint || double_forward) && input.forward && !self.sneaking {
            self.sprinting = true;
        }
        if !input.forward || self.sneaking || (walking && self.horizontal_collision) {
            self.sprinting = false;
        }

        // 4. Cut-off.
        for i in 0..3 {
            if self.vel[i].abs() < CUTOFF {
                self.vel[i] = 0.0;
            }
        }

        // 5. Wish direction in the world (camera convention: yaw 0 = +X).
        let axis = |p: bool, n: bool| (p as i32 - n as i32) as f64 * INPUT_SCALE;
        let mut wish = DVec2::new(
            axis(input.right, input.left),
            axis(input.forward, input.back),
        );
        if self.sneaking {
            wish *= SNEAK_INPUT;
        }
        if wish.length_squared() > 1.0 {
            wish = wish.normalize();
        }
        let (sy, cy) = (input.yaw as f64).sin_cos();
        let forward_dir = DVec2::new(cy, sy);
        let right_dir = DVec2::new(-sy, cy);
        let wish = right_dir * wish.x + forward_dir * wish.y;

        // 6. Mode rules, with the ground state from before this move.
        let ground_before = self.on_ground;
        let water = self.in_water && walking;
        let turbo = if input.turbo { TURBO } else { 1.0 };
        match self.mode {
            MoveMode::Walk if water => {
                self.add_xz(wish * WATER_ACCEL);
                if input.jump {
                    self.vel.y += WATER_SWIM_UP;
                }
            }
            MoveMode::Walk => {
                // A tap released before this tick still jumps (press edge).
                if (input.jump || input.jump_pressed) && ground_before {
                    self.vel.y = JUMP_VY;
                    if self.sprinting {
                        self.add_xz(forward_dir * SPRINT_JUMP_BOOST);
                    }
                }
                let accel = match (ground_before, self.sprinting) {
                    (true, false) => GROUND_ACCEL,
                    (true, true) => GROUND_ACCEL * SPRINT_MULT,
                    (false, false) => AIR_ACCEL,
                    (false, true) => AIR_ACCEL_SPRINT,
                };
                self.add_xz(wish * accel);
            }
            MoveMode::Fly => {
                let a = FLY_ACCEL * if self.sprinting { 2.0 } else { 1.0 } * turbo;
                self.add_xz(wish * a);
                if input.jump {
                    self.vel.y += FLY_VERTICAL * turbo;
                }
                if input.sneak {
                    self.vel.y -= FLY_VERTICAL * turbo;
                }
            }
        }

        // 7. Sneaking never walks off an edge.
        let aabb = self.aabb();
        if walking && !water && ground_before && self.sneaking && self.vel.y <= 0.0 {
            sneak_back_off(src, &aabb, &mut self.vel.x, &mut self.vel.z);
        }

        // 8. Move with collision; the exact Y snap keeps resting feet integer.
        let before = self.vel;
        let old_feet = self.feet;
        let (_, res) = move_box(src, aabb, self.vel);
        self.feet.x += res.moved.x;
        self.feet.z += res.moved.z;
        self.feet.y = match res.snapped_y {
            Some(p) if before.y < 0.0 => p as f64,
            Some(p) => p as f64 - HEIGHT,
            None => self.feet.y + res.moved.y,
        };
        let hit: [bool; 3] = res.hit.into();
        for (i, h) in hit.into_iter().enumerate() {
            if h {
                self.vel[i] = 0.0;
            }
        }
        self.on_ground = res.hit.y && before.y < 0.0;
        self.horizontal_collision = res.hit.x || res.hit.z;

        // 9. Drag and gravity after the move.
        match self.mode {
            MoveMode::Walk if water => {
                self.vel *= WATER_DRAG;
                self.vel.y -= WATER_GRAVITY;
                let hop = DVec3::new(
                    self.vel.x,
                    self.vel.y + 0.6 - (self.feet.y - old_feet.y),
                    self.vel.z,
                );
                let raised = self.aabb().translate(hop);
                if self.horizontal_collision && box_free(src, &raised) && !in_water(src, &raised) {
                    self.vel.y = WATER_EXIT_HOP;
                }
            }
            MoveMode::Walk => {
                self.vel.y = (self.vel.y - GRAVITY) * VERTICAL_DRAG;
                let drag = if ground_before { GROUND_DRAG } else { AIR_DRAG };
                self.vel.x *= drag;
                self.vel.z *= drag;
            }
            MoveMode::Fly => {
                self.vel.x *= FLY_DRAG;
                self.vel.z *= FLY_DRAG;
                self.vel.y *= FLY_VERTICAL_DRAG;
                if self.on_ground && !input.turbo {
                    self.mode = MoveMode::Walk;
                }
            }
        }

        // 10. Water state for the next tick.
        self.in_water = in_water(src, &self.aabb());
        out
    }

    /// Fly toggle (F or double-tap Space) and the double-tap-W record.
    /// Returns whether this tick completed a double tap of W (sprint).
    fn press_edges(&mut self, input: &TickInput, tick: u64) -> bool {
        let double_tap = |last: &mut Option<u64>| {
            let double = last.is_some_and(|t| tick - t <= DOUBLE_TAP_TICKS);
            *last = if double { None } else { Some(tick) };
            double
        };
        let mut toggle = input.toggle_fly;
        if input.jump_pressed && double_tap(&mut self.last_jump_press) {
            toggle = true;
        }
        if toggle {
            let next = match self.mode {
                MoveMode::Walk => MoveMode::Fly,
                MoveMode::Fly => MoveMode::Walk,
            };
            self.set_mode(next);
        }
        input.forward_pressed && double_tap(&mut self.last_forward_press)
    }

    fn add_xz(&mut self, d: DVec2) {
        self.vel.x += d.x;
        self.vel.z += d.y;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::Block;
    use crate::sim::physics::tests::Fake;
    use glam::{IVec2, IVec3};

    /// A flat stone floor at y 63 (feet at 64) over a large area.
    fn flat() -> Fake {
        let mut w = Fake::default();
        w.floor(63, -40, 400, -40, 40, Block::Stone);
        w
    }

    fn standing(w: &Fake, feet: DVec3) -> Player {
        let mut p = Player::new(feet);
        p.spawned = true;
        // Two idle ticks: gravity, then the clipped fall sets on_ground.
        p.tick(w, &TickInput::default(), 0);
        p.tick(w, &TickInput::default(), 1);
        p
    }

    fn input(f: impl FnOnce(&mut TickInput)) -> TickInput {
        let mut i = TickInput::default();
        f(&mut i);
        i
    }

    /// Runs `n` ticks with `inp` and returns the last tick's displacement.
    fn run(p: &mut Player, w: &Fake, inp: &TickInput, n: u64) -> DVec3 {
        let mut d = DVec3::ZERO;
        for t in 0..n {
            let before = p.feet;
            p.tick(w, inp, 100 + t);
            d = p.feet - before;
        }
        d
    }

    #[test]
    fn free_fall_reaches_terminal_velocity() {
        let mut w = Fake::default();
        w.set(IVec3::new(0, 0, 0), Block::Stone);
        // High above the world top (all air) to reach terminal speed.
        let mut p = Player::new(DVec3::new(0.5, 2500.0, 0.5));
        p.spawned = true;
        let mut fastest: f64 = 0.0;
        for t in 0..1000 {
            let before = p.feet.y;
            p.tick(&w, &TickInput::default(), t);
            fastest = fastest.min(p.feet.y - before);
        }
        assert!((fastest + 3.92).abs() < 1e-3, "{fastest}");
        assert_eq!(p.feet.y, 1.0, "lands exactly on the block");
        assert!(p.on_ground);
    }

    #[test]
    fn jump_apex_and_duration() {
        let w = flat();
        let mut p = standing(&w, DVec3::new(0.5, 64.0, 0.5));
        assert!(p.on_ground && p.feet.y == 64.0);
        let jump = input(|i| i.jump = true);
        p.tick(&w, &jump, 1);
        let mut apex: f64 = 0.0;
        let mut landed = None;
        for t in 2..40 {
            p.tick(&w, &TickInput::default(), t);
            apex = apex.max(p.feet.y - 64.0);
            if p.on_ground && landed.is_none() {
                landed = Some(t);
            }
        }
        assert!((apex - 1.2522).abs() < 1e-3, "{apex}");
        // 12 ticks in the air: the jump tick plus 11 more.
        assert_eq!(landed, Some(12));
        assert_eq!(p.feet.y, 64.0);
    }

    #[test]
    fn steady_speeds() {
        let w = flat();
        let fwd = |f: fn(&mut TickInput)| {
            input(|i| {
                i.forward = true;
                f(i);
            })
        };
        let cases: [(&str, TickInput, f64); 3] = [
            ("walk", fwd(|_| {}), 0.2159),
            ("sprint", fwd(|i| i.sprint = true), 0.2806),
            ("sneak", fwd(|i| i.sneak = true), 0.0648),
        ];
        for (name, inp, want) in cases {
            let mut p = standing(&w, DVec3::new(0.5, 64.0, 0.5));
            let d = run(&mut p, &w, &inp, 100);
            assert!((d.x - want).abs() < 1e-3, "{name}: {}", d.x);
            assert!(d.z.abs() < 1e-9 && d.y == 0.0, "{name}");
        }
        // Fly, in the open air.
        let w = Fake::default();
        let mut p = Player::new(DVec3::new(0.5, 150.0, 0.5));
        p.spawned = true;
        p.set_mode(MoveMode::Fly);
        let d = run(&mut p, &w, &fwd(|_| {}), 100);
        assert!((d.x - 0.544).abs() < 1e-3, "fly {}", d.x);
        assert!(d.y.abs() < 1e-9, "no gravity in fly");
        let d = run(&mut p, &w, &fwd(|i| i.turbo = true), 200);
        assert!((d.x - 5.44).abs() < 1e-2, "turbo {}", d.x);
    }

    /// Yaw 90° walks toward +Z; strafing right from yaw 0 is +Z too.
    #[test]
    fn directions_follow_the_camera() {
        let w = flat();
        let mut p = standing(&w, DVec3::new(0.5, 64.0, 0.5));
        let d = run(
            &mut p,
            &w,
            &input(|i| {
                i.forward = true;
                i.yaw = 90f32.to_radians();
            }),
            30,
        );
        assert!(d.z > 0.2 && d.x.abs() < 1e-6, "{d}");
        let mut p = standing(&w, DVec3::new(0.5, 64.0, 0.5));
        let d = run(&mut p, &w, &input(|i| i.right = true), 30);
        assert!(d.z > 0.2 && d.x.abs() < 1e-6, "{d}");
    }

    #[test]
    fn jumps_onto_one_block_but_not_two() {
        for (wall, climbs) in [(1, true), (2, false)] {
            let mut w = flat();
            for z in -3..=3 {
                for y in 64..64 + wall {
                    w.set(IVec3::new(3, y, z), Block::Stone);
                }
                // The step's top surface continues for a while.
                for x in 4..40 {
                    for y in 64..64 + wall {
                        w.set(IVec3::new(x, y, z), Block::Stone);
                    }
                }
            }
            let mut p = standing(&w, DVec3::new(0.5, 64.0, 0.5));
            let go = input(|i| {
                i.forward = true;
                i.jump = true;
            });
            run(&mut p, &w, &go, 60);
            let on_top = p.feet.x > 4.0 && p.feet.y >= (64 + wall) as f64;
            assert_eq!(on_top, climbs, "wall {wall}: {}", p.feet);
            if !climbs {
                assert!(p.feet.x < 3.0 - HALF_WIDTH + 1e-6);
            }
        }
    }

    /// A walk into an inside corner keeps sliding along the free axis and
    /// never ends up inside a block.
    #[test]
    fn corners_and_ceilings() {
        let mut w = flat();
        for y in 64..67 {
            for i in -5..=5 {
                w.set(IVec3::new(5, y, i), Block::Stone);
                w.set(IVec3::new(i, y, 5), Block::Stone);
            }
        }
        // Ceiling 2.5 blocks up: jumping bonks.
        w.floor(66, -5, 4, -5, 4, Block::Stone);
        let mut p = standing(&w, DVec3::new(0.5, 64.0, 0.5));
        let go = input(|i| {
            i.forward = true;
            i.jump = true;
            i.yaw = 45f32.to_radians();
        });
        let mut max_head: f64 = 0.0;
        for t in 0..80 {
            p.tick(&w, &go, t);
            max_head = max_head.max(p.feet.y + HEIGHT);
            assert!(box_free(&w, &p.aabb()), "embedded at tick {t}: {}", p.feet);
        }
        assert!(max_head <= 66.0 + 1e-12, "{max_head}");
        assert!((p.feet.x - 4.7).abs() < 1e-6 && (p.feet.z - 4.7).abs() < 1e-6);
    }

    #[test]
    fn landing_on_exact_integers_at_borders_and_far_out() {
        for x in [31.999f64, 32.0, -0.3, -1e6 + 0.5] {
            let mut w = Fake::default();
            let xi = x.floor() as i32;
            w.floor(63, xi - 2, xi + 2, -2, 2, Block::Stone);
            let mut p = Player::new(DVec3::new(x, 70.3, 0.5));
            p.spawned = true;
            for t in 0..40 {
                p.tick(&w, &TickInput::default(), t);
            }
            assert_eq!(p.feet.y, 64.0, "x {x}");
            assert!(p.on_ground);
        }
    }

    #[test]
    fn sprint_double_tap_window() {
        let w = flat();
        for (gap, sprints) in [(DOUBLE_TAP_TICKS, true), (DOUBLE_TAP_TICKS + 1, false)] {
            let mut p = standing(&w, DVec3::new(0.5, 64.0, 0.5));
            p.tick(
                &w,
                &input(|i| {
                    i.forward = true;
                    i.forward_pressed = true;
                }),
                10,
            );
            for t in 11..10 + gap {
                p.tick(&w, &TickInput::default(), t);
            }
            p.tick(
                &w,
                &input(|i| {
                    i.forward = true;
                    i.forward_pressed = true;
                }),
                10 + gap,
            );
            assert_eq!(p.sprinting, sprints, "gap {gap}");
        }
    }

    #[test]
    fn double_jump_toggles_fly_and_landing_exits() {
        let w = flat();
        let mut p = standing(&w, DVec3::new(0.5, 64.0, 0.5));
        let press = input(|i| {
            i.jump = true;
            i.jump_pressed = true;
        });
        p.tick(&w, &press, 10);
        assert_eq!(p.mode, MoveMode::Walk);
        p.tick(&w, &TickInput::default(), 11);
        p.tick(&w, &press, 13);
        assert_eq!(p.mode, MoveMode::Fly);
        // Rise a little, then descend with Shift onto the ground.
        let up = input(|i| i.jump = true);
        run(&mut p, &w, &up, 10);
        assert!(p.feet.y > 66.0);
        let down = input(|i| i.sneak = true);
        run(&mut p, &w, &down, 40);
        assert_eq!(p.mode, MoveMode::Walk, "landing exits fly");
        assert_eq!(p.feet.y, 64.0);
        // Turbo landing stays in fly.
        p.set_mode(MoveMode::Fly);
        let down_turbo = input(|i| {
            i.sneak = true;
            i.turbo = true;
        });
        run(&mut p, &w, &down_turbo, 10);
        assert_eq!(p.mode, MoveMode::Fly);
        assert!(p.on_ground);
        // F toggles too.
        p.tick(&w, &input(|i| i.toggle_fly = true), 300);
        assert_eq!(p.mode, MoveMode::Walk);
    }

    #[test]
    fn tap_released_before_the_tick_still_jumps() {
        let w = flat();
        let mut p = standing(&w, DVec3::new(0.5, 64.0, 0.5));
        // Press and release inside one tick: only the edge survives.
        p.tick(&w, &input(|i| i.jump_pressed = true), 50);
        assert!(p.feet.y > 64.0, "short tap lost: {}", p.feet.y);
        assert_eq!(p.mode, MoveMode::Walk);
    }

    #[test]
    fn toggles_are_kept_while_frozen() {
        let mut w = flat();
        w.unloaded.insert(IVec2::new(0, 0));
        // Waiting for the spawn column: F still toggles.
        let mut p = Player::new(DVec3::new(0.5, 100.0, 0.5));
        let out = p.tick(&w, &input(|i| i.toggle_fly = true), 0);
        assert!(out.frozen);
        assert_eq!(p.mode, MoveMode::Fly);
        // Frozen mid-world: a double tap of Space toggles back.
        p.spawned = true;
        let tap = input(|i| i.jump_pressed = true);
        assert!(p.tick(&w, &tap, 10).frozen);
        assert!(p.tick(&w, &tap, 12).frozen);
        assert_eq!(p.mode, MoveMode::Walk);
    }

    #[test]
    fn unloaded_column_freezes() {
        let mut w = flat();
        w.unloaded.insert(IVec2::new(2, 0));
        let mut p = standing(&w, DVec3::new(0.5, 64.0, 0.5));
        assert!(!p.frozen);
        let d = run(&mut p, &w, &input(|i| i.forward = true), 40);
        // Walking toward the hole: frozen once the swept box reaches it.
        assert!(p.frozen);
        assert_eq!(d, DVec3::ZERO);
        assert_eq!(p.vel, DVec3::ZERO);
        assert!(p.feet.x < 2.0 - HALF_WIDTH);
        // Spawn waits for its column.
        let mut q = Player::new(DVec3::new(2.5, 100.0, 0.5));
        let out = q.tick(&w, &TickInput::default(), 0);
        assert!(out.frozen && !q.spawned);
        w.unloaded.clear();
        let out = q.tick(&w, &TickInput::default(), 1);
        assert!(out.snap && q.spawned);
        assert_eq!(q.feet.y, 64.0);
    }

    #[test]
    fn water_sink_swim_and_exit_hop() {
        let mut w = Fake::default();
        // A deep pool: water y 40..=63, stone around.
        for y in 40..=63 {
            w.floor(y, -6, 6, -6, 6, Block::Water);
        }
        let mut p = Player::new(DVec3::new(0.5, 55.0, 0.5));
        p.spawned = true;
        let d = run(&mut p, &w, &TickInput::default(), 60);
        assert!((d.y + 0.025).abs() < 1e-3, "sink {}", d.y);
        let d = run(&mut p, &w, &input(|i| i.jump = true), 40);
        // Stored velocity settles at +0.135; the per-tick move includes the
        // 0.04 added before it: 0.175.
        assert!((d.y - 0.175).abs() < 1e-3, "rise {}", d.y);
        assert!((p.vel.y - 0.135).abs() < 1e-3, "stored {}", p.vel.y);

        // Exit hop: swim at the surface into a 1-block ledge.
        let mut w = Fake::default();
        w.floor(62, -6, 12, -6, 6, Block::Stone);
        w.floor(63, -6, 3, -6, 6, Block::Water);
        w.floor(63, 4, 12, -6, 6, Block::Stone);
        let mut p = Player::new(DVec3::new(0.5, 63.0, 0.5));
        p.spawned = true;
        let go = input(|i| {
            i.forward = true;
            i.jump = true;
        });
        run(&mut p, &w, &go, 80);
        assert!(
            p.feet.x > 4.0 && p.feet.y >= 64.0,
            "climbed out: {}",
            p.feet
        );
    }
}
