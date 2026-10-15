//! Keyboard, mouse buttons and wheel → per-tick actions.
//!
//! Held keys apply to every tick; press edges are latched until the next
//! tick consumes them ([`Input::take_tick_input`]), so a tap shorter than a
//! 50 ms tick is never lost. When a frame runs several ticks, the first one
//! takes the edges; when it runs none, they wait.

use std::collections::HashSet;

use winit::event::{ElementState, MouseButton, MouseScrollDelta};
use winit::keyboard::KeyCode;

use crate::sim::TickInput;
use crate::sim::raycast::Hit;

/// The key map (mirrored in README's controls table).
pub mod keys {
    use winit::keyboard::KeyCode;
    pub const FORWARD: KeyCode = KeyCode::KeyW;
    pub const BACK: KeyCode = KeyCode::KeyS;
    pub const LEFT: KeyCode = KeyCode::KeyA;
    pub const RIGHT: KeyCode = KeyCode::KeyD;
    /// Jump, swim up, fly up; double tap toggles fly.
    pub const JUMP: KeyCode = KeyCode::Space;
    /// Sneak, fly down.
    pub const SNEAK: KeyCode = KeyCode::ShiftLeft;
    pub const SPRINT: KeyCode = KeyCode::ControlLeft;
    /// ×10 fly speed (fly mode only).
    pub const TURBO: KeyCode = KeyCode::Tab;
    pub const TOGGLE_FLY: KeyCode = KeyCode::KeyF;
    pub const HIDE_HUD: KeyCode = KeyCode::F1;
    pub const DEBUG: KeyCode = KeyCode::F3;
    /// Time +1 hour (Shift: −1 hour).
    pub const TIME_SKIP: KeyCode = KeyCode::F6;
    /// Pause/run time.
    pub const TIME_PAUSE: KeyCode = KeyCode::F7;
    /// Ambient occlusion on/off.
    pub const TOGGLE_AO: KeyCode = KeyCode::F8;
    /// Fancy/fast leaves (remeshes in the background).
    pub const TOGGLE_LEAVES: KeyCode = KeyCode::F9;
    /// Brightness 0 → 0.5 → 1.
    pub const BRIGHTNESS: KeyCode = KeyCode::F10;
    /// Far-terrain LOD levels 3 → 4 → 0 → 1 → 2 → 3 (Phase 6a).
    pub const CYCLE_LOD: KeyCode = KeyCode::F4;
    pub const SLOTS: [KeyCode; 9] = [
        KeyCode::Digit1,
        KeyCode::Digit2,
        KeyCode::Digit3,
        KeyCode::Digit4,
        KeyCode::Digit5,
        KeyCode::Digit6,
        KeyCode::Digit7,
        KeyCode::Digit8,
        KeyCode::Digit9,
    ];
}

/// Logical pixels of trackpad scrolling per hotbar step; trackpads would
/// otherwise jump several slots per gesture.
pub const WHEEL_PIXELS_PER_STEP: f64 = 20.0;

/// Converts one wheel event into hotbar steps (+ = next slot, i.e. scrolling
/// down), carrying the pixel remainder `acc` between events. Line deltas
/// step at least once per event; pixel deltas (trackpads) accumulate.
pub fn wheel_steps(acc: f64, delta: MouseScrollDelta, scale_factor: f64) -> (i32, f64) {
    match delta {
        MouseScrollDelta::LineDelta(_, y) => {
            if y == 0.0 {
                return (0, acc);
            }
            let n = (y.abs().round() as i32).max(1);
            (-(y.signum() as i32) * n, acc)
        }
        MouseScrollDelta::PixelDelta(p) => {
            let acc = acc - p.y / scale_factor.max(1e-6);
            let steps = (acc / WHEEL_PIXELS_PER_STEP).trunc();
            (steps as i32, acc - steps * WHEEL_PIXELS_PER_STEP)
        }
    }
}

#[derive(Default)]
pub struct Input {
    held: HashSet<KeyCode>,
    /// Keys pressed since the last tick (latched).
    pressed: HashSet<KeyCode>,
    /// Left, right, middle.
    buttons: [bool; 3],
    wheel_steps: i32,
    wheel_px: f64,
}

impl Input {
    /// A key event. A press of a key that isn't held yet is an edge (OS key
    /// repeats arrive while it is held, so they aren't).
    pub fn key(&mut self, code: KeyCode, state: ElementState) {
        match state {
            ElementState::Pressed => {
                if self.held.insert(code) {
                    self.pressed.insert(code);
                }
            }
            ElementState::Released => {
                self.held.remove(&code);
            }
        }
    }

    pub fn button(&mut self, button: MouseButton, state: ElementState) {
        let i = match button {
            MouseButton::Left => 0,
            MouseButton::Right => 1,
            MouseButton::Middle => 2,
            _ => return,
        };
        self.buttons[i] = state == ElementState::Pressed;
    }

    pub fn wheel(&mut self, delta: MouseScrollDelta, scale_factor: f64) {
        let (steps, acc) = wheel_steps(self.wheel_px, delta, scale_factor);
        self.wheel_steps += steps;
        self.wheel_px = acc;
    }

    /// The input for one tick: held keys, plus the latched edges, which are
    /// cleared (the next tick of the same frame doesn't see them again).
    pub fn take_tick_input(&mut self, yaw: f32, pitch: f32, target: Option<Hit>) -> TickInput {
        let h = |k| self.held.contains(&k);
        let p = |k| self.pressed.contains(&k);
        let slot = keys::SLOTS
            .iter()
            .rposition(|&k| self.pressed.contains(&k))
            .map(|i| i as u8);
        let ti = TickInput {
            forward: h(keys::FORWARD),
            back: h(keys::BACK),
            left: h(keys::LEFT),
            right: h(keys::RIGHT),
            jump: h(keys::JUMP),
            sneak: h(keys::SNEAK),
            sprint: h(keys::SPRINT),
            turbo: h(keys::TURBO),
            forward_pressed: p(keys::FORWARD),
            jump_pressed: p(keys::JUMP),
            toggle_fly: p(keys::TOGGLE_FLY),
            break_held: self.buttons[0],
            place_held: self.buttons[1],
            slot,
            wheel: self.wheel_steps,
            yaw,
            pitch,
            target,
        };
        self.pressed.clear();
        self.wheel_steps = 0;
        ti
    }

    /// Forget everything, e.g. when the window loses focus and we'd miss the
    /// key-up events.
    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use winit::dpi::PhysicalPosition;

    #[test]
    fn line_deltas_step_at_least_once() {
        let line = |y| wheel_steps(0.0, MouseScrollDelta::LineDelta(0.0, y), 2.0).0;
        assert_eq!(line(-1.0), 1, "wheel down = next slot");
        assert_eq!(line(1.0), -1);
        assert_eq!(line(-0.2), 1);
        assert_eq!(line(3.0), -3);
        assert_eq!(line(0.0), 0);
    }

    #[test]
    fn pixel_deltas_accumulate() {
        let px = |acc, y| {
            wheel_steps(
                acc,
                MouseScrollDelta::PixelDelta(PhysicalPosition::new(0.0, y)),
                2.0,
            )
        };
        // 30 physical px at scale 2 = 15 logical: no step yet.
        let (s, acc) = px(0.0, -30.0);
        assert_eq!(s, 0);
        let (s, acc) = px(acc, -30.0);
        assert_eq!(s, 1, "30 logical px");
        assert!((acc - 10.0).abs() < 1e-9);
        let (s, _) = px(acc, 100.0);
        assert_eq!(s, -2, "back up by 50 logical: 10 - 50 = -40");
    }

    #[test]
    fn edges_are_latched_until_a_tick_takes_them() {
        let mut i = Input::default();
        i.key(KeyCode::Space, ElementState::Pressed);
        i.key(KeyCode::Space, ElementState::Released);
        i.key(KeyCode::Digit3, ElementState::Pressed);
        i.key(KeyCode::KeyW, ElementState::Pressed);
        i.key(KeyCode::KeyW, ElementState::Pressed); // OS repeat
        i.button(MouseButton::Left, ElementState::Pressed);
        i.wheel(MouseScrollDelta::LineDelta(0.0, -2.0), 1.0);
        let t = i.take_tick_input(0.5, -0.1, None);
        assert!(
            t.jump_pressed && !t.jump,
            "a tap within one tick still counts"
        );
        assert!(t.forward && t.forward_pressed && t.break_held);
        assert_eq!((t.slot, t.wheel, t.yaw), (Some(2), 2, 0.5));
        let t = i.take_tick_input(0.5, -0.1, None);
        assert!(!t.jump_pressed && !t.forward_pressed && t.slot.is_none() && t.wheel == 0);
        assert!(t.forward, "held keys stay");
        i.clear();
        assert!(!i.take_tick_input(0.0, 0.0, None).forward);
    }
}
