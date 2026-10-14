use std::collections::HashSet;

use winit::event::ElementState;
use winit::keyboard::KeyCode;

/// Tracks which keys are currently held down.
#[derive(Default)]
pub struct Input {
    held: HashSet<KeyCode>,
}

impl Input {
    pub fn key(&mut self, code: KeyCode, state: ElementState) {
        match state {
            ElementState::Pressed => self.held.insert(code),
            ElementState::Released => self.held.remove(&code),
        };
    }

    pub fn held(&self, code: KeyCode) -> bool {
        self.held.contains(&code)
    }

    /// Forget everything, e.g. when the window loses focus and we'd miss the
    /// key-up events.
    pub fn clear(&mut self) {
        self.held.clear();
    }
}
