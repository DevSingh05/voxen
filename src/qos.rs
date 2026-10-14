//! Thread scheduling class for the frame thread.
//!
//! On macOS a thread that sleeps most of each frame (vsync, or the bench's
//! 60 Hz pacing) at the default QoS is treated as background-ish work: it
//! lands on efficiency cores and the clocks drop, so a 0.6 ms frame takes
//! several ms (measured in the fly bench). Games mark their frame thread
//! user-interactive. Workers stay at the default QoS on purpose: they are
//! throughput work and must not steal performance cores from the frame.

/// Marks the calling thread as latency-critical (macOS
/// `QOS_CLASS_USER_INTERACTIVE`). A no-op elsewhere.
pub fn set_frame_thread_qos() {
    #[cfg(target_os = "macos")]
    {
        // From <sys/qos.h>; libSystem is always linked, so no crate needed.
        const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        // SAFETY: plain FFI call on the current thread with valid constants.
        let rc = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) };
        if rc != 0 {
            log::warn!("could not raise the frame thread's QoS (error {rc})");
        }
    }
}
