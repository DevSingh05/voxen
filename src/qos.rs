//! Thread scheduling classes for the frame thread and the workers.
//!
//! On macOS a thread that sleeps most of each frame (vsync, or the bench's
//! 60 Hz pacing) at the default QoS is treated as background-ish work: it
//! lands on efficiency cores and the clocks drop, so a 0.6 ms frame takes
//! several ms (measured in the fly bench). Games mark their frame thread
//! user-interactive. Workers are throughput work and must not steal
//! performance cores from the frame: since Phase 5a bulk jobs run at utility
//! QoS and jobs someone waits for at the default class ([`set_worker_qos`]).

use crate::workers::Lane;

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

/// Marks the calling thread as background disk work (macOS
/// `QOS_CLASS_UTILITY`): the `voxen-io` thread. A no-op elsewhere.
pub fn set_io_thread_qos() {
    #[cfg(target_os = "macos")]
    {
        const QOS_CLASS_UTILITY: u32 = 0x11;
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        // SAFETY: plain FFI call on the current thread with valid constants.
        let rc = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) };
        if rc != 0 {
            log::warn!("could not set the I/O thread's QoS (error {rc})");
        }
    }
}

/// Which classes worker lanes run at (`VOXEN_WORKER_QOS`, read once).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerQosPolicy {
    /// Per lane (the default): interactive jobs at the default class, bulk
    /// at utility.
    PerLane,
    /// `VOXEN_WORKER_QOS=default`: every job at the default class.
    AllDefault,
    /// `VOXEN_WORKER_QOS=utility`: every job at utility (the first Phase 5a
    /// build).
    AllUtility,
}

impl WorkerQosPolicy {
    /// Parses a `VOXEN_WORKER_QOS` value; anything unknown is per lane.
    pub fn parse(v: Option<&str>) -> Self {
        match v {
            Some("default") => Self::AllDefault,
            Some("utility") => Self::AllUtility,
            _ => Self::PerLane,
        }
    }

    /// Whether a job in `lane` runs at utility.
    pub fn utility(self, lane: Lane) -> bool {
        match self {
            Self::PerLane => lane == Lane::Bulk,
            Self::AllDefault => false,
            Self::AllUtility => true,
        }
    }
}

/// The process-wide policy from `VOXEN_WORKER_QOS`.
pub fn worker_qos_policy() -> WorkerQosPolicy {
    static POLICY: std::sync::OnceLock<WorkerQosPolicy> = std::sync::OnceLock::new();
    *POLICY
        .get_or_init(|| WorkerQosPolicy::parse(std::env::var("VOXEN_WORKER_QOS").ok().as_deref()))
}

/// Sets the calling worker thread's class for a job in `lane` (macOS; a
/// no-op elsewhere). Bulk work runs at `QOS_CLASS_UTILITY` so it never
/// competes with the frame thread for a performance core: at the default
/// class, 16 workers busy with generation, light and meshing pushed the fly
/// bench's `frame_cpu` p99 to 3-6 ms in one Phase 5a run. But utility
/// threads starve as soon as anything else on the machine is busy (spawn
/// settle 3-11× slower, holes in view at 600 b/s under load), so the work
/// someone is waiting for (edits, terrain near and in view) runs at the
/// default class. See `docs/design/phase5a-lighting.md` §20.2.
pub fn set_worker_qos(lane: Lane) {
    #[cfg(target_os = "macos")]
    {
        const QOS_CLASS_DEFAULT: u32 = 0x15;
        const QOS_CLASS_UTILITY: u32 = 0x11;
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        let class = if worker_qos_policy().utility(lane) {
            QOS_CLASS_UTILITY
        } else {
            QOS_CLASS_DEFAULT
        };
        // SAFETY: plain FFI call on the current thread with valid constants.
        let rc = unsafe { pthread_set_qos_class_self_np(class, 0) };
        if rc != 0 {
            log::warn!("could not set a worker thread's QoS (error {rc})");
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = lane;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_parsing() {
        use WorkerQosPolicy::*;
        assert_eq!(WorkerQosPolicy::parse(None), PerLane);
        assert_eq!(WorkerQosPolicy::parse(Some("default")), AllDefault);
        assert_eq!(WorkerQosPolicy::parse(Some("utility")), AllUtility);
        assert!(PerLane.utility(Lane::Bulk) && !PerLane.utility(Lane::Interactive));
        assert!(!AllDefault.utility(Lane::Bulk) && AllUtility.utility(Lane::Interactive));
    }
}
