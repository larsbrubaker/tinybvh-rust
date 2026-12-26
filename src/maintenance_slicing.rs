// FitLeafs and Compact share the conversion task policy. Keep it local
// to each operation so cache settings and C-style handles are unaffected.
use crate::{fit_count, hq_tasks};

/// Per-operation C++ limits for binary triangle and bounds trees.
/// See [crate::Bvh::fit_leaves_with_slicing] and [crate::Bvh::compact_with_slicing].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaintenanceSlicing {
    minimum: u32,
    per_task: u32,
    maximum: u32,
    pub(crate) pending: usize,
}

impl Default for MaintenanceSlicing {
    fn default() -> Self {
        Self::new(8192, 4096, 32)
    }
}

impl MaintenanceSlicing {
    /// Set MT_CONVERT_MIN_NODES, MT_CONVERT_TASK_NODES and MT_CONVERT_MAX_TASKS.
    /// The minimum is inclusive. Panics for a zero divisor or cap, or if
    /// Compact's frontier capacity would overflow the reference u32 counter.
    pub const fn new(minimum: u32, per_task: u32, maximum: u32) -> Self {
        assert!(per_task > 0 && maximum > 0 && maximum <= u32::MAX / 128);
        Self {
            minimum,
            per_task,
            maximum,
            pending: fit_count::PENDING,
        }
    }

    /// Set MT_FIT_PENDING. A slice with more deferred nodes resolves them
    /// by scanning its marked range backwards. Zero always uses the scan.
    pub const fn with_pending(mut self, pending: u32) -> Self {
        self.pending = pending as usize;
        self
    }

    pub(crate) fn count(self, nodes: usize, enabled: bool) -> usize {
        if enabled {
            hq_tasks::tasks(nodes, self.minimum, self.per_task, self.maximum)
        } else {
            1
        }
    }
}

#[test]
fn threshold_quotient_and_cap() {
    let slicing = MaintenanceSlicing::new(8192, 1200, 7);
    for (n, expected) in [(8191, 1), (8192, 6), (8399, 6), (8400, 7), (usize::MAX, 7)] {
        assert_eq!(slicing.count(n, true), expected);
        assert_eq!(slicing.count(n, false), 1);
    }
    assert_eq!(MaintenanceSlicing::new(0, 10, 5).count(19, true), 1);
    assert_eq!(MaintenanceSlicing::new(0, 10, 5).count(20, true), 2);
}
