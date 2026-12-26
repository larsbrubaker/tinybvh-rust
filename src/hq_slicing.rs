// BuildHQ scheduling controls are C++ compile-time constants. Keep them
// local to construction, outside the serialized BVHSettings record.
use crate::hq_tasks;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Preparation {
    prims: u32,
    maximum: u32,
}
impl Preparation {
    pub(crate) const DEFAULT: Self = Self::new(16384, 32);
    pub(crate) const SERIAL: Self = Self::new(1, 1);

    pub(crate) const fn new(prims: u32, maximum: u32) -> Self {
        assert!(prims > 0 && maximum > 0);
        Self { prims, maximum }
    }

    pub(crate) fn count(self, n: usize) -> usize {
        hq_tasks::tasks(n, 0, self.prims, self.maximum)
    }
}

/// Work partitioning for scheduled BuildHQ in both precisions.
/// Use with [crate::Bvh::build_hq_with_context] or
/// [crate::double::Bvh::build_hq_with_context].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HqSlicing {
    preparation: Preparation,
    threshold: u32,
    slice_prims: u32,
    slice_max: u32,
}

impl Default for HqSlicing {
    fn default() -> Self {
        Self::new(50_000, 8192, 32)
    }
}

impl HqSlicing {
    /// Set MT_HQ_BIN_THRESHOLD, MT_HQ_SLICE_PRIMS and MT_HQ_MAX_SLICES.
    /// The threshold is inclusive. Panics for zero sizes or a maximum
    /// that would overflow the three-axis job count.
    pub const fn new(threshold: u32, slice_prims: u32, slice_max: u32) -> Self {
        assert!(slice_prims > 0 && slice_max > 0 && slice_max <= u32::MAX / 3);
        Self {
            preparation: Preparation::DEFAULT,
            threshold,
            slice_prims,
            slice_max,
        }
    }

    /// Set MT_PREP_TASK_PRIMS and MT_PREP_MAX_TASKS. Both must be positive.
    pub const fn with_preparation(mut self, prims: u32, maximum: u32) -> Self {
        self.preparation = Preparation::new(prims, maximum);
        self
    }

    pub(crate) fn prep(self, n: usize) -> usize {
        self.preparation.count(n)
    }

    pub(crate) fn bins(self, n: usize) -> usize {
        hq_tasks::tasks(n, self.threshold, self.slice_prims, self.slice_max)
    }
}

#[test]
fn inclusive_threshold_and_task_caps() {
    let config = HqSlicing::new(12000, 5000, 9).with_preparation(7000, 5);
    for (n, prep, bins) in [
        (11999, 1, 1),
        (12000, 1, 2),
        (14000, 2, 2),
        (34999, 4, 6),
        (35000, 5, 7),
        (44999, 5, 8),
        (45000, 5, 9),
        (50011, 5, 9),
    ] {
        assert_eq!((config.prep(n), config.bins(n)), (prep, bins));
    }
    assert_eq!(HqSlicing::new(0, 1, 1).bins(50000), 1);
    assert_eq!(HqSlicing::new(0, 1, 257).bins(50000), 257);
}
