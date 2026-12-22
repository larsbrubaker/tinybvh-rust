use crate::reload_policy::{gpu_node_slots, fragment_slots, node_slots};
use vstd::prelude::*;

verus! {

// BuildBonsaiHQ budgets floor(n/2) extra fragments. Scalar PrepareHQBuild
// retains one extra spare slot for odd input counts.
fn spatial_budget(n: usize)
    requires n <= usize::MAX / 3,
{
    let scalar = node_slots(n,false).unwrap();
    let simd = fragment_slots(n,n/2).unwrap();
    assert(simd + n % 2 == scalar);
    assert(scalar - 1 <= simd <= scalar);
}

// Any smaller realized split count fits within the presplit reservation.
fn presplit_capacity(n: usize, budget: usize, realized: usize)
    requires realized <= budget, n as int + budget <= usize::MAX / 2,
{
    let slots = fragment_slots(n,budget).unwrap();
    let used = node_slots(n + realized,true).unwrap();
    assert(used <= slots);
    assert(slots - used == 2 * (budget - realized));
}

// Each reachable binary interior consumes a distinct pair of source
// child slots. A leaf root still needs one packed record.
fn gpu_pool_covers_tree(used: usize, allocated: usize, interiors: usize)
    requires used <= allocated, 2 * (interiors as int) <= used,
{
    let compact = gpu_node_slots(used);
    let full = gpu_node_slots(allocated);
    assert(1 <= compact <= full);
    assert(interiors < compact);
}
}
