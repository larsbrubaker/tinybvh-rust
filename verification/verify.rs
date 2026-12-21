#[path="../src/partition.rs"]
mod partition;
use vstd::prelude::*;
verus! {
fn check_progress(start: u32, cut: u32, end: u32)
    requires start < cut < end,
{
    let counts = partition::split_counts(start, cut, end);
    assert(counts.is_some());
    let (l, r) = counts.unwrap();
    assert(l + r == end - start);
    assert(l < end - start && r < end - start);
}
}
