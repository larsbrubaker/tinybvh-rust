#[path="../src/partition.rs"]
mod partition;
use vstd::prelude::*;
verus! {
fn check_progress(start: u64, cut: u64, end: u64)
    requires start < cut < end,
{
    let counts = partition::split_counts(start, cut, end);
    assert(counts.is_some());
    let (l, r) = counts.unwrap();
    assert(l + r == end - start);
    assert(l < end - start && r < end - start);
}

fn check_sibling_ranges(start: usize, a: usize, b: usize, len: usize)
    requires 0 < start, start + len - 1 <= usize::MAX,
             0 < a, a+1 < b, b+1 < len,
{
    let first=partition::child_offset(start,a,len);
    let second=partition::child_offset(start,b,len);
    assert(first + 1 < second);
    assert(second + 1 < start + len - 1);
}

fn check_worker_progress(n:usize)
    requires n>=2,
{
    let (left,right)=partition::worker_split(n);
    assert(left+right==n);
    assert(0<left<n && 0<right<n);
}

fn forced_split_progress(n:usize, candidate:usize)
    requires n>=2, candidate<=n,
{
    let cut=partition::forced_cut(n,candidate);
    assert(0<cut<n);
    assert(0<n-cut<n);
    if candidate==n || candidate==0{
        assert(n-cut==cut || n-cut==cut+1);
    }
}
}
