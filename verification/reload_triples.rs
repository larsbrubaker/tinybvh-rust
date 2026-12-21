use crate::reload_policy::unindexed_count;
use vstd::prelude::*;

verus! {

// For every accepted primitive, all three vertex addresses fit usize
// and the last vertex immediately precedes the next triple's start.
fn addressed_triple(vertices:usize, declared:usize, over_indices:bool, id:usize) {
    let count = unindexed_count(vertices, declared, over_indices);
    if id < count {
        let first = 3 * id;
        let second = first + 1;
        let last = first + 2;
        let end = 3 * (id + 1);
        assert(first < second < last < vertices);
        assert(last + 1 == end <= vertices);
        assert(over_indices ==> id < declared);
    }
}

// Even an arbitrary number of complete spare triples cannot introduce
// extra primitives once the declared span is present.
fn spare_records(vertices:usize, declared:usize, extended:usize)
    requires 3 * declared <= vertices <= extended,
{
    let before = unindexed_count(vertices, declared, true);
    let after = unindexed_count(extended, declared, true);
    assert(before == declared && after == before);
}
}
