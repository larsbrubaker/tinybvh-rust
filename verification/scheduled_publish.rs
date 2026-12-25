use crate::spawn_rules::publish;
use vstd::prelude::*;

verus! {

// Expose the production copy's effect on any individual destination slot.
fn write_span<T: Copy>(out: &mut [T], base: usize, ids: &[T])
    requires base + ids@.len() <= old(out)@.len(),
    ensures
        final(out)@.len() == old(out)@.len(),
        forall|i: int| 0 <= i < old(out)@.len() ==>
            #[trigger] final(out)@[i] ==
                (if base <= i < base + ids@.len() { ids@[i - base] } else { old(out)@[i] }),
{
    publish(out, base, ids);
    assert forall|i: int| 0 <= i < old(out)@.len() implies
        #[trigger] out@[i] ==
            (if base <= i < base + ids@.len() { ids@[i - base] } else { old(out)@[i] }) by {
        if i < base {
            assert(old(out)@.take(base as int)[i] == old(out)@[i]);
        } else if i < base + ids@.len() {
            assert((old(out)@.take(base as int) + ids@)[i] == ids@[i - base]);
        } else {
            let end = base as int + ids@.len();
            assert(old(out)@.skip(end)[i - end] == old(out)@[i]);
        }
    }
}

// Group::task holds the output lock for one publication. Given two
// in-bounds disjoint spans, either lock acquisition order must produce
// identical output, including any gap and the untouched prefix and tail.
fn disjoint_publications<T: Copy>(
    forward: &mut [T], reverse: &mut [T],
    a: usize, left: &[T], b: usize, right: &[T],
)
    requires
        old(forward)@ == old(reverse)@,
        a + left@.len() <= b,
        b + right@.len() <= old(forward)@.len(),
    ensures final(forward)@ == final(reverse)@,
{
    write_span(forward, a, left);
    write_span(forward, b, right);
    write_span(reverse, b, right);
    write_span(reverse, a, left);
    assert(forward@ =~= reverse@);
}
}
