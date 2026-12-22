use crate::reload_policy::split_records;
use vstd::prelude::*;

verus! {

// Two consecutive cache reads, such as BVH nodes followed by primitive
// indices or embedded vertices followed by face indices. The second read
// succeeds exactly when both sections fit. No restriction on record
// counts or widths, even when their product or sum exceeds usize.
fn adjacent_sections(bytes: &[u8], a: usize, x: usize, b: usize, y: usize) {
    let len = bytes.len();
    let first = split_records(bytes, a, x);
    if let Some((head, rest)) = first {
        let second = split_records(rest, b, y);
        assert(second.is_some() == (a*x + b*y <= bytes@.len()));
        if let Some((middle, tail)) = second {
            assert(head@.len() + middle@.len() <= len);
            let cut = head.len() + middle.len();
            assert(cut == a*x + b*y);
            assert(middle@ =~= bytes@.subrange(a*x, cut as int));
            assert(tail@ =~= bytes@.skip(cut as int));
            assert(head@ + middle@ + tail@ =~= bytes@);
        }
    } else {
        assert(a*x + b*y > bytes@.len());
    }
}

// Every record in the accepted prefix can be addressed by ordinary
// machine arithmetic, including the one-past-end offset of the last.
fn record_at(bytes: &[u8], count: usize, width: usize, i: usize)
    requires i < count,
{
    if let Some((head, _)) = split_records(bytes, count, width) {
        assert((i+1)*width <= count*width) by(nonlinear_arith)
            requires i < count, width >= 0;
        let len = head.len();
        assert(i*width + width == (i+1)*width) by(nonlinear_arith);
        assert(i*width + width <= len);
        let offset = i * width;
        let end = offset + width;
        assert(end == (i+1)*width);
        assert(offset <= end <= head.len());
        assert(head@.subrange(offset as int, end as int)
            =~= bytes@.subrange(offset as int, end as int));
    }
}
}
