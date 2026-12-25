// Scalar and AVX2 BVH8 shadow traversal. The mask is supplied after the slab tests,
// including the upstream treatment of unordered comparisons.
use vstd::prelude::*;

verus! {

// Lowest set bit identifies the first active byte. Removing it preserves
// all higher lanes and cannot expose any lower one.
spec fn selected(bits: u64, i: u32) -> bool {
    ((bits >> (i * 8)) & 1u64) != 0
}

fn next_lane(bits: u64, i: u32) -> (r: (usize, u64))
    requires bits != 0, bits & 0x0101010101010101u64 == bits, i < 8,
    ensures
        r.0 < 8, r.1 < bits, r.1 & 0x0101010101010101u64 == r.1,
        (selected(bits, i) == (r.0 == i || selected(r.1, i))),
        selected(r.1, i) ==> i > r.0,
{
    let p = bits.trailing_zeros();
    let (lane, rest) = crate::octant_sort::next_shadow_lane(bits);
    let changed = bits ^ rest;
    assert(changed != 0) by(bit_vector)
        requires bits != 0, rest == bits & ((bits - 1u64) as u64), changed == bits ^ rest;
    let q = changed.trailing_zeros();
    assert(((bits >> q) & 1u64) == 1 && q <= p) by(bit_vector)
        requires bits != 0, p < 64, q < 64, ((bits >> p) & 1u64) == 1,
            ((changed >> q) & 1u64) == 1, changed == bits ^ rest,
            rest == bits & ((bits - 1u64) as u64);
    assert(q == p);
    assert(p % 8 == 0) by(bit_vector)
        requires bits & 0x0101010101010101u64 == bits,
            p < 64, ((bits >> p) & 1u64) == 1;
    assert(lane < 8 && lane * 8 == p);
    assert(changed == 1u64 << p && rest < bits && rest & 0x0101010101010101u64 == rest)
        by(bit_vector)
        requires bits != 0, bits & 0x0101010101010101u64 == bits, p < 64,
            ((changed >> p) & 1u64) == 1, changed == bits ^ rest,
            rest == bits & ((bits - 1u64) as u64);
    let k = i * 8;
    assert(((rest >> k) & 1u64 != 0) == (((bits >> k) & 1u64 != 0) && k != p))
        by(bit_vector)
        requires p < 64, k < 64, ((bits >> p) & 1u64) == 1,
            bits ^ rest == 1u64 << p;
    if (rest >> k) & 1u64 != 0 {
        assert(i > lane);
    }
    (lane, rest)
}

// The opacity oracle makes one arbitrary leaf visible at a time.
// Show that draining the entire mask emits this lane exactly once
// if selected, even when every other lane is also set.
fn isolate(bits: u64, i: u32) -> (hits: u32)
    requires bits & 0x0101010101010101u64 == bits, i < 8,
    ensures hits == if selected(bits, i) { 1u32 } else { 0u32 },
{
    let mut pending = bits;
    let mut hits = 0u32;
    while pending != 0
        invariant
            i < 8,
            pending & 0x0101010101010101u64 == pending,
            hits + (if selected(pending, i) { 1int } else { 0int })
                == if selected(bits, i) { 1int } else { 0int },
        decreases pending,
    {
        let (lane, rest) = next_lane(pending, i);
        if lane == i as usize { hits += 1; }
        pending = rest;
    }
    assert((0u64 >> (i * 8)) & 1u64 == 0) by(bit_vector) requires i < 8;
    hits
}

// IsOccluded pushes the old candidate before advancing. Appending
// every active lane and popping the last is the same operation. Neither
// the mask iteration nor shadow traversal relies on ordered distances.
proof fn shadow(s: Seq<int>, lane: int)
    requires s.len() < 8, 0 <= lane < 8,
        forall|i:int| 0 <= i < s.len() ==> #[trigger] s[i] < lane,
        forall|i:int,j:int| 0 <= i < j < s.len() ==> #[trigger] s[i] < #[trigger] s[j],
    ensures
        s.push(lane).last() == lane,
        s.push(lane).drop_last() == s,
        forall|i:int,j:int| 0 <= i < j < s.push(lane).len()
            ==> #[trigger] s.push(lane)[i] < #[trigger] s.push(lane)[j],
{
    assert(s.push(lane).drop_last() =~= s);
    assert forall|i:int,j:int| 0 <= i < j < s.push(lane).len()
        implies #[trigger] s.push(lane)[i] < #[trigger] s.push(lane)[j] by {
        if j < s.len() { assert(s[i] < s[j]); }
        else { assert(s[i] < lane); }
    }
}

// Entry ranks model ordered tmin values only, including ties. Insertion
// scans from the top of the local stack down past every entry <= the new
// distance. Shadow traversal omits this scan and appends in lane order.
struct Entry {
    distance: int,
    lane: int,
}

spec fn before(a: Entry, b: Entry) -> bool {
    a.distance > b.distance || (a.distance == b.distance && a.lane > b.lane)
}

spec fn ordered(s: Seq<Entry>) -> bool {
    forall|i:int, j:int| #![auto] 0 <= i < j < s.len() ==> before(s[i], s[j])
}

proof fn cut(s: Seq<Entry>, e: Entry, end: int) -> (k: int)
    requires 0 <= end <= s.len(), ordered(s),
        forall|i:int| #![auto] 0 <= i < s.len() ==> s[i].lane < e.lane,
    ensures 0 <= k <= end,
        forall|i:int| #![auto] 0 <= i < k ==> before(s[i], e),
        forall|i:int| #![auto] k <= i < end ==> before(e, s[i]),
    decreases end,
{
    if end == 0 {
        0
    } else if s[end - 1].distance <= e.distance {
        let k = cut(s, e, end - 1);
        assert forall|i:int| #![auto] k <= i < end implies before(e, s[i]) by {
            if i == end - 1 { assert(s[i].lane < e.lane); }
        }
        k
    } else {
        assert forall|i:int| #![auto] 0 <= i < end implies before(s[i], e) by {
            if i < end - 1 { assert(before(s[i], s[end - 1])); }
        }
        end
    }
}

proof fn insert(s: Seq<Entry>, e: Entry) -> (out: Seq<Entry>)
    requires ordered(s), s.len() < 8,
        forall|i:int| #![auto] 0 <= i < s.len() ==> s[i].lane < e.lane,
    ensures ordered(out), out.len() == s.len() + 1,
        forall|v: Entry| #![auto] out.contains(v) <==> (s.contains(v) || e == v),
        forall|i:int| #![auto] 0 <= i < out.len() ==> out[i].lane <= e.lane,
        forall|i:int| #![auto] 0 <= i < out.len() - 1 && out[i].distance == out.last().distance
            ==> out.last().lane < out[i].lane,
{
    let k = cut(s, e, s.len() as int);
    let t = s.take(k).push(e) + s.skip(k);
    assert forall|i:int, j:int| #![auto] 0 <= i < j < t.len() implies before(t[i], t[j]) by {
        if i < k {
            if j < k { assert(before(s[i], s[j])); }
            else if j > k { assert(before(s[i], s[j-1])); }
        } else if i > k { assert(before(s[i-1], s[j-1])); }
    }
    assert forall|v:Entry| #![auto] t.contains(v) <==> (s.contains(v) || e == v) by {
        if t.contains(v) {
            let i = choose|i:int| 0 <= i < t.len() && t[i] == v;
            if i < k { assert(s[i] == v); }
            if i > k { assert(s[i-1] == v); }
        }
        if s.contains(v) {
            let i = choose|i:int| 0 <= i < s.len() && s[i] == v;
            if i < k { assert(t[i] == v); }
            else { assert(t[i+1] == v); }
        }
        assert(t[k] == e);
    }
    assert forall|i:int| #![auto] 0 <= i < t.len() implies t[i].lane <= e.lane by {
        if i < k { assert(s[i].lane < e.lane); }
        if i > k { assert(s[i-1].lane < e.lane); }
    }
    assert forall|i:int| #![auto] 0 <= i < t.len() - 1 && t[i].distance == t.last().distance
        implies t.last().lane < t[i].lane by {
        assert(before(t[i], t[t.len()-1]));
    }
    t
}
}
