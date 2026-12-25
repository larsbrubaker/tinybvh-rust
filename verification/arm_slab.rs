// One lane after the fused plane calculations in tiny_bvh_arm_{float,double}.h.
// Integers rank the ordered values, including both infinities. Both zero signs
// rank at zero. A NaN has no rank and carries an arbitrary ignored integer.
// This proves the comparison decision, not the preceding floating-point math.
use vstd::prelude::*;

verus! {

struct Value {
    rank: int,
    unordered: bool,
}

spec fn le(a: Value, b: Value) -> bool {
    !a.unordered && !b.unordered && a.rank <= b.rank
}

// ARM FMAX/FMIN propagate an unordered operand. Rust max/min choose
// the ordered operand when exactly one input is unordered.
spec fn extreme(a: Value, b: Value, maximum: bool, propagate: bool) -> Value {
    if a.unordered {
        if propagate { a } else { b }
    } else if b.unordered {
        if propagate { b } else { a }
    } else if (a.rank > b.rank) == maximum {
        a
    } else {
        b
    }
}

spec fn zero() -> Value {
    Value { rank: 0, unordered: false }
}

spec fn near(x: Value, y: Value, z: Value, p: bool) -> Value {
    extreme(extreme(x, y, true, p), extreme(z, zero(), true, p), true, p)
}

spec fn far(a: Value, b: Value, c: Value, limit: Value, p: bool) -> Value {
    extreme(extreme(a, b, false, p), extreme(c, limit, false, p), false, p)
}

// No premise that a slab is ordered or that the ray limit is positive.
// In particular, equal endpoints must remain admissible.
proof fn arm_slab(x: Value, y: Value, z: Value, a: Value, b: Value, c: Value, limit: Value)
    ensures
        le(near(x, y, z, true), far(a, b, c, limit, true)) <==>
        (le(x, a) && le(y, b) && le(z, c) && le(zero(), limit) &&
         le(near(x, y, z, false), far(a, b, c, limit, false))),
{
    let entry = near(x, y, z, true);
    let exit = far(a, b, c, limit, true);
    assert(entry.unordered == (x.unordered || y.unordered || z.unordered));
    assert(exit.unordered == (a.unordered || b.unordered || c.unordered || limit.unordered));
    if !entry.unordered && !exit.unordered {
        assert(entry == near(x, y, z, false));
        assert(exit == far(a, b, c, limit, false));
        assert(x.rank <= entry.rank && y.rank <= entry.rank && z.rank <= entry.rank && 0 <= entry.rank);
        assert(exit.rank <= a.rank && exit.rank <= b.rank && exit.rank <= c.rank && exit.rank <= limit.rank);
    }
}

}

// MINPD/MAXPD and MINPS/MAXPS return the second argument when unordered
// or equal. The x86 BVH4 tree of comparisons differs from the ARM one.
verus! {
spec fn x86_max(a: Value, b: Value) -> Value {
    if !a.unordered && !b.unordered && a.rank > b.rank { a } else { b }
}
spec fn x86_min(a: Value, b: Value) -> Value {
    if !a.unordered && !b.unordered && a.rank < b.rank { a } else { b }
}

// The generic kernel rejected unordered lanes explicitly. The specialized
// kernel packs an ordered <= comparison before consulting the permutation.
// Only ordered entries reach the stack, and a successful leaf update is
// strictly positive and below the previous ordered limit.
proof fn avx_slab(x: Value, y: Value, z: Value, a: Value, b: Value, c: Value,
                  limit: Value, updated: Value)
    requires le(zero(), limit), le(zero(), updated), le(updated, limit),
{
    let entry = x86_max(x86_max(zero(), x), x86_max(y, z));
    let exit = x86_min(x86_min(a, limit), x86_min(b, c));
    let reject = entry.unordered || exit.unordered || entry.rank > exit.rank;
    assert(le(entry, exit) == !reject);
    if le(entry, exit) {
        assert(!entry.unordered);
        assert(le(entry, updated) == !(entry.rank > updated.rank));
    }
    // When all faces are ordered, the ARM and x86 groupings agree on
    // the interval even with signed zeros and infinite endpoint ranks.
    if !x.unordered && !y.unordered && !z.unordered &&
       !a.unordered && !b.unordered && !c.unordered {
        assert(entry.rank == near(x, y, z, true).rank);
        assert(exit.rank == far(a, b, c, limit, true).rank);
    }
}
}
