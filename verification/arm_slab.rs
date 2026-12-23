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
