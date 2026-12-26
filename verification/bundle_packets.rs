use crate::partition::{bundle_lane, bundle_mask, remaining_packets};
use vstd::prelude::*;

verus! {

// The reference starts with the list 0..n/8. Every packet in that
// list has one bit and all unused high bits are clear, even for n=256.
fn initial_packets(n:usize, p:u32)
    requires 8 <= n <= 256, n % 8 == 0, p < 32,
{
    let bits = bundle_mask(n);
    let count = (n / 8) as u32;
    assert(1 <= count <= 32);
    assert(((bits & (1u32 << p)) != 0) == (p < count)) by(bit_vector)
        requires 1 <= count <= 32, p < 32,
            bits == (0xffffffffu32 >> ((32u32 - count) as u32));
    assert(((bits & (1u32 << p)) != 0) == (p < n / 8));
}

// Subsets from octant grouping address only original ray slots.
fn selected_ray(n:usize, selected:u32, p:u32, k:usize)
    requires 8 <= n <= 256, n % 8 == 0, p < 32, k < 8,
             selected & (1u32 << p) != 0,
{
    let mask = bundle_mask(n);
    let count = (n / 8) as u32;
    if selected & mask == selected {
        assert(p < count) by(bit_vector)
            requires 1 <= count <= 32, p < 32, selected & (1u32 << p) != 0,
                selected & mask == selected,
                mask == (0xffffffffu32 >> ((32u32 - count) as u32));
        let i = bundle_lane(p as usize,k);
        assert(i < n && i / 8 == p && i % 8 == k);
    }
}

// The inverse mapping covers every ray, including the last lane of
// packet 31. Division and remainder recover the original coordinates.
fn every_ray(n:usize, ray:usize)
    requires 8 <= n <= 256, n % 8 == 0, ray < n,
{
    let p = ray / 8;
    let k = ray % 8;
    assert(p < n / 8);
    let i = bundle_lane(p,k);
    assert(i == ray);
}

// Every iteration removes only the lowest occupied packet and shrinks
// the bitset strictly. All larger packet IDs keep their original bits.
fn packet_progress(bits:u32, lane:u32)
    requires bits!=0, lane<32,
{
    let p = bits.trailing_zeros();
    let rest = remaining_packets(bits);
    // Relate the packet selected by trailing_zeros to the bit cleared
    // by bits & (bits - 1). A different lower bit would contradict p.
    let changed = bits ^ rest;
    assert(changed != 0) by(bit_vector)
        requires bits!=0, rest==(bits & ((bits-1u32) as u32)), changed==bits ^ rest;
    let q = changed.trailing_zeros();
    assert(((bits >> q) & 1u32) == 1 && q <= p) by(bit_vector)
        requires bits!=0, p<32, q<32, ((bits>>p)&1u32)==1,
            ((changed >> q) & 1u32) == 1, rest==(bits & ((bits-1u32) as u32)), changed==bits ^ rest;
    assert(q==p);
    assert(changed==(1u32<<p)) by(bit_vector)
        requires bits!=0, p<32, ((changed >> p) & 1u32) == 1,
            rest==(bits & ((bits-1u32) as u32)), changed==bits ^ rest;
    assert(rest<bits && (rest & bits)==rest &&
        ((rest & (1u32<<lane))!=0) ==
            ((bits & (1u32<<lane))!=0 && (bits & (((1u32<<lane)-1u32) as u32))!=0)) by(bit_vector)
        requires bits!=0, lane<32, rest==(bits & ((bits-1u32) as u32));
}

// Once fallback and grouped packet masks are disjoint, no fallback
// ray can also be charged to a group, even after an instance transform
// that preserves packet and lane coordinates.
fn separate_ray_slots(loose:u32, grouped:u32, p:u32, q:u32, k:usize, j:usize)
    requires loose & grouped == 0, p < 32, q < 32, k < 8, j < 8,
             loose & (1u32 << p) != 0, grouped & (1u32 << q) != 0,
{
    if p == q {
        assert(false) by(bit_vector)
            requires loose & grouped == 0, p < 32,
                loose & (1u32 << p) != 0, grouped & (1u32 << p) != 0;
    }
    let i = bundle_lane(p as usize,k);
    let other = bundle_lane(q as usize,j);
    assert(i != other);
}

// A single classification step adds the current packet to exactly one
// mask and keeps the accumulated masks disjoint.
proof fn classify_packet(loose:u32, grouped:u32, p:u32, fallback:bool)
    requires p < 32, loose & grouped == 0,
        (loose | grouped) & (1u32 << p) == 0,
{
    let bit = 1u32 << p;
    let a = if fallback { loose | bit } else { loose };
    let b = if fallback { grouped } else { grouped | bit };
    assert((a & b) == 0 && (a | b) == ((loose | grouped) | bit)
        && ((a & bit) != 0) == fallback) by(bit_vector)
        requires p < 32, bit == 1u32 << p, loose & grouped == 0,
            (loose | grouped) & bit == 0,
            a == (if fallback { loose | bit } else { loose }),
            b == (if fallback { grouped } else { grouped | bit });
}

}
