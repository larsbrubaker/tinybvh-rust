#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// Open two zero bits between each pair of the 21 coordinate bits. After
// the last mask, shifting by the axis places each bit in its Morton lane.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires x < 0x200000,
    ensures r & 0x1249_2492_4924_9249u64 == r,
        forall|b:u64| b < 21 ==> ((#[trigger] (r >> ((3*b) as u64))) & 1u64) == ((x >> b) & 1u64),
))]
pub(crate) fn spread(x: u64) -> u64 {
    let a = (x | (x << 32)) & 0x001f_0000_0000_ffff;
    let b = (a | (a << 16)) & 0x001f_0000_ff00_00ff;
    let c = (b | (b << 8)) & 0x100f_00f0_0f00_f00f;
    let d = (c | (c << 4)) & 0x10c3_0c30_c30c_30c3;
    let r = (d | (d << 2)) & 0x1249_2492_4924_9249;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(r & 0x1249_2492_4924_9249u64 == r) by(bit_vector)
            requires r == (d | (d << 2u64)) & 0x1249_2492_4924_9249u64;
        assert forall|i:u64| i < 21 implies
            ((#[trigger] (r >> ((3*i) as u64))) & 1u64) == ((x >> i) & 1u64) by {
            assert(((r >> ((3*i) as u64)) & 1u64) == ((x >> i) & 1u64)) by(bit_vector)
                requires x < 0x200000u64, i < 21u64,
                    a==(x | (x<<32u64))&0x001f_0000_0000_ffffu64,
                    b==(a | (a<<16u64))&0x001f_0000_ff00_00ffu64,
                    c==(b | (b<<8u64))&0x100f_00f0_0f00_f00fu64,
                    d==(c | (c<<4u64))&0x10c3_0c30_c30c_30c3u64,
                    r==(d | (d<<2u64))&0x1249_2492_4924_9249u64;
        }
    }
    r
}

// At a fixed radius, a left endpoint j updates its right candidate
// before pair j-radius can offer it a left candidate. The C++ loop
// visits pairs in descending order, so its visit number is count-1-j.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(count =>
    requires 2 <= n <= 32, 1 <= radius <= 8, radius < n,
    ensures count + radius == n, 1 <= count < 32,
))]
pub(crate) fn pairs(n: usize, radius: usize) -> usize {
    n - radius
}

#[cfg(verus_keep_ghost)]
verus! {
proof fn scan_order(n:int,radius:int,count:int,j:int)
    requires 2 <= n <= 32, 1 <= radius <= 8, radius < n,
        count + radius == n, 0 <= j < count,
    ensures j < j + radius < n,
        j >= radius ==> 0 <= count - 1 - j < count - 1 - (j - radius) < count,
{}
}

// The last delta in each worker's slice belongs to the parent. Only
// compare deltas between leaves of the current interval.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(cut =>
    requires 2 <= delta.len(),
    ensures 0 < cut < delta.len(),
        forall|i:int| 0 <= i < cut-1 ==> #[trigger] delta@[i] <= delta@[cut-1],
        forall|i:int| cut <= i < delta.len()-1 ==> #[trigger] delta@[i] < delta@[cut-1],
))]
pub(crate) fn boundary(delta: &[u64]) -> usize {
    let mut cut = 1usize;
    let mut largest = delta[0];
    let mut j = 1usize;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            1 <= cut <= j < delta.len(),
            largest == delta@[cut-1],
            forall|i:int| 0 <= i < cut-1 ==> #[trigger] delta@[i] <= largest,
            forall|i:int| cut <= i < j ==> #[trigger] delta@[i] < largest,
        decreases delta.len()-j,
    ))]
    while j < delta.len() - 1 {
        if delta[j] >= largest {
            cut = j + 1;
            largest = delta[j];
        }
        j += 1;
    }
    cut
}

#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(right =>
    requires l <= r < delta.len(), l > 0 || r+1 < delta.len(),
    ensures right == (l == 0 || (r+1 < delta.len() && delta@[r as int] < delta@[l-1])),
))]
pub(crate) fn towards_right(delta: &[u64], l: usize, r: usize) -> bool {
    l == 0 || (r + 1 < delta.len() && delta[r] < delta[l - 1])
}

#[cfg(verus_keep_ghost)]
verus! {
// A partial interval abutting the chosen cut always grows away from it.
// Consequently neither side can cross until its full list is ready.
proof fn isolated_children(delta:Seq<u64>,cut:int,l:int,r:int)
    requires
        0 < cut < delta.len(), 0 <= l <= r < delta.len(),
        forall|i:int| 0 <= i < cut-1 ==> #[trigger] delta[i] <= delta[cut-1],
        forall|i:int| cut <= i < delta.len()-1 ==> #[trigger] delta[i] < delta[cut-1],
    ensures
        r+1 == cut ==> ((l==0 || (r+1<delta.len() && delta[r]<delta[l-1])) == (l==0)),
        l == cut ==> ((l==0 || (r+1<delta.len() && delta[r]<delta[l-1])) == (r+1<delta.len())),
{}
}

// Move the right list and its free slots to follow the left list.
// copy_within permits the source and destination ranges to overlap.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires 0 < a <= cut < n, 0 < b <= n-cut, a <= 16, b <= 16,
    ensures r.0 == cut+b, r.0 <= n, r.1 == a+b, r.1 <= r.0, 2 <= r.1 <= 32,
))]
pub(crate) fn stitch(n: usize, cut: usize, a: usize, b: usize) -> (usize, usize) {
    debug_assert!(a <= cut && b <= n - cut);
    (cut + b, a + b)
}

// Reserve one worker for each nonempty child, even for a singleton
// separated from a large interval. Products fit in the widened type.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires 0 < cut < n, workers >= 2,
    ensures 1 <= r < workers, 1 <= workers-r < workers,
))]
pub(crate) fn left_workers(cut: usize, n: usize, workers: usize) -> usize {
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(cut * workers <= u128::MAX) by(nonlinear_arith)
            requires cut <= u64::MAX, workers <= u64::MAX;
    }
    let requested = (cut as u128 * workers as u128) / (n as u128);
    if requested == 0 {
        1
    } else if requested >= workers as u128 {
        workers - 1
    } else {
        requested as usize
    }
}

#[test]
fn rightmost_split_matches_bottom_up_walk() {
    // Exhaust short delta sequences including ties across nested ranges.
    for n in 2..=9usize {
        for mut pattern in 0..3usize.pow(n as u32 - 1) {
            let mut delta = vec![u64::MAX; n];
            for v in &mut delta[..n - 1] {
                *v = 1 + (pattern % 3) as u64;
                pattern /= 3;
            }
            let mut pending = vec![None; n - 1];
            let mut last = 0;
            for i in 0..n {
                let (mut l, mut r) = (i, i);
                while l > 0 || r + 1 < n {
                    let right = towards_right(&delta, l, r);
                    let cut = if right { r + 1 } else { l };
                    let Some(other) = pending[cut - 1].replace(if right { l } else { r }) else {
                        break;
                    };
                    if right {
                        r = other;
                    } else {
                        l = other;
                    }
                    last = cut;
                }
            }
            assert_eq!(boundary(&delta), last, "{delta:?}");
        }
    }
}
