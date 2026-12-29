//! A full binary tree with R references has at most R leaves and R-1
//! interior nodes. Slot zero holds its root and slot one is reserved.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    ensures r.is_some() <==> (refs <= u32::MAX / 2 && 2 <= used &&
        used % 2 == 0 && used as int + 2 <= 2 * refs as int),
        r.is_some() ==> r.unwrap() as int == used && r.unwrap() % 2 == 0 &&
            r.unwrap() as int + 1 < 2 * refs as int && used as int + 2 <= u32::MAX,
))]
pub fn child_pair(used: usize, refs: usize) -> Option<u32> {
    if refs > u32::MAX as usize / 2 || used < 2 || !used.is_multiple_of(2) || used / 2 >= refs {
        return None;
    }
    Some(used as u32)
}

#[test]
fn last_pair() {
    let max = u32::MAX as usize / 2;
    assert_eq!(child_pair(2, 2), Some(2));
    assert_eq!(child_pair(2 * max - 2, max), Some(u32::MAX - 3));
    for (n, r) in [
        (0, 1),
        (1, 2),
        (2, 1),
        (3, 4),
        (2 * max, max),
        (2, max + 1),
        (usize::MAX, usize::MAX),
    ] {
        assert_eq!(child_pair(n, r), None);
    }
}
