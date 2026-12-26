#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires count <= u32::MAX / 3, id < count,
    ensures r[0] == id as int * 3, r[1] == id as int * 3 + 1, r[2] == id as int * 3 + 2,
        r[2] < count as int * 3,
))]
pub fn original_face(id: u32, count: u32) -> [u32; 3] {
    assert!(count <= u32::MAX / 3 && id < count);
    [id * 3, id * 3 + 1, id * 3 + 2]
}
