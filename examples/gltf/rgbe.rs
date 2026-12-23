#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// stbi__hdr_load: 128 is a literal count. Only larger values encode runs.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r.is_some() == (code != 0 && (if code > 128 { code - 128 } else { code as int }) <= left),
        r.is_some() ==> 0 < r.unwrap().0 <= left,
        r.is_some() ==> r.unwrap().1 == (code > 128),
        r.is_some() ==> r.unwrap().0 + (if r.unwrap().1 {128int} else {0int}) == code,
))]
pub(super) fn packet(code: u8, left: usize) -> Option<(usize, bool)> {
    let repeat = code > 128;
    let count = if repeat { code - 128 } else { code } as usize;
    if count == 0 || count > left {
        return None;
    }
    Some((count, repeat))
}

// ldexp(1, e - 136) as binary32. Exponent zero means black. Below the
// smallest normal exponent (-126), set a single fraction bit instead.
#[cfg_attr(verus_keep_ghost, verus_spec(bits =>
    ensures
        e == 0 ==> bits == 0,
        0 < e < 10 ==> bits == (1u32 << (e + 13)),
        e >= 10 ==> bits == (((e - 9) as u32) << 23),
))]
pub(super) fn scale_bits(e: u8) -> u32 {
    match e {
        0 => 0,
        1..=9 => 1 << (e + 13),
        _ => u32::from(e - 9) << 23,
    }
}
