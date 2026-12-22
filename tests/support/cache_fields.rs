// For the C++ host object, restrict
// comparisons to named fields, excluding address values and uninitialized padding.
pub fn compare(a: &[u8], b: &[u8], w: usize, mode: &str) -> (usize, usize) {
    assert_eq!(a.len(), b.len());
    let base = 4 + w;
    let cpu = mode.starts_with("cpu");
    let size = match (w, cpu) {
        _ if mode == "cw" => 848,
        _ if matches!(mode, "gpu4" | "amd" | "amd8") => 832,
        (4, true) => 832,
        (_, true) => 1000,
        (4, false) => 400,
        _ => 464,
    };
    let verts = if w == 4 { 192 } else { 240 };
    let next = if w == 4 { 264 } else { 320 };
    let s = 12 + w;
    let flags = 120 + 5 * w;
    let mut ranges = vec![
        0..6,
        8..s - 3,
        s..s + 2,
        s + 4..s + 10,
        s + 12..s + 18,
        s + 20..s + 35,
        s + 36..s + 52,
        120..124,
        120 + w..flags + 1,
        flags + 4..flags + 9,
        flags + 12..flags + 16 + 6 * w + 4,
    ];
    if mode == "cw" {
        ranges.extend([208..216, 832..833, 836..844]);
    } else if matches!(mode, "gpu4" | "amd" | "amd8") {
        ranges.extend([200..208, 824..825]);
    } else if cpu {
        ranges.extend([size - 16..size - 15, size - 12..size - 4]);
    } else {
        ranges.extend([verts + 8..verts + 8 + 2 * w, next..next + 2 * w]);
    }
    for range in ranges {
        for i in range {
            assert_eq!(
                a[base + i],
                b[base + i],
                "width {w}, {mode}, object offset {i}"
            );
        }
    }
    (base, size)
}
