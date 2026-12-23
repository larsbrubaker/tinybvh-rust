use super::read;
use tinybvh_rust::c_api::Layout;

// BVHTri4Leaf::SetData writes 160 of 192 bytes. Only exclude those final
// 32 bytes on actual leaves. Compare every child address, every interior
// byte and the full zeroed CPU8 null leaf, even if no child points to it.
pub fn packed(input: &mut &[u8], lines: &[tinybvh_rust::CacheLine], layout: Layout) {
    let width = if layout == Layout::Cpu4 { 4 } else { 8 };
    let end = lines.len() - if width == 8 { 3 } else { 0 };
    let mut used = vec![false; end];
    let mut lengths = vec![64; lines.len()];
    let mut todo = vec![0u32];
    while let Some(addr) = todo.pop() {
        let base = (addr & 0x1fff_ffff) as usize;
        let leaf = addr & (1 << 30) != 0;
        if width == 8 && leaf && base == end {
            continue;
        }
        let blocks = if leaf { 3 } else { width / 2 };
        for flag in &mut used[base..base + blocks] {
            assert!(!*flag);
            *flag = true;
        }
        if leaf {
            lengths[base + 2] = 32;
        } else {
            for slot in 0..width {
                let byte = 24 * width + slot * 4;
                let offset = byte % 64;
                let child = u32::from_ne_bytes(
                    lines[base + byte / 64].0[offset..offset + 4]
                        .try_into()
                        .unwrap(),
                );
                if child & (1 << 31) == 0 {
                    todo.push(child)
                }
            }
        }
    }
    assert!(used.into_iter().all(|x| x));
    for (i, (line, len)) in lines.iter().zip(lengths).enumerate() {
        let expected = read::<64>(input);
        assert_eq!(&expected[..len], &line.0[..len], "{layout:?} block {i}");
        assert!(line.0[len..].iter().all(|&x| x == 0));
    }
}
