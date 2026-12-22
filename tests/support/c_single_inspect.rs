use super::super::{message, read};
use tinybvh_rust::c_api::*;

pub fn check(input: &mut &[u8], h: &SingleHandle<'_>) {
    compare(input, h, false, false);
}

pub fn check_fresh(input: &mut &[u8], h: &SingleHandle<'_>) {
    compare(input, h, true, false);
}

// Native loads copy existing file bytes, including any original padding.
pub fn check_loaded(input: &mut &[u8], h: &SingleHandle<'_>) {
    compare(input, h, false, true);
}

fn compare(input: &mut &[u8], h: &SingleHandle<'_>, fresh: bool, native_cache: bool) {
    super::super::inspect::check_info(input, h.info().unwrap(), fresh);
    let old = set_error_callback(None);
    for which in [Buffer::Nodes, Buffer::Triangles, Buffer::PrimIndices] {
        let code = i32::from_ne_bytes(read(input));
        let len = u64::from_ne_bytes(read(input));
        let data = match h.buffer(which) {
            Ok(data) => data,
            Err(err) => {
                assert_eq!(code, err as i32);
                assert_eq!(len, 0);
                message(input, &last_error());
                continue;
            }
        };
        assert_eq!(code, 0);
        assert_eq!(len, data.byte_len() as u64);
        match data {
            SingleBuffer::Nodes(nodes) => {
                for (i, n) in nodes.iter().enumerate() {
                    if i == 1 {
                        continue;
                    }
                    for field in n
                        .min
                        .map(f32::to_bits)
                        .into_iter()
                        .chain([n.left_first])
                        .chain(n.max.map(f32::to_bits))
                        .chain([n.tri_count])
                    {
                        assert_eq!(u32::from_ne_bytes(read(input)), field, "node {i}");
                    }
                }
            }
            SingleBuffer::Packed(lines) if native_cache => {
                for (i, line) in lines.iter().enumerate() {
                    assert_eq!(read::<64>(input), line.0, "loaded block {i}");
                }
            }
            SingleBuffer::Packed(lines) => {
                packed(input, lines, h.layout());
            }
            SingleBuffer::GpuNodes(_)
            | SingleBuffer::DobbNodes(_)
            | SingleBuffer::Vertices(_)
            | SingleBuffer::Blocks(_) => panic!("unexpected device buffer in CPU tree"),
            SingleBuffer::PrimIndices(ids) => {
                for &id in ids {
                    assert_eq!(u32::from_ne_bytes(read(input)), id);
                }
            }
        }
    }
    set_error_callback(old);
}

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
