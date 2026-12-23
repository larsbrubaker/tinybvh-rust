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

#[path = "c_packed.rs"]
mod cpu;
pub use cpu::packed;
