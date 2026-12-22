use super::{message, read};
use tinybvh_rust::c_api::*;

pub fn check(input: &mut &[u8], h: &DoubleHandle<'_>) {
    compare(input, h, false);
}

pub fn check_fresh(input: &mut &[u8], h: &DoubleHandle<'_>) {
    compare(input, h, true);
}

fn compare(input: &mut &[u8], h: &DoubleHandle<'_>, fresh: bool) {
    check_info(input, h.info().unwrap(), fresh);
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
            DoubleBuffer::Nodes(nodes) => {
                for (i, n) in nodes.iter().enumerate() {
                    if i == 1 {
                        continue;
                    }
                    for field in n
                        .min
                        .map(f64::to_bits)
                        .into_iter()
                        .chain([n.left_first])
                        .chain(n.max.map(f64::to_bits))
                        .chain([n.tri_count])
                    {
                        assert_eq!(u64::from_ne_bytes(read(input)), field, "node {i}");
                    }
                }
            }
            DoubleBuffer::Packed(lines) => {
                for (i, line) in lines.iter().enumerate() {
                    assert_eq!(read::<64>(input), line.0, "packed block {i}");
                }
            }
            DoubleBuffer::PrimIndices(ids) => {
                for &id in ids {
                    assert_eq!(u64::from_ne_bytes(read(input)), id);
                }
            }
        }
    }
    set_error_callback(old);
}

pub(super) fn check_info(input: &mut &[u8], info: Info, fresh: bool) {
    for field in [info.layout, info.flags] {
        assert_eq!(u32::from_ne_bytes(read(input)), field, "{info:?}");
    }
    for field in [info.prim_count, info.index_count, info.node_count] {
        assert_eq!(u64::from_ne_bytes(read(input)), field, "{info:?}");
    }
    for f in info.aabb_min.into_iter().chain(info.aabb_max) {
        let bits = u64::from_ne_bytes(read(input));
        // BVHBase leaves both bound vectors uninitialized at construction.
        // Rust promises positive zero here. A failed reload can retain
        // meaningful bounds even with no primitives, so compare those too.
        if fresh {
            assert_eq!(f.to_bits(), 0, "{info:?}");
        } else {
            assert_eq!(bits, f.to_bits(), "{info:?}");
        }
    }
}
