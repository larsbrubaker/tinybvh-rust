use std::{
    mem::{align_of, offset_of, size_of},
    process::Command,
};
use tinybvh_rust::{DobbNode, GpuNode};

fn take<const N: usize>(data: &mut &[u8]) -> [u8; N] {
    let (bytes, rest) = data.split_first_chunk().unwrap();
    *data = rest;
    *bytes
}

macro_rules! layout {
    ($data:expr, $ty:ty, $($field:ident),+) => {{
        let size = u32::from_ne_bytes(take($data)) as usize;
        let alignment = u32::from_ne_bytes(take($data)) as usize;
        let name = std::any::type_name::<$ty>();
        assert_eq!(size_of::<$ty>(), size, "{name} size");
        assert_eq!(align_of::<$ty>(), alignment, "{name} alignment");
        $(
            assert_eq!(
                offset_of!($ty, $field),
                u32::from_ne_bytes(take($data)) as usize,
                "{name}.{}", stringify!($field)
            );
        )+
    }};
}

macro_rules! binary {
    ($data:expr, $path:path, $f:ty, $i:ty) => {{
        use $path as b;
        type F = $f;
        type I = $i;
        let data = &mut *$data;
        layout!(data, b::Node, min, left_first, max, tri_count);
        layout!(
            data,
            b::VerboseNode,
            min,
            left,
            max,
            right,
            tri_count,
            first_tri,
            parent
        );
        layout!(
            data,
            b::WideNode<4>,
            min,
            first_tri,
            max,
            tri_count,
            child,
            child_count,
            reserved
        );
        layout!(
            data,
            b::WideNode<8>,
            min,
            first_tri,
            max,
            tri_count,
            child,
            child_count,
            reserved
        );
        let mut seed = 0x97a235u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as F - 8388608.) / 65536.
        };
        let mut n = b::Node::default();
        let mut v = b::VerboseNode::default();
        for i in 0..512 {
            for d in 0..3 {
                let (x, y) = (rnd(), rnd());
                n.min[d] = if i < 8 { -0. } else { x.min(y) };
                n.max[d] = if i < 8 { ((i >> d) & 1) as F } else { x.max(y) };
            }
            v.min = n.min;
            v.max = n.max;
            n.tri_count = [0, 1, I::MAX][i % 3];
            v.tri_count = n.tri_count;
            macro_rules! wide {
                ($m:literal) => {
                    b::WideNode {
                        min: n.min,
                        max: n.max,
                        first_tri: 0,
                        tri_count: n.tri_count,
                        child: [0; $m],
                        child_count: 0,
                        reserved: [0; 3],
                    }
                    .is_leaf()
                };
            }
            assert_eq!(
                [n.is_leaf(), v.is_leaf(), wide!(4), wide!(8)].map(u8::from),
                take(data)
            );
            assert_eq!(n.surface_area().to_ne_bytes(), take(data), "node {i}");
            assert_eq!(v.surface_area().to_ne_bytes(), take(data), "verbose {i}");
            for d in 0..3 {
                let (mut lo, mut hi) = (n.min, n.max);
                for x in [n.min[d], n.max[d], rnd(), F::NAN] {
                    lo[d] = x;
                    hi[d] = x;
                    assert_eq!(
                        [n.intersects_box(lo, n.max), n.intersects_box(n.min, hi)].map(u8::from),
                        take(data),
                        "node {i} axis {d} x={x}"
                    );
                }
            }
        }
    }};
}

#[test]
fn node_records() {
    let exe = format!("target/node-records-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/node_records.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let output = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(output.status.success());
    let data = &mut output.stdout.as_slice();
    binary!(data, tinybvh_rust, f32, u32);
    binary!(data, tinybvh_rust::double, f64, u64);
    layout!(data, GpuNode, lmin, left, lmax, right, rmin, tri_count, rmax, first_tri);
    for tri_count in [0, 1, 0x80000000, u32::MAX] {
        let node = GpuNode {
            tri_count,
            ..Default::default()
        };
        assert_eq!([u8::from(node.is_leaf())], take(data));
    }
    layout!(
        data,
        DobbNode,
        min,
        exponent,
        interior_mask,
        child_rotation,
        triangle_base,
        meta,
        lo,
        hi
    );
    for mask in 0..=255u8 {
        for inner in 0..=255u8 {
            let node = DobbNode {
                interior_mask: inner,
                meta: std::array::from_fn(|j| {
                    if mask & (1 << j) != 0 {
                        1 + ((inner as usize + j) % 255) as u8
                    } else {
                        0
                    }
                }),
                ..Default::default()
            };
            let actual = [node.occupied_mask(), node.leaf_mask()];
            assert_eq!(actual, take(data));
            assert_eq!(actual, [mask, mask & !inner]);
        }
    }
    assert!(data.is_empty());
}
