// Exercise conversion of identical binary caches in both implementations.
// Changing only the saved threading flag must control the receiver's hooks.
use super::{cpu, read, reverse, EVENTS};
use std::path::{Path, PathBuf};
use tinybvh_rust::{c_api::*, BvhContext, CpuKernel};

pub(super) fn sources(dir: &Path) -> Vec<PathBuf> {
    let mut paths = vec![];
    for flags in [BUILD_THREADED, 0] {
        macro_rules! write {
            ($handle:ident, $layout:ident, $f:ty) => {{
                let mesh: Vec<_> = (0..16384)
                    .map(|i| {
                        let x = (2 * (i % 128)) as $f;
                        let y = (2 * (i / 128)) as $f;
                        [[x, y, 0.], [x + 1., y, 0.], [x, y + 1., 0.]]
                    })
                    .collect();
                let mut h = $handle::new(Layout::$layout as i32).unwrap();
                h.set_settings(Settings {
                    flags,
                    ..Default::default()
                })
                .unwrap();
                h.build(&mesh, Quality::Quick).unwrap();
                let path = dir.join(format!("{}-{flags}", stringify!($layout)));
                h.save(&path).unwrap();
                paths.push(path);
            }};
        }
        write!(SingleHandle, Bvh, f32);
        write!(DoubleHandle, Double, f64);
    }
    // Repeated coordinates make the full sweep peel one primitive at a time.
    let mesh: Vec<_> = (0..50_000)
        .map(|i| {
            let x = ((i % 100) * 4) as f32;
            [[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]]
        })
        .collect();
    let mut h = SingleHandle::new(Layout::Bvh as i32).unwrap();
    h.set_settings(Settings {
        flags: BUILD_FULL_SWEEP | BUILD_THREADED | BUILD_KEEP_SPLITTING,
        ..Default::default()
    })
    .unwrap();
    h.build(&mesh, Quality::Default).unwrap();
    let path = dir.join("deep");
    h.save(&path).unwrap();
    paths.push(path);
    paths
}

fn hooks(input: &mut &[u8], layout: impl std::fmt::Debug, threaded: bool) {
    let mut expected = vec![];
    loop {
        let n = u32::from_ne_bytes(read(input));
        if n == u32::MAX {
            break;
        }
        expected.push(n);
    }
    assert_eq!(!expected.is_empty(), threaded, "{layout:?} reference");
    let actual = EVENTS.take();
    assert_eq!(actual.len(), expected.len(), "{layout:?} callback words");
    assert_eq!(actual, expected, "{layout:?}");
}

fn size<T>(input: &mut &[u8], data: &[T]) {
    assert_eq!(u32::from_ne_bytes(read(input)) as usize, size_of_val(data));
}

pub(super) fn compare(paths: &[PathBuf], input: &mut &[u8]) {
    let ctx = BvhContext {
        parallel_for: Some(&reverse),
        ..BvhContext::serial()
    };
    let (deep, paths) = paths.split_last().unwrap();
    let (pairs, remainder) = paths.as_chunks::<2>();
    assert!(remainder.is_empty());
    for (i, pair) in pairs.iter().enumerate() {
        let mut bytes = *input;
        let single = std::fs::read(&pair[0]).unwrap();
        let double = std::fs::read(&pair[1]).unwrap();
        for disk in [false, true] {
            bytes = *input;
            for layout in [
                Layout::Cpu4,
                Layout::Cpu8,
                Layout::Gpu4,
                Layout::Cw,
                Layout::Amd4,
                Layout::Amd8,
            ] {
                let mut h = SingleHandle::new_with_context(layout as i32, &ctx).unwrap();
                h.set_kernel(CpuKernel::Scalar);
                if disk {
                    h.load(&pair[0], None).unwrap();
                } else {
                    h.load_bytes("binary", &single, None).unwrap();
                }
                hooks(&mut bytes, layout, i == 0);
                for buffer in [Buffer::Nodes, Buffer::Triangles] {
                    if buffer == Buffer::Triangles && layout != Layout::Cw {
                        continue;
                    }
                    match h.buffer(buffer).unwrap() {
                        SingleBuffer::Packed(lines) => {
                            size(&mut bytes, lines);
                            cpu::packed(&mut bytes, lines, layout);
                        }
                        SingleBuffer::Blocks(blocks) => {
                            size(&mut bytes, blocks);
                            for (n, block) in blocks.iter().enumerate() {
                                let words =
                                    std::array::from_fn(|_| u32::from_ne_bytes(read(&mut bytes)));
                                assert_eq!(block, &words, "{layout:?} {buffer:?} block {n}");
                            }
                        }
                        _ => panic!("unexpected {layout:?} buffer"),
                    }
                }
            }
            let layout = Layout::Cpu4Double;
            let mut h = DoubleHandle::new_with_context(layout as i32, &ctx).unwrap();
            if disk {
                h.load(&pair[1], None).unwrap();
            } else {
                h.load_bytes("binary", &double, None).unwrap();
            }
            hooks(&mut bytes, layout, i == 0);
            let DoubleBuffer::Packed(lines) = h.buffer(Buffer::Nodes).unwrap() else {
                panic!()
            };
            size(&mut bytes, lines);
            for (n, line) in lines.iter().enumerate() {
                assert_eq!(line.0, read(&mut bytes), "double block {n}");
            }
        }
        wide(&single, &double, &ctx, i == 0, &mut bytes);
        let mut typed = *input;
        typed_packed(&single, &double, &ctx, i == 0, &mut typed);
        *input = bytes;
    }
    failure(deep, input);
}

fn failing_loop(n: u32, body: &(dyn Fn(u32) + Sync)) {
    super::event(n);
    for i in (0..n).rev() {
        body(i)
    }
}

fn rejected(input: &mut &[u8], code: Code) {
    assert_eq!(code as u32, u32::from_ne_bytes(read(input)));
    let n = input.iter().position(|&x| x == 0).unwrap();
    assert_eq!(last_error_bytes(), input[..n]);
    *input = &input[n + 1..];
}

fn failure(path: &Path, input: &mut &[u8]) {
    let ctx = BvhContext {
        parallel_for: Some(&failing_loop),
        ..BvhContext::serial()
    };
    let bytes = std::fs::read(path).unwrap();
    let typed = tinybvh_rust::CpuBvh::<4>::load_with_context(&bytes, &ctx).unwrap_err();
    assert_eq!(typed.kind(), std::io::ErrorKind::InvalidData);
    assert!(!EVENTS.take().is_empty());
    // With no loop the same binary takes the serial collapse path.
    let serial =
        tinybvh_rust::CpuBvh::<4>::load_with_context(&bytes, &BvhContext::serial()).unwrap();
    assert!(!serial.lines().is_empty());
    for layout in [Layout::Cpu4, Layout::Gpu4] {
        let mut record = *input;
        for disk in [false, true] {
            record = *input;
            let mut h = SingleHandle::new_with_context(layout as i32, &ctx).unwrap();
            let err = if disk {
                h.load(path, None)
            } else {
                h.load_bytes("deep", &bytes, None)
            }
            .unwrap_err();
            hooks(&mut record, layout, true);
            assert_eq!(err, Code::Fatal);
            rejected(&mut record, err);
            assert_eq!(h.layout_id(), 0);
            assert_eq!(h.layout_id(), i32::from_ne_bytes(read(&mut record)));
            rejected(&mut record, h.info().unwrap_err());
            rejected(&mut record, h.load(path, None).unwrap_err());
            assert!(EVENTS.take().is_empty());
        }
        *input = record;
    }
}

fn wide(single: &[u8], double: &[u8], ctx: &BvhContext<'_>, threaded: bool, input: &mut &[u8]) {
    macro_rules! verify {
        ($api:path, $width:literal, $index:ty, $data:ident) => {{
            use $api as api;
            let (tree, source) = api::Mbvh::<$width>::load_with_context($data, ctx).unwrap();
            assert_eq!(
                tree.nodes().len() as $index,
                <$index>::from_ne_bytes(read(input))
            );
            for node in tree.nodes() {
                for x in node.min {
                    assert_eq!(x.to_ne_bytes(), read(input));
                }
                assert_eq!(node.first_tri.to_ne_bytes(), read(input));
                for x in node.max {
                    assert_eq!(x.to_ne_bytes(), read(input));
                }
                assert_eq!(node.tri_count.to_ne_bytes(), read(input));
                for child in node.child {
                    assert_eq!(child.to_ne_bytes(), read(input));
                }
                assert_eq!(node.child_count.to_ne_bytes(), read(input));
            }
            for id in source.primitive_indices() {
                assert_eq!(id.to_ne_bytes(), read(input));
            }
            hooks(
                input,
                concat!(stringify!($data), " MBVH", stringify!($width)),
                threaded,
            );
        }};
    }
    verify!(tinybvh_rust, 4, u32, single);
    verify!(tinybvh_rust, 8, u32, single);
    verify!(tinybvh_rust::double, 4, u64, double);
    verify!(tinybvh_rust::double, 8, u64, double);
}

fn typed_packed(
    single: &[u8],
    double: &[u8],
    ctx: &BvhContext<'_>,
    threaded: bool,
    input: &mut &[u8],
) {
    use tinybvh_rust::{Amd4Bvh, Amd8Bvh, CpuBvh, CwBvh, Gpu4Bvh};
    macro_rules! load {
        ($ty:ty,$layout:ident,$data:ident) => {{
            let tree = <$ty>::load_with_context($data, ctx).unwrap();
            hooks(input, Layout::$layout, threaded);
            let mut cache = vec![];
            tree.save(&mut cache).unwrap();
            let restored = <$ty>::load_with_context(&cache, ctx).unwrap();
            assert!(
                EVENTS.take().is_empty(),
                "native cache triggered conversion"
            );
            restored
        }};
    }
    let four = load!(CpuBvh<4>, Cpu4, single);
    size(input, four.lines());
    cpu::packed(input, four.lines(), Layout::Cpu4);
    let eight = load!(CpuBvh<8>, Cpu8, single);
    size(input, eight.lines());
    cpu::packed(input, eight.lines(), Layout::Cpu8);
    fn blocks(input: &mut &[u8], data: &[[u32; 4]]) {
        size(input, data);
        for block in data {
            for word in block {
                assert_eq!(word.to_ne_bytes(), read(input));
            }
        }
    }
    let packed = load!(Gpu4Bvh, Gpu4, single);
    blocks(input, packed.blocks());
    let cw = load!(CwBvh, Cw, single);
    blocks(input, cw.node_blocks());
    blocks(input, cw.triangle_blocks());
    let packed = load!(Amd4Bvh, Amd4, single);
    blocks(input, packed.blocks());
    let packed = load!(Amd8Bvh, Amd8, single);
    blocks(input, packed.blocks());
    let dbl = load!(tinybvh_rust::double::CpuBvh<4>, Cpu4Double, double);
    size(input, dbl.lines());
    for line in dbl.lines() {
        assert_eq!(line.0, read(input));
    }
}
