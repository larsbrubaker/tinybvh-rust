// Chains have one continuing child and one leaf per level. A right turn
// first visits the left leaf and immediately pops the deferred right child.
use super::take;
use std::path::Path;
use tinybvh_rust::c_api::*;

const CASES: [(usize, usize, bool); 7] = [
    // Leading right turns, then left turns, and whether surface area is zero.
    (0, 127, false),
    (0, 128, false),
    (0, 129, false),
    (257, 0, false),
    (130, 128, false),
    (130, 129, false),
    (0, 129, true),
];

macro_rules! fixture {
    ($make:ident, $handle:ident, $layout:ident, $f:ty, $index:ty, $start:literal) => {
        fn $make(right: usize, left: usize, flat: bool) -> Vec<u8> {
            let depth = right + left;
            let mesh: Vec<_> = (0..=depth)
                .map(|i| {
                    let x = i as $f;
                    let y = if flat { 0. } else { 1. };
                    [[x, 0., 0.], [x + 1., 0., 0.], [x, y, 0.]]
                })
                .collect();
            let mut source = $handle::new(Layout::$layout as i32).unwrap();
            source
                .set_settings(Settings {
                    flags: 0,
                    optimize_iterations: 0,
                    ..Default::default()
                })
                .unwrap();
            source.build(&mesh, Quality::Quick).unwrap();
            assert_eq!(source.info().unwrap().node_count, 2 * (depth + 1) as u64);
            let mut image = source.save_bytes().unwrap();
            let width = size_of::<$index>();
            // Give each node the root's conservative bounds. All leaf and
            // interior contributions are then exactly one after normalization.
            let root = image[$start..$start + 8 * width].to_vec();
            let mut node = |i: usize, first: usize, count: $index| {
                let offset = $start + i * 8 * width;
                let bytes = &mut image[offset..offset + 8 * width];
                bytes.copy_from_slice(&root);
                bytes[3 * width..4 * width].copy_from_slice(&(first as $index).to_ne_bytes());
                bytes[7 * width..].copy_from_slice(&count.to_ne_bytes());
            };
            let mut parent = 0;
            for level in 0..depth {
                let first = 2 * level + 2;
                node(parent, first, 0);
                let turn = usize::from(level < right);
                node(first + 1 - turn, level, 1);
                parent = first + turn;
            }
            node(parent, depth, 1);
            image
        }
    };
}
fixture!(single, SingleHandle, Bvh, f32, u32, 408);
fixture!(double, DoubleHandle, Double, f64, u64, 476);

pub(super) fn write(dir: &Path) {
    for (i, (right, left, flat)) in CASES.into_iter().enumerate() {
        for (d, bytes) in [single(right, left, flat), double(right, left, flat)]
            .into_iter()
            .enumerate()
        {
            std::fs::write(dir.join(format!("chain-{i}-{d}")), bytes).unwrap();
        }
    }
}

fn status(input: &mut &[u8], result: Result<(), Code>) {
    assert_eq!(
        result.err().unwrap_or(Code::Success) as i32,
        i32::from_ne_bytes(take(input))
    );
    if result.is_err() {
        let n = input.iter().position(|&x| x == 0).unwrap();
        assert_eq!(last_error_bytes(), input[..n]);
        *input = &input[n + 1..];
    }
}

pub(super) fn check(dir: &Path, input: &mut &[u8], disk: bool) {
    for (i, (right, left, flat)) in CASES.into_iter().enumerate() {
        macro_rules! compare {
            ($d:literal, $handle:ident, $layout:ident, $api:path) => {{
                use $api as api;
                let path = dir.join(format!("chain-{i}-{}", $d));
                let bytes = std::fs::read(&path).unwrap();
                let tree = api::Bvh::load(&bytes).unwrap();
                assert_eq!(tree.depth() as usize, left + right);
                let expected = if flat {
                    0.
                } else {
                    (2 * (left + right) + 1) as f64
                };
                assert_eq!(tree.sah_cost() as f64, expected);
                let mut h = $handle::new(Layout::$layout as i32).unwrap();
                if disk {
                    h.load(path, None).unwrap();
                } else {
                    h.load_bytes("chain", &bytes, None).unwrap();
                }
                let cost = h.sah_cost();
                status(input, cost.map(drop));
                if let Ok(x) = cost {
                    assert_eq!(x.to_ne_bytes(), take(input));
                    assert_eq!(x, expected);
                }
                assert_eq!(cost.is_err(), left >= 129);
                // Read failures preserve the handle. Optimize must still attempt
                // verbose conversion even with zero configured iterations.
                assert_eq!(h.layout_id(), Layout::$layout as i32);
                assert!(h.info().is_ok());
                let result = h.optimize(0);
                status(input, result);
                assert_eq!(result.is_err(), left >= 129);
                assert_eq!(h.layout_id(), i32::from_ne_bytes(take(input)));
                status(input, h.info().map(drop));
                status(input, h.sah_cost().map(drop));
            }};
        }
        compare!(0, SingleHandle, Bvh, tinybvh_rust);
        compare!(1, DoubleHandle, Double, tinybvh_rust::double);
    }
}
