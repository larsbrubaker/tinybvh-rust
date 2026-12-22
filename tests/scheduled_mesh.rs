use std::{cell::RefCell, process::Command};
use tinybvh_rust::{BuildSettings, BvhContext, SahCosts};

thread_local! {
    static EVENTS: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

fn record(value: u32) {
    EVENTS.with_borrow_mut(|log| log.push(value));
}
fn inline(job: Box<dyn FnOnce() + Send>) {
    record(101);
    job();
}
fn barrier() {
    record(102);
}
fn reverse(n: u32, body: &(dyn Fn(u32) + Sync)) {
    record(n);
    for i in (0..n).rev() {
        record(i);
        body(i);
    }
}

fn read<const N: usize>(input: &mut &[u8]) -> [u8; N] {
    let (word, rest) = input.split_first_chunk().unwrap();
    *input = rest;
    *word
}

const COUNT: usize = 50_017;
const GROUPS: usize = 173;

macro_rules! cases {
    ($api:path, $f:ty, $i:ty, $stride:expr, $input:expr) => {{
        use $api as b;
        let vertices: Vec<b::Vec3> = (0..3 * GROUPS)
            .map(|j| {
                let (i, k) = (j / 3, j % 3);
                [
                    ((i % 19) * 4 + usize::from(k == 1)) as $f,
                    ((i / 19) * 3 + usize::from(k == 2)) as $f,
                    (i % 7) as $f / 8.,
                ]
            })
            .collect();
        let faces: Vec<[$i; 3]> = (0..COUNT)
            .map(|i| std::array::from_fn(|k| (3 * ((i * 31) % GROUPS) + k) as $i))
            .collect();
        let ctx = BvhContext {
            spawn: Some(&inline),
            barrier: Some(&barrier),
            parallel_for: Some(&reverse),
        };
        for mode in 0..3 {
            let n = if mode == 1 {
                3 * COUNT + 2
            } else {
                vertices.len()
            };
            let mut records = vec![0u8; n * $stride];
            for (j, record) in records.chunks_mut($stride).enumerate() {
                let v = if j >= 3 * COUNT {
                    [-12345., 0., 0.]
                } else if mode == 1 {
                    vertices[faces[j / 3][j % 3] as usize]
                } else {
                    vertices[j]
                };
                for (dst, x) in record.chunks_exact_mut(size_of::<$f>()).zip(v) {
                    dst.copy_from_slice(&x.to_ne_bytes());
                }
                let attr = $stride / 2;
                record[attr..attr + size_of::<$f>()]
                    .copy_from_slice(&(-12345. as $f).to_ne_bytes());
            }
            let slice = b::VertexSlice::new(&records, n, $stride).unwrap();
            for use_full_sweep in [false, true] {
                let case = format!("{} mode={mode} sweep={use_full_sweep}", stringify!($f));
                let settings = BuildSettings {
                    use_full_sweep,
                    costs: SahCosts {
                        traversal: 1.5,
                        intersection: 0.75,
                    },
                    simd: None,
                    ..Default::default()
                };
                let tree = if mode == 0 {
                    b::Bvh::build_scalar_indexed_with_context(&vertices, &faces, settings, &ctx)
                } else {
                    b::Bvh::build_scalar_strided_with_context(
                        slice,
                        (mode == 2).then_some(faces.as_slice()),
                        settings,
                        &ctx,
                    )
                };
                let events = EVENTS.take();
                assert_eq!(events.iter().filter(|&&e| e == 101).count(), 10, "{case}");
                assert_eq!(events.last(), Some(&102), "{case}");
                for event in events
                    .into_iter()
                    .chain([103, u32::from(tree.is_indexed())])
                {
                    assert_eq!(event, u32::from_ne_bytes(read($input)), "{case}");
                }
                let mut word = || <$i>::from_ne_bytes(read($input));
                assert_eq!(tree.nodes().len(), word() as usize, "{case}");
                assert_eq!(tree.nodes().len(), 2 * GROUPS, "{case}");
                for (i, node) in tree.nodes().iter().enumerate() {
                    if i == 1 {
                        continue;
                    }
                    for (k, v) in node.min.into_iter().chain(node.max).enumerate() {
                        assert_eq!(v.to_bits(), word(), "{case} node={i} bound={k}");
                    }
                    assert_eq!(node.left_first, word(), "{case} node={i} offset");
                    assert_eq!(node.tri_count, word(), "{case} node={i} count");
                }
                assert_eq!(tree.primitive_indices().len(), COUNT);
                let mut seen = vec![false; COUNT];
                for (slot, &id) in tree.primitive_indices().iter().enumerate() {
                    assert_eq!(id, word(), "{case} slot={slot}");
                    assert!(
                        !std::mem::replace(&mut seen[id as usize], true),
                        "{case} duplicate={id}"
                    );
                }
            }
        }
    }};
}

#[test]
fn scheduled_triangle_overloads_match_cpp() {
    let exe = format!("target/scheduled-mesh-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/scheduled_mesh.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let output = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut input = output.stdout.as_slice();
    cases!(tinybvh_rust, f32, u32, 32, &mut input);
    cases!(tinybvh_rust::double, f64, u64, 48, &mut input);
    assert!(input.is_empty());
}
