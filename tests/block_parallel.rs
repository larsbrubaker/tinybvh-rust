use std::process::Command;

macro_rules! cases {
    ($module:path, $float:ty, $index:ty) => {
        use $module as b;
        pub fn run<const M: usize>(input: &mut &[u8]) {
            for n in [1, 37, 513, 4097] {
                let mesh: Vec<b::Triangle> = (0..n)
                    .map(|i| {
                        let x = (i % 64) as $float;
                        let y = (i / 64) as $float;
                        let z = (i % 5) as $float / 4.;
                        [[x, y, z], [x + 0.5, y, z], [x, y + 0.5, z]]
                    })
                    .collect();
                let tree = b::Bvh::build_quick_with_threads(&mesh, 1);
                let wide = b::Mbvh::<M>::from_bvh(&tree, 0);
                let len = wide.nodes().len();
                let serial = wide.block_layout_with_threads(5, 3, 1);
                let mut bytes = (len as $index).to_ne_bytes().to_vec();
                for tasks in [0, 1, 2, 7, 512] {
                    let mut blocks = vec![91; len + 1];
                    let mut base = vec![92; len + 1];
                    let mut order = vec![93; len + 1];
                    let count =
                        wide.block_layout_parallel(tasks, 5, 3, &mut blocks, &mut base, &mut order);
                    if count == 0 {
                        assert!(blocks.iter().all(|&v| v == 91));
                        assert!(base.iter().all(|&v| v == 92));
                        assert!(order.iter().all(|&v| v == 93));
                    } else {
                        assert_eq!(&order[..count as usize], serial.order);
                        assert_eq!(&blocks[..len], serial.blocks);
                        for (i, node) in wide.nodes().iter().enumerate() {
                            assert_eq!(base[i], if node.is_leaf() { 92 } else { serial.base[i] });
                        }
                    }
                    bytes.extend(count.to_ne_bytes());
                    for value in blocks.into_iter().chain(base) {
                        bytes.extend(value.to_ne_bytes());
                    }
                    for id in order {
                        bytes.extend(id.to_ne_bytes());
                    }
                }
                let (cpp, rest) = input.split_at(bytes.len());
                if let Some(i) = cpp.iter().zip(&bytes).position(|(a, b)| a != b) {
                    panic!(
                        "{} M={M} triangles={n} byte={i} cpp={} rust={}",
                        stringify!($float),
                        cpp[i],
                        bytes[i]
                    );
                }
                *input = rest;
            }
        }
    };
}
mod single {
    cases!(tinybvh_rust, f32, u32);
}
mod double {
    cases!(tinybvh_rust::double, f64, u64);
}

#[test]
fn explicit_parallel_layout_preserves_scratch_and_reports_fallback() {
    let exe = format!("target/parallel-layout-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/block_parallel.cpp",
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
    let mut input = output.stdout.as_slice();
    single::run::<4>(&mut input);
    single::run::<8>(&mut input);
    double::run::<4>(&mut input);
    double::run::<8>(&mut input);
    assert!(input.is_empty());
}
