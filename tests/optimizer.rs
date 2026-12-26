#[path = "../examples/optimizer.rs"]
mod cli;
use cli::{report, scene};
use std::{fs, process::Command};
use tinybvh_rust::{BuildSettings, BvhContext, CpuKernel};

#[test]
fn optimizer_ray_sets_bin_sweep_and_reinsertion() {
    let src = fs::read_to_string("cpp-reference/examples/tiny_bvh_optimizer.cpp").unwrap();
    let path = format!("target/optimizer-{}", std::process::id());
    let header = format!("{path}.inc");
    let output = format!("{path}.bin");
    let mut sections = String::new();
    for (begin, end) in [
        ("Ray* rayset", "// RRS cost"),
        ("uint32_t splitSum", "float RRSTraceTimeCPU"),
        ("void AddMesh", "// BVH quality"),
        ("float bvhcost(", "float refsah"),
    ] {
        sections.push_str(&src[src.find(begin).unwrap()..src.find(end).unwrap()]);
    }
    fs::write(&header, sections).unwrap();
    let include = format!(
        "-DOPTIMIZER=\"{}\"",
        fs::canonicalize(&header).unwrap().display()
    );
    let mut compiler = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    if std::env::var_os("TINYBVH_OPTIMIZER_ASAN").is_some() {
        compiler.args(["-fsanitize=address", "-fno-omit-frame-pointer", "-g"]);
    }
    assert!(compiler
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-Icpp-reference",
            &include,
            "tests/optimizer.cpp",
            "-o",
            &path
        ])
        .status()
        .unwrap()
        .success());
    let input = "cpp-reference/testdata/suzanne.bin";
    let hploc = format!("{path}.hploc");
    let reference = [format!("{path}.stage1"), format!("{path}.stage2")];
    assert!(Command::new(&path)
        .args([input, &output, &reference[0], &reference[1], &hploc])
        .status()
        .unwrap()
        .success());
    check_saved_trees(&path, input, reference);
    if !cfg!(debug_assertions) {
        check_bistro(&path);
    }
    let bytes = fs::read(&output).unwrap();
    for file in [path, header, output] {
        fs::remove_file(file).unwrap();
    }
    let mut words = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| u32::from_ne_bytes(*v));
    let mut word = || words.next().unwrap();
    let reverse = word() != scene::random(&mut 0x123456, false)[0].to_bits();
    let fused = word() != 0;
    if let Some(file) = std::env::var_os("TINYBVH_OPTIMIZER_ORACLE") {
        let mut out = vec![u8::from(reverse), u8::from(fused)];
        out.extend_from_slice(&bytes[8..]);
        fs::write(file, out).unwrap();
    }
    let mesh = scene::read(input).unwrap();
    let settings = scene::settings(BuildSettings {
        simd: None,
        threads: 1,
        ..Default::default()
    });
    // Run alternating slices on separate threads in reverse order. The
    // reduction must still match the pinned C++ score for Suzanne.
    let interleave = |n: u32, body: &(dyn Fn(u32) + Sync)| {
        std::thread::scope(|scope| {
            scope.spawn(|| (0..n).rev().step_by(2).for_each(body));
            (0..n).rev().skip(1).step_by(2).for_each(body);
        });
    };
    let ctx = BvhContext {
        parallel_for: Some(&interleave),
        ..BvhContext::serial()
    };
    for interior in [true, false] {
        let rays =
            scene::representative(&mesh, settings, CpuKernel::Scalar, interior, 256, reverse)
                .unwrap();
        assert_eq!(rays.len(), 256);
        for (i, r) in rays.iter().enumerate() {
            for value in r.origin.into_iter().chain(r.direction) {
                assert_eq!(value.to_bits(), word(), "interior={interior} ray {i} {r:?}");
            }
        }
        for bins in [0, 16, 17, 67, 255] {
            let mut tree = scene::build(&mesh, settings, bins);
            for stage in 1..=if bins == 67 { 2 } else { 1 } {
                if stage == 2 {
                    tree = scene::proposal(&tree);
                }
                assert_eq!(tree.sah_cost().to_bits(), word(), "SAH bins={bins}");
                let expected_epo = word();
                if interior && bins == 67 {
                    assert_eq!(
                        tree.subtree_epo_cost_with_context(0, true, &ctx).to_bits(),
                        expected_epo,
                        "interleaved EPO stage={stage}"
                    );
                }
                assert_eq!(
                    tree.epo_cost().to_bits(),
                    expected_epo,
                    "EPO bins={bins}, stage={stage}"
                );
                let (rrs, hits, costs) = scene::trace(&tree, &rays, fused);
                let expected = word();
                for (i, (r, c)) in hits.iter().zip(costs).enumerate() {
                    let h = r.hit;
                    assert_eq!(
                        [
                            c as u32,
                            h.t.to_bits(),
                            h.u.to_bits(),
                            h.v.to_bits(),
                            h.prim
                        ],
                        std::array::from_fn(|_| word()),
                        "interior={interior} bins={bins} ray={i}"
                    );
                }
                assert_eq!(rrs.to_bits(), expected);
            }
        }
    }
    for use_full_sweep in [false, true] {
        let tree = tinybvh_rust::Bvh::build_configured(
            &mesh,
            BuildSettings {
                use_full_sweep,
                use_spatial_splits: false,
                presplit_factor: Some(0.3),
                ..settings
            },
        );
        let count = word() as usize;
        assert!(count > mesh.len());
        assert_eq!(tree.primitive_indices().len(), count);
        assert_eq!(
            tree.epo_cost().to_bits(),
            word(),
            "presplit EPO sweep={use_full_sweep}"
        );
    }
    let rays =
        scene::representative(&mesh, settings, CpuKernel::Scalar, false, 256, reverse).unwrap();
    let report = report::Report {
        rays: &rays,
        kernel: CpuKernel::Scalar,
        fused,
        epo: true,
        settings,
    };
    let mut rows = 0;
    let mut check = |name: &str,
                     metrics: [f32; 3],
                     packed: &tinybvh_rust::CpuBvh<'_, 8>,
                     word: &mut dyn FnMut() -> u32| {
        rows += 1;
        assert_eq!(
            metrics.map(f32::to_bits),
            std::array::from_fn(|_| word()),
            "{name}"
        );
        assert!(report.time(packed).is_finite());
        for (i, mut r) in rays.iter().copied().enumerate() {
            let cost = packed.intersect(&mut r);
            let h = r.hit;
            assert_eq!(
                [
                    cost as u32,
                    h.t.to_bits(),
                    h.u.to_bits(),
                    h.v.to_bits(),
                    h.prim
                ],
                std::array::from_fn(|_| word()),
                "{name} ray {i}"
            );
        }
    };
    report.run(&mesh, None, |n, m, p| check(n, m, p, &mut word));
    let raw = fs::read(&hploc).unwrap();
    fs::remove_file(hploc).unwrap();
    let mut imported = cli::hploc::load(&raw, &mesh, settings.costs).unwrap();
    assert_eq!(word() as usize, imported.nodes().len());
    for (i, node) in imported.nodes().iter().enumerate() {
        if i == 1 {
            continue;
        }
        for x in node.min {
            assert_eq!(word(), x.to_bits(), "minimum {i}");
        }
        assert_eq!(word(), node.left_first, "left {i}");
        for x in node.max {
            assert_eq!(word(), x.to_bits(), "maximum {i}");
        }
        assert_eq!(word(), node.tri_count, "count {i}");
    }
    for &id in imported.primitive_indices() {
        assert_eq!(word(), id);
    }
    report.row("hploc", &mut imported, true, |n, m, p| {
        check(n, m, p, &mut word)
    });
    assert_eq!(rows, 8);
    if std::env::var_os("TINYBVH_OPTIMIZER_ORACLE").is_some() {
        for bins in 16..=255 {
            let tree = scene::build(&mesh, settings, bins);
            let mean = scene::trace(&tree, &rays, fused).0;
            assert_eq!(mean.to_bits(), word(), "full sweep step {bins}");
        }
    }
    assert_eq!(words.len(), 0);
}

// At 256 forward-order rays, Suzanne improves at 8 bins and again on
// the first reinsertion. Exercise both CLI saves and the intervening reload.
fn check_saved_trees(prefix: &str, mesh: &str, reference: [String; 2]) {
    use tinybvh_rust::Bvh;
    let args = [
        "--mesh", mesh, "--scalar", "--rays", "256", "--prefix", prefix,
    ];
    for (stage, flags) in [["--max-bins", "8"], ["--iterations", "1"]]
        .into_iter()
        .enumerate()
    {
        cli::run(args.into_iter().chain(flags).map(String::from)).unwrap();
        let suffix = ["best", "optimized"][stage];
        let expected = fs::read(&reference[stage]).unwrap();
        let actual = fs::read(format!("{prefix}-{suffix}.bin")).unwrap();
        let cpp = Bvh::load(&expected).expect("C++ optimizer embedded geometry");
        let rust = Bvh::load(&actual).expect("Rust optimizer embedded geometry");
        // Native f32 cache header and BVHBuildSettings on the 64-bit ABI.
        // Exclude padding between booleans and words and all native pointers.
        assert_eq!(&expected[..8], &actual[..8]);
        for range in [16..18, 20..26, 28..34, 36..51, 52..68, 120..140, 200..208] {
            let bytes = 8 + range.start..8 + range.end;
            assert_eq!(
                &expected[bytes.clone()],
                &actual[bytes],
                "{suffix} object {range:?}"
            );
        }
        assert_eq!(cpp.nodes().len(), rust.nodes().len());
        for (i, (a, b)) in cpp.nodes().iter().zip(rust.nodes()).enumerate() {
            if i == 1 {
                continue;
            }
            assert_eq!(
                a.min.map(f32::to_bits),
                b.min.map(f32::to_bits),
                "{suffix} node {i}"
            );
            assert_eq!(
                a.max.map(f32::to_bits),
                b.max.map(f32::to_bits),
                "{suffix} node {i}"
            );
            assert_eq!(
                (a.left_first, a.tri_count),
                (b.left_first, b.tri_count),
                "{suffix} node {i}"
            );
        }
        assert_eq!(cpp.primitive_indices(), rust.primitive_indices());
        let geometry = 8 + 15_488 * 3 * 16;
        assert_eq!(expected.len(), actual.len());
        assert!(
            expected[expected.len() - geometry..] == actual[actual.len() - geometry..],
            "{suffix} vertex records"
        );
    }
    for path in reference {
        fs::remove_file(path).unwrap();
    }
    for name in ["best", "optimized"] {
        fs::remove_file(format!("{prefix}-{name}.bin")).unwrap();
    }
}

// Match both AddMesh calls, including the boundary between the two files.
fn check_bistro(exe: &str) {
    use std::io::Read;
    let first = "cpp-reference/testdata/bistro_ext_part1.bin";
    let second = "cpp-reference/testdata/bistro_ext_part2.bin";
    let path = format!("{exe}.bistro");
    assert!(Command::new(exe)
        .args([first, second, &path])
        .status()
        .unwrap()
        .success());
    let (mesh, records) = cli::input::load(first).unwrap();
    assert_eq!(mesh.len(), 2_837_209);
    assert_eq!(records.len(), 48 * mesh.len());
    let mut expected = fs::File::open(&path).unwrap();
    let mut chunk = vec![0u8; 48 * 4096];
    for (i, b) in records.chunks(chunk.len()).enumerate() {
        expected.read_exact(&mut chunk[..b.len()]).unwrap();
        assert!(chunk[..b.len()] == *b, "Bistro chunk {i}");
    }
    assert_eq!(expected.read(&mut [0]).unwrap(), 0);
    fs::remove_file(path).unwrap();
}
