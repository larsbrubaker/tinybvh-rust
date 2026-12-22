#[path = "../examples/optimizer/report.rs"]
mod report;
#[path = "../examples/optimizer/scene.rs"]
mod scene;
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
    assert!(Command::new(&path)
        .args([input, &output])
        .status()
        .unwrap()
        .success());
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
    report.run(&mesh, |name, metrics, packed| {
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
    });
    assert_eq!(rows, 7);
    if std::env::var_os("TINYBVH_OPTIMIZER_ORACLE").is_some() {
        for bins in 16..=255 {
            let tree = scene::build(&mesh, settings, bins);
            let mean = scene::trace(&tree, &rays, fused).0;
            assert_eq!(mean.to_bits(), word(), "full sweep step {bins}");
        }
    }
    assert_eq!(words.len(), 0);
}
