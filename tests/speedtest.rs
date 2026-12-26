#[path = "../examples/speedtest/scene.rs"]
mod scene;
use std::{
    fs,
    io::{BufReader, Read},
    process::{Command, Stdio},
};
use tinybvh_rust::{BuildSettings, CpuKernel, SimdBuilder};
#[path = "support/kernels.rs"]
mod kernels;

#[test]
fn sponza_refit_and_ray_batches() {
    exercise(CpuKernel::Scalar);
    #[cfg(target_arch = "aarch64")]
    exercise(CpuKernel::Neon);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn x86_packed_kernels() {
    kernels::x86(exercise);
}

fn exercise(kernel: CpuKernel) {
    run(kernel, false);
}

#[test]
fn sponza_builder_reports() {
    let kernel = CpuKernel::native();
    run(kernel, true);
    if !cfg!(debug_assertions) && kernel != CpuKernel::Scalar {
        run(CpuKernel::Scalar, true);
    }
}

fn run(kernel: CpuKernel, builders: bool) {
    let src = fs::read_to_string("cpp-reference/examples/tiny_bvh_speedtest.cpp").unwrap();
    let defs = &src[src.find("#define SCRWIDTH").unwrap()..src.find("// GPU ray tracing").unwrap()];
    let view = &src
        [src.find("// setup view pyramid").unwrap()..src.find("// generate primary rays").unwrap()];
    let (_, batch) = src.split_once("// generate primary rays").unwrap();
    let (batch, _) = batch.split_once("//  T I N Y _ B V H   P E R F").unwrap();
    let tile = &batch[batch
        .find("for (int ty = 0; ty < SCRHEIGHT / 4; ty++)")
        .unwrap()..];
    let tile = tile.trim().strip_suffix('}').unwrap();
    let base = format!(
        "target/speedtest-{}-{kernel:?}-{builders}",
        std::process::id()
    );
    let camera = format!("{base}.inc");
    let section = |begin: &str, end: &str| {
        let start = src.find(begin).unwrap();
        &src[start..start + src[start..].find(end).unwrap()]
    };
    let rng = section("float uniform_rand()", "void PrepareTest()");
    let trace = section("#include <chrono>", "#ifdef DOUBLE_PRECISION_SUPPORT");
    let diffuse = section("refDist = new float[Nsmall]", "#ifdef BUILD_MIDPOINT");
    let shadow = section(
        "// estimate correct shadow ray epsilon",
        "#ifdef TRAVERSE_2WAY_ST",
    );
    let builds = section("#ifdef BUILD_MIDPOINT", "#if defined MADMAN_BUILD_FAST");
    let optimized = section(
        "#if defined TRAVERSE_OPTIMIZED_ST",
        "#ifdef TRAVERSE_8WAY_OPTIMIZED",
    );
    let optimize = !cfg!(debug_assertions) && kernel == CpuKernel::native();
    fs::write(&camera, format!("#if PART == 0\n{rng}\n{trace}\n#elif PART == 1\n{defs}\n{view}\n{tile}\n#elif PART == 2\n{diffuse}\n{shadow}\n#elif PART == 3\n{builds}\n#elif PART == 4\n{optimized}\n#endif\n")).unwrap();
    let include = format!(
        "-DSPEEDTEST_CAMERA=\"{}\"",
        fs::canonicalize(&camera).unwrap().display()
    );
    let status = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
        .args(optimize.then_some("-DSPEED_OPT"))
        .args(builders.then_some("-DSPEED_BUILD"))
        .args(kernels::flags(kernel))
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-Icpp-reference",
            &include,
            "tests/speedtest.cpp",
            "-o",
            &base,
        ])
        .status()
        .unwrap();
    fs::remove_file(camera).unwrap();
    assert!(status.success());
    let mut child = Command::new(&base).stdout(Stdio::piped()).spawn().unwrap();
    let mut input = BufReader::new(child.stdout.take().unwrap());
    let mut word = || {
        let mut buf = [0; 4];
        input.read_exact(&mut buf).unwrap();
        u32::from_ne_bytes(buf)
    };
    let fused = word() != 0;
    eprintln!("Sponza {kernel:?}, fused slabs = {fused}");
    let mesh = scene::sponza();
    let cfg = BuildSettings {
        simd: match kernel {
            CpuKernel::Neon | CpuKernel::Avx2 => SimdBuilder::native(),
            _ => None,
        },
        threads: 1,
        ..Default::default()
    };
    if builders {
        let mut reports = Vec::new();
        input.read_to_end(&mut reports).unwrap();
        for threads in [1, 4] {
            if threads > 1 && cfg!(debug_assertions) {
                break;
            }
            let settings = BuildSettings { threads, ..cfg };
            check_reports(&mesh, settings, fused, optimize, &reports);
        }
        assert!(child.wait().unwrap().success());
        fs::remove_file(base).unwrap();
        return;
    }
    let (tree, stats) = scene::refits(&mesh, cfg);
    for (_, _, sah) in stats {
        assert_eq!(word(), sah.to_bits());
    }
    assert_eq!(word(), 480 * 320 * 16);
    assert_eq!(word(), 480 * 320 * 2);
    let mut small = vec![];
    for (i, r) in scene::primary().enumerate() {
        for v in r.direction {
            assert_eq!(word(), v.to_bits(), "ray {i}");
        }
        if i % 8 == 0 {
            small.push(r);
        }
    }
    if kernel == CpuKernel::Scalar {
        let mut a = small[643];
        let mut b = a;
        assert_eq!(tree.intersect_mesh_with_fma(&mut a, false), 67);
        assert_eq!(tree.intersect_mesh_with_fma(&mut b, true), 62);
        assert_eq!(a.hit, b.hit);
    }
    let costs = tree.intersect_mesh_batch_with_fma(&mut small, 4, fused);
    for (i, r) in small.iter().enumerate() {
        for value in [
            costs[i] as u32,
            r.hit.t.to_bits(),
            r.hit.u.to_bits(),
            r.hit.v.to_bits(),
            r.hit.prim,
        ] {
            assert_eq!(word(), value, "small ray {i}");
        }
    }
    let reverse = match word() {
        1 => false,
        3 => true,
        n => panic!("unsupported argument order {n}"),
    };
    let batches = scene::Batches::from_hits(&mesh, small, reverse);
    for (kind, batch) in [("diffuse", &batches.diffuse), ("shadow", &batches.shadow)] {
        for (view, rays) in batch.iter().enumerate() {
            for (i, r) in rays.iter().enumerate() {
                for v in r.origin.into_iter().chain(r.direction).chain([r.hit.t]) {
                    assert_eq!(word(), v.to_bits(), "{kind} view {view} ray {i}");
                }
            }
        }
    }
    scene::reference(&tree, 4, fused, |layout| {
        compare(&mut input, layout, &batches, false)
    });
    drop(tree);
    {
        let double = batches.widen();
        scene::double_precision(&mesh, 4, kernel, |layout, sah| {
            let mut data = [0; 8];
            input.read_exact(&mut data).unwrap();
            assert_eq!(
                u64::from_ne_bytes(data),
                sah.to_bits(),
                "{} SAH",
                layout.name
            );
            compare(&mut input, layout, &double, true);
        });
    }
    scene::spatial(
        &mesh,
        BuildSettings { threads: 4, ..cfg },
        kernel,
        fused,
        |layout| compare(&mut input, layout, &batches, true),
    );
    if optimize {
        scene::optimized_eight(&mesh, cfg, kernel, |layout| {
            compare(&mut input, layout, &batches, true)
        });
    }
    assert_eq!(input.read(&mut [0]).unwrap(), 0);
    let status = child.wait().unwrap();
    fs::remove_file(base).unwrap();
    assert!(status.success());
}

fn check_reports(
    mesh: &[tinybvh_rust::Triangle],
    cfg: BuildSettings,
    fused: bool,
    optimize: bool,
    mut data: &[u8],
) {
    let mut word = || {
        let mut bytes = [0; 4];
        data.read_exact(&mut bytes).unwrap();
        u32::from_ne_bytes(bytes)
    };
    scene::builders::compare(mesh, cfg, fused, |r| {
        eprintln!("{} built in {:?}", r.name, r.time);
        assert_eq!(word() as usize, r.nodes, "{} nodes", r.name);
        let mut bytes = [0; 8];
        for part in bytes.chunks_exact_mut(4) {
            part.copy_from_slice(&word().to_ne_bytes());
        }
        assert_eq!(u64::from_ne_bytes(bytes), r.sah.to_bits(), "{} SAH", r.name);
        for (key, value) in [("EPO", r.epo), ("cost", r.cost)] {
            if let Some(x) = value {
                assert_eq!(word(), x.to_bits(), "{} {key}", r.name);
            }
        }
    });
    if optimize {
        scene::builders::optimize(mesh, cfg, fused, |r| {
            eprintln!("{} optimized in {:?}", r.name, r.time);
            assert_eq!(word(), r.nodes, "{} optimized nodes", r.name);
            assert_eq!(word(), r.before.to_bits(), "{} initial SAH", r.name);
            assert_eq!(word(), r.after.to_bits(), "{} optimized SAH", r.name);
            assert_eq!(word(), r.cost.to_bits(), "{} optimized cost", r.name);
        });
    }
    assert!(data.is_empty());
}

trait Record: Copy {
    fn check(&self, input: &mut impl Read, cost: i32, name: &str, view: usize, i: usize);
}
macro_rules! record {
    ($ray:ty,$width:literal) => {
        impl Record for $ray {
            fn check(&self, input: &mut impl Read, cost: i32, name: &str, view: usize, i: usize) {
                let mut record = [0u8; 4 + 4 * $width];
                input.read_exact(&mut record).unwrap();
                assert_eq!(
                    record[..4],
                    cost.to_ne_bytes(),
                    "{name} view {view} ray {i} cost"
                );
                for (k, value) in [
                    self.hit.t.to_ne_bytes(),
                    self.hit.u.to_ne_bytes(),
                    self.hit.v.to_ne_bytes(),
                    self.hit.prim.to_ne_bytes(),
                ]
                .iter()
                .enumerate()
                {
                    let start = 4 + k * $width;
                    assert_eq!(
                        &record[start..start + $width],
                        value,
                        "{name} view {view} ray {i} field {k}"
                    );
                }
            }
        }
    };
}
record!(tinybvh_rust::Ray, 4);
record!(tinybvh_rust::double::Ray, 8);

fn compare<R: Record>(
    input: &mut impl Read,
    layout: scene::Layout<'_, R>,
    batches: &scene::Batches<R>,
    include_primary: bool,
) {
    let primary = include_primary.then_some(&batches.primary);
    for (view, source) in primary
        .into_iter()
        .map(|r| (3, r))
        .chain(batches.diffuse.iter().enumerate())
    {
        let mut rays = source.clone();
        let costs = (layout.intersect)(&mut rays);
        assert_eq!(costs.len(), rays.len());
        for (i, (r, cost)) in rays.iter().zip(costs).enumerate() {
            r.check(input, cost, layout.name, view, i);
        }
    }
    for (view, source) in batches.shadow.iter().enumerate() {
        let flags = (layout.occlude)(source);
        assert_eq!(flags.len(), source.len());
        let mut expected = vec![0; source.len()];
        input.read_exact(&mut expected).unwrap();
        for (i, (flag, value)) in flags.into_iter().zip(expected).enumerate() {
            assert_eq!(
                value,
                u8::from(flag),
                "{} shadow view {view} ray {i}",
                layout.name
            );
        }
    }
}
