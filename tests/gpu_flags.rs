use std::{fs, process::Command};
use tinybvh_rust::{BuildSettings, Bvh, DynamicGpuBvh, GpuBvh, Triangle};

#[test]
fn binary_gpu_base_properties() {
    #[cfg(target_arch = "x86_64")]
    let native = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let native = cfg!(target_arch = "aarch64");
    let exe = format!("target/gpu-flags-{}", std::process::id());
    let file = format!("{exe}.bin");
    let mut command = Command::new("c++");
    if native && cfg!(target_arch = "x86_64") {
        command.args(["-mavx2", "-mfma"]);
    } else if !native {
        command.arg("-DTINYBVH_NO_SIMD");
    }
    assert!(command
        .args([
            "-std=c++17",
            "-O2",
            "-pthread",
            "-ffp-contract=off",
            "-Icpp-reference",
            "tests/gpu_flags.cpp",
            "-o",
            &exe
        ])
        .status()
        .unwrap()
        .success());
    let out = Command::new(&exe).arg(&file).output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    fs::remove_file(exe).unwrap();
    fs::remove_file(file).unwrap();
    let (rows, tail) = out.stdout.as_chunks::<32>();
    assert!(tail.is_empty());
    let mut stream = rows
        .iter()
        .map(|b| std::array::from_fn::<_, 8, _>(|i| u32::from_ne_bytes(b.as_chunks::<4>().0[i])));
    macro_rules! check {
        ($g:expr) => {{
            let g = &$g;
            let flags = [
                g.cache_header(),
                g.is_refittable() as u32,
                g.is_rebuildable() as u32,
                g.may_have_holes() as u32,
                g.has_ordered_nodes() as u32,
                g.is_over_aabbs() as u32,
                g.is_over_indices() as u32,
                g.has_opacity_micro_maps() as u32,
            ];
            assert_eq!(flags, stream.next().unwrap(), "{}", stringify!($g));
        }};
    }
    let data = fs::read("cpp-reference/testdata/bunny.bin").unwrap();
    let all: Vec<Triangle> = data[4..]
        .as_chunks::<48>()
        .0
        .iter()
        .map(|t| {
            std::array::from_fn(|j| {
                std::array::from_fn(|k| f32::from_le_bytes(t.as_chunks::<4>().0[4 * j + k]))
            })
        })
        .collect();
    let cfg = BuildSettings {
        threads: 1,
        simd: None,
        ..Default::default()
    };
    for n in [1, 2, 127, 257] {
        let mesh = &all[..n];
        let faces: Vec<_> = (0..n as u32)
            .map(|i| [3 * i, 3 * i + 1, 3 * i + 2])
            .collect();
        let maps = vec![1; n];
        let mut source = Bvh::build_indexed_configured(mesh.as_flattened(), &faces, cfg);
        source.set_opacity_micro_maps(&maps, 1);
        let mut cache = vec![];
        source.save(&mut cache, true).unwrap();
        let mut external = DynamicGpuBvh::from_bvh(source, 1);
        check!(external.packed());
        check!(GpuBvh::load(&cache).unwrap());
        external.set_opacity_micro_maps(&[], 0);
        check!(external);
        external.optimize(1, 8);
        check!(external);
        let mut direct = DynamicGpuBvh::build(mesh, cfg);
        check!(direct);
        direct.set_opacity_micro_maps(&maps, 1);
        check!(direct);
        direct.optimize(1, 8);
        check!(direct.packed());
        let mut packed = direct.into_packed();
        packed.set_opacity_micro_maps(&[], 0);
        check!(packed);
        let mut hq = DynamicGpuBvh::build_indexed(
            mesh.as_flattened(),
            &faces,
            BuildSettings {
                use_spatial_splits: true,
                ..cfg
            },
        );
        check!(hq);
        cache.clear();
        hq.binary().save(&mut cache, true).unwrap();
        check!(GpuBvh::load(&cache).unwrap());
        hq.optimize(1, 8);
        check!(hq.into_packed());
        let boxes: Vec<_> = mesh.iter().map(|t| [t[0], t[0].map(|x| x + 1.)]).collect();
        let mut bounds = GpuBvh::build_aabb_configured(&boxes, cfg);
        check!(bounds);
        bounds.set_opacity_micro_maps(&maps, 1);
        check!(bounds);
        bounds.optimize(1, 8);
        check!(bounds);
    }
    if native {
        let mut large = DynamicGpuBvh::build(
            &all,
            BuildSettings {
                threads: 1,
                ..Default::default()
            },
        );
        check!(large);
        large.optimize(1, 8);
        check!(large);
    }
    assert!(stream.next().is_none());
}
