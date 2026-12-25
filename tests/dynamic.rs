use std::{
    io::{BufReader, Read},
    process::{Command, Stdio},
};

use tinybvh_rust::CpuKernel;
#[path = "support/kernels.rs"]
mod kernels;

mod double {
    use tinybvh_rust::double as b;
    type Float = f64;
    type Index = u64;
    include!("support/dynamic.rs");
}
mod single {
    use tinybvh_rust as b;
    type Float = f32;
    type Index = u32;
    include!("support/dynamic.rs");
}

#[test]
fn packed_refit_and_optimize() {
    compare(CpuKernel::Scalar);
    if cfg!(target_arch = "aarch64") {
        compare(CpuKernel::Neon);
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn x86_packed_kernels() {
    kernels::x86(compare);
}

fn compare(kernel: CpuKernel) {
    let exe = format!("target/dynamic-{}-{kernel:?}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(kernels::flags(kernel))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/dynamic.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let mut oracle = Command::new(&exe).stdout(Stdio::piped()).spawn().unwrap();
    let mut input = BufReader::new(oracle.stdout.take().unwrap());
    double::compare::<4>(&mut input, kernel);
    double::compare::<8>(&mut input, kernel);
    single::compare::<4>(&mut input, kernel);
    single::compare::<8>(&mut input, kernel);
    assert_eq!(input.read(&mut [0]).unwrap(), 0);
    let status = oracle.wait().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(status.success(), "{status}");
}

#[test]
fn updates_keep_settings_opacity_and_reusable_blocks() {
    use tinybvh_rust::{BuildSettings, Bvh, CpuBvh, DynamicCpuBvh, Ray, SahCosts};
    let original: Vec<_> = (0..32)
        .map(|i| {
            let x = i as f32;
            [[x, 0., 0.], [x + 0.75, 0., 0.], [x, 0.75, 0.]]
        })
        .collect();
    let mut moved = original.clone();
    for vertex in moved.as_flattened_mut() {
        vertex[2] += 1.;
    }
    let settings = BuildSettings {
        threads: 1,
        simd: None,
        costs: SahCosts {
            traversal: 1.5,
            intersection: 0.75,
        },
        ..Default::default()
    };
    let mut tree = DynamicCpuBvh::<4>::build(&original, settings);
    let buffer = tree.packed().lines().as_ptr();
    let mut original_bytes = Vec::new();
    tree.packed().save(&mut original_bytes).unwrap();
    tree.refit(&moved);
    assert_eq!(tree.packed().lines().as_ptr(), buffer);
    tree.refit(&original);
    let mut restored = Vec::new();
    tree.packed().save(&mut restored).unwrap();
    assert_eq!(original_bytes, restored);
    tree.set_opacity_micro_maps(&[0; 32], 1);
    tree.refit(&moved);
    tree.optimize(3, 8);
    let r = Ray::new([0.125, 0.125, 3.], [0., 0., -1.], 5.);
    assert!(!tree.packed().is_occluded(&r));
    // SetOpacityMicroMaps on BVH4_CPU leaves both source layers unchanged.
    assert!(tree.binary().is_occluded(&r));
    assert!(!tree
        .intermediates()
        .unwrap()
        .wide()
        .has_opacity_micro_maps());
    tree.set_opacity_micro_maps(&[], 0);
    let packed = tree.into_packed();
    let mut bytes = Vec::new();
    packed.save(&mut bytes).unwrap();
    let loaded = CpuBvh::<4>::load(&bytes).unwrap();
    assert_eq!(loaded.costs(), settings.costs);
    assert_eq!(loaded.lines(), packed.lines());
    let mut hit = r;
    loaded.intersect(&mut hit);
    assert_eq!((hit.hit.t, hit.hit.prim), (2., 0));
    let mut tree = DynamicCpuBvh::<8>::from_bvh(Bvh::build_quick(&original), 2);
    tree.refit(&moved);
    let mut hit = r;
    tree.packed().intersect(&mut hit);
    assert_eq!((hit.hit.t, hit.hit.prim), (2., 0));
}

#[test]
#[should_panic(expected = "rebuild spatial splits")]
fn spatial_layout_rejects_refit() {
    use tinybvh_rust::{BuildSettings, DynamicCpuBvh};
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]; 8];
    let mut tree = DynamicCpuBvh::<8>::build(
        &mesh,
        BuildSettings {
            simd: None,
            use_spatial_splits: true,
            ..Default::default()
        },
    );
    tree.refit(&mesh);
}
