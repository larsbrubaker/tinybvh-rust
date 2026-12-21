use std::{io::Read, process::Command};
use tinybvh_rust::double::{Bvh, CpuBvh, Instance, Ray, Triangle, FAR};

#[path = "support/kernels.rs"]
mod kernels;
use tinybvh_rust::CpuKernel;

fn oracle(kernel: CpuKernel) -> Vec<u8> {
    let name = format!("target/c-double-{}", std::process::id());
    let object = format!("{name}.o");
    let records = format!("{name}.bin");
    assert!(
        Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args([
                "-std=c11",
                "-O2",
                "-ffp-contract=off",
                "-Icpp-reference",
                "-c",
                "tests/c_double.c",
                "-o",
                &object
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(kernels::flags(kernel))
            .args([
                "-std=c++17",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "cpp-reference/tiny_bvh_c.cpp",
                &object,
                "-o",
                &name
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(Command::new(&name)
        .arg(&records)
        .status()
        .unwrap()
        .success());
    let data = std::fs::read(&records).unwrap();
    for file in [name, object, records] {
        std::fs::remove_file(file).unwrap();
    }
    data
}

fn read<const N: usize>(data: &mut &[u8]) -> [u8; N] {
    let mut bytes = [0; N];
    data.read_exact(&mut bytes).unwrap();
    bytes
}

#[test]
fn c_api_double_instances_and_float_refit() {
    compare(CpuKernel::Scalar);
    #[cfg(target_arch = "aarch64")]
    compare(CpuKernel::Neon);
    #[cfg(target_arch = "x86_64")]
    kernels::x86(compare);
}

fn compare(kernel: CpuKernel) {
    let data = oracle(kernel);
    let mut input = data.as_slice();
    let mesh: Vec<Triangle> = (0..6000)
        .map(|_| {
            std::array::from_fn(|_| {
                std::array::from_fn(|_| f64::from(f32::from_ne_bytes(read(&mut input))))
            })
        })
        .collect();
    let binary = Bvh::build(&mesh);
    let mut wide = CpuBvh::<4>::build(&mesh, 1);
    wide.set_kernel(kernel);
    let translate = |y| {
        [
            1., 0., 0., 0., 0., 1., 0., y, 0., 0., 1., 0., 0., 0., 0., 1.,
        ]
    };
    let instances = [
        Instance::new(&binary, translate(1e6)),
        Instance::from_cpu4(&wide, translate(-1e6)),
    ];
    let top = Bvh::build_instances(&instances);
    let mut hits = [0; 4];
    for i in 0..12000 {
        let mut vector = || std::array::from_fn(|_| f64::from_ne_bytes(read(&mut input)));
        let mut ray = Ray::new(vector(), vector(), FAR);
        let (shadow, cost) = match i {
            0..3000 => (binary.is_occluded(&ray), binary.intersect(&mut ray)),
            3000..6000 => (wide.is_occluded(&ray), wide.intersect(&mut ray)),
            _ => (top.is_occluded(&ray), top.intersect(&mut ray)),
        };
        let h = ray.hit;
        assert_eq!(
            i32::from(shadow),
            i32::from_ne_bytes(read(&mut input)),
            "shadow ray {i}"
        );
        assert_eq!(cost, i32::from_ne_bytes(read(&mut input)), "cost ray {i}");
        for (key, value) in [
            ("t", h.t.to_bits()),
            ("u", h.u.to_bits()),
            ("v", h.v.to_bits()),
            ("prim", h.prim),
            ("inst", h.inst),
        ] {
            assert_eq!(value, u64::from_ne_bytes(read(&mut input)), "{key} ray {i}");
        }
        assert_eq!(shadow, h.t < FAR);
        if shadow {
            let layer = if i < 6000 { i / 3000 } else { 2 + i % 2 };
            assert_eq!(h.inst, u64::from(layer == 3));
            hits[layer] += 1;
        }
    }
    assert_eq!(hits, [794; 4]);
    compare_refit(&mut input, kernel, &mesh);
    assert!(input.is_empty());
}

fn compare_refit(input: &mut &[u8], kernel: CpuKernel, source: &[Triangle]) {
    use tinybvh_rust::{BuildSettings, Bvh, DynamicCpuBvh, Ray, SimdBuilder, Triangle, FAR};
    let settings = BuildSettings {
        simd: match kernel {
            CpuKernel::Scalar | CpuKernel::Sse42 => None,
            CpuKernel::Avx2 => Some(SimdBuilder::Avx),
            CpuKernel::Neon => Some(SimdBuilder::Neon),
        },
        ..Default::default()
    };
    let mesh: Vec<Triangle> = source
        .iter()
        .map(|tri| tri.map(|v| v.map(|x| x as f32)))
        .collect();
    let moved: Vec<_> = mesh
        .iter()
        .map(|t| t.map(|[x, y, z]| [x + 1., y, z]))
        .collect();
    let mut binary = Bvh::build_configured(&mesh, settings);
    let mut four = DynamicCpuBvh::<4>::build(&mesh, settings);
    let mut eight = DynamicCpuBvh::<8>::build(&mesh, settings);
    four.set_kernel(kernel);
    eight.set_kernel(kernel);
    binary.refit(&moved);
    four.refit(&moved);
    eight.refit(&moved);
    for i in 0..9000 {
        let mut vec3 = || std::array::from_fn(|_| f32::from_ne_bytes(read(input)));
        let mut ray = Ray::new(vec3(), vec3(), FAR);
        let (shadow, cost) = match i {
            0..3000 => (binary.is_occluded(&ray), binary.intersect(&mut ray)),
            3000..6000 => (
                four.packed().is_occluded(&ray),
                four.packed().intersect(&mut ray),
            ),
            _ => (
                eight.packed().is_occluded(&ray),
                eight.packed().intersect(&mut ray),
            ),
        };
        let h = ray.hit;
        for (key, value) in [
            ("shadow", shadow as u32),
            ("cost", cost as u32),
            ("t", h.t.to_bits()),
            ("u", h.u.to_bits()),
            ("v", h.v.to_bits()),
            ("prim", h.prim),
            ("inst", h.inst),
        ] {
            assert_eq!(
                value,
                u32::from_ne_bytes(read(input)),
                "{kernel:?} refit ray {i} {key}"
            );
        }
        assert_eq!(shadow, h.t < FAR);
    }
}
