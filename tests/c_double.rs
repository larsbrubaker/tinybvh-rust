use std::{io::Read, process::Command};
use tinybvh_rust::double::{Bvh, CpuBvh, Instance, Ray, Triangle, FAR};

#[path = "support/kernels.rs"]
mod kernels;
use tinybvh_rust::CpuKernel;

fn oracle(kernel: CpuKernel) -> Vec<u8> {
    let name = format!("target/c-double-{}", std::process::id());
    let object = format!("{name}.o");
    let work = format!("{name}.dir");
    let records = format!("{work}/rays.bin");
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
    std::fs::create_dir(&work).unwrap();
    handle::cache_protocol::write_sources(&work, kernel);
    handle::single_cache::write_sources(&work, kernel);
    handle::gpu_cache::write_sources(&work, kernel);
    let mut driver = Command::new(std::fs::canonicalize(&name).unwrap());
    driver.current_dir(&work).arg("rays.bin");
    if !cfg!(debug_assertions) {
        driver.arg("threaded");
    }
    assert!(driver.status().unwrap().success());
    let data = std::fs::read(&records).unwrap();
    for file in [name, object, records] {
        std::fs::remove_file(file).unwrap();
    }
    std::fs::remove_dir(work).unwrap();
    data
}

fn read<const N: usize>(data: &mut &[u8]) -> [u8; N] {
    let mut bytes = [0; N];
    data.read_exact(&mut bytes).unwrap();
    bytes
}

#[test]
fn c_api_queries() {
    compare(CpuKernel::Scalar);
    #[cfg(target_arch = "aarch64")]
    compare(CpuKernel::Neon);
    #[cfg(target_arch = "x86_64")]
    kernels::x86(compare);
}

fn ray_setup(input: &mut &[u8]) {
    let mut single = tinybvh_rust::Ray::new([-0., 7., -3.], [1., -0., 0.], tinybvh_rust::FAR);
    let mut double = Ray::new([-0., 7., -3.], [1., -0., 0.], FAR);
    macro_rules! fields {
        ($r:ident) => {{
            let h = $r.hit;
            for value in $r
                .origin
                .into_iter()
                .chain($r.direction)
                .chain($r.reciprocal())
            {
                assert_eq!(value.to_ne_bytes(), read(input));
            }
            assert_eq!($r.mask.to_ne_bytes(), read(input));
            for value in [h.t, h.u, h.v] {
                assert_eq!(value.to_ne_bytes(), read(input));
            }
            for value in [h.prim, h.inst] {
                assert_eq!(value.to_ne_bytes(), read(input));
            }
        }};
    }
    fields!(single);
    fields!(double);
    for (x, y, z) in [
        (
            f32::from_bits((27 << 23) - 1),
            f64::from_bits((23 << 52) - 1),
            -3.25,
        ),
        (f32::from_bits(27 << 23), f64::from_bits(23 << 52), -3.25),
        (
            f32::from_bits((27 << 23) + 1),
            f64::from_bits((23 << 52) + 1),
            -3.25,
        ),
        (f32::from_bits(1), f64::from_bits(1), f64::INFINITY),
    ] {
        single.direction = [x, -x, z as f32];
        double.direction = [y, -y, z];
        fields!(single);
        fields!(double);
    }
}

#[path = "support/c_handle.rs"]
mod handle;
#[path = "support/c_ray_records.rs"]
mod ray_records;
fn compare(kernel: CpuKernel) {
    let data = oracle(kernel);
    let mut input = data.as_slice();
    handle::check(&mut input, kernel);
    ray_setup(&mut input);
    ray_records::check(&mut input, kernel);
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
    single::compare(&mut input, kernel, &mesh);
    assert!(input.is_empty());
}

#[path = "support/c_single.rs"]
mod single;
