use std::{fs, process::Command};
use tinybvh_rust::{Ray, FAR};

#[test]
fn voxel_reference() {
    let root = std::env::current_dir().unwrap();
    let exe = root.join(format!("target/voxel-cpp-{}", std::process::id()));
    fs::create_dir_all("target").unwrap();
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-O2",
                "-std=c++17",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/voxel.cpp",
                "-pthread",
                "-lz",
                "-o"
            ])
            .arg(&exe)
            .status()
            .unwrap()
            .success()
    );
    let mut rays = vec![];
    for d in 0..3 {
        for sign in [-1., 1.] {
            for zero in [-0., 0.] {
                for entry in [-2., 0., 0.5, 1., 2., 1024.] {
                    for limit in [0., 0.5, 1., FAR] {
                        let mut o = [0.; 3];
                        o[d] = entry;
                        let mut v = [zero; 3];
                        v[d] = sign;
                        rays.push(Ray::new(o, v, limit));
                    }
                }
            }
        }
    }
    let mut seed = 42u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 * (1. / 16777216.)
    };
    for i in 0..32768 {
        let origin = std::array::from_fn(|_| rand() * 2. - 0.5);
        let dir = std::array::from_fn(|d| rand() - origin[d]);
        rays.push(Ray::new(origin, dir, if i % 2 == 0 { rand() } else { FAR }));
    }
    let raw: Vec<u8> = rays
        .iter()
        .flat_map(|r| r.origin.into_iter().chain(r.direction).chain([r.hit.t]))
        .flat_map(f32::to_ne_bytes)
        .collect();
    let input = exe.with_extension("rays");
    fs::write(&input, raw).unwrap();
    let out = Command::new(&exe)
        .current_dir("cpp-reference")
        .stdin(fs::File::open(&input).unwrap())
        .output()
        .unwrap();
    fs::remove_file(input).unwrap();
    fs::remove_file(exe).unwrap();
    assert!(out.status.success());
    let (image, fields) = out.stdout.split_at(800 * 600 * 4);
    let (states, fields) = fields.split_at(5 * 32);
    assert_eq!(fields.len(), rays.len() * 60);
    let data = Command::new("gzip")
        .args(["-cd", "cpp-reference/testdata/voxels/legocar.bin"])
        .output()
        .unwrap();
    assert!(data.status.success());
    let (mut grid, count) = super::spheres::voxel::load(&data.stdout).unwrap();
    assert_eq!(count, 44692);
    let actual = super::spheres::voxel::render(&grid);
    assert_eq!(actual.len(), image.len());
    if let Some(i) = actual.iter().zip(image).position(|(a, b)| a != b) {
        panic!(
            "voxel pixel {} channel {} got {} expected {}",
            i / 4,
            i % 4,
            actual[i],
            image[i]
        );
    }
    for z in (0..256).step_by(7) {
        for y in (0..256).step_by(11) {
            for x in (0..256).step_by(13) {
                grid.set(x, y, z, (0x1000000 | (z << 16) | (y << 8) | x) as u32);
            }
        }
    }
    grid.update_top_grid();
    for (n, bytes) in [0, 1, 4, 0, 1].into_iter().zip(states.as_chunks::<32>().0) {
        grid.set_opacity_micro_maps(&[0], n);
        let actual = [
            grid.cache_header(),
            grid.is_refittable() as u32,
            grid.is_rebuildable() as u32,
            grid.may_have_holes() as u32,
            grid.has_ordered_nodes() as u32,
            grid.is_over_aabbs() as u32,
            grid.is_over_indices() as u32,
            grid.has_opacity_micro_maps() as u32,
        ];
        assert_eq!(
            actual,
            std::array::from_fn(|i| u32::from_ne_bytes(bytes.as_chunks::<4>().0[i]))
        );
    }
    use tinybvh_rust::{Bvh, Instance};
    let instances = [
        Instance::from_voxels(
            &grid,
            [
                1., 0., 0., 2., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
            ],
        ),
        Instance::from_voxels(
            &grid,
            [
                0.75, 0., 0., 0., 0., 1., 0., 0.125, 0., 0., 1., 0., 0., 0., 0., 1.,
            ],
        ),
    ];
    let tlas = Bvh::build_instances(&instances);
    for (mut r, record) in rays.into_iter().zip(fields.as_chunks::<60>().0) {
        let expected: [u32; 15] =
            std::array::from_fn(|i| u32::from_ne_bytes(record.as_chunks::<4>().0[i]));
        let mut world = r;
        world.inst_idx = 17;
        world.hit.inst = 333;
        let blocked = tlas.is_occluded(&world);
        let cost = tlas.intersect(&mut world);
        assert_eq!(
            [
                cost as u32,
                blocked as u32,
                world.hit.t.to_bits(),
                world.hit.prim,
                world.hit.inst,
                world.inst_idx,
            ],
            expected[7..13],
            "world {r:?}"
        );
        r.inst_idx = 0xfabc1234;
        r.hit.inst = 222;
        let shadow = grid.is_occluded(&r);
        let steps = grid.intersect(&mut r);
        assert_eq!([r.hit.inst, r.inst_idx], expected[13..], "{r:?}");
        let normal = if shadow { grid.normal(&r) } else { [0.; 3] };
        assert_eq!(
            [steps, shadow as u32, r.hit.t.to_bits(), r.hit.prim],
            expected[..4],
            "{r:?}"
        );
        if shadow {
            assert_eq!(normal.map(f32::to_bits), expected[4..7], "{r:?}")
        }
    }
}

#[test]
fn boundaries_and_clearing() {
    let mut grid = tinybvh_rust::VoxelSet::new();
    let origin = [2., 255.5 / 256., 255.5 / 256.];
    let direction = [-1., 0., -0.];
    let original = Ray::new(origin, direction, FAR);
    assert!(!grid.is_occluded(&original));
    grid.set(255, 255, 255, 123);
    assert!(!grid.is_occluded(&original));
    grid.update_top_grid();
    let mut ray = original;
    assert_eq!(grid.intersect(&mut ray), 1);
    assert_eq!((ray.hit.t, ray.hit.prim), (1., 123));
    assert_eq!(grid.normal(&ray), [1., 0., 0.]);
    assert!(!grid.is_occluded(&ray));
    grid.set(255, 255, 255, 0);
    assert!(!grid.is_occluded(&original));
    assert_eq!(grid.brick_count(), 1);
    for bytes in [&[][..], &[0; 12], &[255; 16]] {
        assert!(super::spheres::voxel::load(bytes).is_err());
    }
}
