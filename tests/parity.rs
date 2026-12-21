#[path = "../demo/src/minimal.rs"]
mod minimal;
use std::{
    io::Write,
    process::{Command, Stdio},
};
use tinybvh_rust::{Bvh, Ray, Triangle, FAR};

#[test]
fn scalar_reference() {
    let exe = format!("target/reference-{}", std::process::id());
    std::fs::create_dir_all("target").unwrap();
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/reference.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success(),
        "initialize cpp-reference with git submodule update --init"
    );
    let mut seed = 0x19200u32;
    let mut number = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32) as f32 / 536870912.
    };
    let base = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let mut scenes = vec![
        vec![base],
        vec![base; 7],
        vec![[[-0., 0., 0.]; 3]],
        vec![base, base.map(|[x, y, _]| [x, y, 1.])],
    ];
    for n in [2, 3, 8, 31, 128, 513] {
        scenes.push(
            (0..n)
                .map(|_| std::array::from_fn(|_| std::array::from_fn(|_| number())))
                .collect::<Vec<Triangle>>(),
        );
    }
    scenes.push(minimal::triangles());
    let mut rays = vec![
        minimal::ray(),
        Ray::new([0.25, 0.25, 2.], [0., -0., -1.], FAR),
        Ray::new([0., 0., 1.], [-0., 0., -1.], 1.),
        Ray::new([0., 0., 0.], [0., 1e-38, 1.], FAR),
        Ray::new([0.5, 0.5, 2.], [0., 0., -2.], FAR),
    ];
    for _ in 0..1024 {
        rays.push(Ray::new(
            std::array::from_fn(|_| number()),
            std::array::from_fn(|_| number()),
            FAR,
        ));
    }
    let mut data = Vec::new();
    for scene in &scenes {
        data.extend((scene.len() as u32).to_ne_bytes());
        data.extend((rays.len() as u32).to_ne_bytes());
        for x in scene.iter().flatten().flatten() {
            data.extend(x.to_ne_bytes())
        }
        for r in &rays {
            for x in r.origin.into_iter().chain(r.direction).chain([r.hit.t]) {
                data.extend(x.to_ne_bytes())
            }
        }
    }
    for sah in [false, true] {
        let data = data.clone();
        let mut child = Command::new(&exe)
            .args(sah.then_some("sah"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let writer = std::thread::spawn(move || stdin.write_all(&data).unwrap());
        let out = child.wait_with_output().unwrap();
        writer.join().unwrap();

        assert!(out.status.success());
        let (bytes, remainder) = out.stdout.as_chunks::<4>();
        let mut words = bytes.iter();
        for (s, scene) in scenes.iter().enumerate() {
            let tree = if sah {
                Bvh::build(scene)
            } else {
                Bvh::build_quick(scene)
            };
            let mut check = |got: u32, field: &str, i: usize| {
                let expected = u32::from_ne_bytes(*words.next().unwrap());
                assert_eq!(
                    got, expected,
                    "sah={sah}, scene {s}, {field} {i}: Rust {got:08x}, C++ {expected:08x}"
                );
            };
            check(tree.nodes().len() as u32, "used nodes", 0);
            for (i, node) in tree.nodes().iter().enumerate() {
                if i == 1 {
                    continue;
                }
                for x in node.min {
                    check(x.to_bits(), "min", i)
                }
                check(node.left_first, "left_first", i);
                for x in node.max {
                    check(x.to_bits(), "max", i)
                }
                check(node.tri_count, "tri_count", i);
            }
            for (i, &p) in tree.primitive_indices().iter().enumerate() {
                check(p, "primitive", i)
            }
            for (i, mut ray) in rays.iter().copied().enumerate() {
                for x in ray.reciprocal() {
                    check(x.to_bits(), "reciprocal", i)
                }
                check(tree.is_occluded(&ray) as u32, "occluded", i);
                check(tree.intersect(&mut ray) as u32, "cost", i);
                check(ray.hit.t.to_bits(), "t", i);
                check(ray.hit.u.to_bits(), "u", i);
                check(ray.hit.v.to_bits(), "v", i);
                check(ray.hit.prim, "prim", i);
            }
        }
        assert!(words.next().is_none() && remainder.is_empty());
    }
    std::fs::remove_file(exe).unwrap();
}
