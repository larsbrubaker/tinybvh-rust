use std::{fs, path::Path, process::Command};

const N: usize = 37;

macro_rules! cases {
    ($module:path, $float:ty, $index:ty) => {
        use $module as b;
        const W: usize = size_of::<$index>();

        fn compare(tree: &b::Bvh<'_>, cpp: &[u8], embedded: bool, rays: &[u8]) {
            let mut rust = Vec::new();
            tree.save(&mut rust, embedded).unwrap();
            // Compare the two copies of triCount and the used node and
            // index counts. Skip the process-specific object and node 1.
            let obj = 4 + W;
            let used = obj + 120 + 2 * W;
            let nodes = obj + if W == 4 { 400 } else { 464 };
            assert_eq!(&rust[..obj], &cpp[..obj]);
            assert_eq!(&rust[used..used + 3 * W], &cpp[used..used + 3 * W]);
            assert_eq!(&rust[nodes..nodes + 8 * W], &cpp[nodes..nodes + 8 * W]);
            let start = nodes + 16 * W;
            assert_eq!(rust.len(), cpp.len());
            if let Some(i) = (start..rust.len()).find(|&i| rust[i] != cpp[i]) {
                panic!("cache byte {i} differs, Rust {} C++ {}", rust[i], cpp[i]);
            }
            let mut row = Vec::new();
            for i in 0..=N {
                let mut ray = b::Ray::new([(2 * i) as $float + 0.125, 0.25, 3.], [0., 0., -1.], 7.);
                row.push(tree.is_occluded(&ray) as u8);
                row.extend(tree.intersect(&mut ray).to_ne_bytes());
                for v in [ray.hit.t, ray.hit.u, ray.hit.v] {
                    row.extend(v.to_ne_bytes());
                }
                row.extend(ray.hit.prim.to_ne_bytes());
                row.extend(ray.hit.inst.to_ne_bytes());
            }
            assert_eq!(row, rays);
        }

        pub fn run(dir: &Path, full_sweep: bool) {
            let result = Command::new(dir.join("oracle"))
                .current_dir(dir)
                .arg(W.to_string())
                .arg(if full_sweep { "1" } else { "0" })
                .output()
                .unwrap();
            assert!(result.status.success());
            let embedded = fs::read(dir.join("embedded")).unwrap();
            let external = fs::read(dir.join("external")).unwrap();
            let n = <$index>::from_ne_bytes(embedded[4..4 + W].try_into().unwrap()) as usize;
            assert!(n > N);
            let vertices: Vec<_> = (0..N)
                .flat_map(|i| {
                    let x = (2 * i) as $float;
                    [[x, 0., 0.], [x + 1.5, 0., 0.], [x, 1., 0.]]
                })
                .collect();
            let faces: Vec<_> = (0..N)
                .chain((0..N).rev().cycle())
                .take(n)
                .map(|i| {
                    let j = (3 * i) as $index;
                    [j, j + 1, j + 2]
                })
                .collect();
            let built = b::Bvh::build_presplit_indexed(
                &vertices,
                &faces[..N],
                tinybvh_rust::PresplitOptions {
                    factor: 1.5,
                    full_sweep,
                    threads: 1,
                    ..Default::default()
                },
            );
            let record = (N + 1) * (1 + 4 + 5 * W);
            assert_eq!(result.stdout.len(), 3 * record);
            let mut rays = result.stdout.chunks_exact(record);
            compare(&built, &external, false, rays.next().unwrap());
            let loaded = b::Bvh::load(&embedded).unwrap();
            compare(&loaded, &embedded, true, rays.next().unwrap());
            // Face padding permits an unused suffix, never missing interior IDs.
            let ids = external.len() - 8 - loaded.primitive_indices().len() * W;
            for replacement in [0 as $index, n as $index] {
                let mut bad = embedded.clone();
                for (i, &id) in loaded.primitive_indices().iter().enumerate() {
                    if id == 1 {
                        let pos = ids + i * W;
                        bad[pos..pos + W].copy_from_slice(&replacement.to_ne_bytes());
                    }
                }
                assert!(b::Bvh::load(&bad).is_err());
            }
            let mut slot = b::BvhSlot::default();
            assert!(slot
                .reload_indexed(&external, &vertices, &faces[..N])
                .is_err());
            slot.reload_indexed(&external, &vertices, &faces).unwrap();
            compare(slot.tree().unwrap(), &embedded, true, rays.next().unwrap());
        }
    };
}
mod single {
    use super::*;
    cases!(tinybvh_rust, f32, u32);
}
mod double {
    use super::*;
    cases!(tinybvh_rust::double, f64, u64);
}

#[test]
fn indexed_presplit_cache_keeps_fragment_count_and_face_padding() {
    let dir = std::env::current_dir().unwrap().join(format!(
        "target/indexed-presplit-cache-{}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/indexed_presplit_cache.cpp",
                "-o"
            ])
            .arg(dir.join("oracle"))
            .status()
            .unwrap()
            .success()
    );
    for sweep in [false, true] {
        single::run(&dir, sweep);
        double::run(&dir, sweep);
    }
    fs::remove_dir_all(dir).unwrap();
}
