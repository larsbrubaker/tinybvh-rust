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

        pub fn run(dir: &Path, indexed: bool, full_sweep: bool) {
            let result = Command::new(dir.join("oracle"))
                .current_dir(dir)
                .arg(W.to_string())
                .arg(if indexed { "1" } else { "0" })
                .arg(if full_sweep { "1" } else { "0" })
                .output()
                .unwrap();
            assert!(result.status.success());
            let embedded = fs::read(dir.join("embedded")).unwrap();
            let external = fs::read(dir.join("external")).unwrap();
            let n = <$index>::from_ne_bytes(embedded[4..4 + W].try_into().unwrap()) as usize;
            assert!(n > N);
            let offset = 4 + W + 120 + 4 * W;
            let slots =
                <$index>::from_ne_bytes(embedded[offset..offset + W].try_into().unwrap()) as usize;
            assert!((N..n).contains(&slots));
            let padded = fs::read(dir.join("padded")).unwrap();
            let mesh: Vec<_> = (0..n)
                .map(|i| {
                    let x = (2 * (i % N)) as $float;
                    [[x, 0., 0.], [x + 1.5, 0., 0.], [x, 1., 0.]]
                })
                .collect();
            let faces: Vec<_> = (0..n)
                .map(|i| {
                    let j = (3 * (i % N)) as $index;
                    [j, j + 1, j + 2]
                })
                .collect();
            let record = (N + 1) * (1 + 4 + 5 * W);
            assert_eq!(result.stdout.len(), 2 * record);
            let (original, reloaded) = result.stdout.split_at(record);
            let mut slot = b::BvhSlot::default();
            let ext = if indexed {
                slot.reload_indexed(&external, mesh[..N].as_flattened(), &faces)
            } else {
                slot.reload_with_mesh(&external, &mesh)
            };
            let loaded = b::Bvh::load(&embedded);
            assert!(
                loaded.is_ok() && ext.is_ok(),
                "width={W} indexed={indexed} sweep={full_sweep} slots={slots} \
                 fragments={n} embedded={} external={}",
                loaded.is_ok(),
                ext.is_ok()
            );
            let loaded = loaded.unwrap();
            compare(&loaded, &embedded, true, original);
            // Spare faces beyond the live slot count are never addressable.
            // A missing interior face also invalidates the compact tree.
            let start = external.len() - 8 - slots * W;
            for replacement in [0 as $index, slots as $index, n as $index] {
                let mut bad = padded.clone();
                for (i, &id) in loaded.primitive_indices().iter().enumerate() {
                    if id == 1 {
                        let pos = start + i * W;
                        bad[pos..pos + W].copy_from_slice(&replacement.to_ne_bytes());
                    }
                }
                assert!(b::Bvh::load(&bad).is_err());
            }
            compare(slot.tree().unwrap(), &external, false, reloaded);
            compare(slot.tree().unwrap(), &padded, true, reloaded);
            slot.reload(&padded).unwrap();
            compare(slot.tree().unwrap(), &padded, true, reloaded);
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
fn compact_presplit_can_have_fewer_indices_than_fragments() {
    let dir = std::env::current_dir()
        .unwrap()
        .join(format!("target/compact-presplit-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/compact_presplit.cpp",
                "-o"
            ])
            .arg(dir.join("oracle"))
            .status()
            .unwrap()
            .success()
    );
    for sweep in [false, true] {
        for indexed in [true, false] {
            single::run(&dir, indexed, sweep);
            double::run(&dir, indexed, sweep);
        }
    }
    fs::remove_dir_all(dir).unwrap();
}
