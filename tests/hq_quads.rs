use std::{fs, process::Command};
use tinybvh_rust::BuildSettings;

macro_rules! compare {
    ($api:path, $f:ty, $i:ty, $data:ident, $dir:ident) => {{
        use $api as b;
        let w = size_of::<$i>();
        let mut seed = 0x27182818u32;
        let mut sample = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 20) as $f / 1024.
        };
        let mesh: Vec<b::Triangle> = (0..50000)
            .map(|i| {
                std::array::from_fn(|j| {
                    let x = usize::from(j == 1) as $f;
                    let y = usize::from(j == 2) as $f;
                    if i < 2 {
                        [i as $f * 1.25 + x, y, 0.]
                    } else if i < 513 {
                        [sample(), sample(), sample()]
                    } else {
                        [(i % 223) as $f + x * 0.5, (i / 223) as $f + y * 0.5, 0.]
                    }
                })
            })
            .collect();
        let mut records = Vec::new();
        let padding = if w == 4 {
            [0., 1337., -9., 10., 20.]
        } else {
            [1337., -9., 10., 20., 0.]
        };
        for v in mesh[..513].as_flattened() {
            for x in v.iter().copied().chain(padding) {
                records.extend(x.to_ne_bytes());
            }
        }
        let mut read = || {
            let (word, rest) = $data.split_at(w);
            $data = rest;
            <$i>::from_ne_bytes(word.try_into().unwrap())
        };
        let at = 124 + 6 * w;
        for quads in [true, false] {
            let image = fs::read($dir.join(format!("seed{w}-{}", u8::from(quads)))).unwrap();
            assert_eq!(image[at], u8::from(quads));
            let indices = [37, 128, 513].map(|n: usize| {
                (0..n)
                    .map(|i| std::array::from_fn(|k| (3 * n - 1 - 3 * i - k) as $i))
                    .collect::<Vec<_>>()
            });
            let mut slot = b::BvhSlot::default();
            slot.reload_owned(&image).unwrap();
            for n in [2, 3, 4, 5, 7, 8, 9, 12, 17, 37, 128, 513, 50000] {
                let settings = BuildSettings {
                    simd: None,
                    threads: if n == 50000 { 4 } else { 1 },
                    hq_bins: if n == 37 { 129 } else { 8 },
                    hq_odd_even: n == 128,
                    keep_splitting: n == 17,
                    ..Default::default()
                };
                let triangles = &mesh[..n];
                if n == 5 {
                    slot.rebuild_quick(triangles, settings);
                }
                if n == 12 {
                    slot.rebuild(triangles, settings);
                }
                let settings = BuildSettings {
                    use_spatial_splits: true,
                    ..settings
                };
                match n {
                    37 | 128 | 513 => {
                        let faces = indices.iter().find(|f| f.len() == n).unwrap().as_slice();
                        if n == 37 {
                            slot.rebuild_indexed(triangles.as_flattened(), faces, settings);
                        } else {
                            let view = b::VertexSlice::new(&records, 3 * n, 8 * w).unwrap();
                            slot.rebuild_strided(view, (n == 513).then_some(faces), settings);
                        }
                    }
                    _ => slot.rebuild(triangles, settings),
                }
                let tree = slot.tree().unwrap();
                let case = format!("{} quads={quads} n={n}", stringify!($f));
                assert_eq!(tree.nodes().len(), read() as usize, "{case} nodes");
                assert_eq!(tree.leaf_quads(), quads);
                if n == 2 {
                    assert_eq!(tree.nodes()[0].is_leaf(), quads);
                }
                let mut saved = Vec::new();
                tree.save(&mut saved, true).unwrap();
                assert_eq!(saved[at] as $i, read(), "{case} lQuads");
                assert_eq!(tree.sah_cost().to_bits(), read(), "{case} SAH");
                for (i, node) in tree.nodes().iter().enumerate() {
                    if i == 1 {
                        continue;
                    }
                    for x in node.min {
                        assert_eq!(x.to_bits(), read(), "{case} min {i}");
                    }
                    assert_eq!(node.left_first, read(), "{case} first {i}");
                    for x in node.max {
                        assert_eq!(x.to_bits(), read(), "{case} max {i}");
                    }
                    assert_eq!(node.tri_count, read(), "{case} count {i}");
                }
                assert_eq!(
                    tree.primitive_indices().len(),
                    read() as usize,
                    "{case} references"
                );
                for &id in tree.primitive_indices() {
                    assert_eq!(id, read(), "{case} primitive");
                }
            }
        }
    }};
}

#[test]
fn spatial_rebuilds_retain_quad_pricing() {
    let dir = std::path::PathBuf::from(format!("target/hq-quads-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let exe = dir.canonicalize().unwrap().join("oracle");
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/hq_quads.cpp",
                "-o"
            ])
            .arg(&exe)
            .status()
            .unwrap()
            .success()
    );
    let output = Command::new(&exe).current_dir(&dir).output().unwrap();
    assert!(
        output.status.success(),
        "{} {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let mut data = output.stdout.as_slice();
    compare!(tinybvh_rust, f32, u32, data, dir);
    compare!(tinybvh_rust::double, f64, u64, data, dir);
    assert!(data.is_empty());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn quad_pricing_is_receiver_state() {
    use tinybvh_rust::{Bvh, BvhSlot};
    let first = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let mesh = [first, first.map(|[x, y, z]| [x + 1.25, y, z])];
    let settings = BuildSettings {
        use_spatial_splits: true,
        simd: None,
        threads: 1,
        ..Default::default()
    };
    let mut slot = BvhSlot::default();
    slot.set_leaf_quads(true);
    slot.rebuild(&mesh, settings);
    let released = slot.release_ownership().unwrap();
    assert!(released.leaf_quads() && released.nodes()[0].is_leaf());
    slot.rebuild(&mesh, settings);
    assert!(slot.tree().unwrap().nodes()[0].is_leaf());
    slot.set_leaf_quads(false);
    assert!(slot.tree().unwrap().nodes()[0].is_leaf());
    slot.rebuild(&mesh, settings);
    assert!(!slot.tree().unwrap().nodes()[0].is_leaf());
    let mut source = BvhSlot::from(Bvh::build_quick(&mesh));
    source.set_leaf_quads(true);
    let mut image = Vec::new();
    source.tree().unwrap().save(&mut image, false).unwrap();
    assert!(slot.reload(&image).is_err());
    assert!(slot.tree().is_none());
    slot.rebuild(&mesh, settings);
    assert!(slot.tree().unwrap().nodes()[0].is_leaf());
}
