use std::{fs, process::Command};
use tinybvh_rust::BuildSettings;

macro_rules! compare {
    ($api:path,$f:ty,$i:ty,$input:ident) => {{
        use $api as b;
        let mut seed = 31u32;
        let mesh: Vec<b::Triangle> = (0..257)
            .map(|i| {
                std::array::from_fn(|k| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    [
                        i as $f + (k == 1) as u8 as $f / 2.,
                        (k == 2) as u8 as $f,
                        (seed >> 24) as $f / 256.,
                    ]
                })
            })
            .collect();
        let faces: Vec<[$i; 3]> = (0..17).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
        let mut slot = b::BvhSlot::default();
        slot.set_opacity_micro_maps(&[1; 257], 1);
        let s = BuildSettings {
            simd: None,
            threads: 1,
            ..Default::default()
        };
        let mut last = Vec::new();
        let stride = size_of::<$f>() * if size_of::<$f>() == 4 { 8 } else { 7 };
        let mut bytes = Vec::new();
        for vertex in mesh[..19].as_flattened() {
            for x in vertex {
                bytes.extend(x.to_ne_bytes());
            }
            bytes.resize(bytes.len() + stride - 3 * size_of::<$f>(), 0);
        }
        let records = b::VertexSlice::new(&bytes, 19 * 3, stride).unwrap();
        for step in 0..14 {
            match step {
                0 => slot.rebuild(&mesh[..127], s),
                1 => slot.rebuild_indexed(mesh.as_flattened(), &faces, s),
                2 => slot.rebuild_quick(&mesh[..1], s),
                3 => slot.rebuild(
                    &mesh,
                    BuildSettings {
                        use_spatial_splits: true,
                        ..s
                    },
                ),
                4 | 10 => slot.tree_mut().unwrap().compact(),
                5 => slot.tree_mut().unwrap().optimize(1, 8, 0.1),
                6 => slot.rebuild(&mesh[..37], s),
                7 => slot.reload_with_mesh(&last, &mesh[..37]).unwrap(),
                8 => slot.rebuild(&mesh[..17], s),
                9 => slot.rebuild(
                    &mesh[..127],
                    BuildSettings {
                        presplit_factor: Some(0.5),
                        use_full_sweep: true,
                        ..s
                    },
                ),
                11 => slot.rebuild(&mesh[..1], s),
                12 => slot.rebuild_strided(records, Some(&faces), s),
                13 => slot.rebuild_quick_strided(records, s),
                _ => unreachable!(),
            }
            let t = slot.tree().unwrap();
            let mut check = |actual: &[u8], name: &str| {
                let (expected, rest) = $input.split_at(actual.len());
                assert_eq!(expected, actual, "{} step {step} {name}", stringify!($f));
                $input = rest;
            };
            check(&(t.allocated_nodes() as $i).to_ne_bytes(), "allocated");
            check(&(t.nodes().len() as $i).to_ne_bytes(), "used");
            check(
                &(t.primitive_indices().len() as $i).to_ne_bytes(),
                "indices",
            );
            check(
                &[
                    t.has_opacity_micro_maps() as u8,
                    t.is_over_indices() as u8,
                    t.is_refittable() as u8,
                ],
                "flags",
            );
            check(&t.sah_cost().to_ne_bytes(), "SAH");
            for id in t.primitive_indices() {
                check(&id.to_ne_bytes(), "id");
            }
            for (i, node) in t.nodes().iter().enumerate() {
                if i == 1 {
                    continue;
                }
                for x in node.min.into_iter().chain(node.max) {
                    check(&x.to_ne_bytes(), "bounds");
                }
                check(&node.left_first.to_ne_bytes(), "left_first");
                check(&node.tri_count.to_ne_bytes(), "tri_count");
            }
            last.clear();
            t.save(&mut last, false).unwrap();
            let offset = 4 + size_of::<$i>() + 120 + size_of::<$i>();
            check(&last[offset..offset + size_of::<$i>()], "cache allocated");
        }
    }};
}

#[test]
fn repeated_binary_builds_and_cache_roundtrip() {
    let exe = format!("target/binary-pool-{}", std::process::id());
    let file = format!("{exe}.cache");
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/binary_pool.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&exe).arg(&file).output().unwrap();
    fs::remove_file(exe).unwrap();
    fs::remove_file(file).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut input = out.stdout.as_slice();
    compare!(tinybvh_rust, f32, u32, input);
    compare!(tinybvh_rust::double, f64, u64, input);
    assert!(input.is_empty());
}

#[test]
fn smaller_builds_reuse_owned_nodes_and_indices() {
    use tinybvh_rust::{BvhSlot, MbvhSlot, Triangle};
    let mesh: Vec<Triangle> = (0..257)
        .map(|i| {
            let x = i as f32;
            [[x, 0., 0.], [x + 0.5, 0., 0.], [x, 1., 0.]]
        })
        .collect();
    for mode in 0..5 {
        let settings = BuildSettings {
            threads: 1,
            simd: if mode == 4 {
                tinybvh_rust::SimdBuilder::native()
            } else {
                None
            },
            binned_bvh: true,
            use_spatial_splits: mode == 2,
            presplit_factor: (mode == 3).then_some(0.25),
            ..Default::default()
        };
        let mut slot = BvhSlot::default();
        let mut wide = MbvhSlot::<4>::default();
        let mut original = None;
        for n in [257, 37, 127] {
            if mode == 1 {
                slot.rebuild_quick(&mesh[..n], settings)
            } else {
                slot.rebuild(&mesh[..n], settings)
            }
            wide.rebuild(&mesh[..n], settings);
            let pointers = [slot.tree().unwrap(), wide.binary().unwrap()]
                .map(|b| (b.nodes().as_ptr(), b.primitive_indices().as_ptr()));
            assert_eq!(
                *original.get_or_insert(pointers),
                pointers,
                "mode {mode} size {n}"
            );
        }
    }
}

#[test]
fn insufficient_opacity_storage_keeps_the_old_tree() {
    use tinybvh_rust::{Bvh, BvhSlot};
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]; 2];
    let mut slot = BvhSlot::from(Bvh::build(&mesh[..1]));
    slot.set_opacity_micro_maps(&[1], 1);
    let addr = slot.tree().unwrap().nodes().as_ptr();
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || slot.rebuild(&mesh, Default::default())
    ))
    .is_err());
    assert_eq!(slot.tree().unwrap().nodes().as_ptr(), addr);
}
