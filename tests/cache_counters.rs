use std::{fs, process::Command};
use tinybvh_rust::BuildSettings;

macro_rules! cases {
    ($api:path,$f:ty,$i:ty) => {
        use super::*;
        use $api as b;
        pub fn check(binned: &[u8], expected: &mut &[u8], differences: &mut Vec<String>) {
            let mut record = |tree: &b::Bvh<'_>, stage: &str| {
                let mut bytes = Vec::new();
                tree.save(&mut bytes, true).unwrap();
                let w = size_of::<$i>();
                let at = 4 + w + if w == 4 { 264 } else { 320 };
                for (i, field) in ["newNodePtr", "nextFrag"].into_iter().enumerate() {
                    let start = at + i * w;
                    let actual = <$i>::from_ne_bytes(bytes[start..start + w].try_into().unwrap());
                    let (word, rest) = expected.split_at(w);
                    *expected = rest;
                    let cpp = <$i>::from_ne_bytes(word.try_into().unwrap());
                    if cpp != actual {
                        differences.push(format!(
                            "{} {stage} {field} C++ {cpp} Rust {actual}",
                            stringify!($f)
                        ));
                    }
                }
                bytes
            };
            let mesh: Vec<b::Triangle> = (0..37)
                .map(|i| {
                    let x = if i < 12 { 0. } else { i as $f };
                    [[x, 0., 0.], [x + 0.5, 0., 0.], [x, 1., 1.]]
                })
                .collect();
            let settings = BuildSettings {
                threads: 1,
                simd: None,
                ..Default::default()
            };
            let hq = BuildSettings {
                use_spatial_splits: true,
                ..settings
            };
            let mut slot = b::BvhSlot::default();
            slot.rebuild(&mesh[..12], hq);
            let root = slot.tree().unwrap();
            assert_eq!(root.nodes().len(), 2);
            assert_eq!(root.primitive_indices().len(), 18);
            let image = record(root, "root");
            let mut loaded = b::BvhSlot::from(b::Bvh::load(&image).unwrap());
            record(loaded.tree().unwrap(), "static load");
            slot.rebuild(&mesh, hq);
            let tree = slot.tree_mut().unwrap();
            tree.compact();
            let source = record(tree, "source");
            loaded.reload_owned(&source).unwrap();
            record(loaded.tree().unwrap(), "member load");
            tree.split_leaves(2);
            record(tree, "split");
            tree.merge_leaves(4);
            record(tree, "merge");
            tree.compact();
            record(tree, "compact");
            let mut verbose = b::VerboseBvh::from_bvh(tree);
            verbose.split_leaves(1);
            verbose.compact();
            record(&b::Bvh::from_verbose(&verbose).unwrap(), "fresh verbose");
            *tree = verbose.to_bvh();
            record(tree, "round trip");
            slot.rebuild_quick(&mesh[..19], settings);
            record(slot.tree().unwrap(), "quick");
            slot.rebuild(&mesh[..23], settings);
            record(slot.tree().unwrap(), "binned");
            // Read C++ bytes directly. A bad writer must not hide a loader error.
            record(&b::Bvh::load(binned).unwrap(), "static binned load");
            loaded.reload_owned(binned).unwrap();
            record(loaded.tree().unwrap(), "member binned load");
            let owner = slot.release_ownership().unwrap();
            record(&owner, "moved");
            slot.rebuild(&mesh[..17], settings);
            record(slot.tree().unwrap(), "released");
            slot.rebuild(&mesh[..12], hq);
            record(slot.tree().unwrap(), "HQ reset");

            let mut owned = b::MbvhSlot::<4>::default();
            owned.rebuild(&mesh, hq);
            record(owned.binary().unwrap(), "owned HQ");
            let moved = owned.release_ownership().unwrap();
            owned.rebuild(&mesh[..19], settings);
            record(owned.binary().unwrap(), "released HQ");
            record(moved.binary().unwrap(), "moved HQ");
            let mut borrowed =
                b::MbvhSlot::<4>::from_bvh(moved.binary().unwrap(), b::WideOptions::default());
            record(borrowed.binary().unwrap(), "borrowed HQ");
            borrowed.rebuild(&mesh[..23], settings);
            record(borrowed.binary().unwrap(), "detached");
            record(moved.binary().unwrap(), "original");
        }
    };
}
mod single {
    cases!(tinybvh_rust, f32, u32);
}
mod double {
    cases!(tinybvh_rust::double, f64, u64);
}
#[test]
fn binary_cache_counters() {
    let dir = std::path::PathBuf::from(format!("target/cache-counters-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let exe = dir.canonicalize().unwrap().join("oracle");
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-O2",
                "-std=c++17",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/cache_counters.cpp",
                "-o"
            ])
            .arg(&exe)
            .status()
            .unwrap()
            .success()
    );
    let result = Command::new(exe).current_dir(&dir).output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let single_binned = fs::read(dir.join("binned4")).unwrap();
    let double_binned = fs::read(dir.join("binned8")).unwrap();
    fs::remove_dir_all(dir).unwrap();
    let mut expected = result.stdout.as_slice();
    let mut differences = Vec::new();
    single::check(&single_binned, &mut expected, &mut differences);
    double::check(&double_binned, &mut expected, &mut differences);
    assert!(expected.is_empty());
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}

// nextFrag is opaque cache state. It cannot control allocation, traversal
// or construction, even if an input image sets every bit.
#[test]
fn stale_fragment_counter_never_sizes_a_pool() {
    macro_rules! check {
        ($api:path, $i:ty, $at:literal) => {{
            use $api as b;
            let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.5]]];
            let tree = b::Bvh::build_with_threads(&mesh, 1);
            let mut bytes = Vec::new();
            tree.save(&mut bytes, true).unwrap();
            let end = $at + size_of::<$i>();
            bytes[$at..end].copy_from_slice(&<$i>::MAX.to_ne_bytes());
            let mut slot = b::BvhSlot::default();
            slot.reload_owned(&bytes).unwrap();
            for stage in 0..3 {
                if stage != 0 {
                    slot.rebuild(
                        &mesh,
                        BuildSettings {
                            simd: None,
                            threads: 1,
                            use_spatial_splits: stage == 2,
                            ..Default::default()
                        },
                    );
                }
                let current = slot.tree().unwrap();
                assert_eq!(current.nodes(), tree.nodes());
                assert_eq!(current.primitive_indices(), &[0]);
                assert!(current.allocated_nodes() <= 3);
                let mut image = Vec::new();
                current.save(&mut image, true).unwrap();
                let expected = if stage == 2 { 1 } else { <$i>::MAX };
                assert_eq!(&image[$at..end], &expected.to_ne_bytes());
            }
        }};
    }
    check!(tinybvh_rust, u32, 276);
    check!(tinybvh_rust::double, u64, 340);
}
