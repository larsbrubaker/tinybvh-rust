use std::{fs, path::Path, process::Command};

macro_rules! cases {
    ($module:path, $float:ty, $index:ty) => {
        use $module as b;
        const W: usize = size_of::<$index>();

        fn snapshot(tree: &b::Bvh<'_>, cpp: &[u8], rays: &mut &[u8]) {
            let mut bytes = Vec::new();
            tree.save(&mut bytes, true).unwrap();
            let obj = 4 + W;
            let build = obj + 12 + W;
            let used = obj + 120 + 2 * W;
            let hq = used + 3 * W + 4;
            let nodes = obj + if W == 4 { 400 } else { 464 };
            // Exclude ABI padding, pointer values and the unused node 1.
            assert_eq!(bytes[..obj], cpp[..obj]);
            for range in [0..2, 4..10, 12..18, 20..35, 36..44] {
                let r = build + range.start..build + range.end;
                assert_eq!(bytes[r.clone()], cpp[r], "build settings {range:?}");
            }
            assert_eq!(bytes[used..hq - 4], cpp[used..hq - 4]);
            assert_eq!(bytes[hq..hq + 5], cpp[hq..hq + 5]);
            assert_eq!(bytes[hq + 8..hq + 12], cpp[hq + 8..hq + 12]);
            assert_eq!(bytes[nodes..nodes + 8 * W], cpp[nodes..nodes + 8 * W]);
            assert_eq!(bytes[nodes + 16 * W..], cpp[nodes + 16 * W..]);
            let loaded = b::Bvh::load(&bytes).expect("reload Rust image");
            let from_cpp = b::Bvh::load(cpp).expect("reload C++ image");
            assert_eq!(loaded.nodes(), from_cpp.nodes());
            assert_eq!(loaded.primitive_indices(), from_cpp.primitive_indices());
            for t in [tree, &loaded] {
                for i in 0..=37 {
                    let mut ray =
                        b::Ray::new([(2 * i) as $float + 0.125, 0.25, 3.], [0., 0., -1.], 7.);
                    let mut row = vec![u8::from(t.is_occluded(&ray))];
                    row.extend(t.intersect(&mut ray).to_ne_bytes());
                    for v in [ray.hit.t, ray.hit.u, ray.hit.v] {
                        row.extend(v.to_ne_bytes());
                    }
                    row.extend(ray.hit.prim.to_ne_bytes());
                    row.extend(ray.hit.inst.to_ne_bytes());
                    assert_eq!(row, &rays[..row.len()]);
                    *rays = &rays[row.len()..];
                }
            }
        }

        pub fn run(dir: &Path) {
            // Soup, indexed with spare triples, indexed with only original triples.
            for compact in ["0", "1"] {
                for indexed in ["0", "1", "2"] {
                    for sweep in ["0", "1", "2"] {
                        if sweep == "2" && indexed != "0" {
                            continue;
                        }
                        eprintln!("width={W} geometry={indexed} sweep={sweep} compact={compact}");
                        let result = Command::new(dir.join("oracle"))
                            .current_dir(dir)
                            .arg(W.to_string())
                            .args([indexed, sweep, compact])
                            .output()
                            .unwrap();
                        assert!(result.status.success(), "{:?}", result.status);
                        let bytes = fs::read(dir.join("input")).unwrap();
                        let borrowed = b::Bvh::load(&bytes).unwrap();
                        let mut slot = b::BvhSlot::default();
                        slot.reload_owned(&bytes).unwrap();
                        for loaded in [&borrowed, slot.tree().unwrap()] {
                            let mut rays = &result.stdout[..];
                            let moved: Vec<b::Triangle> = (0..37)
                                .map(|i| {
                                    let x = (2 * i) as $float;
                                    let z = (i % 5) as $float * 0.25;
                                    [[x, 0., z], [x + 1.5, 0., z], [x, 1., z]]
                                })
                                .collect();
                            let mut verbose =
                                b::VerboseBvh::from_bvh_with_costs(loaded, loaded.costs());
                            if sweep == "2" {
                                assert_eq!(loaded.source_count(), moved.len());
                                let slots = loaded.primitive_indices().len();
                                if compact == "0" {
                                    assert!(slots > moved.len());
                                } else {
                                    assert_eq!(slots, moved.len());
                                }
                                verbose.refit(&moved);
                            }
                            snapshot(
                                &verbose.to_bvh(),
                                &fs::read(dir.join("retained")).unwrap(),
                                &mut rays,
                            );
                            snapshot(
                                &b::Bvh::from_verbose(&verbose).unwrap(),
                                &fs::read(dir.join("fresh")).unwrap(),
                                &mut rays,
                            );
                            assert!(rays.is_empty());
                        }
                    }
                }
            }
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
fn verbose_conversion_retains_destination_presplit_settings() {
    let dir = std::env::current_dir()
        .unwrap()
        .join(format!("target/verbose-presplit-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/verbose_presplit.cpp",
                "-o"
            ])
            .arg(dir.join("oracle"))
            .status()
            .unwrap()
            .success()
    );
    single::run(&dir);
    double::run(&dir);
    fs::remove_dir_all(dir).unwrap();
}
