use std::{fs, path::Path, process::Command};

macro_rules! cases {
    ($api:path, $f:ty, $index:ty) => {
        use $api as b;
        fn snapshot(slot: &b::BvhSlot<'_>, input: &mut &[u8], external: bool) {
            let mut row = Vec::new();
            row.extend(
                [
                    slot.tree().is_some(),
                    slot.has_embedded_geometry(),
                    slot.is_indexed(),
                    slot.is_refittable(),
                    slot.is_rebuildable(),
                    slot.may_have_holes(),
                    slot.has_ordered_nodes(),
                    slot.is_over_aabbs(),
                    slot.is_over_indices(),
                    slot.has_opacity_micro_maps(),
                ]
                .map(u8::from),
            );
            row.extend(slot.costs().traversal.to_ne_bytes());
            row.extend(slot.costs().intersection.to_ne_bytes());
            let (nodes, ids, sah) = match (slot.tree(), slot.detached_bounds()) {
                (Some(t), None) => (t.nodes(), t.primitive_indices(), t.sah_cost()),
                (None, Some(t)) => (t.nodes(), t.primitive_indices(), t.sah_cost()),
                _ => panic!("expected exactly one live or detached tree"),
            };
            row.extend(sah.to_ne_bytes());
            row.extend((nodes.len() as $index).to_ne_bytes());
            row.extend((ids.len() as $index).to_ne_bytes());
            for (i, a) in nodes.iter().enumerate() {
                if i == 1 {
                    continue;
                }
                for x in a.min.into_iter().chain(a.max) {
                    row.extend(x.to_ne_bytes());
                }
                row.extend(a.left_first.to_ne_bytes());
                row.extend(a.tri_count.to_ne_bytes());
            }
            for id in ids {
                row.extend(id.to_ne_bytes());
            }
            if let Some(tree) = slot.tree() {
                let mut ray = b::Ray::new([2.125, 0.25, 3.], [0., 0., -1.], 7.);
                row.push(tree.is_occluded(&ray) as u8);
                row.extend(tree.intersect(&mut ray).to_ne_bytes());
                assert_eq!(ray.hit.u, if external { 0.25 } else { 0.125 });
                for x in [ray.hit.t, ray.hit.u, ray.hit.v] {
                    row.extend(x.to_ne_bytes());
                }
                row.extend(ray.hit.prim.to_ne_bytes());
                row.extend(ray.hit.inst.to_ne_bytes());
            }
            let (cpp, rest) = input.split_at(row.len());
            if let Some(i) = row.iter().zip(cpp).position(|(r, c)| r != c) {
                panic!("{} byte {i} Rust={} C++={}", stringify!($f), row[i], cpp[i]);
            }
            *input = rest;
        }

        pub fn run(dir: &Path) {
            let output = Command::new(dir.join("oracle"))
                .current_dir(dir)
                .arg(size_of::<$f>().to_string())
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let mut input = output.stdout.as_slice();
            let soup = fs::read(dir.join("soup")).unwrap();
            let indexed = fs::read(dir.join("indexed")).unwrap();
            const N: usize = 19;
            let mesh: Vec<b::Triangle> = (0..N)
                .map(|i| {
                    let x = (i * 2) as $f;
                    [[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]]
                })
                .collect();
            let swapped: Vec<_> = mesh.iter().map(|&[a, b, c]| [a, c, b]).collect();
            let faces: Vec<[$index; 3]> = (0..N as $index)
                .map(|i| [3 * i, 3 * i + 2, 3 * i + 1])
                .collect();
            let maps = [u32::MAX; N];
            for (is_indexed, file, other) in [(false, &soup, &indexed), (true, &indexed, &soup)] {
                for external in [false, true] {
                    let mut slot = if external {
                        let mut slot = b::BvhSlot::default();
                        if is_indexed {
                            slot.reload_indexed(file, mesh.as_flattened(), &faces)
                                .unwrap();
                        } else {
                            slot.reload_with_mesh(file, &swapped).unwrap();
                        }
                        slot
                    } else {
                        b::BvhSlot::from(b::Bvh::load(file).unwrap())
                    };
                    slot.set_opacity_micro_maps(&maps, 4);
                    snapshot(&slot, &mut input, external);
                    let tree = slot.tree().unwrap();
                    let nodes = tree.nodes().as_ptr();
                    let ids = tree.primitive_indices().as_ptr();
                    for _ in 0..2 {
                        slot.free_geometry();
                        assert_eq!(slot.is_indexed(), is_indexed && external);
                        assert_eq!(slot.is_over_indices(), is_indexed);
                        assert_eq!(slot.tree().is_some(), external);
                        assert!(slot.has_opacity_micro_maps());
                        let (current_nodes, current_ids) = if external {
                            let t = slot.tree().unwrap();
                            (t.nodes(), t.primitive_indices())
                        } else {
                            let t = slot.detached_bounds().unwrap();
                            (t.nodes(), t.primitive_indices())
                        };
                        assert_eq!(nodes, current_nodes.as_ptr());
                        assert_eq!(ids, current_ids.as_ptr());
                        snapshot(&slot, &mut input, external);
                    }
                    slot.reload(other).unwrap();
                    assert_eq!(slot.is_indexed(), !is_indexed);
                    snapshot(&slot, &mut input, false);
                }
            }
            assert!(input.is_empty());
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
fn only_file_geometry_detaches_and_bounds_survive() {
    let dir = std::env::current_dir()
        .unwrap()
        .join(format!("target/free-geometry-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let mut compiler = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    if std::env::var_os("TINYBVH_OPTIMIZER_ASAN").is_some() {
        compiler.args(["-fsanitize=address", "-fno-omit-frame-pointer", "-g"]);
    }
    assert!(compiler
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-Icpp-reference",
            "tests/free_geometry.cpp",
            "-o"
        ])
        .arg(dir.join("oracle"))
        .status()
        .unwrap()
        .success());
    single::run(&dir);
    double::run(&dir);
    fs::remove_dir_all(dir).unwrap();
}
