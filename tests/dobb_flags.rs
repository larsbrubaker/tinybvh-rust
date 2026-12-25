use std::{fs, process::Command};
use tinybvh_rust::{Bvh, DobbBvh, Mbvh, Ray, Triangle, FAR};

#[test]
fn direct_and_external_dobb_flags_and_opacity() {
    let path = format!("target/dobb-flags-{}", std::process::id());
    fs::create_dir_all("target").unwrap();
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/dobb_flags.cpp",
                "-o",
                &path
            ])
            .status()
            .unwrap()
            .success()
    );
    let result = Command::new(&path).output().unwrap();
    fs::remove_file(path).unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let (data, tail) = result.stdout.as_chunks::<4>();
    assert!(tail.is_empty());
    let mut words = data.iter().map(|&w| u32::from_ne_bytes(w));
    for n in [3, 37, 257] {
        let mesh: Vec<Triangle> = (0..n)
            .map(|i| {
                let x = (2 * i) as f32;
                [[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]]
            })
            .collect();
        let vertices = mesh.as_flattened();
        let faces: Vec<[u32; 3]> = (0..n)
            .rev()
            .map(|i| [3 * i, 3 * i + 1, 3 * i + 2])
            .collect();
        let maps: Vec<u32> = (0..n).map(|i| u32::from(i % 3 == 1)).collect();
        for indexed in [false, true] {
            let mut sample = |tree: &DobbBvh<'_>, expected: &[u32]| {
                let flags = [
                    tree.cache_header(),
                    tree.is_refittable() as u32,
                    tree.is_rebuildable() as u32,
                    tree.may_have_holes() as u32,
                    tree.has_ordered_nodes() as u32,
                    tree.is_over_aabbs() as u32,
                    tree.is_over_indices() as u32,
                    tree.has_opacity_micro_maps() as u32,
                ];
                assert_eq!(
                    flags,
                    std::array::from_fn(|_| words.next().unwrap()),
                    "n={n} indexed={indexed}"
                );
                for i in 0..n {
                    let mut ray = Ray::new([(2 * i) as f32 + 0.25, 0.25, -1.], [0., 0., 1.], FAR);
                    let blocked = tree.is_occluded(&ray);
                    let cost = tree.intersect(&mut ray);
                    let hit = ray.hit;
                    let prim = if indexed { n - 1 - i } else { i };
                    assert_eq!(
                        blocked,
                        !tree.has_opacity_micro_maps() || expected[prim as usize] != 0
                    );
                    assert_eq!(blocked, hit.t < FAR);
                    assert_eq!(
                        [
                            blocked as u32,
                            cost as u32,
                            hit.t.to_bits(),
                            hit.u.to_bits(),
                            hit.v.to_bits(),
                            hit.prim
                        ],
                        std::array::from_fn(|_| words.next().unwrap()),
                        "flags={flags:?} n={n} ray={i}"
                    );
                }
            };
            let mut direct = if indexed {
                DobbBvh::build_indexed(vertices, &faces, 1, false)
            } else {
                DobbBvh::build(&mesh, 1)
            };
            sample(&direct, &maps);
            direct.set_opacity_micro_maps(&maps, 1);
            sample(&direct, &maps);
            direct.set_opacity_micro_maps(&[], 0);
            sample(&direct, &maps);
            for hq in [false, true] {
                let mut tree = match (indexed, hq) {
                    (false, false) => Bvh::build(&mesh),
                    (true, false) => Bvh::build_indexed(vertices, &faces),
                    (false, true) => Bvh::build_hq(&mesh),
                    (true, true) => Bvh::build_hq_indexed(vertices, &faces, 1, false),
                };
                tree.set_opacity_micro_maps(&maps, 1);
                tree.split_leaves(3);
                let mut wide = Mbvh::<8>::from_bvh(&tree, 3);
                sample(&DobbBvh::from_wide(&tree, &wide, false), &maps);
                tree.set_opacity_micro_maps(&[], 0);
                let mut external = DobbBvh::from_wide(&tree, &wide, false);
                sample(&external, &maps);
                wide.set_opacity_micro_maps(&[], 0);
                sample(&external, &maps);
                tree.set_opacity_micro_maps(&maps, 1);
                sample(&DobbBvh::from_wide(&tree, &wide, false), &maps);
                let inverse: Vec<_> = maps.iter().map(|&x| 1 - x).collect();
                wide.set_opacity_micro_maps(&inverse, 1);
                let replaced = DobbBvh::from_wide(&tree, &wide, false);
                drop(wide);
                sample(&replaced, &inverse);
                external.set_opacity_micro_maps(&[], 0);
                sample(&external, &maps);
            }
            let pattern: Vec<u32> = (0..2 * n)
                .map(|i| 0x051e_af51u32.wrapping_add(i.wrapping_mul(0x9e37_79b9)))
                .collect();
            direct.set_opacity_micro_maps(&pattern, 8);
            for p in 0..n {
                let id = if indexed { n - 1 - p } else { p };
                for row in 0..8u32 {
                    for slot in 0..=2 * row {
                        let delta = if slot & 1 == 1 { 0.75 } else { 0.25 };
                        let u = ((row - slot.div_ceil(2)) as f32 + delta) / 8.;
                        let v = ((slot / 2) as f32 + delta) / 8.;
                        let mut ray = Ray::new([(2 * p) as f32 + u, v, -1.], [0., 0., 1.], FAR);
                        let blocked = direct.is_occluded(&ray);
                        let cost = direct.intersect(&mut ray);
                        let hit = ray.hit;
                        let bit = row * row + slot;
                        let opaque = pattern[(2 * id + bit / 32) as usize] & (1 << (bit % 32)) != 0;
                        assert_eq!((blocked, hit.t < FAR), (opaque, opaque));
                        assert_eq!(
                            [
                                blocked as u32,
                                cost as u32,
                                hit.t.to_bits(),
                                hit.u.to_bits(),
                                hit.v.to_bits(),
                                hit.prim
                            ],
                            std::array::from_fn(|_| words.next().unwrap()),
                            "indexed={indexed} primitive {p} bit {bit}"
                        );
                    }
                }
            }
        }
    }
    assert_eq!(words.len(), 0);
}
