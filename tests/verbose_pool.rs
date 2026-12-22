use tinybvh_rust::{Bvh, VerboseBvh};

#[test]
fn fresh_verbose_conversion_sizes_cache_to_used_slots() {
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]; 17];
    let original = Bvh::build(&mesh);
    let verbose = VerboseBvh::from_bvh(&original);
    let fresh = Bvh::from_verbose(&verbose).unwrap();
    let mut file = Vec::new();
    fresh.save(&mut file, true).unwrap();
    assert_eq!(u32::from_ne_bytes(file[132..136].try_into().unwrap()), 2);
}

macro_rules! compare {
    ($api:path,$f:ty,$i:ty,$out:ident) => {{
        use api::{Bvh, Mbvh, VerboseBvh};
        use $api as api;
        let mut read = || {
            let (word, rest) = $out.split_at(size_of::<$i>());
            $out = rest;
            <$i>::from_ne_bytes(word.try_into().unwrap())
        };
        for n in [1usize, 17, 37, 127] {
            let mut seed = 47u32;
            let mut mesh: Vec<api::Triangle> = (0..n)
                .map(|i| {
                    std::array::from_fn(|k| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        [
                            (k == 1) as u8 as $f + if n == 37 { (i / 4) as $f * 4. } else { 0. },
                            (k == 2) as u8 as $f,
                            if n == 37 {
                                (seed >> 24) as $f / 4096.
                            } else {
                                0.
                            },
                        ]
                    })
                })
                .collect();
            let source = if n == 127 {
                let data = std::fs::read("cpp-reference/testdata/bunny.bin").unwrap();
                for (p, raw) in mesh
                    .as_flattened_mut()
                    .iter_mut()
                    .zip(data[4..].as_chunks::<16>().0)
                {
                    *p = std::array::from_fn(|k| {
                        f32::from_ne_bytes(raw[4 * k..4 * k + 4].try_into().unwrap()) as $f
                    });
                }
                Bvh::build_hq(&mesh)
            } else {
                Bvh::build(&mesh)
            };
            let mut v = VerboseBvh::from_bvh(&source);
            let mut check = |v: &VerboseBvh<'_>| {
                assert_eq!(v.nodes().len(), read() as usize);
                assert_eq!(v.allocated_nodes(), read() as usize, "n={n}");
                assert_eq!(v.may_have_holes(), read() != 0);
                for compact in [true, false] {
                    let binary = Bvh::from_verbose_with_pool(v, Default::default(), compact).unwrap();
                    assert_eq!(binary.nodes().len(), read() as usize);
                    assert_eq!(binary.allocated_nodes(), read() as usize);
                    let wide = Mbvh::<4>::from_bvh_with_pool(&binary, Default::default(), false, true);
                    assert_eq!(wide.allocated_nodes(), read() as usize);
                    for (i, node) in binary.nodes().iter().enumerate() {
                        if i == 1 {
                            continue;
                        }
                        for x in node.min.into_iter().chain(node.max) {
                            assert_eq!(x.to_bits(), read());
                        }
                        assert_eq!(node.left_first, read());
                        assert_eq!(node.tri_count, read());
                    }
                }
            };
            check(&v);
            if n != 127 {
                v.split_leaves(1);
                check(&v);
                v.merge_leaves(4);
                check(&v);
            }
            v.optimize(0, 8, 0.1);
            check(&v);
            v.compact();
            check(&v);
            v.optimize(1, 8, 0.1);
            check(&v);
            let mut tree = v.to_bvh();
            assert_eq!(tree.allocated_nodes(), read() as usize);
            tree.optimize(1, 8, 0.1);
            assert_eq!(tree.allocated_nodes(), read() as usize);
        }
    }};
}

#[test]
fn verbose_capacity_and_reachable_nodes() {
    let exe = format!("target/verbose-pool-{}", std::process::id());
    assert!(
        std::process::Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/verbose_pool.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let output = std::process::Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut out = output.stdout.as_slice();
    compare!(tinybvh_rust, f32, u32, out);
    compare!(tinybvh_rust::double, f64, u64, out);
    assert!(out.is_empty());
}

#[test]
fn stale_fragment_counts_do_not_accumulate_spare_capacity() {
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]; 8];
    let mut file = Vec::new();
    Bvh::build(&mesh).save(&mut file, true).unwrap();
    // More stale fragments than live primitive IDs, as after presplit compaction.
    file[4..8].copy_from_slice(&128u32.to_ne_bytes());
    file[132..136].copy_from_slice(&256u32.to_ne_bytes());
    file[140..144].copy_from_slice(&128u32.to_ne_bytes());
    let mut binary = Bvh::load(&file).unwrap();
    for _ in 0..4 {
        let verbose = VerboseBvh::from_bvh(&binary);
        assert_eq!(verbose.allocated_nodes(), mesh.len() * 2);
        binary = Bvh::from_verbose_with_pool(&verbose, Default::default(), false).unwrap();
        assert_eq!(binary.allocated_nodes(), mesh.len() * 2);
        let mut saved = Vec::new();
        binary.save(&mut saved, true).unwrap();
        assert_eq!(&saved[4..8], &file[4..8]);
    }
}

#[test]
fn optimize_preserves_header_without_exporting_it_to_a_fresh_tree() {
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]; 8];
    let mut file = Vec::new();
    Bvh::build(&mesh).save(&mut file, true).unwrap();
    file[132..136].copy_from_slice(&4096u32.to_ne_bytes());
    let mut loaded = Bvh::load(&file).unwrap();
    loaded.optimize(1, 8, 0.1);
    assert_eq!(loaded.allocated_nodes(), 4096);
    let mut saved = Vec::new();
    loaded.save(&mut saved, true).unwrap();
    assert_eq!(&saved[132..136], &file[132..136]);
    let fresh = VerboseBvh::from_bvh(&loaded).to_bvh();
    assert!(fresh.allocated_nodes() <= 3 * mesh.len());
}
