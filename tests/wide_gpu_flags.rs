use std::{fs, process::Command};
use tinybvh_rust::{
    Amd4Bvh, Amd8Bvh, BonsaiOptions, BonsaiTopTree, Bvh, CwBvh, CwFormat, Gpu4Bvh, Mbvh, Triangle,
    WideOptions,
};

#[test]
fn packed_gpu_flags() {
    for precomputed in [false, true] {
        compare(precomputed);
    }
}

fn compare(precomputed: bool) {
    let base = format!("target/gpu-wide-flags-{}", std::process::id());
    let input = format!("{base}.bin");
    let cache = format!("{base}.cache");
    let mut compiler = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    if precomputed {
        compiler.arg("-DCWBVH_COMPRESSED_TRIS");
    }
    assert!(compiler
        .args([
            "-std=c++17",
            "-O2",
            "-pthread",
            "-ffp-contract=off",
            "-Icpp-reference",
            "tests/wide_gpu_flags.cpp",
            "-o",
            &base
        ])
        .status()
        .unwrap()
        .success());
    let mesh: Vec<Triangle> = (0..257)
        .map(|i| {
            let x = (i % 17) as f32;
            let y = (i / 17) as f32;
            let z = (i % 3) as f32;
            [[x, y, z], [x + 0.75, y, z], [x, y + 0.75, z + 0.25]]
        })
        .collect();
    let faces: Vec<[u32; 3]> = (0..mesh.len() as u32)
        .map(|i| [i * 3, i * 3 + 1, i * 3 + 2])
        .collect();
    let maps = vec![1; mesh.len()];
    for (case, source) in [
        Bvh::build_bonsai_with_options(
            &mesh,
            1,
            false,
            BonsaiOptions {
                grid_prims: 8,
                top_tree: BonsaiTopTree::Hploc,
                ..Default::default()
            },
        ),
        Bvh::build_with_threads(&mesh, 1),
        Bvh::build_indexed_with_threads(mesh.as_flattened(), &faces, 1),
        Bvh::build_hq_with_threads(&mesh, 1, false),
    ]
    .into_iter()
    .enumerate()
    {
        let mut bytes = Vec::new();
        source.save(&mut bytes, true).unwrap();
        // The Bonsai top tree points back to the earlier mini-tree roots.
        assert_eq!(source.has_ordered_nodes(), case != 0);
        fs::write(&input, &bytes).unwrap();
        let out = Command::new(&base).args([&input, &cache]).output().unwrap();
        assert!(
            out.status.success(),
            "{:?} {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        let mut tree = Bvh::load(&bytes).unwrap();
        tree.set_opacity_micro_maps(&maps, 1);
        let (words, rest) = out.stdout.as_chunks::<4>();
        assert!(rest.is_empty());
        let mut stream = words.iter().copied().map(u32::from_ne_bytes);
        macro_rules! check {
            ($layout:ident, $build:expr, $owner:literal, $nodes:ident $(, $tris:ident)?) => {{
                let packed = $build;
                let mut buf = Vec::new();
                packed.save(&mut buf).unwrap();
                let loaded = $layout::load(&buf).unwrap();
                let mut saved = Vec::new();
                loaded.save(&mut saved).unwrap();
                for (t, cache) in [(&packed, &buf), (&loaded, &saved)] {
                    let header = |offset: usize| {
                        u32::from_ne_bytes(cache[8 + offset..12 + offset].try_into().unwrap())
                    };
                    let actual = [
                        t.cache_header(),
                        t.is_refittable() as u32,
                        t.is_rebuildable() as u32,
                        t.may_have_holes() as u32,
                        t.has_ordered_nodes() as u32,
                        t.is_over_aabbs() as u32,
                        t.is_over_indices() as u32,
                        t.has_opacity_micro_maps() as u32,
                    ];
                    let expected: [u32; 8] = std::array::from_fn(|_| stream.next().unwrap());
                    assert_eq!(actual, expected, "{} case {case}", stringify!($layout));
                    assert_eq!(u32::from_ne_bytes(cache[..4].try_into().unwrap()), expected[0]);
                    for i in 0..6 {
                        assert_eq!(u32::from(cache[8 + i]), expected[1+i]);
                    }
                    let allocated = stream.next().unwrap();
                    let used = stream.next().unwrap();
                    // The allocation pair precedes the embedded MBVH (616 bytes).
                    let pool = $owner - 624;
                    assert_eq!(
                        t.allocated_blocks(), allocated as usize,
                        "{} allocation case {case}", stringify!($layout));
                    assert_eq!(t.$nodes().len(), used as usize);
                    assert_eq!([header(pool), header(pool + 4)], [allocated, used]);
                    $(
                        let reserved = stream.next().unwrap();
                        let written = stream.next().unwrap();
                        assert_eq!(t.$tris().len(), written as usize);
                        assert_eq!([header(840), header(836)], [reserved, written]);
                    )?
                }
                for data in [&buf, &saved] {
                    assert_eq!(u32::from(data[8 + $owner]), stream.next().unwrap(),
                        "{} wide ownership", stringify!($layout));
                }
                for (original, restored) in [
                    (packed.$nodes(), loaded.$nodes()),
                    $((packed.$tris(), loaded.$tris()),)?
                ] {
                    assert_eq!(original, restored);
                    for (i, block) in original.iter().enumerate() {
                        let expected: [u32; 4] = std::array::from_fn(|_| stream.next().unwrap());
                        assert_eq!(block, &expected, "{} case {case} block {i}", stringify!($layout));
                    }
                }
            }};
        }
        // Leave spare nodes so GPU4's compact flag selects different bounds.
        let wide = Mbvh::from_bvh_with_pool(
            &tree,
            WideOptions {
                threads: 1,
                ..Default::default()
            },
            true,
            false,
        );
        assert!(wide.allocated_nodes() > wide.nodes().len());
        check!(Gpu4Bvh, Gpu4Bvh::from_wide(&tree, &wide), 824, blocks);
        check!(
            Gpu4Bvh,
            Gpu4Bvh::from_wide_with_pool(&tree, &wide, false),
            824,
            blocks
        );
        if case == 0 {
            assert!(!tree.has_ordered_nodes());
        }
        tree.split_leaves(3);
        let eight = Mbvh::with_threads(&tree, 3, 1);
        let format = CwFormat {
            precomputed,
            avx2_order: false,
        };
        check!(
            CwBvh,
            format.from_wide(&tree, &eight, 1),
            832,
            node_blocks,
            triangle_blocks
        );
        check!(
            CwBvh,
            format.from_wide_with_pool(&tree, &eight, 1, false),
            832,
            node_blocks,
            triangle_blocks
        );
        tree.split_leaves(2);
        let gfx = Mbvh::with_threads(&tree, 2, 1);
        check!(Amd8Bvh, Amd8Bvh::from_wide(&tree, &gfx), 824, blocks);
        check!(
            Amd8Bvh,
            Amd8Bvh::from_wide_with_pool(&tree, &gfx, false),
            824,
            blocks
        );
        tree.split_leaves(1);
        let amd = Mbvh::with_threads(&tree, 0, 1);
        check!(Amd4Bvh, Amd4Bvh::from_wide(&tree, &amd), 824, blocks);
        assert_eq!(stream.next(), None);
    }
    for path in [&base, &input, &cache] {
        fs::remove_file(path).unwrap();
    }
}
