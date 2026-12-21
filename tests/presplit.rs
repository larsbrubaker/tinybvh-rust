use tinybvh_rust::{Bvh, Triangle};

#[test]
fn collapsing_presplit_leaves_preserves_active_references() {
    let raw = std::fs::read("cpp-reference/testdata/bunny.bin").unwrap();
    let mesh: Vec<Triangle> = raw[4..]
        .as_chunks::<48>()
        .0
        .iter()
        .map(|bytes| {
            std::array::from_fn(|v| {
                std::array::from_fn(|k| {
                    let i = 16 * v + 4 * k;
                    f32::from_le_bytes(bytes[i..i + 4].try_into().unwrap())
                })
            })
        })
        .collect();
    let mut tree = Bvh::build_presplit(&mesh, Default::default());
    let active = |t: &Bvh<'_>| {
        t.collect_nodes(0)
            .into_iter()
            .flat_map(|id| {
                let n = t.nodes()[id as usize];
                let start = if n.is_leaf() {
                    n.left_first as usize
                } else {
                    0
                };
                t.primitive_indices()[start..start + n.tri_count as usize].to_vec()
            })
            .collect::<Vec<_>>()
    };
    let refs = active(&tree);
    assert!(refs.len() < tree.primitive_indices().len());
    let mut merged = Bvh::build_presplit(&mesh, Default::default());
    merged.merge_leaves(8);
    assert!(active(&merged) == refs);
    let before = tree.primitive_indices().len();
    let mut compact = Bvh::build_presplit(&mesh, Default::default());
    compact.compact();
    assert!(compact.primitive_indices().len() < before);
    for source in [
        &compact,
        &tinybvh_rust::VerboseBvh::from_bvh(&compact).to_bvh(),
    ] {
        let mut bytes = Vec::new();
        source.save(&mut bytes, true).unwrap();
        assert_eq!(
            u32::from_ne_bytes(bytes[4..8].try_into().unwrap()) as usize,
            before
        );
        let loaded = Bvh::load(&bytes).unwrap();
        assert!(active(&loaded) == refs);
    }
    tree.fit_leaves(u32::MAX);
    assert!(active(&tree) == refs);
}

#[test]
fn presplit_cache_retains_full_sweep_flag_and_duplicate_references() {
    let mesh: Vec<Triangle> = (0..64)
        .map(|i| {
            let x = (i % 8) as f32;
            let y = (i / 8) as f32;
            [[x, y, 0.], [x + 4., y, 0.], [x, y + 4., 0.]]
        })
        .collect();
    for full_sweep in [false, true] {
        let tree = Bvh::build_presplit(
            &mesh,
            tinybvh_rust::PresplitOptions {
                full_sweep,
                factor: 1.,
                post_pass: false,
                ..Default::default()
            },
        );
        assert!(tree.primitive_indices().len() > mesh.len());
        let converted = tinybvh_rust::VerboseBvh::from_bvh(&tree).to_bvh();
        assert_eq!(converted.is_refittable(), full_sweep);
        for tree in [&tree, &converted] {
            let mut cache = Vec::new();
            tree.save(&mut cache, true).unwrap();
            assert_eq!(cache[8], u8::from(full_sweep));
            let loaded = Bvh::load(&cache).unwrap();
            assert_eq!(loaded.is_refittable(), full_sweep);
            assert_eq!(loaded.primitive_indices(), tree.primitive_indices());
            assert_eq!(loaded.nodes(), tree.nodes());
        }
    }
}

#[test]
fn indexed_presplit_cache_never_reads_extra_face_entries() {
    let mesh: Vec<Triangle> = (0..19)
        .map(|i| {
            let x = (2 * i) as f32;
            [[x, 0., -0.], [x + 1.5, 0., 0.], [x, 1., 0.]]
        })
        .collect();
    let faces: Vec<_> = (0..19).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
    let tree = Bvh::build_presplit_indexed(
        mesh.as_flattened(),
        &faces,
        tinybvh_rust::PresplitOptions {
            factor: 1.5,
            full_sweep: true,
            ..Default::default()
        },
    );
    assert!(tree.primitive_indices().len() > faces.len());
    for source in [&tree, &tinybvh_rust::VerboseBvh::from_bvh(&tree).to_bvh()] {
        let mut bytes = Vec::new();
        source.save(&mut bytes, true).unwrap();
        assert_eq!(
            u32::from_ne_bytes(bytes[4..8].try_into().unwrap()) as usize,
            faces.len()
        );
        let loaded = Bvh::load(&bytes).unwrap();
        assert_eq!(loaded.primitive_indices(), source.primitive_indices());
        assert!(loaded.is_indexed());
    }
}
