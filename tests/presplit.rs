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
    tree.fit_leaves(u32::MAX);
    assert!(active(&tree) == refs);
}
