// Validate externally supplied offsets before the first write to the caller's buffer.
use std::panic::{catch_unwind, AssertUnwindSafe};
use tinybvh_rust::{Bvh, CacheLine, CpuBvh, Mbvh};

#[test]
fn validate_emission_before_writing() {
    let mesh = [[[-0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]; 5];
    let mut tree = Bvh::build(&mesh);
    let wide = Mbvh::<8>::for_cpu_layout(&mut tree, 1);
    let mut nodes = wide.nodes().to_vec();
    let layout = wide.block_layout(
        CpuBvh::<8>::NODE_LINES as u32,
        CpuBvh::<8>::LEAF_LINES as u32,
    );
    let last = nodes[0].child.into_iter().rfind(|&id| id != 0).unwrap() as usize;
    assert!(nodes[last].is_leaf());
    // A leaf does not even read the base table.
    CpuBvh::<8>::emit_node(&mut [], &tree, &nodes, &[], u32::MAX, last as u32);
    let sentinel = CacheLine([0x5a; 64]);
    let size = layout.blocks[0] as usize;
    let mut out = vec![sentinel; size];
    let mut reject = |nodes: &[_], base: &[u32], null, len| {
        assert!(catch_unwind(AssertUnwindSafe(|| {
            CpuBvh::<8>::emit_node(&mut out[..len], &tree, nodes, base, null, 0)
        }))
        .is_err());
        assert!(out.iter().all(|line| *line == sentinel));
    };
    reject(&nodes, &layout.base, 0, size - 1);
    reject(&nodes, &layout.base, 1 << 29, size);
    reject(&nodes, &[u32::MAX], 0, size);
    nodes[last].first_tri = u32::MAX;
    reject(&nodes, &layout.base, 0, size);
    nodes[last].first_tri = 0;
    nodes[last].tri_count = 5;
    reject(&nodes, &layout.base, 0, size);
}
