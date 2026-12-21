fn check<const M: usize>(slot: &b::MbvhSlot<'_, M>, stage: usize, input: &mut &[u8]) {
    let mut out = Vec::new();
    for state in [slot.wide_state(), slot.binary_state()] {
        out.extend(state.cache_header.to_ne_bytes());
        out.extend(
            [
                state.refittable,
                state.rebuildable,
                state.may_have_holes,
                state.ordered_nodes,
                state.over_aabbs,
                state.over_indices,
                state.has_opacity_micro_maps,
            ]
            .map(u8::from),
        );
        out.extend(state.costs.traversal.to_ne_bytes());
        out.extend(state.costs.intersection.to_ne_bytes());
        for value in [state.used_nodes, state.tri_count, state.index_count] {
            out.extend(value.to_ne_bytes());
        }
    }
    out.push(slot.owns_binary() as u8);
    out.extend(slot.options().leaf_limit.to_ne_bytes());
    out.push(slot.options().quads as u8);
    if let Some(wide) = slot.wide() {
        let binary = slot.binary().unwrap();
        for n in wide.nodes() {
            for x in n.min.into_iter().chain(n.max) {
                out.extend(x.to_ne_bytes());
            }
            out.extend(n.first_tri.to_ne_bytes());
            out.extend(n.tri_count.to_ne_bytes());
            for child in n.child {
                out.extend(child.to_ne_bytes());
            }
            out.extend(n.child_count.to_ne_bytes());
        }
        for (i, n) in binary.nodes().iter().enumerate() {
            if i == 1 {
                continue;
            }
            for x in n.min.into_iter().chain(n.max) {
                out.extend(x.to_ne_bytes());
            }
            out.extend(n.left_first.to_ne_bytes());
            out.extend(n.tri_count.to_ne_bytes());
        }
        for id in binary.primitive_indices() {
            out.extend(id.to_ne_bytes());
        }
    } else {
        assert!(slot.binary().is_none());
    }
    let (expected, rest) = input.split_at(out.len());
    if let Some(i) = expected.iter().zip(&out).position(|(x, y)| x != y) {
        panic!(
            "{} M={M} stage {stage} byte {i} cpp={} rust={}",
            PRECISION, expected[i], out[i]
        );
    }
    *input = rest;
}
