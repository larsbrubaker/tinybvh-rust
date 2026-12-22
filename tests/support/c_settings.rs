use tinybvh_rust::c_api::{last_error, Code, Settings};
use tinybvh_rust::{BonsaiTopTree, SimdBuilder};

fn bytes(input: &mut &[u8], expected: &[u8]) {
    let (head, rest) = input.split_at(expected.len());
    assert_eq!(head, expected);
    *input = rest;
}

pub(super) fn snapshot(input: &mut &[u8], s: Settings) {
    for word in [
        s.struct_size,
        s.flags,
        s.min_spatial_overlap.to_bits(),
        s.presplit_factor.to_bits(),
        s.bonsai_grid_prims,
        s.bonsai_prune_factor.to_bits(),
        s.bonsai_top_tree,
        s.optimize_iterations,
        s.c_int.to_bits(),
        s.c_trav.to_bits(),
        s.hq_bins,
        s.hq_leaf_prims,
    ] {
        bytes(input, &word.to_ne_bytes());
    }
}

fn check_active(s: Settings, mask: u32) {
    let b = s.to_build_settings().unwrap();
    let active = [
        b.presplit_factor.is_some(),
        b.use_spatial_splits,
        b.spatial_skip_smallest_axis,
        b.presplit_post_pass,
        b.use_full_sweep,
        b.binned_bvh,
        b.use_hploc,
        b.keep_splitting,
        b.post_optimize.is_some(),
        b.simd.is_some(),
        b.threads == 0,
        b.discard_intermediates,
        b.minimize_mem_use,
        b.hq_odd_even,
    ];
    let mut expected = mask;
    if SimdBuilder::native().is_none() {
        expected &= !(1 << 9);
    }
    for (bit, flag) in active.into_iter().enumerate() {
        assert_eq!(flag, expected & (1 << bit) != 0);
    }
    if let Some(factor) = b.presplit_factor {
        assert_eq!(factor, s.presplit_factor);
    }
    if let Some(iterations) = b.post_optimize {
        assert_eq!(iterations, s.optimize_iterations);
    }
    let tops = [
        BonsaiTopTree::Binned,
        BonsaiTopTree::FullSweep,
        BonsaiTopTree::Hploc,
        BonsaiTopTree::Cheapest,
    ];
    assert_eq!(b.bonsai.top_tree, tops[s.bonsai_top_tree as usize]);
    assert_eq!(b.bonsai.grid_prims, s.bonsai_grid_prims);
    assert_eq!(b.bonsai.prune_factor, s.bonsai_prune_factor);
    assert_eq!(
        b.min_spatial_overlap.to_bits(),
        s.min_spatial_overlap.to_bits()
    );
    assert_eq!(b.hq_bins, s.hq_bins);
    assert_eq!(b.hq_leaf_prims, s.hq_leaf_prims);
    assert_eq!(b.costs.traversal, s.c_trav);
    assert_eq!(b.costs.intersection, s.c_int);
}

pub fn check(input: &mut &[u8]) {
    let defaults = Settings::default();
    snapshot(input, defaults);
    for _ in 0..2 {
        let mut retained = defaults;
        snapshot(input, retained);
        for mask in 0..1 << 14 {
            let s = Settings {
                struct_size: defaults.struct_size + 4,
                flags: mask | 1 << 31,
                min_spatial_overlap: -0.0,
                presplit_factor: 0.875,
                bonsai_grid_prims: 73,
                bonsai_prune_factor: 0.625,
                bonsai_top_tree: mask % 4,
                optimize_iterations: u32::MAX - mask,
                c_int: 1.625,
                c_trav: 0.9375,
                hq_bins: 2 + mask % 127,
                hq_leaf_prims: mask,
            };
            check_active(s, mask);
            retained = s.normalized().unwrap();
            snapshot(input, retained);
        }
        for mode in 0..4 {
            let s = Settings {
                struct_size: defaults.struct_size - u32::from(mode == 0),
                hq_bins: [1, 1, 129, defaults.hq_bins][mode],
                bonsai_top_tree: 4,
                ..defaults
            };
            let error = s.normalized().unwrap_err();
            assert_eq!(error, Code::InvalidArgument);
            bytes(input, &(error as u32).to_ne_bytes());
            bytes(input, last_error().as_bytes());
            bytes(input, &[0]);
            snapshot(input, retained);
        }
    }
}
