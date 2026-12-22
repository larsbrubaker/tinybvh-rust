use tinybvh_rust::{BvhContext, SahCosts};

macro_rules! parallel {
    ($api:path, $f:ty) => {{
        use $api as b;
        let mesh: Vec<b::Triangle> = (0..50_037)
            .map(|i| {
                let x = (i % 83) as $f * 2.;
                let y = (i % 37) as $f * 2.;
                [[x, y, 0.], [x + 1., y, 0.], [x, y + 1., 0.]]
            })
            .collect();
        for sweep in [false, true] {
            let build = |enabled| {
                let ctx = BvhContext::default();
                let costs = SahCosts::default();
                let mut tree = if sweep {
                    b::Bvh::build_full_sweep_with_context(&mesh, false, costs, enabled, &ctx)
                } else {
                    b::Bvh::build_binned_with_context(&mesh, false, costs, 8, enabled, &ctx)
                };
                // Parallel pair allocation depends on which worker runs first.
                tree.compact_with_threads(1);
                tree
            };
            let serial = build(false);
            let parallel = build(true);
            assert_eq!(serial.primitive_indices(), parallel.primitive_indices());
            assert_eq!(serial.nodes().len(), parallel.nodes().len());
            for (a, b) in serial.nodes().iter().zip(parallel.nodes()) {
                assert_eq!(a.left_first, b.left_first);
                assert_eq!(a.tri_count, b.tri_count);
                assert_eq!(a.min.map(<$f>::to_bits), b.min.map(<$f>::to_bits));
                assert_eq!(a.max.map(<$f>::to_bits), b.max.map(<$f>::to_bits));
            }
        }
    }};
}

#[test]
fn nested_builtin_jobs_finish_before_return() {
    parallel!(tinybvh_rust, f32);
    parallel!(tinybvh_rust::double, f64);
    tinybvh_rust::shutdown_builtin_pool();
}

#[test]
fn discarded_subtrees_cannot_produce_a_partial_tree() {
    let mesh: Vec<_> = (0..50000)
        .map(|i| {
            let x = (i % 16) as f32 * 2.;
            [[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]]
        })
        .collect();
    let build = || {
        let ctx = BvhContext {
            spawn: Some(&drop),
            barrier: Some(&|| {}),
            parallel_for: None,
        };
        tinybvh_rust::Bvh::build_binned_with_context(
            &mesh,
            false,
            SahCosts::default(),
            8,
            true,
            &ctx,
        )
    };
    assert!(std::panic::catch_unwind(build).is_err());
}
