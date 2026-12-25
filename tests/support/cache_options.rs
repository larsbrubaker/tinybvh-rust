// Compare named fields for the direct builder entry points as well as
// build_configured. BuildHQ temporarily enables useSpatialSplits.
macro_rules! option_tree {
    ($mode:ident, $mesh:ident) => {{
        use tinybvh_rust::{BuildMethod, BuildOptions, BvhContext, HqOptions};
        let enabled = $mode.contains("parallel");
        let threads = usize::from(!enabled);
        let hq = HqOptions {
            threads,
            leaf_prims: 4,
            keep_splitting: true,
        };
        match $mode {
            "hq_options_fixed" => Bvh::build_hq_binned::<32, 32>(&$mesh, hq),
            "hq_options_parallel" => Bvh::build_hq_binned::<256, 257>(&$mesh, hq),
            "quick_parallel" => Bvh::build_quick(&$mesh),
            "scheduled_options_sweep" => Bvh::build_full_sweep_with_context(
                &$mesh,
                true,
                Default::default(),
                enabled,
                &BvhContext::default(),
            ),
            "scheduled_options_binned_parallel" => Bvh::build_binned_with_context(
                &$mesh,
                true,
                Default::default(),
                8,
                enabled,
                &BvhContext::default(),
            ),
            _ => Bvh::build_with_options(
                &$mesh,
                BuildOptions {
                    method: match $mode {
                        "options_hploc" => BuildMethod::Hploc,
                        "options_sweep" => BuildMethod::FullSweep,
                        "options_binned" => BuildMethod::Binned,
                        _ => unreachable!(),
                    },
                    threads,
                    keep_splitting: true,
                },
            ),
        }
    }};
}
macro_rules! bunny_images {
    ($exe:expr, $w:ident, $path:ident, $mesh:ident) => {{
        let mut serial = Vec::new();
        for (mode, workers) in [("bunny", 1), ("bunny_parallel", 0)] {
            let oracle = |op: &str| {
                assert!(Command::new(&$exe)
                    .args([&$w.to_string(), mode, &$path, op])
                    .status()
                    .unwrap()
                    .success())
            };
            oracle("save");
            let bytes = fs::read(&$path).unwrap();
            assert_eq!(Bvh::load(&bytes).unwrap().primitive_indices().len(), 69766);
            let mut rust = Vec::new();
            Bvh::build_hq_with_threads(&$mesh, workers, false)
                .save(&mut rust, true)
                .unwrap();
            compare(&bytes, &rust, $w, mode);
            fs::write(&$path, &rust).unwrap();
            oracle("load");
            if workers == 1 {
                serial = rust;
            } else {
                // Both the requested policy and the actual decision differ.
                for offset in [8 + $w, 12 + $w + 41] {
                    let at = 4 + $w + offset;
                    assert_eq!((serial[at], rust[at]), (0, 1));
                    serial[at] = 1;
                }
                assert!(serial == rust);
            }
        }
    }};
}
