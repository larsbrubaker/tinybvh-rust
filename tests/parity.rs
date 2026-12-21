#[path = "../demo/src/minimal.rs"]
mod minimal;
use std::{
    io::Write,
    process::{Command, Stdio},
};

#[test]
fn scalar_reference() {
    for watertight in [false, true] {
        let exe = format!("target/reference-{}-{watertight}", std::process::id());
        std::fs::create_dir_all("target").unwrap();
        assert!(
            Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
                .args(watertight.then_some("-DWATERTIGHT_TRITEST"))
                .args([
                    "-std=c++17",
                    "-O2",
                    "-pthread",
                    "-ffp-contract=off",
                    "-Icpp-reference",
                    "tests/reference.cpp",
                    "-o",
                    &exe
                ])
                .status()
                .unwrap()
                .success(),
            "initialize cpp-reference with git submodule update --init"
        );
        single::run(&exe, watertight);
        double::run(&exe, watertight);
        std::fs::remove_file(exe).unwrap();
    }
}

mod single {
    use tinybvh_rust::{Bvh, CpuBvh, Instance, Ray, Triangle, VertexSlice, FAR};
    fn arm<'a>(
        scene: &'a [Triangle],
        workers: usize,
        mode: &str,
        faces: &'a [[u32; 3]],
        vertices: Option<VertexSlice<'a>>,
    ) -> Bvh<'a> {
        use tinybvh_rust::{BonsaiOptions, BonsaiTopTree};
        let force = mode.ends_with("force");
        let indexed = mode.ends_with("indexed");
        if let Some(v) = vertices {
            let f = indexed.then_some(faces);
            return if mode.starts_with("neon") {
                Bvh::build_neon_strided(v, f, workers, force)
            } else {
                Bvh::build_bonsai_strided(v, f, workers, force)
            };
        }
        if indexed {
            return if mode.starts_with("neon") {
                Bvh::build_neon_indexed(scene.as_flattened(), faces, workers, force)
            } else {
                Bvh::build_bonsai_indexed(scene.as_flattened(), faces, workers, force)
            };
        }
        if mode.starts_with("neon") {
            return Bvh::build_neon(scene, workers, force);
        }
        let mut options = BonsaiOptions::default();
        match mode {
            "bonsai_grid" => {
                options.grid_prims = 64;
                options.prune_factor = 0.;
            }
            "bonsai_sweep" => options.top_tree = BonsaiTopTree::FullSweep,
            "bonsai_hploc" => options.top_tree = BonsaiTopTree::Hploc,
            "bonsai_cheapest" => options.top_tree = BonsaiTopTree::Cheapest,
            _ => {}
        }
        Bvh::build_bonsai_with_options(scene, workers, force, options)
    }
    fn check_instance_gpu(tree: &Bvh<'_>, check: &mut impl FnMut(u32, &str, usize)) {
        let gpu = tree.gpu_instance_nodes();
        check(gpu.len() as u32, "GPU TLAS nodes", 0);
        for (i, node) in gpu.iter().enumerate() {
            for (k, &word) in node.to_ne_bytes().as_chunks::<4>().0.iter().enumerate() {
                check(u32::from_ne_bytes(word), "GPU TLAS word", 16 * i + k);
            }
        }
        for (i, &id) in tree.primitive_indices().iter().enumerate() {
            check(id, "GPU instance index", i);
        }
    }
    type Float = f32;
    type Index = u32;
    const WIDTH: usize = 4;
    include!("support/corpus.rs");
}
mod double {
    use tinybvh_rust::double::{Bvh, CpuBvh, Instance, Ray, Triangle, VertexSlice, FAR};
    fn arm<'a>(
        _: &'a [Triangle],
        _: usize,
        _: &str,
        _: &'a [[u64; 3]],
        _: Option<VertexSlice<'a>>,
    ) -> Bvh<'a> {
        unreachable!("ARM single-precision only")
    }
    // BVH_GPU is defined only for single precision.
    fn check_instance_gpu(_: &Bvh<'_>, _: &mut impl FnMut(u64, &str, usize)) {}
    type Float = f64;
    type Index = u64;
    const WIDTH: usize = 8;
    include!("support/corpus.rs");
}
