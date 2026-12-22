use std::{fs, process::Command};
use tinybvh_rust::{BuildSettings, DynamicGpuBvh, GpuBvh, Ray, SahCosts, VertexSlice};

fn snapshot(input: &mut &[u8], tree: &DynamicGpuBvh<'_>, name: &str) {
    let gpu = tree.packed();
    let binary = tree.binary();
    let mut check = |field: &str, data: &[u8]| {
        let (expected, rest) = input.split_at(data.len());
        if let Some(i) = expected.iter().zip(data).position(|(a, b)| a != b) {
            panic!(
                "{name} {field} byte {i}: Rust {} C++ {}",
                data[i], expected[i]
            );
        }
        *input = rest;
    };
    check("pool", &(gpu.allocated_nodes() as u32).to_ne_bytes());
    check("used", &(gpu.nodes().len() as u32).to_ne_bytes());
    check(
        "refs",
        &(binary.primitive_indices().len() as u32).to_ne_bytes(),
    );
    check("SAH", &tree.sah_cost().to_ne_bytes());
    check(
        "flags",
        &[gpu.is_over_indices() as u8, gpu.is_refittable() as u8],
    );
    for id in binary.primitive_indices() {
        check("order", &id.to_ne_bytes());
    }
    check("nodes", &gpu.node_bytes());
    // A leaf-only C++ conversion returns before creating orderedVerts.
    if binary.nodes()[0].is_leaf() {
        check("empty", &0u32.to_ne_bytes());
        assert_eq!(gpu.vertices().len(), 3 * binary.primitive_indices().len());
        return;
    }
    check("vertex count", &(gpu.vertices().len() as u32).to_ne_bytes());
    check("vertices", &gpu.vertex_bytes());
    for i in 0..256 {
        let mut ray = Ray::new(
            [(i % 16) as f32 / 16., (i / 16) as f32 / 16., 2.],
            [-0., 0., -1.],
            if i % 5 != 0 { 4. } else { 1. },
        );
        check("shadow", &[gpu.is_occluded(&ray) as u8]);
        check("cost", &gpu.intersect(&mut ray).to_ne_bytes());
        let h = ray.hit;
        for x in [h.t, h.u, h.v] {
            check("hit", &x.to_ne_bytes());
        }
        check("id", &h.prim.to_ne_bytes());
        check("instance", &h.inst.to_ne_bytes());
    }
}

#[test]
fn gpu_slice_overloads() {
    let exe = format!("target/gpu-stride-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/gpu_strided.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&exe).output().unwrap();
    fs::remove_file(exe).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut input = out.stdout.as_slice();
    let bunny = fs::read("cpp-reference/testdata/bunny.bin").unwrap();
    for n in [1usize, 37, 257, 1025] {
        let mut seed = 77u32;
        let mut data = vec![0u8; 48 * (3 * n + 2)];
        for i in 0..3 * n {
            let start = 48 * i + 16;
            for k in 0..3 {
                let at = start + k * 4;
                let v = if n == 257 {
                    let off = 4 + 16 * i + 4 * k;
                    f32::from_le_bytes(bunny[off..off + 4].try_into().unwrap())
                } else {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 16) as f32 / 65536.
                };
                data[at..at + 4].copy_from_slice(&v.to_ne_bytes());
            }
            let w = if i % 7 == 0 { -0. } else { i as f32 / 16. };
            data[start + 12..start + 16].copy_from_slice(&w.to_ne_bytes());
        }
        let slice = VertexSlice::new(&data[16..], 3 * n + 2, 48).unwrap();
        let ids: Vec<_> = (0..n as u32)
            .map(|i| [(3 * i).saturating_sub(1), 3 * i + 1, 3 * i + 2])
            .collect();
        for indexed in [false, true] {
            for hq in [false, true] {
                let config = BuildSettings {
                    simd: None,
                    threads: 1,
                    use_spatial_splits: hq,
                    costs: SahCosts {
                        traversal: 1.75,
                        intersection: 0.625,
                    },
                    ..Default::default()
                };
                let faces = indexed.then_some(ids.as_slice());
                let name = format!("n={n} indexed={indexed} hq={hq}");
                let mut tree = DynamicGpuBvh::build_strided(slice, faces, config);
                snapshot(&mut input, &tree, &name);
                let standalone = GpuBvh::build_strided_configured(slice, faces, config);
                assert_eq!(standalone.node_bytes(), tree.packed().node_bytes());
                assert_eq!(standalone.vertex_bytes(), tree.packed().vertex_bytes());
                assert_eq!(
                    standalone.allocated_nodes(),
                    tree.packed().allocated_nodes()
                );
                for compact in [true, false] {
                    let packed = GpuBvh::from_bvh_with_pool(tree.binary(), config.costs, compact);
                    let (word, rest) = input.split_at(4);
                    assert_eq!(word, (packed.allocated_nodes() as u32).to_ne_bytes());
                    assert_eq!(packed.node_bytes(), standalone.node_bytes());
                    assert_eq!(packed.vertex_bytes(), standalone.vertex_bytes());
                    input = rest;
                }
                if n > 1 {
                    tree.optimize(2, 8);
                    snapshot(&mut input, &tree, &format!("{name} optimized"));
                }
            }
        }
    }
    assert!(input.is_empty());
}

#[test]
fn gpu_cache_bounds_untrusted_spare_slots() {
    use tinybvh_rust::Bvh;
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]; 8];
    let tree = Bvh::build(&mesh);
    let mut file = Vec::new();
    tree.save(&mut file, true).unwrap();
    assert_eq!(GpuBvh::load(&file).unwrap().allocated_nodes(), 9);
    // A file can claim extra slots without containing the corresponding data.
    file[132..136].copy_from_slice(&u32::MAX.to_ne_bytes());
    let loaded = GpuBvh::load(&file).unwrap();
    assert_eq!(loaded.allocated_nodes(), 13);
    assert_eq!(loaded.node_bytes(), GpuBvh::from_bvh(&tree).node_bytes());
    let mut compact = DynamicGpuBvh::from_bvh(tree, 1);
    assert_eq!(compact.packed().allocated_nodes(), 2);
    compact.optimize(0, 8);
    assert_eq!(compact.packed().allocated_nodes(), 9);
}
