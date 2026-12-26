use std::io::Read;
use tinybvh_rust::{BuildSettings, CpuKernel, SahCosts, SimdBuilder};

include!("dynamic_snapshot.rs");

fn bytes(mesh: &[b::Triangle], stride: usize) -> Vec<u8> {
    let mut data = Vec::new();
    for p in mesh.as_flattened() {
        for x in p {
            data.extend(x.to_ne_bytes());
        }
        data.resize(data.len() + stride - size_of::<b::Vec3>(), 0x91);
    }
    data
}

fn refit<'a, const M: usize>(
    tree: &mut b::DynamicCpuBvh<'a, M>,
    mesh: &'a [b::Triangle],
    faces: &'a [[Index; 3]],
    records: &'a [u8],
    stride: usize,
) {
    match mesh.len() {
        37 => tree.refit_indexed(mesh.as_flattened(), faces),
        4097 => tree.refit_strided(
            b::VertexSlice::new(records, mesh.len() * 3, stride).unwrap(),
            Some(faces),
        ),
        _ => tree.refit(mesh),
    }
}

pub fn compare<const M: usize>(input: &mut impl Read, kernel: CpuKernel) {
    for n in [1, 37, 4097, 257, 69630] {
        let original = mesh(n);
        let mut moved = original.clone();
        for (j, p) in moved.as_flattened_mut().iter_mut().enumerate() {
            p[0] += ((j % 13) as i32 - 6) as Float / 256.;
            p[2] -= p[1] / 4.;
        }
        let faces: Vec<[Index; 3]> = (0..n)
            .map(|j| std::array::from_fn(|k| (3 * n - 1 - j * 3 - k) as Index))
            .collect();
        let stride = if size_of::<Float>() == 4 { 32 } else { 56 };
        let records = if n == 4097 {
            bytes(&original, stride)
        } else {
            vec![]
        };
        let changed = if n == 4097 {
            bytes(&moved, stride)
        } else {
            vec![]
        };
        let cfg = BuildSettings {
            simd: if n == 69630 && matches!(kernel, CpuKernel::Neon | CpuKernel::Avx2) {
                SimdBuilder::native()
            } else {
                None
            },
            threads: 4,
            use_spatial_splits: n == 257,
            costs: if n == 1 || n == 69630 {
                SahCosts::default()
            } else {
                SahCosts {
                    traversal: 1.75,
                    intersection: 0.625,
                }
            },
            ..Default::default()
        };
        type Tree<'a, const W: usize> = b::DynamicCpuBvh<'a, W>;
        let mut tree = match n {
            37 => Tree::<M>::build_indexed(original.as_flattened(), &faces, cfg),
            4097 => Tree::<M>::build_strided(
                b::VertexSlice::new(&records, n * 3, stride).unwrap(),
                Some(&faces),
                cfg,
            ),
            _ => Tree::<M>::build(&original, cfg),
        };
        tree.set_kernel(kernel);
        snapshot(input, tree.packed(), n, "initial");
        if n == 257 {
            tree.optimize(3, 8);
            snapshot(input, tree.packed(), n, "spatial optimize");
            tree.set_leaf_quads(false);
            tree.optimize(1, 8);
            snapshot(input, tree.packed(), n, "spatial optimize without quad pricing");
            continue;
        }
        let ids = tree.binary().primitive_indices().to_vec();
        refit(&mut tree, &moved, &faces, &changed, stride);
        assert_eq!(tree.binary().primitive_indices(), ids);
        snapshot(input, tree.packed(), n, "refit");
        if n > 1 {
            tree.optimize(3, 8);
            snapshot(input, tree.packed(), n, "optimize");
        }
        refit(&mut tree, &original, &faces, &records, stride);
        snapshot(input, tree.packed(), n, "restore");
        if matches!(n, 37 | 4097) {
            assert!(tree.packed().leaf_quads());
            let save = |cpu: &b::CpuBvh<'_, M>| {
                let mut bytes = Vec::new();
                cpu.save(&mut bytes).unwrap();
                bytes
            };
            let mut previous = save(tree.packed());
            tree.set_leaf_quads(false);
            let w = size_of::<Index>();
            previous[4 + w + 120 + 5 * w] = 0;
            assert_eq!(save(tree.packed()), previous);
            assert!(!b::CpuBvh::<M>::load(&previous).unwrap().leaf_quads());
            refit(&mut tree, &original, &faces, &records, stride);
            snapshot(input, tree.packed(), n, "refit without quad pricing");
            tree.optimize(1, 8);
            snapshot(input, tree.packed(), n, "optimize without quad pricing");
            assert!(!tree.packed().leaf_quads());
            tree.set_leaf_quads(true);
            refit(&mut tree, &original, &faces, &records, stride);
            snapshot(input, tree.packed(), n, "restore quad pricing");
            assert!(b::CpuBvh::<M>::load(&save(tree.packed())).unwrap().leaf_quads());
        }
    }
}
