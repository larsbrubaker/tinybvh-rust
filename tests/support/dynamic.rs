use std::io::Read;
use tinybvh_rust::{BuildSettings, CpuKernel, SahCosts, SimdBuilder};

fn mesh(n: usize) -> Vec<b::Triangle> {
    if n == 69630 {
        let data = std::fs::read("cpp-reference/testdata/bunny.bin").unwrap();
        return data[4..]
            .as_chunks::<48>()
            .0
            .iter()
            .map(|tri| {
                std::array::from_fn(|j| {
                    std::array::from_fn(|k| {
                        let p = j * 16 + k * 4;
                        f32::from_ne_bytes(tri[p..p + 4].try_into().unwrap()) as Float
                    })
                })
            })
            .collect();
    }
    let mut seed = 47u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 16) as Float / 65536.
    };
    (0..n)
        .map(|_| {
            let p = [rand(), rand(), rand()];
            std::array::from_fn(|_| p.map(|x| x + rand() / 4.))
        })
        .collect()
}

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

fn snapshot<const M: usize>(input: &mut impl Read, cpu: &b::CpuBvh<'_, M>, n: usize, stage: &str) {
    let name = format!("{} CPU{M} n={n} {stage}", std::any::type_name::<Float>());
    let mut check = |expected: &[u8], field: &str, i: usize| {
        let mut buffer = [0; 64];
        let got = &mut buffer[..expected.len()];
        input
            .read_exact(got)
            .unwrap_or_else(|e| panic!("{name} {field} {i} {e}"));
        assert_eq!(got, expected, "{name} {field} {i} C++ vs Rust");
    };
    check(&cpu.sah_cost().to_ne_bytes(), "SAH", 0);
    check(&(cpu.lines().len() as u32).to_ne_bytes(), "blocks", 0);
    for (i, line) in cpu.lines().iter().enumerate() {
        check(&line.0, "block", i);
    }
    for i in 0..256 {
        let mut r = b::Ray::new(
            [(i % 16) as Float / 16., (i / 16) as Float / 16., 2.],
            [-0., 0., -1.],
            if i % 3 == 0 { 1. } else { 4. },
        );
        check(&[cpu.is_occluded(&r) as u8], "shadow", i);
        check(&cpu.intersect(&mut r).to_ne_bytes(), "cost", i);
        check(&r.hit.t.to_ne_bytes(), "t", i);
        if r.hit.t < 4. {
            check(&r.hit.u.to_ne_bytes(), "u", i);
            check(&r.hit.v.to_ne_bytes(), "v", i);
            check(&r.hit.prim.to_ne_bytes(), "primitive", i);
        }
    }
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
        snapshot(input, &tree.into_packed(), n, "restore");
    }
}
