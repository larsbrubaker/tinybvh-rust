#[path = "support/kernels.rs"]
mod kernels;
use std::process::Command;
use tinybvh_rust::CpuKernel;
macro_rules! check {
    ($module:ident,$f:ty,$idx:ty,$path:path) => {
        mod $module {
            use $path as b;
            pub fn compare<const M: usize>(input: &mut &[u8], kernel: tinybvh_rust::CpuKernel) {
                for n in [1, 3, 4, 37, 32768] {
                    let mut seed = 47u32;
                    let mut rnd = || {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        (seed >> 16) as $f / 65536.
                    };
                    let mut mesh: Vec<b::Triangle> = (0..n)
                        .map(|_| {
                            let p = [rnd(), rnd(), rnd()];
                            std::array::from_fn(|_| p.map(|v| v + rnd() / 4.))
                        })
                        .collect();
                    // Four coincident triangles expose the scalar vs SIMD
                    // lane tie break and the strict upper distance limit.
                    if n == 4 {
                        mesh.fill([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]);
                    }
                    let mut moved = mesh.clone();
                    for v in moved.as_flattened_mut() {
                        v[1] = v[0] - v[1] * 2.;
                    }
                    let faces: Vec<[$idx; 3]> = (0..n)
                        .map(|i| std::array::from_fn(|k| (3 * n - 1 - 3 * i - k) as $idx))
                        .collect();
                    let mut tree = if n == 37 {
                        b::Bvh::build_indexed(mesh.as_flattened(), &faces)
                    } else {
                        b::Bvh::build(&mesh)
                    };
                    let mut cpu = if n == 37 {
                        b::CpuBvh::<M>::build_indexed(mesh.as_flattened(), &faces, 4)
                    } else {
                        b::CpuBvh::<M>::build(&mesh, 4)
                    };
                    if n <= 37 {
                        let stride = if size_of::<$f>() == 4 { 32 } else { 56 };
                        let mut bytes = Vec::new();
                        for v in mesh.as_flattened() {
                            for x in v {
                                bytes.extend(x.to_ne_bytes());
                            }
                            bytes.resize(bytes.len() + stride - size_of::<b::Vec3>(), 0x91);
                        }
                        let v = b::VertexSlice::new(&bytes, n * 3, stride).unwrap();
                        for (k, alt) in [
                            b::CpuBvh::<M>::build_strided(v, None, 4),
                            b::CpuBvh::<M>::build_strided(v, Some(&faces), 4),
                            b::CpuBvh::<M>::build_hq_strided(v, None, 4),
                            b::CpuBvh::<M>::build_hq_strided(v, Some(&faces), 4),
                            b::CpuBvh::<M>::build_hq_indexed(mesh.as_flattened(), &faces, 4),
                            b::CpuBvh::<M>::build_hq(&mesh, 4),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            let (count, rest) = input.split_at(4);
                            assert_eq!(
                                u32::from_ne_bytes(count.try_into().unwrap()) as usize,
                                alt.lines().len(),
                                "M={M} n={n} variant={k}"
                            );
                            *input = rest;
                            for (i, line) in alt.lines().iter().enumerate() {
                                let (block, rest) = input.split_at(64);
                                assert_eq!(block, line.0, "M={M} n={n} variant={k} block={i}");
                                *input = rest;
                            }
                        }
                    }
                    let mut cache = Vec::new();
                    cpu.save(&mut cache).unwrap();
                    let restored = b::CpuBvh::<M>::load(&cache).unwrap();
                    assert_eq!(restored.node_count(), cpu.node_count());
                    assert_eq!(restored.sah_cost().to_bits(), cpu.sah_cost().to_bits());
                    assert_eq!(restored.lines(), cpu.lines());
                    cpu.set_kernel(kernel);
                    if n == 32768 {
                        assert_eq!(cpu.lines(), b::CpuBvh::<M>::build(&mesh, 1).lines());
                    }
                    let mut packed = Vec::new();
                    packed.extend((cpu.lines().len() as u32).to_ne_bytes());
                    for line in cpu.lines() {
                        packed.extend(line.0);
                    }
                    let boundary = packed.len();
                    let mut rays: Vec<_> = (0..1024)
                        .map(|_| {
                            b::Ray::new(
                                [rnd(), rnd(), rnd()],
                                [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5],
                                b::FAR,
                            )
                        })
                        .collect();
                    if n == 4 {
                        for (j, r) in rays.iter_mut().enumerate() {
                            *r = b::Ray::new(
                                [r.origin[0], r.origin[1], 1.],
                                [-0., 0., -1.],
                                if j % 3 == 0 { 1. } else { 2. },
                            );
                        }
                    }
                    let flags = cpu.occluded_batch(&rays, 4);
                    let mut batch = rays.clone();
                    let costs = cpu.intersect_batch(&mut batch, 4);
                    for (i, mut ray) in rays.into_iter().enumerate() {
                        assert_eq!(cpu.is_occluded(&ray), flags[i]);
                        assert_eq!(cpu.intersect(&mut ray), costs[i]);
                        assert_eq!(ray.hit, batch[i].hit);
                        packed.push(flags[i] as u8);
                        packed.extend(costs[i].to_ne_bytes());
                        packed.extend(ray.hit.t.to_ne_bytes());
                        if ray.hit.t < 1000. {
                            packed.extend(ray.hit.u.to_ne_bytes());
                            packed.extend(ray.hit.v.to_ne_bytes());
                            packed.extend(ray.hit.prim.to_ne_bytes());
                        }
                    }
                    let (expected, rest) = input.split_at(packed.len());
                    if let Some(i) = expected.iter().zip(&packed).position(|(a, b)| a != b) {
                        panic!(
                            "packed {} M={M} n={n} byte={i} rays start={boundary} cpp={} rust={}",
                            stringify!($f),
                            expected[i],
                            packed[i]
                        );
                    }
                    *input = rest;
                    for limit in [0, 2, 3, 4] {
                        let mut w = match limit {
                            2 => {
                                let weights: Vec<_> = (0..tree.nodes().len())
                                    .map(|i| (1 + i % 16) as $f / 16.)
                                    .collect();
                                b::Mbvh::<M>::with_probabilities(&tree, 2, &weights, 0)
                            }
                            3 => b::Mbvh::<M>::for_cpu_layout(&mut tree, 0),
                            _ => {
                                let w = b::Mbvh::<M>::from_bvh(&tree, limit);
                                assert_eq!(
                                    w.nodes(),
                                    b::Mbvh::<M>::with_threads(&tree, limit, 1).nodes()
                                );
                                w
                            }
                        };
                        if limit == 4 {
                            if n == 37 {
                                tree.refit_indexed(moved.as_flattened(), &faces);
                            } else {
                                tree.refit(&moved);
                            }
                            w.refit(&tree);
                        }
                        let mut out = Vec::new();
                        let layout = w.block_layout(M as u32 / 2, 3);
                        out.extend((layout.order.len() as $idx).to_ne_bytes());
                        for i in layout.order {
                            out.extend(i.to_ne_bytes());
                            out.extend(layout.blocks[i as usize].to_ne_bytes());
                            out.extend(layout.base[i as usize].to_ne_bytes());
                        }
                        out.extend((w.nodes().len() as $idx).to_ne_bytes());
                        for root in [0, 1] {
                            out.extend(w.leaf_count(root).to_ne_bytes());
                            out.extend(w.sah_cost(root).to_ne_bytes());
                        }
                        let mut seen = vec![false; n];
                        for a in w.nodes() {
                            for x in a.min {
                                out.extend(x.to_ne_bytes());
                            }
                            out.extend(a.first_tri.to_ne_bytes());
                            for x in a.max {
                                out.extend(x.to_ne_bytes());
                            }
                            out.extend(a.tri_count.to_ne_bytes());
                            for j in a.child {
                                out.extend(j.to_ne_bytes());
                            }
                            out.extend(a.child_count.to_ne_bytes());
                            for i in a.first_tri..a.first_tri + a.tri_count {
                                assert!(!std::mem::replace(&mut seen[i as usize], true));
                            }
                        }
                        assert!(seen.into_iter().all(|x| x));
                        let (expected, rest) = input.split_at(out.len());
                        if let Some(i) = expected.iter().zip(&out).position(|(x, y)| x != y) {
                            panic!(
                                "{} M={M} n={n} limit={limit} byte={i} cpp={} rust={}",
                                stringify!($f),
                                expected[i],
                                out[i]
                            );
                        }
                        *input = rest;
                    }
                }
            }
        }
    };
}
check!(single, f32, u32, tinybvh_rust);
check!(double, f64, u64, tinybvh_rust::double);
#[test]
fn wide_node_fields_and_costs() {
    compare_layout(CpuKernel::Scalar);
    if cfg!(target_arch = "aarch64") {
        compare_layout(CpuKernel::Neon);
    }
}
#[cfg(target_arch = "x86_64")]
#[test]
fn x86_packed_kernels() {
    kernels::x86(compare_layout);
}
fn compare_layout(kernel: tinybvh_rust::CpuKernel) {
    let exe = format!("target/mbvh-{}-{kernel:?}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(kernels::flags(kernel))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/wide.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let result = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(result.status.success());
    let mut input = result.stdout.as_slice();
    single::compare::<4>(&mut input, kernel);
    single::compare::<8>(&mut input, kernel);
    double::compare::<4>(&mut input, kernel);
    double::compare::<8>(&mut input, kernel);
    assert!(input.is_empty());
}

#[test]
fn large_parallel_collapse_matches_serial() {
    use tinybvh_rust::{Bvh, Mbvh};
    let mesh: Vec<_> = (0..65536)
        .map(|i| {
            let x = (i % 256) as f32;
            let y = (i / 256) as f32;
            [[x, y, 0.], [x + 0.5, y, 0.], [x, y + 0.5, 0.]]
        })
        .collect();
    let tree = Bvh::build_quick(&mesh);
    assert!(tree.nodes().len() >= 100_000);
    let a = Mbvh::<8>::with_threads(&tree, 4, 1);
    let b = Mbvh::<8>::with_threads(&tree, 4, 0);
    assert!(a.nodes() == b.nodes());
    assert_eq!(a.sah_cost(0).to_bits(), b.sah_cost(0).to_bits());
}
