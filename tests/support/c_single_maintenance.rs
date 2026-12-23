use super::{message, read};
use tinybvh_rust::{
    c_api::{last_error, Code, Quality, Settings, SingleGeometry, SingleHandle, BUILD_THREADED},
    CpuKernel, Ray, Triangle,
};

fn result(input: &mut &[u8], actual: Result<(), Code>) {
    let expected = u32::from_ne_bytes(read(input));
    assert_eq!(
        expected,
        actual.err().unwrap_or(Code::Success) as u32,
        "{}",
        last_error()
    );
    if expected != 0 {
        message(input, &last_error());
    }
}

fn snapshot(input: &mut &[u8], tree: &SingleHandle<'_>, mode: usize, phase: &str) {
    super::single_build::inspect::check(input, tree);
    let layout = tree.layout();
    assert_eq!(
        u64::from_ne_bytes(read(input)),
        tree.sah_cost().unwrap().to_bits(),
        "{layout:?} {mode} {phase} SAH"
    );
    for i in 0..256 {
        let mut ray = Ray::new(
            [
                (i % 16) as f32 * 0.5 + 0.125,
                (i / 16) as f32 * 0.5 + 0.125,
                3.,
            ],
            [-0., 0., -1.],
            if i % 5 != 0 { 4. } else { 2.5 },
        );
        assert_eq!(
            i32::from_ne_bytes(read(input)),
            i32::from(tree.is_occluded(&ray).unwrap()),
            "{layout:?} {mode} {phase} shadow {i}"
        );
        assert_eq!(
            i32::from_ne_bytes(read(input)),
            tree.intersect(&mut ray).unwrap(),
            "{layout:?} {mode} {phase} cost {i}"
        );
        let h = ray.hit;
        for field in [h.t.to_bits(), h.u.to_bits(), h.v.to_bits(), h.prim, h.inst] {
            assert_eq!(
                u32::from_ne_bytes(read(input)),
                field,
                "{layout:?} {mode} {phase} hit {i}"
            );
        }
    }
}

pub(super) fn mesh(phase: usize) -> [Triangle; 64] {
    std::array::from_fn(|i| {
        let cell = (i * (phase * 12 + 1)) % 64;
        std::array::from_fn(|j| {
            [
                (cell % 8 + usize::from(j == 1)) as f32,
                (cell / 8 + usize::from(j == 2)) as f32,
                ((i + phase) % 7) as f32 * 0.125,
            ]
        })
    })
}

#[repr(align(16))]
struct Records([u8; 192 * 32]);

fn records(mesh: &[Triangle; 64]) -> Records {
    let mut data = Records([0; 192 * 32]);
    for (vertex, record) in mesh
        .as_flattened()
        .iter()
        .zip(data.0.as_chunks_mut::<32>().0)
    {
        for (x, bytes) in vertex.iter().zip(record.as_chunks_mut::<4>().0) {
            bytes.copy_from_slice(&x.to_ne_bytes());
        }
    }
    data
}

pub fn check(input: &mut &[u8], kernel: CpuKernel) {
    let meshes = [mesh(0), mesh(1), mesh(2)];
    let buffers = meshes.each_ref().map(records);
    let faces: [[u32; 3]; 64] =
        std::array::from_fn(|i| std::array::from_fn(|j| ((63 - i) * 3 + j) as u32));
    for layout in [1, 3, 5] {
        for mode in 0..8 {
            let g = |phase: usize| SingleGeometry {
                vertices: Some(&buffers[phase].0),
                vertex_count: 192,
                vertex_stride: 32,
                indices: matches!(mode, 3 | 7).then_some(&faces[..]),
                prim_count: 64,
            };
            let mut tree = SingleHandle::new(layout).unwrap();
            tree.set_kernel(kernel);
            let mut s = Settings::default();
            if mode >= 5 {
                s.flags |= tinybvh_rust::c_api::BUILD_PRESPLIT;
            }
            if mode >= 6 {
                s.flags |= tinybvh_rust::c_api::BUILD_FULL_SWEEP;
            }
            tree.set_settings(Settings {
                flags: s.flags & !BUILD_THREADED,
                c_int: 1.25,
                c_trav: 1.5,
                optimize_iterations: 3,
                ..s
            })
            .unwrap();
            result(input, tree.refit(&meshes[0]));
            result(input, tree.optimize(0));
            match mode {
                1 => tree.build_indexed(meshes[0].as_flattened(), &faces, Quality::Default),
                2 | 3 | 7 => tree.build_strided(g(0), Quality::Default),
                4 => tree.build(&meshes[0], Quality::High),
                _ => tree.build(&meshes[0], Quality::Default),
            }
            .unwrap();
            snapshot(input, &tree, mode, "built");
            if mode == 0 {
                tree.set_settings(Settings {
                    c_int: 2.25,
                    c_trav: 1.75,
                    ..tree.settings()
                })
                .unwrap();
                snapshot(input, &tree, mode, "changed settings");
            }
            for phase in [1, 2] {
                let update = match mode {
                    1 => tree.refit_indexed(meshes[phase].as_flattened(), &faces),
                    2 | 3 | 7 => tree.refit_strided(g(phase)),
                    _ => tree.refit(&meshes[phase]),
                };
                result(input, update);
                if update == Err(Code::NotRefittable) {
                    assert!(matches!(mode, 4 | 5) && phase == 1);
                    break;
                }
                update.unwrap();
                snapshot(
                    input,
                    &tree,
                    mode,
                    if phase == 1 {
                        "deformed"
                    } else {
                        "refit after optimization"
                    },
                );
                if phase == 1 {
                    for n in [2, 0] {
                        let optimized = tree.optimize(n);
                        result(input, optimized);
                        optimized.unwrap();
                        snapshot(
                            input,
                            &tree,
                            mode,
                            if n == 0 {
                                "default iterations"
                            } else {
                                "two iterations"
                            },
                        );
                    }
                }
            }
        }
    }
}
