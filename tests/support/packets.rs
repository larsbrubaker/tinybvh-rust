use super::Records;
use tinybvh_rust::{Bvh, CpuBvh, CpuKernel, Instance, Ray, Vec3};

pub(super) fn compare(input: &mut Records<'_>, verts: &[Vec3], indices: &[u32], maps: &[u32]) {
    let mut tree = if indices.is_empty() {
        CpuBvh::<4>::build(verts.as_chunks::<3>().0, 1)
    } else {
        CpuBvh::<4>::build_indexed(verts, indices.as_chunks::<3>().0, 1)
    };
    if !maps.is_empty() {
        tree.set_opacity_micro_maps(maps, 4)
    }
    tree.set_kernel(CpuKernel::Avx2);
    check(input, None, &tree, false);
    let mut group: [_; 4] = std::array::from_fn(|_| {
        Instance::from_cpu4(&tree, std::array::from_fn(|_| input.component()))
    });
    check(input, Some(&Bvh::build_instances(&group)), &tree, false);
    for (j, inst) in group.iter_mut().enumerate() {
        inst.mask = 1u32 << (28 + j);
    }
    let weighted = Bvh::build_instances_configured(
        &group,
        tinybvh_rust::BuildSettings {
            costs: tinybvh_rust::SahCosts {
                traversal: 2.75,
                intersection: 0.625,
            },
            ..Default::default()
        },
    );
    check(input, Some(&weighted), &tree, true);
}

fn check(input: &mut Records<'_>, top: Option<&Bvh<'_>>, tree: &CpuBvh<'_, 4>, masked: bool) {
    for batch in 0..128 {
        let mut rays = std::array::from_fn(|_| {
            let mut ray = Ray::new(
                std::array::from_fn(|_| input.component()),
                std::array::from_fn(|_| input.component()),
                input.component(),
            );
            ray.hit.prim = 1234567;
            ray.hit.inst = 17;
            ray.hit.u = 0.25;
            ray.hit.v = 0.75;
            ray
        });
        if masked {
            rays[0].mask = (batch % 16) << 28;
        }
        let mut flags = [false; 64];
        let (any, closest) = if let Some(t) = top {
            (
                t.is_occluded_bundle_avx2(&rays, &mut flags),
                t.intersect_bundle_avx2(&mut rays),
            )
        } else {
            (
                tree.is_occluded_bundle(&rays, &mut flags),
                tree.intersect_bundle(&mut rays),
            )
        };
        let tlas = top.is_some();
        assert_eq!(
            any,
            i32::from_ne_bytes(input.take()),
            "shadow cost batch {batch} TLAS {tlas}"
        );
        assert_eq!(
            closest,
            i32::from_ne_bytes(input.take()),
            "closest cost batch {batch} TLAS {tlas}"
        );
        for (i, r) in rays.iter().enumerate() {
            let h = r.hit;
            assert_eq!(
                flags[i] as u8,
                input.take::<1>()[0],
                "shadow batch {batch} TLAS {tlas} ray {i}"
            );
            let fields = [h.t.to_bits(), h.u.to_bits(), h.v.to_bits(), h.prim, h.inst];
            assert_eq!(
                fields,
                std::array::from_fn(|_| u32::from_ne_bytes(input.take())),
                "batch {batch} TLAS {tlas} ray {i}"
            );
        }
    }
}

#[test]
fn coherent_mixed_and_masked_packets() {
    let tri = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let mut tree = CpuBvh::<4>::build(&[tri, tri], 1);
    tree.set_kernel(CpuKernel::Avx2);
    let mut input = [Ray::new([0.25, 0.25, 1.], [0., -0., -1.], 2.); 64];
    input[0].hit.t = 1.;
    input[0].hit.prim = 999;
    input[0].hit.inst = 12;
    let mut flags = [true; 64];
    assert_eq!(tree.is_occluded_bundle(&input, &mut flags), 1);
    assert!(!flags[0] && flags[1..].iter().all(|v| *v));
    let mut rays = input;
    assert_eq!(tree.intersect_bundle(&mut rays), 1);
    assert_eq!(rays[0], input[0]);
    assert!(rays[1..].iter().all(|r| r.hit.t == 1. && r.hit.prim == 0));
    let mut mixed = input;
    for r in mixed.iter_mut().step_by(2) {
        r.direction[2] = 1.;
    }
    assert_eq!(tree.is_occluded_bundle(&mixed, &mut flags), 64);
    assert_eq!(flags, std::array::from_fn(|i| i % 2 == 1));

    let identity = std::array::from_fn(|i| if i % 5 == 0 { 1. } else { 0. });
    let mut instances = [Instance::from_cpu4(&tree, identity); 2];
    instances[0].mask = 1;
    instances[1].mask = 2;
    let top = Bvh::build_instances(&instances);
    input[0].mask = 2;
    top.intersect_bundle_avx2(&mut input);
    assert_eq!(input[0].hit.inst, 12);
    assert!(input[1..].iter().all(|r| r.hit.inst == 1));
    input[0].mask = 0;
    for r in &mut input {
        r.hit.t = 2.;
    }
    top.is_occluded_bundle_avx2(&input, &mut flags);
    assert_eq!(flags, [false; 64]);
    tree.set_opacity_micro_maps(&[0; 2], 4);
    assert_eq!(tree.is_occluded_bundle(&input, &mut flags), 64);
    assert_eq!(flags, [false; 64]);
}
