use super::{message, read, single_maintenance::mesh, CpuKernel};
use tinybvh_rust::c_api::{last_error, Code, Quality, SingleHandle, SingleInstance};
use tinybvh_rust::Ray;

fn status(input: &mut &[u8], result: Result<i32, Code>) {
    let actual = result.unwrap_or_else(|code| -(code as i32));
    assert_eq!(i32::from_ne_bytes(read(input)), actual);
    if actual < 0 {
        message(input, &last_error());
    }
}

pub fn check(input: &mut &[u8], kernel: CpuKernel) {
    // Run after the global error callback comparison in c_handle.
    if kernel == CpuKernel::Scalar {
        forced_avx2_bundle_validation();
    }
    let triangles = mesh(0);
    let mut cpu = SingleHandle::new(3).unwrap();
    cpu.set_kernel(kernel);
    cpu.build(&triangles, Quality::Default).unwrap();
    let mut top = SingleHandle::new(1).unwrap();
    top.set_kernel(kernel);
    top.build_tlas(&mut [SingleInstance::new(0)], &[&cpu])
        .unwrap();

    for (layout, tree) in [&cpu, &top].into_iter().enumerate() {
        for loose in [false, true] {
            for bad in [0, 7, 8, 35, 63, 64] {
                let mut flags = std::array::from_fn(|i| i % 3 == 1);
                let mut rays = std::array::from_fn(|i| {
                    let dx = if loose && i & 1 != 0 {
                        -0.03125
                    } else {
                        0.03125
                    };
                    let mut ray = Ray::new(
                        [(i % 8) as f32 + 0.25, (i / 8) as f32 + 0.25, 3.],
                        [dx, 0.03125, -1.],
                        if flags[i] { 0.5 } else { 4. },
                    );
                    ray.hit.u = 0.875;
                    ray.hit.v = 0.125;
                    ray.hit.prim = 1000 + i as u32;
                    ray.hit.inst = 2000 + i as u32;
                    if i == bad {
                        ray.hit.t = f32::from_bits(0x7fc01234);
                    }
                    ray
                });
                let mut records = rays.map(tinybvh_rust::c_api::SingleRay::from);
                for (i, record) in records.iter_mut().enumerate() {
                    record.hit.aux_data = i + 1;
                    record.hit.user = [i as u8; 56];
                }
                let mut record_flags = flags;
                let shadow = tree.is_occluded_bundle(&rays, &mut flags);
                status(input, shadow);
                assert_eq!(
                    tree.is_occluded_record_bundle(&records, &mut record_flags),
                    shadow
                );
                assert_eq!(record_flags, flags);
                assert_eq!(
                    read::<64>(input),
                    flags.map(u8::from),
                    "{layout} {loose} {bad}"
                );
                let closest = tree.intersect_bundle(&mut rays);
                status(input, closest);
                assert_eq!(tree.intersect_record_bundle(&mut records), closest);
                for (i, ray) in rays.iter().enumerate() {
                    let record = records[i];
                    let aux = record.hit.aux_data;
                    assert_eq!(aux, i + 1);
                    assert_eq!(record.hit.user, [i as u8; 56]);
                    assert_eq!(record.inst_idx, ray.inst_idx);
                    let h = ray.hit;
                    let words = [h.t.to_bits(), h.u.to_bits(), h.v.to_bits(), h.prim, h.inst];
                    let r = record.hit;
                    assert_eq!(
                        [r.t.to_bits(), r.u.to_bits(), r.v.to_bits(), r.prim, r.inst],
                        words
                    );
                    assert_eq!(
                        words.map(|_| u32::from_ne_bytes(read(input))),
                        words,
                        "layout={layout} loose={loose} bad={bad} lane={i}"
                    );
                }
            }
        }
    }
}

fn forced_avx2_bundle_validation() {
    let triangles = mesh(0);
    let mut cpu = SingleHandle::new(3).unwrap();
    cpu.set_kernel(CpuKernel::Avx2);
    cpu.build(&triangles, Quality::Default).unwrap();
    let mut top = SingleHandle::new(1).unwrap();
    top.set_kernel(CpuKernel::Avx2);
    top.build_tlas(&mut [SingleInstance::new(0)], &[&cpu])
        .unwrap();
    for tree in [&cpu, &top] {
        let mut rays = [Ray::new([0.25, 0.25, 3.], [0.03125, 0.03125, -1.], 4.); 64];
        rays[35].hit.t = f32::NAN;
        let mut flags = [false; 64];
        tree.is_occluded_bundle(&rays, &mut flags).unwrap();
        assert_eq!(flags, std::array::from_fn(|i| i != 35));
        let mut coherent = rays;
        tree.intersect_bundle(&mut coherent).unwrap();
        assert!(coherent[35].hit.t.is_nan());
        assert_eq!(coherent[0].hit.t, 3.);
        // Only packet 4 uses the checked fallback. Earlier hits must stay private.
        rays[32].direction[0] *= -1.;
        flags.fill(false);
        assert_eq!(tree.is_occluded_bundle(&rays, &mut flags), Err(Code::Fatal));
        assert_eq!(flags, [false; 64]);
        assert_eq!(tree.intersect_bundle(&mut rays), Err(Code::Fatal));
        assert_eq!(rays[0].hit.t, 4.);
        assert_eq!(rays[32].hit.t, 4.);
    }
}
