use super::{inspect, message, read, CpuKernel, Ray, Triangle};
use tinybvh_rust::c_api::{last_error, Code, DoubleHandle, DoubleInstance, Quality};

fn rejected(input: &mut &[u8], result: Result<(), Code>) {
    let code = result.unwrap_err();
    assert_eq!(u32::from_ne_bytes(read(input)), code as u32);
    message(input, &last_error());
}

fn fields(input: &mut &[u8], item: &DoubleInstance) {
    assert_eq!(read::<316>(input), item.to_ne_bytes()[..316]);
}

pub fn check(input: &mut &[u8], kernel: CpuKernel) {
    let meshes: [[Triangle; 64]; 2] = std::array::from_fn(|phase| {
        std::array::from_fn(|i| {
            let cell = (i * (phase * 12 + 1)) % 64;
            std::array::from_fn(|j| {
                [
                    (cell % 8 + usize::from(j == 1)) as f64,
                    (cell / 8 + usize::from(j == 2)) as f64,
                    ((i + phase) % 7) as f64 * 0.125,
                ]
            })
        })
    });
    let mut a = DoubleHandle::new(101).unwrap();
    let mut b = DoubleHandle::new(102).unwrap();
    let empty = DoubleHandle::new(101).unwrap();
    b.set_kernel(kernel);
    a.build(&meshes[0], Quality::Default).unwrap();
    b.build(&meshes[1], Quality::Default).unwrap();
    let blases = [&a, &b];
    let mut bad = DoubleHandle::new(102).unwrap();
    let mut top = DoubleHandle::new(101).unwrap();
    let mut items: [DoubleInstance; 8] = std::array::from_fn(|i| {
        let mut item = DoubleInstance::new((i / 4) as u64);
        fields(input, &item);
        item.transform[0] = if i & 1 != 0 { -1. } else { 1. };
        item.transform[1] = 0.125;
        item.transform[3] = ((i & 1) * 18) as f64;
        item.transform[5] = 0.75;
        item.transform[7] = (((i >> 1) & 1) * 7) as f64;
        item.transform[10] = 1.5;
        item.transform[11] = ((i / 4) * 2) as f64;
        item.mask = 1 << (i / 4);
        item
    });
    rejected(input, bad.build_tlas(&mut items, &blases));
    rejected(input, top.build_tlas(&mut [], &blases));
    rejected(input, top.build_tlas(&mut items, &[]));
    rejected(input, top.build_tlas(&mut items, &[&a, &empty]));
    items[6].blas_index = u64::MAX;
    rejected(input, top.build_tlas(&mut items, &blases));
    items[6].blas_index = 1;
    top.build_tlas(&mut items, &blases).unwrap();
    for item in &items {
        fields(input, item)
    }
    rejected(input, top.refit(&meshes[0]));
    rejected(input, top.optimize(1));
    rejected(input, top.save_bytes().map(drop));
    inspect::check(input, &top);
    assert_eq!(
        u64::from_ne_bytes(read(input)),
        top.sah_cost().unwrap().to_bits()
    );
    let mut hits = [0; 8];
    for mask in 0..4 {
        for i in 0..1024 {
            let limit = if i % 5 != 0 { 6. } else { 2.5 };
            let mut ray = Ray::new(
                [
                    (i % 32) as f64 * 0.625 + 0.125,
                    (i / 32) as f64 * 0.5 + 0.125,
                    5.,
                ],
                [-0., 0., -1.],
                limit,
            );
            ray.mask = mask;
            let shadow = top.is_occluded(&ray).unwrap();
            assert_eq!(
                i32::from_ne_bytes(read(input)),
                i32::from(shadow),
                "shadow {mask} {i}"
            );
            assert_eq!(
                i32::from_ne_bytes(read(input)),
                top.intersect(&mut ray).unwrap(),
                "cost {mask} {i}"
            );
            let h = ray.hit;
            for field in [h.t.to_bits(), h.u.to_bits(), h.v.to_bits(), h.prim, h.inst] {
                assert_eq!(u64::from_ne_bytes(read(input)), field, "hit {mask} {i}");
            }
            // The reference restores its temporary traversal instance ID.
            assert_eq!(u64::from_ne_bytes(read(input)), 0);
            assert_eq!(shadow, h.t < limit);
            if shadow {
                assert_ne!(items[h.inst as usize].mask & mask, 0);
                hits[h.inst as usize] += 1;
            }
        }
    }
    assert!(hits.iter().all(|&count| count > 0));
}
