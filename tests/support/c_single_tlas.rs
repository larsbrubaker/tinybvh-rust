use super::{message, read, single_build::inspect, single_maintenance::mesh, CpuKernel};
use tinybvh_rust::c_api::{last_error, Code, Quality, SingleHandle, SingleInstance};
use tinybvh_rust::Ray;

fn rejected(input: &mut &[u8], result: Result<(), Code>) {
    let code = result.unwrap_err();
    assert_eq!(u32::from_ne_bytes(read(input)), code as u32);
    message(input, &last_error());
}

fn fields(input: &mut &[u8], item: &SingleInstance) {
    assert_eq!(read::<160>(input), item.to_ne_bytes()[..160]);
}

fn bounds_tlas(input: &mut &[u8], regular: &SingleHandle<'_>, kernel: CpuKernel) {
    let mut boxes = SingleHandle::new(1).unwrap();
    boxes.set_kernel(kernel);
    boxes
        .build_aabbs(&[[[-1., -2., -1.], [2., 2., 1.]]])
        .unwrap();
    let mut top = SingleHandle::new(1).unwrap();
    top.set_kernel(kernel);
    let mut items = [SingleInstance::new(0), SingleInstance::new(1)];
    items[0].mask = 1;
    items[1].mask = 2;
    items[1].transform[0] = -2.;
    items[1].transform[1] = 0.25;
    items[1].transform[11] = 3.;
    for count in 1..=2 {
        top.build_tlas(&mut items[..count], &[regular, &boxes])
            .unwrap();
        for item in &items[..count] {
            fields(input, item);
        }
        inspect::check(input, &top);
        assert_eq!(
            u64::from_ne_bytes(read(input)),
            top.sah_cost().unwrap().to_bits()
        );
        let mut ray = Ray::new([0.125, 0.125, 7.], [0., 0., -1.], 8.);
        ray.mask = 1;
        assert_eq!(
            i32::from_ne_bytes(read(input)),
            i32::from(top.is_occluded(&ray).unwrap())
        );
        assert_eq!(
            i32::from_ne_bytes(read(input)),
            top.intersect(&mut ray).unwrap()
        );
        assert_eq!(ray.hit.t, 7.);
        check_hit(input, ray, 1, count);
    }
}

pub fn check(input: &mut &[u8], kernel: CpuKernel) {
    let meshes = [mesh(0), mesh(1), mesh(2)];
    let mut a = SingleHandle::new(1).unwrap();
    let mut b = SingleHandle::new(3).unwrap();
    let mut c = SingleHandle::new(5).unwrap();
    let empty = SingleHandle::new(1).unwrap();
    for (h, mesh) in [&mut a, &mut b, &mut c].into_iter().zip(&meshes) {
        h.set_kernel(kernel);
        h.build(mesh, Quality::Default).unwrap();
    }
    bounds_tlas(input, &a, kernel);
    let blases = [&a, &b, &c];
    let mut bad = SingleHandle::new(3).unwrap();
    let mut top = SingleHandle::new(1).unwrap();
    top.set_kernel(kernel);
    let mut items: [SingleInstance; 12] = std::array::from_fn(|i| {
        let mut item = SingleInstance::new((i / 4) as u32);
        fields(input, &item);
        item.transform[0] = if i & 1 != 0 { -1. } else { 1. };
        item.transform[1] = 0.125;
        item.transform[3] = ((i & 1) * 18) as f32;
        item.transform[5] = 0.75;
        item.transform[7] = (((i >> 1) & 1) * 7) as f32;
        item.transform[10] = 1.5;
        item.transform[11] = ((i / 4) * 2) as f32;
        item.mask = 1 << (i / 4);
        item
    });
    rejected(input, bad.build_tlas(&mut items, &blases));
    rejected(input, top.build_tlas(&mut [], &blases));
    rejected(input, top.build_tlas(&mut items, &[]));
    rejected(input, top.build_tlas(&mut items, &[&a, &b, &empty]));
    items[6].blas_index = u32::MAX;
    rejected(input, top.build_tlas(&mut items, &blases));
    items[6].blas_index = 1;
    top.build_tlas(&mut items, &blases).unwrap();
    for item in &items {
        fields(input, item)
    }
    rejected(input, top.refit(&meshes[0]));
    rejected(input, top.optimize(1));
    inspect::check(input, &top);
    assert_eq!(
        u64::from_ne_bytes(read(input)),
        top.sah_cost().unwrap().to_bits()
    );
    let mut hits = [0; 12];
    for mask in 0..8 {
        for i in 0..1024 {
            let mut ray = query(i, mask);
            let limit = ray.hit.t;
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
            check_hit(input, ray, mask, i);
            let h = ray.hit;
            assert_eq!(shadow, h.t < limit);
            if shadow {
                assert_ne!(items[h.inst as usize].mask & mask, 0);
                hits[h.inst as usize] += 1;
            }
        }
        let mut rays: [Ray; 64] = std::array::from_fn(|i| query((i / 8) * 128 + (i % 8) * 4, mask));
        let mut flags = [false; 64];
        let shadow_cost = top.is_occluded_bundle(&rays, &mut flags).unwrap();
        let cost = top.intersect_bundle(&mut rays).unwrap();
        assert_eq!(
            i32::from_ne_bytes(read(input)),
            shadow_cost,
            "bundle shadow cost {mask}"
        );
        assert_eq!(i32::from_ne_bytes(read(input)), cost, "bundle cost {mask}");
        assert_eq!(read(input), flags.map(u8::from), "bundle flags {mask}");
        for (i, ray) in rays.into_iter().enumerate() {
            check_hit(input, ray, mask, i);
        }
    }
    assert!(hits.iter().all(|&count| count > 0));
}

fn query(i: usize, mask: u32) -> Ray {
    let mut ray = Ray::new(
        [
            (i % 32) as f32 * 0.625 + 0.125,
            (i / 32) as f32 * 0.5 + 0.125,
            7.,
        ],
        [-0., 0., -1.],
        if !i.is_multiple_of(5) { 8. } else { 2.5 },
    );
    ray.mask = mask;
    ray
}

fn check_hit(input: &mut &[u8], ray: Ray, mask: u32, i: usize) {
    let h = ray.hit;
    for field in [h.t.to_bits(), h.u.to_bits(), h.v.to_bits(), h.prim, h.inst] {
        assert_eq!(u32::from_ne_bytes(read(input)), field, "hit {mask} {i}");
    }
}
