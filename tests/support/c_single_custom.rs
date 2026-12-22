use super::{cache_protocol::status, read, single_build::inspect, single_maintenance::mesh};
use tinybvh_rust::{
    c_api::{Layout, Quality, SingleHandle, SingleInstance},
    CpuKernel, CustomGeometry, Hit, Ray, Vec3,
};

#[derive(Debug)]
struct Disks {
    count: usize,
    radius: f32,
}

impl CustomGeometry for Disks {
    fn primitive_count(&self) -> usize {
        self.count
    }

    fn bounds(&self, id: u32) -> (Vec3, Vec3) {
        let [x, y, z] = [(id % 8) as f32, (id / 8) as f32, (id % 7) as f32 * 0.125];
        ([x, y, z], [x + 1., y + 1., z + 0.125])
    }

    fn intersect(&self, ray: &Ray, id: u32) -> Option<Hit> {
        let ([x, y, z], _) = self.bounds(id);
        let t = ray.origin[2] - (z + 0.0625);
        let u = ray.origin[0] - (x + 0.5);
        let v = ray.origin[1] - (y + 0.5);
        (t > 0. && t < ray.hit.t && u * u + v * v <= self.radius * self.radius).then_some(Hit {
            t,
            u,
            v,
            prim: id + (ray.hit.inst << 8) + (ray.inst_idx << 16),
            inst: 999,
        })
    }
}

fn snapshot(input: &mut &[u8], h: &SingleHandle<'_>, shifted: bool) -> usize {
    inspect::check(input, h);
    assert_eq!(
        u64::from_ne_bytes(read(input)),
        h.sah_cost().unwrap().to_bits()
    );
    let mut hits = [0; 2];
    for i in 0..256 {
        let dx = if shifted && i & 2 != 0 { 10. } else { 0. };
        let mut ray = Ray::new(
            [
                (i % 16) as f32 * 0.5 + 0.125 + dx,
                (i / 16) as f32 * 0.5 + 0.125,
                3.,
            ],
            [-0., 0., -1.],
            if i % 5 != 0 { 4. } else { 2.5 },
        );
        if i & 1 != 0 {
            ray.hit.inst = 222;
        }
        ray.inst_idx = if i & 4 != 0 { 17 } else { 0 };
        let before = ray;
        let shadow = h.is_occluded(&ray).unwrap();
        assert_eq!(ray, before);
        assert_eq!(
            i32::from_ne_bytes(read(input)),
            i32::from(shadow),
            "shadow {i}"
        );
        let limit = ray.hit.t;
        assert_eq!(
            i32::from_ne_bytes(read(input)),
            h.intersect(&mut ray).unwrap(),
            "cost {i}"
        );
        assert_eq!(ray.inst_idx, before.inst_idx);
        let hit = ray.hit;
        for field in [
            hit.t.to_bits(),
            hit.u.to_bits(),
            hit.v.to_bits(),
            hit.prim,
            hit.inst,
        ] {
            assert_eq!(u32::from_ne_bytes(read(input)), field, "ray {i} {hit:?}");
        }
        assert_eq!(shadow, hit.t < limit);
        if shadow {
            let slot = usize::from(dx != 0.);
            assert_eq!(
                hit.inst,
                if shifted {
                    slot as u32
                } else {
                    before.inst_idx
                }
            );
            hits[slot] += 1;
        } else {
            assert_eq!(ray, before);
        }
    }
    assert!(hits[0] > 0 && (!shifted || hits[1] > 0));
    hits.iter().sum()
}

pub fn check(input: &mut &[u8], kernel: CpuKernel) {
    let small = Disks {
        count: 64,
        radius: 0.25,
    };
    let large = Disks {
        count: 64,
        radius: 0.4375,
    };
    let empty = Disks {
        count: 0,
        radius: 0.,
    };
    let boxes: [[Vec3; 2]; 64] = std::array::from_fn(|i| {
        let (lo, hi) = small.bounds(i as u32);
        [lo, hi]
    });
    for layout in [Layout::Cpu4, Layout::Cpu8] {
        let mut h = SingleHandle::new(layout as i32).unwrap();
        status(input, h.set_custom_geometry(Some(&small)));
        status(input, h.build_custom(&small));
        status(input, h.build_aabbs(&boxes));
    }
    let triangles = mesh(0);
    let faces: [[u32; 3]; 64] =
        std::array::from_fn(|i| std::array::from_fn(|j| (3 * i + j) as u32));
    let mut h = SingleHandle::new(Layout::Bvh as i32).unwrap();
    h.set_kernel(kernel);
    status(input, h.build_custom(&empty));
    status(input, h.build_aabbs(&[]));
    h.set_custom_geometry(Some(&small)).unwrap();
    inspect::check_fresh(input, &h);
    // Identical bounds, different radii. The provider must not replace the callbacks.
    h.build_custom(&large).unwrap();
    let n = snapshot(input, &h, false);
    status(input, h.save_bytes().map(drop));
    status(input, h.refit(&triangles));
    status(input, h.optimize(2));
    assert_eq!(snapshot(input, &h, false), n);
    h.build_aabbs(&boxes).unwrap();
    assert_eq!(snapshot(input, &h, false), n);
    h.set_custom_geometry(None).unwrap();
    inspect::check(input, &h);
    h.build_custom(&small).unwrap();
    inspect::check(input, &h);
    let image = super::cache_protocol::file(input);
    let saved = h.save_bytes().unwrap();
    super::cache_fields::compare(image, &saved, 4, "bounds");
    super::single_cache::payload(image, &saved, false);
    let mut ray = Ray::new([0.5, 0.5, 3.], [0., 0., -1.], 4.);
    let before = ray;
    assert_eq!(
        h.intersect(&mut ray),
        Err(tinybvh_rust::c_api::Code::InvalidArgument)
    );
    assert_eq!(ray, before);
    assert_eq!(
        h.is_occluded(&ray),
        Err(tinybvh_rust::c_api::Code::InvalidArgument)
    );
    assert!(h.set_custom_geometry(Some(&empty)).is_err());
    h.set_custom_geometry(Some(&large)).unwrap();
    let big = snapshot(input, &h, false);
    assert!(big > n);
    {
        let mut top = SingleHandle::new(Layout::Bvh as i32).unwrap();
        top.set_kernel(kernel);
        let mut items = [SingleInstance::new(0); 2];
        items[1].transform[3] = 10.;
        top.build_tlas(&mut items, &[&h]).unwrap();
        assert_eq!(snapshot(input, &top, true), big);
    }
    h.build(&triangles, Quality::Default).unwrap();
    let triangles_hit = snapshot(input, &h, false);
    h.set_custom_geometry(Some(&small)).unwrap();
    let overridden = snapshot(input, &h, false);
    assert_ne!(overridden, triangles_hit);
    status(input, h.refit(&triangles));
    assert_eq!(snapshot(input, &h, false), overridden);
    h.set_custom_geometry(None).unwrap();
    assert_eq!(snapshot(input, &h, false), triangles_hit);
    h.build_indexed(triangles.as_flattened(), &faces, Quality::Default)
        .unwrap();
    h.set_custom_geometry(Some(&large)).unwrap();
    assert_eq!(snapshot(input, &h, false), triangles_hit);
    status(input, h.save_bytes().map(drop));
    h.set_custom_geometry(None).unwrap();
    assert_eq!(snapshot(input, &h, false), triangles_hit);
}
