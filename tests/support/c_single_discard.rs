use super::super::{message, read, single_build::inspect};
use tinybvh_rust::{c_api::*, CpuKernel, Ray, Triangle};

fn status(input: &mut &[u8], value: i32) {
    assert_eq!(i32::from_ne_bytes(read(input)), value, "{}", last_error());
    message(input, &last_error());
}

fn code(input: &mut &[u8], result: Result<(), Code>) {
    status(input, result.err().unwrap_or(Code::Success) as i32);
}

fn bundles(input: &mut &[u8], h: &SingleHandle<'_>) {
    let mut rays = std::array::from_fn(|i| {
        Ray::new(
            [(i % 8) as f32 + 0.125, (i / 8) as f32 + 0.125, 2.],
            [0., 0., -1.],
            if i % 3 == 0 { 1. } else { 4. },
        )
    });
    let mut flags = std::array::from_fn(|i| i % 2 != 0);
    let shadow = h.is_occluded_bundle(&rays, &mut flags);
    status(input, shadow.unwrap_or_else(|e| -(e as i32)));
    let cost = h.intersect_bundle(&mut rays);
    status(input, cost.unwrap_or_else(|e| -(e as i32)));
    assert_eq!(read(input), flags.map(u8::from));
    for ray in rays {
        let hit = ray.hit;
        for field in [
            hit.t.to_bits(),
            hit.u.to_bits(),
            hit.v.to_bits(),
            hit.prim,
            hit.inst,
        ] {
            assert_eq!(u32::from_ne_bytes(read(input)), field, "{hit:?}");
        }
    }
}

pub fn check(input: &mut &[u8], kernel: CpuKernel) {
    let mesh: [Triangle; 64] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            [
                (i % 8 + usize::from(j == 1)) as f32,
                (i / 8 + usize::from(j == 2)) as f32,
                (i % 7) as f32 * 0.125,
            ]
        })
    });
    for layout in [Layout::Bvh, Layout::Cpu4, Layout::Cpu8] {
        let mut h = SingleHandle::new(layout as i32).unwrap();
        h.set_kernel(kernel);
        bundles(input, &h);
        let mut s = h.settings();
        s.flags |= BUILD_DISCARD_INTERMEDIATES;
        h.set_settings(s).unwrap();
        h.build(&mesh, Quality::Default).unwrap();
        bundles(input, &h);
        if layout == Layout::Bvh {
            continue;
        }
        inspect::check(input, &h);
        code(input, h.sah_cost().map(drop));
        code(input, h.refit(&mesh));
        let mut r = Ray::new([0.25, 0.25, 2.], [0., 0., -1.], 4.);
        status(input, h.intersect(&mut r).unwrap());
        code(input, h.optimize(2));
        assert_eq!(h.layout_id(), 0);
        bundles(input, &h);
        code(input, h.optimize(2));
        code(input, h.refit(&mesh));
        code(input, h.sah_cost().map(drop));
        status(input, -(h.intersect(&mut r).unwrap_err() as i32));
        status(input, -(h.is_occluded(&r).unwrap_err() as i32));
        code(input, h.build(&mesh, Quality::Default));
        code(input, h.set_settings(s));
        code(input, h.get_settings().map(drop));
        code(input, h.info().map(drop));
        code(input, h.buffer(Buffer::Nodes).map(drop));
    }
}
