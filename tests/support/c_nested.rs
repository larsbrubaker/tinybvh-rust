use super::{maintenance, read, single_maintenance, CpuKernel};
use tinybvh_rust::{c_api::*, double, Ray};

macro_rules! hit {
    ($input:expr, $hit:expr, $context:expr) => {{
        let h = $hit;
        for value in [h.t, h.u, h.v] {
            assert_eq!(value.to_ne_bytes(), read($input), "{:?}", $context);
        }
        assert_eq!(
            h.prim.to_ne_bytes(),
            read($input),
            "primitive {:?}",
            $context
        );
        assert_eq!(
            h.inst.to_ne_bytes(),
            read($input),
            "instance {:?}",
            $context
        );
    }};
}

fn packets(input: &mut &[u8], top: &SingleHandle<'_>, mut rays: [Ray; 64]) {
    let mut flags = [false; 64];
    let shadow = top.is_occluded_bundle(&rays, &mut flags).unwrap();
    let cost = top.intersect_bundle(&mut rays).unwrap();
    assert_eq!(shadow, i32::from_ne_bytes(read(input)));
    assert_eq!(cost, i32::from_ne_bytes(read(input)));
    assert_eq!(flags.map(u8::from), read(input));
    for (i, ray) in rays.iter().enumerate() {
        hit!(input, ray.hit, (ray.mask, i));
    }
}

macro_rules! nested {
    ($handle:ty,$instance:ty,$ray:ty,$real:ty,$mesh:expr,$binary:expr,$layouts:expr,$input:ident,$kernel:ident $(,$packets:ident)?) => {{
        let mesh = $mesh;
        for layout in $layouts {
            let mut leaf = <$handle>::new(layout as i32).unwrap();
            let mut mid = <$handle>::new($binary as i32).unwrap();
            let mut top = <$handle>::new($binary as i32).unwrap();
            leaf.set_kernel($kernel);
            mid.set_kernel($kernel);
            top.set_kernel($kernel);
            leaf.build(&mesh, Quality::Default).unwrap();
            let mut inner = [<$instance>::new(0); 2];
            let mut outer = inner;
            for i in 0..2 {
                inner[i].mask = 2 - i as u32;
                outer[i].mask = 1 + i as u32;
                inner[i].transform[3] = 2.;
                outer[i].transform[7] = -2.;
            }
            mid.build_tlas(&mut inner, &[&leaf]).unwrap();
            top.build_tlas(&mut outer, &[&mid]).unwrap();
            for mask in 0..4 {
                let rays: [_; 64] = std::array::from_fn(|i| {
                    let mut ray = <$ray>::new(
                        [(i % 8) as $real + 2.25, (i / 8) as $real - 1.75, 3.],
                        [
                            if i >= 32 && i & 1 != 0 {
                                -0.03125
                            } else {
                                0.03125
                            },
                            0.,
                            -1.,
                        ],
                        if i % 5 != 0 { 4. } else { 1. },
                    );
                    ray.mask = mask;
                    ray.hit.prim = 111;
                    ray.hit.inst = 222;
                    ray
                });
                for (i, mut r) in rays.into_iter().enumerate() {
                    let shadow = top.is_occluded(&r).unwrap();
                    let cost = top.intersect(&mut r).unwrap();
                    assert_eq!(i32::from(shadow), i32::from_ne_bytes(read($input)));
                    assert_eq!(cost, i32::from_ne_bytes(read($input)));
                    hit!($input, r.hit, (layout, mask, i));
                    if !shadow {
                        assert_eq!(r.hit.inst, 222);
                    } else if mask == 1 || mask == 2 {
                        assert_eq!(r.hit.inst, if mask == 1 { 1 } else { 0 });
                    }
                }
                $($packets($input, &top, rays);)?
            }
        }
    }};
}

pub fn check(input: &mut &[u8], kernel: CpuKernel) {
    nested!(
        DoubleHandle,
        DoubleInstance,
        double::Ray,
        f64,
        maintenance::mesh(0),
        Layout::Double,
        [Layout::Double, Layout::Cpu4Double],
        input,
        kernel
    );
    nested!(
        SingleHandle,
        SingleInstance,
        Ray,
        f32,
        single_maintenance::mesh(0),
        Layout::Bvh,
        [Layout::Bvh, Layout::Cpu4, Layout::Cpu8],
        input,
        kernel,
        packets
    );
}
