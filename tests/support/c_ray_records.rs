use super::read;
use std::mem::{align_of, offset_of, size_of};
use tinybvh_rust::{
    c_api::{
        Code, DoubleHandle, DoubleHit, DoubleRay, Layout, Quality, SingleHandle, SingleHit,
        SingleRay,
    },
    CpuKernel,
};

macro_rules! records {
    ($name:ident, $f:ty, $i:ty, $ray:ty, $hit:ty, $handle:ident, $layout:ident, $bundle:ident) => {
        fn $name(data: &mut &[u8], kernel: CpuKernel) {
            type R = $ray;
            type H = $hit;
            type F = $f;
            type I = $i;
            let r = R::new([0.; 3], [1.; 3], 1.);
            let base = std::ptr::from_ref(&r).addr();
            for (i, field) in [
                size_of::<R>(),
                align_of::<R>(),
                offset_of!(R, origin),
                offset_of!(R, mask),
                r.direction().as_ptr().addr() - base,
                offset_of!(R, inst_idx),
                r.reciprocal().as_ptr().addr() - base,
                offset_of!(R, hit),
                size_of::<H>(),
                align_of::<H>(),
                offset_of!(H, inst),
                offset_of!(H, t),
                offset_of!(H, u),
                offset_of!(H, v),
                offset_of!(H, prim),
                offset_of!(H, aux_data),
                offset_of!(H, user),
            ]
            .into_iter()
            .enumerate()
            {
                assert_eq!(
                    field,
                    u32::from_ne_bytes(read(data)) as usize,
                    "{} field {i}",
                    stringify!($ray)
                );
            }
            fn snapshot(data: &mut &[u8], r: &R, i: usize) {
                let h = r.hit;
                let aux = h.aux_data;
                assert_eq!(aux, usize::MAX - i);
                for x in r.origin {
                    assert_eq!(x.to_ne_bytes(), read(data));
                }
                assert_eq!(r.mask.to_ne_bytes(), read(data));
                for x in *r.direction() {
                    assert_eq!(x.to_ne_bytes(), read(data));
                }
                assert_eq!(r.inst_idx.to_ne_bytes(), read(data));
                for x in *r.reciprocal() {
                    assert_eq!(x.to_ne_bytes(), read(data));
                }
                assert_eq!(h.inst.to_ne_bytes(), read(data), "lane {i} hit instance");
                for x in [h.t, h.u, h.v] {
                    assert_eq!(x.to_ne_bytes(), read(data), "lane {i} hit");
                }
                assert_eq!(h.prim.to_ne_bytes(), read(data));
                assert_eq!(h.user, read(data), "lane {i} payload");
            }
            let mesh: [[[F; 3]; 3]; 64] = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    [
                        (i % 8 + usize::from(j == 1)) as F,
                        (i / 8 + usize::from(j == 2)) as F,
                        (i % 7) as F * 0.125,
                    ]
                })
            });
            let mut rays: [R; 64] = std::array::from_fn(|i| {
                let mut r = R::new([1.; 3], [1.; 3], -1.);
                r.hit.aux_data = usize::MAX - i;
                r.hit.user = std::array::from_fn(|k| (197 * i + 31 * k) as u8);
                r.hit.prim = 123;
                r.hit.inst = 456;
                r.hit.u = 2.;
                r.hit.v = 3.;
                r.mask = 0;
                r.inst_idx = 17;
                r.init(
                    [(i % 8) as F + 0.125, (i / 8) as F + 0.125, 2.],
                    [1., -0., 0.],
                    if i % 3 != 0 { 4. } else { 1. },
                );
                snapshot(data, &r, i);
                r.mask = 0xfe000000 + i as u32;
                r.inst_idx = 17 + i as I;
                r.hit.prim = 900 + i as I;
                r.hit.inst = 700 + i as I;
                r.hit.u = -0.;
                r.hit.v = -1.;
                r.set_direction([if i % 2 != 0 { -0. } else { 0. }, 0., -1.]);
                snapshot(data, &r, i);
                r
            });
            let mut h = $handle::new(Layout::$layout as i32).unwrap();
            h.set_kernel(kernel);
            assert_eq!(h.intersect_record(&mut rays[0]), Err(Code::NotBuilt));
            snapshot(data, &rays[0], 0);
            h.build(&mesh, Quality::Default).unwrap();
            for (i, mut r) in rays.iter().copied().enumerate() {
                assert_eq!(
                    i32::from(h.is_occluded_record(&r).unwrap()),
                    i32::from_ne_bytes(read(data))
                );
                assert_eq!(
                    h.intersect_record(&mut r).unwrap(),
                    i32::from_ne_bytes(read(data))
                );
                snapshot(data, &r, i);
            }
            $bundle!(h, rays, data);
        }
    };
}

macro_rules! packet {
    ($h:ident,$rays:ident,$data:ident) => {{
        let mut flags = [false; 64];
        let cost = $h.is_occluded_record_bundle(&$rays, &mut flags).unwrap();
        assert_eq!(cost, i32::from_ne_bytes(read($data)));
        assert_eq!(flags.map(u8::from), read($data));
        let cost = $h.intersect_record_bundle(&mut $rays).unwrap();
        assert_eq!(cost, i32::from_ne_bytes(read($data)));
        for (i, r) in $rays.iter().enumerate() {
            snapshot($data, r, i);
        }
    }};
}
macro_rules! no_packet {
    ($h:ident,$rays:ident,$data:ident) => {};
}

records!(
    single,
    f32,
    u32,
    SingleRay,
    SingleHit,
    SingleHandle,
    Cpu4,
    packet
);
records!(
    double,
    f64,
    u64,
    DoubleRay,
    DoubleHit,
    DoubleHandle,
    Cpu4Double,
    no_packet
);

pub fn check(data: &mut &[u8], kernel: CpuKernel) {
    single(data, kernel);
    double(data, kernel);
    macro_rules! sweep {
        ($f:ty, $rcp:ident, $exp:literal, $frac:literal) => {
            for e in 0..(2 << $exp) {
                for m in [0, 1, 1 << ($frac - 1), (1 << $frac) - 1] {
                    if m == 1 && e % (1 << $exp) == (1 << $exp) - 1 {
                        continue;
                    }
                    let x = <$f>::from_bits((e << $frac) | m);
                    let actual = tinybvh_rust::c_api::$rcp(x);
                    assert_eq!(
                        actual.to_ne_bytes(),
                        read(data),
                        "input bits {:#x}",
                        x.to_bits()
                    );
                    assert_eq!(actual.is_sign_negative(), x.is_sign_negative());
                    assert!(actual.is_finite());
                }
            }
        };
    }
    sweep!(f32, safe_rcp, 8, 23);
    sweep!(f64, safe_rcpd, 11, 52);
}
