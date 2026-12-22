use super::{maintenance, read, single_maintenance, CpuKernel};
use tinybvh_rust::{c_api::*, double, Ray};

macro_rules! check_hit {
    ($input:expr,$r:expr,$context:expr) => {{
        let h = $r.hit;
        for v in [h.t, h.u, h.v] {
            assert_eq!(v.to_ne_bytes(), read($input), "{:?}", $context);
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
            "hit instance {:?}",
            $context
        );
    }};
}

fn packets(input: &mut &[u8], tree: &SingleHandle<'_>, mut rays: [Ray; 64]) {
    let mut flags = [false; 64];
    let shadow = tree.is_occluded_bundle(&rays, &mut flags).unwrap();
    let cost = tree.intersect_bundle(&mut rays).unwrap();
    assert_eq!(shadow, i32::from_ne_bytes(read(input)));
    assert_eq!(cost, i32::from_ne_bytes(read(input)));
    assert_eq!(flags.map(u8::from), read(input));
    for (i, r) in rays.iter().enumerate() {
        check_hit!(input, r, (tree.layout(), i));
    }
    for (i, r) in rays.iter().enumerate() {
        assert_eq!(r.inst_idx.to_ne_bytes(), read(input));
        assert_eq!(r.inst_idx, !(i as u32));
    }
}

macro_rules! precision {
    ($handle:ty,$instance:ty,$ray:ty,$real:ty,$index:ty,$mesh:expr,$binary:expr,$layouts:expr,$input:ident,$kernel:ident $(,$packets:ident)?) => {{
        let mesh = $mesh;
        for layout in $layouts {
            let mut leaf = <$handle>::new(layout as i32).unwrap();
            leaf.set_kernel($kernel);
            leaf.build(&mesh, Quality::Default).unwrap();
            let mut top = <$handle>::new($binary as i32).unwrap();
            let has_top = matches!(layout, Layout::Bvh | Layout::Cpu4 | Layout::Cpu8 | Layout::Double | Layout::Cpu4Double);
            if has_top {
                top.set_kernel($kernel);
                let mut items = [<$instance>::new(0); 2];
                items[0].mask = 0;
                top.build_tlas(&mut items, &[&leaf]).unwrap();
            }
            for tlas in [false, true] {
                if tlas && !has_top { continue; }
                let tree = if tlas { &top } else { &leaf };
                let rays: [_; 64] = std::array::from_fn(|i| {
                    let mut r = <$ray>::new(
                        [(i % 8) as $real + 0.25, (i / 8) as $real + 0.25, 3.],
                        [if i >= 32 && i & 1 != 0 { -0.03125 } else { 0.03125 }, 0., -1.],
                        if i % 5 != 0 { 4. } else { 1. },
                    );
                    assert_eq!(r.inst_idx, 0);
                    r.inst_idx = !(i as $index);
                    r.hit.prim = 111;
                    r.hit.inst = 222 + i as $index;
                    r.hit.u = 0.125;
                    r.hit.v = 0.625;
                    r
                });
                for (i, mut r) in rays.into_iter().enumerate() {
                    let shadow = tree.is_occluded(&r).unwrap();
                    let cost = tree.intersect(&mut r).unwrap();
                    let context = (layout, tlas, i);
                    assert_eq!(i32::from(shadow), i32::from_ne_bytes(read($input)), "{context:?}");
                    assert_eq!(cost, i32::from_ne_bytes(read($input)), "{context:?}");
                    check_hit!($input, r, context);
                    assert_eq!(r.inst_idx.to_ne_bytes(), read($input), "{context:?}");
                    assert_eq!(r.inst_idx, rays[i].inst_idx);
                    let expected = if !shadow || matches!(layout, Layout::Gpu4 | Layout::Cw) {
                        rays[i].hit.inst
                    } else if tlas { 1 } else { r.inst_idx };
                    assert_eq!(r.hit.inst, expected, "{context:?}");
                }
                $(if tlas || layout == Layout::Cpu4 { $packets($input, tree, rays); })?
            }
        }
    }};
}

pub fn check(input: &mut &[u8], kernel: CpuKernel) {
    precision!(
        SingleHandle,
        SingleInstance,
        Ray,
        f32,
        u32,
        single_maintenance::mesh(0),
        Layout::Bvh,
        [
            Layout::Bvh,
            Layout::Gpu,
            Layout::Cpu4,
            Layout::Gpu4,
            Layout::Cpu8,
            Layout::Cw,
            Layout::Dobb
        ],
        input,
        kernel,
        packets
    );
    precision!(
        DoubleHandle,
        DoubleInstance,
        double::Ray,
        f64,
        u64,
        maintenance::mesh(0),
        Layout::Double,
        [Layout::Double, Layout::Cpu4Double],
        input,
        kernel
    );
}

// WiVeC starts a root bundle with instIdx zero, even in packets that
// subsequently fall back to individual rays. Run this on non-x86 too.
#[test]
fn avx2_root_packet_keeps_active_ids_but_reports_zero_on_hits() {
    let mesh = single_maintenance::mesh(0);
    let mut cpu = SingleHandle::new(Layout::Cpu4 as i32).unwrap();
    cpu.set_kernel(CpuKernel::Avx2);
    cpu.build(&mesh, Quality::Default).unwrap();
    let mut rays = std::array::from_fn(|i| {
        let dx = if i >= 32 && i & 1 != 0 {
            -0.03125
        } else {
            0.03125
        };
        let limit = if i % 5 == 0 { 1. } else { 4. };
        let mut ray = Ray::new([0.25, 0.25, 3.], [dx, 0., -1.], limit);
        ray.inst_idx = !(i as u32);
        ray.hit.inst = 222 + i as u32;
        ray
    });
    cpu.intersect_bundle(&mut rays).unwrap();
    for (i, r) in rays.iter().enumerate() {
        assert_eq!(r.inst_idx, !(i as u32));
        if i % 5 == 0 {
            assert_eq!((r.hit.t, r.hit.inst), (1., 222 + i as u32));
        } else {
            assert_eq!((r.hit.t, r.hit.inst), (3., 0));
        }
    }
}
