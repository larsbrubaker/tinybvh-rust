use super::{maintenance, message, read, single_maintenance};
use tinybvh_rust::{c_api::*, CpuKernel};

fn outcome(input: &mut &[u8], result: Result<i32, Code>, layout: Layout, case: usize, op: &str) {
    let value = result.unwrap_or_else(|e| -(e as i32));
    let expected = i32::from_ne_bytes(read(input));
    assert_eq!(value, expected, "{layout:?} case {case} {op}");
    if expected < 0 {
        message(input, &last_error());
    }
}

macro_rules! precision {
    ($name:ident,$api:path,$real:ty,$handle:ty,$item:ty,$mesh:expr,$top:expr) => {
        fn $name(input: &mut &[u8], kernel: CpuKernel, layouts: &[Layout]) {
            use $api as api;
            let mesh = $mesh;
            for &layout in layouts {
                let probe = |input: &mut &[u8], h: &$handle, cases: usize| {
                    for case in 0..cases {
                        if cases == 12 && layout == Layout::Cw && case < 9 && case != 6 {
                            continue;
                        }
                        let mut real = || <$real>::from_ne_bytes(read(input));
                        let origin = std::array::from_fn(|_| real());
                        let direction = std::array::from_fn(|_| real());
                        let mut r = api::Ray::new(origin, direction, real());
                        r.hit.u = real();
                        r.hit.v = real();
                        r.hit.prim = 111;
                        r.hit.inst = 222;
                        r.inst_idx = 17;
                        if case == 13 {
                            r.mask = 0;
                        }
                        outcome(
                            input,
                            h.is_occluded(&r).map(i32::from),
                            layout,
                            case,
                            "shadow",
                        );
                        outcome(input, h.intersect(&mut r), layout, case, "closest");
                        for v in r.origin.into_iter().chain(r.direction) {
                            assert_eq!(v.to_ne_bytes(), read(input), "{layout:?} case {case} ray");
                        }
                        assert_eq!(r.mask.to_ne_bytes(), read(input));
                        for v in [r.hit.t, r.hit.u, r.hit.v] {
                            assert_eq!(v.to_ne_bytes(), read(input), "{layout:?} case {case} hit");
                        }
                        assert_eq!(r.hit.prim.to_ne_bytes(), read(input));
                        assert_eq!(
                            r.hit.inst.to_ne_bytes(),
                            read(input),
                            "{layout:?} {cases} case {case} instance"
                        );
                        assert_eq!(
                            r.inst_idx.to_ne_bytes(),
                            read(input),
                            "{layout:?} {cases} case {case} active instance"
                        );
                        assert_eq!(h.layout_id(), h.layout() as i32);
                    }
                };
                let mut h = <$handle>::new(layout as i32).unwrap();
                h.set_kernel(kernel);
                probe(input, &h, 1);
                h.build(&mesh, Quality::Default).unwrap();
                probe(input, &h, 12);
                if matches!(
                    layout,
                    Layout::Bvh | Layout::Cpu4 | Layout::Double | Layout::Cpu4Double
                ) {
                    let mut top = <$handle>::new($top as i32).unwrap();
                    top.set_kernel(kernel);
                    top.build_tlas(&mut [<$item>::new(0)], &[&h]).unwrap();
                    probe(input, &top, 14);
                }
            }
        }
    };
}

precision!(
    single,
    tinybvh_rust,
    f32,
    SingleHandle,
    SingleInstance,
    single_maintenance::mesh(0),
    Layout::Bvh
);
precision!(
    double,
    tinybvh_rust::double,
    f64,
    DoubleHandle,
    DoubleInstance,
    maintenance::mesh(0),
    Layout::Double
);

pub(super) fn check(input: &mut &[u8], kernel: CpuKernel) {
    single(
        input,
        kernel,
        &[
            Layout::Bvh,
            Layout::Gpu,
            Layout::Cpu4,
            Layout::Gpu4,
            Layout::Cpu8,
            Layout::Cw,
            Layout::Amd4,
            Layout::Amd8,
            Layout::Dobb,
        ],
    );
    double(input, kernel, &[Layout::Double, Layout::Cpu4Double]);
}
