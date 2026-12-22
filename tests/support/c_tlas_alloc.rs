use super::{message, read};
use tinybvh_rust::c_api::{
    last_error, Code, DoubleHandle, DoubleInstance, Layout, Quality, SingleHandle, SingleInstance,
};

pub(super) fn check(input: &mut &[u8]) {
    macro_rules! exercise {
        ($handle:ty, $layout:expr, $instance:ty, $ray:ty, $bytes:literal) => {{
            let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
            let mut blas = <$handle>::new($layout as i32).unwrap();
            blas.build(&mesh, Quality::Default).unwrap();
            let mut top = <$handle>::new($layout as i32).unwrap();
            top.build_tlas(&mut [<$instance>::new(0)], &[&blas])
                .unwrap();
            let mut next = [<$instance>::new(0)];
            next[0].transform[11] = 1.;
            let mut reject = true;

            for (step, expected) in [Err(Code::InvalidArgument), Err(Code::OutOfMemory), Ok(())]
                .into_iter()
                .enumerate()
            {
                next[0].blas_index = if step == 0 { 1 } else { 0 };
                let before = next[0].to_ne_bytes();
                let mut called = false;
                let result = top.build_tlas_with_allocator(&mut next, &[&blas], |count| {
                    assert_eq!(count, 1);
                    called = true;
                    if std::mem::take(&mut reject) {
                        None
                    } else {
                        Some(Vec::with_capacity(count))
                    }
                });
                assert_eq!(called, step > 0);
                assert_eq!(result, expected);
                assert_eq!(
                    u32::from_ne_bytes(read(input)),
                    result.err().unwrap_or(Code::Success) as u32
                );
                if result.is_err() {
                    message(input, &last_error());
                    assert_eq!(next[0].to_ne_bytes(), before);
                }
                assert_eq!(read::<$bytes>(input), next[0].to_ne_bytes()[..$bytes]);

                let mut ray = <$ray>::new([0.25, 0.25, 2.], [0., 0., -1.], 4.);
                assert_eq!(
                    i32::from_ne_bytes(read(input)),
                    top.intersect(&mut ray).unwrap()
                );
                assert_eq!(ray.hit.t, if step == 2 { 1. } else { 2. });
                assert_eq!(ray.hit.t.to_ne_bytes(), read(input));
            }
        }};
    }
    exercise!(
        SingleHandle,
        Layout::Bvh,
        SingleInstance,
        tinybvh_rust::Ray,
        160
    );
    exercise!(
        DoubleHandle,
        Layout::Double,
        DoubleInstance,
        tinybvh_rust::double::Ray,
        316
    );
}
