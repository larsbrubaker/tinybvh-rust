use super::{cpu, inspect, message, read, reverse, N, TRACE};
use std::{
    fmt::Write,
    sync::{Arc, Mutex},
};
use tinybvh_rust::{c_api::*, BvhContext};

struct Pool {
    deny: usize,
    width: usize,
    live: Mutex<Vec<Option<usize>>>,
}
impl HandleAllocator for Pool {
    fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
        let mut live = self.live.lock().unwrap();
        let i = live.len();
        if i >= 5 {
            let stride = match part {
                HandlePart::VerboseNodes(_) => 16 * self.width,
                HandlePart::OptimizeClaims(_) | HandlePart::OptimizePartial(_) => 8,
                HandlePart::OptimizeMoving(_) => 1,
                _ => self.width,
            };
            TRACE.with_borrow_mut(|s| write!(s, " A{}", stride * part.count()).unwrap());
        }
        if i == self.deny {
            live.push(None);
            return None;
        }
        let v = Vec::with_capacity(part.count());
        live.push(Some(v.as_ptr() as usize));
        Some(v)
    }
    fn release<T>(&self, part: HandlePart, v: Vec<T>) {
        assert!(v.is_empty());
        assert_eq!(v.capacity(), part.count());
        let mut live = self.live.lock().unwrap();
        let i = live
            .iter()
            .position(|p| *p == Some(v.as_ptr() as usize))
            .unwrap();
        live[i] = None;
        if self.deny == usize::MAX {
            TRACE.with_borrow_mut(|s| write!(s, " F{i}").unwrap());
        }
    }
}
fn trace(input: &mut &[u8]) {
    let end = input.iter().position(|&b| b == b'\n').unwrap();
    assert_eq!(TRACE.take(), std::str::from_utf8(&input[..end]).unwrap());
    *input = &input[end + 1..];
}
macro_rules! compare {
    ($input:ident,$handle:ident,$layout:ident,$ty:ty,$check:path) => {{
        let mesh: Vec<_> = (0..N)
            .map(|i| {
                std::array::from_fn(|k| {
                    [
                        ((i % 173) * 4 + usize::from(k == 1)) as $ty,
                        ((i / 173) * 4 + usize::from(k == 2)) as $ty,
                        (i % 7) as $ty * 0.125,
                    ]
                })
            })
            .collect();
        let ctx = BvhContext {
            parallel_for: Some(&reverse),
            ..BvhContext::serial()
        };
        for (mode, n) in [1, 2, 67, N, 67].into_iter().enumerate() {
            let mut deny = 4;
            let mut limit = 5;
            while deny < limit {
                let pool = Arc::new(Pool {
                    deny: if deny == 4 { usize::MAX } else { deny },
                    width: size_of::<$ty>(),
                    live: Mutex::default(),
                });
                let mut h = $handle::new_with_allocator(Layout::$layout as i32, &ctx, pool.clone())
                    .unwrap();
                let flags = BUILD_KEEP_SPLITTING
                    | match mode {
                        3 => BUILD_THREADED,
                        4 => BUILD_POST_OPTIMIZE,
                        _ => 0,
                    };
                h.set_settings(Settings {
                    flags,
                    optimize_iterations: 2,
                    ..Default::default()
                })
                .unwrap();
                let mut result = h.build(&mesh[..n], Quality::Default);
                if mode != 4 {
                    result.unwrap();
                    result = h.optimize(0);
                }
                trace($input);
                if deny == 4 {
                    result.unwrap();
                    limit = read::<1>($input)[0] as usize;
                    assert_eq!(limit, if mode < 2 { 8 } else { 19 });
                    let mut expected = *$input;
                    $check($input, &h);
                    if n == N {
                        // The build is below the spawn threshold, but both
                        // optimizer passes cross the parallel loop threshold.
                        let mut native = $handle::new_with_context(
                            Layout::$layout as i32,
                            &BvhContext::default(),
                        )
                        .unwrap();
                        native.set_settings(h.settings()).unwrap();
                        native.build(&mesh, Quality::Default).unwrap();
                        native.optimize(0).unwrap();
                        $check(&mut expected, &native);
                        assert_eq!(expected.len(), $input.len());
                    }
                } else {
                    assert_eq!(result, Err(Code::OutOfMemory));
                    message(
                        $input,
                        &format!("{} {}", Code::OutOfMemory as i32, last_error()),
                    );
                    assert_eq!(h.info(), Err(Code::InvalidHandle));
                    message(
                        $input,
                        &format!("{} {}", Code::InvalidHandle as i32, last_error()),
                    );
                }
                drop(h);
                trace($input);
                assert!(pool.live.lock().unwrap().iter().all(Option::is_none));
                deny += 1;
            }
        }
    }};
}
pub(super) fn run(input: &mut &[u8]) {
    compare!(input, SingleHandle, Bvh, f32, cpu::single::check);
    compare!(input, DoubleHandle, Double, f64, inspect::check);
}
