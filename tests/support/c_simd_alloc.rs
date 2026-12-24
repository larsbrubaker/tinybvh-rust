use super::{barrier, cpu, inline, message, read, reverse, TRACE};
use std::{
    fmt::Write,
    sync::{Arc, Mutex},
};
use tinybvh_rust::{c_api::*, BvhContext, CpuKernel};
struct Pool {
    deny: usize,
    live: Mutex<Vec<Option<usize>>>,
}
impl HandleAllocator for Pool {
    fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
        let mut live = self.live.lock().unwrap();
        let i = live.len();
        if i >= 2 {
            let stride = match part {
                HandlePart::Nodes(_) | HandlePart::Fragments(_) => 32,
                _ => 4,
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
    fn release<T>(&self, _: HandlePart, v: Vec<T>) {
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
    let end = input.iter().position(|x| *x == b'\n').unwrap();
    assert_eq!(TRACE.take().as_bytes(), &input[..end]);
    *input = &input[end + 1..];
}
fn error(input: &mut &[u8], code: Code) {
    assert_eq!(code as i32, i32::from_ne_bytes(read(input)));
    message(input, &last_error());
}
pub(super) fn compare(input: &mut &[u8], records: &[u8], kernel: CpuKernel) {
    let ctx = BvhContext {
        spawn: Some(&inline),
        barrier: Some(&barrier),
        parallel_for: Some(&reverse),
    };
    let end = 8 + usize::from(kernel == CpuKernel::Avx2);
    for deny in (2..end).chain([usize::MAX]) {
        let pool = Arc::new(Pool {
            deny,
            live: Mutex::default(),
        });
        let mut h =
            SingleHandle::new_with_allocator(Layout::Bvh as i32, &ctx, pool.clone()).unwrap();
        h.set_kernel(kernel);
        for (step, n) in [50000, 49999, 50013, 7, 1].into_iter().enumerate() {
            let mut flags = BUILD_BINNED | BUILD_THREADED | BUILD_USE_SIMD;
            if step < 3 {
                flags |= BUILD_PRESPLIT;
            }
            if step == 2 {
                flags |= BUILD_PRESPLIT_POST_PASS;
            }
            h.set_settings(Settings {
                flags,
                presplit_factor: 0.25,
                ..Default::default()
            })
            .unwrap();
            let r = h.build_strided(
                SingleGeometry {
                    vertices: Some(records),
                    vertex_count: 3 * n,
                    vertex_stride: 32,
                    indices: None,
                    prim_count: n,
                },
                Quality::Default,
            );
            trace(input);
            if deny != usize::MAX {
                assert_eq!(r, Err(Code::OutOfMemory));
                error(input, r.unwrap_err());
                error(input, h.info().unwrap_err());
                break;
            }
            r.unwrap();
            if step < 3 {
                assert!(h.info().unwrap().index_count > n as u64);
            }
            let SingleBuffer::Nodes(nodes) = h.buffer(Buffer::Nodes).unwrap() else {
                panic!()
            };
            let SingleBuffer::PrimIndices(ids) = h.buffer(Buffer::PrimIndices).unwrap() else {
                panic!()
            };
            for ptr in [nodes.as_ptr() as usize, ids.as_ptr() as usize] {
                let slot = read::<1>(input)[0] as usize;
                assert_eq!(pool.live.lock().unwrap()[slot], Some(ptr));
            }
            cpu::single::check(input, &h);
        }
        drop(h);
        trace(input);
        assert!(pool.live.lock().unwrap().iter().all(Option::is_none));
    }
}
