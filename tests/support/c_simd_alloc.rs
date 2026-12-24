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
                HandlePart::Nodes(_)
                | HandlePart::Fragments(_)
                | HandlePart::BonsaiPromoted(_)
                | HandlePart::HplocTree(_) => 32,
                HandlePart::BonsaiCells(_) | HandlePart::HplocDeltas(_) => 8,
                HandlePart::SweepFlags(_) | HandlePart::BonsaiMasks(_) => 1,
                HandlePart::BonsaiParts(_) => 320,
                HandlePart::BonsaiTask => 448,
                HandlePart::SweepBounds(_) | HandlePart::SweepTemporary(_) => 24,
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
    assert_eq!(TRACE.take(), std::str::from_utf8(&input[..end]).unwrap());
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

pub(super) fn bonsai(input: &mut &[u8], records: &[u8], kernel: CpuKernel) {
    let ctx = BvhContext {
        spawn: Some(&inline),
        barrier: Some(&barrier),
        parallel_for: Some(&reverse),
    };
    let coincident = records[..96].repeat(50013);
    for mode in 0..13 {
        let records = if mode == 12 {
            coincident.as_slice()
        } else {
            records
        };
        let mut limit = 2;
        let mut deny = 1;
        while deny < limit {
            let pool = Arc::new(Pool {
                deny: if deny == 1 { usize::MAX } else { deny },
                live: Mutex::default(),
            });
            let mut h =
                SingleHandle::new_with_allocator(Layout::Bvh as i32, &ctx, pool.clone()).unwrap();
            h.set_kernel(kernel);
            for (step, n) in [
                match mode {
                    8 => 997,
                    9 => 4097,
                    4.. => 50013,
                    _ => 997,
                },
                5,
                1,
            ]
            .into_iter()
            .enumerate()
            {
                let mut flags = BUILD_USE_SIMD | BUILD_THREADED;
                if step == 0 && mode >= 8 {
                    flags |= BUILD_SPATIAL_SPLITS;
                }
                if step == 1 {
                    flags |= BUILD_BINNED;
                }
                if step == 0 && mode % 4 == 3 {
                    flags |= BUILD_PRESPLIT | BUILD_PRESPLIT_POST_PASS;
                }
                h.set_settings(Settings {
                    flags,
                    bonsai_grid_prims: if mode >= 4 { 256 } else { 32 },
                    bonsai_top_tree: mode % 4,
                    ..Default::default()
                })
                .unwrap();
                let result = h.build_strided(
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
                if deny > 1 {
                    assert_eq!(result, Err(Code::OutOfMemory));
                    error(input, result.unwrap_err());
                    error(input, h.info().unwrap_err());
                    break;
                }
                result.unwrap();
                if step == 0 {
                    limit = read::<1>(input)[0] as usize;
                    assert!(limit >= 7);
                    eprintln!("Bonsai mode {mode}, {} refusals", limit - 2);
                }
                let SingleBuffer::Nodes(nodes) = h.buffer(Buffer::Nodes).unwrap() else {
                    panic!()
                };
                let SingleBuffer::PrimIndices(ids) = h.buffer(Buffer::PrimIndices).unwrap() else {
                    panic!()
                };
                assert_eq!(pool.live.lock().unwrap()[2], Some(nodes.as_ptr() as usize));
                let idx = match mode {
                    9 => 5,
                    10 | 11 => 6 + usize::from(kernel == CpuKernel::Avx2),
                    _ => 3,
                };
                assert_eq!(pool.live.lock().unwrap()[idx], Some(ids.as_ptr() as usize));
                cpu::single::check(input, &h);
            }
            drop(h);
            trace(input);
            assert!(pool.live.lock().unwrap().iter().all(Option::is_none));
            deny += 1;
        }
    }
}
