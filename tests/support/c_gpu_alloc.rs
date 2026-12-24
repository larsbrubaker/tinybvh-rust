use super::{buffers, message, read, TRACE};
use std::{
    fmt::Write,
    sync::{Arc, Mutex},
};
use tinybvh_rust::{c_api::*, BvhContext, Triangle};

struct Arena {
    deny: usize,
    requests: Mutex<Vec<Option<usize>>>,
}

impl HandleAllocator for Arena {
    fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
        let mut live = self.requests.lock().unwrap();
        let i = live.len();
        if i >= 2 {
            let stride = match part {
                HandlePart::GpuNodes(_) | HandlePart::VerboseNodes(_) => 64,
                HandlePart::OptimizePartial(_) | HandlePart::OptimizeClaims(_) => 8,
                HandlePart::OptimizeMoving(_) => 1,
                HandlePart::OptimizeArrivals(_)
                | HandlePart::OptimizeTargets(_)
                | HandlePart::OptimizeGains(_)
                | HandlePart::OptimizeJump(_)
                | HandlePart::OptimizeWinners(_)
                | HandlePart::OptimizeLeaves(_)
                | HandlePart::OptimizeCounts(_)
                | HandlePart::SortIndices(_)
                | HandlePart::SortStack(_) => 4,
                HandlePart::GpuVertices(_) => 16,
                HandlePart::Nodes(_) | HandlePart::Fragments(_) => 32,
                HandlePart::Indices(_) | HandlePart::SpatialTemporary(_) => 4,
                _ => panic!("unexpected {part:?}"),
            };
            TRACE.with_borrow_mut(|s| write!(s, " A{}", part.count() * stride).unwrap());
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
        assert_eq!(v.capacity(), part.count());
        let mut live = self.requests.lock().unwrap();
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
pub(super) fn compare(input: &mut &[u8], mesh: &[Triangle]) {
    let mut limit = 3;
    let mut deny = 1;
    while deny < limit {
        let pool = Arc::new(Arena {
            deny: if deny == 1 { usize::MAX } else { deny },
            requests: Mutex::default(),
        });
        let mut h = SingleHandle::new_with_allocator(
            Layout::Gpu as i32,
            &BvhContext::serial(),
            pool.clone(),
        )
        .unwrap();
        h.set_settings(Settings {
            flags: BUILD_BINNED,
            ..Default::default()
        })
        .unwrap();
        let mut failed = false;
        for n in [1, 7, 3, 1, 13, 9, 0, 2, 0] {
            let result = if n == 0 {
                h.optimize(2)
            } else {
                h.build(
                    &mesh[..n],
                    if n == 9 {
                        Quality::High
                    } else {
                        Quality::Default
                    },
                )
            };
            trace(input);
            if let Err(code) = result {
                failed = true;
                assert_eq!(code, Code::OutOfMemory);
                message(input, &format!("{} {}", code as i32, last_error()));
                let code = h.info().unwrap_err();
                assert_eq!(code, Code::InvalidHandle);
                message(input, &format!("{} {}", code as i32, last_error()));
                break;
            }
            for which in [Buffer::Nodes, Buffer::Triangles, Buffer::PrimIndices] {
                let owner = read::<1>(input)[0] as usize;
                let ptr = match h.buffer(which) {
                    Ok(SingleBuffer::GpuNodes(v)) => v.as_ptr() as usize,
                    Ok(SingleBuffer::Vertices(v)) => v.as_ptr() as usize,
                    Ok(SingleBuffer::PrimIndices(v)) => v.as_ptr() as usize,
                    Err(_) if owner == 0 => continue,
                    _ => panic!("missing {which:?} for n={n}"),
                };
                assert_ne!(owner, 0);
                assert_eq!(pool.requests.lock().unwrap()[owner], Some(ptr));
            }
            buffers(input, &h);
        }
        assert_eq!(failed, deny > 1);
        if deny == 1 {
            limit = read::<1>(input)[0] as usize;
            assert_eq!(limit, 44);
            eprintln!("GPU {} refusals", limit - 2);
        }
        drop(h);
        trace(input);
        assert!(pool.requests.lock().unwrap().iter().all(Option::is_none));
        deny += 1;
    }
}
