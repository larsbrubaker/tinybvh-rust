// Requests and releases bracket the protocol callback. Compare the pointer
// within one process and the event stream across the language boundary.
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};
use tinybvh_rust::{c_api::*, BvhContext};

#[derive(Default)]
struct Pool {
    deny: usize,
    lists: AtomicUsize,
    live: Mutex<[Option<usize>; 7]>,
    log: Mutex<Vec<u8>>,
}

fn index(part: HandlePart) -> usize {
    match part {
        HandlePart::Header => 0,
        HandlePart::Layout(_) => 1,
        HandlePart::Nodes(2) => 4,
        HandlePart::Indices(1) => 5,
        HandlePart::Fragments(1) => 6,
        _ => unreachable!(),
    }
}

impl HandleAllocator for Pool {
    fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
        let attempt = match part {
            HandlePart::BlasList(n) => {
                assert_eq!(n, 2);
                self.lists.fetch_add(1, Ordering::SeqCst)
            }
            _ => 0,
        };
        let i = match part {
            HandlePart::BlasList(_) => {
                if attempt == 0 {
                    2
                } else {
                    3
                }
            }
            _ => index(part),
        };
        self.log.lock().unwrap().push(b'A' + i as u8);
        if (i < 2 && self.deny == i) || attempt == 1 {
            return None;
        }
        let storage = Vec::with_capacity(3);
        assert!(size_of::<T>() > 0);
        assert!(self.live.lock().unwrap()[i]
            .replace(storage.as_ptr() as usize)
            .is_none());
        Some(storage)
    }

    fn release<T>(&self, part: HandlePart, storage: Vec<T>) {
        assert!(storage.is_empty());
        let i = match part {
            HandlePart::BlasList(2) => self
                .live
                .lock()
                .unwrap()
                .iter()
                .position(|p| *p == Some(storage.as_ptr() as usize))
                .unwrap(),
            _ => index(part),
        };
        assert_eq!(storage.capacity(), 3);
        assert_eq!(
            self.live.lock().unwrap()[i].take(),
            Some(storage.as_ptr() as usize)
        );
        self.log.lock().unwrap().push(b'a' + i as u8);
    }
}

impl Pool {
    fn status(&self, code: Code, message: &str) {
        let mut log = self.log.lock().unwrap();
        log.extend((code as i32).to_ne_bytes());
        log.extend(message.as_bytes());
        log.push(0);
    }
}

pub(super) fn check(input: &mut &[u8]) {
    let ctx = BvhContext::serial();
    for raw in (0..=9).chain([101, 102]) {
        for deny in 0..=2 {
            let pool = Arc::new(Pool {
                deny,
                ..Default::default()
            });
            let callback = pool.clone();
            assert!(set_error_callback(Some(Arc::new(move |code, message| {
                assert_eq!(last_error(), message);
                callback.status(code, message);
            })))
            .is_none());
            macro_rules! run {
                ($handle:ty, $instance:ty, $ray:ty) => {{
                    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
                    let mut leaf;
                    let h = <$handle>::new_with_allocator(raw, &ctx, pool.clone());
                    let code = h.as_ref().err().copied().unwrap_or(Code::Success);
                    assert_eq!(
                        code,
                        if raw == 0 {
                            Code::Unsupported
                        } else if deny < 2 {
                            Code::OutOfMemory
                        } else {
                            Code::Success
                        }
                    );
                    pool.status(code, &last_error());
                    let layout = h.as_ref().map_or(0, |h| h.layout_id());
                    pool.log.lock().unwrap().push(layout as u8);
                    if let Ok(mut h) = h {
                        if raw == 1 || raw == 101 {
                            leaf = <$handle>::new(raw).unwrap();
                            leaf.build(&mesh, Quality::Default).unwrap();
                            for (i, expected) in [
                                Code::Success,
                                Code::InvalidArgument,
                                Code::OutOfMemory,
                                Code::Success,
                            ]
                            .into_iter()
                            .enumerate()
                            {
                                let mut placement = <$instance>::new(if i == 1 { 2 } else { 1 });
                                placement.transform[11] = i as _;
                                let before = placement.to_ne_bytes();
                                let result = h.build_tlas(
                                    std::slice::from_mut(&mut placement),
                                    &[&leaf, &leaf],
                                );
                                let status = result.err().unwrap_or(Code::Success);
                                assert_eq!(status, expected);
                                if status != Code::Success {
                                    assert_eq!(before, placement.to_ne_bytes());
                                }
                                pool.status(status, &last_error());
                                let mut ray = <$ray>::new([0.25, 0.25, 5.], [0., 0., -1.], 10.);
                                h.intersect(&mut ray).unwrap();
                                assert_eq!(ray.hit.t, if i == 3 { 2. } else { 5. });
                                pool.log.lock().unwrap().extend(ray.hit.t.to_ne_bytes());
                            }
                        } else if raw == 9 {
                            h.set_settings(Settings {
                                flags: BUILD_SPATIAL_SPLITS,
                                ..Default::default()
                            })
                            .unwrap();
                            let code = h.build(&mesh, Quality::Default).unwrap_err();
                            assert_eq!(code, Code::Fatal);
                            pool.status(code, &last_error());
                            pool.log.lock().unwrap().push(h.layout_id() as u8);
                        }
                    }
                }};
            }
            if raw >= 101 {
                run!(DoubleHandle, DoubleInstance, tinybvh_rust::double::Ray)
            } else {
                run!(SingleHandle, SingleInstance, tinybvh_rust::Ray)
            }
            assert!(set_error_callback(None).is_some());
            assert_eq!(Arc::strong_count(&pool), 1);
            assert_eq!(*pool.live.lock().unwrap(), [None; 7]);
            let log = pool.log.lock().unwrap();
            assert_eq!(
                log.as_slice(),
                &input[..log.len()],
                "layout {raw} reject {deny}"
            );
            *input = &input[log.len()..];
        }
    }
}
