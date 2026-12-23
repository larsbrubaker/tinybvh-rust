use super::{event, read, EVENTS, N};
use std::sync::{Arc, Mutex};
use tinybvh_rust::c_api::*;

pub(super) struct Pool {
    deny: usize,
    serial: bool,
    live: Mutex<Vec<Option<usize>>>,
}
impl Pool {
    pub(super) fn new(deny: usize, serial: bool) -> Arc<Self> {
        Arc::new(Self {
            deny,
            serial,
            live: Mutex::default(),
        })
    }
    pub(super) fn pointer(&self, i: usize) -> usize {
        self.live.lock().unwrap()[i].unwrap()
    }
    pub(super) fn done(&self, n: usize) {
        let live = self.live.lock().unwrap().clone();
        assert_eq!(live.len(), n);
        assert!(live.iter().all(Option::is_none));
    }
}
impl Pool {
    fn slot(&self, i: usize) -> u32 {
        if self.deny != usize::MAX {
            return (i + usize::from(i >= 5 && self.serial)) as u32;
        }
        match i {
            0..=5 => i as u32,
            6 | 25 => 5,
            _ => 6 + ((i - 7) % 9) as u32,
        }
    }
}
impl HandleAllocator for Pool {
    fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
        let mut live = self.live.lock().unwrap();
        let i = live.len();
        if i >= 2 {
            assert_eq!(
                part,
                match self.slot(i) {
                    2 => HandlePart::Nodes(2 * N),
                    3 => HandlePart::Indices(N),
                    4 => HandlePart::Fragments(N),
                    5 => HandlePart::NodeCounter,
                    6 => HandlePart::SweepFlags(N),
                    7..=9 => HandlePart::SweepIndices(N),
                    10 => HandlePart::SweepCosts(N),
                    11..=13 => HandlePart::SweepBounds(N),
                    14 => HandlePart::SweepTemporary(N),
                    _ => unreachable!(),
                }
            );
            event(200 + self.slot(i));
        }
        if i == self.deny {
            live.push(None);
            return None;
        }
        let v = Vec::with_capacity(part.count());
        live.push(Some(v.as_ptr() as usize));
        Some(v)
    }
    fn release<T>(&self, _: HandlePart, data: Vec<T>) {
        assert!(data.is_empty());
        let mut live = self.live.lock().unwrap();
        let i = live
            .iter()
            .position(|p| *p == Some(data.as_ptr() as usize))
            .unwrap();
        live[i] = None;
        if self.deny == usize::MAX && i >= 5 {
            event(300 + self.slot(i));
        }
    }
}
fn rejected(input: &mut &[u8], code: Code) {
    assert_eq!(code as u32, u32::from_ne_bytes(read(input)));
    let n = input.iter().position(|x| *x == 0).unwrap();
    assert_eq!(last_error_bytes(), input[..n]);
    *input = &input[n + 1..];
}
pub(super) fn failures(
    input: &mut &[u8],
    mut build: impl FnMut(Arc<Pool>, u32) -> (Code, i32, Code, String),
) {
    for flags in [
        BUILD_THREADED,
        BUILD_THREADED | BUILD_FULL_SWEEP,
        BUILD_FULL_SWEEP,
    ] {
        for deny in 2..match flags {
            BUILD_THREADED => 6,
            BUILD_FULL_SWEEP => 14,
            _ => 15,
        } {
            let pool = Pool::new(deny, flags == BUILD_FULL_SWEEP);
            let (code, layout, inspect, msg) = build(pool.clone(), flags);
            for value in EVENTS.take().into_iter().chain([103]) {
                assert_eq!(
                    value,
                    u32::from_ne_bytes(read(input)),
                    "flags {flags} deny {deny}"
                );
            }
            assert_eq!(code, Code::OutOfMemory);
            assert_eq!(code as u32, u32::from_ne_bytes(read(input)));
            let n = input.iter().position(|x| *x == 0).unwrap();
            assert_eq!(msg.as_bytes(), &input[..n]);
            *input = &input[n + 1..];
            assert_eq!(layout, u32::from_ne_bytes(read(input)) as i32);
            rejected(input, inspect);
            pool.done(deny + 1);
        }
    }
}
