use super::*;
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Arena {
    expected: Mutex<Option<Vec<HandlePart>>>,
    live: Mutex<Vec<(HandlePart, usize)>>,
}
impl HandleAllocator for Arena {
    fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
        let mut requests = self.expected.lock().unwrap();
        if let Some(requests) = requests.as_mut() {
            assert_eq!(
                requests.pop(),
                Some(part),
                "unexpected request after refusal"
            );
            if requests.is_empty() {
                return None;
            }
        }
        let v = Vec::with_capacity(part.count());
        self.live.lock().unwrap().push((part, v.as_ptr() as usize));
        Some(v)
    }
    fn release<T>(&self, part: HandlePart, data: Vec<T>) {
        assert!(data.is_empty());
        let mut live = self.live.lock().unwrap();
        let i = live
            .iter()
            .position(|r| *r == (part, data.as_ptr() as usize))
            .unwrap();
        live.swap_remove(i);
    }
}

fn status(input: &mut &[u8], code: Code) {
    assert_eq!(read::<1>(input), [code as u8]);
    let end = input.iter().position(|b| *b == 0).unwrap();
    assert_eq!(&input[..end], last_error().as_bytes());
    *input = &input[end + 1..];
}

macro_rules! exercise {
    ($name:ident,$handle:ident,$layout:ident,$record:ident,$first:expr,$other:expr) => {
        pub(super) fn $name(input: &mut &[u8], blas: &$handle, settings: Settings) {
            let ctx = BvhContext {
                spawn: Some(&inline),
                barrier: Some(&barrier),
                parallel_for: None,
            };
            let requests = [
                HandlePart::BlasList(1),
                HandlePart::Nodes(2 * N),
                HandlePart::Indices(N),
                HandlePart::Fragments(N),
                HandlePart::NodeCounter,
            ];
            for mode in $first..=2 {
                let first = usize::from(mode != 2);
                for grow in [false, true] {
                    for deny in first..requests.len() {
                        let arena = Arc::new(Arena::default());
                        let mut h = $handle::new_with_allocator(
                            Layout::$layout as i32,
                            &ctx,
                            arena.clone(),
                        )
                        .unwrap();
                        h.set_settings(settings).unwrap();
                        if grow {
                            h.build_tlas(&mut [$record::new(0)], &[blas]).unwrap();
                        }
                        let provider = Provider(AtomicU32::new(0));
                        let mut placements = Vec::new();
                        let mut before = Vec::new();
                        *arena.expected.lock().unwrap() =
                            Some(requests[first..=deny].iter().rev().copied().collect());
                        let result = if mode == 2 {
                            placements.extend((0..N).map(|i| {
                                let mut r = $record::new(0);
                                let k = i % 4;
                                r.transform[0] = if k % 2 == 1 { -2. } else { 1. };
                                r.transform[3] = (k as i32 - 3) as _;
                                r.transform[11] = (2 * k + 1) as _;
                                r.mask = 0x80000001u32 << k;
                                r
                            }));
                            before.extend(placements[..4].iter().map(|r| r.to_ne_bytes()));
                            h.build_tlas(&mut placements, &[blas])
                        } else {
                            ($other)(&mut h, mode, &provider)
                        };
                        assert_eq!(result, Err(Code::OutOfMemory));
                        assert!(arena.expected.lock().unwrap().as_ref().unwrap().is_empty());
                        assert!(EVENTS.take().is_empty());
                        status(input, result.unwrap_err());
                        assert_eq!(read::<1>(input), [h.layout_id() as u8]);
                        status(input, h.info().err().unwrap_or(Code::Success));
                        let calls = u32::from_ne_bytes(read(input));
                        assert_eq!(calls, provider.0.load(Relaxed));
                        assert_eq!(calls, if mode == 0 && deny == 4 { N as u32 } else { 0 });
                        if mode == 2 {
                            let len = std::mem::offset_of!($record, mask) + size_of::<u32>();
                            let (records, rest) = input.split_at(4 * len);
                            *input = rest;
                            for (r, initial) in placements.iter().zip(before) {
                                assert_eq!(
                                    r.to_ne_bytes() != initial,
                                    deny == 4,
                                    "only a refused node counter follows instance updates"
                                );
                            }
                            for (i, r) in placements.iter().enumerate() {
                                let start = (i % 4) * len;
                                assert_eq!(
                                    &r.to_ne_bytes()[..len],
                                    &records[start..start + len],
                                    "grow {grow} deny {deny} record {i}"
                                );
                            }
                        }
                        drop(h);
                        assert!(arena.live.lock().unwrap().is_empty());
                    }
                }
            }
        }
    };
}
fn build_single_bounds(h: &mut SingleHandle, mode: usize, source: &Provider) -> Result<(), Code> {
    if mode == 0 {
        h.build_custom(source)
    } else {
        let boxes: Vec<_> = (0..N)
            .map(|i| {
                let [x, y, z] = position(i);
                [[x, y, z], [x + 1., y + 1., z]]
            })
            .collect();
        h.build_aabbs(&boxes)
    }
}
exercise!(
    single,
    SingleHandle,
    Bvh,
    SingleInstance,
    0,
    build_single_bounds
);
exercise!(
    double,
    DoubleHandle,
    Double,
    DoubleInstance,
    2,
    |_: &mut DoubleHandle, _, _: &Provider| unreachable!()
);
