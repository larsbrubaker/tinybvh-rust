use super::{drain, enqueue, event, read, reverse, EVENTS, JOBS};
use std::sync::{Arc, Mutex};
use tinybvh_rust::{c_api::*, BvhContext};

struct Pool {
    width: usize,
    deny: usize,
    live: Mutex<Vec<Option<usize>>>,
}
impl HandleAllocator for Pool {
    fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
        use HandlePart::*;
        let mut live = self.live.lock().unwrap();
        let i = live.len();
        // Compare the reference byte count after translating typed Rust
        // capacities. Sweep bounds in Rust also store the primitive ID.
        if i >= 2 {
            let stride = match part {
                Nodes(_) | Fragments(_) => 8 * self.width,
                SpatialBounds(_) => 8 * self.width,
                SpatialEnter(_) | SpatialExit(_) => self.width,
                CompactJobs(_) => 5 * self.width,
                SpatialTemporary(_) | FragmentCounter | Indices(_) | NodeCounter
                | SweepIndices(_) | SweepCosts(_) => self.width,
                PresplitPriorities(_) => self.width,
                PresplitCounts(_) | HplocKeys(_) => 4,
                HplocTree(_) => 8 * self.width,
                HplocDeltas(_) => 8,
                HplocClusters(_) => self.width,
                SweepFlags(_) => 1,
                SweepBounds(_) | SweepTemporary(_) => 6 * self.width,
                _ => unreachable!(),
            };
            event(10000 + (stride * part.count()) as u32);
        }
        if i == self.deny {
            live.push(None);
            return None;
        }
        let v = Vec::with_capacity(part.count());
        live.push(Some(v.as_ptr() as usize));
        Some(v)
    }
    fn release<T>(&self, _part: HandlePart, v: Vec<T>) {
        assert!(v.is_empty());
        let mut live = self.live.lock().unwrap();
        let i = live
            .iter()
            .position(|x| *x == Some(v.as_ptr() as usize))
            .unwrap();
        live[i] = None;
        if self.deny == usize::MAX {
            event(500 + i as u32);
        }
    }
}
fn trace(input: &mut &[u8], end: u32) {
    let mut expected = Vec::new();
    loop {
        let x = u32::from_ne_bytes(read(input));
        if x == end {
            break;
        }
        expected.push(x);
    }
    assert_eq!(EVENTS.take(), expected);
}
fn error(input: &mut &[u8], code: Code) {
    assert_eq!(code as u32, u32::from_ne_bytes(read(input)));
    let n = input.iter().position(|x| *x == 0).unwrap();
    assert_eq!(last_error_bytes(), input[..n]);
    *input = &input[n + 1..];
}

macro_rules! cases {
    ($input:ident,$handle:ident,$layout:ident,$buffer:ident,$f:ty,$i:ty,$spatial:expr) => {{
        let mesh: Vec<_> = (0..if $spatial { 50000 } else { 25000 })
            .map(|i| {
                if $spatial {
                    let z = (2 * i) as $f;
                    return [[0., 0., z], [1., 0., z], [0., 1., z]];
                }
                let x = (i % 2) as $f;
                let z = ((i * 37) % 5000) as $f * 4.;
                [[x, 0., z], [x + 3., 0., z], [x, 1., z]]
            })
            .collect();
        let ctx = BvhContext {
            spawn: Some(&enqueue),
            barrier: Some(&drain),
            parallel_for: Some(&reverse),
        };
        for (hp, refusals) in if $spatial {
            vec![(false, 2..14)]
        } else {
            vec![(false, 5..17), (true, 7..11)]
        } {
            for deny in refusals.chain([usize::MAX]) {
                let pool = Arc::new(Pool {
                    width: size_of::<$i>(),
                    deny,
                    live: Mutex::default(),
                });
                let mut h = $handle::new_with_allocator(Layout::$layout as i32, &ctx, pool.clone())
                    .unwrap();
                for step in 0..if $spatial {
                    4
                } else if hp {
                    3
                } else {
                    5
                } {
                    let n = if $spatial {
                        [50000, 5, 3, 7][step]
                    } else if hp && step == 2 {
                        1
                    } else if step == 1 || step == 2 {
                        24998
                    } else {
                        25000
                    };
                    if $spatial {
                        h.set_settings(Settings {
                            flags: BUILD_THREADED,
                            hq_leaf_prims: if step == 2 { 3 } else { 1 },
                            ..Default::default()
                        })
                        .unwrap();
                    } else {
                        let mut flags = BUILD_THREADED | BUILD_PRESPLIT;
                        if hp {
                            flags |= BUILD_HPLOC | BUILD_PRESPLIT_POST_PASS;
                            if step > 0 {
                                flags &= !BUILD_PRESPLIT;
                            }
                        } else if step % 2 == 0 {
                            flags |= BUILD_FULL_SWEEP;
                        }
                        if step >= 2 {
                            flags |= BUILD_PRESPLIT_POST_PASS;
                        }
                        h.set_settings(Settings {
                            flags,
                            presplit_factor: 1.25,
                            c_trav: 32.,
                            c_int: 1.,
                            ..Default::default()
                        })
                        .unwrap();
                    }
                    let result = h.build(
                        &mesh[..n],
                        if $spatial {
                            Quality::High
                        } else {
                            Quality::Default
                        },
                    );
                    trace($input, u32::MAX);
                    if deny != usize::MAX {
                        assert_eq!(result, Err(Code::OutOfMemory));
                        error($input, result.unwrap_err());
                        assert_eq!(h.layout_id(), u32::from_ne_bytes(read($input)) as i32);
                        error($input, h.info().unwrap_err());
                        break;
                    }
                    result.unwrap();
                    let info = h.info().unwrap();
                    for value in [
                        info.flags as u64,
                        info.prim_count,
                        info.index_count,
                        info.node_count,
                    ] {
                        assert_eq!(value, u32::from_ne_bytes(read($input)) as u64);
                    }
                    assert_eq!(
                        info.index_count,
                        if $spatial {
                            if step == 2 {
                                4
                            } else {
                                n as u64
                            }
                        } else {
                            (if hp && step > 0 { 1 } else { 2 }) * n as u64
                        }
                    );
                    let $buffer::Nodes(nodes) = h.buffer(Buffer::Nodes).unwrap() else {
                        panic!()
                    };
                    let $buffer::PrimIndices(ids) = h.buffer(Buffer::PrimIndices).unwrap() else {
                        panic!()
                    };
                    let live = pool.live.lock().unwrap().clone();
                    assert_eq!(
                        live[if $spatial {
                            u32::from_ne_bytes(read($input)) as usize
                        } else {
                            2
                        }],
                        Some(nodes.as_ptr() as usize)
                    );

                    let mut word = || <$i>::from_ne_bytes(read($input));
                    let mut seen = vec![0; n];
                    for (i, node) in nodes.iter().enumerate() {
                        if i == 1 {
                            continue;
                        }
                        for x in node.min {
                            assert_eq!(x.to_bits(), word());
                        }
                        assert_eq!(node.left_first, word());
                        for x in node.max {
                            assert_eq!(x.to_bits(), word());
                        }
                        assert_eq!(node.tri_count, word());
                        if node.is_leaf() {
                            let first = node.left_first as usize;
                            for &id in &ids[first..first + node.tri_count as usize] {
                                seen[id as usize] += 1;
                            }
                        }
                    }
                    let slot = if $spatial {
                        u32::from_ne_bytes(read($input)) as usize
                    } else {
                        3
                    };
                    assert_eq!(live[slot], Some(ids.as_ptr() as usize));
                    let mut word = || <$i>::from_ne_bytes(read($input));
                    for &id in ids {
                        assert_eq!(id, word());
                    }
                    assert!(seen.into_iter().all(|count| count
                        == if $spatial || (hp && step > 0) || step >= 2 {
                            1
                        } else {
                            2
                        }));
                }
                drop(h);
                assert!(pool.live.lock().unwrap().iter().all(Option::is_none));
                assert!(JOBS.take().is_empty());
                trace($input, 104);
            }
        }
    }};
}
pub(super) fn check(input: &mut &[u8]) {
    cases!(input, SingleHandle, Bvh, SingleBuffer, f32, u32, false);
    cases!(input, DoubleHandle, Double, DoubleBuffer, f64, u64, false);
    cases!(input, SingleHandle, Bvh, SingleBuffer, f32, u32, true);
    cases!(input, DoubleHandle, Double, DoubleBuffer, f64, u64, true);
}
