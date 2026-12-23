// Rust-specific allocation refusals. Even a non-null vector can be too
// small. Neither handle creation nor list replacement may grow it.
use std::sync::{Arc, Mutex};
use tinybvh_rust::{c_api::*, BvhContext};

struct Short {
    short: HandlePart,
    released: Mutex<Vec<HandlePart>>,
}

impl HandleAllocator for Short {
    fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
        Some(Vec::with_capacity(
            part.count() - usize::from(part == self.short),
        ))
    }
    fn release<T>(&self, part: HandlePart, data: Vec<T>) {
        assert!(data.is_empty());
        assert_eq!(
            data.capacity(),
            part.count() - usize::from(part == self.short)
        );
        self.released.lock().unwrap().push(part);
    }
}

fn short(part: HandlePart) -> Arc<Short> {
    Arc::new(Short {
        short: part,
        released: Mutex::default(),
    })
}

#[test]
fn undersized_handle_storage_rolls_back_in_reverse_order() {
    let ctx = BvhContext::serial();
    for layout in [Layout::Bvh, Layout::Gpu4, Layout::Cpu4Double] {
        for part in [HandlePart::Header, HandlePart::Layout(layout)] {
            let pool = short(part);
            let result = if layout == Layout::Cpu4Double {
                DoubleHandle::new_with_allocator(layout as i32, &ctx, pool.clone()).map(drop)
            } else {
                SingleHandle::new_with_allocator(layout as i32, &ctx, pool.clone()).map(drop)
            };
            assert_eq!(result, Err(Code::OutOfMemory));
            assert_eq!(last_error(), "tbvh_create: out of memory");
            let mut expected = vec![part];
            if part != HandlePart::Header {
                expected.push(HandlePart::Header);
            }
            assert_eq!(*pool.released.lock().unwrap(), expected);
        }
    }
}

#[test]
fn failed_list_and_placement_replacement_keep_the_previous_tree() {
    let ctx = BvhContext::serial();
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    let mut leaf = DoubleHandle::new(Layout::Double as i32).unwrap();
    leaf.build(&mesh, Quality::Quick).unwrap();
    let pool = short(HandlePart::BlasList(2));
    let mut top =
        DoubleHandle::new_with_allocator(Layout::Double as i32, &ctx, pool.clone()).unwrap();
    top.build_tlas(&mut [DoubleInstance::new(0)], &[&leaf])
        .unwrap();
    let mut next = [DoubleInstance::new(0)];
    next[0].transform[11] = 1.;
    let before = next[0].to_ne_bytes();
    let refs = [&leaf; 3];
    for n in [2, 3] {
        let mut called = false;
        let result = top.build_tlas_with_allocator(&mut next, &refs[..n], |_| {
            called = true;
            None
        });
        assert_eq!(called, n == 3);
        assert_eq!(result, Err(Code::OutOfMemory));
        assert_eq!(next[0].to_ne_bytes(), before);
        let mut ray = tinybvh_rust::double::Ray::new([0.25, 0.25, 2.], [0., 0., -1.], 4.);
        top.intersect(&mut ray).unwrap();
        assert_eq!(ray.hit.t, 2.);
    }
    drop(top);
    use HandlePart::{BlasList, Header};
    assert_eq!(
        *pool.released.lock().unwrap(),
        [
            BlasList(2),
            BlasList(3),
            HandlePart::Layout(tinybvh_rust::c_api::Layout::Double),
            BlasList(1),
            Header
        ]
    );
}

#[test]
fn binary_maintenance_returns_original_storage() {
    #[derive(Default)]
    struct Trace(Mutex<Vec<(HandlePart, usize)>>);
    impl HandleAllocator for Trace {
        fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
            let data = Vec::with_capacity(part.count());
            self.0.lock().unwrap().push((part, data.as_ptr() as usize));
            Some(data)
        }
        fn release<T>(&self, part: HandlePart, data: Vec<T>) {
            self.0
                .lock()
                .unwrap()
                .retain(|p| *p != (part, data.as_ptr() as usize));
        }
    }
    let pool = Arc::new(Trace::default());
    let mesh: Vec<_> = (0..16)
        .map(|i| {
            let x = i as f64 * 2.;
            [[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]]
        })
        .collect();
    let mut h = DoubleHandle::new_with_allocator(
        Layout::Double as i32,
        &BvhContext::serial(),
        pool.clone(),
    )
    .unwrap();
    h.build(&mesh, Quality::Quick).unwrap();
    h.optimize(1).unwrap();
    h.refit(&mesh).unwrap();
    drop(h);
    assert_eq!(*pool.0.lock().unwrap(), vec![]);
}

#[test]
fn undersized_binary_storage_breaks_the_handle() {
    for part in [
        HandlePart::Nodes(2),
        HandlePart::Indices(1),
        HandlePart::Fragments(1),
    ] {
        let pool = short(part);
        let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
        let mut h = SingleHandle::new_with_allocator(
            Layout::Bvh as i32,
            &BvhContext::serial(),
            pool.clone(),
        )
        .unwrap();
        assert_eq!(h.build(&mesh, Quality::Quick), Err(Code::OutOfMemory));
        assert_eq!(h.layout_id(), 0);
        assert_eq!(h.build(&mesh, Quality::Quick), Err(Code::InvalidHandle));
        assert!(pool.released.lock().unwrap().contains(&part));
    }
}

#[test]
fn native_workers_publish_the_complete_permutation_before_releasing_scratch() {
    use HandlePart::*;
    const N: usize = 50_000;
    let mesh: Vec<_> = (0..N)
        .map(|i| {
            let x = (i % 250) as f64 * 2.;
            let y = (i / 250) as f64 * 2.;
            [[x, y, 0.], [x + 1., y, 0.], [x, y + 1., 0.]]
        })
        .collect();
    let pool = short(BlasList(1));
    let mut h = DoubleHandle::new_with_allocator(
        tinybvh_rust::c_api::Layout::Double as i32,
        &BvhContext::default(),
        pool.clone(),
    )
    .unwrap();
    for extra in [0, BUILD_FULL_SWEEP, 0] {
        h.set_settings(Settings {
            flags: BUILD_THREADED | extra,
            ..Settings::default()
        })
        .unwrap();
        h.build(&mesh, Quality::Default).unwrap();
        let DoubleBuffer::PrimIndices(ids) = h.buffer(Buffer::PrimIndices).unwrap() else {
            panic!()
        };
        let mut seen = vec![false; N];
        for &id in ids {
            assert!(!std::mem::replace(&mut seen[id as usize], true));
        }
        assert!(seen.into_iter().all(|b| b));
        // Each ray lies strictly inside one triangle and misses all others.
        for (i, tri) in mesh
            .iter()
            .enumerate()
            .step_by(127)
            .chain(mesh.iter().enumerate().next_back())
        {
            let [x, y, _] = tri[0];
            let mut ray =
                tinybvh_rust::double::Ray::new([x + 0.25, y + 0.25, 3.], [0., 0., -1.], 10.);
            h.intersect(&mut ray).unwrap();
            assert_eq!((ray.hit.prim, ray.hit.t), (i as u64, 3.));
        }
        let mut released = vec![NodeCounter];
        if extra != 0 {
            released.extend([SweepIndices(N); 3]);
            released.extend([SweepBounds(N); 3]);
            released.extend([SweepTemporary(N), SweepCosts(N), SweepFlags(N)]);
        }
        assert_eq!(
            std::mem::take(&mut *pool.released.lock().unwrap()),
            released
        );
    }
    drop(h);
    assert_eq!(
        *pool.released.lock().unwrap(),
        [
            Nodes(2 * N),
            Indices(N),
            Fragments(N),
            HandlePart::Layout(tinybvh_rust::c_api::Layout::Double),
            Header
        ]
    );
}

#[test]
fn invalid_presplit_budget_does_not_consume_the_previous_tree() {
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    let mut h = DoubleHandle::new(Layout::Double as i32).unwrap();
    h.build(&mesh, Quality::Quick).unwrap();
    for factor in [f32::NAN, -1., f32::INFINITY, 2147483648.] {
        h.set_settings(Settings {
            flags: BUILD_PRESPLIT,
            presplit_factor: factor,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(h.build(&mesh, Quality::Default), Err(Code::InvalidArgument));
        let mut ray = tinybvh_rust::double::Ray::new([0.25, 0.25, 2.], [0., 0., -1.], 5.);
        h.intersect(&mut ray).unwrap();
        assert_eq!(ray.hit.t, 2.);
    }
}

#[test]
fn short_presplit_and_hploc_buffers_are_returned_without_growth() {
    use HandlePart::*;
    // Each triangle spans the split plane at x=2, so there are four
    // actual fragments and capacity for five.
    let mesh = [
        [[0., 0., 0.], [3., 0., 0.], [0., 1., 0.]],
        [[1., 0., 1.], [4., 0., 1.], [1., 1., 1.]],
    ];
    for part in [
        PresplitPriorities(2),
        PresplitCounts(5),
        HplocTree(8),
        HplocKeys(8),
        HplocDeltas(4),
        HplocClusters(16),
    ] {
        let pool = short(part);
        let mut h = SingleHandle::new_with_allocator(
            tinybvh_rust::c_api::Layout::Bvh as i32,
            &BvhContext::serial(),
            pool.clone(),
        )
        .unwrap();
        h.set_settings(Settings {
            flags: BUILD_PRESPLIT | BUILD_HPLOC,
            presplit_factor: 1.5,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            h.build(&mesh, Quality::Default),
            Err(Code::OutOfMemory),
            "{part:?}"
        );
        assert_eq!(h.info(), Err(Code::InvalidHandle));
        drop(h);
        assert_eq!(
            pool.released
                .lock()
                .unwrap()
                .iter()
                .filter(|&&p| p == part)
                .count(),
            1
        );
    }
}
