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
            HandlePart::Nodes(2),
            HandlePart::Indices(1),
            HandlePart::Fragments(1),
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

#[test]
fn spatial_child_refusal_drains_workers_and_releases_every_buffer() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Pool {
        live: AtomicUsize,
        bounds: AtomicUsize,
        compact: AtomicUsize,
    }
    impl HandleAllocator for Pool {
        fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
            match part {
                HandlePart::SpatialBounds(864)
                    if self.bounds.fetch_add(1, Ordering::Relaxed) == 1 =>
                {
                    return None
                }
                HandlePart::CompactJobs(_) => {
                    self.compact.fetch_add(1, Ordering::Relaxed);
                }
                _ => {}
            }
            self.live.fetch_add(1, Ordering::Relaxed);
            Some(Vec::with_capacity(part.count()))
        }
        fn release<T>(&self, part: HandlePart, data: Vec<T>) {
            assert_eq!(data.capacity(), part.count());
            self.live.fetch_sub(1, Ordering::Relaxed);
        }
    }
    // The root and both children pass the threshold. Only the submitted
    // sibling needs another set of bin buffers.
    let mesh: Vec<_> = (0..100000)
        .map(|i| {
            let z = 2. * i as f64;
            [[0., 0., z], [1., 0., z], [0., 1., z]]
        })
        .collect();
    let pool = Arc::new(Pool {
        live: 0.into(),
        bounds: 0.into(),
        compact: 0.into(),
    });
    let mut h = DoubleHandle::new_with_allocator(
        Layout::Double as i32,
        &BvhContext::default(),
        pool.clone(),
    )
    .unwrap();
    h.set_settings(Settings {
        flags: BUILD_THREADED,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(h.build(&mesh, Quality::High), Err(Code::OutOfMemory));
    assert_eq!(h.info(), Err(Code::InvalidHandle));
    drop(h);
    assert_eq!(pool.bounds.load(Ordering::Relaxed), 2);
    assert_eq!(pool.compact.load(Ordering::Relaxed), 0);
    assert_eq!(pool.live.load(Ordering::Relaxed), 0);
}

#[test]
fn odd_spatial_reservation_grows_even_when_half_sizes_match() {
    use HandlePart::*;
    // Four quick triangles use 8 nodes. Three spatial triangles need
    // 9 nodes but the same four primitive and fragment slots.
    let mesh: Vec<_> = (0..4)
        .map(|i| {
            let z = i as f32;
            [[0., 0., z], [1., 0., z], [0., 1., z]]
        })
        .collect();
    for part in [Nodes(9), SpatialTemporary(4)] {
        let pool = short(part);
        let mut h = SingleHandle::new_with_allocator(
            tinybvh_rust::c_api::Layout::Bvh as i32,
            &BvhContext::serial(),
            pool.clone(),
        )
        .unwrap();
        h.set_settings(Settings {
            flags: 0,
            ..Default::default()
        })
        .unwrap();
        h.build(&mesh, Quality::Quick).unwrap();
        assert_eq!(h.build(&mesh[..3], Quality::High), Err(Code::OutOfMemory));
        assert_eq!(h.info(), Err(Code::InvalidHandle));
        drop(h);
        let released = pool.released.lock().unwrap();
        assert_eq!(&released[..3], &[Nodes(8), Indices(4), Fragments(4)]);
        assert_eq!(released.iter().filter(|&&p| p == part).count(), 1);
    }
}

#[test]
fn invalid_simd_budget_keeps_existing_tree() {
    use tinybvh_rust::CpuKernel;
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    for kernel in [CpuKernel::Neon, CpuKernel::Avx2] {
        let mut h = SingleHandle::new(Layout::Bvh as i32).unwrap();
        h.set_kernel(kernel);
        h.build(&mesh, Quality::Quick).unwrap();
        for flags in [BUILD_BINNED, 0] {
            for presplit_factor in [f32::NAN, f32::INFINITY, -1., 2147483648.] {
                h.set_settings(Settings {
                    flags: flags | BUILD_PRESPLIT | BUILD_USE_SIMD,
                    presplit_factor,
                    ..Default::default()
                })
                .unwrap();
                assert_eq!(h.build(&mesh, Quality::Default), Err(Code::InvalidArgument));
                let mut ray = tinybvh_rust::Ray::new([0.25, 0.25, 2.], [0., 0., -1.], 4.);
                h.intersect(&mut ray).unwrap();
                assert_eq!(ray.hit.t, 2.);
            }
        }
    }
}

#[test]
fn small_simd_rebuild_reuses_bonsai_buffers() {
    let mesh: Vec<_> = (0..1000)
        .map(|i| {
            let z = i as f32;
            [[0., 0., z], [1., 0., z], [0., 1., z]]
        })
        .collect();
    let pool = short(HandlePart::BlasList(1));
    let mut h =
        SingleHandle::new_with_allocator(Layout::Bvh as i32, &BvhContext::serial(), pool.clone())
            .unwrap();
    h.set_kernel(tinybvh_rust::CpuKernel::Neon);
    h.set_settings(Settings {
        flags: BUILD_USE_SIMD,
        ..Default::default()
    })
    .unwrap();
    h.build(&mesh, Quality::Default).unwrap();
    h.set_settings(Settings {
        flags: BUILD_USE_SIMD | BUILD_BINNED,
        ..Default::default()
    })
    .unwrap();
    let before = pool.released.lock().unwrap().len();
    h.build(&mesh[..5], Quality::Default).unwrap();
    assert_eq!(pool.released.lock().unwrap().len(), before);
    drop(h);
    assert!(pool
        .released
        .lock()
        .unwrap()
        .contains(&HandlePart::Nodes(2000)));
}

#[test]
fn invalid_presplit_budget_keeps_converted_trees() {
    let mesh: Vec<_> = (0..20)
        .map(|i| {
            let z = i as f32;
            [[0., 0., z], [1., 0., z], [0., 1., z]]
        })
        .collect();
    let wide: Vec<_> = mesh.iter().map(|t| t.map(|p| p.map(f64::from))).collect();
    let invalid = Settings {
        flags: BUILD_USE_SIMD | BUILD_BINNED | BUILD_PRESPLIT,
        presplit_factor: f32::NAN,
        ..Default::default()
    };
    for layout in [
        Layout::Gpu,
        Layout::Gpu4,
        Layout::Cpu4,
        Layout::Cpu8,
        Layout::Cw,
        Layout::Amd4,
        Layout::Amd8,
    ] {
        let mut h = SingleHandle::new(layout as i32).unwrap();
        h.build(&mesh, Quality::Default).unwrap();
        let old = h.info().unwrap();
        h.set_settings(invalid).unwrap();
        assert_eq!(
            h.build(&mesh[..2], Quality::Default),
            Err(Code::InvalidArgument)
        );
        assert_eq!(h.info().unwrap(), old);
    }
    let mut h = DoubleHandle::new(Layout::Cpu4Double as i32).unwrap();
    h.build(&wide, Quality::Default).unwrap();
    let old = h.info().unwrap();
    h.set_settings(invalid).unwrap();
    assert_eq!(
        h.build(&wide[..2], Quality::Default),
        Err(Code::InvalidArgument)
    );
    assert_eq!(h.info().unwrap(), old);
}

#[test]
fn undersized_avx_scratch_stops_before_presplitting() {
    let mesh = vec![[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]; 50000];
    let pool = short(HandlePart::AvxScratch(62500));
    let mut h =
        SingleHandle::new_with_allocator(Layout::Bvh as i32, &BvhContext::default(), pool.clone())
            .unwrap();
    h.set_kernel(tinybvh_rust::CpuKernel::Avx2);
    h.set_settings(Settings {
        flags: BUILD_USE_SIMD | BUILD_BINNED | BUILD_PRESPLIT | BUILD_THREADED,
        presplit_factor: 0.25,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(h.build(&mesh, Quality::Default), Err(Code::OutOfMemory));
    assert_eq!(h.info(), Err(Code::InvalidHandle));
    drop(h);
    assert_eq!(
        *pool.released.lock().unwrap(),
        [
            HandlePart::AvxScratch(62500),
            HandlePart::Nodes(125000),
            HandlePart::Indices(62500),
            HandlePart::Fragments(62500),
            HandlePart::NodeCounter,
            HandlePart::Layout(Layout::Bvh),
            HandlePart::Header,
        ]
    );
}

#[test]
fn bonsai_hq_task_refusal_drains_queued_sibling() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static QUEUE: Mutex<Vec<Box<dyn FnOnce() + Send>>> = Mutex::new(Vec::new());
    static DRAINED: AtomicUsize = AtomicUsize::new(0);
    fn drain() {
        loop {
            let job = QUEUE.lock().unwrap().pop();
            let Some(job) = job else { break };
            job();
            DRAINED.fetch_add(1, Relaxed);
        }
    }
    #[derive(Default)]
    struct Pool {
        tasks: AtomicUsize,
        live: AtomicUsize,
    }
    impl HandleAllocator for Pool {
        fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
            if part == HandlePart::BonsaiTask && self.tasks.fetch_add(1, Relaxed) == 1 {
                return None;
            }
            self.live.fetch_add(1, Relaxed);
            Some(Vec::with_capacity(part.count()))
        }
        fn release<T>(&self, part: HandlePart, data: Vec<T>) {
            assert_eq!(data.capacity(), part.count());
            self.live.fetch_sub(1, Relaxed);
        }
    }
    let ctx = BvhContext {
        spawn: Some(&|job| QUEUE.lock().unwrap().push(job)),
        barrier: Some(&drain),
        parallel_for: None,
    };
    let mesh: Vec<_> = (0..50000)
        .map(|i| {
            let z = i as f32;
            [[0., 0., z], [1., 0., z], [0., 1., z]]
        })
        .collect();
    let pool = Arc::new(Pool::default());
    let mut h = SingleHandle::new_with_allocator(Layout::Bvh as i32, &ctx, pool.clone()).unwrap();
    h.set_kernel(tinybvh_rust::CpuKernel::Avx2);
    h.set_settings(Settings {
        flags: BUILD_USE_SIMD | BUILD_SPATIAL_SPLITS | BUILD_THREADED,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(h.build(&mesh, Quality::Default), Err(Code::OutOfMemory));
    assert_eq!(h.info(), Err(Code::InvalidHandle));
    drop(h);
    assert_eq!(pool.tasks.load(Relaxed), 2);
    assert_eq!(DRAINED.load(Relaxed), 1);
    assert!(QUEUE.lock().unwrap().is_empty());
    assert_eq!(pool.live.load(Relaxed), 0);
}

#[test]
fn bonsai_hq_native_workers_reuse_and_pack_every_cell() {
    use HandlePart::*;
    // Both halves exceed the 32,768 threshold for multiple slices.
    const N: usize = 100_000;
    let mesh: Vec<_> = (0..N)
        .map(|i| {
            let z = i as f32;
            [[0., 0., z], [1., 0., z], [0., 1., z]]
        })
        .collect();
    let pool = short(BlasList(1));
    let mut h = SingleHandle::new_with_allocator(
        tinybvh_rust::c_api::Layout::Bvh as i32,
        &BvhContext::default(),
        pool.clone(),
    )
    .unwrap();
    h.set_kernel(tinybvh_rust::CpuKernel::Avx2);
    h.set_settings(Settings {
        flags: BUILD_USE_SIMD | BUILD_SPATIAL_SPLITS | BUILD_THREADED,
        ..Default::default()
    })
    .unwrap();
    for n in [N, 50000, 1025, 1] {
        h.build(&mesh[..n], Quality::Default).unwrap();
        let SingleBuffer::PrimIndices(ids) = h.buffer(Buffer::PrimIndices).unwrap() else {
            panic!()
        };
        assert_eq!(ids.len(), n);
        let mut seen = vec![false; n];
        for &id in ids {
            assert!(!std::mem::replace(&mut seen[id as usize], true));
        }
        for i in (0..n).step_by(997).chain([n - 1]) {
            let mut ray = tinybvh_rust::Ray::new([0.25, 0.25, i as f32 + 0.5], [0., 0., -1.], 1.);
            h.intersect(&mut ray).unwrap();
            assert_eq!((ray.hit.prim, ray.hit.t), (i as u32, 0.5));
        }
    }
    drop(h);
    let released = pool.released.lock().unwrap();
    for (part, count) in [
        (Nodes(3 * N), 1),
        (Indices(3 * N / 2), 5),
        (BonsaiMasks(3 * N), 4),
        (BonsaiParts(18), 1),
        (BonsaiParts(9), 3),
    ] {
        assert_eq!(
            released.iter().filter(|&&p| p == part).count(),
            count,
            "{part:?}"
        );
    }
}

#[test]
fn single_leaf_gpu_queries_use_the_current_mesh_after_rebuild() {
    let earlier = [
        [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
        [[3., 0., 0.], [4., 0., 0.], [3., 1., 0.]],
    ];
    let current = [[[9., 0., 0.], [10., 0., 0.], [9., 1., 0.]]];
    let mut h = SingleHandle::new(Layout::Gpu as i32).unwrap();
    h.build(&earlier, Quality::Default).unwrap();
    let SingleBuffer::Vertices(v) = h.buffer(Buffer::Triangles).unwrap() else {
        panic!()
    };
    let old = v.to_vec();
    h.build(&current, Quality::Default).unwrap();
    // C keeps the old upload buffer when the root is a single leaf.
    assert_eq!(
        h.buffer(Buffer::Triangles).unwrap(),
        SingleBuffer::Vertices(&old)
    );
    // The Rust traversal and typed upload path must still use current vertices.
    let gpu = tinybvh_rust::GpuBvh::build_configured(&current, Default::default());
    assert_eq!(gpu.vertices().len(), 3);
    assert_eq!(gpu.vertices()[0][0], 9.);
    for (x, hit) in [(0.25, false), (3.25, false), (9.25, true)] {
        let mut r = tinybvh_rust::Ray::new([x, 0.25, 2.], [0., 0., -1.], 5.);
        assert_eq!(h.is_occluded(&r).unwrap(), hit);
        h.intersect(&mut r).unwrap();
        assert_eq!(r.hit.t, if hit { 2. } else { 5. });
    }
}

#[test]
fn gpu_conversion_refuses_short_allocations_and_honors_requested_capacity() {
    use HandlePart::{GpuNodes, GpuVertices};
    let mesh: Vec<_> = (0..5)
        .map(|i| {
            let x = i as f32 * 2.;
            [[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]]
        })
        .collect();
    for part in [GpuNodes(6), GpuVertices(15)] {
        let pool = short(part);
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
        assert_eq!(h.build(&mesh, Quality::Default), Err(Code::OutOfMemory));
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
    struct Extra(Mutex<Vec<usize>>);
    impl HandleAllocator for Extra {
        fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
            if let GpuNodes(n) = part {
                self.0.lock().unwrap().push(n);
            }
            Some(Vec::with_capacity(part.count() + 8))
        }
    }
    let pool = Arc::new(Extra(Mutex::default()));
    let mut h =
        SingleHandle::new_with_allocator(Layout::Gpu as i32, &BvhContext::serial(), pool.clone())
            .unwrap();
    h.set_settings(Settings {
        flags: BUILD_BINNED,
        ..Default::default()
    })
    .unwrap();
    for n in [2, 5, 3, 1, 4] {
        h.build(&mesh[..n], Quality::Default).unwrap();
    }
    assert_eq!(*pool.0.lock().unwrap(), [3, 6]);
}

#[test]
fn gpu_optimize_replaces_ordered_vertices_and_propagates_refusal() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    #[derive(Default)]
    struct Pool {
        live: AtomicUsize,
        vertices: AtomicUsize,
    }
    impl HandleAllocator for Pool {
        fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
            if let HandlePart::GpuVertices(_) = part {
                if self.vertices.fetch_add(1, Relaxed) == 1 {
                    return None;
                }
            }
            self.live.fetch_add(1, Relaxed);
            Some(Vec::with_capacity(part.count()))
        }
        fn release<T>(&self, part: HandlePart, data: Vec<T>) {
            assert_eq!(data.capacity(), part.count());
            self.live.fetch_sub(1, Relaxed);
        }
    }
    let mesh: Vec<_> = (0..64)
        .map(|i| {
            let z = i as f32;
            [[0., 0., z], [1., 0., z], [0., 1., z]]
        })
        .collect();
    let pool = Arc::new(Pool::default());
    let mut h =
        SingleHandle::new_with_allocator(Layout::Gpu as i32, &BvhContext::serial(), pool.clone())
            .unwrap();
    h.build(&mesh, Quality::Default).unwrap();
    assert_eq!(h.optimize(1), Err(Code::OutOfMemory));
    assert_eq!(h.info(), Err(Code::InvalidHandle));
    drop(h);
    assert_eq!(pool.vertices.load(Relaxed), 2);
    assert_eq!(pool.live.load(Relaxed), 0);
}

#[path = "support/c_bounds_storage.rs"]
mod bounds_storage;
