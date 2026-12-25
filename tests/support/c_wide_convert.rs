use super::{
    cache_alloc::{status, Pool},
    take,
};
use std::sync::{Arc, Condvar, Mutex, Weak};
use tinybvh_rust::{c_api::*, BvhContext};

static ACTIVE: Mutex<Weak<Pool>> = Mutex::new(Weak::new());
fn reverse(n: u32, body: &(dyn Fn(u32) + Sync)) {
    let pool = ACTIVE.lock().unwrap().upgrade().unwrap();
    pool.schedule(n);
    for i in (0..n).rev() {
        body(i);
    }
}
fn submit(job: Box<dyn FnOnce() + Send>) {
    ACTIVE.lock().unwrap().upgrade().unwrap().job(" S");
    job();
}
fn barrier() {
    ACTIVE.lock().unwrap().upgrade().unwrap().job(" B");
}
// Wait outside the queue lock so a running worker can enqueue descendants.
// This fixture runs one handle at a time. Every worker owns its job.
static JOBS: Mutex<Vec<std::thread::JoinHandle<()>>> = Mutex::new(Vec::new());
static PARENTS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static HOLD: Mutex<bool> = Mutex::new(false);
static GATE: Condvar = Condvar::new();
thread_local! {
    static WORKER: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
fn submit_async<const DEFER: bool, const LOG_NESTED: bool>(job: Box<dyn FnOnce() + Send>) {
    let parent = WORKER.get();
    let mut jobs = JOBS.lock().unwrap();
    // A worker can submit descendants on either side of root scratch
    // release. The gated run fixes that order and checks every event inline.
    if parent == 0 || LOG_NESTED {
        ACTIVE.lock().unwrap().upgrade().unwrap().job(" S");
    }
    let id = {
        let mut parents = PARENTS.lock().unwrap();
        parents.push(parent);
        parents.len()
    };
    jobs.push(std::thread::spawn(move || {
        WORKER.set(id);
        if DEFER {
            drop(GATE.wait_while(HOLD.lock().unwrap(), |hold| *hold).unwrap());
        }
        job();
    }));
}

fn children(parents: &[usize], parent: usize, trace: &mut String) {
    for (i, &p) in parents.iter().enumerate() {
        if p == parent {
            trace.push('(');
            children(parents, i + 1, trace);
            trace.push(')');
        }
    }
}

#[test]
fn submission_tree_preserves_parent_and_sibling_order() {
    let shape = |parents: &[usize]| {
        let mut result = String::new();
        children(parents, 0, &mut result);
        result
    };
    // Three root submissions and four nested jobs. The same tree can be
    // published depth first or after the root releases its private bins.
    let deferred = shape(&[0, 0, 0, 1, 1, 2, 4]);
    assert_eq!(deferred, shape(&[0, 1, 2, 1, 0, 5, 0]));
    assert_ne!(deferred, shape(&[0, 0, 0, 1, 1, 2, 5]));
    assert_ne!(deferred, shape(&[0, 0, 0, 1, 1, 3, 4]));
}

fn wait() {
    assert_eq!(WORKER.get(), 0);
    *HOLD.lock().unwrap() = false;
    GATE.notify_all();
    let mut joined = 0;
    loop {
        let next = JOBS.lock().unwrap().pop();
        let Some(thread) = next else { break };
        thread.join().unwrap();
        joined += 1;
    }
    let parents = std::mem::take(&mut *PARENTS.lock().unwrap());
    assert_eq!(joined, parents.len());
    let nested = parents.iter().filter(|&&p| p != 0).count();
    let mut trace = format!(" B{joined}/{nested}");
    children(&parents, 0, &mut trace);
    ACTIVE.lock().unwrap().upgrade().unwrap().job(&trace);
}

fn parallel(n: u32, body: &(dyn Fn(u32) + Sync)) {
    assert!(n > 1);
    let pool = ACTIVE.lock().unwrap().upgrade().unwrap();
    pool.schedule(n);
    std::thread::scope(|scope| {
        scope.spawn(|| (1..n).step_by(2).for_each(body));
        (0..n).step_by(2).for_each(body);
    });
}
pub fn compare(input: &mut &[u8], path: &str, disk: bool) {
    macro_rules! payload {
        (Packed, $data:ident) => {
            $data.iter().flat_map(|line| line.0).collect::<Vec<_>>()
        };
        (Blocks, $data:ident) => {
            $data
                .iter()
                .flatten()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>()
        };
    }
    for mode in 0..6 {
        macro_rules! case {
            ($layout:ident,$handle:ident,$view:ident,$kind:ident) => {{
                let n = u32::from_ne_bytes(take(input)) as usize;
                let (image, rest) = input.split_at(n);
                *input = rest;
                if disk {
                    std::fs::write(path, image).unwrap();
                }
                let mut fail = 0;
                let mut count = 0;
                while fail <= count {
                    let pool = Arc::new(Pool::new(fail));
                    let mut ctx = BvhContext::serial();
                    if mode == 5 {
                        ctx.parallel_for = Some(&reverse);
                        *ACTIVE.lock().unwrap() = Arc::downgrade(&pool);
                    }
                    let mut h =
                        $handle::new_with_allocator(Layout::$layout as i32, &ctx, pool.clone())
                            .unwrap();
                    let r = if disk {
                        h.load(path, None)
                    } else {
                        h.load_bytes(path, image, None)
                    };
                    pool.trace(input);
                    status(input, r);
                    status(input, h.info().map(|_| ()));
                    if fail == 0 {
                        count = take::<1>(input)[0] as usize;
                        let streams = if Layout::$layout == Layout::Cw { 2 } else { 1 };
                        for which in [Buffer::Nodes, Buffer::Triangles].into_iter().take(streams) {
                            let len = u32::from_ne_bytes(take(input)) as usize;
                            let $view::$kind(data) = h.buffer(which).unwrap() else {
                                panic!()
                            };
                            pool.owns(data);
                            let bytes = payload!($kind, data);
                            assert_eq!(len, bytes.len());
                            if let Some(i) =
                                bytes.iter().zip(&input[..len]).position(|(x, y)| x != y)
                            {
                                panic!(
                                    "{} mode {mode} byte {i}: Rust {} vs C++ {}",
                                    stringify!($layout),
                                    bytes[i],
                                    input[i]
                                );
                            }
                            *input = &input[len..];
                        }
                    }
                    drop(h);
                    pool.trace(input);
                    pool.check();
                    fail += 1;
                }
            }};
        }

        case!(Cw, SingleHandle, SingleBuffer, Blocks);
        case!(Amd8, SingleHandle, SingleBuffer, Blocks);
        case!(Gpu4, SingleHandle, SingleBuffer, Blocks);
        case!(Amd4, SingleHandle, SingleBuffer, Blocks);
        case!(Cpu4Double, DoubleHandle, DoubleBuffer, Packed);
        case!(Cpu4, SingleHandle, SingleBuffer, Packed);
        case!(Cpu8, SingleHandle, SingleBuffer, Packed);
    }
}

macro_rules! check_stream {
    (Packed,$data:ident,$input:ident,$mode:ident,$step:ident,$layout:ident) => {
        for (i, line) in $data.iter().enumerate() {
            assert_eq!(
                line.0,
                take::<64>($input),
                "{} mode {} step {} line {i}",
                stringify!($layout),
                $mode,
                $step
            );
        }
    };
    (Blocks,$data:ident,$input:ident,$mode:ident,$step:ident,$layout:ident) => {
        for (i, block) in $data.iter().enumerate() {
            assert_eq!(
                *block,
                std::array::from_fn(|_| u32::from_ne_bytes(take($input))),
                "{} mode {} step {} block {i}",
                stringify!($layout),
                $mode,
                $step
            );
        }
    };
}

pub fn direct(input: &mut &[u8], path: &str) {
    for mode in 0..25 {
        let steps = match mode {
            3 | 19..=24 => 1,
            4 => 3,
            _ => 4,
        };
        macro_rules! case {
            ($layout:ident,$handle:ident,$view:ident,$float:ty,$kind:ident) => {{
                let n = match mode {
                    0 => 2,
                    11 => 32768,
                    13 => 300,
                    15 => 8192,
                    16..=18 => 997,
                    19 => 50000,
                    20..=24 => 50003,
                    _ => 64,
                };
                let mesh: Vec<_> = (0..n)
                    .map(|i| {
                        let j = if mode >= 20 { (i * 7919) % n } else { i };
                        let x = (2 * j) as $float;
                        let y = if mode >= 20 {
                            (j % 7) as $float * 0.125
                        } else {
                            0.
                        };
                        [
                            [x, y, 0.],
                            [x + if mode == 13 { 1.5 } else { 1. }, y, 0.],
                            [x, y + 1., 0.],
                        ]
                    })
                    .collect();
                let mut moved = mesh.clone();
                for (i, triangle) in moved.iter_mut().enumerate() {
                    for v in triangle {
                        v[2] = (i % 3) as $float;
                    }
                }
                let faces: Vec<_> = (0..64)
                    .rev()
                    .map(|i| [3 * i, 3 * i + 1, 3 * i + 2])
                    .collect();
                let mut settings = Settings {
                    flags: BUILD_BINNED,
                    ..Default::default()
                };
                if mode == 6 {
                    settings.c_int = 2.25;
                    settings.c_trav = 3.5;
                }
                if mode >= 2 {
                    settings.flags |= BUILD_MINIMIZE_MEM_USE;
                }
                if mode == 3 {
                    settings.flags |= BUILD_DISCARD_INTERMEDIATES;
                }
                settings.flags |= match mode {
                    7 => BUILD_FULL_SWEEP,
                    8 => BUILD_HPLOC,
                    9 => BUILD_SPATIAL_SPLITS,
                    10 => {
                        settings.presplit_factor = 1.25;
                        BUILD_PRESPLIT
                    }
                    11 => BUILD_THREADED,
                    13 => {
                        settings.presplit_factor = 1.5;
                        BUILD_PRESPLIT
                    }
                    _ => 0,
                };
                if mode >= 15 {
                    settings.flags |= BUILD_THREADED | BUILD_USE_SIMD;
                }
                if matches!(mode, 17 | 18) {
                    settings.flags &= !BUILD_BINNED;
                    settings.bonsai_grid_prims = 32;
                }
                if mode == 18 {
                    settings.flags |= BUILD_SPATIAL_SPLITS;
                }
                if mode >= 20 && mode != 22 {
                    settings.flags &= !BUILD_USE_SIMD;
                }
                if mode == 21 {
                    settings.flags |= BUILD_FULL_SWEEP;
                }
                if mode >= 23 {
                    settings.flags |= BUILD_SPATIAL_SPLITS;
                }
                let (mut fail, mut count) = (0, 0);
                while fail <= count {
                    let pool = Arc::new(Pool::new(fail));
                    let mut ctx = BvhContext::serial();
                    if mode == 19 {
                        ctx.spawn = Some(&submit);
                        ctx.barrier = Some(&barrier);
                    }
                    if mode >= 20 {
                        *HOLD.lock().unwrap() = mode == 24;
                        ctx.spawn = match mode {
                            23 => Some(&submit_async::<false, false>),
                            24 => Some(&submit_async::<true, true>),
                            _ => Some(&submit_async::<false, true>),
                        };
                        ctx.barrier = Some(&wait);
                    }
                    if mode == 11 || mode >= 15 {
                        ctx.parallel_for = if mode == 11 {
                            Some(&reverse)
                        } else {
                            Some(&parallel)
                        };
                        *ACTIVE.lock().unwrap() = Arc::downgrade(&pool);
                    }
                    let mut h =
                        $handle::new_with_allocator(Layout::$layout as i32, &ctx, pool.clone())
                            .unwrap();
                    h.set_settings(settings).unwrap();
                    for step in 0..steps {
                        if mode == 12 && step == 1 {
                            h.save(path).unwrap();
                            let load = h.load(path, None);
                            pool.trace(input);
                            status(input, load);
                            if load.is_err() {
                                assert_ne!(fail, 0);
                                break;
                            }
                        }
                        if step == 2
                            && matches!(
                                Layout::$layout,
                                Layout::Gpu4 | Layout::Amd4 | Layout::Amd8 | Layout::Cw
                            )
                        {
                            continue;
                        }
                        if mode == 4 && step == 2 {
                            let mut edit = settings;
                            edit.flags |= BUILD_DISCARD_INTERMEDIATES;
                            h.set_settings(edit).unwrap();
                        }
                        let r = match step {
                            0 | 1 if mode == 14 => {
                                h.build_indexed(mesh.as_flattened(), &faces, Quality::Default)
                            }
                            2 if mode == 14 => h.refit_indexed(moved.as_flattened(), &faces),
                            0 if mode == 5 => h.build(&mesh[..2], Quality::Default),
                            0 | 1 => h.build(&mesh, Quality::Default),
                            2 => h.refit(&moved),
                            _ => h.optimize(1),
                        };
                        assert!(JOBS.lock().unwrap().is_empty());
                        assert!(PARENTS.lock().unwrap().is_empty());
                        pool.trace(input);
                        status(input, r);
                        status(input, h.info().map(|_| ()));
                        if r == Err(Code::NotRefittable) && step == 2 {
                            continue;
                        }
                        if r.is_err() {
                            h.set_kernel(tinybvh_rust::CpuKernel::Scalar);
                            assert_ne!(fail, 0);
                            break;
                        }
                        if fail != 0 {
                            continue;
                        }
                        if mode == 13 && step == 0 {
                            let mut native = $handle::new(Layout::$layout as i32).unwrap();
                            native.set_settings(settings).unwrap();
                            native.build(&mesh, Quality::Default).unwrap();
                            let mut snapshot = *input;
                            super::info(&mut snapshot, native.info().unwrap());
                            assert_eq!(native.info().unwrap().prim_count, 600);
                        }
                        super::info(input, h.info().unwrap());
                        if mode != 3 && mode != 4 {
                            let cost = h.sah_cost();
                            status(input, cost.map(|_| ()));
                            if let Ok(value) = cost {
                                assert_eq!(
                                    value.to_ne_bytes(),
                                    take(input),
                                    "{} mode {mode} step {step} SAH",
                                    stringify!($layout)
                                );
                            }
                        }
                        let streams = if Layout::$layout == Layout::Cw { 2 } else { 1 };
                        for which in [Buffer::Nodes, Buffer::Triangles].into_iter().take(streams) {
                            let len = u32::from_ne_bytes(take(input)) as usize;
                            let $view::$kind(data) = h.buffer(which).unwrap() else {
                                panic!()
                            };
                            pool.owns(data);
                            assert_eq!(len, std::mem::size_of_val(data));
                            check_stream!($kind, data, input, mode, step, $layout);
                        }
                    }
                    if fail == 0 {
                        count = take::<1>(input)[0] as usize;
                    }
                    drop(h);
                    pool.trace(input);
                    pool.check();
                    fail = if cfg!(debug_assertions) && mode >= 20 && fail == 0 {
                        assert!(count > 0);
                        count
                    } else {
                        fail + 1
                    };
                }
            }};
        }
        case!(Gpu4, SingleHandle, SingleBuffer, f32, Blocks);
        case!(Amd4, SingleHandle, SingleBuffer, f32, Blocks);
        case!(Amd8, SingleHandle, SingleBuffer, f32, Blocks);
        case!(Cw, SingleHandle, SingleBuffer, f32, Blocks);
        case!(Cpu4Double, DoubleHandle, DoubleBuffer, f64, Packed);
        case!(Cpu4, SingleHandle, SingleBuffer, f32, Packed);
        case!(Cpu8, SingleHandle, SingleBuffer, f32, Packed);
    }
}
