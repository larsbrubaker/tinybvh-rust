use super::{
    cache_alloc::{status, Pool},
    take,
};
use std::sync::{Arc, Mutex, Weak};
use tinybvh_rust::{c_api::*, BvhContext};

static ACTIVE: Mutex<Weak<Pool>> = Mutex::new(Weak::new());
fn reverse(n: u32, body: &(dyn Fn(u32) + Sync)) {
    let pool = ACTIVE.lock().unwrap().upgrade().unwrap();
    pool.schedule(n);
    for i in (0..n).rev() {
        body(i);
    }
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

pub fn direct(input: &mut &[u8]) {
    for mode in 0..7 {
        macro_rules! case {
            ($layout:ident,$handle:ident,$view:ident,$float:ty) => {{
                let n = if mode == 0 { 2 } else { 64 };
                let mesh: Vec<_> = (0..n)
                    .map(|i| {
                        let x = (2 * i) as $float;
                        [[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]]
                    })
                    .collect();
                let mut moved = mesh.clone();
                for (i, triangle) in moved.iter_mut().enumerate() {
                    for v in triangle {
                        v[2] = (i % 3) as $float;
                    }
                }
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
                let (mut fail, mut count) = (0, 0);
                while fail <= count {
                    let pool = Arc::new(Pool::new(fail));
                    let mut h = $handle::new_with_allocator(
                        Layout::$layout as i32,
                        &BvhContext::serial(),
                        pool.clone(),
                    )
                    .unwrap();
                    h.set_settings(settings).unwrap();
                    for step in 0..4 {
                        if mode == 4 && step == 2 {
                            let mut edit = settings;
                            edit.flags |= BUILD_DISCARD_INTERMEDIATES;
                            h.set_settings(edit).unwrap();
                        }
                        let r = match step {
                            0 if mode == 5 => h.build(&mesh[..2], Quality::Default),
                            0 | 1 => h.build(&mesh, Quality::Default),
                            2 => h.refit(&moved),
                            _ => h.optimize(1),
                        };
                        pool.trace(input);
                        status(input, r);
                        status(input, h.info().map(|_| ()));
                        if r.is_err() {
                            h.set_kernel(tinybvh_rust::CpuKernel::Scalar);
                            assert_ne!(fail, 0);
                            break;
                        }
                        if fail != 0 {
                            continue;
                        }
                        super::info(input, h.info().unwrap());
                        let len = u32::from_ne_bytes(take(input)) as usize;
                        let $view::Packed(data) = h.buffer(Buffer::Nodes).unwrap() else {
                            panic!()
                        };
                        pool.owns(data);
                        assert_eq!(len, std::mem::size_of_val(data));
                        for (i, line) in data.iter().enumerate() {
                            assert_eq!(
                                line.0,
                                take::<64>(input),
                                "{} mode {mode} step {step} line {i}",
                                stringify!($layout)
                            );
                        }
                        if mode == 3 || (mode == 4 && step == 2) {
                            break;
                        }
                    }
                    if fail == 0 {
                        count = take::<1>(input)[0] as usize;
                    }
                    drop(h);
                    pool.trace(input);
                    pool.check();
                    fail += 1;
                }
            }};
        }
        case!(Cpu4Double, DoubleHandle, DoubleBuffer, f64);
        case!(Cpu4, SingleHandle, SingleBuffer, f32);
        case!(Cpu8, SingleHandle, SingleBuffer, f32);
    }
}
