use super::{
    cache_alloc::{status, Pool},
    take,
};
use std::sync::Arc;
use tinybvh_rust::{c_api::*, BvhContext};

fn blocks(pool: &Pool, h: &SingleHandle<'_>) -> Vec<u8> {
    let mut bytes = Vec::new();
    for which in [Buffer::Nodes, Buffer::Triangles] {
        if which == Buffer::Triangles && h.layout() != Layout::Cw {
            break;
        }
        match h.buffer(which).unwrap() {
            SingleBuffer::Packed(data) => {
                pool.owns(data);
                bytes.extend(data.iter().flat_map(|c| c.0));
            }
            SingleBuffer::Blocks(data) => {
                pool.owns(data);
                bytes.extend(data.iter().flatten().flat_map(|v| v.to_ne_bytes()));
            }
            _ => panic!(),
        }
    }
    bytes
}
fn double_blocks(pool: &Pool, h: &DoubleHandle<'_>) -> Vec<u8> {
    let DoubleBuffer::Packed(data) = h.buffer(Buffer::Nodes).unwrap() else {
        panic!()
    };
    pool.owns(data);
    data.iter().flat_map(|c| c.0).collect()
}
pub fn compare(input: &mut &[u8], path: &str, disk: bool) {
    macro_rules! check {
        ($layout:expr,$handle:ident,$geometry:ident,$blocks:ident) => {{
            let layout = $layout;
            let size = u32::from_ne_bytes(take(input)) as usize;
            let (image, rest) = input.split_at(size);
            *input = rest;
            if disk {
                std::fs::write(path, image).unwrap();
            }
            let buffers = 1 + usize::from(layout == Layout::Cw);
            for fail in 0..=buffers {
                let pool = Arc::new(Pool::new(if fail == 0 { 0 } else { buffers + fail }));
                let mut h =
                    $handle::new_with_allocator(layout as i32, &BvhContext::serial(), pool.clone())
                        .unwrap();
                for step in 0..if fail == 0 { 3 } else { 2 } {
                    let mismatch = fail == 0 && step == 1;
                    let geometry = mismatch.then_some($geometry {
                        prim_count: 63,
                        ..Default::default()
                    });
                    let r = if disk {
                        h.load(path, geometry)
                    } else {
                        h.load_bytes(path, image, geometry)
                    };
                    pool.trace(input);
                    status(input, r);
                    status(input, h.info().map(|_| ()));
                    if fail == 0 || step == 0 {
                        let data = $blocks(&pool, &h);
                        assert!(
                            !data.is_empty() && image.ends_with(&data),
                            "{layout:?} step {step}"
                        );
                    }
                }
                if fail == 0 {
                    // An incomplete native cache must not consume the next
                    // allocation or invalidate a successfully loaded tree.
                    let before = $blocks(&pool, &h);
                    let saved = h.save_bytes().unwrap();
                    let offset = match layout {
                        Layout::Cpu4 | Layout::Cpu8 | Layout::Cpu4Double => {
                            size - before.len() - 12
                        }
                        Layout::Cw => 8 + 208,
                        _ => 8 + 200,
                    };
                    assert_eq!(&saved[offset..offset + 8], &image[offset..offset + 8]);
                    assert!(saved.ends_with(&before));
                    assert_eq!(h.load_bytes(path, &image[..size - 1], None), Err(Code::Io));
                    assert_eq!(before, $blocks(&pool, &h));
                }
                drop(h);
                pool.trace(input);
                pool.check();
            }
        }};
    }
    for layout in [
        Layout::Cpu4,
        Layout::Gpu4,
        Layout::Cpu8,
        Layout::Cw,
        Layout::Amd4,
        Layout::Amd8,
    ] {
        check!(layout, SingleHandle, SingleGeometry, blocks);
    }
    check!(
        Layout::Cpu4Double,
        DoubleHandle,
        DoubleGeometry,
        double_blocks
    );
}
