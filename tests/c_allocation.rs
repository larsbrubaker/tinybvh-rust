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
