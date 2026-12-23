use super::{message, read};
use std::sync::{Arc, Mutex};
use tinybvh_rust::{c_api::*, BvhContext};

#[derive(Default)]
struct Arena {
    deny: usize,
    requests: Mutex<Vec<Option<usize>>>,
}
impl HandleAllocator for Arena {
    fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
        let mut requests = self.requests.lock().unwrap();
        let i = requests.len();
        if i >= 2 {
            let n = if i < 5 { 2 } else { 5 };
            assert_eq!(part.count(), n * [2, 1, 1][(i - 2) % 3]);
            if i >= 5 {
                assert!(requests[2..5].iter().all(Option::is_none));
            }
        }
        if i == self.deny {
            requests.push(None);
            return None;
        }
        let data = Vec::with_capacity(part.count());
        requests.push(Some(data.as_ptr() as usize));
        Some(data)
    }
    fn release<T>(&self, _: HandlePart, data: Vec<T>) {
        assert!(data.is_empty());
        let mut requests = self.requests.lock().unwrap();
        *requests
            .iter_mut()
            .find(|r| **r == Some(data.as_ptr() as usize))
            .unwrap() = None;
    }
}
macro_rules! cases {
    ($input:ident,$handle:ident,$layout:ident,$buf:ident,$ray:ty,$f:ty) => {
        for (mode, deny) in (0..2).flat_map(|m| (2..=8).map(move |d| (m, d))) {
            let arena = Arc::new(Arena {
                deny,
                ..Default::default()
            });
            let meshes = [2, 1, 5]
                .into_iter()
                .enumerate()
                .map(|(step, n)| {
                    (0..n)
                        .map(|i| {
                            let x = (i * 2) as $f;
                            let z = step as $f;
                            [[x, 0., z], [x + 1., 0., z], [x, 1., z]]
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let mut h = $handle::new_with_allocator(
                Layout::$layout as i32,
                &BvhContext::serial(),
                arena.clone(),
            )
            .unwrap();
            h.set_settings(Settings {
                flags: 0,
                ..Settings::default()
            })
            .unwrap();
            for (step, mesh) in meshes.iter().enumerate() {
                let q = if step % 2 == mode {
                    Quality::Quick
                } else {
                    Quality::Default
                };
                let result = h.build(mesh, q);
                let requests = arena.requests.lock().unwrap().clone();
                assert_eq!(requests.len(), read::<1>($input)[0] as usize);
                assert_eq!(h.layout_id(), read::<1>($input)[0] as i32);
                if let Err(e) = result {
                    assert_eq!(e, Code::OutOfMemory);
                    assert_eq!(e as i32, i32::from_ne_bytes(read($input)));
                    message($input, &last_error());
                    assert_eq!(
                        h.info().unwrap_err() as i32,
                        i32::from_ne_bytes(read($input))
                    );
                    message($input, &last_error());
                    break;
                }
                let $buf::Nodes(nodes) = h.buffer(Buffer::Nodes).unwrap() else {
                    panic!()
                };
                let $buf::PrimIndices(ids) = h.buffer(Buffer::PrimIndices).unwrap() else {
                    panic!()
                };
                assert_eq!(Some(nodes.as_ptr() as usize), requests[requests.len() - 3]);
                assert_eq!(Some(ids.as_ptr() as usize), requests[requests.len() - 2]);
                let mut ray =
                    <$ray>::new([2. * mesh.len() as $f - 1.75, 0.25, 7.], [0., 0., -1.], 10.);
                h.intersect(&mut ray).unwrap();
                assert_eq!(ray.hit.t, 7. - step as $f);
                assert_eq!(ray.hit.prim as usize, mesh.len() - 1);
                assert_eq!(ray.hit.prim as u8, read::<1>($input)[0]);
            }
            drop(h);
            assert!(arena.requests.lock().unwrap().iter().all(Option::is_none));
        }
    };
}
pub(super) fn check(input: &mut &[u8]) {
    cases!(
        input,
        SingleHandle,
        Bvh,
        SingleBuffer,
        tinybvh_rust::Ray,
        f32
    );
    cases!(
        input,
        DoubleHandle,
        Double,
        DoubleBuffer,
        tinybvh_rust::double::Ray,
        f64
    );
}
