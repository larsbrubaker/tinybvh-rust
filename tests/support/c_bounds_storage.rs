use super::*;

#[test]
fn bounds_storage_refusal_precedes_instance_updates_and_invalidates_builder() {
    use HandlePart::{Fragments, Indices, Nodes};
    let ctx = BvhContext::serial();
    for part in [Nodes(34), Indices(17), Fragments(17)] {
        macro_rules! check {
            ($handle:ty, $record:ty, $layout:expr) => {{
                let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
                let mut leaf = <$handle>::new($layout as i32).unwrap();
                leaf.build(&mesh, Quality::Quick).unwrap();
                for grow in [false, true] {
                    let pool = short(part);
                    let mut top =
                        <$handle>::new_with_allocator($layout as i32, &ctx, pool.clone()).unwrap();
                    if grow {
                        top.build_tlas(&mut [<$record>::new(0)], &[&leaf]).unwrap();
                    }
                    let mut records = [<$record>::new(0); 17];
                    records[0].transform[11] = 13.;
                    let before = records.map(|r| r.to_ne_bytes());
                    assert_eq!(
                        top.build_tlas(&mut records, &[&leaf]),
                        Err(Code::OutOfMemory)
                    );
                    assert_eq!(records.map(|r| r.to_ne_bytes()), before);
                    assert_eq!(
                        top.build_tlas(&mut records, &[&leaf]),
                        Err(Code::InvalidHandle)
                    );
                    drop(top);
                    assert!(pool.released.lock().unwrap().contains(&part));
                }
            }};
        }
        check!(DoubleHandle, DoubleInstance, Layout::Double);
        check!(SingleHandle, SingleInstance, Layout::Bvh);
        let mut h =
            SingleHandle::new_with_allocator(Layout::Bvh as i32, &ctx, short(part)).unwrap();
        assert_eq!(
            h.build_aabbs(&[[[0.; 3], [1.; 3]]; 17]),
            Err(Code::OutOfMemory)
        );
    }
}

#[test]
fn smaller_custom_rebuild_reuses_all_pools_and_growth_fails_before_callback() {
    #[derive(Debug)]
    struct Source(usize);
    impl tinybvh_rust::CustomGeometry for Source {
        fn primitive_count(&self) -> usize {
            self.0
        }
        fn bounds(&self, i: u32) -> ([f32; 3], [f32; 3]) {
            assert_eq!(self.0, 5, "callback after refused allocation");
            ([i as f32; 3], [(i + 1) as f32; 3])
        }
        fn intersect(&self, _: &tinybvh_rust::Ray, _: u32) -> Option<tinybvh_rust::Hit> {
            unreachable!()
        }
    }
    let ctx = BvhContext::serial();
    let pool = short(HandlePart::Fragments(19));
    let mut h = SingleHandle::new_with_allocator(Layout::Bvh as i32, &ctx, pool.clone()).unwrap();
    h.build_aabbs(&[[[0.; 3], [1.; 3]]; 17]).unwrap();
    h.build_custom(&Source(5)).unwrap();
    assert!(pool.released.lock().unwrap().is_empty());
    assert_eq!(h.build_custom(&Source(19)), Err(Code::OutOfMemory));
    use HandlePart::{Fragments, Indices, Nodes};
    assert_eq!(
        &pool.released.lock().unwrap()[..3],
        &[Nodes(34), Indices(17), Fragments(17)]
    );
}
