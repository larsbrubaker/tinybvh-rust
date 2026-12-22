// Rust file readers drop the file allocation. Exercise every subsequent
// borrow after both the bytes and the original tree have gone away.
macro_rules! owned {
    ($name:ident,$types:path) => {
        #[test]
        fn $name() {
            use $types as b;
            let changed = [[[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]]];
            for indexed in [false, true] {
                let mut slot = b::BvhSlot::default();
                {
                    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
                    let source = if indexed {
                        b::Bvh::build_indexed(mesh.as_flattened(), &[[0, 2, 1]])
                    } else {
                        b::Bvh::build(&mesh)
                    };
                    let mut data = Vec::new();
                    source.save(&mut data, true).unwrap();
                    slot.reload_owned(&data).unwrap();
                    data.fill(0);
                }
                assert!(slot.has_embedded_geometry());
                assert_eq!(slot.is_indexed(), indexed);
                let editable = b::VerboseBvh::from_bvh(slot.tree().unwrap());
                slot.free_geometry();
                assert!(slot.tree().is_none());
                let mut tree = editable.to_bvh();
                let fresh = b::Bvh::from_verbose(&editable).unwrap();
                drop(editable);
                assert!(!fresh.is_indexed());
                assert_eq!(tree.is_indexed(), indexed);
                let query = |bvh: &b::Bvh<'_>| {
                    let mut r = b::Ray::new([0.125, 0.25, 2.], [0., 0., -1.], 4.);
                    bvh.intersect(&mut r);
                    (r.hit.t, r.hit.u, r.hit.v)
                };
                assert_eq!(query(&fresh), (2., 0.125, 0.25));
                assert_eq!(
                    query(&tree),
                    if indexed {
                        (2., 0.25, 0.125)
                    } else {
                        (2., 0.125, 0.25)
                    }
                );
                tree.refit(&changed);
                assert_eq!(query(&tree), (1., 0.125, 0.25));
                assert_eq!(query(&fresh), (2., 0.125, 0.25));
            }
        }
    };
}
owned!(owned_f32, tinybvh_rust);
owned!(owned_f64, tinybvh_rust::double);

#[test]
fn failed_cache_reads_preserve_queries() {
    use tinybvh_rust::{
        c_api::{Code, DoubleHandle, Quality},
        double::Ray,
    };
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    for layout in [101, 102] {
        let mut source = DoubleHandle::new(layout).unwrap();
        source.build(&mesh, Quality::Default).unwrap();
        let image = source.save_bytes().unwrap();
        let mut tree = DoubleHandle::new(layout).unwrap();
        tree.build(&mesh, Quality::Default).unwrap();
        let before = tree.info().unwrap();
        for len in [0, 3, 4, 11, 12, 19, 42, 99, image.len() - 1] {
            assert_eq!(
                tree.load_bytes("truncated", &image[..len], None),
                Err(Code::Io)
            );
            assert_eq!(tree.info().unwrap(), before);
        }
        let ray = Ray::new([0.1, 0.2, 2.], [0., 0., -1.], 4.);
        assert!(tree.is_occluded(&ray).unwrap());
    }
}
