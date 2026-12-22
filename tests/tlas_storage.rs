use tinybvh_rust::{
    c_api::{last_error, Code, Layout, SingleHandle, SingleInstance},
    CpuKernel, Ray,
};

// C permits building against boxes before registering traversal callbacks.
// The C header forbids tracing them. Reject that query safely in Rust.
#[test]
fn unbound_blas_requires_callbacks_only_when_traversed() {
    let mut blas = SingleHandle::new(Layout::Bvh as i32).unwrap();
    blas.build_aabbs(&[[[0.; 3], [1.; 3]]]).unwrap();
    let mut top = SingleHandle::new(Layout::Bvh as i32).unwrap();
    let mut items = [SingleInstance::new(0)];
    top.build_tlas(&mut items, &[&blas]).unwrap();
    for kernel in [CpuKernel::Scalar, CpuKernel::Avx2] {
        top.set_kernel(kernel);
        let mut ray = Ray::new([0.5, 0.5, 2.], [0., 0., -1.], 4.);
        let invalid = Code::InvalidArgument;
        assert_eq!(top.intersect(&mut ray), Err(invalid));
        assert_eq!(
            last_error(),
            "traversal: bounds require custom geometry callbacks"
        );
        assert_eq!(top.is_occluded(&ray), Err(invalid));
        assert_eq!(top.intersect_bundle(&mut [ray; 64]), Err(invalid));
        assert_eq!(
            top.is_occluded_bundle(&[ray; 64], &mut [false; 64]),
            Err(invalid)
        );
        ray.mask = 0;
        assert!(!top.is_occluded(&ray).unwrap());
    }
}

#[test]
fn short_placement_buffer_preserves_the_previous_scene() {
    use tinybvh_rust::c_api::{DoubleHandle, DoubleInstance, Quality};
    use tinybvh_rust::double::Ray;

    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    let mut part = DoubleHandle::new(Layout::Double as i32).unwrap();
    part.build(&mesh, Quality::Default).unwrap();
    let mut top = DoubleHandle::new(Layout::Double as i32).unwrap();
    top.build_tlas(&mut [DoubleInstance::new(0)], &[&part])
        .unwrap();
    let mut next = [DoubleInstance::new(0); 3];
    for (i, item) in next.iter_mut().enumerate() {
        item.transform[11] = (i + 1) as f64;
    }
    let original = next;
    let result = top.build_tlas_with_allocator(&mut next, &[&part], |n| {
        assert_eq!(n, 3);
        Some(Vec::with_capacity(n - 1))
    });
    assert_eq!(result, Err(Code::OutOfMemory));
    assert_eq!(next, original);
    let query = |scene: &DoubleHandle<'_>| {
        let mut ray = Ray::new([0.25, 0.25, 4.], [0., 0., -1.], 8.);
        scene.intersect(&mut ray).unwrap();
        ray.hit.t
    };
    assert_eq!(query(&top), 4.);
    top.build_tlas_with_allocator(&mut next, &[&part], |n| Some(Vec::with_capacity(n)))
        .unwrap();
    assert_eq!(query(&top), 1.);
}
