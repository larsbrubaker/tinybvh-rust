// Pinned tiny_bvh_tlas_state_test.cpp uses a single leaf and a callback
// deliberately outside its box to inspect the incoming ray before any hit.
use std::sync::atomic::{AtomicUsize, Ordering};

macro_rules! test_state {
    ($api:path,$index:ty) => {{
        use api::{Bvh, CustomGeometry, Hit, Instance, Ray, Vec3};
        use $api as api;
        #[derive(Debug, Default)]
        struct Probe(AtomicUsize);
        impl Probe {
            fn inspect(&self, ray: &Ray) {
                self.0.fetch_add(1, Ordering::Relaxed);
                assert_eq!(ray.hit.inst, 1);
                assert_eq!(ray.mask, 2);
                assert_eq!(ray.hit.t, 3.);
            }
        }
        impl CustomGeometry for Probe {
            fn primitive_count(&self) -> usize {
                1
            }
            fn bounds(&self, _: $index) -> (Vec3, Vec3) {
                ([-1., -1., 4.], [1., 1., 6.])
            }
            fn intersect(&self, ray: &Ray, _: $index) -> Option<Hit> {
                self.inspect(ray);
                Some(Hit { t: 2., ..ray.hit })
            }
            fn is_occluded(&self, ray: &Ray, _: $index) -> bool {
                self.inspect(ray);
                true
            }
        }
        let probe = Probe::default();
        let blas = Bvh::build_custom(&probe);
        assert!(blas.is_blas() && !blas.is_tlas() && blas.has_custom_geometry());
        let identity = std::array::from_fn(|i| if i % 5 == 0 { 1. } else { 0. });
        let mut instances = [Instance::new(&blas, identity); 2];
        instances[0].mask = 1;
        instances[1].mask = 2;
        let tlas = Bvh::build_instances(&instances);
        assert!(tlas.is_tlas() && !tlas.is_blas() && !tlas.has_custom_geometry());
        let mut ray = Ray::new([0.; 3], [0., 0., 1.], 3.);
        ray.mask = 2;
        assert!(tlas.is_occluded(&ray));
        assert_eq!(probe.0.swap(0, Ordering::Relaxed), 1);
        tlas.intersect(&mut ray);
        assert_eq!(probe.0.load(Ordering::Relaxed), 1);
        assert_eq!(ray.hit.t, 2.);
        assert_eq!(ray.hit.inst, 1);
    }};
}
#[test]
fn float_state() {
    test_state!(tinybvh_rust, u32);
}
#[test]
fn double_state() {
    test_state!(tinybvh_rust::double, u64);
}

// Unlike the C++ callback, a Rust callback can replace the whole Hit. A
// second primitive must still see the original instance and tighter limit.
#[test]
fn fresh_hit_does_not_change_next_callbacks_instance() {
    use tinybvh_rust::double::{Bvh, CustomGeometry, Hit, Instance, Ray, Vec3};
    #[derive(Debug)]
    struct Pair(AtomicUsize);
    impl CustomGeometry for Pair {
        fn primitive_count(&self) -> usize {
            2
        }
        fn bounds(&self, _: u64) -> (Vec3, Vec3) {
            ([-1., -1., 0.], [1., 1., 3.])
        }
        fn intersect(&self, ray: &Ray, id: u64) -> Option<Hit> {
            let call = self.0.fetch_add(1, Ordering::Relaxed);
            assert_eq!(ray.hit.inst, 1);
            assert_eq!(ray.hit.t, 3. - call as f64);
            Some(Hit {
                t: ray.hit.t - 1.,
                inst: 0,
                prim: id,
                ..ray.hit
            })
        }
    }
    let pair = Pair(AtomicUsize::new(0));
    let blas = Bvh::build_custom(&pair);
    let identity = std::array::from_fn(|i| if i % 5 == 0 { 1. } else { 0. });
    let mut instances = [Instance::new(&blas, identity); 2];
    instances[0].mask = 0;
    let tlas = Bvh::build_instances(&instances);
    let mut ray = Ray::new([0.; 3], [0., 0., 1.], 3.);
    tlas.intersect(&mut ray);
    assert_eq!(pair.0.load(Ordering::Relaxed), 2);
    assert_eq!((ray.hit.inst, ray.hit.t), (1, 1.));
}
