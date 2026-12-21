// The shared-vertex grid from cpp-reference/tests/tiny_bvh_double_test.cpp.
use tinybvh_rust::double::{Bvh, Ray, FAR};
#[test]
fn indexed_grid() {
    let vertices: Vec<_> = (0..144)
        .map(|i| {
            let (x, y) = (i % 12, i / 12);
            [x as f64, y as f64, 0.05 * ((x * 7 + y * 13) % 5) as f64]
        })
        .collect();
    let mut faces = Vec::new();
    for y in 0..11 {
        for x in 0..11 {
            let a = y * 12 + x;
            faces.extend([[a, a + 1, a + 12], [a + 1, a + 13, a + 12]]);
        }
    }
    let expanded: Vec<_> = faces
        .iter()
        .map(|f| f.map(|i| vertices[i as usize]))
        .collect();
    let indexed = Bvh::build_indexed(&vertices, &faces);
    let plain = Bvh::build(&expanded);
    assert!(indexed.is_indexed() && !plain.is_indexed());
    for y in 0..40 {
        for x in 0..40 {
            let mut a = Ray::new(
                [-1. + x as f64 / 39. * 13., -1. + y as f64 / 39. * 13., -5.],
                [0., 0., 1.],
                FAR,
            );
            let mut b = a;
            assert_eq!(indexed.is_occluded(&a), plain.is_occluded(&b));
            assert_eq!(indexed.intersect(&mut a), plain.intersect(&mut b));
            assert_eq!(a.hit, b.hit);
        }
    }
}
