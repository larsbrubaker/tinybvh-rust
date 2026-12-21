// Exact records for cpp-reference/tests/tiny_bvh_double_test.cpp.
use std::{io::Read, process::Command};
use tinybvh_rust::double::{Bvh, CustomGeometry, Hit, Ray, Vec3};

#[derive(Debug)]
struct Spheres([Vec3; 3]);
impl CustomGeometry for Spheres {
    fn primitive_count(&self) -> usize {
        self.0.len()
    }
    fn bounds(&self, id: u64) -> (Vec3, Vec3) {
        let c = self.0[id as usize];
        (c.map(|x| x - 1.), c.map(|x| x + 1.))
    }
    fn intersect(&self, ray: &Ray, id: u64) -> Option<Hit> {
        let oc: Vec3 = std::array::from_fn(|k| ray.origin[k] - self.0[id as usize][k]);
        let dot = |v: Vec3| oc[0] * v[0] + oc[1] * v[1] + oc[2] * v[2];
        let b = dot(ray.direction);
        let d = b * b - (dot(oc) - 1.);
        if d <= 0. {
            return None;
        }
        let t = -b - d.sqrt();
        (t > 0. && t < ray.hit.t).then_some(Hit {
            t,
            prim: id,
            ..ray.hit
        })
    }
}

fn check(input: &mut &[u8], tree: &Bvh<'_>, mut ray: Ray) -> (i32, Hit) {
    fn expect<const N: usize>(input: &mut &[u8], value: [u8; N]) {
        let mut bytes = [0; N];
        input.read_exact(&mut bytes).unwrap();
        assert_eq!(value, bytes);
    }
    let limit = ray.hit.t;
    let shadow = tree.is_occluded(&ray);
    let cost = tree.intersect(&mut ray);
    let h = ray.hit;
    assert_eq!(shadow, h.t < limit);
    expect(input, [u8::from(shadow)]);
    expect(input, cost.to_ne_bytes());
    expect(input, h.t.to_ne_bytes());
    if shadow {
        expect(input, h.prim.to_ne_bytes());
        if !tree.has_custom_geometry() {
            expect(input, h.u.to_ne_bytes());
            expect(input, h.v.to_ne_bytes());
        }
    }
    (cost, h)
}

#[test]
fn custom_shadows_and_indexed_grid() {
    let name = format!("target/double-test-{}", std::process::id());
    let result = format!("{name}.bin");
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/upstream_double.cpp",
                "-o",
                &name
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(Command::new(&name).arg(&result).status().unwrap().success());
    let data = std::fs::read(&result).unwrap();
    std::fs::remove_file(name).unwrap();
    std::fs::remove_file(result).unwrap();
    let mut input = data.as_slice();
    let spheres = Spheres([[0., 0., 5.], [8., 0., 0.], [0., -7., 0.]]);
    let tree = Bvh::build_custom(&spheres);
    for (id, c) in spheres.0.iter().enumerate() {
        let len = c.iter().map(|x| x * x).sum::<f64>().sqrt();
        for max in [1e30, 3., len - 1.] {
            let r = Ray::new([0.; 3], c.map(|x| x * (1. / len)), max);
            let (_, h) = check(&mut input, &tree, r);
            if max > len {
                assert_eq!(h.prim, id as u64);
            }
        }
    }
    let v = 1. / 2f64.sqrt();
    check(&mut input, &tree, Ray::new([0.; 3], [0., v, v], 1e30));
    indexed_grid(&mut input);
    assert!(input.is_empty());
}

fn indexed_grid(input: &mut &[u8]) {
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
            let a = Ray::new(
                [-1. + x as f64 / 39. * 13., -1. + y as f64 / 39. * 13., -5.],
                [0., 0., 1.],
                1e30,
            );
            let mut b = a;
            assert_eq!(indexed.is_occluded(&a), plain.is_occluded(&b));
            let (cost, hit) = check(input, &indexed, a);
            assert_eq!(cost, plain.intersect(&mut b));
            assert_eq!(hit, b.hit);
        }
    }
}
