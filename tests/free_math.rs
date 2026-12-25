use std::process::Command;
#[path = "support/free_lanes.rs"]
mod lanes;
#[path = "support/free_operators.rs"]
mod operators;
#[path = "support/free_vectors.rs"]
mod vectors;

fn take<const N: usize>(data: &mut &[u8]) -> [u8; N] {
    let (bytes, tail) = data.split_first_chunk().unwrap();
    *data = tail;
    *bytes
}

fn triples<T: Copy, const N: usize>(values: [T; N]) -> impl Iterator<Item = [T; 3]> {
    values.into_iter().flat_map(move |x| {
        values
            .into_iter()
            .flat_map(move |y| values.into_iter().map(move |z| [x, y, z]))
    })
}

#[test]
fn vector_helpers_and_slab_endpoints_match_header() {
    let exe = format!("target/free-math-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/free_math.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let output = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(output.status.success());
    let data = &mut output.stdout.as_slice();

    macro_rules! compare {
        ($float:ty, $ray:ty, $far:path) => {{
            type F = $float;
            type Ray = $ray;
            let tiny = F::from_bits(1);
            let boxes = [
                ([-1.; 3], [1.; 3]),
                ([-1., -0., -1.], [1., 0., 1.]),
                ([-0.; 3], [0.; 3]),
            ];
            for d in triples([-1., -tiny, -0., 0., tiny, 1.]) {
                let mut ray = Ray::new([0.; 3], d, $far);
                let inv = ray.reciprocal();
                ray.normalize();
                // Both upstream vector reciprocal helpers use the same
                // saturation rule, including the sign of a zero input.
                for (name, v) in [("safercp", inv), ("rcp", inv), ("normalize", ray.direction)] {
                    for a in v {
                        assert_eq!(a.to_ne_bytes(), take(data), "{name} input {d:?} vector {v:?}");
                    }
                }
                for origin in triples([-2., -1., 0., 1., 2.]) {
                    for (lo, hi) in boxes {
                        let mut r = Ray::new(origin, d, $far);
                        let t = F::from_ne_bytes(take(data));
                        assert_eq!(
                            r.intersect_aabb(lo, hi).to_bits(), t.to_bits(),
                            "origin {origin:?} direction {d:?} box {lo:?} {hi:?}"
                        );
                        for limit in [t.next_down(), t, t.next_up()] {
                            r.hit.t = limit;
                            assert_eq!(
                                r.intersect_aabb(lo, hi).to_ne_bytes(), take(data),
                                "origin {origin:?} direction {d:?} box {lo:?} {hi:?} limit {limit:?}"
                            );
                        }
                    }
                }
            }
        }};
    }
    compare!(f32, tinybvh_rust::Ray, tinybvh_rust::FAR);
    compare!(f64, tinybvh_rust::double::Ray, tinybvh_rust::double::FAR);
    vectors::check(data);
    operators::compare(data);
    lanes::compare(data);
    assert!(data.is_empty());
}
