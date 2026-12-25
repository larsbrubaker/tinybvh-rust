use super::take;
use tinybvh_rust::{double, math};

pub(super) fn check(data: &mut &[u8]) {
    macro_rules! vectors {
        ($float:ty,$module:path,$far:path,$wide:ident) => {{
            type F = $float;
            use $module as m;
            let read = |bytes: &mut &[u8]| F::from_ne_bytes(take(bytes));
            let vector = |bytes: &mut &[u8]| std::array::from_fn::<_, 3, _>(|_| read(bytes));

            let check = |bytes: &mut &[u8], label: &str, i: usize, x: F| {
                let expected = read(bytes);
                assert_eq!(
                    x.to_bits(),
                    expected.to_bits(),
                    "{label} {} case {i}: {x:?} vs {expected:?}",
                    stringify!($float)
                );
            };
            let coords = |bytes: &mut &[u8], label: &str, i: usize, v: [F; 3]| {
                for x in v {
                    check(bytes, label, i, x);
                }
            };
            for i in 0..12usize.pow(3) {
                let a = vector(data);
                let [x, y, z] = a;
                let b = [y, z, x];
                assert_eq!(
                    m::max_dim(a),
                    u32::from_ne_bytes(take(data)) as usize,
                    "{a:?}"
                );
                check(data, "min", i, m::min(x, y));
                check(data, "max", i, m::max(x, y));
                check(data, "clamp", i, m::clamp(x, y, z));
                coords(data, "min3", i, m::min_components(a, b));
                coords(data, "max3", i, m::max_components(a, b));
                assert_eq!([x.is_finite() as u8, x.is_nan() as u8], take(data));
            }
            let far = $far;
            for (case, x) in [
                F::NEG_INFINITY,
                (-far).next_down(),
                -far,
                (-far).next_up(),
                -0.,
                0.,
                2.,
            ]
            .into_iter()
            .enumerate()
            {
                check(data, "empty half area", case, m::half_area([x, 2., 3.]));
            }
            for i in 0..4096 {
                let a = vector(data);
                let b = vector(data);
                let matrix: [F; 16] = std::array::from_fn(|_| read(data));
                check(data, "dot3", i, m::dot(a, b));
                coords(data, "cross", i, m::cross(a, b));
                check(data, "length", i, m::length(a));
                coords(data, "normalize", i, m::normalize(a));
                check(data, "half area", i, m::half_area(a));
                assert_eq!(m::max_dim(a), u32::from_ne_bytes(take(data)) as usize);
                check(data, "square", i, a[0] * a[0]);
                check(data, "round", i, a[0].round());
                let point = m::transform_point(a, &matrix);
                let direction = m::transform_vector(a, &matrix);
                coords(data, "transform point", i, point);
                coords(data, "transform vector", i, direction);
                $wide!(a, b, matrix, point, direction, check, coords, i);
            }
        }};
    }
    macro_rules! pointer {
        ($a:ident,$b:ident,$matrix:ident,$point:ident,$direction:ident,$check:ident,$coords:ident,$i:ident) => {{
            $coords(data, "pointer point", $i, $point);
            $coords(data, "pointer vector", $i, $direction);
        }};
    }
    macro_rules! other_widths {
        ($a:ident,$b:ident,$matrix:ident,$point:ident,$direction:ident,$check:ident,$coords:ident,$i:ident) => {{
            $check(data, "dot2", $i, math::dot([$a[0], $a[1]], [$b[0], $b[1]]));
            let a = [$a[0], $a[1], $a[2], $matrix[3]];
            let b = [$b[0], $b[1], $b[2], $matrix[7]];
            $check(data, "dot4", $i, math::dot(a, b));
            for x in math::min_components(a, b) {
                $check(data, "min4", $i, x);
            }
            for x in math::max_components(a, b) {
                $check(data, "max4", $i, x);
            }
        }};
    }
    vectors!(f64, double::math, double::FAR, pointer);
    vectors!(f32, tinybvh_rust::math, tinybvh_rust::FAR, other_widths);
    macro_rules! integers {
        ($t:ty,$last:expr,$clamp:literal) => {{
            let values = [<$t>::MIN, 0, 1, $last, <$t>::MAX];
            for a in values {
                for b in values {
                    assert_eq!(math::min(a, b).to_ne_bytes(), take(data));
                    assert_eq!(math::max(a, b).to_ne_bytes(), take(data));
                    if $clamp {
                        for x in values {
                            assert_eq!(math::clamp(x, a, b).to_ne_bytes(), take(data));
                        }
                    }
                }
            }
        }};
    }
    integers!(i32, -1, true);
    integers!(u32, u32::MAX, false);
    integers!(u64, u64::MAX, false);
}
