use super::take;
use tinybvh_rust::{double, math};

macro_rules! check {
    ($data:expr,$label:expr,$case:expr,$actual:expr) => {{
        let actual = $actual;
        for (lane, x) in actual.into_iter().enumerate() {
            assert_eq!(
                x.to_ne_bytes(),
                take($data),
                "{} {} case {} width {} lane {lane}",
                $label,
                std::any::type_name_of_val(&x),
                $case,
                actual.len()
            );
        }
    }};
}

macro_rules! operators {
    ($data:expr,$case:expr,$m:ident,$a:expr,$b:expr,$s:expr) => {{
        let (mut a, b, s) = ($a, $b, $s);
        check!($data, "-a", $case, $m::neg(a));
        check!($data, "a+b", $case, $m::add(a, b));
        check!($data, "a-b", $case, $m::sub(a, b));
        check!($data, "a*b", $case, $m::mul(a, b));
        check!($data, "a*s", $case, $m::scale(a, s));
        check!($data, "s*a", $case, $m::scale_left(s, a));
        check!($data, "s/a", $case, $m::div_from(s, a));
        $m::add_assign(&mut a, b);
        check!($data, "a+=b", $case, a);
    }};
}

pub(super) fn compare(data: &mut &[u8]) {
    macro_rules! arithmetic {
        ($f:ty, $module:path $(, $extra:ident)?) => {{
            use $module as m;
            let fused = take::<1>(data) == [1];
            let read = |data: &mut &[u8]| <$f>::from_ne_bytes(take(data));
            for i in 0..4096 {
                let a: [$f; 4] = std::array::from_fn(|_| read(data));
                let b: [$f; 4] = std::array::from_fn(|_| read(data));
                let s = read(data);
                let mad = if fused {
                    m::fma::<true>(a[0], b[0], s)
                } else {
                    m::fma::<false>(a[0], b[0], s)
                };
                check!(data, "fma", i, [mad]);
                let mut u = [a[0], a[1], a[2]];
                let v = [b[0], b[1], b[2]];
                operators!(data, i, m, u, v, s);
                check!(data, "b/a", i, m::div(v, u));
                m::scale_assign(&mut u, s);
                check!(data, "a*=s", i, u);
                $( $extra(data, i, a, b, s); )?
            }
        }};
    }
    arithmetic!(f64, double::math);
    arithmetic!(f32, tinybvh_rust::math, single);
}

fn single(data: &mut &[u8], i: usize, mut a: [f32; 4], b: [f32; 4], s: f32) {
    operators!(data, i, math, [a[0], a[1]], [b[0], b[1]], s);
    operators!(data, i, math, a, b, s);
    a[3] = f32::from_ne_bytes(take(data));
    let sum = math::add_xyz(a, [b[0], b[1], b[2]]);
    assert_eq!(sum[3].to_bits(), a[3].to_bits());
    check!(data, "xyzw+xyz", i, sum);
}
