use std::mem::{align_of, offset_of, size_of};
use std::process::Command;

fn take<const N: usize>(data: &mut &[u8]) -> [u8; N] {
    let (value, rest) = data.split_first_chunk().unwrap();
    *data = rest;
    *value
}

#[test]
fn extend_matches_cpp() {
    let exe = format!("target/fragment-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-Icpp-reference",
                "tests/fragment.cpp",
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
        ($fragment:path, $f:ty, $idx:ty) => {{
            type Fragment = $fragment;
            type F = $f;
            type I = $idx;
            for actual in [
                size_of::<Fragment>(),
                align_of::<Fragment>(),
                offset_of!(Fragment, min),
                offset_of!(Fragment, id),
                offset_of!(Fragment, max),
                offset_of!(Fragment, clipped),
            ] {
                assert_eq!(actual, u32::from_ne_bytes(take(data)) as usize);
            }
            let tiny = F::from_bits(1);
            let values = [
                F::NEG_INFINITY,
                -1.,
                -tiny,
                -0.,
                0.,
                tiny,
                1.,
                F::INFINITY,
                F::NAN,
            ];
            for (i, &x) in values.iter().enumerate() {
                for (j, &y) in values.iter().enumerate() {
                    for (k, &z) in values.iter().enumerate() {
                        let mut f = Fragment {
                            min: [x, y, z],
                            max: [y, z, x],
                            id: !((81 * i + 9 * j + k) as I),
                            clipped: i as u32 * 0x11111111,
                        };
                        for p in [[z, x, y], [-0., 0., -0.]] {
                            f.extend(p);
                            let lo: [F; 3] = std::array::from_fn(|_| F::from_ne_bytes(take(data)));
                            let id = I::from_ne_bytes(take(data));
                            let hi: [F; 3] = std::array::from_fn(|_| F::from_ne_bytes(take(data)));
                            let clipped = u32::from_ne_bytes(take(data));
                            assert_eq!(
                                f.min.map(F::to_bits),
                                lo.map(F::to_bits),
                                "min {i} {j} {k} {p:?}"
                            );
                            assert_eq!(
                                f.max.map(F::to_bits),
                                hi.map(F::to_bits),
                                "max {i} {j} {k} {p:?}"
                            );
                            assert_eq!((f.id, f.clipped), (id, clipped));
                        }
                    }
                }
            }
        }};
    }
    compare!(tinybvh_rust::Fragment, f32, u32);
    compare!(tinybvh_rust::double::Fragment, f64, u64);
    assert!(data.is_empty());
}
