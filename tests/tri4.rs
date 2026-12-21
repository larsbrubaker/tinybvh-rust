use std::{fs, process::Command};

fn take<const N: usize>(input: &mut &[u8]) -> [u8; N] {
    let (v, tail) = input.split_at(N);
    *input = tail;
    v.try_into().unwrap()
}

macro_rules! check {
    ($input:ident,$module:path,$f:ty,$i:ty) => {{
        use $module as api;
        let mut leaf = api::Tri4Leaf::default();
        let map: [u32; 10] = std::array::from_fn(|_| u32::from_ne_bytes(take(&mut $input)));
        let size = std::mem::size_of::<$f>();
        assert_eq!(std::mem::align_of_val(&leaf), 64);
        assert_eq!(
            std::mem::size_of_val(&leaf),
            (40 * size).next_multiple_of(64)
        );
        let mut hits = [0; 3];
        for i in 0..1024 {
            let slot = (3 * i) % 4;
            let [a, b, c] = std::array::from_fn(|_| {
                std::array::from_fn(|_| <$f>::from_ne_bytes(take(&mut $input)))
            });
            let id = <$i>::from_ne_bytes(take(&mut $input));
            leaf.set_data(a, b, c, id, slot);
            let data = leaf
                .lines()
                .iter()
                .flat_map(|l| &l.0)
                .copied()
                .collect::<Vec<_>>();
            assert_eq!(&data[..40 * size], &$input[..40 * size], "leaf {i}");
            assert!(data[40 * size..].iter().all(|&v| v == 0));
            $input = &$input[40 * size..];
            for j in 0..16 {
                let [o, d] = std::array::from_fn(|_| {
                    std::array::from_fn(|_| <$f>::from_ne_bytes(take(&mut $input)))
                });
                let tmax = <$f>::from_ne_bytes(take(&mut $input));
                let ray = api::Ray::new(o, d, 0.5);
                for (k, n) in [0, 3, 8].into_iter().enumerate() {
                    if n > 0 && id > 3 {
                        continue;
                    }
                    let hit = leaf.intersect(slot, &ray, tmax, (n > 0).then_some((&map[..], n)));
                    assert_eq!(
                        hit.is_some(),
                        take::<1>(&mut $input)[0] != 0,
                        "leaf {i} ray {j} resolution {n}"
                    );
                    if let Some(h) = hit {
                        hits[k] += 1;
                        assert_eq!(h.prim, id);
                        for x in [h.t, h.u, h.v] {
                            assert_eq!(
                                x.to_ne_bytes(),
                                take(&mut $input),
                                "leaf {i} ray {j} resolution {n}"
                            );
                        }
                    }
                }
            }
        }
        assert!(hits[0] > hits[1] && hits[1] > 0 && hits[2] > 0);
    }};
}

#[test]
fn scalar_leaf_slots() {
    let exe = format!("target/tri4-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/tri4.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&exe).output().unwrap();
    fs::remove_file(exe).unwrap();
    assert!(out.status.success());
    let mut input = out.stdout.as_slice();
    check!(input, tinybvh_rust::double, f64, u64);
    check!(input, tinybvh_rust, f32, u32);
    assert!(input.is_empty());
}
