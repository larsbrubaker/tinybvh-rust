fn mesh(n: usize) -> Vec<b::Triangle> {
    if n == 69630 {
        let data = std::fs::read("cpp-reference/testdata/bunny.bin").unwrap();
        return data[4..]
            .as_chunks::<48>()
            .0
            .iter()
            .map(|tri| {
                std::array::from_fn(|j| {
                    std::array::from_fn(|k| {
                        let p = j * 16 + k * 4;
                        f32::from_ne_bytes(tri[p..p + 4].try_into().unwrap()) as Float
                    })
                })
            })
            .collect();
    }
    let mut seed = 47u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 16) as Float / 65536.
    };
    (0..n)
        .map(|_| {
            let p = [rand(), rand(), rand()];
            std::array::from_fn(|_| p.map(|x| x + rand() / 4.))
        })
        .collect()
}

fn snapshot<const M: usize>(input: &mut impl Read, cpu: &b::CpuBvh<'_, M>, n: usize, stage: &str) {
    let name = format!("{} CPU{M} n={n} {stage}", std::any::type_name::<Float>());
    let mut check = |expected: &[u8], field: &str, i: usize| {
        let mut buffer = [0; 64];
        let got = &mut buffer[..expected.len()];
        input
            .read_exact(got)
            .unwrap_or_else(|e| panic!("{name} {field} {i} {e}"));
        assert_eq!(got, expected, "{name} {field} {i} C++ vs Rust");
    };
    check(&cpu.sah_cost().to_ne_bytes(), "SAH", 0);
    check(&(cpu.lines().len() as u32).to_ne_bytes(), "blocks", 0);
    for (i, line) in cpu.lines().iter().enumerate() {
        check(&line.0, "block", i);
    }
    for i in 0..256 {
        let mut r = b::Ray::new(
            [(i % 16) as Float / 16., (i / 16) as Float / 16., 2.],
            [-0., 0., -1.],
            if i % 3 == 0 { 1. } else { 4. },
        );
        check(&[cpu.is_occluded(&r) as u8], "shadow", i);
        check(&cpu.intersect(&mut r).to_ne_bytes(), "cost", i);
        check(&r.hit.t.to_ne_bytes(), "t", i);
        if r.hit.t < 4. {
            check(&r.hit.u.to_ne_bytes(), "u", i);
            check(&r.hit.v.to_ne_bytes(), "v", i);
            check(&r.hit.prim.to_ne_bytes(), "primitive", i);
        }
    }
}
