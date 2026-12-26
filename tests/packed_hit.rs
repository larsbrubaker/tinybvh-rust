use std::process::Command;
use tinybvh_rust::{double, Hit, PackedHit};

fn single(out: &mut Vec<u8>, h: Hit, bits: u32) {
    let packed = h.pack(bits);
    let bytes = packed.to_ne_bytes();
    let unpacked = PackedHit::from_ne_bytes(bytes).unpack(bits);
    assert_eq!(unpacked.t.to_bits(), h.t.to_bits());
    assert_eq!(unpacked.u.to_bits(), h.u.to_bits());
    assert_eq!(unpacked.v.to_bits(), h.v.to_bits());
    assert_eq!(unpacked.inst, h.inst & (u32::MAX >> (32 - bits)));
    assert_eq!(unpacked.prim, h.prim & (u32::MAX >> bits));
    out.extend(bytes);
}

fn separate(out: &mut Vec<u8>, h: double::Hit, _: u32) {
    for v in [h.t, h.u, h.v] {
        out.extend(v.to_ne_bytes());
    }
    out.extend(h.prim.to_ne_bytes());
    out.extend(h.inst.to_ne_bytes());
}

macro_rules! check {
    ($api:path,$float:ty,$index:ty,$record:ident,$bits:expr,$out:expr) => {{
        use $api as b;
        let limit = 1usize << $bits;
        let count = limit.clamp(8, 4096);
        for inst in [0, 1, (limit - 1) as $index, limit as $index, <$index>::MAX] {
            for prim in [0, 7, 0xabcdef12, <$index>::MAX] {
                let mut ray = b::Ray::new([0.; 3], [0., 0., 1.], -0.);
                ray.inst_idx = inst;
                ray.hit.u = 0.125;
                ray.hit.v = -0.5;
                ray.hit.inst = 222;
                ray.set_hit_prim(prim);
                assert_eq!(
                    (ray.inst_idx, ray.hit.inst, ray.hit.prim),
                    (inst, inst, prim)
                );
                $record($out, ray.hit, $bits);
            }
        }
        let mesh: Vec<b::Triangle> = (0..8)
            .map(|j| {
                let y = (2 * j) as $float;
                [[0., y, 0.], [1., y, 0.], [0., y + 1., 0.]]
            })
            .collect();
        let maps = [0, 0, 0, 0, 0xffff, 0xffff, 0xffff, 0xffff];
        for mapped in [false, true] {
            let mut blas = b::Bvh::build_with_threads(&mesh, 1);
            let mut four = b::CpuBvh::<4>::build(&mesh, 1);
            let mut eight = b::CpuBvh::<8>::build(&mesh, 1);
            if mapped {
                blas.set_opacity_micro_maps(&maps, 4);
                four.set_opacity_micro_maps(&maps, 4);
                eight.set_opacity_micro_maps(&maps, 4);
            }
            let instances: Vec<_> = (0..count)
                .map(|j| {
                    let m = [
                        1.,
                        0.,
                        0.,
                        (j * 2) as $float,
                        0.,
                        1.,
                        0.,
                        0.,
                        0.,
                        0.,
                        1.,
                        0.,
                        0.,
                        0.,
                        0.,
                        1.,
                    ];
                    let mut inst = match j % 3 {
                        0 => b::Instance::new(&blas, m),
                        1 => b::Instance::from_cpu4(&four, m),
                        _ => b::Instance::from_cpu8(&eight, m),
                    };
                    inst.mask = 1 << (j % 3);
                    inst
                })
                .collect();
            let tlas = b::Bvh::build_instances_with_threads(&instances, 1);
            let mut rays: [b::Ray; 64] = std::array::from_fn(|i| {
                let j = count - 1 - i % count;
                let mut ray = b::Ray::new(
                    [
                        (2 * j) as $float + 0.25,
                        (2 * (i % 8)) as $float + 0.125,
                        2.,
                    ],
                    [0., -0., -1.],
                    if i % 11 == 1 { 1. } else { 16. },
                );
                ray.mask = if i % 7 == 3 { 0 } else { 7 };
                if mapped {
                    ray.hit.u = -0.;
                    ray.hit.v = -0.25;
                    ray.set_hit_prim(37);
                }
                ray
            });
            for (i, mut ray) in rays.iter().copied().enumerate() {
                $out.extend(i32::from(tlas.is_occluded(&ray)).to_ne_bytes());
                $out.extend(tlas.intersect(&mut ray).to_ne_bytes());
                let hit = i % 11 != 1 && i % 7 != 3 && (!mapped || i % 8 >= 4);
                assert_eq!(ray.hit.t == 2., hit, "mapped={mapped}, ray={i}");
                if hit {
                    assert_eq!(ray.hit.inst as usize, count - 1 - i % count);
                    assert_eq!(ray.hit.prim as usize, i % 8);
                } else if mapped {
                    assert_eq!(ray.hit.prim, 37);
                    assert_eq!(ray.hit.u.to_bits(), (-0.0 as $float).to_bits());
                    assert_eq!(ray.hit.v, -0.25);
                }
                $record($out, ray.hit, $bits);
            }
            let mut shadow = [false; 64];
            $out.extend(tlas.is_occluded_bundle(&rays, &mut shadow).to_ne_bytes());
            for x in shadow {
                $out.extend(i32::from(x).to_ne_bytes());
            }
            $out.extend(tlas.intersect_bundle(&mut rays).to_ne_bytes());
            for ray in rays {
                $record($out, ray.hit, $bits);
            }
        }
        #[derive(Debug)]
        struct Overlap;
        impl b::CustomGeometry for Overlap {
            fn primitive_count(&self) -> usize {
                2
            }
            fn bounds(&self, _: $index) -> (b::Vec3, b::Vec3) {
                ([0.; 3], [1., 1., 0.])
            }
            fn intersect(&self, ray: &b::Ray, id: $index) -> Option<b::Hit> {
                ((ray.hit.t > 2. || (ray.hit.t == 2. && ray.origin[0] == 0.5))
                    && (id != 0 || ray.origin[0] <= 0.5))
                    .then_some(b::Hit {
                        t: 2.,
                        u: ray.origin[0],
                        v: -0.,
                        prim: if id == 0 { <$index>::MAX } else { 0xabcdef12 },
                        inst: 999, // SetHitPrim always takes the incoming instance.
                    })
            }
        }
        let custom = b::Bvh::build_custom(&Overlap);
        for inst in [0, (limit - 1) as $index, limit as $index, <$index>::MAX] {
            for x in [0.25, 0.75] {
                let mut ray = b::Ray::new([x, 0.25, 2.], [0., 0., -1.], b::FAR);
                ray.inst_idx = inst;
                ray.hit.inst = 222;
                $out.extend(custom.intersect(&mut ray).to_ne_bytes());
                assert_eq!((ray.inst_idx, ray.hit.inst), (inst, inst));
                $record($out, ray.hit, $bits);
            }
        }
        let copies: [_; 4] = std::array::from_fn(|i| {
            let mut copy = b::Instance::new(
                &custom,
                [
                    1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
                ],
            );
            copy.mask = 1 << i;
            copy
        });
        let tied = b::Bvh::build_instances_with_threads(&copies, 1);
        for i in 0..64 {
            let x = if i & 1 == 1 { 0.75 } else { 0.25 };
            let mut ray = b::Ray::new(
                [x, 0.25, 2.],
                [0., 0., -1.],
                if i % 11 == 0 { 2. } else { 4. },
            );
            ray.mask = i >> 1;
            let visible = ray.mask & 15 != 0 && i % 11 != 0;
            assert_eq!(tied.is_occluded(&ray), visible);
            $out.extend(i32::from(visible).to_ne_bytes());
            $out.extend(tied.intersect(&mut ray).to_ne_bytes());
            if visible {
                assert_eq!(ray.hit.inst as u32, ray.mask.trailing_zeros());
                assert_eq!(
                    ray.hit.prim,
                    if x == 0.25 { <$index>::MAX } else { 0xabcdef12 }
                );
            }
            $record($out, ray.hit, $bits);
        }

        for mask in 0..16 {
            let mut ray = b::Ray::new([0.5, 0.25, 2.], [0., 0., -1.], 2.);
            ray.mask = mask;
            ray.hit.u = -0.25;
            ray.hit.v = 0.;
            ray.set_hit_prim(37);
            $out.extend(tied.intersect(&mut ray).to_ne_bytes());
            assert_eq!(ray.hit.t, 2.);
            if mask == 0 {
                assert_eq!(ray.hit.u, -0.25);
                assert_eq!(ray.hit.prim, 37);
                assert!(!ray.hit.v.is_sign_negative());
            } else {
                assert_eq!(ray.hit.u, 0.5);
                assert_eq!(ray.hit.v, 0.);
                assert!(ray.hit.v.is_sign_negative());
                assert_ne!(mask & (1 << ray.hit.inst), 0);
            }
            $record($out, ray.hit, $bits);
        }

        let raw = std::fs::read("cpp-reference/testdata/bunny.bin").unwrap();
        let bunny: Vec<b::Triangle> = raw[4..]
            .as_chunks::<48>()
            .0
            .iter()
            .take(1024)
            .map(|tri| {
                std::array::from_fn(|j| {
                    std::array::from_fn(|k| {
                        f32::from_le_bytes(tri.as_chunks::<4>().0[j * 4 + k]) as $float
                    })
                })
            })
            .collect();
        let real = b::Bvh::build_with_threads(&bunny, 1);
        let mut seed = 47u32;
        let mut hits = 0;
        for _ in 0..128 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let [a, b, c] = bunny[(seed >> 22) as usize];
            let origin =
                std::array::from_fn(|k| (a[k] + b[k] + c[k] * 2.) * 0.25 + [0., 0., 2.][k]);
            for inst in [0, seed as $index] {
                let mut ray = b::Ray::new(origin, [0., 0., -1.], b::FAR);
                ray.inst_idx = inst;
                $out.extend(i32::from(real.is_occluded(&ray)).to_ne_bytes());
                $out.extend(real.intersect(&mut ray).to_ne_bytes());
                assert_eq!(ray.inst_idx, inst);
                if ray.hit.t < b::FAR {
                    hits += 1;
                    assert_eq!(ray.hit.inst, inst);
                }
                $record($out, ray.hit, $bits);
            }
        }
        assert!(hits > 0);
    }};
}

fn compare_traversal(bits: u32) {
    let cpp = oracle("packed_hit", bits);
    let mut bytes = Vec::new();
    let out = &mut bytes;
    check!(tinybvh_rust, f32, u32, single, bits, out);
    check!(tinybvh_rust::double, f64, u64, separate, bits, out);
    assert_eq!(cpp.stdout.len(), bytes.len());
    if let Some(i) = bytes.iter().zip(&cpp.stdout).position(|(a, b)| a != b) {
        panic!(
            "INST_IDX_BITS={bits} byte {i}: Rust {} C++ {}",
            bytes[i], cpp.stdout[i]
        );
    }
}

// Each configuration compiles a separate unmodified TinyBVH implementation.
// cargo test --release --test packed_hit traversal -- --include-ignored --test-threads=4
mod traversal {
    macro_rules! widths {
        ($attr:tt; $($name:ident = $bits:literal),+ $(,)?) => {
            $(
                widths!(@case $attr $name = $bits);
            )+
        };
        (@case [$($attr:meta)?] $name:ident = $bits:literal) => {
            #[test]
            $(#[$attr])?
            fn $name() { super::compare_traversal($bits); }
        };
    }
    widths!([]; bits04 = 4, bits08 = 8, bits10 = 10, bits12 = 12);

    widths!([ignore = "full packed traversal matrix"];
        bits01 = 1, bits02 = 2, bits03 = 3, bits05 = 5, bits06 = 6, bits07 = 7,
        bits09 = 9, bits11 = 11, bits13 = 13, bits14 = 14, bits15 = 15, bits16 = 16,
        bits17 = 17, bits18 = 18, bits19 = 19, bits20 = 20, bits21 = 21, bits22 = 22,
        bits23 = 23, bits24 = 24, bits25 = 25, bits26 = 26, bits27 = 27, bits28 = 28,
        bits29 = 29, bits30 = 30, bits31 = 31,
    );
}

#[test]
fn packed_fields_preserve_all_bits() {
    assert_eq!(size_of::<PackedHit>(), 16);
    assert_eq!(align_of::<PackedHit>(), 16);
    for bits in 1..32 {
        for word in [0, 1, 0x9876_abcd, u32::MAX, 1 << (32 - bits)] {
            let hit = PackedHit {
                t: f32::from_bits(0x7fc01234),
                u: -0.,
                v: f32::from_bits(1),
                prim: word,
            };
            let bytes = hit.to_ne_bytes();
            assert_eq!(bytes[12..], word.to_ne_bytes());
            assert_eq!(
                PackedHit::from_ne_bytes(bytes)
                    .unpack(bits)
                    .pack(bits)
                    .to_ne_bytes(),
                bytes
            );
        }
    }
}

fn oracle(name: &str, bits: u32) -> std::process::Output {
    let exe = format!("target/{name}-{}-{bits}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference"
            ])
            .arg(format!("-DINST_IDX_BITS={bits}"))
            .arg(format!("tests/{name}.cpp"))
            .args(["-o", &exe])
            .status()
            .unwrap()
            .success()
    );
    let cpp = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(cpp.status.success());

    cpp
}

#[test]
fn set_hit_prim_at_every_field_width() {
    for bits in 1..=32 {
        let mut bytes = Vec::new();
        for inst in [0, 1, 0x55555555, u32::MAX] {
            for prim in [0, 1, 0xaaaaaaaa, u32::MAX] {
                if bits == 32 {
                    bytes.extend(prim.to_ne_bytes());
                    bytes.extend(inst.to_ne_bytes());
                } else {
                    let hit = Hit {
                        t: 0.,
                        u: 0.,
                        v: 0.,
                        inst,
                        prim,
                    };
                    bytes.extend(hit.packed_prim(bits).to_ne_bytes());
                }
            }
        }
        for inst in [0, 1, 0x55555555, u64::MAX] {
            for prim in [0, 1, 0xaaaaaaaa, u64::MAX] {
                bytes.extend(prim.to_ne_bytes());
                bytes.extend(inst.to_ne_bytes());
            }
        }
        assert_eq!(
            oracle("packed_ids", bits).stdout,
            bytes,
            "INST_IDX_BITS={bits}"
        );
    }
}
