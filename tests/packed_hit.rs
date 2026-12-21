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
        let count = 1usize << $bits;
        for inst in [0, 1, (count - 1) as $index, count as $index, <$index>::MAX] {
            for prim in [0, 7, 0xabcdef12, <$index>::MAX] {
                $record(
                    $out,
                    b::Hit {
                        t: -0.,
                        u: 0.125,
                        v: -0.5,
                        inst,
                        prim,
                    },
                    $bits,
                );
            }
        }
        let mesh: Vec<b::Triangle> = (0..8)
            .map(|j| {
                let y = (2 * j) as $float;
                [[0., y, 0.], [1., y, 0.], [0., y + 1., 0.]]
            })
            .collect();
        let blas = b::Bvh::build_with_threads(&mesh, 1);
        let four = b::CpuBvh::<4>::build(&mesh, 1);
        let eight = b::CpuBvh::<8>::build(&mesh, 1);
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
            ray
        });
        for (i, mut ray) in rays.iter().copied().enumerate() {
            $out.extend(i32::from(tlas.is_occluded(&ray)).to_ne_bytes());
            $out.extend(tlas.intersect(&mut ray).to_ne_bytes());
            if i % 11 != 1 && i % 7 != 3 {
                assert_eq!(ray.hit.inst as usize, count - 1 - i % count);
                assert_eq!(ray.hit.prim as usize, i % 8);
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
    }};
}

#[test]
fn mixed_instances_match_upstream_packed_intersections() {
    for bits in [4, 8, 10, 12] {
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
