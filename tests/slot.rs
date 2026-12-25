use std::{
    array::from_fn,
    fs,
    process::{Command, Stdio},
};
use tinybvh_rust::{BuildSettings, Bvh, CwBvh, Mbvh, Vec3, VertexSlice, WideNode};

type Node = WideNode<8>;
struct Case {
    nodes: [Node; 9],
    lo: Vec3,
    scale: Vec3,
}

fn cases() -> Vec<Case> {
    let blank = Node {
        min: [-1.; 3],
        max: [1.; 3],
        child: [0; 8],
        child_count: 0,
        reserved: [0; 3],
        tri_count: 0,
        first_tri: 0,
    };
    let mut cases = Vec::new();
    for mask in 0u32..=255 {
        let mut nodes = [blank; 9];
        // Both upstream implementations use nonzero lanes, not childCount.
        // Include holes, fully coincident centroids, and repeated node IDs.
        nodes[0].child = from_fn(|i| if mask & (1 << i) == 0 { 0 } else { 1 });
        cases.push(Case {
            nodes,
            lo: [-0.5; 3],
            scale: [255., 0., 1.],
        });
    }
    let mut seed = 0x71351883u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for i in 0..4096 {
        let mut nodes = [blank; 9];
        let mask = next() >> 24;
        nodes[0].child = from_fn(|j| {
            if mask & (1 << j) == 0 {
                0
            } else {
                j as u32 + 1
            }
        });
        for child in &mut nodes[1..] {
            // Equal and almost equal octant costs exercise AVX2's key truncation.
            if i % 4 == 0 {
                child.min = [f32::from_bits(0x3f00_0000 + (next() & 15)), -0., 0.];
                child.max = child.min;
            } else {
                child.min = from_fn(|_| (next() >> 9) as f32 / 4194304. - 1.);
                child.max = child
                    .min
                    .map(|a| a + (1. - a) * ((next() >> 16) as f32 / 65536.));
            }
        }
        cases.push(Case {
            nodes,
            lo: [-0.75, -1.25, -1.],
            scale: [256., 127.5, 64.],
        });
    }
    let mesh = fs::read("cpp-reference/testdata/suzanne.bin").unwrap();
    let data = &mesh[4..];
    let vertices = VertexSlice::new(data, data.len() / 16, 16).unwrap();
    let mut binary = Bvh::build_strided_configured(
        vertices,
        None,
        BuildSettings {
            simd: None,
            threads: 1,
            ..Default::default()
        },
    );
    binary.split_leaves(3);
    let wide = Mbvh::<8>::with_threads(&binary, 3, 1);
    for &parent in wide.nodes().iter().filter(|p| !p.is_leaf()) {
        let mut nodes = [blank; 9];
        nodes[0] = parent;
        for (lane, id) in parent.child.into_iter().enumerate() {
            if id != 0 {
                nodes[lane + 1] = wide.nodes()[id as usize];
                nodes[0].child[lane] = lane as u32 + 1;
            }
        }
        cases.push(Case {
            nodes,
            lo: parent.min,
            scale: [128., 256., 512.],
        });
    }
    cases
}

fn check(cases: &[Case], avx: bool) {
    let base = format!("target/slots-{}-{avx}", std::process::id());
    let input = format!("{base}.in");
    let mut bytes = Vec::new();
    for case in cases {
        for x in case.lo.into_iter().chain(case.scale) {
            bytes.extend(x.to_ne_bytes());
        }
        for n in &case.nodes {
            for x in n.min.into_iter().chain(n.max) {
                bytes.extend(x.to_ne_bytes());
            }
        }
        for id in case.nodes[0].child {
            bytes.extend(id.to_ne_bytes());
        }
    }
    fs::write(&input, bytes).unwrap();
    let mut cxx = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    if avx {
        cxx.args(["-mavx2", "-mfma"]);
    } else {
        cxx.arg("-DTINYBVH_NO_SIMD");
    }
    assert!(cxx
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-Icpp-reference",
            "tests/slot.cpp",
            "-o",
            &base
        ])
        .status()
        .unwrap()
        .success());
    let output = Command::new(&base)
        .stdin(Stdio::from(fs::File::open(&input).unwrap()))
        .output()
        .unwrap();
    fs::remove_file(input).unwrap();
    fs::remove_file(base).unwrap();
    assert!(output.status.success());
    assert_eq!(output.stdout.len(), cases.len() * 52);
    for (i, (case, record)) in cases
        .iter()
        .zip(output.stdout.as_chunks::<52>().0)
        .enumerate()
    {
        let (perm, q) = CwBvh::slot_permutation(&case.nodes, 0, case.lo, case.scale, avx);
        assert_eq!(perm.to_ne_bytes(), record[..4], "permutation case {i}");
        assert_eq!(q, record[4..], "bounds case {i}");
        let mut seen = [false; 8];
        for slot in 0..8 {
            let lane = ((perm >> (slot * 4)) & 15) as usize;
            if lane == 15 {
                for axis in 0..3 {
                    assert_eq!(q[slot + axis * 8], 255);
                    assert_eq!(q[slot + axis * 8 + 24], 0);
                }
            } else {
                assert!(!seen[lane]);
                seen[lane] = true;
            }
        }
        assert_eq!(seen, case.nodes[0].child.map(|id| id != 0));
    }
}

#[test]
fn standalone_slot_permutation() {
    let cases = cases();
    eprintln!("{} CWBVH slot fixtures", cases.len());
    let all = &cases[255];
    for (avx, expected) in [(false, 0x76543210), (true, 0x32107654)] {
        assert_eq!(
            CwBvh::slot_permutation(&all.nodes, 0, all.lo, all.scale, avx).0,
            expected
        );
    }
    check(&cases, false);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        check(&cases, true);
    }
}
