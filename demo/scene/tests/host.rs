// Replay the host-side buffer writes before any GPU reads. Payloads are
// deliberately distinct opaque records. They are never submitted for traversal.
use std::{
    io::Write,
    path::Path,
    process::{Command, Stdio},
};
use tinybvh_scene::host::{pack, Mesh};

struct Input {
    header: [u32; 5],
    data: [Vec<u8>; 5],
}

impl Input {
    fn new(kind: u32, originals: u32, refs: u32, nodes: u32, maps: bool, seed: u32) -> Self {
        let wide = kind == 4;
        let lengths = [
            nodes * if wide { 16 } else { 64 },
            if wide { 0 } else { refs * 4 },
            refs * if wide { 64 } else { 48 },
            originals * 192,
            if maps { originals * 128 } else { 0 },
        ];
        let mut state = seed;
        let data = lengths.map(|n| {
            (0..n)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state >> 24) as u8
                })
                .collect()
        });
        Self {
            header: [kind, originals, refs, nodes, maps.into()],
            data,
        }
    }

    fn mesh(&self) -> Option<Mesh<'_>> {
        let [nodes, indices, triangles, fat, maps] = &self.data;
        let kind = self.header[0];
        (kind != 0).then_some(Mesh {
            kind,
            nodes,
            indices,
            triangles,
            fat,
            maps,
        })
    }
}

fn compare(exe: &Path, pool: &[&Input]) -> [Vec<u8>; 8] {
    let mut child = Command::new(exe)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(&(pool.len() as u32).to_le_bytes()).unwrap();
    for input in pool {
        for n in input.header {
            stdin.write_all(&n.to_le_bytes()).unwrap();
        }
        for bytes in &input.data {
            stdin.write_all(bytes).unwrap();
        }
    }
    drop(stdin);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let mut cpp = output.stdout.as_slice();
    let meshes: Vec<_> = pool.iter().map(|m| m.mesh()).collect();
    let rust = pack(&meshes).unwrap();
    for (slot, bytes) in rust.iter().enumerate() {
        let (length, data) = cpp.split_at(4);
        let n = u32::from_le_bytes(length.try_into().unwrap()) as usize;
        assert_eq!(bytes.len(), n, "buffer {slot}");
        let (expected, rest) = data.split_at(n);
        cpp = rest;
        // Ignore FatTri::dummy4 at the end of each shading record.
        for (i, (&a, &b)) in bytes.iter().zip(expected).enumerate() {
            if slot != 7 || i % 192 < 188 {
                assert_eq!(a, b, "buffer {slot}, byte {i}");
            }
        }
    }
    assert!(cpp.is_empty());
    rust
}

#[test]
fn gltf_host_buffers() {
    std::fs::create_dir_all("target").unwrap();
    let exe = format!("target/host-oracle-{}", std::process::id());
    let exe = Path::new(&exe);
    assert!(Command::new("python3")
        .arg("tests/host_oracle.py")
        .arg(exe)
        .status()
        .unwrap()
        .success());

    let hole = Input::new(0, 0, 0, 0, false, 0);
    let dynamic = Input::new(2, 3, 5, 2, true, 1);
    let rigid = Input::new(3, 1, 1, 1, true, 2);
    let large = Input::new(4, 6, 8, 15, true, 3);
    let small = Input::new(4, 2, 3, 5, false, 4);
    let plain = Input::new(3, 17, 23, 11, false, 5);

    for pool in [
        vec![],
        vec![&hole, &hole],
        vec![&plain],
        vec![&large],
        vec![&plain, &small, &hole],
    ] {
        let out = compare(exe, &pool);
        assert_eq!(out[6], [0; 128]);
    }
    for first in [&dynamic, &rigid, &large, &small, &plain] {
        for second in [&dynamic, &rigid, &large, &small, &plain] {
            compare(exe, &[first, &hole, second]);
        }
    }

    let out = compare(exe, &[&dynamic, &large, &hole, &rigid, &small, &plain]);
    std::fs::remove_file(exe).unwrap();
    // Descriptors count references for ordered vertices but originals for
    // shading records and maps. A static map gets an offset without a copy.
    let absent = 0x9999_9999u32;
    let descriptors = [
        [0, 0, 0, 0, 0, 0, 0, 2],
        [0, 5, 5, 3, 96, 0, 0, 4],
        [0; 8],
        [2, 5, 5, 9, 96, 0, 0, 3],
        [0, 6, 6, 10, absent, 15, 8, 4],
        [3, 6, 6, 12, absent, 0, 0, 3],
    ];
    assert_eq!(
        out[0],
        descriptors
            .into_iter()
            .flatten()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(out[6], [&dynamic.data[4][..], &rigid.data[4]].concat());
    // The second copy in gltfdemo.cpp starts at zero despite tri8Offset=8.
    let prefix = small.data[2].len();
    let end = large.data[2].len();
    assert_eq!(out[5].len(), end + prefix);
    assert_eq!(&out[5][..prefix], &small.data[2]);
    assert_eq!(out[5][prefix..end], large.data[2][prefix..]);
    assert!(out[5][end..].iter().all(|&v| v == 0));
}

#[test]
fn traversal_rejects_aliased_or_incomplete_uploads() {
    use tinybvh_scene::host::traversal;
    let static_data = Input::new(4, 2, 3, 5, false, 5);
    let dynamic = Input::new(2, 3, 5, 2, true, 1);
    let a = static_data.mesh().unwrap();
    let b = dynamic.mesh().unwrap();
    let invalid = [
        Mesh { kind: 1, ..a },
        Mesh {
            indices: &[0; 4],
            ..a
        },
        Mesh {
            nodes: &[0; 64],
            ..a
        },
        Mesh {
            triangles: &[0; 48],
            ..a
        },
        Mesh {
            maps: &[0; 127],
            ..b
        },
        Mesh {
            fat: &[0; 191],
            ..b
        },
        Mesh {
            indices: &[0; 4],
            ..b
        },
        Mesh { nodes: &[], ..b },
    ];
    for m in invalid {
        assert!(pack(&[Some(m)]).is_none());
    }
    let query = |pool: &[Option<Mesh<'_>>]| traversal(pool, Default::default());
    assert!(query(&[Some(a), Some(b)]).is_some());
    assert!(query(&[Some(a), None, Some(b)]).is_none());
    assert!(query(&[Some(a), Some(b), Some(a)]).is_none());
    assert!(query(&[
        Some(Mesh {
            maps: &[0; 256],
            ..a
        }),
        Some(b)
    ])
    .is_none());
}
