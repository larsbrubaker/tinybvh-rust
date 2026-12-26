use std::{fs, process::Command};
use tinybvh_rust::{Bvh, DobbBvh, DobbLut, DobbOptions, Mbvh, Ray, Triangle, VertexSlice, FAR};

fn read<const N: usize>(input: &mut &[u8]) -> [u8; N] {
    let (a, b) = input.split_at(N);
    *input = b;
    a.try_into().unwrap()
}
fn word(input: &mut &[u8]) -> u32 {
    u32::from_ne_bytes(read(input))
}
fn check_tables(input: &mut &[u8]) {
    let mut node = tinybvh_rust::DobbNode::default();
    for base in [0, 1, 0xffffff, 0x1000000, 0xabcdefff, u32::MAX] {
        for r in 0..=255 {
            node.set_child_base_index_rotation(base, r);
            assert_eq!(node.child_rotation, word(input));
            assert_eq!(node.child_base(), word(input));
            assert_eq!(node.rotation(), read::<1>(input)[0]);
        }
    }
    let lut = DobbLut::get();
    for i in 0..104 {
        for (j, &f) in lut.rotations[i].iter().flatten().enumerate() {
            assert_eq!(f.to_bits(), word(input), "rotation {i} element {j}");
        }
        for face in &lut.reprojections[i] {
            for &(axis, sign) in face {
                assert_eq!(axis, read::<1>(input)[0]);
                assert_eq!(sign as i32, word(input) as i32);
            }
        }
    }
    for (i, &v) in lut.azimuth_angles.iter().enumerate() {
        assert_eq!(v, read::<1>(input)[0], "angle bin {i}");
    }
    let mut values = Vec::<f32>::new();
    for (matrix, codes) in lut.rotations.iter().zip(&lut.rotation_indices) {
        for (&v, &code) in matrix.iter().flatten().zip(codes.iter().flatten()) {
            assert_eq!(code, read::<1>(input)[0]);
            let index = code as usize;
            assert!(index <= values.len());
            if index == values.len() {
                values.push(v);
            }
            assert_eq!(v.to_bits(), values[index].to_bits());
        }
    }
    assert_eq!(word(input) as usize, values.len());
    assert_eq!(values.len(), lut.rotation_values.len());
    for (v, actual) in values.iter().zip(&lut.rotation_values) {
        assert_eq!(v.to_bits(), actual.to_bits());
        assert_eq!(word(input), actual.to_bits());
    }
}
fn check_case(
    input: &mut &[u8],
    flags: u32,
    mesh: &[Triangle],
    rays: &[Ray],
    alpha: Option<f64>,
    double: bool,
) {
    let faces: Vec<_> = (0..mesh.len())
        .map(|i| std::array::from_fn(|j| (3 * (mesh.len() - i) - 1 - j) as u32))
        .collect();
    let mut raw = Vec::new();
    for v in mesh.as_flattened() {
        for f in v {
            raw.extend(f.to_ne_bytes())
        }
        raw.extend([0x9a; 20]);
    }
    let force = flags & 2 != 0;
    let options = alpha.map(|alpha| DobbOptions {
        alpha: alpha as f32,
        force_internal_aabb: force,
        threads: 4,
    });
    let double_options = alpha.filter(|_| double).map(|alpha| DobbOptions {
        alpha,
        force_internal_aabb: force,
        threads: 4,
    });
    let tree = if flags & 32 != 0 {
        let settings = tinybvh_rust::BuildSettings {
            costs: tinybvh_rust::SahCosts {
                traversal: 3.5,
                intersection: 1.25,
            },
            threads: 1,
            simd: None,
            ..Default::default()
        };
        let tree = Bvh::build_configured(mesh, settings);
        match (double_options, options) {
            (Some(opts), _) => DobbBvh::from_bvh_with_f64_alpha(tree, opts),
            (_, Some(opts)) => DobbBvh::from_bvh_configured(tree, opts),
            _ => DobbBvh::from_bvh(tree, force),
        }
    } else if flags & 16 != 0 {
        DobbBvh::from_bvh(Bvh::build_bonsai(mesh, 4, false), false)
    } else if flags & 4 != 0 {
        let mut tree = Bvh::build(mesh);
        tree.split_leaves(3);
        let wide = Mbvh::<8>::from_bvh(&tree, 3);
        match (double_options, options) {
            (Some(opts), _) => DobbBvh::from_wide_with_f64_alpha(&tree, &wide, opts),
            (_, Some(opts)) => DobbBvh::from_wide_configured(&tree, &wide, opts),
            _ => DobbBvh::from_wide(&tree, &wide, force),
        }
    } else if let Some(opts) = options {
        let tree = if flags & 8 != 0 {
            let v = VertexSlice::new(&raw, mesh.len() * 3, 32).unwrap();
            Bvh::build_strided(v, (flags & 1 != 0).then_some(&faces), Default::default())
        } else if flags & 1 != 0 {
            Bvh::build_indexed(mesh.as_flattened(), &faces)
        } else {
            Bvh::build(mesh)
        };
        if let Some(opts64) = double_options {
            DobbBvh::from_bvh_with_f64_alpha(tree, opts64)
        } else {
            DobbBvh::from_bvh_configured(tree, opts)
        }
    } else if flags & 8 != 0 {
        let v = VertexSlice::new(&raw, mesh.len() * 3, 32).unwrap();
        DobbBvh::build_strided(v, (flags & 1 != 0).then_some(&faces), 4, force)
    } else if flags & 1 != 0 {
        DobbBvh::build_indexed(mesh.as_flattened(), &faces, 4, force)
    } else if force {
        DobbBvh::from_bvh(Bvh::build(mesh), true)
    } else {
        DobbBvh::build(mesh, 4)
    };
    assert_eq!(
        tree.nodes().len(),
        word(input) as usize,
        "{flags} node count"
    );
    let mut rotated = 0;
    for (i, node) in tree.nodes().iter().enumerate() {
        let expected = read::<80>(input);
        let actual = node.to_ne_bytes();
        if let Some(j) = actual.iter().zip(expected).position(|(&a, b)| a != b) {
            panic!(
                "alpha {alpha:?} mode {flags} node {i} byte {j} rotation {} vs {} Rust {actual:?} C++ {expected:?}",
                node.rotation(),
                expected[19]
            );
        }
        if node.rotation() != 255 {
            assert!(!force || node.leaf_mask() != 0);
            rotated += 1
        }
        assert_eq!(node.leaf_mask() & node.interior_mask, 0);
    }
    if mesh.len() == 16 {
        assert_eq!(tree.nodes()[2].rotation(), if double { 83 } else { 255 });
    }
    if alpha == Some(0.) {
        assert_eq!(rotated, 0);
    } else if mesh.len() > 1000 {
        assert!(rotated > 0)
    }
    for &id in tree.primitive_indices() {
        assert_eq!(id, word(input), "primitive order")
    }
    assert_eq!(tree.primitive_indices().len(), mesh.len());
    check_queries(input, &tree, flags, rays);
}

fn check_queries(input: &mut &[u8], tree: &DobbBvh<'_>, flags: u32, rays: &[Ray]) {
    let mut actual = rays.to_vec();
    let costs = tree.intersect_batch(&mut actual, 4);
    let shadow = tree.occluded_batch(rays, 4);
    for (j, r) in actual.iter().enumerate() {
        let result = [
            shadow[j] as u32,
            costs[j] as u32,
            r.hit.t.to_bits(),
            r.hit.u.to_bits(),
            r.hit.v.to_bits(),
            r.hit.prim,
        ];
        assert_eq!(
            result,
            std::array::from_fn(|_| word(input)),
            "mode {flags} ray {j} {:?}",
            rays[j]
        );
    }
}
#[test]
fn oriented_boxes() {
    for alpha in [None, Some(0.0), Some(1.0), Some(1.25)] {
        compare_alpha(alpha, false);
    }
}

#[test]
fn threshold_literal_precision() {
    // Node 2 of the 16-triangle prefix has area 0.06685811281204224.
    // Float multiplication rounds the threshold to that exact area.
    // Double multiplication places the threshold strictly above it.
    for double in [false, true] {
        compare_alpha(Some(1.4928128), double);
    }
}

fn compare_alpha(alpha: Option<f64>, double: bool) {
    assert_eq!(size_of::<tinybvh_rust::DobbNode>(), 80);
    let path = format!("target/dobb-{}-{alpha:?}-{double}", std::process::id());
    fs::create_dir_all("target").unwrap();
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(alpha.map(|v| format!("-DDOBB_ALPHA={v:.8}{}", if double { "" } else { "f" })))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/dobb.cpp",
                "-o",
                &path
            ])
            .status()
            .unwrap()
            .success()
    );
    let raw = fs::read("cpp-reference/testdata/bunny.bin").unwrap();
    let bunny: Vec<Triangle> = raw[4..]
        .as_chunks::<48>()
        .0
        .iter()
        .map(|tri| {
            std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    let p = i * 16 + j * 4;
                    f32::from_le_bytes(tri[p..p + 4].try_into().unwrap())
                })
            })
        })
        .collect();
    let mut seed = 47u32;
    let mut rng = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 16777216.
    };
    let random: Vec<Triangle> = (0..2049)
        .map(|_| {
            let a = [rng(), rng(), rng()];
            [
                a,
                a.map(|x| x + 0.125 * rng()),
                a.map(|x| x - 0.125 * rng()),
            ]
        })
        .collect();
    let mut flat = vec![];
    for i in 0..11 {
        let x = i as f32;
        let (a, b, c, d) = (
            [x, 0., -0.],
            [x + 1., 0., 0.],
            [x, 1., 0.],
            [x + 1., 1., 0.],
        );
        flat.extend([[a, b, c], [c, b, d]]);
    }
    let mut rays = vec![];
    for i in 0..4096 {
        let x = i % 64;
        let y = i / 64;
        let o = [(x as f32 + 0.5) / 64., (y as f32 + 0.5) / 64., -1.];
        rays.push(Ray::new(
            o,
            if i % 2 == 0 {
                [-0., 0., 1.]
            } else {
                [0.03, -0.02, 1.]
            },
            if i % 3 == 0 { 1. } else { FAR },
        ));
        rays.push(Ray::new(
            [o[0] * 16. - 8., o[1] * 16. - 4., -12.],
            [0., 0., 1.],
            FAR,
        ));
    }
    // Include all eight octants, starts inside the root and almost parallel
    // directions. The flat grid puts the crossing exactly at t = 1.
    for octant in 0..8 {
        let signs: [f32; 3] =
            std::array::from_fn(|i| if octant & (1 << i) == 0 { 1. } else { -1. });
        for _ in 0..128 {
            let point = [rng(), rng(), rng()];
            let dir = signs.map(|sign| sign * (0.125 + rng()));
            rays.push(Ray::new(point, dir, FAR));
            let outside = std::array::from_fn(|k| point[k] - dir[k] * 2.);
            rays.push(Ray::new(outside, dir, FAR));
        }
        for dx in [0., f32::MIN_POSITIVE, 1e-31, 0.125] {
            for limit in [1f32.next_down(), 1., 1f32.next_up()] {
                rays.push(Ray::new(
                    [0.25, 0.25, -signs[2]],
                    [dx * signs[0], 0. * signs[1], signs[2]],
                    limit,
                ));
            }
        }
    }
    let coincident = vec![flat[0]; 13];
    let cases = [
        (0, &flat),
        (0, &coincident),
        (0, &random),
        (32, &random),
        (32, &bunny),
        (1, &random),
        (8, &random),
        (9, &random),
        (2, &random),
        (4, &random),
        (0, &bunny),
        #[cfg(target_arch = "aarch64")]
        (16, &bunny),
    ];
    let custom = [
        (0, &random),
        (1, &random),
        (8, &random),
        (9, &random),
        (2, &random),
        (4, &random),
        (6, &random),
        (32, &random),
        (0, &flat),
        (0, &coincident),
    ];
    let prefix = random[..16].to_vec();
    let mut boundary = vec![(0, &prefix), (4, &prefix), (0, &bunny)];
    boundary.extend(custom);
    let cases = if alpha == Some(1.4928128) {
        &boundary[..]
    } else if alpha.is_some() {
        &custom[..]
    } else {
        &cases[..]
    };
    let mut bytes = Vec::new();
    for &(mode, mesh) in cases {
        encode(&mut bytes, mode, mesh, &rays);
    }
    let deep = alpha.is_none().then(deep_mesh);
    let mut probes = vec![];
    if let Some(mesh) = &deep {
        for sign in [1., -1.] {
            let origin = if sign > 0. { -1. } else { mesh.len() as f32 };
            for xy in [0.25, 0.5, 0.9] {
                for limit in [1., 1f32.next_up(), FAR] {
                    probes.push(Ray::new([xy, xy, origin], [-0., 0., sign], limit));
                }
            }
        }
        encode(&mut bytes, 6, mesh, &probes);
    }
    let file = format!("{path}.input");
    fs::write(&file, bytes).unwrap();
    let out = Command::new(&path)
        .stdin(fs::File::open(&file).unwrap())
        .output()
        .unwrap();
    fs::remove_file(path).unwrap();
    fs::remove_file(file).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut input = out.stdout.as_slice();
    check_tables(&mut input);
    for &(mode, mesh) in cases {
        check_case(&mut input, mode, mesh, &rays, alpha, double)
    }
    if let Some(mesh) = &deep {
        let mut binary = Bvh::build(mesh);
        binary.split_leaves(3);
        let wide = Mbvh::<8>::from_bvh(&binary, 3);
        let tree = DobbBvh::from_wide(&binary, &wide, true);
        assert_eq!(tree.nodes().len(), word(&mut input) as usize);
        for node in tree.nodes() {
            assert_eq!(node.to_ne_bytes(), read::<80>(&mut input));
        }
        for &id in tree.primitive_indices() {
            assert_eq!(id, word(&mut input));
        }
        check_queries(&mut input, &tree, 6, &probes);
    }
    assert!(input.is_empty());
}

fn encode(bytes: &mut Vec<u8>, mode: u32, mesh: &[Triangle], rays: &[Ray]) {
    for x in [mode, mesh.len() as u32, rays.len() as u32] {
        bytes.extend(x.to_ne_bytes())
    }
    for f in mesh.as_flattened().as_flattened() {
        bytes.extend(f.to_ne_bytes())
    }
    for r in rays {
        for f in r.origin.into_iter().chain(r.direction).chain([r.hit.t]) {
            bytes.extend(f.to_ne_bytes())
        }
    }
}

// All planes overlap in projection. A ray through a corner of every box
// misses every triangle and must drain both the inline and spill stacks.
fn deep_mesh() -> Vec<Triangle> {
    (0..131072)
        .map(|i| {
            let z = i as f32;
            [[0., 0., z], [1., 0., z], [0., 1., z]]
        })
        .collect()
}

#[test]
fn deep_overlapping_boxes() {
    let mesh = deep_mesh();
    let bvh = Bvh::build_with_threads(&mesh, 4);
    let wide = Mbvh::<8>::from_bvh(&bvh, 3);
    let tree = DobbBvh::from_wide(&bvh, &wide, true);
    let mut pending = vec![0usize];
    let mut peak = 0;
    while let Some(i) = pending.pop() {
        let node = &tree.nodes()[i];
        let first = node.child_base() as usize;
        pending.extend((first..first + node.interior_mask.count_ones() as usize).rev());
        peak = peak.max(pending.len());
    }
    assert!(peak > 32, "only {peak} pending nodes");
    let mut miss = Ray::new([0.9, 0.9, -1.], [0., 0., 1.], FAR);
    assert_eq!(tree.intersect(&mut miss) as usize, tree.nodes().len());
    assert_eq!(miss.hit.t, FAR);
    assert!(!tree.is_occluded(&miss));
    let mut hit = Ray::new([0.25, 0.25, -1.], [0., 0., 1.], FAR);
    assert!(tree.is_occluded(&hit));
    tree.intersect(&mut hit);
    assert_eq!(hit.hit.prim, 0);
    assert_eq!(hit.hit.t, 1.);
}
