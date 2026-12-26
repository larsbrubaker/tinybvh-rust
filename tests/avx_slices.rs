// Independent model of the x86 header's sliced partition. Four groups
// of coincident triangles make the ordering observable on exact hit ties.
// Run the portable AVX builder even when the host is ARM.
use tinybvh_rust::{Bvh, Ray, SimdBuildOptions, SimdBuilder, FAR};

const X: [f32; 4] = [0., 4., 64., 68.];

fn partition(ids: &[u32], bit: u32, slices: usize) -> [Vec<u32>; 2] {
    let mut left = Vec::new();
    let mut right = Vec::new();
    for i in 0..slices {
        let part = &ids[i * ids.len() / slices..(i + 1) * ids.len() / slices];
        left.extend(part.iter().filter(|id| *id & bit == 0));
        right.extend(part.iter().rev().filter(|id| *id & bit != 0));
    }
    [left, right]
}

fn check(tree: &Bvh<'_>, expected: &[u32]) {
    assert_eq!(tree.primitive_indices().len(), expected.len());
    for (i, (&actual, &want)) in tree.primitive_indices().iter().zip(expected).enumerate() {
        assert_eq!(actual, want, "first differing slot {i}");
    }
    for (k, x) in X.into_iter().enumerate() {
        let mut ray = Ray::new([x + 0.25, 0.25, -1.], [0., 0., 1.], FAR);
        tree.intersect(&mut ray);
        assert_eq!(ray.hit.t.to_bits(), 1f32.to_bits());
        assert_eq!(
            ray.hit.prim,
            *expected.iter().find(|id| **id % 4 == k as u32).unwrap()
        );
    }
}

#[test]
fn avx_native_slicing_tracks_depth_and_survives_worker_exhaustion() {
    let n = 110_013;
    let ids: Vec<_> = (0..n).collect();
    let mesh: Vec<_> = ids
        .iter()
        .map(|i| {
            let x = X[(i % 4) as usize];
            [[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]]
        })
        .collect();
    let serial = Bvh::build_avx(&mesh, 1, false);
    let expected: Vec<_> = partition(&ids, 2, 24)
        .into_iter()
        .flat_map(|side| partition(&side, 1, 22))
        .flatten()
        .collect();
    assert_ne!(serial.primitive_indices(), expected);
    for threads in [2, 3, 0] {
        check(&Bvh::build_avx(&mesh, threads, false), &expected);
        let mut options = SimdBuildOptions::new(SimdBuilder::Avx);
        options.threads = threads;
        options.bonsai.as_mut().unwrap().grid_prims = n;
        check(&Bvh::build_simd(&mesh, options), &expected);
    }
    // An odd budget changes both horizontal partitions. The same order
    // must survive shared vertices, a padded stride and Bonsai fallback.
    let custom = tinybvh_rust::SimdSlicing::new(7, 12_500);
    let odd: Vec<_> = partition(&ids, 2, 7)
        .into_iter()
        .flat_map(|side| partition(&side, 1, 5))
        .flatten()
        .collect();
    assert_ne!(odd, expected);
    let mut settings = tinybvh_rust::BuildSettings {
        threads: 2,
        simd: Some(SimdBuilder::Avx),
        binned_bvh: true,
        ..Default::default()
    };
    let faces: Vec<_> = ids
        .iter()
        .map(|id| {
            let i = 3 * (id % 4);
            [i, i + 1, i + 2]
        })
        .collect();
    let vertices = mesh.as_flattened();
    let mut bytes = Vec::with_capacity(vertices.len() * 32);
    for v in vertices {
        for x in v {
            bytes.extend(x.to_ne_bytes());
        }
        bytes.extend([0x91; 20]);
    }
    let strided = tinybvh_rust::VertexSlice::new(&bytes, vertices.len(), 32).unwrap();
    check(&custom.build(&mesh, settings, None), &odd);
    check(
        &custom.build_indexed(&vertices[..12], &faces, settings, None),
        &odd,
    );
    for indices in [None, Some(faces.as_slice())] {
        check(
            &custom.build_strided(strided, indices, settings, None),
            &odd,
        );
    }
    settings.binned_bvh = false;
    settings.bonsai.grid_prims = n;
    check(&custom.build(&mesh, settings, None), &odd);
    let single_slice = tinybvh_rust::SimdSlicing::new(1, 0);
    check(
        &single_slice.build(&mesh, settings, None),
        serial.primitive_indices(),
    );
    let small = &mesh[..50_000];
    let a = Bvh::build_avx(small, 1, false);
    check(&Bvh::build_avx(small, 4, false), a.primitive_indices());
}

#[test]
fn avx_uses_original_count_to_enable_threading_before_presplit() {
    use tinybvh_rust::{BuildSettings, BvhContext};
    let mesh: Vec<_> = (0..50_000)
        .map(|i| {
            let x = (i % 125) as f32 * 2.;
            let y = (i / 125 % 80) as f32 * 2.;
            let w = if i % 200 == 0 { 128. } else { 1. };
            [[x, y, 0.], [x + w, y, 0.], [x, y + 1., 0.]]
        })
        .collect();
    for n in [49_999, 50_000] {
        let settings = BuildSettings {
            simd: Some(SimdBuilder::Avx),
            binned_bvh: true,
            presplit_factor: Some(0.03),
            presplit_post_pass: false,
            threads: 2,
            ..Default::default()
        };
        let mesh = &mesh[..n];
        let native = Bvh::build_configured(mesh, settings);
        let external = Bvh::build_configured_with_context(mesh, settings, &BvhContext::default());
        let serial = Bvh::build_configured(
            mesh,
            BuildSettings {
                threads: 1,
                ..settings
            },
        );
        let ids = native.primitive_indices();
        assert!(ids.len() > 50_000);
        assert_eq!(ids == serial.primitive_indices(), n < 50_000);
        assert_eq!(ids.len(), external.primitive_indices().len());
        for (i, (&a, &b)) in ids.iter().zip(external.primitive_indices()).enumerate() {
            assert_eq!(a, b, "n={n} id={i}");
        }
    }
}

#[test]
fn avx_bonsai_promoted_top_tree_follows_the_same_depth_rule() {
    use tinybvh_rust::{BonsaiOptions, BuildSettings, BvhContext};
    // A 38^3 grid with one primitive per nonempty cell produces a top
    // tree above the slicing threshold, with no mini tree splits.
    let mesh: Vec<_> = (0..38 * 38 * 38)
        .map(|i| {
            let x = (i % 38) as f32 * 2.;
            let y = (i / 38 % 38) as f32 * 2.;
            let z = (i / 38 / 38) as f32 * 2.;
            [[x, y, z], [x + 1., y, z], [x, y + 1., z + 1.]]
        })
        .collect();
    let settings = BuildSettings {
        simd: Some(SimdBuilder::Avx),
        binned_bvh: false,
        threads: 2,
        bonsai: BonsaiOptions {
            grid_prims: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut native = Bvh::build_configured(&mesh, settings);
    let mut scheduled = Bvh::build_configured_with_context(&mesh, settings, &BvhContext::default());
    native.compact_with_threads(1);
    scheduled.compact_with_threads(1);
    assert_eq!(native.nodes().len(), 2 * mesh.len());
    assert_eq!(native.nodes().len(), scheduled.nodes().len());
    for (i, (a, b)) in native.nodes().iter().zip(scheduled.nodes()).enumerate() {
        assert_eq!(a, b, "node {i}");
    }
    for (i, (a, b)) in native
        .primitive_indices()
        .iter()
        .zip(scheduled.primitive_indices())
        .enumerate()
    {
        assert_eq!(a, b, "primitive {i}");
    }
}
