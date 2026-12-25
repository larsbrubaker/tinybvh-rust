use tinybvh_rust::{Bvh, Ray, Triangle, FAR};

const FACE: Triangle = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];

#[test]
fn closest_face_preserves_original_number_and_excludes_endpoint() {
    let faces = [FACE, FACE.map(|[x, y, _]| [x, y, 4.])];
    let tree = Bvh::build_quick(&faces);
    let mut ray = Ray::new([0.125, 0.25, 8.], [0., 0., -2.], FAR);
    assert!(tree.is_occluded(&ray));
    tree.intersect(&mut ray);
    let hit = ray.hit;
    assert_eq!((hit.t, hit.u, hit.v, hit.prim), (2., 0.125, 0.25, 1));
    assert!(!tree.is_occluded(&ray));
    tree.intersect(&mut ray);
    assert_eq!(ray.hit, hit);
}

#[test]
fn equal_centroids_keep_the_failed_partition_order() {
    let faces = [FACE; 4];
    let tree = Bvh::build_quick(&faces);
    assert_eq!(tree.primitive_indices(), [1, 2, 3, 0]);
    let mut ray = Ray::new([0., 0., 1.], [0., 0., -1.], FAR);
    assert_eq!(tree.intersect(&mut ray), 5);
    assert_eq!(ray.hit.prim, 1);
}

#[test]
fn every_face_is_reachable_once_and_contained() {
    let faces: Vec<_> = (0..257)
        .map(|i| FACE.map(|[x, y, _]| [x, y, ((i * 37) % 257) as f32]))
        .collect();
    let tree = Bvh::build_quick(&faces);
    let mut work = vec![0];
    let mut visited = vec![false; tree.nodes().len()];
    visited[1] = true;
    let mut seen = vec![false; faces.len()];
    while let Some(i) = work.pop() {
        assert!(!std::mem::replace(&mut visited[i], true));
        let node = tree.nodes()[i];
        let contains = |p: [f32; 3]| (0..3).all(|k| node.min[k] <= p[k] && p[k] <= node.max[k]);
        let start = node.left_first as usize;
        if node.is_leaf() {
            for &id in &tree.primitive_indices()[start..start + node.tri_count as usize] {
                assert!(!std::mem::replace(&mut seen[id as usize], true));
                assert!(faces[id as usize].into_iter().all(contains));
            }
        } else {
            for j in [start, start + 1] {
                let child = tree.nodes()[j];
                assert!(contains(child.min) && contains(child.max));
                work.push(j);
            }
        }
    }
    assert!(seen.into_iter().all(|x| x) && visited.into_iter().all(|x| x));
}

#[test]
#[should_panic]
fn empty_mesh_is_rejected() {
    Bvh::build_quick(&[]);
}

#[cfg(feature = "diagnostics")]
#[test]
fn inspector_observes_the_same_closest_hit_and_cost() {
    let faces = [FACE, FACE.map(|[x, y, _]| [x, y, 2.])];
    let bvh = Bvh::build_quick(&faces);
    let mut normal = Ray::new([0.25, 0.25, 4.], [0., 0., -1.], FAR);
    let mut probe = normal;
    let mut visited = Vec::new();
    let cost = bvh.intersect_with_visit(&mut probe, |i| visited.push(i));
    assert_eq!(cost, bvh.intersect(&mut normal));
    assert_eq!(probe, normal);
    assert_eq!(visited, [0, 3, 2]);
}

#[test]
fn submillimeter_at_large_world_coordinates() {
    use tinybvh_rust::double::{Bvh, Node, Ray, FAR};
    assert_eq!(std::mem::size_of::<Node>(), 64);
    let x = 1e10;
    let mesh = [[[x, 0., 1.], [x + 0.001, 0., 1.], [x, 0.001, 1.]]];
    let tree = Bvh::build(&mesh);
    let mut r = Ray::new([x + 0.0001, 0.0001, 0.], [0., -0., 1.], FAR);
    assert!(tree.is_occluded(&r));
    tree.intersect(&mut r);
    assert_eq!(r.hit.t, 1.);
    assert_eq!(r.reciprocal()[1], -2f64.powi(1000));
    assert_eq!(tree.depth(), 0);
    assert!(tree.occluded_batch(&[], 4).is_empty());
}

#[test]
fn edits_preserve_reachable_primitive_partition() {
    let faces: Vec<_> = (0..53)
        .flat_map(|i| [FACE.map(|[x, y, _]| [x, y, i as f32]); 7])
        .collect();
    let mut tree = Bvh::build(&faces);
    let original = tree.primitive_indices().to_vec();
    for limit in [3, 12, 2, 1, 8] {
        tree.fit_leaves(limit);
        tree.split_leaves(limit);
        let walk = tree.collect_nodes(0);
        assert_eq!(walk.len(), tree.node_count() as usize);
        let mut offset = 0;
        for i in walk {
            let n = tree.nodes()[i as usize];
            if n.is_leaf() {
                assert!(n.tri_count <= limit);
                assert_eq!(n.left_first, offset);
                offset += n.tri_count;
            }
        }
        assert_eq!(offset as usize, faces.len());
        tree.compact();
        assert_eq!(tree.nodes().len(), tree.node_count() as usize + 1);
        assert_eq!(tree.primitive_indices(), original);
        assert_eq!(
            tree.subtree_epo_cost(0, 1).to_bits(),
            tree.subtree_epo_cost(0, 4).to_bits()
        );
    }
}

#[test]
fn bonsai_reassembles_cells_in_serial_order() {
    let faces: Vec<_> = (0..12001)
        .map(|i| {
            let offset = [(i % 89) as f32, (i / 89 % 31) as f32, (i / 2759) as f32];
            FACE.map(|p| std::array::from_fn(|k| p[k] + offset[k]))
        })
        .collect();
    let mut serial = Bvh::build_bonsai(&faces, 1, false);
    let original = serial.primitive_indices().to_vec();
    for workers in [2, 3, 4, 0] {
        let tree = Bvh::build_bonsai(&faces, workers, false);
        assert_eq!(serial.nodes(), tree.nodes());
        assert_eq!(tree.primitive_indices(), original);
    }
    assert_eq!(serial.node_count() as usize + 1, serial.nodes().len());
    serial.fit_leaves(4);
    let mut ids = serial.primitive_indices().to_vec();
    ids.sort_unstable();
    assert!(ids.into_iter().eq(0..faces.len() as u32));
    assert!(serial
        .collect_nodes(0)
        .iter()
        .all(|&i| serial.nodes()[i as usize].tri_count <= 4));
}

#[test]
fn opacity_filters_nearer_hits_and_handles_last_edge() {
    let mesh = [FACE, FACE.map(|[x, y, _]| [x, y, -1.])];
    let mut tree = Bvh::build(&mesh);
    let map = [0, 0, u32::MAX, u32::MAX];
    for watertight in [false, true] {
        tree.set_watertight(watertight);
        tree.set_opacity_micro_maps(&map, 8);
        let mut ray = Ray::new([0.25, 0.25, 1.], [0., 0., -1.], FAR);
        tree.intersect(&mut ray);
        assert_eq!((ray.hit.t, ray.hit.prim), (2., 1));
        assert!(!tree.is_occluded(&ray));
        let edge = Ray::new([0.5, 0.5, -0.5], [0., 0., -1.], FAR);
        assert!(!tree.is_occluded(&edge));
        tree.set_opacity_micro_maps(&[], 0);
        assert!(tree.is_occluded(&edge));
    }
}

#[test]
fn checked_strides_allow_unaligned_xyz_without_tail_padding() {
    use tinybvh_rust::{BuildOptions, VertexSlice};
    let mut bytes = vec![7];
    for p in FACE {
        for x in p {
            bytes.extend(x.to_ne_bytes());
        }
        bytes.push(5);
    }
    let records = &bytes[1..bytes.len() - 1];
    let view = VertexSlice::new(records, 3, 13).unwrap();
    assert!(VertexSlice::new(records, 3, 14).is_none());
    assert!(VertexSlice::new(records, 3, 11).is_none());
    assert!(VertexSlice::new(records, usize::MAX, 13).is_none());
    let tree = Bvh::build_strided(view, None, BuildOptions::default());
    assert!(tree.is_occluded(&Ray::new([0.125, 0.25, 1.], [0., 0., -1.], FAR)));
}

// Uneven ranges cut across sibling pairs and descendants. Repeat after a
// second deformation so stale child bounds cannot pass by coincidence.
#[test]
fn refit_across_worker_boundaries() {
    macro_rules! check {
        ($module:path,$f:ty) => {{
            use $module as api;
            let mesh: Vec<api::Triangle> = (0..32771usize)
                .map(|i| {
                    let x = (i * 739 % 1009) as $f;
                    let y = (i / 1009) as $f;
                    [[x, y, -0.0], [x + 0.5, y, 0.], [x, y + 0.5, -0.0]]
                })
                .collect();
            let moved: Vec<_> = mesh
                .iter()
                .enumerate()
                .map(|(i, t)| t.map(|[x, y, _]| [x + 2., y - 1., (i % 71) as $f]))
                .collect();
            let mut reference = api::Bvh::build_quick(&mesh);
            let mut parallel = api::Bvh::build_quick(&mesh);
            for threads in [2, 3, 4, 0] {
                for scene in [&moved, &mesh] {
                    reference.refit_with_threads(scene, 1);
                    parallel.refit_with_threads(scene, threads);
                    assert_eq!(parallel.primitive_indices(), reference.primitive_indices());
                    for (a, b) in reference.nodes().iter().zip(parallel.nodes()) {
                        assert_eq!((a.left_first, a.tri_count), (b.left_first, b.tri_count));
                        assert_eq!(a.min.map(<$f>::to_bits), b.min.map(<$f>::to_bits));
                        assert_eq!(a.max.map(<$f>::to_bits), b.max.map(<$f>::to_bits));
                    }
                }
            }
        }};
    }
    check!(tinybvh_rust, f32);
    check!(tinybvh_rust::double, f64);
}

#[test]
fn arm_builders_keep_shared_vertex_ids_and_ignore_attributes() {
    const N: u32 = 80;
    let vertices: Vec<_> = (0..=N)
        .flat_map(|y| (0..=N).map(move |x| [x as f32, y as f32, if y == 0 { -0. } else { 0. }]))
        .collect();
    let faces: Vec<_> = (0..N)
        .flat_map(|y| {
            (0..N).flat_map(move |x| {
                let k = x + (N + 1) * y;
                [[k, k + 1, k + N + 1], [k + 1, k + N + 2, k + N + 1]]
            })
        })
        .collect();
    let soup: Vec<_> = faces
        .iter()
        .map(|f| f.map(|j| vertices[j as usize]))
        .collect();
    let mut records = Vec::new();
    for v in &vertices {
        for x in v {
            records.extend(x.to_ne_bytes())
        }
        records.extend([0xff; 20]);
    }
    let view = tinybvh_rust::VertexSlice::new(&records, vertices.len(), 32).unwrap();
    for (plain, indexed, strided) in [
        (
            Bvh::build_neon(&soup, 1, false),
            Bvh::build_neon_indexed(&vertices, &faces, 4, false),
            Bvh::build_neon_strided(view, Some(&faces), 4, false),
        ),
        (
            Bvh::build_bonsai(&soup, 1, false),
            Bvh::build_bonsai_indexed(&vertices, &faces, 4, false),
            Bvh::build_bonsai_strided(view, Some(&faces), 4, false),
        ),
    ] {
        for tree in [indexed, strided] {
            assert!(tree.is_indexed());
            assert_eq!(tree.nodes(), plain.nodes());
            assert_eq!(tree.primitive_indices(), plain.primitive_indices());
            let mut ray = Ray::new([17.75, 6.75, 5.], [0., 0., -1.], FAR);
            tree.intersect(&mut ray);
            assert_eq!(ray.hit.prim, 2 * (6 * N + 17) + 1);
        }
    }
}

// Repeated triangles make some leaves exceed the target while isolated
// triangles merge. Exercise partitions cutting through sibling pairs.
#[test]
fn fit_and_compact_cross_worker_boundaries() {
    macro_rules! test_width {
        ($api:path,$f:ty) => {{
            use $api as b;
            let mesh: Vec<b::Triangle> = (0..35003)
                .map(|i| {
                    let j = (i * 3711) % 35003;
                    let x = (if j % 31 < 12 { j / 31 * 31 } else { j }) as $f;
                    [[x, 0., -0.], [x + 0.5, 1., 0.], [x, 1., -0.]]
                })
                .collect();
            let build = |threads, compact| {
                let mut t = b::Bvh::build_with_threads(&mesh, 1);
                let original = t.nodes().len();
                t.fit_leaves_with_threads(3, threads);
                assert!(t.nodes().len() > original);
                assert!(t.node_count() as usize + 1 < t.nodes().len());
                if compact {
                    t.compact_with_threads(threads);
                    assert_eq!(t.node_count() as usize + 1, t.nodes().len());
                }
                let mut data = Vec::new();
                t.save(&mut data, false).unwrap();
                let loaded = b::Bvh::load_with_mesh(&data, &mesh).unwrap();
                assert_eq!(loaded.nodes(), t.nodes());
                let mut ids = t.primitive_indices().to_vec();
                ids.sort_unstable();
                assert!(ids.iter().enumerate().all(|(i, &v)| v as usize == i));
                data
            };
            for compact in [false, true] {
                let serial = build(1, compact);
                for threads in [2, 3, 7] {
                    let parallel = build(threads, compact);
                    assert!(serial == parallel, "threads={threads} compact={compact}");
                }
            }
        }};
    }
    test_width!(tinybvh_rust, f32);
    test_width!(tinybvh_rust::double, f64);
}

// Upstream rejects fits beyond allocatedNodes. A Rust tree can grow while
// preserving every detached pair, including pairs made in an earlier fit.
#[test]
fn repeated_fitting_keeps_detached_chains_loadable() {
    macro_rules! check {
        ($api:path, $f:ty) => {{
            use $api as b;
            let mesh: Vec<b::Triangle> = (0..64)
                .map(|i| {
                    let x = i as $f;
                    [[x, 0., 0.], [x + 0.5, 0., 0.], [x, 1., 0.]]
                })
                .collect();
            let mut tree = b::Bvh::build_quick(&mesh);
            for limit in [8, 3, 4, 1] {
                tree.fit_leaves(limit);
                let mut data = Vec::new();
                tree.save(&mut data, false).unwrap();
                let restored = b::Bvh::load_with_mesh(&data, &mesh).unwrap();
                assert_eq!(restored.nodes(), tree.nodes());
                assert_eq!(restored.primitive_indices(), tree.primitive_indices());
                tree = restored;
            }
            assert!(tree.nodes().len() > 2 * mesh.len());
            tree.compact();
            assert_eq!(tree.nodes().len(), 2 * mesh.len());
            assert_eq!(tree.leaf_count() as usize, mesh.len());
            let mut ids = tree.primitive_indices().to_vec();
            ids.sort_unstable();
            assert!(ids.iter().enumerate().all(|(i, &v)| v as usize == i));
        }};
    }
    check!(tinybvh_rust, f32);
    check!(tinybvh_rust::double, f64);
}

#[test]
fn double_precision_runtime_spatial_bins() {
    use tinybvh_rust::{double::Bvh, BuildSettings, HqOptions, SimdBuilder};
    let mesh: Vec<_> = (0..73)
        .map(|i| {
            FACE.map(|[x, y, _]| {
                [
                    f64::from(x) + f64::from(i * 7 % 23),
                    f64::from(y) + f64::from(i * 13 % 29),
                    f64::from(i * 17 % 11),
                ]
            })
        })
        .collect();
    let build = |hq_bins, hq_odd_even| {
        Bvh::build_configured(
            &mesh,
            BuildSettings {
                use_spatial_splits: true,
                simd: Some(SimdBuilder::Neon),
                threads: 1,
                hq_bins,
                hq_odd_even,
                ..Default::default()
            },
        )
    };
    let options = HqOptions {
        threads: 1,
        ..Default::default()
    };
    for (bins, alternate, expected) in [
        (2, false, Bvh::build_hq_binned::<2, 2>(&mesh, options)),
        (13, true, Bvh::build_hq_binned::<13, 14>(&mesh, options)),
        (127, true, Bvh::build_hq_binned::<127, 128>(&mesh, options)),
        (128, false, Bvh::build_hq_binned::<128, 128>(&mesh, options)),
        (128, true, Bvh::build_hq_binned::<128, 129>(&mesh, options)),
        (257, false, Bvh::build_hq_binned::<257, 257>(&mesh, options)),
    ] {
        let tree = build(bins, alternate);
        assert_eq!(tree.nodes(), expected.nodes());
        assert_eq!(tree.primitive_indices(), expected.primitive_indices());
    }
    for (bins, alternate) in [(1, false), (u32::MAX / 96, false), (u32::MAX, true)] {
        assert!(std::panic::catch_unwind(|| build(bins, alternate)).is_err());
    }
}

#[test]
fn weights_change_the_split_and_truncate_only_after_traversal() {
    use tinybvh_rust::{BuildSettings, SahCosts, VerboseBvh};
    let faces = [FACE, FACE.map(|[x, y, z]| [x + 10., y, z])];
    let build = |traversal, intersection, keep_splitting| {
        Bvh::build_configured(
            &faces,
            BuildSettings {
                simd: None,
                keep_splitting,
                costs: SahCosts {
                    traversal,
                    intersection,
                },
                ..Default::default()
            },
        )
    };
    let split = build(0.75, 2.25, false);
    let leaf = build(6.25, 0.625, false);
    assert_eq!(split.node_count(), 3);
    assert_eq!(leaf.node_count(), 1);
    let mut a = Ray::new([0.25, 0.25, 1.], [0., 0., -1.], FAR);
    let mut b = a;
    assert_eq!(split.intersect(&mut a), 3); // 2 * 0.75 + 2.25
    assert_eq!(leaf.intersect(&mut b), 7); // 6.25 + 2 * 0.625
    assert_eq!(a, b);
    let mut forced = build(6.25, 0.625, true);
    assert_eq!(forced.node_count(), 3);
    let mut fresh = VerboseBvh::from_bvh(&forced);
    assert_eq!(fresh.costs(), SahCosts::default());
    fresh.merge_leaves(2);
    assert_eq!(fresh.to_bvh().nodes(), split.nodes());

    let mut verbose = VerboseBvh::from_bvh_with_costs(&forced, forced.costs());
    verbose.merge_leaves(2);
    forced.merge_leaves(2);
    assert_eq!(forced.nodes(), leaf.nodes());
    assert_eq!(verbose.to_bvh().nodes(), leaf.nodes());
    assert_eq!(verbose.sah_cost(0), leaf.sah_cost());
    assert_eq!(forced.costs(), leaf.costs());
}

// All sign combinations must retain TinyBVH's right operand on equal
// bounds. With one primitive the last vertex determines both zero signs.
#[test]
fn singleton_refit_ties_and_sentinels() {
    macro_rules! check {
        ($module:path,$f:ty) => {{
            use $module as api;
            let original = [[[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]]];
            for mask in 0..8 {
                let mut bvh = api::Bvh::build_quick(&original);
                let tri: api::Triangle = std::array::from_fn(|i| {
                    let zero = if mask & (1 << i) == 0 { 0. } else { -0. };
                    [zero, api::FAR, -api::FAR]
                });
                let mesh = [tri];
                bvh.refit_with_threads(&mesh, 1);
                let root = &bvh.nodes()[0];
                assert_eq!(root.min.map(<$f>::to_bits), tri[2].map(<$f>::to_bits));
                assert_eq!(root.max.map(<$f>::to_bits), tri[2].map(<$f>::to_bits));
                assert_eq!((root.left_first, root.tri_count), (0, 1));
            }
        }};
    }
    check!(tinybvh_rust, f32);
    check!(tinybvh_rust::double, f64);
}

#[test]
fn every_refitted_fragment_encloses_the_whole_moved_triangle() {
    macro_rules! check {
        ($module:path, $f:ty) => {{
            use $module as api;
            let mesh: Vec<api::Triangle> = (0..37)
                .map(|i| {
                    let x = (2 * i) as $f;
                    [[x, 0., 0.], [x + 1.5, 0., 0.], [x, 1., 0.]]
                })
                .collect();
            let moved: Vec<_> = mesh
                .iter()
                .rev()
                .enumerate()
                .map(|(i, t)| t.map(|[x, y, _]| [x, y, (i % 5) as $f]))
                .collect();
            let mut tree = api::Bvh::build_presplit(
                &mesh,
                tinybvh_rust::PresplitOptions {
                    full_sweep: true,
                    post_pass: false,
                    factor: 1.5,
                    ..Default::default()
                },
            );
            let ids = tree.primitive_indices().to_vec();
            assert!(ids.len() > mesh.len());
            tree.refit(&moved);
            assert_eq!(tree.primitive_indices(), ids);
            let mut counts = vec![0; mesh.len()];
            for leaf in tree.nodes().iter().filter(|n| n.is_leaf()) {
                let first = leaf.left_first as usize;
                for &id in &ids[first..first + leaf.tri_count as usize] {
                    counts[id as usize] += 1;
                    for vertex in moved[id as usize] {
                        for (axis, coordinate) in vertex.into_iter().enumerate() {
                            assert!((leaf.min[axis]..=leaf.max[axis]).contains(&coordinate));
                        }
                    }
                }
            }
            assert!(counts.iter().all(|&n| n > 0));
            assert!(counts.iter().any(|&n| n > 1));
            for (id, triangle) in moved.iter().enumerate() {
                let [x, _, z] = triangle[0];
                let mut ray = api::Ray::new([x + 0.25, 0.25, 8.], [0., 0., -1.], 10.);
                tree.intersect(&mut ray);
                assert_eq!(ray.hit.prim as usize, id);
                assert_eq!(ray.hit.t, 8. - z);
            }
        }};
    }
    check!(tinybvh_rust, f32);
    check!(tinybvh_rust::double, f64);
}
