use tinybvh_rust::{self as single, double, SahCosts};

macro_rules! cases {
    ($module:ident, $float:ty, $index:ty) => {
        #[test]
        fn $module() {
            use $module::{Bvh, Node, Ray, FAR};
            let triangle = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
            let mut mesh = [triangle; 2];
            for p in &mut mesh[0] {
                p[2] = 2.;
            }
            let leaf = Node {
                min: [0.; 3],
                max: [1., 1., 0.],
                left_first: 0,
                tri_count: 1,
            };
            let other = Node {
                min: [0., 0., 2.],
                max: [1., 1., 2.],
                left_first: 1,
                tri_count: 1,
            };
            let root = Node {
                max: other.max,
                left_first: 2,
                tri_count: 0,
                ..leaf
            };
            let nodes = [root, Node::default(), leaf, other];
            let costs = SahCosts {
                traversal: 1.2,
                intersection: 1.,
            };
            let load = |v: &[Node], ids: &[$index]| {
                Bvh::from_ordered_nodes(&mesh, v.to_vec(), ids.to_vec(), costs)
            };
            let mut halves = [leaf, Node::default(), leaf, leaf];
            halves[0].tri_count = 0;
            halves[0].left_first = 2;
            halves[2].max[0] = 0.5;
            halves[3].min[0] = 0.5;
            halves[3].left_first = 1;
            let split = |v: &[Node], ids: &[$index]| {
                Bvh::from_ordered_spatial_nodes(&mesh[1..], v.to_vec(), ids.to_vec(), costs)
            };
            let clipped = split(&halves, &[0, 0]).unwrap();
            assert!(!clipped.is_refittable());
            for x in [0.125, 0.5, 0.75] {
                let mut ray = Ray::new([x, 0.1, -1.], [0., 0., 1.], FAR);
                clipped.intersect(&mut ray);
                assert_eq!((ray.hit.t, ray.hit.prim), (1., 0));
            }
            assert!(split(&halves, &[0, 0, 0]).is_err());
            assert!(split(&halves, &[0, 1]).is_err());
            assert!(
                Bvh::from_ordered_spatial_nodes(&mesh, halves.to_vec(), vec![0, 0], costs).is_err()
            );
            assert!(
                Bvh::from_ordered_nodes(&mesh[1..], halves.to_vec(), vec![0, 0], costs).is_err()
            );
            halves[2].max[0] = -1.;
            assert!(split(&halves, &[0, 0]).is_err());
            let mut tree = load(&nodes, &[1, 0]).unwrap();
            assert_eq!(tree.costs(), costs);
            let mut ray = Ray::new([0.25, 0.25, -1.], [0., 0., 1.], FAR);
            tree.intersect(&mut ray);
            assert_eq!((ray.hit.t, ray.hit.prim), (1., 1));
            tree.fit_leaves(2);
            let mut restored = load(tree.nodes(), tree.primitive_indices()).unwrap();
            assert_eq!(restored.node_count(), 1);
            restored.compact();
            restored.split_leaves(1);
            restored.refit(&mesh);
            assert_eq!(restored.node_count(), 3);

            for n in 0..nodes.len() {
                assert!(load(&nodes[..n], &[1, 0]).is_err());
            }
            for ids in [
                vec![],
                vec![0],
                vec![0, 0],
                vec![0, 1],
                vec![1, 2],
                vec![1, 0, 1],
            ] {
                assert!(load(&nodes, &ids).is_err());
            }
            for index in [0, 1, 3, 4, <$index>::MAX] {
                let mut bad = nodes;
                bad[0].left_first = index;
                assert!(load(&bad, &[1, 0]).is_err());
            }
            let mut reversed = nodes;
            reversed.swap(2, 3);
            assert!(load(&reversed, &[1, 0]).is_err());
            for x in [0.9, <$float>::INFINITY, <$float>::NAN] {
                let mut bad = nodes;
                bad[0].max[0] = x;
                assert!(load(&bad, &[1, 0]).is_err());
            }
            let mut bad = nodes;
            bad[3].tri_count = <$index>::MAX;
            assert!(load(&bad, &[1, 0]).is_err());
        }
    };
}
cases!(single, f32, u32);
cases!(double, f64, u64);
