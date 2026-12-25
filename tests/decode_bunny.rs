// End-to-end use of the public scratch arrays with a simple equal-slot plan.
// Reconstruct the expected binary frontier independently, by recursion.
macro_rules! cases {
    ($module:path, $float:ty, $index:ty) => {
        use $module as b;
        type Index = $index;

        fn frontier(source: &[b::Node], id: usize, slots: usize, out: &mut Vec<usize>) {
            let n = source[id];
            if n.is_leaf() || slots == 1 {
                out.push(id);
            } else {
                let l = n.left_first as usize;
                frontier(source, l, slots / 2, out);
                frontier(source, l + 1, slots - slots / 2, out);
            }
        }

        fn decode<const M: usize>(source: &[b::Node]) {
            let dist: Vec<_> = (0..source.len() * M)
                .map(|i| (i % M).div_ceil(2) as u8)
                .collect();
            let flags: Vec<_> = source
                .iter()
                .map(|n| if n.is_leaf() { 7 } else { 3 })
                .collect();
            let sub_first: Vec<_> = source.iter().map(|n| n.left_first).collect();
            let sub_count: Vec<_> = source.iter().map(|n| n.tri_count).collect();
            let d = b::WideDecode::<M> {
                source,
                dist: &dist,
                flags: &flags,
                sub_first: &sub_first,
                sub_count: &sub_count,
            };
            let empty = b::WideNode {
                min: [0.; 3],
                max: [0.; 3],
                child: [0; M],
                first_tri: 0,
                tri_count: 0,
                child_count: 0,
                reserved: [0; 3],
            };
            let mut nodes = vec![empty];
            let mut ids = vec![0];
            let mut first = Vec::new();
            let mut start = 0;
            while start < nodes.len() {
                let end = nodes.len();
                first.resize(end, 0);
                d.decode_count(start..end, &ids, &mut first);
                let mut next = end as Index;
                for count in &mut first[start..] {
                    next += std::mem::replace(count, next);
                }
                assert!(next as usize <= source.len());
                nodes.resize(next as usize, empty);
                ids.resize(next as usize, Index::MAX);
                d.decode_write(start..end, &first, &mut ids, &mut nodes);
                start = end;
            }
            let mut expected = vec![0];
            let mut terminals = Vec::new();
            let mut leaves = 0;
            for (i, n) in nodes.iter().enumerate() {
                let id = expected[i];
                let src: b::Node = source[id];
                assert_eq!(n.min.map(<$float>::to_bits), src.min.map(<$float>::to_bits));
                assert_eq!(n.max.map(<$float>::to_bits), src.max.map(<$float>::to_bits));
                if src.is_leaf() {
                    leaves += 1;
                    assert_eq!(ids[i], Index::MAX);
                    assert_eq!((n.first_tri, n.tri_count), (src.left_first, src.tri_count));
                    assert_eq!(n.child_count, 0);
                } else {
                    assert_eq!(ids[i], id as Index);
                    terminals.clear();
                    frontier(source, id, M, &mut terminals);
                    assert_eq!(n.child_count as usize, terminals.len());
                    for (slot, &child) in terminals.iter().enumerate() {
                        assert_eq!(n.child[slot] as usize, expected.len());
                        expected.push(child);
                    }
                }
                assert!(n.child[n.child_count as usize..].iter().all(|&id| id == 0));
            }
            assert_eq!(expected.len(), nodes.len());
            assert_eq!(
                leaves,
                source
                    .iter()
                    .enumerate()
                    .filter(|(i, n)| *i != 1 && n.is_leaf())
                    .count()
            );
        }

        #[test]
        fn decode_bunny_by_level() {
            let data = std::fs::read("cpp-reference/testdata/bunny.bin").unwrap();
            let mesh: Vec<b::Triangle> = data[4..]
                .chunks_exact(48)
                .map(|v| {
                    std::array::from_fn(|j| {
                        std::array::from_fn(|k| {
                            let pos = j * 16 + k * 4;
                            f32::from_le_bytes(v[pos..pos + 4].try_into().unwrap()) as $float
                        })
                    })
                })
                .collect();
            assert_eq!(mesh.len(), 69_630);
            let bvh = b::Bvh::build_quick_with_threads(&mesh, 1);
            decode::<4>(bvh.nodes());
            decode::<8>(bvh.nodes());
        }
    };
}
mod single {
    cases!(tinybvh_rust, f32, u32);
}
mod double {
    cases!(tinybvh_rust::double, f64, u64);
}
