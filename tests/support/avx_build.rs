use super::Records;
use tinybvh_rust::{Bvh, Vec3, VertexSlice};

pub(super) fn compare(input: &mut Records<'_>, verts: &[Vec3], indices: &[u32]) {
    let faces = (!indices.is_empty()).then_some(indices.as_chunks::<3>().0);
    let mut bytes = Vec::with_capacity(verts.len() * 32);
    for point in verts {
        for x in point {
            bytes.extend(x.to_ne_bytes())
        }
        bytes.extend([0xff; 20]);
    }
    for force in [false, true] {
        for strided in [false, true] {
            let tree = if strided {
                let view = VertexSlice::new(&bytes, verts.len(), 32).unwrap();
                Bvh::build_avx_strided(view, faces, 4, force)
            } else if let Some(f) = faces {
                Bvh::build_avx_indexed(verts, f, 1, force)
            } else {
                Bvh::build_avx(verts.as_chunks::<3>().0, 1, force)
            };
            let count = input.count();
            assert_eq!(
                tree.nodes().len(),
                count,
                "AVX force {force} strided {strided}"
            );
            for (i, n) in tree.nodes().iter().enumerate() {
                if i == 1 {
                    continue;
                }
                let [a, b, c] = n.min.map(f32::to_bits);
                let [x, y, z] = n.max.map(f32::to_bits);
                assert_eq!(
                    [a, b, c, n.left_first, x, y, z, n.tri_count],
                    std::array::from_fn(|_| u32::from_ne_bytes(input.take())),
                    "AVX node {i} force {force} strided {strided}"
                );
            }
            for (i, &id) in tree.primitive_indices().iter().enumerate() {
                assert_eq!(
                    id as usize,
                    input.count(),
                    "AVX primitive {i} force {force} strided {strided}"
                );
            }
        }
    }
}

#[test]
fn avx_partition_keeps_worker_order() {
    let tris: Vec<_> = (0..8192)
        .map(|i| {
            let x = ((i * 2371) % 8192) as f32;
            [[x, 0., 0.], [x, 1., 0.], [x, 0., 1.]]
        })
        .collect();
    let a = Bvh::build_avx(&tris, 1, false);
    let b = Bvh::build_avx(&tris, 4, false);
    assert_eq!(a.nodes(), b.nodes());
    assert_eq!(a.primitive_indices(), b.primitive_indices());
    assert_eq!(a.primitive_indices().len(), 8192);
}
