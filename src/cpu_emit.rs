// BVH4_CPU::EmitNode and BVH8_CPU::EmitNode.
use super::{
    leaf, write, Bvh, CacheLine, CpuBvh, Float, Geometry, Index, WideNode, EMPTY, FAR, LEAF_LINES,
    MASK, S,
};

impl<const M: usize> CpuBvh<'_, M> {
    /// Write one wide node and its immediate leaf children into caller-owned
    /// cache lines. A leaf ID is a no-op. The node and interior child addresses
    /// are absolute indices in `base`. BVH8 fills unused child slots with the
    /// caller's null leaf address. BVH4 ignores `null_leaf_block`.
    ///
    /// Use [super::Mbvh::for_cpu_layout] and the same binary tree to supply
    /// the leaf permutation and triangles. Initialize the output to zero for
    /// deterministic padding. Direct emission leaves Tri4 padding untouched.
    ///
    /// # Panics
    /// Panics on an unsupported width, invalid node, leaf range, unencodable
    /// address, insufficient output space or missing triangle geometry.
    pub fn emit_node(
        out: &mut [CacheLine],
        tree: &Bvh<'_>,
        nodes: &[WideNode<M>],
        base: &[u32],
        null_leaf_block: u32,
        id: Index,
    ) {
        assert!(matches!(M, 4 | 8));
        let id = usize::try_from(id).expect("node index exceeds address space");
        let node = &nodes[id];
        if node.is_leaf() {
            return;
        }
        // Check the entire write span before touching the caller's buffer.
        let mut leaves = 0;
        let mut occupied = 0;
        for &child in &node.child {
            if child == 0 {
                continue;
            }
            occupied += 1;
            let index = usize::try_from(child).expect("child index exceeds address space");
            let c = &nodes[index];
            if c.is_leaf() {
                assert!(c.tri_count <= 4, "CPU leaves hold at most four triangles");
                let start =
                    usize::try_from(c.first_tri).expect("leaf offset exceeds address space");
                assert!(
                    start <= tree.indices.len()
                        && c.tri_count as usize <= tree.indices.len() - start,
                    "invalid leaf span"
                );
                leaves += 1;
            } else {
                assert!(base[index] <= MASK, "invalid child address");
            }
        }
        if leaves > 0 {
            assert!(
                !matches!(
                    tree.geometry.view(),
                    Geometry::Custom(..) | Geometry::Instances(_)
                ),
                "expected triangle geometry"
            );
        }
        if M == 8 && occupied < M {
            assert!(null_leaf_block <= MASK, "invalid null leaf address");
        }
        let start = base[id];
        let end = crate::block_offsets::emission_end(
            start,
            Self::NODE_LINES as u32,
            LEAF_LINES as u32,
            leaves,
        )
        .expect("node exceeds CPU block address range");
        Self::emit::<true>(
            &mut out[start as usize..end as usize],
            id,
            base,
            null_leaf_block,
            nodes,
            tree,
        );
    }

    // The complete packer partitions the output among workers, so this
    // slice starts at the node while references still use global offsets.
    pub(super) fn emit<const DIRECT: bool>(
        out: &mut [CacheLine],
        id: usize,
        base: &[u32],
        null_leaf_block: u32,
        nodes: &[WideNode<M>],
        tree: &Bvh<'_>,
    ) {
        let node = &nodes[id];
        if M == 4 {
            // Gather each child once and sort all eight octants with the
            // reference's five compare-exchanges, preserving the lane bits.
            let mut keys = [[0i32; 8]; 4];
            for (i, row) in keys.iter_mut().enumerate() {
                let j = node.child[i] as usize;
                if j == 0 {
                    row.fill(((1e30f32.to_bits() & !3) | i as u32) as i32);
                    continue;
                }
                let child = &nodes[j];
                for (oct, key) in row.iter_mut().enumerate() {
                    let p = |k: usize| {
                        if oct & (1 << k) != 0 {
                            child.min[k]
                        } else {
                            -child.max[k]
                        }
                    };
                    // TinyBVH uses 32-bit sort keys even on double-precision trees.
                    let distance: Float = p(0) + p(1) + p(2);
                    let bits = (distance as f32).to_bits();
                    *key = crate::octant_sort::key(bits as i32, i as i32);
                }
            }
            let keys = crate::octant_sort::sort(keys);
            for (i, row) in keys.into_iter().enumerate() {
                let mut perm = 0u32;
                for (oct, k) in row.into_iter().enumerate() {
                    perm |= (crate::octant_sort::lane(k) as u32) << (2 * oct);
                }
                write(out, Self::CHILD + 16 + i * 4, perm.to_ne_bytes());
            }
        }
        // Four-way f32 fills its last line. Every other node has a half-line
        // of alignment padding or unused BVH8 words after its active fields.
        if M == 8 || S == 8 {
            out[Self::NODE_LINES - 1].0[32..].fill(0);
        }
        let mut cursor = Self::NODE_LINES;
        // The permutation above uses original lane numbers. EmitChildren
        // then packs occupied slots to the left, even for sparse input.
        // The whole-tree builder already produces contiguous children.
        let mut compact = [0; M];
        let children = if DIRECT {
            for (slot, id) in compact
                .iter_mut()
                .zip(node.child.iter().copied().filter(|&id| id != 0))
            {
                *slot = id;
            }
            &compact
        } else {
            &node.child
        };
        let geometry = tree.geometry.view();
        for (i, &index) in children.iter().enumerate() {
            let j = index as usize;
            let c = &nodes[j];
            let (lo, hi, addr) = if j == 0 {
                (
                    [FAR; 3],
                    [-FAR; 3],
                    if M == 4 {
                        EMPTY
                    } else {
                        crate::partition::cpu_leaf(null_leaf_block)
                    },
                )
            } else if c.is_leaf() {
                let addr = base[id] + cursor as u32;
                let leaf = &mut out[cursor..cursor + LEAF_LINES];
                cursor += LEAF_LINES;
                if !DIRECT && S == 4 {
                    leaf[LEAF_LINES - 1].0[32..].fill(0);
                }
                // Gather the four source triangles before transposing their
                // coordinates. Short leaves repeat the last occupied lane.
                let first = c.first_tri as usize;
                let count = c.tri_count as usize;
                let indices = tree.primitive_indices();
                let ids = std::array::from_fn(|lane| {
                    indices[crate::partition::leaf_slot(first, count, lane)]
                });
                let triangles = match geometry {
                    Geometry::Soup(mesh) => ids.map(|p| mesh[p as usize]),
                    _ => ids.map(|p| geometry.triangle(p)),
                };
                leaf::store_quad(leaf, triangles, ids);
                (c.min, c.max, crate::partition::cpu_leaf(addr))
            } else {
                (c.min, c.max, base[j])
            };
            for k in 0..3 {
                write(out, (2 * k * M + i) * S, lo[k].to_ne_bytes());
                write(out, ((2 * k + 1) * M + i) * S, hi[k].to_ne_bytes());
            }
            write(out, Self::CHILD + 4 * i, addr.to_ne_bytes());
        }
    }
}
