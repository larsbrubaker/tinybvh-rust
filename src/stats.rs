use super::{sah, Bvh, Float, Index, Node};

impl Node {
    /// TinyBVH's half surface area (xy + yz + zx).
    pub fn surface_area(&self) -> Float {
        sah::area(*self)
    }
}

// Both upstream BuildFromBounds and triangle Build use the same node walk.
macro_rules! binary_stats {
    () => {
        /// Number of active nodes, excluding the reserved second slot.
        pub fn node_count(&self) -> Index {
            let mut count = 0;
            self.preorder(0, |_, _, _| count += 1);
            count
        }
        pub fn leaf_count(&self) -> Index {
            let mut count = 0;
            self.preorder(0, |_, n, _| count += n.is_leaf() as Index);
            count
        }
        pub fn collect_nodes(&self, root: Index) -> Vec<Index> {
            let mut ids = Vec::new();
            self.preorder(root, |i, _, _| ids.push(i as Index));
            ids
        }
        /// Write reachable node IDs in preorder into a caller-provided buffer.
        /// Returns the number written. Like CollectNodes, panics if the buffer
        /// is too small for the subtree.
        pub fn collect_nodes_into(&self, root: Index, output: &mut [Index]) -> usize {
            let mut count = 0;
            self.preorder(root, |i, _, _| {
                output[count] = i as Index;
                count += 1;
            });
            count
        }
        pub fn subtree_primitive_count(&self, root: Index) -> Index {
            let mut count = 0;
            self.preorder(root, |_, n, _| count += n.tri_count);
            count
        }
        fn preorder(&self, root: Index, f: impl FnMut(usize, &Node, u32)) {
            self.try_preorder(root, false, f)
                .expect("growable preorder stack");
        }
        fn try_preorder(
            &self,
            root: Index,
            bounded: bool,
            mut f: impl FnMut(usize, &Node, u32),
        ) -> Result<(), crate::convert_tasks::TooDeep> {
            assert_ne!(root, 1, "reserved slot");
            let mut stack = vec![(usize::try_from(root).unwrap(), 0u32)];
            while let Some((i, d)) = stack.pop() {
                let n = &self.nodes()[i];
                f(i, n, d);
                if !n.is_leaf() {
                    let j = n.left_first as usize;
                    if !crate::convert_tasks::push_children(
                        &mut stack,
                        (j, d + 1),
                        (j + 1, d + 1),
                        bounded,
                    ) {
                        return Err(crate::convert_tasks::TooDeep);
                    }
                }
            }
            Ok(())
        }
        /// Maximum depth with a root depth of zero.
        pub fn depth(&self) -> u32 {
            let mut deepest = 0;
            self.preorder(0, |_, _, d| deepest = deepest.max(d));
            deepest
        }
        /// Configured traversal and intersection weights, accumulated in double
        /// precision in the same pre-order as BVH::SAHCost.
        pub fn sah_cost(&self) -> Float {
            self.subtree_sah_cost(0)
        }
        /// TinyBVH only normalizes at the root of a nontrivial hierarchy.
        pub fn subtree_sah_cost(&self, index: Index) -> Float {
            self.try_sah_cost(index, false).expect("growable SAH stack")
        }
        fn try_sah_cost(
            &self,
            index: Index,
            bounded: bool,
        ) -> Result<Float, crate::convert_tasks::TooDeep> {
            assert_ne!(index, 1, "reserved slot");
            let root = &self.nodes()[usize::try_from(index).unwrap()];
            let area = root.surface_area();
            if root.is_leaf() {
                return Ok(self.costs().intersection as Float * area * root.tri_count as Float);
            }
            // The C protocol can report overflow even on a zero-area root.
            if !bounded && index == 0 && area <= 0. {
                return Ok(0.);
            }
            let mut sum = 0.;
            self.try_preorder(index, bounded, |_, n, _| {
                sum += self.costs().weight(n.tri_count) * n.surface_area() as f64
            })?;
            Ok(if index != 0 {
                sum as Float
            } else if area > 0. {
                (sum / area as f64) as Float
            } else {
                0.
            })
        }
    };
}
impl Bvh<'_> {
    binary_stats!();
    pub(crate) fn protocol_sah_cost(&self) -> Result<Float, crate::convert_tasks::TooDeep> {
        self.try_sah_cost(0, true)
    }
    pub fn primitive_count(&self) -> Index {
        if self.spatial {
            return self.subtree_primitive_count(0);
        }
        if self.nodes[0].is_leaf() {
            self.nodes[0].tri_count
        } else {
            self.indices.len() as Index
        }
    }
}

impl super::BoundsBvh {
    binary_stats!();
}
