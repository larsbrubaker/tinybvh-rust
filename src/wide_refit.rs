use super::super::{
    geometry::Geometry,
    tree::{max, min},
    Triangle,
};
use super::{Bvh, Index, Mbvh, Node, WideNode, FAR};

impl<const M: usize> Mbvh<M> {
    /// Refit from the same binary tree after updating its geometry.
    /// The primitive permutation must still match the original conversion.
    pub fn refit(&mut self, tree: &Bvh<'_>) {
        self.refit_with_threads(tree, 0);
    }

    /// Update the same bounds as [Self::refit] with a worker limit.
    /// Zero selects the available native CPUs. One preserves the original
    /// reverse sweep. Geometry callbacks always run in the original order.
    pub fn refit_with_threads(&mut self, tree: &Bvh<'_>, threads: usize) {
        let geometry = tree.geometry.view();
        let indices = tree.primitive_indices();
        // Only leaves run in parallel. Keep enough work per scoped thread
        // to amortize startup and the handoff to the reverse parent pass.
        const GRAIN: usize = 16 * 1024;
        let workers =
            if self.nodes.len() < 2 * GRAIN || tree.has_custom_geometry() || tree.is_tlas() {
                1
            } else {
                crate::parallel::workers(threads).min(self.nodes.len() / GRAIN)
            };
        match geometry {
            Geometry::Soup(mesh) => self.refit_triangles(workers, indices, |id| mesh[id as usize]),
            Geometry::Indexed(vertices, faces) => self.refit_triangles(workers, indices, |id| {
                faces[id as usize].map(|i| {
                    vertices[usize::try_from(i).expect("vertex index exceeds address space")]
                })
            }),
            Geometry::Custom(..) | Geometry::Instances(_) => self.refit_leaves(workers, |n| {
                let start = n.first_tri as usize;
                let mut bounds = Node::empty();
                for &id in &indices[start..start + n.tri_count as usize] {
                    let f = geometry.fragment(id);
                    bounds.grow(f.min, f.max);
                }
                n.min = bounds.min;
                n.max = bounds.max;
            }),
            _ => self.refit_triangles(workers, indices, |id| geometry.triangle(id)),
        }
    }

    // Select the vertex source outside the inner loop. Unlike BVH2, MBVH
    // folds v0 and v1 first, then v2, then the running leaf bounds. Keep
    // the far sentinels even for a single triangle and preserve zero ties.
    fn refit_triangles(
        &mut self,
        workers: usize,
        indices: &[Index],
        triangle: impl Fn(Index) -> Triangle + Sync,
    ) {
        self.refit_leaves(workers, |n| {
            let start = n.first_tri as usize;
            if n.tri_count == 1 {
                let [a, b, c] = triangle(indices[start]);
                for k in 0..3 {
                    n.min[k] = min(FAR, min(min(a[k], b[k]), c[k]));
                    n.max[k] = max(-FAR, max(max(a[k], b[k]), c[k]));
                }
            } else {
                let mut bounds = Node::empty();
                for &id in &indices[start..start + n.tri_count as usize] {
                    let [a, b, c] = triangle(id);
                    for k in 0..3 {
                        bounds.min[k] = min(bounds.min[k], min(min(a[k], b[k]), c[k]));
                        bounds.max[k] = max(bounds.max[k], max(max(a[k], b[k]), c[k]));
                    }
                }
                n.min = bounds.min;
                n.max = bounds.max;
            }
        });
    }
    fn refit_leaves(&mut self, workers: usize, leaf: impl Fn(&mut WideNode<M>) + Sync) {
        let reduce = |nodes: &mut [WideNode<M>], i: usize| {
            let n = &nodes[i];
            // Both DecodeEmit paths append a parent's children consecutively
            // in slot order. Check the span once instead of gathering each ID.
            let start = n.child[0] as usize;
            let count = n.child_count as usize;
            let end = crate::decode_order::child_range(start, count, nodes.len())
                .expect("invalid wide child range");
            debug_assert!(n.child[..count]
                .iter()
                .enumerate()
                .all(|(slot, &id)| id as usize == start + slot));
            let (first, rest) = nodes[start..end].split_first().expect("empty branch");
            let mut bounds = Node {
                min: first.min,
                max: first.max,
                ..Default::default()
            };
            for c in rest {
                bounds.grow(c.min, c.max);
            }
            nodes[i].min = bounds.min;
            nodes[i].max = bounds.max;
        };
        if workers == 1 {
            for i in (0..self.nodes.len()).rev() {
                if self.nodes[i].is_leaf() {
                    leaf(&mut self.nodes[i]);
                } else {
                    reduce(&mut self.nodes, i);
                }
            }
            return;
        }
        // Breadth-first storage scatters siblings' descendants across
        // workers. Join all leaves before visiting interior nodes. Every
        // child has a higher ID, so reverse order resolves every dependency.
        let process = |base: usize, part: &mut [WideNode<M>]| {
            let mut parents = Vec::with_capacity(part.len() / M);
            for (i, n) in part.iter_mut().enumerate().rev() {
                if n.is_leaf() {
                    leaf(n);
                } else {
                    crate::refit_order::wide_defer(&mut parents, base, i);
                }
            }
            parents
        };
        for i in crate::parallel::reverse_chunks(&mut self.nodes, workers, process) {
            reduce(&mut self.nodes, i);
        }
    }
}
