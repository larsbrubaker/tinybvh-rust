use super::{Geometry, Index, Node, Triangle, VerboseBvh, VerboseNode};
use crate::refit_order::{leaf_ids, ready, verbose_parent};

#[inline]
fn leaf_bounds(node: &VerboseNode, geometry: Geometry<'_>, indices: &[Index]) -> Node {
    let mut bounds = Node::empty();
    for &id in leaf_ids(indices, node.first_tri as usize, node.tri_count as usize) {
        for p in geometry.triangle(id) {
            bounds.grow(p, p);
        }
    }
    bounds
}

#[inline]
fn leaf(node: &mut VerboseNode, geometry: Geometry<'_>, indices: &[Index]) {
    let bounds = leaf_bounds(node, geometry, indices);
    node.min = bounds.min;
    node.max = bounds.max;
}

#[inline]
fn child_bounds(nodes: &[VerboseNode], i: usize, base: usize) -> Node {
    let left = &nodes[nodes[i].left as usize - base];
    let right = &nodes[nodes[i].right as usize - base];
    let mut bounds = Node {
        min: left.min,
        max: left.max,
        ..Node::default()
    };
    bounds.grow(right.min, right.max);
    bounds
}

#[inline]
fn merge(nodes: &mut [VerboseNode], i: usize, base: usize) {
    let bounds = child_bounds(nodes, i, base);
    nodes[i].min = bounds.min;
    nodes[i].max = bounds.max;
}

// Compact pools normally have forward child links. Reinsertion can
// break this even if the source was ordered. Restart in topology order
// on the first back edge. Recomputing a bound is idempotent.
fn reverse(nodes: &mut [VerboseNode], mesh: &[Triangle], indices: &[Index]) -> bool {
    for i in (0..nodes.len()).rev() {
        if i == 1 {
            continue;
        }
        let node = &mut nodes[i];
        if node.tri_count == 0 {
            if node.left as usize <= i || node.right as usize <= i {
                return false;
            }
            merge(nodes, i, 0);
        } else {
            let mut bounds = Node::empty();
            for &id in leaf_ids(indices, node.first_tri as usize, node.tri_count as usize) {
                let [a, b, c] = mesh[id as usize];
                bounds.grow(a, a);
                bounds.grow(b, b);
                bounds.grow(c, c);
            }
            node.min = bounds.min;
            node.max = bounds.max;
        }
    }
    true
}

// A leaf or completed subtree reports to its parent once. Only the second
// arrival can merge, so both children are local during the worker phase.
// A report leaving the slice is replayed once after the workers join.
fn ascend(
    nodes: &mut [VerboseNode],
    seen: &mut [bool],
    base: usize,
    mut parent: Index,
) -> Option<Index> {
    while parent != Index::MAX {
        let Some(i) = verbose_parent(base, parent as usize, nodes.len()) else {
            return Some(parent);
        };
        if !ready(&mut seen[i]) {
            break;
        }
        merge(nodes, i, base);
        parent = nodes[i].parent;
    }
    None
}

impl<'a> VerboseBvh<'a> {
    /// Reproduce TinyBVH 1.9.2's `CheckFit` walk. It computes temporary
    /// bounds without comparing them to stored boxes or updating the tree.
    /// Interior nodes use their children's stored bounds. The C++ leaf path
    /// assumes non-indexed triangle triples. Use `skip_leaves` for other layouts.
    pub fn check_fit(&self, root: Index, skip_leaves: bool) {
        for i in self.preorder(root).into_iter().rev() {
            let node = &self.nodes[i];
            if !node.is_leaf() {
                child_bounds(&self.nodes, i, 0);
            } else if !skip_leaves {
                leaf_bounds(node, self.geometry.view(), &self.indices);
            }
        }
    }

    fn check_leaf_refit(&self) {
        assert!(self.refittable, "cannot refit spatial leaves");
        assert!(
            !self.is_over_indices(),
            "verbose refit requires non-indexed triangles"
        );
    }

    /// Refit a non-indexed tree when the upstream refittable flag permits it.
    /// Full-sweep presplits use whole triangles for all repeated references.
    pub fn refit(&mut self, mesh: &'a [Triangle]) {
        self.refit_with_threads(mesh, 0);
    }

    /// Refit edited topology. Zero uses available native CPUs, one runs serially.
    pub fn refit_with_threads(&mut self, mesh: &'a [Triangle], threads: usize) {
        self.check_leaf_refit();
        assert_eq!(mesh.len(), self.geometry.view().count());
        self.geometry = Geometry::Soup(mesh).into();
        self.refit_nodes(0, false, threads);
    }

    pub fn refit_subtree(&mut self, root: Index, skip_leaves: bool) {
        self.refit_subtree_with_threads(root, skip_leaves, 0);
    }

    /// Update only reachable nodes. Partial trees and pools with holes use
    /// serial postorder to avoid touching detached leaves or ancestors.
    pub fn refit_subtree_with_threads(&mut self, root: Index, skip_leaves: bool, threads: usize) {
        if !skip_leaves {
            self.check_leaf_refit();
        }
        self.refit_nodes(root, skip_leaves, threads);
    }

    fn refit_nodes(&mut self, root: Index, skip_leaves: bool, threads: usize) {
        let workers = if root != 0 || self.holes || self.nodes.len() < 8192 {
            1
        } else {
            crate::parallel::workers(threads).min(self.nodes.len() / 4096)
        };
        let geometry = self.geometry.view();
        let indices = &self.indices;
        if workers == 1 {
            if let Geometry::Soup(mesh) = geometry {
                if root == 0
                    && !self.holes
                    && !skip_leaves
                    && reverse(&mut self.nodes, mesh, indices)
                {
                    return;
                }
            }
            for i in self.preorder(root).into_iter().rev() {
                if !self.nodes[i].is_leaf() {
                    merge(&mut self.nodes, i, 0);
                } else if !skip_leaves {
                    leaf(&mut self.nodes[i], geometry, indices);
                }
            }
            return;
        }
        parallel(
            &mut self.nodes,
            workers,
            |_, _, _| {},
            |node| {
                if !skip_leaves {
                    leaf(node, geometry, indices);
                }
            },
        );
    }
}

// Workers finish their local topology edits before walking up from leaves.
// Any edge crossing a chunk boundary waits until all workers have joined.
pub(super) fn parallel(
    pool: &mut [VerboseNode],
    workers: usize,
    prepare: impl Fn(usize, usize, &mut [VerboseNode]) + Sync,
    update: impl Fn(&mut VerboseNode) + Sync,
) {
    let size = pool.len().div_ceil(workers);
    let mut seen = vec![false; pool.len()];
    let process = |(part, (nodes, flags)): (usize, (&mut [VerboseNode], &mut [bool]))| {
        let base = part * size;
        prepare(part, base, nodes);
        let mut deferred = Vec::new();
        for i in 0..nodes.len() {
            if base + i == 1 || !nodes[i].is_leaf() {
                continue;
            }
            update(&mut nodes[i]);
            if let Some(parent) = ascend(nodes, flags, base, nodes[i].parent) {
                deferred.push(parent);
            }
        }
        deferred
    };
    let reports = std::thread::scope(|scope| {
        let mut parts = pool.chunks_mut(size).zip(seen.chunks_mut(size)).enumerate();
        let first = parts.next().unwrap();
        let tasks: Vec<_> = parts.map(|p| scope.spawn(move || process(p))).collect();
        let mut reports = process(first);
        for task in tasks {
            reports.extend(task.join().unwrap());
        }
        reports
    });
    for parent in reports {
        let pending = ascend(pool, &mut seen, 0, parent);
        debug_assert!(pending.is_none());
    }
}

#[test]
fn skip_leaves_respects_edited_bounds_and_subtree_boundaries() {
    use super::{Bvh, Float};
    let mesh: Vec<_> = (0..16385)
        .map(|i| {
            let x = i as Float;
            [[x, 0., 0.], [x + 0.5, 0., 0.], [x, 1., 0.]]
        })
        .collect();
    let tree = Bvh::build_quick_with_threads(&mesh, 1);
    let mut verbose = VerboseBvh::from_bvh(&tree);
    let old_root = verbose.nodes[0];
    let left = old_root.left;
    let right = old_root.right;
    let right_before = verbose.nodes[right as usize];
    for n in verbose.nodes.iter_mut().filter(|n| n.is_leaf()) {
        n.max[2] = 7.;
    }
    verbose.refit_subtree_with_threads(left, true, 3);
    assert_eq!(verbose.nodes[left as usize].max[2], 7.);
    assert_eq!(verbose.nodes[right as usize], right_before);
    assert_eq!(verbose.nodes[0], old_root);
    verbose.refit_subtree_with_threads(0, true, 3);
    assert_eq!(verbose.nodes[0].max[2], 7.);
    assert_eq!(verbose.nodes[right as usize].max[2], 7.);
    // Append a detached leaf with an invalid span. Refit must never read it.
    verbose.holes = true;
    let detached = VerboseNode {
        first_tri: Index::MAX,
        tri_count: 1,
        ..Default::default()
    };
    verbose.nodes.push(detached);
    verbose.refit_with_threads(&mesh, 3);
    assert_eq!(verbose.nodes[0], old_root);
    assert_eq!(verbose.nodes.last(), Some(&detached));
}
