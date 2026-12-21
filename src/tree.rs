use super::{sah, Float, Index, Triangle, Vec3, FAR};
use crate::partition;
// Preserve operand selection for equal values (especially signed zero).
pub(super) fn min(a: Float, b: Float) -> Float {
    if a < b {
        a
    } else {
        b
    }
}
pub(super) fn max(a: Float, b: Float) -> Float {
    if a > b {
        a
    } else {
        b
    }
}

/// Binary node. For a leaf, left_first indexes the primitive permutation.
/// Otherwise it indexes two consecutive children.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Node {
    pub min: Vec3,
    pub left_first: Index,
    pub max: Vec3,
    pub tri_count: Index,
}

impl Node {
    pub fn is_leaf(&self) -> bool {
        self.tri_count > 0
    }
    pub(super) fn empty() -> Self {
        Self {
            min: [FAR; 3],
            max: [-FAR; 3],
            ..Self::default()
        }
    }
    pub(super) fn grow(&mut self, lo: Vec3, hi: Vec3) {
        for i in 0..3 {
            self.min[i] = min(self.min[i], lo[i]);
            self.max[i] = max(self.max[i], hi[i]);
        }
    }
}

/// Binary hierarchy borrowing an unindexed triangle mesh.
#[derive(Debug)]
pub struct Bvh<'a> {
    pub(super) triangles: &'a [Triangle],
    pub(super) nodes: Vec<Node>,
    pub(super) indices: Vec<Index>,
}

impl<'a> Bvh<'a> {
    /// Root at zero, unused slot at one, then sibling pairs.
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }
    /// Original triangle numbers in leaf order.
    pub fn primitive_indices(&self) -> &[Index] {
        &self.indices
    }

    /// TinyBVH BuildQuick with default split settings.
    ///
    /// # Panics
    /// Panics for empty meshes or vertex counts exceeding the index width.
    pub fn build_quick(triangles: &'a [Triangle]) -> Self {
        Self::build_quick_with_threads(triangles, 0)
    }

    /// Scalar Build with eight SAH bins and default costs.
    ///
    /// # Panics
    /// Panics for empty meshes or vertex counts exceeding the index width.
    pub fn build(triangles: &'a [Triangle]) -> Self {
        Self::build_with_threads(triangles, 0)
    }

    /// Use up to the requested number of native workers. Zero selects the
    /// available CPU count, one forces sequential execution.
    pub fn build_with_threads(triangles: &'a [Triangle], threads: usize) -> Self {
        Self::construct(triangles, true, threads)
    }
    /// Midpoint builder with the same worker policy as build_with_threads.
    pub fn build_quick_with_threads(triangles: &'a [Triangle], threads: usize) -> Self {
        Self::construct(triangles, false, threads)
    }
    fn construct(triangles: &'a [Triangle], sah: bool, threads: usize) -> Self {
        assert!(!triangles.is_empty() && triangles.len() <= Index::MAX as usize / 3);
        let n = triangles.len() as Index;
        let mut root = Node {
            tri_count: n,
            ..Node::empty()
        };
        let fragments: Vec<_> = triangles
            .iter()
            .map(|&[a, b, c]| {
                let mut f = Node {
                    min: a,
                    max: a,
                    ..Node::default()
                };
                f.grow(b, b);
                f.grow(c, c);
                root.grow(f.min, f.max);
                f
            })
            .collect();
        let mut nodes = vec![root, Node::default()];
        let mut indices: Vec<_> = (0..n).collect();
        let workers = if n < 5000 || (threads == 0 && n < 50000) {
            1
        } else {
            crate::parallel::workers(threads)
        };
        Builder {
            root,
            fragments: &fragments,
            sah,
        }
        .run(&mut nodes, 0, &mut indices, workers, 0);
        Self {
            triangles,
            nodes,
            indices,
        }
    }
}

struct Builder<'a> {
    root: Node,
    fragments: &'a [Node],
    sah: bool,
}

impl Builder<'_> {
    fn run(
        &self,
        nodes: &mut Vec<Node>,
        start: usize,
        indices: &mut [Index],
        workers: usize,
        deferred: usize,
    ) {
        let mut tasks = vec![start];
        let base = nodes[start].left_first;
        while let Some(i) = tasks.pop() {
            let node = nodes[i];
            let first = node.left_first;
            let end = first + node.tri_count;
            let (mut left, mut right, src) = if self.sah {
                let Some(split) = sah::split(
                    node,
                    self.root,
                    self.fragments,
                    &mut indices[(first - base) as usize..(end - base) as usize],
                ) else {
                    continue;
                };
                split
            } else {
                let [x, y, z]: Vec3 = std::array::from_fn(|k| node.max[k] - node.min[k]);
                // Even a y/z tie falls back to x in BuildQuick.
                let axis = if y > x && y > z {
                    1
                } else if z > x && z > y {
                    2
                } else {
                    0
                };
                let split = node.min[axis] + [x, y, z][axis] * 0.5;
                let (mut src, mut j) = (first, end);
                let (mut left, mut right) = (Node::empty(), Node::empty());
                while src < j {
                    let f = self.fragments[indices[(src - base) as usize] as usize];
                    if (f.min[axis] + f.max[axis]) * 0.5 < split {
                        left.grow(f.min, f.max);
                        src += 1;
                    } else {
                        right.grow(f.min, f.max);
                        j -= 1;
                        indices.swap((src - base) as usize, (j - base) as usize);
                    }
                }
                (left, right, src)
            };
            // Failed partitions still change the primitive order.
            let Some((l, r)) = partition::split_counts(first as u64, src as u64, end as u64) else {
                continue;
            };
            if deferred + tasks.len() == 128 {
                continue;
            }
            left.left_first = first;
            left.tri_count = l as Index;
            right.left_first = src;
            right.tri_count = r as Index;
            let child = nodes.len();
            nodes[i].left_first = child as Index;
            nodes[i].tri_count = 0;
            nodes.extend([left, right]);
            // Build disjoint primitive spans concurrently. A right subtree
            // uses private node numbers until the exact left size is known.
            // Rebase only branch links. Leaf offsets already use global IDs.
            if workers > 1 && i == start && node.tri_count >= 5000 {
                let (a, b) = indices.split_at_mut(l as usize);
                let (left_workers, right_workers) = partition::worker_split(workers);
                std::thread::scope(|scope| {
                    let task = scope.spawn(move || {
                        let mut part = vec![right];
                        self.run(&mut part, 0, b, right_workers, deferred);
                        part
                    });
                    self.run(nodes, child, a, left_workers, deferred + 1);
                    let mut part = task.join().unwrap();
                    let length = part.len();
                    for n in &mut part {
                        if !n.is_leaf() {
                            n.left_first =
                                partition::child_offset(nodes.len(), n.left_first as usize, length)
                                    as Index;
                        }
                    }
                    nodes[child + 1] = part[0];
                    nodes.extend_from_slice(&part[1..]);
                });
                return;
            }
            tasks.extend([child + 1, child]);
        }
    }
}
