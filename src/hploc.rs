// H-PLOC. Build small sorted lists bottom-up, merging mutual nearest
// neighbors over a radius of eight. Ties depend on the scan direction.
use super::math::{max, min};
use super::{Index, Node, FAR};
use crate::hploc_order::{pairs, spread};

#[path = "hploc_parallel.rs"]
mod parallel;

trait Arena {
    fn get_node(&self, id: Index) -> Node;
    fn add(&mut self, node: Node) -> Index;
}
impl Arena for Vec<Node> {
    #[inline(always)]
    fn get_node(&self, id: Index) -> Node {
        self[id as usize]
    }
    #[inline(always)]
    fn add(&mut self, node: Node) -> Index {
        let id = self.len() as Index;
        self.push(node);
        id
    }
}
fn morton(f: Node, root: Node) -> u64 {
    let mut code = 0u64;
    for k in 0..3 {
        let d = root.max[k] - root.min[k];
        if d <= 0. {
            continue;
        }
        let c = (f.min[k] + f.max[k]) * 0.5 - root.min[k];
        let q = (c / d * 2097151.).clamp(0., 2097151.) as u64;
        code |= spread(q) << k;
    }
    code
}

fn joined(mut a: Node, b: Node) -> Node {
    a.grow(b.min, b.max);
    a
}

#[inline(always)]
fn nearest(tree: &impl Arena, list: &[Index]) -> [Index; 32] {
    let n = list.len();
    debug_assert!((2..=32).contains(&n));
    // Each cluster participates in up to sixteen pairs. Gather the six
    // coordinates once so the cost loop can use contiguous loads.
    let mut lo = [[0.; 32]; 3];
    let mut hi = [[0.; 32]; 3];
    for (i, &id) in list.iter().enumerate() {
        let f = tree.get_node(id);
        for k in 0..3 {
            lo[k][i] = f.min[k];
            hi[k][i] = f.max[k];
        }
    }
    let mut nn: [Index; 32] = [0; 32];
    let mut best = [FAR; 32];
    for (j, k) in nn[..n].iter_mut().enumerate() {
        *k = (if j + 1 < n { j + 1 } else { j - 1 }) as Index;
    }
    for r in 1..=8.min(n - 1) {
        let count = pairs(n, r);
        let mut costs = [0.; 32];
        for (j, c) in costs[..count].iter_mut().enumerate() {
            let k = j + r;
            let ext = |a: usize| max(hi[a][j], hi[a][k]) - min(lo[a][j], lo[a][k]);
            let (x, y, z) = (ext(0), ext(1), ext(2));
            // These are unions of live clusters, never empty bins.
            *c = x * y + y * z + z * x;
        }
        // At each radius the descending C++ scan visits (j, j+r)
        // before (j-r, j). Both passes update each destination once.
        // Strict comparisons retain the earlier candidate on ties.
        for j in 0..count {
            let better = costs[j] < best[j];
            best[j] = if better { costs[j] } else { best[j] };
            nn[j] = if better { (j + r) as Index } else { nn[j] };
        }
        for j in 0..count {
            let better = costs[j] < best[j + r];
            best[j + r] = if better { costs[j] } else { best[j + r] };
            nn[j + r] = if better { j as Index } else { nn[j + r] };
        }
    }
    nn
}

fn reduce(tree: &mut impl Arena, list: &mut [Index], limit: usize) -> usize {
    let mut n = list.len();
    while n > limit {
        let nn = nearest(tree, &list[..n]);
        let mut out = 0;
        for j in 0..n {
            let k = nn[j] as usize;
            if nn[k] as usize != j {
                list[out] = list[j];
            } else if j < k {
                let (a, b) = (list[j], list[k]);
                let node = joined(tree.get_node(a), tree.get_node(b));
                // Temporary interior records hold two independent child indices.
                list[out] = tree.add(Node {
                    left_first: a,
                    tri_count: b,
                    ..node
                });
            } else {
                continue;
            }
            out += 1;
        }
        assert!(out < n, "no mutual nearest neighbors");
        n = out;
    }
    n
}

fn cluster_range(
    tree: &mut impl Arena,
    order: &mut [Index],
    delta: &[u64],
    parent: &mut [Index],
    sizes: &mut [Index],
    limit: usize,
) -> usize {
    let n = order.len();
    parent.fill(Index::MAX);
    sizes.fill(1);
    for i in 0..n {
        let (mut l, mut r) = (i, i);
        while l > 0 || r + 1 < n {
            let split;
            if crate::hploc_order::towards_right(delta, l, r) {
                let other = std::mem::replace(&mut parent[r], l as Index);
                if other == Index::MAX {
                    break;
                }
                split = r + 1;
                r = other as usize;
            } else {
                let other = std::mem::replace(&mut parent[l - 1], r as Index);
                if other == Index::MAX {
                    break;
                }
                split = l;
                l = other as usize;
            }
            let first = l + sizes[l] as usize;
            let count = sizes[split] as usize;
            order.copy_within(split..split + count, first);
            let limit = if l == 0 && r + 1 == n { limit } else { 16 };
            sizes[l] = reduce(tree, &mut order[l..first + count], limit) as Index;
        }
    }
    sizes[0] as usize
}

pub(super) fn build(
    mut tree: Vec<Node>,
    root: Node,
    ids: &mut [Index],
    nodes: &mut Vec<Node>,
    workers: usize,
) {
    let n = ids.len();
    build_into(
        &mut tree,
        root,
        ids,
        nodes,
        workers,
        Scratch {
            keys: &mut vec![0; 2 * n],
            delta: &mut vec![0; n],
            cluster: &mut vec![0; 4 * n],
        },
    );
}

use crate::c_api::{
    allocation::{Header, Storage},
    HandlePart,
};

pub(super) struct Workspace {
    tree: Storage<Node>,
    keys: Storage<u32>,
    delta: Storage<u64>,
    cluster: Storage<Index>,
}

impl Workspace {
    pub(super) fn reserve(header: &Storage<Header>, n: usize) -> Option<Box<Self>> {
        Some(Box::new(Self {
            tree: header.buffer(HandlePart::HplocTree(n.checked_mul(2)?))?,
            keys: header.buffer(HandlePart::HplocKeys(n * 2))?,
            delta: header.buffer(HandlePart::HplocDeltas(n))?,
            cluster: header.buffer(HandlePart::HplocClusters(n.checked_mul(4)?))?,
        }))
    }
    pub(super) fn build(
        mut self: Box<Self>,
        fragments: &[Node],
        root: Node,
        ids: &mut [Index],
        nodes: &mut Vec<Node>,
        workers: usize,
    ) {
        let n = ids.len();
        self.tree.vector().extend_from_slice(fragments);
        self.keys.vector().resize(2 * n, 0);
        self.delta.vector().resize(n, 0);
        self.cluster.vector().resize(4 * n, 0);
        build_into(
            self.tree.vector(),
            root,
            ids,
            nodes,
            workers,
            Scratch {
                keys: self.keys.vector(),
                delta: self.delta.vector(),
                cluster: self.cluster.vector(),
            },
        );
    }
}

struct Scratch<'a> {
    keys: &'a mut [u32],
    delta: &'a mut [u64],
    cluster: &'a mut [Index],
}

fn build_into(
    tree: &mut Vec<Node>,
    root: Node,
    ids: &mut [Index],
    nodes: &mut Vec<Node>,
    workers: usize,
    Scratch {
        keys,
        delta,
        cluster,
    }: Scratch<'_>,
) {
    let n = ids.len();
    // Use delta for the parallel 64-bit output until both key words
    // have been written. Then overwrite it with neighbor distances.
    crate::parallel::chunks(tree, delta, workers, |frags, out| {
        for (f, c) in frags.iter().zip(out) {
            *c = morton(*f, root);
        }
    });
    let (low, high) = keys.split_at_mut(n);
    for (i, &code) in delta.iter().enumerate() {
        low[i] = code as u32;
        high[i] = (code >> 32) as u32;
    }
    let (order, work) = cluster.split_at_mut(n);
    let (source, rest) = work.split_at_mut(n);
    let (parent, sizes) = rest.split_at_mut(n);
    source.copy_from_slice(ids);
    super::sweep::radix(low, source, parent);
    super::sweep::radix(high, parent, order);
    let code = |id: Index| u64::from(low[id as usize]) | (u64::from(high[id as usize]) << 32);
    for (i, pair) in order.windows(2).enumerate() {
        delta[i] = crate::partition::morton_delta(code(pair[0]), code(pair[1]), i as u64);
    }
    if workers > 1 && n >= parallel::MIN_PARALLEL {
        tree.resize(2 * n, Node::default());
        let (leaves, inner) = tree.split_at_mut(n);
        for (i, x) in source.iter_mut().enumerate() {
            *x = (n + i) as Index;
        }
        let range = parallel::Range {
            order,
            delta,
            parent,
            sizes,
            slots: source,
            inner,
            base: n,
        };
        range.run(leaves, workers, 1);
    } else {
        tree.reserve(n - 1);
        cluster_range(tree, order, delta, parent, sizes, 1);
    }
    // At most N disjoint pending subtrees. Reuse the radix, parent
    // and size arrays for (destination, source) pairs, right child first.
    let (stack, _) = work.as_chunks_mut::<2>();
    stack[0] = [0, order[0]];
    let mut top = 1;
    let mut slot = 0;
    nodes.reserve(2 * n - 2);
    while top != 0 {
        top -= 1;
        let [dst, src] = stack[top];
        let mut current = tree[src as usize];
        if (src as usize) < n {
            current.left_first = slot as Index;
            current.tri_count = 1;
            ids[slot] = src;
            slot += 1;
        } else {
            let child = nodes.len() as Index;
            top = crate::spawn_rules::hploc_children(
                stack,
                top,
                [child + 1, current.tri_count],
                [child, current.left_first],
            );
            nodes.extend([Node::default(); 2]);
            current.left_first = child;
            current.tri_count = 0;
        }
        nodes[dst as usize] = current;
    }
}

#[test]
fn nearest_matches_descending_scan() {
    // Compare the complete candidate list, including non-mutual choices
    // that cannot be recovered by looking at the final tree.
    let mut seed = 0x2ef9b173u32;
    for n in 2..=32 {
        let ids: Vec<_> = (0..n as Index).rev().collect();
        for scale in [1, 2, 4, 8, 31, 256] {
            let tree: Vec<_> = (0..n)
                .map(|_| {
                    let mut sample = || {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((seed >> 12) % scale) as super::Float
                    };
                    let min = std::array::from_fn(|_| sample());
                    Node {
                        min,
                        max: min.map(|x| x + sample()),
                        ..Node::default()
                    }
                })
                .collect();
            let mut costs = [FAR; 32];
            let mut expected = [0; 32];
            for r in 1..=8.min(n - 1) {
                for j in (0..n - r).rev() {
                    let k = j + r;
                    let cost = joined(tree[ids[j] as usize], tree[ids[k] as usize]).surface_area();
                    for (i, other) in [(j, k), (k, j)] {
                        if cost < costs[i] {
                            costs[i] = cost;
                            expected[i] = other as Index;
                        }
                    }
                }
            }
            assert_eq!(nearest(&tree, &ids), expected, "length {n}, scale {scale}");
        }
    }
}
