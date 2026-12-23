// H-PLOC. Build small sorted lists bottom-up, merging mutual nearest
// neighbors over a radius of eight. Ties depend on the scan direction.
use super::{Index, Node, FAR};

fn morton(f: Node, root: Node) -> u64 {
    let mut code = 0u64;
    for k in 0..3 {
        let d = root.max[k] - root.min[k];
        if d <= 0. {
            continue;
        }
        let c = (f.min[k] + f.max[k]) * 0.5 - root.min[k];
        let q = (c / d * 2097151.).clamp(0., 2097151.) as u64;
        for b in 0..21 {
            code |= ((q >> b) & 1) << (3 * b + k);
        }
    }
    code
}

fn joined(mut a: Node, b: Node) -> Node {
    a.grow(b.min, b.max);
    a
}
fn reduce(tree: &mut Vec<Node>, list: &mut [Index], limit: usize) -> usize {
    let mut n = list.len();
    debug_assert!(n <= 32);
    while n > limit {
        let mut nn = [0; 32];
        let mut best = [FAR; 32];
        for (j, k) in nn[..n].iter_mut().enumerate() {
            *k = if j + 1 < n { j + 1 } else { j - 1 };
        }
        for r in 1..=8.min(n - 1) {
            for j in (0..n - r).rev() {
                let k = j + r;
                let cost = joined(tree[list[j] as usize], tree[list[k] as usize]).surface_area();
                if cost < best[j] {
                    best[j] = cost;
                    nn[j] = k;
                }
                if cost < best[k] {
                    best[k] = cost;
                    nn[k] = j;
                }
            }
        }
        let mut out = 0;
        for j in 0..n {
            let k = nn[j];
            if nn[k] != j {
                list[out] = list[j];
            } else if j < k {
                let (a, b) = (list[j], list[k]);
                let node = joined(tree[a as usize], tree[b as usize]);
                list[out] = tree.len() as Index;
                // Temporary interior records hold two independent child indices.
                tree.push(Node {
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
    tree.reserve(n - 1);
    parent.fill(Index::MAX);
    sizes.fill(1);
    for i in 0..n {
        let (mut l, mut r) = (i, i);
        while l > 0 || r + 1 < n {
            let split;
            if l == 0 || (r + 1 < n && delta[r] < delta[l - 1]) {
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
            let limit = if l == 0 && r + 1 == n { 1 } else { 16 };
            sizes[l] = reduce(tree, &mut order[l..first + count], limit) as Index;
        }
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
