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
    let mut codes = vec![0u64; n];
    crate::parallel::chunks(&mut tree, &mut codes, workers, |frags, out| {
        for (f, c) in frags.iter().zip(out) {
            *c = morton(*f, root);
        }
    });
    let mut clusters = vec![0; n];
    let mut words: Vec<_> = codes.iter().map(|&v| v as u32).collect();
    super::sweep::radix(&words, ids, &mut clusters);
    for (x, &v) in words.iter_mut().zip(&codes) {
        *x = (v >> 32) as u32;
    }
    super::sweep::radix(&words, &mut clusters, ids);
    let delta: Vec<_> = ids
        .windows(2)
        .enumerate()
        .map(|(i, pair)| {
            crate::partition::morton_delta(
                codes[pair[0] as usize],
                codes[pair[1] as usize],
                i as u64,
            )
        })
        .collect();
    tree.reserve(n - 1);
    let mut parent = vec![usize::MAX; n];
    let mut sizes = vec![1usize; n];
    for i in 0..n {
        let (mut l, mut r) = (i, i);
        while l > 0 || r + 1 < n {
            let split;
            if l == 0 || (r + 1 < n && delta[r] < delta[l - 1]) {
                let other = std::mem::replace(&mut parent[r], l);
                if other == usize::MAX {
                    break;
                }
                split = r + 1;
                r = other;
            } else {
                let other = std::mem::replace(&mut parent[l - 1], r);
                if other == usize::MAX {
                    break;
                }
                split = l;
                l = other;
            }
            ids.copy_within(split..split + sizes[split], l + sizes[l]);
            let end = l + sizes[l] + sizes[split];
            let limit = if l == 0 && r + 1 == n { 1 } else { 16 };
            sizes[l] = reduce(&mut tree, &mut ids[l..end], limit);
        }
    }
    let mut stack = vec![(0, ids[0])];
    let mut slot = 0;
    nodes.reserve(2 * n - 2);
    while let Some((dst, src)) = stack.pop() {
        let mut current = tree[src as usize];
        if (src as usize) < n {
            current.left_first = slot as Index;
            current.tri_count = 1;
            ids[slot] = src;
            slot += 1;
        } else {
            let child = nodes.len();
            stack.extend([(child + 1, current.tri_count), (child, current.left_first)]);
            nodes.extend([Node::default(); 2]);
            current.left_first = child as Index;
            current.tri_count = 0;
        }
        nodes[dst] = current;
    }
}
