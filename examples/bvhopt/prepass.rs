//! RebuildSubtrees. Price disjoint replacements against the same untouched
//! tree, then emit the accepted ones together in upstream stack order.
use super::{triangle, Audit, Tree};
use tinybvh_rust::{math::*, BuildSettings, Bvh, Node, Triangle};
#[path = "capacity.rs"]
mod capacity;
use capacity::replace_count;

fn clip(mut n: Node, b: Node) -> Node {
    n.min = max_components(n.min, b.min);
    n.max = min_components(n.max, b.max);
    if sub(n.max, n.min).iter().any(|&e| e < 0.) {
        n.min = min_components(n.min, b.max);
        n.max = n.min;
    }
    n
}
#[derive(Default)]
struct Price {
    cost: f64,
    refs: usize,
    pairs: usize,
}
fn price(nodes: &[Node], root: usize, b: Node) -> Price {
    let mut result = Price::default();
    let mut stack = vec![root];
    let mut intersections = 0.;
    while let Some(i) = stack.pop() {
        let n = clip(nodes[i], b);
        let [x, y, z] = sub(n.max, n.min);
        let a = (x * y + y * z + z * x) as f64;
        if n.is_leaf() {
            intersections += a * n.tri_count as f64;
            result.refs += n.tri_count as usize;
        } else {
            result.cost += a;
            result.pairs += 1;
            let l = n.left_first as usize;
            stack.extend([l + 1, l]);
        }
    }
    result.cost += intersections;
    result
}

pub(super) fn sah(tree: &Tree) -> f32 {
    let area = tree.nodes[0].surface_area();
    if area <= 0. {
        return 0.;
    }
    let mut sum = 0.;
    let mut stack = vec![0];
    while let Some(i) = stack.pop() {
        let n = tree.nodes[i];
        sum += n.surface_area() as f64 * n.tri_count.max(1) as f64;
        if !n.is_leaf() {
            stack.extend([n.left_first as usize + 1, n.left_first as usize]);
        }
    }
    (sum / area as f64) as f32
}

fn roots(nodes: &[Node]) -> Vec<usize> {
    let mut owned = vec![0; nodes.len()];
    for (i, n) in nodes.iter().enumerate().rev() {
        if i == 1 {
            continue;
        }
        let l = n.left_first as usize;
        owned[i] = if n.is_leaf() {
            n.tri_count
        } else {
            owned[l] + owned[l + 1]
        };
    }
    let mut result = Vec::new();
    let mut stack = vec![0usize];
    while let Some(i) = stack.pop() {
        let n = nodes[i];
        if n.is_leaf() {
            continue;
        }
        if owned[i] > 128 {
            let l = n.left_first as usize;
            stack.extend([l + 1, l]);
        } else if owned[i] >= 16 {
            result.push(i);
        }
    }
    result
}

fn primitives(tree: &Tree, root: usize) -> Vec<u32> {
    let mut ids = Vec::new();
    let mut stack = vec![root];
    while let Some(i) = stack.pop() {
        let n = tree.nodes[i];
        let l = n.left_first as usize;
        if n.is_leaf() {
            ids.extend_from_slice(&tree.ids[l..l + n.tri_count as usize]);
        } else {
            stack.extend([l + 1, l]);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

fn emit(tree: &Tree, replacements: &std::collections::HashMap<usize, Tree>) -> Tree {
    let mut out = Tree {
        nodes: vec![Node::default()],
        ids: Vec::new(),
    };
    let mut stack = vec![(tree, 0usize, 0usize, None)];
    while let Some((src, i, dst, bounds)) = stack.pop() {
        let mut n = src.nodes[i];
        if let Some(b) = bounds {
            n = clip(n, b);
        } else if let Some(sub) = replacements.get(&i) {
            stack.push((sub, 0, dst, Some(n)));
            continue;
        }
        let l = n.left_first as usize;
        if n.is_leaf() {
            n.left_first = out.ids.len().try_into().unwrap();
            out.ids
                .extend_from_slice(&src.ids[l..l + n.tri_count as usize]);
        } else {
            let pair = out.nodes.len();
            n.left_first = pair.try_into().unwrap();
            out.nodes.extend([Node::default(); 2]);
            stack.extend([(src, l, pair, bounds), (src, l + 1, pair + 1, bounds)]);
        }
        out.nodes[dst] = n;
    }
    out
}

pub(super) fn rebuild(
    tree: &mut Tree,
    mesh: &[Triangle],
    filter: &Audit,
    cfg: BuildSettings,
    capacity: usize,
) -> f64 {
    let whole = price(&tree.nodes, 0, tree.nodes[0]);
    let mut refs = whole.refs;
    let mut slots = tree.nodes.len();
    let mut replacements = std::collections::HashMap::new();
    let mut gain = 0.;
    for root in roots(&tree.nodes) {
        let bounds = tree.nodes[root];
        let old = price(&tree.nodes, root, bounds);
        let ids = primitives(tree, root);
        // A filtered candidate indexes the kept list, even during rebuild.
        let submesh: Vec<_> = ids.iter().map(|&p| triangle(mesh, filter, p)).collect();
        let mut cost = old.cost;
        let mut best = None;
        for bins in 8..=32 {
            for odd in [false, true] {
                let candidate = Bvh::build_configured(
                    &submesh,
                    BuildSettings {
                        binned_bvh: true,
                        hq_bins: bins,
                        hq_odd_even: odd,
                        hq_leaf_prims: 0,
                        ..cfg
                    },
                );
                let p = price(candidate.nodes(), 0, bounds);
                if p.cost < cost {
                    cost = p.cost;
                    best = Some((candidate, p));
                }
            }
        }
        let Some((winner, p)) = best else { continue };
        let Some(r) = replace_count(refs, old.refs, p.refs, tree.ids.len()) else {
            continue;
        };
        let Some(s) = replace_count(slots, 2 * old.pairs, 2 * p.pairs, capacity) else {
            continue;
        };
        refs = r;
        slots = s;
        gain += old.cost - cost;
        let mut replacement = Tree::copy(&winner);
        for id in &mut replacement.ids {
            *id = ids[*id as usize];
        }
        replacements.insert(root, replacement);
    }
    if replacements.is_empty() {
        return 0.;
    }
    *tree = emit(tree, &replacements);
    debug_assert_eq!(tree.ids.len(), refs);
    debug_assert_eq!(tree.nodes.len() + 1, slots);
    gain / whole.cost
}
