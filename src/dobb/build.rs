use super::{max, min, sub, Bvh, Triangle, Vec3, WideNode, FAR};

fn bounds([a, b, c]: Triangle) -> [Vec3; 2] {
    [
        std::array::from_fn(|k| min(a[k], min(b[k], c[k]))),
        std::array::from_fn(|k| max(a[k], max(b[k], c[k]))),
    ]
}
fn area([x, y, z]: Vec3) -> f32 {
    x * y + y * z + z * x
}

// Pair the first triangle with the one that adds the least bounding area.
// Preserve the first candidate on equal costs, then continue with the tail.
pub(super) fn quadify(tree: &mut Bvh<'_>, threads: usize) {
    let mut stack = vec![0];
    while let Some(i) = stack.pop() {
        let n = tree.nodes[i];
        let first = n.left_first as usize;
        if !n.is_leaf() {
            stack.extend([first, first + 1]);
            continue;
        }
        if n.tri_count <= 2 {
            continue;
        }
        let tri = |j: usize| bounds(tree.geometry.view().triangle(tree.indices[j]));
        let [lo, hi] = tri(first);
        let mut best = FAR;
        let mut pair = first + 1;
        for j in first + 1..first + n.tri_count as usize {
            let [a, b] = tri(j);
            let sa = area(std::array::from_fn(|d| max(hi[d], b[d]) - min(lo[d], a[d])));
            if sa < best {
                best = sa;
                pair = j
            }
        }
        tree.indices.swap(first + 1, pair);
        super::super::maintenance::split_at(&mut tree.nodes, i, 2);
        stack.push(tree.nodes.len() - 1);
    }
    tree.leaf_limit = 2;
    tree.update_bounds(tree.geometry.clone(), threads);
}

#[repr(C)]
#[derive(Default, Clone)]
pub(crate) struct Decision {
    cost: [f32; 8],
    left: [u8; 8],
    internal: u8,
    leaf: bool,
    first: u32,
    count: u32,
}
fn gather(tree: &Bvh<'_>, table: &[Decision], i: usize, budget: usize, out: &mut Vec<u32>) {
    if let Some((a, b)) = crate::wide_state::dobb_slots(&table[i].left, budget) {
        let left = tree.nodes[i].left_first as usize;
        gather(tree, table, left, a, out);
        gather(tree, table, left + 1, b, out);
    } else {
        out.push(i as u32);
    }
}
pub(super) fn widen(tree: &mut Bvh<'_>, threads: usize) -> Vec<WideNode<8>> {
    quadify(tree, threads);
    assert!(!tree.nodes[0].is_leaf(), "DOBB requires an interior root");
    let mut table = Vec::new();
    decisions(tree, &mut table);
    let mut wide = Vec::new();
    emit(tree, &table, &mut Vec::new(), &mut wide);
    wide
}

pub(super) fn decisions(tree: &Bvh<'_>, table: &mut Vec<Decision>) {
    table.resize(tree.nodes.len(), Decision::default());
    let costs = tree.costs();
    for (i, n) in tree.nodes.iter().enumerate().rev() {
        if i == 1 {
            continue;
        }
        let sa = 2. * area(sub(n.max, n.min));
        let mut d = Decision::default();
        if n.is_leaf() {
            d.cost.fill(sa * n.tri_count as f32 * costs.intersection);
            d.leaf = true;
            d.count = n.tri_count;
            d.first = n.left_first;
        } else {
            let a = &table[n.left_first as usize];
            let b = &table[n.left_first as usize + 1];
            d.first = a.first.min(b.first);
            d.count = a.count + b.count;
            // C(n,1) uses the best eight-slot distribution before we
            // compute the cost of spending fewer slots on this subtree.
            let mut split = [(FAR, 1); 9];
            for (slots, best) in split.iter_mut().enumerate().skip(2) {
                for left in 1..slots {
                    let value = a.cost[left - 1] + b.cost[slots - left - 1];
                    if value < best.0 {
                        *best = (value, left as u8)
                    }
                }
            }
            let collapse = if d.count <= 2 {
                sa * d.count as f32 * costs.intersection
            } else {
                FAR
            };
            let internal = sa * costs.traversal + split[8].0;
            d.leaf = collapse <= internal;
            d.cost[0] = if d.leaf { collapse } else { internal };
            d.internal = split[8].1;
            for (slots, &(cost, left)) in split.iter().enumerate().skip(2) {
                let previous = d.cost[slots - 2];
                if cost < previous {
                    d.cost[slots - 1] = cost;
                    d.left[slots - 1] = left;
                } else {
                    d.cost[slots - 1] = previous
                }
            }
        }
        table[i] = d;
    }
}

pub(super) fn emit(
    tree: &Bvh<'_>,
    table: &[Decision],
    order: &mut Vec<u32>,
    wide: &mut Vec<WideNode<8>>,
) {
    order.push(0);
    wide.clear();
    while wide.len() < order.len() {
        let idx = order[wide.len()] as usize;
        let binary = tree.nodes[idx];
        let d = &table[idx];
        let mut node = WideNode::<8>::branch(binary);
        if idx != 0 && d.leaf {
            node.tri_count = d.count;
            node.first_tri = d.first;
        } else {
            let first = order.len();
            let left = binary.left_first as usize;
            gather(tree, table, left, d.internal as usize, order);
            gather(tree, table, left + 1, 8 - d.internal as usize, order);
            node.child_count = (order.len() - first) as u32;
            for i in first..order.len() {
                node.child[i - first] = i as u32
            }
        }
        wide.push(node);
    }
}
