// Scalar eight-bin surface area heuristic from BVH::Build(nodeIdx, depth).
use super::{Float, Index, Node, Vec3, FAR};

pub(super) fn area(n: Node) -> Float {
    let [x, y, z]: Vec3 = std::array::from_fn(|k| n.max[k] - n.min[k]);
    x * y + y * z + z * x
}

fn weighted(n: Node) -> Float {
    if n.tri_count == 0 {
        FAR
    } else {
        area(n) * n.tri_count as Float
    }
}

fn merge(n: &mut Node, other: Node) {
    n.grow(other.min, other.max);
    n.tri_count += other.tri_count;
}

pub(super) fn split(
    node: Node,
    root: Node,
    frags: &[Node],
    ids: &mut [Index],
    costs: crate::SahCosts,
) -> Option<(Node, Node, Index)> {
    let parent = area(node);
    let stop = |cost: Float| {
        costs.traversal as Float + costs.intersection as Float * cost / parent
            >= node.tri_count as Float * costs.intersection as Float
    };
    if node.tri_count < 2 || parent == 0. {
        return None;
    }
    let scale: Vec3 = std::array::from_fn(|a| {
        let extent = node.max[a] - node.min[a];
        if extent > (root.max[a] - root.min[a]) * (1e-20_f32 as Float) {
            8. / extent
        } else {
            0.
        }
    });
    let bin = |id: Index, a: usize| {
        let f = frags[id as usize];
        let c = (f.min[a] + f.max[a]) * 0.5;
        (((c - node.min[a]) * scale[a]) as u8).min(7) as usize
    };
    // For two primitives all viable planes produce the same cost. The
    // reference's strict comparison takes the first separating axis.
    if let [a, b] = ids {
        let x = frags[*a as usize];
        let y = frags[*b as usize];
        let cost = area(x) + area(y);
        if cost >= FAR || stop(cost) {
            return None;
        }
        for k in 0..3 {
            let i = bin(*a, k);
            let j = bin(*b, k);
            if i < j {
                return Some((x, y, node.left_first + 1));
            }
            if i > j {
                std::mem::swap(a, b);
                return Some((y, x, node.left_first + 1));
            }
        }
        return None;
    }
    // Process a fragment's three coordinates while its bounds are hot.
    let mut by_axis = [[Node::empty(); 8]; 3];
    for &id in ids.iter() {
        let f = frags[id as usize];
        for (axis, bins) in by_axis.iter_mut().enumerate() {
            let b = &mut bins[bin(id, axis)];
            b.grow(f.min, f.max);
            b.tri_count += 1;
        }
    }
    let mut best = None;
    let mut cost = FAR;
    for (axis, bins) in by_axis.iter().enumerate() {
        if scale[axis] == 0. {
            continue;
        }
        let mut right = [Node::empty(); 7];
        let mut acc = Node::empty();
        for j in (0..7).rev() {
            merge(&mut acc, bins[j + 1]);
            right[j] = acc;
        }
        let mut left = Node::empty();
        for j in 0..7 {
            merge(&mut left, bins[j]);
            let c = weighted(left) + weighted(right[j]);
            if c < cost {
                cost = c;
                best = Some((axis, j, left, right[j]));
            }
        }
    }
    if stop(cost) {
        return None;
    }
    let (axis, pos, left, right) = best?;
    let (mut i, mut j) = (0, ids.len());
    while i < j {
        if bin(ids[i], axis) <= pos {
            i += 1
        } else {
            j -= 1;
            ids.swap(i, j)
        }
    }
    Some((left, right, node.left_first + i as Index))
}

// MergeLeafs compares unnormalized costs, including the traversal saved
// by replacing both children with one leaf.
pub(super) fn prefer_merge(
    costs: crate::SahCosts,
    area: Float,
    count: Index,
    left: Float,
    right: Float,
) -> bool {
    let unsplit = area * count as Float * costs.intersection as Float;
    let keep = costs.traversal as Float * area + costs.intersection as Float * (left + right);
    unsplit <= keep
}
