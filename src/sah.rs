// Scalar binned surface area heuristic from BVH::Build(nodeIdx, depth).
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

pub(super) fn split<const EIGHT: bool>(
    node: Node,
    root: Node,
    frags: &[Node],
    ids: &mut [Index],
    costs: crate::SahCosts,
    bins: u32,
    scratch: &mut Vec<Node>,
) -> Option<(Node, Node, Index)> {
    let bins = if EIGHT { 8 } else { bins };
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
            bins as Float / extent
        } else {
            0.
        }
    });
    let bin = |id: Index, a: usize| {
        let f = frags[id as usize];
        let c = (f.min[a] + f.max[a]) * 0.5;
        let position = (c - node.min[a]) * scale[a];
        if EIGHT {
            (position as u8).min(7) as usize
        } else {
            crate::partition::regular_bin(position as i32, bins)
        }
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
    let (cost, best) = if EIGHT {
        histogram(
            frags,
            ids,
            scale,
            bin,
            &mut [[Node::empty(); 8]; 3],
            &mut [Node::empty(); 7],
        )
    } else {
        let n = bins as usize;
        let len = n.checked_mul(4).expect("bin storage exceeds address space") - 1;
        scratch.clear();
        scratch.resize(len, Node::empty());
        let (x, rest) = scratch.split_at_mut(n);
        let (y, rest) = rest.split_at_mut(n);
        let (z, right) = rest.split_at_mut(n);
        histogram(frags, ids, scale, bin, &mut [x, y, z], right)
    };
    if stop(cost) {
        return None;
    }
    let (axis, pos, left, right) = best?;
    let i = crate::partition::partition_ids(ids, |id| bin(id, axis) <= pos);
    Some((left, right, node.left_first + i as Index))
}

type Plane = (usize, usize, Node, Node);

// The default eight-bin specialization keeps fixed-size arrays on the stack.
// Nondefault counts reuse worker-local storage with the same sweep order.
#[inline(always)]
fn histogram(
    frags: &[Node],
    ids: &[Index],
    scale: Vec3,
    bin: impl Fn(Index, usize) -> usize,
    by_axis: &mut [impl AsMut<[Node]> + AsRef<[Node]>; 3],
    right: &mut [Node],
) -> (Float, Option<Plane>) {
    let n = right.len() + 1;
    // Process a fragment's three coordinates while its bounds are hot.
    for &id in ids.iter() {
        let f = frags[id as usize];
        for (axis, bins) in by_axis.iter_mut().enumerate() {
            let b = &mut bins.as_mut()[bin(id, axis)];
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
        let bins = bins.as_ref();
        let mut acc = Node::empty();
        for j in (0..n - 1).rev() {
            merge(&mut acc, bins[j + 1]);
            right[j] = acc;
        }
        let mut left = Node::empty();
        for j in 0..n - 1 {
            merge(&mut left, bins[j]);
            let c = weighted(left) + weighted(right[j]);
            if c < cost {
                cost = c;
                best = Some((axis, j, left, right[j]));
            }
        }
    }
    (cost, best)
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
