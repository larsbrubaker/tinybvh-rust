// Scalar eight-bin surface area heuristic from BVH::Build(nodeIdx, depth).
use crate::{Node, Vec3, FAR};

fn area(n: Node) -> f32 {
    let [x, y, z]: Vec3 = std::array::from_fn(|k| n.max[k] - n.min[k]);
    x * y + y * z + z * x
}

fn weighted(n: Node) -> f32 {
    if n.tri_count == 0 {
        FAR
    } else {
        area(n) * n.tri_count as f32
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
    ids: &mut [u32],
) -> Option<(Node, Node, u32)> {
    let parent = area(node);
    if node.tri_count < 2 || parent == 0. {
        return None;
    }
    let scale: Vec3 = std::array::from_fn(|a| {
        let extent = node.max[a] - node.min[a];
        if extent > (root.max[a] - root.min[a]) * 1e-20 {
            8. / extent
        } else {
            0.
        }
    });
    let bin = |id: u32, a: usize| {
        let f = frags[id as usize];
        let c = (f.min[a] + f.max[a]) * 0.5;
        (((c - node.min[a]) * scale[a]) as usize).min(7)
    };
    let mut best = None;
    let mut cost = FAR;
    for (axis, &s) in scale.iter().enumerate() {
        if s == 0. {
            continue;
        }
        let mut bins = [Node::empty(); 8];
        for &id in ids.iter() {
            let f = frags[id as usize];
            let b = &mut bins[bin(id, axis)];
            b.grow(f.min, f.max);
            b.tri_count += 1;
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
    if 1. + cost / parent >= node.tri_count as f32 {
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
    Some((left, right, node.left_first + i as u32))
}
