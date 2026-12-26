//! bvhopt's structural measurements use a separate triangle threshold,
//! record visits only on entry and prune deferred children on a distance tie.
use super::Sample;
use tinybvh_rust::{math::*, Bvh, Node, Triangle, Vec3, FAR};
#[path = "stack.rs"]
mod stack;

fn box_distance(o: Vec3, rd: Vec3, node: Node, limit: f32) -> f32 {
    let a = mul(sub(node.min, o), rd);
    let b = mul(sub(node.max, o), rd);
    let lo = min_components(a, b);
    let hi = max_components(a, b);
    let near = max(max(lo[0], lo[1]), lo[2]);
    let far = min(min(hi[0], hi[1]), hi[2]);
    if far >= near && near < limit && far >= 0. {
        max(0., near)
    } else {
        FAR
    }
}

fn tri_distance(o: Vec3, d: Vec3, [a, b, c]: Triangle) -> f32 {
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let h = cross(d, e2);
    let det = dot(e1, h);
    if det.abs() < 1e-12 {
        return FAR;
    }
    let f = 1. / det;
    let s = sub(o, a);
    let u = f * dot(s, h);
    if !(0. ..=1.).contains(&u) {
        return FAR;
    }
    let q = cross(s, e1);
    let v = f * dot(d, q);
    if v < 0. || u + v > 1. {
        return FAR;
    }
    let t = f * dot(e2, q);
    if t > 1e-5 {
        t
    } else {
        FAR
    }
}

fn walk<const N: usize>(
    tree: &Bvh<'_>,
    mesh: &[Triangle],
    rays: &[Sample],
    root_test: bool,
    mut visit: impl FnMut(usize),
) -> [f64; 3] {
    let nodes = tree.nodes();
    let mut stack = [(0usize, 0f32); N];
    let (mut boxes, mut prims, mut tests) = (0., 0., 0.);
    for &(o, d) in rays {
        let rd = d.map(|v| if v == 0. { FAR } else { 1. / v });
        let mut best = FAR;
        let (mut depth, mut i) = (0usize, 0usize);
        if root_test {
            boxes += 1.;
            tests += 1.;
            if box_distance(o, rd, nodes[0], best) == FAR {
                continue;
            }
        }
        'walk: loop {
            visit(i);
            let node = nodes[i];
            let left = node.left_first as usize;
            if node.is_leaf() {
                prims += node.tri_count as f64;
                for &p in &tree.primitive_indices()[left..left + node.tri_count as usize] {
                    best = min(best, tri_distance(o, d, mesh[p as usize]));
                }
            } else {
                boxes += 2.;
                tests += 1.;
                let dist = |j: usize| (j, box_distance(o, rd, nodes[j], best));
                let (mut near, mut far) = (dist(left), dist(left + 1));
                if near.1 > far.1 {
                    std::mem::swap(&mut near, &mut far)
                }
                if near.1 != FAR {
                    if far.1 != FAR {
                        if let Some(next) = stack::push_depth(depth, N) {
                            stack[depth] = far;
                            depth = next;
                        }
                    }
                    i = near.0;
                    continue;
                }
            }
            while depth > 0 {
                depth -= 1;
                let (j, dist) = stack[depth];
                if dist >= best {
                    continue;
                }
                i = j;
                continue 'walk;
            }
            break;
        }
    }
    [boxes, prims, tests].map(|x| x / rays.len() as f64)
}

pub fn steps(tree: &Bvh<'_>, mesh: &[Triangle], rays: &[Sample], root_test: bool) -> [f64; 3] {
    walk::<256>(tree, mesh, rays, root_test, |_| {})
}
pub fn visits(tree: &Bvh<'_>, mesh: &[Triangle], rays: &[Sample]) -> Vec<u32> {
    let mut counts = vec![0u32; tree.nodes().len()];
    walk::<128>(tree, mesh, rays, true, |i| {
        counts[i] = counts[i].wrapping_add(1)
    });
    counts
}
pub fn probabilities(tree: &Bvh<'_>, visits: &[u32], threshold: u32) -> Vec<f32> {
    let nodes = tree.nodes();
    let mut result = vec![0.; nodes.len()];
    result[0] = 1.;
    let root = visits[0].max(1) as f64;
    // BuildVisitField scans storage including zeroed slot 1. It writes
    // probability zero back to the root if the threshold exceeds root visits.
    for (i, node) in nodes.iter().enumerate() {
        let left = node.left_first as usize;
        if node.is_leaf() || left + 1 >= nodes.len() {
            continue;
        }
        let area = node.surface_area();
        for c in left..=left + 1 {
            result[c] = if visits[c] >= threshold {
                (visits[c] as f64 / root) as f32
            } else if area > 0. {
                result[i] * nodes[c].surface_area() / area
            } else {
                result[i]
            };
        }
    }
    result
}

// Fuse HotChildFirst and Compact. Reading the original nodes throughout
// keeps the counts attached to them even when a pair changes places.
pub fn hot_order<'a>(
    tree: &Bvh<'_>,
    mesh: &'a [Triangle],
    visits: &[u32],
) -> std::io::Result<(Bvh<'a>, [u32; 3])> {
    let src = tree.nodes();
    let mut nodes = Vec::with_capacity(src.len());
    nodes.extend([Node::default(); 2]);
    let mut ids = Vec::with_capacity(mesh.len());
    let mut pending = vec![(0usize, 0usize)];
    let (mut swaps, mut ties, mut pairs) = (0, 0, 0);
    while let Some((i, dst)) = pending.pop() {
        let mut node = src[i];
        let l = node.left_first as usize;
        if node.is_leaf() {
            node.left_first = ids.len() as u32;
            ids.extend_from_slice(&tree.primitive_indices()[l..l + node.tri_count as usize]);
        } else {
            let r = l + 1;
            pairs += 1;
            let swap = if visits[r] == visits[l] {
                ties += 1;
                src[r].surface_area() > src[l].surface_area()
            } else {
                visits[r] > visits[l]
            };
            swaps += u32::from(swap);
            let (first, second) = if swap { (r, l) } else { (l, r) };
            let next = nodes.len();
            node.left_first = next as u32;
            nodes.extend([Node::default(); 2]);
            pending.extend([(second, next + 1), (first, next)]);
        }
        nodes[dst] = node;
    }
    let result = Bvh::from_ordered_nodes(mesh, nodes, ids, tree.costs())?;
    Ok((result, [swaps, ties, pairs]))
}

pub fn wide_steps<const M: usize>(
    tree: &Bvh<'_>,
    mesh: &[Triangle],
    rays: &[Sample],
    weights: Option<&[f32]>,
    quads: bool,
) -> [f64; 4] {
    use tinybvh_rust::{Mbvh, WideOptions};
    let wide = Mbvh::<M>::from_bvh_configured(
        tree,
        WideOptions {
            leaf_limit: 4,
            quads: true,
            probabilities: weights,
            ..Default::default()
        },
    );
    count_wide(tree, &wide, mesh, rays, quads)
}

// Calibration measures the very hierarchy used to encode the timed layout.
pub fn count_wide<const M: usize>(
    tree: &Bvh<'_>,
    wide: &tinybvh_rust::Mbvh<M>,
    mesh: &[Triangle],
    rays: &[Sample],
    quads: bool,
) -> [f64; 4] {
    let nodes = wide.nodes();
    let mut stack = [(0usize, 0f32); 256];
    let (mut boxes, mut prims, mut tests, mut pay) = (0., 0., 0., 0.);
    for &(o, d) in rays {
        let rd = d.map(|v| if v == 0. { FAR } else { 1. / v });
        let mut best = FAR;
        let (mut depth, mut i) = (0usize, 0usize);
        boxes += 1.;
        tests += 1.;
        let dist = |j: usize, t| {
            box_distance(
                o,
                rd,
                Node {
                    min: nodes[j].min,
                    max: nodes[j].max,
                    ..Default::default()
                },
                t,
            )
        };
        if dist(0, best) == FAR {
            continue;
        }
        'walk: loop {
            let node = &nodes[i];
            if node.is_leaf() {
                prims += node.tri_count as f64;
                pay += if quads {
                    node.tri_count.next_multiple_of(4)
                } else {
                    node.tri_count
                } as f64;
                let first = node.first_tri as usize;
                for &p in &tree.primitive_indices()[first..first + node.tri_count as usize] {
                    best = min(best, tri_distance(o, d, mesh[p as usize]));
                }
            } else {
                tests += 1.;
                let mut hits = [(0usize, 0f32); M];
                let mut n = 0;
                for &child in &node.child[..node.child_count as usize] {
                    boxes += 1.;
                    let j = child as usize;
                    let t = dist(j, best);
                    if t == FAR {
                        continue;
                    }
                    // Stable descending order. The last tied child is entered first.
                    let mut k = n;
                    while k > 0 && hits[k - 1].1 < t {
                        hits[k] = hits[k - 1];
                        k -= 1;
                    }
                    hits[k] = (j, t);
                    n += 1;
                }
                if let Some((near, far)) = hits[..n].split_last() {
                    for &entry in far {
                        let Some(next) = stack::push_depth(depth, stack.len()) else {
                            break;
                        };
                        stack[depth] = entry;
                        depth = next;
                    }
                    i = near.0;
                    continue;
                }
            }
            while depth > 0 {
                depth -= 1;
                let (j, t) = stack[depth];
                if t >= best {
                    continue;
                }
                i = j;
                continue 'walk;
            }
            break;
        }
    }
    [boxes, prims, tests, pay].map(|x| x / rays.len() as f64)
}
