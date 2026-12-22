use super::geometry::Geometry;
use super::ray::{cross, dot, sub};
use super::{Bvh, Float, Index, Node, Triangle, Vec3};

pub(super) fn area([a, b, c]: Triangle) -> Float {
    let n = cross(sub(b, a), sub(c, a));
    0.5 * dot(n, n).sqrt()
}

// Sutherland-Hodgman, retaining the upstream vertex rotation even when
// every vertex is inside a particular plane. Each cut adds at most one vertex.
fn clip(input: &[Vec3], out: &mut [Vec3; 10], axis: usize, bound: Float, lower: bool) -> usize {
    let inside = |v: Vec3| {
        if lower {
            v[axis] >= bound
        } else {
            v[axis] <= bound
        }
    };
    let mut count = 0;
    for i in 0..input.len() {
        let a = input[i];
        let b = input[(i + 1) % input.len()];
        if inside(a) != inside(b) {
            let t = (bound - a[axis]) / (b[axis] - a[axis]);
            out[count] = std::array::from_fn(|k| a[k] + t * (b[k] - a[k]));
            out[count][axis] = bound;
            count += 1;
        }
        if inside(b) {
            out[count] = b;
            count += 1;
        }
    }
    count
}
fn clipped_area(tri: Triangle, node: Node) -> Float {
    if tri
        .iter()
        .all(|v| (0..3).all(|k| v[k] >= node.min[k] && v[k] <= node.max[k]))
    {
        return area(tri);
    }
    let mut a = [[0.; 3]; 10];
    let mut b = a;
    a[..3].copy_from_slice(&tri);
    let mut n = 3;
    for k in 0..3 {
        let m = clip(&a[..n], &mut b, k, node.min[k], true);
        n = clip(&b[..m], &mut a, k, node.max[k], false);
        if n < 3 {
            return 0.;
        }
    }
    let mut sum = 0.;
    for i in 2..n {
        sum += area([a[0], a[i - 1], a[i]]);
    }
    sum
}
impl Bvh<'_> {
    // Reuse one stack per slice, preserving the recursive left + right
    // grouping even on trees deeper than the native stack can accommodate.
    fn epo_area(&self, target: usize, stack: &mut Vec<(usize, Option<Float>)>) -> Float {
        let bounds = self.nodes[target];
        let overlaps =
            |n: Node| (0..3).all(|k| n.min[k] <= bounds.max[k] && n.max[k] >= bounds.min[k]);
        let mut i = 0;
        let mut sum = 0.;
        loop {
            let node = self.nodes[i];
            let first = node.left_first as usize;
            if i != target && overlaps(node) {
                if !node.is_leaf() {
                    stack.push((first + 1, None));
                    i = first;
                    continue;
                }
                for &p in &self.indices[first..first + node.tri_count as usize] {
                    sum += clipped_area(self.geometry.view().triangle(p), bounds);
                }
            }
            loop {
                match stack.pop() {
                    None => return sum,
                    Some((next, None)) => {
                        stack.push((next, Some(sum)));
                        i = next;
                        sum = 0.;
                        break;
                    }
                    Some((_, Some(left))) => {
                        let right = sum;
                        sum = left + right;
                    }
                }
            }
        }
    }
    /// TinyBVH's endpoint overlap metric blended with SAH for triangle trees.
    pub fn epo_cost(&self) -> Float {
        self.subtree_epo_cost(0, 0)
    }

    /// Non-root indices return the raw endpoint overlap sum. Thread limit zero
    /// uses native parallelism. Slice boundaries are independent of thread count.
    pub fn subtree_epo_cost(&self, root: Index, threads: usize) -> Float {
        assert!(matches!(
            self.geometry.view(),
            Geometry::Soup(_)
                | Geometry::Triples(..)
                | Geometry::Indexed(..)
                | Geometry::Strided(..)
        ));
        let ids = self.collect_nodes(root);
        let tasks = ids.len().min(256);
        // C++ sums PrimArea(slot) for the first triCount indices. SBVH
        // appends duplicates beyond that prefix, while presplitting counts
        // its fragments. Compaction may discard unused presplit slots.
        let area_count = (self.tri_count as usize).min(self.indices.len());
        let mut results = vec![[0f64; 3]; tasks];
        let score = |first: usize, rows: &mut [[f64; 3]]| {
            let mut stack = Vec::new();
            for (j, row) in rows.iter_mut().enumerate() {
                let task = first + j;
                let range = |n: usize| {
                    ((n as u64 * task as u64) / tasks as u64) as usize
                        ..((n as u64 * (task + 1) as u64) / tasks as u64) as usize
                };
                for &idx in &ids[range(ids.len())] {
                    let n = self.nodes[idx as usize];
                    let weight = self.costs.weight(n.tri_count);
                    row[0] += weight * self.epo_area(idx as usize, &mut stack) as f64;
                    row[1] += weight * n.surface_area() as f64;
                }
                for &p in &self.indices[range(area_count)] {
                    row[2] += area(self.geometry.view().triangle(p)) as f64;
                }
            }
        };
        let workers = if ids.len() < 256 {
            1
        } else {
            crate::parallel::workers(threads).min(tasks)
        };
        if workers == 1 {
            score(0, &mut results)
        } else {
            let size = tasks.div_ceil(workers);
            std::thread::scope(|s| {
                let score = &score;
                let mut chunks = results.chunks_mut(size).enumerate();
                let (_, first) = chunks.next().unwrap();
                for (i, rows) in chunks {
                    s.spawn(move || score(i * size, rows));
                }
                score(0, first);
            });
        }
        let [epo, sah, area] = results
            .iter()
            .fold([0.; 3], |acc, x| std::array::from_fn(|k| acc[k] + x[k]));
        if root != 0 {
            return epo as Float;
        }
        let surface = self.nodes[0].surface_area();
        let cost = if surface > 0. {
            (sah / surface as f64) as Float
        } else {
            0.
        };
        if area > 0. {
            const W: f32 = 0.71;
            (1. - W) as Float * cost + W as Float * (epo / area) as Float
        } else {
            cost
        }
    }
}
