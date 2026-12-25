use super::geometry::Geometry;
use super::ray::{cross, dot, sub};
use super::{Bvh, Float, Index, Node, Triangle, Vec3};
use crate::{task_slices::metric_slice, BvhContext, EpoWeight};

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

    /// Score the root with a custom `W_EPO`. Zero threads selects native
    /// parallelism. Zero total triangle area always returns the SAH cost.
    pub fn epo_cost_with_weight(&self, weight: EpoWeight, threads: usize) -> Float {
        self.score_epo(0, threads, None, weight)
    }

    /// Score the root with a custom `W_EPO` and a borrowed scheduler.
    /// Use [BvhContext::serial] to suppress parallel dispatch. The hook
    /// must visit each slice exactly once before returning.
    pub fn epo_cost_with_weight_and_context(
        &self,
        weight: EpoWeight,
        context: &BvhContext<'_>,
    ) -> Float {
        self.score_epo(0, 1, Some(context), weight)
    }

    /// Non-root indices return the raw endpoint overlap sum. Thread limit zero
    /// uses native parallelism. Slice boundaries are independent of thread count.
    pub fn subtree_epo_cost(&self, root: Index, threads: usize) -> Float {
        self.score_epo(root, threads, None, EpoWeight::default())
    }

    /// Compute the same metric using a borrowed scheduler. As in TinyBVH,
    /// only a loop with at least two slices and threading enabled invokes
    /// the context's parallel hook. The reduction always follows slice order.
    ///
    /// # Panics
    /// A custom scheduler must visit every slice exactly once.
    pub fn subtree_epo_cost_with_context(
        &self,
        root: Index,
        enable_threading: bool,
        context: &BvhContext<'_>,
    ) -> Float {
        self.score_epo(
            root,
            1,
            enable_threading.then_some(context),
            EpoWeight::default(),
        )
    }

    fn score_epo(
        &self,
        root: Index,
        threads: usize,
        context: Option<&BvhContext<'_>>,
        weight: EpoWeight,
    ) -> Float {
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
                for &idx in metric_slice(&ids, task, tasks) {
                    let n = self.nodes[idx as usize];
                    let node_cost = self.costs.weight(n.tri_count);
                    row[0] += node_cost * self.epo_area(idx as usize, &mut stack) as f64;
                    row[1] += node_cost * n.surface_area() as f64;
                }
                for &p in metric_slice(&self.indices[..area_count], task, tasks) {
                    row[2] += area(self.geometry.view().triangle(p)) as f64;
                }
            }
        };
        let workers = if ids.len() < 256 {
            1
        } else {
            crate::parallel::workers(threads).min(tasks)
        };
        if let Some(run) = context
            .and_then(|ctx| ctx.parallel_for)
            .filter(|_| tasks > 1)
        {
            // User schedulers can execute tasks concurrently and out of order.
            // Publish one complete row per index before reducing in order.
            let rows: Vec<_> = (0..tasks).map(|_| std::sync::OnceLock::new()).collect();
            run(tasks as u32, &|id| {
                let task = id as usize;
                let mut row = [0.; 3];
                score(task, std::slice::from_mut(&mut row));
                rows[task].set(row).expect("duplicate EPO task");
            });
            for (dst, row) in results.iter_mut().zip(rows) {
                *dst = row.into_inner().expect("missing EPO task");
            }
        } else if workers == 1 {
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
            // Both ratios round to the tree precision before promotion.
            // The subtraction uses the literal type, including on f64 trees.
            let overlap = (epo / area) as Float;
            match weight {
                EpoWeight::F32(w) => (1.0f32 - w) as Float * cost + w as Float * overlap,
                EpoWeight::F64(w) => ((1.0 - w) * cost as f64 + w * overlap as f64) as Float,
            }
        } else {
            cost
        }
    }
}
