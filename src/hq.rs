// Binned SBVH, tiny_bvh_base.h BuildHQTask. A fragment stores the original
// triangle ID even after multiple clips. Disjoint child slices share slack.
use super::{
    geometry::Geometry,
    tree::{max, merge_subtree, min},
    Bvh, Float, Index, Node, Triangle, Vec3, FAR,
};

#[derive(Clone, Copy, Default)]
pub(super) struct Fragment {
    pub(super) bounds: Node,
    pub(super) id: Index,
    pub(super) clipped: bool,
}
#[derive(Clone, Copy)]
struct Bin {
    bounds: Node,
    enter: usize,
    exit: usize,
}
impl Bin {
    fn empty() -> Self {
        Self {
            bounds: Node::empty(),
            enter: 0,
            exit: 0,
        }
    }
}
fn union(mut a: Node, b: Node) -> Node {
    a.grow(b.min, b.max);
    a
}
fn area(b: Node) -> Float {
    if b.max[0] - b.min[0] < -FAR {
        0.
    } else {
        b.surface_area()
    }
}
#[derive(Clone, Copy)]
struct SplitCost {
    traversal: Float,
    scale: Float,
}
impl SplitCost {
    fn score(self, l: Node, n: usize, r: Node, m: usize) -> Float {
        let a = if n == 0 { FAR } else { area(l) };
        let b = if m == 0 { FAR } else { area(r) };
        self.traversal + self.scale * (a * n as Float + b * m as Float)
    }
}
fn edge(a: Vec3, b: Vec3, k: usize, pos: Float) -> Vec3 {
    let t = (pos - a[k]) / (b[k] - a[k]);
    let mut c = std::array::from_fn(|i| a[i] + t * (b[i] - a[i]));
    c[k] = pos;
    c
}
fn restrict(a: Node, b: Node) -> Node {
    Node {
        min: std::array::from_fn(|i| max(a.min[i], b.min[i])),
        max: std::array::from_fn(|i| min(a.max[i], b.max[i])),
        ..Default::default()
    }
}
impl Fragment {
    pub(super) fn cut(self, tri: Triangle, k: usize, pos: Float) -> [Option<Self>; 2] {
        // Fragment::Extend puts the point first. On equal coordinates
        // this preserves the existing bound, including its zero sign.
        let extend = |n: &mut Node, p: Vec3| {
            n.min = std::array::from_fn(|i| min(p[i], n.min[i]));
            n.max = std::array::from_fn(|i| max(p[i], n.max[i]));
        };
        let mut bounds = [Node::empty(); 2];
        for p in tri {
            extend(&mut bounds[usize::from(p[k] > pos)], p);
        }
        for j in 0..3 {
            let (a, b) = (tri[j], tri[(j + 1) % 3]);
            if (a[k] <= pos) != (b[k] <= pos) {
                let c = edge(a, b, k, pos);
                for n in &mut bounds {
                    extend(n, c);
                }
            }
        }
        bounds.map(|mut b| {
            if self.clipped {
                b = restrict(self.bounds, b);
            }
            ((0..3).all(|i| b.max[i] >= b.min[i]) && area(b) > 0.).then_some(Self {
                bounds: b,
                id: self.id,
                clipped: true,
            })
        })
    }
}
struct Grid {
    count: usize,
    axis: usize,
    base: Float,
    step: Float,
}
impl Grid {
    fn new(n: Node, k: usize, count: usize) -> Self {
        Self {
            count,
            axis: k,
            base: n.min[k],
            step: (n.max[k] - n.min[k]) / (count as f32 * 0.9999f32) as Float,
        }
    }
    fn bin(&self, p: Vec3) -> usize {
        (((p[self.axis] - self.base) * (1. / self.step)) as usize).min(self.count - 1)
    }
    // Clip once per plane in increasing order. Only the right polygon
    // survives to the next bin. The first cut discards the portion below it.
    fn insert(&self, f: Fragment, g: Geometry<'_>, bins: &mut [Bin]) {
        let k = self.axis;
        let (start, end) = (self.bin(f.bounds.min), self.bin(f.bounds.max));
        bins[start].enter += 1;
        bins[end].exit += 1;
        if start == end {
            bins[start].bounds = union(bins[start].bounds, f.bounds);
            return;
        }
        let mut poly = [[0.; 3]; 6];
        poly[..3].copy_from_slice(&g.triangle(f.id));
        let mut n = 3;
        for plane in start..=end + 1 {
            let pos = self.base + self.step * plane as Float;
            let mut left = Node::empty();
            let mut next = [[0.; 3]; 6];
            let mut count = 0;
            for j in 0..n {
                let (a, b) = (poly[j], poly[(j + 1) % n]);
                let inside = a[k] <= pos;
                if inside {
                    left.grow(a, a);
                } else {
                    next[count] = a;
                    count += 1;
                }
                if inside != (b[k] <= pos) {
                    let c = edge(a, b, k, pos);
                    left.grow(c, c);
                    next[count] = c;
                    count += 1;
                }
            }
            if plane > start {
                if f.clipped {
                    left = restrict(left, f.bounds);
                }
                if area(left) > 0. {
                    let bin = &mut bins[plane - 1];
                    bin.bounds = union(bin.bounds, left);
                }
            }
            if count == 0 {
                break;
            }
            n = count;
            poly = next;
        }
    }
}
#[derive(Clone, Copy)]
struct Plan {
    axis: usize,
    pos: usize,
    score: Float,
    left: Node,
    right: Node,
    nl: usize,
    nr: usize,
    spatial: bool,
}
fn sweep<const BINS: usize>(
    bins: &[Bin; BINS],
    count: usize,
    axis: usize,
    split_cost: SplitCost,
    mut accept: impl FnMut(Plan),
) {
    let mut right = [(Node::empty(), 0); BINS];
    let mut r = Node::empty();
    let mut nr = 0;
    for i in (1..count).rev() {
        r = union(r, bins[i].bounds);
        nr += bins[i].exit;
        right[i] = (r, nr);
    }
    let mut l = Node::empty();
    let mut nl = 0;
    for pos in 0..count - 1 {
        l = union(l, bins[pos].bounds);
        nl += bins[pos].enter;
        let (r, nr) = right[pos + 1];
        accept(Plan {
            left: l,
            right: r,
            nl,
            nr,
            axis,
            pos,
            score: split_cost.score(l, nl, r, nr),
            spatial: false,
        });
    }
}
// Only large nodes warrant additional workers before child tasks exist.
// Merge in source order so equal extrema retain the last operand's zero sign.
fn bin_slices<const N: usize, const BINS: usize>(
    f: &[Fragment],
    workers: usize,
    fill: impl Fn(&[Fragment], &mut [[Bin; BINS]; N]) + Sync,
) -> [[Bin; BINS]; N] {
    let mut bins = [[Bin::empty(); BINS]; N];
    if workers <= 1 || f.len() < 50000 {
        fill(f, &mut bins);
        return bins;
    }
    let tasks = workers.min(f.len().div_ceil(8192));
    let mut chunks = f.chunks(f.len().div_ceil(tasks));
    let first = chunks.next().unwrap();
    std::thread::scope(|scope| {
        let fill = &fill;
        let parts: Vec<_> = chunks
            .map(|chunk| {
                scope.spawn(move || {
                    let mut local = [[Bin::empty(); BINS]; N];
                    fill(chunk, &mut local);
                    local
                })
            })
            .collect();
        fill(first, &mut bins);
        for part in parts {
            let local = part.join().unwrap();
            for (dst, src) in bins.iter_mut().flatten().zip(local.iter().flatten()) {
                dst.enter += src.enter;
                dst.exit += src.exit;
                dst.bounds = union(dst.bounds, src.bounds);
            }
        }
    });
    bins
}
struct Builder<'a> {
    costs: crate::SahCosts,
    g: Geometry<'a>,
    small: Vec3,
    root_area: Float,
    min_overlap: Float,
    skip_smallest: bool,
    force: bool,
    leaf_prims: usize,
}
impl Builder<'_> {
    fn split_cost(&self, n: Node) -> SplitCost {
        SplitCost {
            traversal: self.costs.traversal as Float,
            scale: self.costs.intersection as Float * (1. / area(n)),
        }
    }
    fn choose<const BINS: usize>(
        &self,
        n: Node,
        f: &[Fragment],
        budget: usize,
        count: usize,
        workers: usize,
    ) -> Option<Plan> {
        let extent: Vec3 = std::array::from_fn(|k| n.max[k] - n.min[k]);
        let split_cost = self.split_cost(n);
        let mut best = None;
        let mut score = f.len() as Float * self.costs.intersection as Float;
        let scale = extent.map(|x| count as Float / x);
        let bins = bin_slices::<3, BINS>(f, workers, |f, bins| {
            for item in f {
                let b = item.bounds;
                for k in 0..3 {
                    let j = object_bin(count, b, k, n.min[k], scale[k]);
                    let bin = &mut bins[k][j];
                    bin.enter += 1;
                    bin.exit += 1;
                    bin.bounds = union(bin.bounds, b);
                }
            }
        });
        for k in 0..3 {
            if extent[k] <= self.small[k] {
                continue;
            }
            sweep(&bins[k], count, k, split_cost, |p| {
                if p.score >= score {
                    return;
                }
                score = p.score;
                best = Some(p);
            });
        }
        if budget <= f.len() {
            return best;
        }
        if let Some(p) = best {
            let overlap = Node {
                max: p.left.max,
                min: p.right.min,
                ..Default::default()
            };
            let consider_spatial = area(overlap) / self.root_area > self.min_overlap
                || score >= f.len() as Float * self.costs.intersection as Float;
            if !consider_spatial {
                return best;
            }
        }
        let mut axes = 0u8;
        for k in 0..3 {
            axes |= u8::from(extent[k] > self.small[k]) << k;
        }
        let k = if extent[0] < extent[1] { 0 } else { 1 };
        let smallest = if extent[k] < extent[2] { k } else { 2 };
        axes = crate::partition::spatial_axes(axes, smallest as u8, self.skip_smallest);
        score *= 0.985f32 as Float;
        for k in 0..3 {
            if axes & (1 << k) == 0 {
                continue;
            }
            let grid = Grid::new(n, k, count);
            let [bins] = bin_slices::<1, BINS>(f, workers, |f, bins| {
                for &item in f {
                    grid.insert(item, self.g, &mut bins[0]);
                }
            });
            sweep(&bins, count, k, split_cost, |mut p| {
                if p.score < score && p.nl + p.nr < budget && p.nl > 0 && p.nr > 0 {
                    p.spatial = true;
                    p.left.max[k] = p.right.min[k];
                    score = p.score;
                    best = Some(p);
                }
            });
        }
        best
    }
    fn exact(
        &self,
        n: Node,
        f: &[Fragment],
        out: &mut [Fragment],
    ) -> Option<(Node, Node, usize, usize)> {
        let mut best = f.len() as Float * self.costs.intersection as Float;
        let split_cost = self.split_cost(n);
        let mut plan = None;
        for k in 0..3 {
            if n.max[k] - n.min[k] <= self.small[k] {
                continue;
            }
            let mut keys = [0 as Index; 8];
            for (i, item) in f.iter().enumerate() {
                let b = item.bounds;
                let bits = (b.min[k] + b.max[k]).to_bits();
                let sign = 1 << (Index::BITS - 1);
                let key = if bits & sign == 0 { bits ^ sign } else { !bits };
                keys[i] = crate::partition::fragment_key(key as u64, i as u64) as Index;
            }
            keys[..f.len()].sort_unstable();
            let order = keys.map(|key| (key & 7) as usize);
            let mut right = [Node::empty(); 8];
            let mut r = Node::empty();
            for j in (1..f.len()).rev() {
                r = union(r, f[order[j]].bounds);
                right[j] = r;
            }
            let mut l = Node::empty();
            for j in 1..f.len() {
                l = union(l, f[order[j - 1]].bounds);
                let c = split_cost.score(l, j, right[j], f.len() - j);
                if c >= best {
                    continue;
                }
                best = c;
                plan = Some((l, right[j], j, order));
            }
        }
        let (l, r, a, order) = plan?;
        for j in 0..a {
            out[j] = f[order[j]];
        }
        let mut b = out.len();
        for j in a..f.len() {
            b -= 1;
            out[b] = f[order[j]];
        }
        Some((l, r, a, b))
    }
}
fn object_bin(count: usize, b: Node, k: usize, base: Float, scale: Float) -> usize {
    ((((b.min[k] + b.max[k]) * 0.5 - base) * scale) as usize).min(count - 1)
}

fn bounds(f: &[Fragment]) -> Node {
    f.iter().fold(Node::empty(), |n, v| union(n, v.bounds))
}

impl Plan {
    fn crossing(
        &mut self,
        g: Geometry<'_>,
        split_cost: SplitCost,
        f: Fragment,
    ) -> [Option<Fragment>; 2] {
        if self.nr > 1 {
            let l = union(self.left, f.bounds);
            let score = split_cost.score(l, self.nl, self.right, self.nr - 1);
            if score <= self.score {
                self.nr -= 1;
                self.left = l;
                self.score = score;
                return [Some(f), None];
            }
        }
        if self.nl > 1 {
            let r = union(self.right, f.bounds);
            let score = split_cost.score(self.left, self.nl - 1, r, self.nr);
            if score <= self.score {
                self.nl -= 1;
                self.right = r;
                self.score = score;
                return [None, Some(f)];
            }
        }
        match f.cut(g.triangle(f.id), self.axis, self.left.max[self.axis]) {
            pair @ [Some(_), Some(_)] => pair,
            [Some(_), None] => [Some(f), None],
            _ => [None, Some(f)],
        }
    }
}

impl Builder<'_> {
    fn partition<const BINS: usize>(
        &self,
        n: Node,
        f: &[Fragment],
        out: &mut [Fragment],
        count: usize,
        workers: usize,
    ) -> Option<(Node, Node, usize, usize)> {
        let mut a = 0;
        let mut b = out.len();
        let plan = if f.len() <= 8 {
            if let Some(exact) = self.exact(n, f, out) {
                return Some(exact);
            }
            None
        } else {
            self.choose::<BINS>(n, f, b, count, workers)
        };
        if let Some(mut p) = plan {
            let k = p.axis;
            if !p.spatial {
                let scale = count as Float / (n.max[k] - n.min[k]);
                for &item in f {
                    if object_bin(count, item.bounds, k, n.min[k], scale) <= p.pos {
                        out[a] = item;
                        a += 1;
                    } else {
                        b -= 1;
                        out[b] = item;
                    }
                }
                if a > 0 && b < out.len() {
                    return Some((p.left, p.right, a, b));
                }
            } else {
                let grid = Grid::new(n, k, count);
                let split_cost = self.split_cost(n);
                for &item in f {
                    let pair = if grid.bin(item.bounds.max) <= p.pos {
                        [Some(item), None]
                    } else if grid.bin(item.bounds.min) > p.pos {
                        [None, Some(item)]
                    } else {
                        p.crossing(self.g, split_cost, item)
                    };
                    if let Some(l) = pair[0] {
                        out[a] = l;
                        a += 1;
                    }
                    if let Some(r) = pair[1] {
                        b -= 1;
                        out[b] = r;
                    }
                }
            }
        } else if self.force {
            let [x, y, z] = std::array::from_fn(|k| (n.max[k] - n.min[k]).abs());
            let mut k = if x > y { 0 } else { 1 };
            if z > x.max(y) {
                k = 2;
            }
            let side = |v: &Fragment| v.bounds.min[k] + v.bounds.max[k] < n.min[k] + n.max[k];
            let count = f.iter().filter(|v| side(v)).count();
            for (i, &item) in f.iter().enumerate() {
                if if count == 0 || count == f.len() {
                    i < f.len() / 2
                } else {
                    side(&item)
                } {
                    out[a] = item;
                    a += 1;
                } else {
                    b -= 1;
                    out[b] = item;
                }
            }
            return Some((
                bounds(&out[..a]),
                out[b..]
                    .iter()
                    .rev()
                    .fold(Node::empty(), |n, v| union(n, v.bounds)),
                a,
                b,
            ));
        } else {
            return None;
        }
        if a == 0 || b == out.len() {
            if !self.force {
                return None;
            }
            if a == 0 {
                a = (out.len() - b) / 2;
                out.copy_within(b..b + a, 0);
                b += a;
            } else {
                let count = a / 2;
                b -= count;
                a -= count;
                out.copy_within(a..a + count, b);
            }
        }
        Some((bounds(&out[..a]), bounds(&out[b..]), a, b))
    }

    // Ping-pong between the two scratch arrays. Each child receives half the
    // unoccupied space, exactly as with the original absolute slice offsets.
    fn build<const EVEN: usize, const ODD: usize>(
        &self,
        nodes: &mut Vec<Node>,
        i: usize,
        ids: &mut Vec<Index>,
        work: Work<'_>,
        workers: usize,
    ) {
        let Work {
            src,
            dst,
            start,
            bins,
        } = work;
        let n = nodes[i];
        let count = n.tri_count as usize;
        let from = n.left_first as usize - start;
        let active = &src[from..from + count];
        let plan = if count > self.leaf_prims.max(1) {
            // Use exact-size arrays for compile-time builds and the active
            // prefix of the larger buffer for runtime-selected counts.
            let active_bins = if EVEN == 128 { bins[0] } else { EVEN };
            self.partition::<EVEN>(n, active, dst, active_bins, workers)
        } else {
            None
        };
        let Some((mut l, mut r, a, b)) = plan else {
            // Left-first allocation already gives the compact node order.
            nodes[i].left_first = ids.len() as Index;
            ids.extend(active.iter().map(|f| f.id));
            return;
        };
        l.left_first = start as Index;
        l.tri_count = a as Index;
        r.left_first = (start + b) as Index;
        r.tri_count = (dst.len() - b) as Index;
        let child = nodes.len();
        nodes[i].tri_count = 0;
        nodes[i].left_first = child as Index;
        nodes.extend([l, r]);
        let mid = crate::partition::slack_cut(a, b);
        let (sa, sb) = src.split_at_mut(mid);
        let (da, db) = dst.split_at_mut(mid);

        let left = Work {
            src: da,
            dst: sa,
            bins: [bins[1], bins[0]],
            start,
        };
        let right = Work {
            src: db,
            dst: sb,
            bins: [bins[1], bins[0]],
            start: start + mid,
        };
        if workers > 1 && count >= 5000 {
            let (lw, rw) = crate::partition::worker_split(workers);
            std::thread::scope(|scope| {
                let handle = scope.spawn(move || {
                    let mut part = vec![r];
                    let mut refs = Vec::with_capacity(r.tri_count as usize);
                    self.build::<ODD, EVEN>(&mut part, 0, &mut refs, right, rw);
                    (part, refs)
                });
                self.build::<ODD, EVEN>(nodes, child, ids, left, lw);
                let (mut part, refs) = handle.join().unwrap();
                for n in &mut part {
                    if n.is_leaf() {
                        n.left_first += ids.len() as Index;
                    }
                }
                ids.extend_from_slice(&refs);
                merge_subtree(nodes, child + 1, part);
            });
        } else {
            self.build::<ODD, EVEN>(nodes, child, ids, left, 1);
            self.build::<ODD, EVEN>(nodes, child + 1, ids, right, 1);
        }
    }
}
struct Work<'a> {
    src: &'a mut [Fragment],
    dst: &'a mut [Fragment],
    bins: [usize; 2],
    start: usize,
}
#[path = "hq_api.rs"]
mod api;
impl<'a> Bvh<'a> {
    pub(super) fn spatial_build<const EVEN: usize, const ODD: usize>(
        geometry: Geometry<'a>,
        options: crate::HqOptions,
    ) -> Self {
        Self::spatial_build_tuned::<EVEN, ODD>(
            geometry,
            options,
            1e-3,
            true,
            [EVEN, ODD],
            Default::default(),
        )
    }
    pub(super) fn spatial_build_tuned<const EVEN: usize, const ODD: usize>(
        geometry: Geometry<'a>,
        options: crate::HqOptions,
        min_overlap: f32,
        skip_smallest: bool,
        bins: [usize; 2],
        costs: crate::SahCosts,
    ) -> Self {
        const {
            assert!(EVEN >= 2 && EVEN <= 128 && ODD >= 2 && ODD <= 128);
        }
        let threads = options.threads;
        let count = geometry.count();
        assert!(count > 0 && count <= Index::MAX as usize / 3);
        let capacity = count + count / 2;
        let workers = spatial_workers(count, threads);
        let (root, mut src) = prepare(geometry, capacity, workers);
        let mut dst = vec![Fragment::default(); capacity];
        let mut indices = Vec::with_capacity(capacity);
        let mut nodes = Vec::with_capacity(2 * count);
        nodes.extend([root, Node::default()]);
        let small = std::array::from_fn(|k| (root.max[k] - root.min[k]) * 1e-7f32 as Float);
        let builder = Builder {
            costs,
            g: geometry,
            root_area: area(root),
            min_overlap: min_overlap as Float,
            skip_smallest,
            small,
            force: options.keep_splitting,
            leaf_prims: options.leaf_prims as usize,
        };
        builder.build::<EVEN, ODD>(
            &mut nodes,
            0,
            &mut indices,
            Work {
                src: &mut src,
                dst: &mut dst,
                start: 0,
                bins,
            },
            workers,
        );
        // Upstream Compact returns immediately for a single root leaf.
        if nodes[0].is_leaf() {
            indices.resize(capacity, 0);
        }
        Self {
            geometry,
            nodes,
            indices,
            costs,
            saved_settings: None,
            leaf_limit: if options.keep_splitting {
                options.leaf_prims.max(1) as Index
            } else {
                0
            },
            ordered: true,
            refittable: false,
            tri_count: geometry.count() as Index,
            spatial: true,
            watertight: false,
            opacity: None,
        }
    }
}

#[path = "presplit.rs"]
pub(super) mod presplit;

pub(super) fn spatial_workers(n: usize, limit: usize) -> usize {
    if n < 5000 || (limit == 0 && n < 50000) {
        1
    } else {
        crate::parallel::workers(limit)
    }
}

// Initialize independent contiguous ranges. Combining the per-range bounds
// in ascending order retains the last input's sign on equal zero extrema.
fn prepare(g: Geometry<'_>, capacity: usize, workers: usize) -> (Node, Vec<Fragment>) {
    let n = g.count();
    let tasks = workers.min(n.div_ceil(8192));
    let mut src = Vec::with_capacity(capacity);
    let mut root = Node::empty();
    if tasks == 1 {
        for id in 0..n as Index {
            let bounds = g.fragment(id);
            root.grow(bounds.min, bounds.max);
            src.push(Fragment {
                bounds,
                id,
                clipped: false,
            });
        }
        src.resize(capacity, Fragment::default());
    } else {
        src.resize(capacity, Fragment::default());
        let size = n.div_ceil(tasks);
        let fill = |chunk: &mut [Fragment], start: usize| {
            let mut result = Node::empty();
            for (i, f) in chunk.iter_mut().enumerate() {
                let id = (start + i) as Index;
                let bounds = g.fragment(id);
                result.grow(bounds.min, bounds.max);
                *f = Fragment {
                    bounds,
                    id,
                    clipped: false,
                };
            }
            result
        };
        std::thread::scope(|scope| {
            let mut chunks = src[..n].chunks_mut(size).enumerate();
            let (_, first) = chunks.next().unwrap();
            let handles: Vec<_> = chunks
                .map(|(i, chunk)| scope.spawn(move || fill(chunk, i * size)))
                .collect();
            root = fill(first, 0);
            for h in handles {
                root = union(root, h.join().unwrap());
            }
        });
    }
    root.tri_count = n as Index;
    (root, src)
}
