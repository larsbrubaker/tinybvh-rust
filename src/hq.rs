// Binned SBVH, tiny_bvh_base.h BuildHQTask. A fragment stores the original
// triangle ID even after multiple clips. Disjoint child slices share slack.
use super::{
    geometry::Geometry,
    tree::{max, merge_subtree, min},
    Bvh, Float, Fragment, Index, Node, Triangle, Vec3, FAR,
};

// Keep the common counts inline. A zero inline capacity selects a heap
// row so changing MAXHQBINS doesn't inflate recursive worker stacks.
#[derive(Clone)]
struct Row<T, const B: usize> {
    inline: [T; B],
    extra: Vec<T>,
}
impl<T: Copy, const B: usize> Row<T, B> {
    fn new(value: T, active: usize) -> Self {
        Self {
            inline: [value; B],
            extra: if B == 0 {
                vec![value; active]
            } else {
                Vec::new()
            },
        }
    }
}
impl<T, const B: usize> std::ops::Deref for Row<T, B> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if B == 0 {
            &self.extra
        } else {
            &self.inline
        }
    }
}
impl<T, const B: usize> std::ops::DerefMut for Row<T, B> {
    fn deref_mut(&mut self) -> &mut [T] {
        if B == 0 {
            &mut self.extra
        } else {
            &mut self.inline
        }
    }
}
type Bins<const B: usize, const NEON: bool> = Row<Bin<NEON>, B>;
fn empty_bins<const B: usize, const NEON: bool, const N: usize>(
    active: usize,
) -> [Bins<B, NEON>; N] {
    std::array::from_fn(|_| Row::new(Bin::empty(), active))
}

#[derive(Clone, Copy)]
struct Bin<const NEON: bool> {
    bounds: Node,
    enter: usize,
    exit: usize,
}
impl<const NEON: bool> Bin<NEON> {
    // ARM specializes the BinBox helpers for both precisions. Fragment
    // setup, forced splits and recomputed spatial bounds use ordinary
    // vector min/max even when these helpers use NEON.
    #[inline]
    fn merge(mut a: Node, b: Node) -> Node {
        super::tree::grow::<NEON>(&mut a, b.min, b.max);
        a
    }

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
    super::math::half_area(std::array::from_fn(|k| b.max[k] - b.min[k]))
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
        let mut halves = [Self {
            clipped: 1,
            ..Self::new(Node::empty(), self.id)
        }; 2];
        let sides =
            crate::hq_tasks::split_sides(tri[0][k] <= pos, tri[1][k] <= pos, tri[2][k] <= pos);
        for j in 0..3 {
            halves[sides[j]].extend(tri[j]);
        }
        for j in 0..3 {
            let next = crate::hq_tasks::next_vertex(j, 3);
            if sides[j] != sides[next] {
                let c = edge(tri[j], tri[next], k, pos);
                for half in &mut halves {
                    half.extend(c);
                }
            }
        }
        halves.map(|mut half| {
            if self.clipped != 0 {
                let b = restrict(self.bounds(), half.bounds());
                half.min = b.min;
                half.max = b.max;
            }
            ((0..3).all(|i| half.max[i] >= half.min[i]) && area(half.bounds()) > 0.).then_some(half)
        })
    }
}
struct Grid {
    count: usize,
    axis: usize,
    base: Float,
    step: Float,
    inverse: Float,
}
impl Grid {
    fn new(n: Node, k: usize, count: usize) -> Self {
        let step = (n.max[k] - n.min[k]) / (count as f32 * 0.9999f32) as Float;
        Self {
            count,
            axis: k,
            base: n.min[k],
            step,
            inverse: 1. / step,
        }
    }
    fn bin(&self, p: Vec3) -> usize {
        (((p[self.axis] - self.base) * self.inverse) as usize).min(self.count - 1)
    }
    // Clip once per plane in increasing order. Only the right polygon
    // survives to the next bin. The first cut discards the portion below it.
    fn insert<const NEON: bool>(&self, f: Fragment, g: Geometry<'_>, bins: &mut [Bin<NEON>]) {
        match self.axis {
            0 => self.insert_axis::<0, NEON>(f, g, bins),
            1 => self.insert_axis::<1, NEON>(f, g, bins),
            2 => self.insert_axis::<2, NEON>(f, g, bins),
            _ => unreachable!("a triangle has three axes"),
        }
    }
    fn insert_axis<const K: usize, const NEON: bool>(
        &self,
        f: Fragment,
        g: Geometry<'_>,
        bins: &mut [Bin<NEON>],
    ) {
        let k = K;
        let (start, end) = (self.bin(f.min), self.bin(f.max));
        bins[start].enter += 1;
        bins[end].exit += 1;
        if start == end {
            bins[start].bounds = Bin::<NEON>::merge(bins[start].bounds, f.bounds());
            return;
        }
        let [a, b, c] = g.triangle(f.id);
        // Only the first n entries are live. Swap buffers so that every
        // plane reads the previous result in exactly its emitted order.
        let mut poly = &mut [a, b, c, [0.; 3], [0.; 3], [0.; 3]];
        let mut next = &mut [[0.; 3]; 6];
        let mut n = 3;
        for plane in start..=end + 1 {
            let pos = self.base + self.step * plane as Float;
            // Unclipped bounds enclose the original triangle. A plane
            // strictly below it passes every vertex to the right. At the
            // far plane equality belongs to the left. Previously clipped
            // fragments can have original vertices outside their bounds.
            if plane == start && f.clipped == 0 && pos < f.min[k] {
                continue;
            }
            if plane == end + 1 && f.clipped == 0 && f.max[k] <= pos {
                let mut left = Node::empty();
                for &a in &poly[..n] {
                    left.grow(a, a);
                }
                if area(left) > 0. {
                    bins[end].bounds = Bin::<NEON>::merge(bins[end].bounds, left);
                }
                break;
            }
            let mut left = Node::empty();
            let mut count = 0;
            for j in 0..n {
                let (a, b) = (poly[j], poly[crate::hq_tasks::next_vertex(j, n)]);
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
                if f.clipped != 0 {
                    left = restrict(left, f.bounds());
                }
                if area(left) > 0. {
                    let bin = &mut bins[plane - 1];
                    bin.bounds = Bin::<NEON>::merge(bin.bounds, left);
                }
            }
            if count == 0 {
                break;
            }
            n = count;
            std::mem::swap(&mut poly, &mut next);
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
fn sweep<const BINS: usize, const NEON: bool>(
    bins: &Bins<BINS, NEON>,
    count: usize,
    axis: usize,
    split_cost: SplitCost,
    mut accept: impl FnMut(Plan),
) {
    let mut right = Row::<_, BINS>::new((Node::empty(), 0), count);
    let mut r = Node::empty();
    let mut nr = 0;
    for i in (1..count).rev() {
        r = Bin::<NEON>::merge(r, bins[i].bounds);
        nr += bins[i].exit;
        right[i] = (r, nr);
    }
    let mut l = Node::empty();
    let mut nl = 0;
    for pos in 0..count - 1 {
        l = Bin::<NEON>::merge(l, bins[pos].bounds);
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
// Scalar bins need source order to preserve the last operand on ties.
fn bin_slices<const N: usize, const BINS: usize, const NEON: bool>(
    f: &[Fragment],
    workers: usize,
    count: usize,
    fill: impl Fn(&[Fragment], &mut [Bins<BINS, NEON>; N]) + Sync,
) -> [Bins<BINS, NEON>; N] {
    let mut bins = empty_bins(count);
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
                    let mut local = empty_bins(count);
                    fill(chunk, &mut local);
                    local
                })
            })
            .collect();
        fill(first, &mut bins);
        for part in parts {
            let local = part.join().unwrap();
            for (dst, src) in bins
                .iter_mut()
                .flat_map(|row| row.iter_mut())
                .zip(local.iter().flat_map(|row| row.iter()))
            {
                dst.enter += src.enter;
                dst.exit += src.exit;
                dst.bounds = Bin::<NEON>::merge(dst.bounds, src.bounds);
            }
        }
    });
    bins
}
#[path = "hq_schedule.rs"]
mod schedule;

#[derive(Clone, Copy)]
struct Builder<'a, const NEON: bool> {
    ctx: Option<crate::BvhContext<'static>>,
    costs: crate::SahCosts,
    g: Geometry<'a>,
    small: Vec3,
    root_area: Float,
    min_overlap: Float,
    skip_smallest: bool,
    force: bool,
    leaf_prims: usize,
}
impl<const NEON: bool> Builder<'_, NEON> {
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
        mut scratch: Option<&mut storage::Bins>,
    ) -> Option<Plan> {
        let extent: Vec3 = std::array::from_fn(|k| n.max[k] - n.min[k]);
        let split_cost = self.split_cost(n);
        let mut best = None;
        let mut score = f.len() as Float * self.costs.intersection as Float;
        let scale = extent.map(|x| count as Float / x);
        let fill = |f: &[Fragment], bins: &mut [Bins<BINS, NEON>; 3]| {
            for item in f {
                let b = item.bounds();
                for k in 0..3 {
                    let j = object_bin(count, b, k, n.min[k], scale[k]);
                    let bin = &mut bins[k][j];
                    bin.enter += 1;
                    bin.exit += 1;
                    bin.bounds = Bin::<NEON>::merge(bin.bounds, b);
                }
            }
        };
        let sliced = self
            .ctx
            .as_ref()
            .filter(|_| crate::hq_tasks::bins(f.len()) > 1);
        let bins = match sliced {
            Some(ctx) => schedule::objects(f, ctx, count, scratch.as_deref_mut(), fill),
            None => bin_slices(f, workers, count, fill),
        };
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
        for (k, &width) in extent.iter().enumerate() {
            axes |= u8::from(width > self.small[k]) << k;
        }
        let k = if extent[0] < extent[1] { 0 } else { 1 };
        let smallest = if extent[k] < extent[2] { k } else { 2 };
        axes = crate::partition::spatial_axes(axes, smallest as u8, self.skip_smallest);
        score *= 0.985f32 as Float;
        let parallel = sliced
            .map(|ctx| schedule::spatial::<BINS, NEON>(f, ctx, self.g, n, count, axes, scratch));
        for k in 0..3 {
            if axes & (1 << k) == 0 {
                continue;
            }
            let local;
            let bins = if let Some(parts) = &parallel {
                &parts[k]
            } else {
                let grid = Grid::new(n, k, count);
                local = bin_slices::<1, BINS, NEON>(f, workers, count, |f, bins| {
                    for &item in f {
                        grid.insert(item, self.g, &mut bins[0]);
                    }
                });
                &local[0]
            };
            sweep(bins, count, k, split_cost, |mut p| {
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
}

#[path = "hq_exact.rs"]
mod exact;

fn object_bin(count: usize, b: Node, k: usize, base: Float, scale: Float) -> usize {
    ((((b.min[k] + b.max[k]) * 0.5 - base) * scale) as usize).min(count - 1)
}

fn bounds(f: &[Fragment]) -> Node {
    f.iter().fold(Node::empty(), |n, v| union(n, v.bounds()))
}

impl Plan {
    fn crossing(
        &mut self,
        g: Geometry<'_>,
        split_cost: SplitCost,
        f: Fragment,
    ) -> [Option<Fragment>; 2] {
        if self.nr > 1 {
            let l = union(self.left, f.bounds());
            let score = split_cost.score(l, self.nl, self.right, self.nr - 1);
            if score <= self.score {
                self.nr -= 1;
                self.left = l;
                self.score = score;
                return [Some(f), None];
            }
        }
        if self.nl > 1 {
            let r = union(self.right, f.bounds());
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

impl<const NEON: bool> Builder<'_, NEON> {
    fn partition<const BINS: usize>(
        &self,
        n: Node,
        f: &[Fragment],
        out: &mut [Fragment],
        count: usize,
        workers: usize,
        scratch: Option<&mut storage::Bins>,
    ) -> Option<(Node, Node, usize, usize)> {
        let mut a = 0;
        let mut b = out.len();
        let plan = if f.len() <= 8 {
            if let Some(exact) = self.exact(n, f, out) {
                return Some(exact);
            }
            None
        } else {
            self.choose::<BINS>(n, f, b, count, workers, scratch)
        };
        if let Some(mut p) = plan {
            let k = p.axis;
            if !p.spatial {
                let scale = count as Float / (n.max[k] - n.min[k]);
                for &item in f {
                    if object_bin(count, item.bounds(), k, n.min[k], scale) <= p.pos {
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
                    let pair = if grid.bin(item.max) <= p.pos {
                        [Some(item), None]
                    } else if grid.bin(item.min) > p.pos {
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
            let side = |v: &Fragment| v.min[k] + v.max[k] < n.min[k] + n.max[k];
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
                    .fold(Node::empty(), |n, v| union(n, v.bounds())),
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
}

#[path = "hq_build.rs"]
mod build;
use build::Work;

impl<'a> Bvh<'a> {
    pub(super) fn spatial_build<const EVEN: usize, const ODD: usize>(
        geometry: Geometry<'a>,
        options: crate::HqOptions,
    ) -> Self {
        const {
            assert!(EVEN >= 2 && ODD >= 2);
            assert!(EVEN < u32::MAX as usize / 96 && ODD < u32::MAX as usize / 96);
        }
        let build = if EVEN > 128 || ODD > 128 {
            Self::spatial_build_tuned::<0, 0, false>
        } else {
            Self::spatial_build_tuned::<EVEN, ODD, false>
        };
        let mut tree = build(
            geometry,
            options,
            1e-3,
            true,
            [EVEN, ODD],
            Default::default(),
            Default::default(),
        );
        // BuildHQ's ScopedFlag restores useSpatialSplits before Save.
        let (hq_bins, hq_odd_even) = crate::reload_policy::hq_encoding(EVEN, ODD);
        let settings = crate::BuildSettings {
            simd: None,
            threads: options.threads,
            keep_splitting: options.keep_splitting,
            hq_leaf_prims: options.leaf_prims,
            hq_bins,
            hq_odd_even,
            ..Default::default()
        };
        tree.saved_settings = Some(Box::new(settings.into()));
        tree
    }
    pub(super) fn spatial_build_tuned<const EVEN: usize, const ODD: usize, const NEON: bool>(
        geometry: Geometry<'a>,
        options: crate::HqOptions,
        min_overlap: f32,
        skip_smallest: bool,
        bins: [usize; 2],
        costs: crate::SahCosts,
        mut pool: super::tree::BuildPool,
    ) -> Self {
        let threads = options.threads;
        let count = geometry.count();
        assert!(count > 0 && count <= Index::MAX as usize / 3);
        let capacity = count + count / 2;
        let context = pool.context;
        let workers = if context.is_some() {
            1
        } else {
            spatial_workers(count, threads)
        };
        let threaded_build = pool.use_threads(count, threads);
        let threaded = context.filter(|_| threaded_build);
        let mut supplied = pool.supplied.take().and_then(|s| s.spatial.take());
        let (root, mut src, mut jobs) = if let Some(s) = &mut supplied {
            (s.root, std::mem::take(&mut s.src), s.jobs.take())
        } else if let Some(ctx) = &threaded {
            let mut src = vec![Fragment::default(); capacity];
            let (root, jobs) = schedule::prepare(geometry, &mut src, Fragment::new, ctx);
            (root, src, Some(jobs))
        } else {
            let (root, src) = prepare(geometry, capacity, workers);
            (root, src, None)
        };
        let mut local = Vec::new();
        let dst = if let Some(s) = &mut supplied {
            s.tmp.vector()
        } else {
            local.resize(capacity, Fragment::default());
            &mut local
        };
        let slots = crate::reload_policy::node_slots(count, false).expect("SBVH pool overflow");
        let (mut nodes, mut indices) = pool.buffers(slots);
        nodes.extend([root, Node::default()]);
        let small = std::array::from_fn(|k| (root.max[k] - root.min[k]) * 1e-7f32 as Float);
        let builder = Builder::<NEON> {
            ctx: threaded,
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
                dst,
                start: 0,
                bins,
            },
            workers,
            jobs.as_mut(),
        );
        // Jobs own their spans. The local bin buffers are released before
        // the barrier, the supplied partition array immediately after it.
        drop(src);
        let external = supplied.is_some();
        drop(local);

        if let (Some(ctx), Some(mut jobs)) = (threaded, jobs) {
            if let Some(c) = &jobs.counters {
                c.publish(nodes.len() - 2, indices.len());
            }
            drop(jobs.scratch.take());
            ctx.barrier();
            drop(supplied.take());
            let counters = jobs.counters.clone();
            jobs.join(&mut nodes, &mut indices);
            if let Some(c) = counters {
                c.finish(nodes.len(), indices.len());
            }
        }
        // Each successful two-sided clip adds one live reference. Read
        // that count before padding an unsplit root to its reserved size.
        let next_frag = Index::try_from(indices.len()).expect("fragment counter overflow");
        // Upstream Compact returns immediately for a single root leaf.
        if nodes[0].is_leaf() {
            indices.resize(capacity, 0);
        }
        let mut tree = Self {
            geometry: geometry.into(),
            nodes,
            indices,
            costs,
            pool: Some(slots),
            reusable_pool: true,
            threaded_build,
            next_frag,
            saved_settings: None,
            leaf_limit: crate::reload_policy::build_leaf_hint(
                options.keep_splitting,
                options.leaf_prims,
            ) as Index,
            ordered: true,
            refittable: false,
            tri_count: geometry.count() as Index,
            spatial: true,
            over_indices: geometry.indexed(),
            watertight: false,
            opacity: None,
        };
        // Compact uses PoolAvailable independently of build job hooks.
        if let Some(ctx) = context.filter(|c| {
            !external && threads != 1 && (threaded.is_some() || c.parallel_for.is_some())
        }) {
            tree.compact_with_context(true, &ctx);
        }
        tree
    }
}

#[path = "presplit.rs"]
pub(super) mod presplit;
#[path = "hq_storage.rs"]
pub(super) mod storage;
use storage::native as prepare;

pub(super) fn spatial_workers(n: usize, limit: usize) -> usize {
    if n < 5000 || (limit == 0 && n < 50000) {
        1
    } else {
        crate::parallel::workers(limit)
    }
}

#[path = "hq_api.rs"]
mod api;

#[cfg(test)]
#[path = "hq_clip_test.rs"]
mod clip_test;
