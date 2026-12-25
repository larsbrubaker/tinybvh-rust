// Portable renditions of the ARM and x86 BuildSIMDSubtree kernels.
// Keep NEON's split choices separate from the scalar builder.
use super::{
    geometry::{Faces, Geometry},
    BonsaiOptions, Bvh, Node, Triangle, Vec3, VertexSlice, FAR,
};

#[path = "neon_context.rs"]
pub(super) mod context;

#[path = "neon_zero.rs"]
mod zero;
use zero::has_negative_zero;

/// The two single-precision SIMD construction algorithms in TinyBVH.
/// Both are available on every host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdBuilder {
    Neon,
    Avx,
}

impl SimdBuilder {
    /// Native builder used by the default BuildSettings for f32 triangles.
    pub fn native() -> Option<Self> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if is_x86_feature_detected!("avx") {
            return Some(Self::Avx);
        }
        cfg!(target_arch = "aarch64").then_some(Self::Neon)
    }
}

/// Settings for the single-precision BuildSIMD entry points.
#[derive(Clone, Copy, Debug)]
pub struct SimdBuildOptions {
    pub builder: SimdBuilder,
    /// None selects binned SAH without the Bonsai grid.
    pub bonsai: Option<BonsaiOptions>,
    /// Optional extra fragment budget as a fraction of the triangle count.
    pub presplit_factor: Option<f32>,
    /// Remove duplicate references within leaves after presplitting.
    pub presplit_post_pass: bool,
    /// Select Bonsai HQ when Bonsai is enabled. Its adaptive partitions
    /// replace the fixed grid and the separate presplitting stage.
    pub spatial_splits: bool,
    pub keep_splitting: bool,
    /// Zero uses the available CPU count. One disables worker threads.
    pub threads: usize,
}
impl SimdBuildOptions {
    /// Upstream defaults for the requested architecture, including Bonsai.
    pub fn new(builder: SimdBuilder) -> Self {
        Self {
            builder,
            bonsai: Some(BonsaiOptions::default()),
            presplit_factor: None,
            presplit_post_pass: true,
            spatial_splits: false,
            keep_splitting: false,
            threads: 0,
        }
    }
}

impl<'a> Bvh<'a> {
    /// Build a triangle soup with the requested SIMD construction settings.
    pub fn build_simd(mesh: &'a [Triangle], options: SimdBuildOptions) -> Self {
        Self::simd(Geometry::Soup(mesh), options)
    }
    /// Build a SIMD tree over shared vertices and triangle indices.
    pub fn build_simd_indexed(
        vertices: &'a [Vec3],
        faces: &'a [[u32; 3]],
        options: SimdBuildOptions,
    ) -> Self {
        Self::simd(Geometry::Indexed(vertices, faces), options)
    }
    /// Build a SIMD tree over interleaved vertex records, optionally indexed.
    pub fn build_simd_strided(
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[u32; 3]]>,
        options: SimdBuildOptions,
    ) -> Self {
        Self::simd(
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            options,
        )
    }
    /// Use the ARM builder's partition order, including exact small splits.
    /// Safe Rust on all CPUs. No target intrinsics required.
    pub fn build_neon(mesh: &'a [Triangle], threads: usize, force: bool) -> Self {
        Self::simple(
            SimdBuilder::Neon,
            Geometry::Soup(mesh),
            threads,
            force,
            None,
        )
    }
    /// Default ARM Bonsai grid, pruning and binned top tree.
    pub fn build_bonsai(mesh: &'a [Triangle], threads: usize, force: bool) -> Self {
        Self::build_bonsai_with_options(mesh, threads, force, BonsaiOptions::default())
    }
    pub fn build_bonsai_with_options(
        mesh: &'a [Triangle],
        threads: usize,
        force: bool,
        options: BonsaiOptions,
    ) -> Self {
        Self::simple(
            SimdBuilder::Neon,
            Geometry::Soup(mesh),
            threads,
            force,
            Some(options),
        )
    }
    /// ARM binned builder over shared vertices. Face order determines primitive IDs.
    pub fn build_neon_indexed(
        vertices: &'a [Vec3],
        faces: &'a [[u32; 3]],
        threads: usize,
        force: bool,
    ) -> Self {
        Self::simple(
            SimdBuilder::Neon,
            Geometry::Indexed(vertices, faces),
            threads,
            force,
            None,
        )
    }
    /// ARM Bonsai builder over shared vertices.
    pub fn build_bonsai_indexed(
        vertices: &'a [Vec3],
        faces: &'a [[u32; 3]],
        threads: usize,
        force: bool,
    ) -> Self {
        Self::simple(
            SimdBuilder::Neon,
            Geometry::Indexed(vertices, faces),
            threads,
            force,
            Some(BonsaiOptions::default()),
        )
    }
    /// ARM binned builder over interleaved records, optionally indexed.
    pub fn build_neon_strided(
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[u32; 3]]>,
        threads: usize,
        force: bool,
    ) -> Self {
        Self::simple(
            SimdBuilder::Neon,
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            threads,
            force,
            None,
        )
    }
    /// ARM Bonsai builder over interleaved records, optionally indexed.
    pub fn build_bonsai_strided(
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[u32; 3]]>,
        threads: usize,
        force: bool,
    ) -> Self {
        Self::simple(
            SimdBuilder::Neon,
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            threads,
            force,
            Some(BonsaiOptions::default()),
        )
    }
    /// AVX binned builder. Use one worker for serial x86 primitive order.
    /// Threaded builds partition large nodes in depth-dependent slices,
    /// which can change the first primitive hit on equal-distance ties.
    pub fn build_avx(mesh: &'a [Triangle], threads: usize, force: bool) -> Self {
        Self::simple(SimdBuilder::Avx, Geometry::Soup(mesh), threads, force, None)
    }
    /// AVX binned builder over shared vertices.
    pub fn build_avx_indexed(
        vertices: &'a [Vec3],
        faces: &'a [[u32; 3]],
        threads: usize,
        force: bool,
    ) -> Self {
        Self::simple(
            SimdBuilder::Avx,
            Geometry::Indexed(vertices, faces),
            threads,
            force,
            None,
        )
    }
    /// AVX binned builder over strided vertex records with optional indices.
    pub fn build_avx_strided(
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[u32; 3]]>,
        threads: usize,
        force: bool,
    ) -> Self {
        Self::simple(
            SimdBuilder::Avx,
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            threads,
            force,
            None,
        )
    }
    fn simple(
        builder: SimdBuilder,
        geometry: Geometry<'a>,
        threads: usize,
        keep_splitting: bool,
        bonsai: Option<BonsaiOptions>,
    ) -> Self {
        Self::simd(
            geometry,
            SimdBuildOptions {
                threads,
                keep_splitting,
                bonsai,
                ..SimdBuildOptions::new(builder)
            },
        )
    }
    pub(super) fn simd(geometry: Geometry<'a>, options: SimdBuildOptions) -> Self {
        let mut tree =
            Self::simd_weighted(geometry, options, Default::default(), Default::default());
        let settings = crate::BuildSettings {
            simd: Some(options.builder),
            binned_bvh: options.bonsai.is_none(),
            bonsai: options.bonsai.unwrap_or_default(),
            use_spatial_splits: options.spatial_splits,
            presplit_factor: options.presplit_factor,
            presplit_post_pass: options.presplit_post_pass,
            keep_splitting: options.keep_splitting,
            threads: options.threads,
            ..Default::default()
        };
        tree.saved_settings = Some(Box::new(settings.into()));
        tree
    }
    pub(super) fn simd_weighted(
        geometry: Geometry<'a>,
        options: SimdBuildOptions,
        costs: crate::SahCosts,
        pool: super::tree::BuildPool,
    ) -> Self {
        if options.builder == SimdBuilder::Avx {
            return Self::prepare::<false, true>(geometry, options, costs, pool);
        }
        // Only signed zero can distinguish total order from ordinary
        // comparisons on finite geometry. Ignore padding in strided records.
        let signed = match geometry {
            Geometry::Soup(mesh) => has_negative_zero(mesh.as_flattened().as_flattened()),
            Geometry::Triples(vertices, _) | Geometry::Indexed(vertices, _) => {
                has_negative_zero(vertices.as_flattened())
            }
            Geometry::Strided(v, _) => (0..v.count).any(|i| has_negative_zero(&v.vertex(i))),
            _ => unreachable!(),
        };
        if signed {
            Self::prepare::<true, false>(geometry, options, costs, pool)
        } else {
            Self::prepare::<false, false>(geometry, options, costs, pool)
        }
    }
    fn prepare<const SIGNED: bool, const AVX: bool>(
        geometry: Geometry<'a>,
        options: SimdBuildOptions,
        costs: crate::SahCosts,
        mut pool: super::tree::BuildPool,
    ) -> Self {
        let SimdBuildOptions {
            threads,
            keep_splitting: force,
            bonsai,
            presplit_factor,
            presplit_post_pass,
            ..
        } = options;
        let count = geometry.count();
        assert!(count > 0 && count <= u32::MAX as usize / 3);
        let context = pool.context;
        let workers = if context.is_some() {
            1
        } else {
            super::hq::spatial_workers(count, threads)
        };
        // PrepareSIMDBuild decides before presplitting. The horizontal
        // binning threshold later uses the expanded fragment count.
        let threaded_build = pool.use_threads(count, threads);
        let threaded = context.filter(|_| threaded_build);
        // The threading decision precedes presplitting. A subtree with
        // just one remaining worker must still partition in slice order.
        let native_slices = context.is_none() && threaded_build;
        let mut supplied = pool.supplied.take();
        let (mut root, mut fragments) = if let Some(s) = supplied.as_deref_mut() {
            (
                s.presplit.take().unwrap(),
                std::mem::take(s.fragments.vector()),
            )
        } else {
            prepare_bounds::<SIGNED>(geometry, count, workers, threaded.as_ref())
        };
        let hq = options.spatial_splits && bonsai.is_some();
        // PrepareSIMDBuild reserves the entire fragment budget, including
        // unused slots. Bonsai HQ replaces presplitting with floor(N/2).
        let extra = if hq {
            count / 2
        } else {
            (count as f32 * presplit_factor.unwrap_or(0.)) as usize
        };
        let capacity =
            crate::reload_policy::fragment_slots(count, extra).expect("SIMD pool overflow");
        // A prior builder may have used its own larger pool. Preserve
        // the cache capacity without growing a newly supplied vector.
        let requested = capacity;
        let capacity = capacity.max(pool.capacity);
        let mut cells = None;
        let mut pieces = None;
        if supplied.is_none() && (hq || presplit_factor.is_some()) {
            let source = fragments
                .into_iter()
                .enumerate()
                .map(|(id, bounds)| super::Fragment::new(bounds, id as u32))
                .collect();
            let clipped = if hq {
                let (all, groups) = match threaded {
                    Some(ctx) => {
                        super::bonsai_hq::context::partition(geometry, source, capacity / 2, ctx)
                    }
                    None => super::bonsai_hq::partition(geometry, source, workers, capacity / 2),
                };
                cells = Some(groups);
                root.tri_count = all.len() as u32;
                all
            } else {
                let (new_root, all) = super::hq::presplit::divide(
                    geometry,
                    root,
                    source,
                    presplit_factor.unwrap(),
                    workers,
                );
                root = new_root;
                all
            };
            fragments = clipped.iter().map(|f| f.bounds()).collect();
            pieces = Some(clipped);
        }
        // Bonsai HQ reads the atomic count into a local F. Only serial
        // partitioning advances the member nextFrag past the input count.
        let next_frag = if hq {
            crate::reload_policy::bonsai_counter(count as u32, root.tri_count, threaded_build)
        } else {
            pool.next_frag
        };
        let ready = supplied
            .as_deref_mut()
            .is_some_and(|s| std::mem::take(&mut s.bonsai_ready));
        let (mut nodes, mut indices) = if ready {
            (pool.nodes, pool.indices)
        } else {
            pool.buffers(if supplied.is_some() {
                requested
            } else {
                capacity
            })
        };
        // Supplied Bonsai either completed the graft during fallible
        // preparation or selected the ordinary one-cell SIMD fallback.
        let pending = bonsai.filter(|_| supplied.is_none());
        if let Some(ctx) = threaded.filter(|_| !ready) {
            (nodes, indices) = match pending {
                Some(options) => super::bonsai::scheduled::<SIGNED, AVX>(
                    root,
                    std::mem::take(&mut fragments),
                    (force, costs),
                    ctx,
                    (nodes, indices),
                    options,
                    cells,
                ),
                None => context::build::<SIGNED, AVX>(
                    root,
                    std::mem::take(&mut fragments),
                    force,
                    costs,
                    ctx,
                    (nodes, indices),
                    supplied.as_deref_mut(),
                ),
            };
        } else if !ready {
            nodes.extend([root, Node::default()]);
            indices.extend(0..root.tri_count);
            if !pending.is_some_and(|options| {
                super::bonsai::build::<SIGNED, AVX>(
                    &fragments,
                    &mut nodes,
                    &mut indices,
                    (force, costs),
                    (workers, native_slices),
                    options,
                    cells,
                )
            }) {
                slices::build::<SIGNED, AVX>(
                    root,
                    &fragments,
                    &mut nodes,
                    &mut indices,
                    (force, costs),
                    (workers, native_slices),
                );
            }
        }
        if let Some(s) = supplied {
            if ready || threaded.is_none() {
                *s.fragments.vector() = fragments;
            }
            if hq {
                super::bonsai_hq::context::finish_with(
                    &mut indices,
                    count,
                    threaded.as_ref(),
                    |id| s.fragments.as_slice()[id].left_first,
                );
            } else if presplit_factor.is_some() {
                let pieces = s.fragments.as_slice();
                super::hq::presplit::finish_with(
                    &mut nodes,
                    &mut indices,
                    presplit_post_pass,
                    |id| pieces[id].left_first,
                );
            }
        } else if let (true, Some(ctx)) = (hq, threaded) {
            super::bonsai_hq::context::finish(&mut indices, pieces.as_ref().unwrap(), count, &ctx);
        } else if let Some(pieces) = pieces.as_ref() {
            super::hq::presplit::finish(
                &mut nodes,
                &mut indices,
                pieces,
                !hq && presplit_post_pass,
            );
        }
        Self {
            over_indices: geometry.indexed(),
            watertight: false,
            opacity: None,
            costs,
            threaded_build,
            next_frag,
            saved_settings: None,
            pool: Some(capacity),
            reusable_pool: true,
            // Only the enclosing Build dispatcher sets leafsSplit.
            leaf_limit: 0,
            ordered: bonsai.is_none(),
            refittable: !hq && presplit_factor.is_none(),
            tri_count: if hq { count as u32 } else { root.tri_count },
            spatial: hq || presplit_factor.is_some(),
            geometry: geometry.into(),
            nodes,
            indices,
        }
    }
}

// Independent fragment slices reduce in input order, preserving the last
// operand on x86 equal extrema and the NEON signed-zero rules.
fn prepare_bounds<const SIGNED: bool>(
    geometry: Geometry<'_>,
    count: usize,
    workers: usize,
    ctx: Option<&crate::BvhContext<'_>>,
) -> (Node, Vec<Node>) {
    let fragment = |id: usize| {
        if !SIGNED {
            return geometry.fragment(id as u32);
        }
        let mut f = Node::empty();
        for v in geometry.triangle(id as u32) {
            grow::<SIGNED>(&mut f, v, v);
        }
        f
    };
    if let Some(ctx) = ctx {
        let mut bounds = Vec::new();
        let root = context::prepare::<SIGNED>(count, fragment, Some(ctx), &mut bounds);
        return (root, bounds);
    }
    let mut root = Node::empty();
    let tasks = workers.min(count.div_ceil(8192));
    let fragments = if tasks == 1 {
        (0..count)
            .map(|i| {
                let f = fragment(i);
                grow::<SIGNED>(&mut root, f.min, f.max);
                f
            })
            .collect()
    } else {
        let size = count.div_ceil(tasks);
        let mut out = vec![Node::default(); count];
        let fill = |part: &mut [Node], start: usize| {
            let mut bounds = Node::empty();
            for (index, f) in part.iter_mut().enumerate() {
                *f = fragment(start + index);
                grow::<SIGNED>(&mut bounds, f.min, f.max);
            }
            bounds
        };
        std::thread::scope(|scope| {
            let mut chunks = out.chunks_mut(size).enumerate();
            let (_, first) = chunks.next().unwrap();
            let handles: Vec<_> = chunks
                .map(|(i, chunk)| scope.spawn(move || fill(chunk, i * size)))
                .collect();
            root = fill(first, 0);
            for h in handles {
                let b = h.join().unwrap();
                grow::<SIGNED>(&mut root, b.min, b.max);
            }
        });
        out
    };
    root.tri_count = count as u32;
    (root, fragments)
}

use super::tree::grow;

fn tiny<const SIGNED: bool, const AVX: bool>(
    node: Node,
    frags: &[Node],
    ids: &mut [u32],
    force: bool,
    costs: crate::SahCosts,
) -> Option<(Node, Node, u32)> {
    // Enumerate only partitions with the last primitive on the right,
    // exactly in ascending mask order. Reuse the six two-element unions.
    let union = |a: Node, b: Node| {
        // x86 builds each subset by adding the lowest set bit last.
        // Equal operands in MINPS and MAXPS select the second argument.
        let (mut a, b) = if AVX { (b, a) } else { (a, b) };
        grow::<SIGNED>(&mut a, b.min, b.max);
        a
    };
    let (a, b, c) = (
        frags[ids[0] as usize],
        frags[ids[1] as usize],
        frags[ids[2] as usize],
    );
    let (ab, ac, bc) = (union(a, b), union(a, c), union(b, c));
    let (mut mask, mut best) = (0usize, FAR);
    let (mut l, mut r) = (a, b);
    let mut score = |m: usize, x: Node, y: Node| {
        let n = m.count_ones() as usize;
        let cost = x.surface_area() * n as f32 + y.surface_area() * (ids.len() - n) as f32;
        if cost < best {
            best = cost;
            mask = m;
            l = x;
            r = y;
        }
    };
    if ids.len() == 3 {
        score(1, a, bc);
        score(2, b, ac);
        score(3, ab, c);
    } else {
        let d = frags[ids[3] as usize];
        score(1, a, union(bc, d));
        score(2, b, union(ac, d));
        score(3, ab, union(c, d));
        score(4, c, union(ab, d));
        score(5, ac, union(b, d));
        score(6, bc, union(a, d));
        score(7, union(ab, c), d);
    }
    if mask == 0
        || (!force
            && costs.traversal + costs.intersection * best / node.surface_area()
                >= ids.len() as f32 * costs.intersection)
    {
        return None;
    }
    let mut saved = [0; 4];
    saved[..ids.len()].copy_from_slice(ids);
    let (mut left, mut right) = (0, ids.len());
    for (k, &id) in saved[..ids.len()].iter().enumerate() {
        if mask & (1 << k) != 0 {
            ids[left] = id;
            left += 1;
        } else {
            right -= 1;
            ids[right] = id;
        }
    }
    Some((l, r, node.left_first + left as u32))
}
// Keep singleton and pair handling in the builder loop. Only larger
// splits need the histogram stack frame and its register saves.
#[inline(always)]
pub(super) fn split<const SIGNED: bool, const AVX: bool>(
    node: Node,
    root: Node,
    frags: &[Node],
    ids: &mut [u32],
    force: bool,
    costs: crate::SahCosts,
) -> Option<(Node, Node, u32)> {
    let area = node.surface_area();
    if ids.len() < 2 || (area == 0. && !force) {
        return None;
    }
    if ids.len() == 2 {
        let (a, b) = (frags[ids[0] as usize], frags[ids[1] as usize]);
        if !force
            && costs.traversal
                + costs.intersection * (1. / area) * (a.surface_area() + b.surface_area())
                >= 2. * costs.intersection
        {
            return None;
        }
        return Some((a, b, node.left_first + 1));
    }
    if ids.len() <= 4 {
        return tiny::<SIGNED, AVX>(node, frags, ids, force, costs);
    }
    binned::<SIGNED, AVX, false>(node, root, frags, ids, force, costs, area, None)
}

#[path = "neon_histogram.rs"]
mod histogram;
use histogram::union;

#[path = "neon_slices.rs"]
pub(super) mod slices;

#[allow(clippy::too_many_arguments)]
fn split_scheduled<const SIGNED: bool, const AVX: bool>(
    node: Node,
    root: Node,
    frags: &[Node],
    ids: &mut [u32],
    force: bool,
    costs: crate::SahCosts,
    depth: u32,
    pool: slices::Pool<'_>,
) -> Option<(Node, Node, u32)> {
    let count = crate::hq_tasks::simd(ids.len(), depth);
    if count == 1 {
        return split::<SIGNED, AVX>(node, root, frags, ids, force, costs);
    }
    let area = node.surface_area();
    if area == 0. && !force {
        return None;
    }
    let schedule = slices::Schedule { count, pool };
    binned::<SIGNED, AVX, true>(node, root, frags, ids, force, costs, area, Some(schedule))
}

// Keep the ordinary histogram and in-place partition free of hook checks.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn binned<const SIGNED: bool, const AVX: bool, const SLICED: bool>(
    node: Node,
    root: Node,
    frags: &[Node],
    ids: &mut [u32],
    force: bool,
    costs: crate::SahCosts,
    area: f32,
    schedule: Option<slices::Schedule<'_>>,
) -> Option<(Node, Node, u32)> {
    let scale: [f32; 3] = std::array::from_fn(|k| {
        let d = node.max[k] - node.min[k];
        if d == 0. {
            0.
        } else {
            (8. * 0.49999) / d
        }
    });
    // Borrow the fragment so selecting the winning axis can load the two
    // coordinates directly instead of indexing a temporary copy.
    let bin = |f: &Node, k: usize| ((f.min[k] + f.max[k] - 2. * node.min[k]) * scale[k]) as u32;
    // Negated minima and maxima share the same reduction, as on ARM.
    // Keep counts separate so the eight floating lanes can vectorize.
    let mut bins = [[[-FAR; 8]; 8]; 3];
    let mut counts = [[0u32; 8]; 3];
    let fill = |source: &[u32], bins: &mut slices::Bins, counts: &mut slices::Counts| {
        histogram::fill(source, bins, counts, frags, bin);
    };
    if SLICED {
        schedule
            .unwrap()
            .histogram(ids, &mut bins, &mut counts, fill);
    } else {
        fill(ids, &mut bins, &mut counts);
    }
    let mut best = FAR;
    let (mut axis, mut pos) = (0, 0);
    for (k, list) in bins.iter().enumerate() {
        if node.max[k] - node.min[k] <= (root.max[k] - root.min[k]) * 1e-7 {
            continue;
        }
        // Adjacent pairs are the left and right bounds of one plane.
        // Sweep inwards from opposite ends before extracting any coordinates
        // so LLVM can reduce the packed bounds in four-wide lanes.
        let mut sides = [[0.; 8]; 14];
        let mut totals = [0u32; 14];
        sides[0] = list[0];
        sides[13] = list[7];
        totals[0] = counts[k][0];
        totals[13] = counts[k][7];
        for j in 1..7 {
            let (l, r) = crate::plane_sides::sweep(j);
            sides[l] = union(sides[l - 2], list[j]);
            sides[r] = union(sides[r + 2], list[7 - j]);
            totals[l] = totals[l - 2] + counts[k][j];
            totals[r] = totals[r + 2] + counts[k][7 - j];
        }
        let mut scores = [0.; 14];
        for i in 0..14 {
            let v = sides[i];
            let (x, y, z) = (v[4] + v[0], v[5] + v[1], v[6] + v[2]);
            scores[i] = if totals[i] == 0 {
                FAR
            } else {
                (x * y + y * z + z * x) * totals[i] as f32
            };
        }
        // AVX bfind chooses the highest matching lane. NEON evaluates
        // middle planes first and retains the first minimum.
        let order = if AVX {
            [6, 5, 4, 3, 2, 1, 0]
        } else {
            [3, 2, 4, 5, 1, 0, 6]
        };
        for j in order {
            let cost = scores[2 * j] + scores[2 * j + 1];
            if cost < best {
                best = cost;
                axis = k;
                pos = j;
            }
        }
    }
    if !force
        && costs.traversal + costs.intersection * (1. / area) * best
            >= ids.len() as f32 * costs.intersection
    {
        return None;
    }
    let mut i;
    let mut a = Node::empty();
    let mut b = a;
    if AVX && SLICED {
        (i, a, b) = schedule.unwrap().partition(ids, frags, |f| {
            crate::plane_sides::on_left(bin(&f, axis), pos)
        });
    } else {
        // Accumulate the boxes in each kernel's actual visitation order.
        let classify = |id: u32| {
            let f = &frags[id as usize];
            let left = crate::plane_sides::on_left(bin(f, axis), pos);
            grow::<SIGNED>(if left { &mut a } else { &mut b }, f.min, f.max);
            left
        };
        i = if AVX {
            crate::partition::avx_partition_ids(ids, classify)
        } else {
            crate::partition::partition_ids(ids, classify)
        };
    }
    if force && (i == 0 || i == ids.len()) {
        i = ids.len() / 2;
        a = Node::empty();
        b = a;
        for (k, &id) in ids.iter().enumerate() {
            let f = &frags[id as usize];
            grow::<SIGNED>(if k < i { &mut a } else { &mut b }, f.min, f.max);
        }
    }
    Some((a, b, node.left_first + i as u32))
}
