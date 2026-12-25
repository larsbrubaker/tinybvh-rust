// Karras and Aila presplitting as implemented in tiny_bvh_base.h.
use super::super::{
    epo,
    tree::{build_fragments, longest_axis, max},
};
use super::{Bvh, Float, Fragment, Geometry, Index, Node, Triangle, Vec3};
use crate::{BuildMethod, BuildOptions, PresplitOptions};

fn largest(n: Node) -> Float {
    let k = longest_axis(n);
    n.max[k] - n.min[k]
}
fn priority(n: Node, tri: Triangle) -> Float {
    let d = largest(n);
    let empty = max(n.surface_area() - epo::area(tri), 0.);
    // The seed and the input to the Newton iteration are single precision
    // even in BVH_Double. Only the refinement widens.
    let x = (d * d * empty) as f32;
    let y = f32::from_bits(0x2a51067f + x.to_bits() / 3) as Float;
    (2. * y + x as Float / (y * y)) * (1f32 / 3.) as Float
}
fn split_plane(root: Node, n: Node, k: usize) -> Option<Float> {
    let size = n.max[k] - n.min[k];
    if size <= 0. {
        return None;
    }
    let global = root.max[k] - root.min[k];
    #[allow(
        clippy::unnecessary_cast,
        reason = "GetNodeSize narrows the ratio even for f64 geometry"
    )]
    let ratio = (size / global) as f32;
    let scaled = f32::from_bits(ratio.to_bits() & 0x7f800000) as Float * global;
    let step = if scaled > 0. { scaled } else { size * 0.5 };
    let mid = (n.max[k] + n.min[k]) * 0.5;
    let index = ((mid - root.min[k]) / step).round();
    let pos = root.min[k] + index * step;
    (pos > n.min[k] && pos < n.max[k]).then_some(pos)
}

fn fragments(g: Geometry<'_>, factor: f32, threads: usize) -> (Node, Vec<Fragment>) {
    let n = g.count();
    assert!(n > 0 && n <= Index::MAX as usize / 3);
    let workers = super::spatial_workers(n, threads);
    let (root, fragments) = super::prepare(g, n, workers);
    divide(g, root, fragments, factor, workers)
}

// Both scalar and SIMD builds distribute the same budget. Keep the initial
// fragment bounds supplied by each kernel, including signed zero.
pub(in super::super) fn divide(
    g: Geometry<'_>,
    mut root: Node,
    mut fragments: Vec<Fragment>,
    factor: f32,
    workers: usize,
) -> (Node, Vec<Fragment>) {
    let n = fragments.len();
    assert!(factor.is_finite() && factor >= 0.);
    let remaining = (n as f32 * factor) as usize;
    assert!(n > 0 && n.saturating_add(remaining) <= Index::MAX as usize / 3);
    let priorities = crate::parallel::map_chunks(&fragments, workers, |items, out| {
        for (f, p) in items.iter().zip(out) {
            *p = priority(f.bounds(), g.triangle(f.id));
        }
    });
    let mut counts = Vec::with_capacity(n);
    split(
        g,
        root,
        &mut fragments,
        factor,
        remaining,
        &priorities,
        &mut counts,
    );
    root.tri_count = fragments.len() as Index;
    (root, fragments)
}

// The protocol's reserved fragment vector uses the C layout. The two
// integer words are source ID and clip flag until the final remap.
trait Piece: Copy {
    fn unpack(self) -> Fragment;
    fn pack(f: Fragment) -> Self;
}
impl Piece for Fragment {
    fn unpack(self) -> Self {
        self
    }
    fn pack(f: Self) -> Self {
        f
    }
}
impl Piece for Node {
    fn unpack(self) -> Fragment {
        Fragment {
            clipped: u32::from(self.tri_count != 0),
            ..Fragment::new(self, self.left_first)
        }
    }
    fn pack(f: Fragment) -> Self {
        Node {
            left_first: f.id,
            tri_count: Index::from(f.clipped),
            ..f.bounds()
        }
    }
}

pub(in super::super) fn prepare_supplied(
    g: Geometry<'_>,
    factor: f32,
    capacity: usize,
    mut root: Node,
    fragments: &mut Vec<Node>,
    header: &crate::c_api::allocation::Storage<crate::c_api::allocation::Header>,
) -> Option<Node> {
    use crate::c_api::{allocation::Storage, HandlePart};
    let n = g.count();
    debug_assert_eq!(fragments.len(), n);
    let mut priorities: Storage<Float> = header.buffer(HandlePart::PresplitPriorities(n))?;
    let mut counts: Storage<usize> = header.buffer(HandlePart::PresplitCounts(capacity))?;
    for (id, f) in fragments.iter_mut().enumerate() {
        f.left_first = id as Index;
        priorities
            .vector()
            .push(priority(*f, g.triangle(id as Index)));
    }
    split(
        g,
        root,
        fragments,
        factor,
        capacity - n,
        priorities.as_slice(),
        counts.vector(),
    );
    drop(priorities);
    drop(counts);
    root.tri_count = fragments.len() as Index;
    Some(root)
}

fn split<T: Piece>(
    g: Geometry<'_>,
    root: Node,
    fragments: &mut Vec<T>,
    factor: f32,
    mut remaining: usize,
    priorities: &[Float],
    counts: &mut Vec<usize>,
) {
    // Floating-point reduction must remain in source order.
    let total = priorities.iter().fold(0f64, |sum, &p| sum + p as f64);
    let scale = if total > 0. {
        (fragments.len() as f64 * factor as f64 / total) as Float
    } else {
        0.
    };
    for &p in priorities {
        let share = p * scale;
        let wanted = if share > 0. {
            share.min(remaining as Float) as usize
        } else {
            0
        };
        let (count, rest) = crate::reload_policy::presplit_share(remaining, wanted);
        counts.push(count);
        remaining = rest;
    }
    // Revisit the first piece immediately and append the second one. The
    // resulting fragment IDs affect the subsequent SAH partition order.
    let mut i = 0;
    while i < fragments.len() {
        let count = counts[i];
        if count > 1 {
            let f = fragments[i].unpack();
            let k = longest_axis(f.bounds());
            if let Some(pos) = split_plane(root, f.bounds(), k) {
                if let [Some(a), Some(b)] = f.cut(g.triangle(f.id), k, pos) {
                    let da = largest(a.bounds());
                    let sum = da + largest(b.bounds());
                    let first = if sum > 0. {
                        (count as Float * da / sum) as usize
                    } else {
                        count / 2
                    };
                    let (left, right) = crate::partition::split_budget(count, first);
                    counts[i] = left;
                    counts.push(right);
                    fragments[i] = T::pack(a);
                    fragments.push(T::pack(b));
                    continue;
                }
            }
        }
        i += 1;
    }
}
impl<'a> Bvh<'a> {
    /// Divide high-priority triangles before the binned or full-sweep build.
    pub fn build_presplit(mesh: &'a [Triangle], options: PresplitOptions) -> Self {
        Self::presplit(Geometry::Soup(mesh), options)
    }
    pub fn build_presplit_indexed(
        vertices: &'a [Vec3],
        faces: &'a [[Index; 3]],
        options: PresplitOptions,
    ) -> Self {
        Self::presplit(Geometry::Indexed(vertices, faces), options)
    }
    fn presplit(geometry: Geometry<'a>, options: PresplitOptions) -> Self {
        let settings = BuildOptions {
            method: if options.full_sweep {
                BuildMethod::FullSweep
            } else {
                BuildMethod::Binned
            },
            threads: options.threads,
            keep_splitting: options.keep_splitting,
        };
        Self::presplit_using(
            geometry,
            settings,
            options.factor,
            options.post_pass,
            Default::default(),
            8,
            Default::default(),
        )
    }
    pub(in super::super) fn presplit_using(
        geometry: Geometry<'a>,
        settings: BuildOptions,
        factor: f32,
        post_pass: bool,
        costs: crate::SahCosts,
        bins: u32,
        mut pool: super::super::tree::BuildPool,
    ) -> Self {
        let slots = crate::reload_policy::fragment_slots(
            geometry.count(),
            (geometry.count() as f32 * factor) as usize,
        )
        .expect("presplit pool overflow");
        if let Some(storage) = pool.supplied.take() {
            let mut tree = Self::build_in(
                geometry,
                settings,
                costs,
                bins,
                super::super::tree::BuildPool {
                    supplied: Some(&mut *storage),
                    ..pool
                },
            );
            let fragments = storage.fragments.as_slice();
            finish_with(
                &mut tree.nodes,
                &mut tree.indices,
                post_pass && settings.method != BuildMethod::Hploc,
                |id| fragments[id].left_first,
            );
            tree.spatial = true;
            tree.refittable = settings.method == BuildMethod::FullSweep;
            tree.pool = Some(slots);
            return tree;
        }
        // The context only sees jobs after the serial C++ Presplit pass.
        let prep_threads = if pool.context.is_some() {
            1
        } else {
            settings.threads
        };
        let (root, frags) = fragments(geometry, factor, prep_threads);
        let next_frag = pool.next_frag;
        let threaded_build = pool.threaded_build(frags.len(), settings);
        let (mut nodes, mut indices) = build_fragments(
            root,
            frags.iter().map(|f| f.bounds()).collect(),
            settings,
            costs,
            bins,
            pool,
            slots,
        );
        finish(
            &mut nodes,
            &mut indices,
            &frags,
            post_pass && settings.method != BuildMethod::Hploc,
        );
        Self {
            geometry: geometry.into(),
            nodes,
            indices,
            costs,
            pool: Some(slots),
            threaded_build,
            next_frag,
            reusable_pool: true,
            saved_settings: Some(Box::new(super::super::cache::SavedSettings::from(
                crate::BuildSettings {
                    presplit_factor: Some(factor),
                    simd: None,
                    presplit_post_pass: post_pass,
                    use_full_sweep: settings.method == BuildMethod::FullSweep,
                    use_hploc: settings.method == BuildMethod::Hploc,
                    keep_splitting: settings.keep_splitting,
                    threads: settings.threads,
                    ..Default::default()
                },
            ))),
            leaf_limit: Index::from(settings.keep_splitting),
            ordered: true,
            spatial: true,
            refittable: settings.method == BuildMethod::FullSweep,
            tri_count: frags.len() as Index,
            over_indices: geometry.indexed(),
            watertight: false,
            opacity: None,
        }
    }
}

pub(in super::super) fn finish(
    nodes: &mut [Node],
    indices: &mut [Index],
    frags: &[Fragment],
    post_pass: bool,
) {
    finish_with(nodes, indices, post_pass, |id| frags[id].id);
}

pub(in super::super) fn finish_with(
    nodes: &mut [Node],
    indices: &mut [Index],
    post_pass: bool,
    original: impl Fn(usize) -> Index,
) {
    for id in indices.iter_mut() {
        *id = original(*id as usize);
    }
    if post_pass {
        // Upstream skips the root and advances k after replacing a duplicate.
        // Retain the unused trailing slots to preserve all later offsets.
        for n in nodes.iter_mut().skip(2).filter(|n| n.is_leaf()) {
            let first = n.left_first as usize;
            let span = &mut indices[first..first + n.tri_count as usize];
            n.tri_count = super::super::shorten_leaf(span) as Index;
        }
    }
}
