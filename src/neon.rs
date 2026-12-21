// Portable rendition of tiny_bvh_arm_float.h's BuildSIMDSubtree.
// Keep NEON's split choices separate from the scalar builder.
use super::{geometry::Geometry, tree::Builder, BonsaiOptions, Bvh, Node, Triangle, FAR};
impl<'a> Bvh<'a> {
    /// Use the ARM builder's partition order, including exact small splits.
    /// Safe Rust on all CPUs. No target intrinsics required.
    pub fn build_neon(mesh: &'a [Triangle], threads: usize, force: bool) -> Self {
        Self::arm_build(mesh, threads, force, None)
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
        Self::arm_build(mesh, threads, force, Some(options))
    }
    fn arm_build(
        mesh: &'a [Triangle],
        threads: usize,
        force: bool,
        bonsai: Option<BonsaiOptions>,
    ) -> Self {
        // Only the presence of negative zero can distinguish total order from
        // ordinary comparisons on finite geometry. Specialize once per mesh.
        if mesh
            .as_flattened()
            .as_flattened()
            .iter()
            .any(|v| v.to_bits() == (-0f32).to_bits())
        {
            Self::prepare::<true>(mesh, threads, force, bonsai)
        } else {
            Self::prepare::<false>(mesh, threads, force, bonsai)
        }
    }
    fn prepare<const SIGNED: bool>(
        mesh: &'a [Triangle],
        threads: usize,
        force: bool,
        bonsai: Option<BonsaiOptions>,
    ) -> Self {
        let count = mesh.len();
        assert!(count > 0 && count <= u32::MAX as usize / 3);
        let mut root = Node::empty();
        let fragments: Vec<_> = mesh
            .iter()
            .map(|tri| {
                let mut f = Node::empty();
                for &v in tri {
                    grow::<SIGNED>(&mut f, v, v);
                }
                grow::<SIGNED>(&mut root, f.min, f.max);
                f
            })
            .collect();
        root.tri_count = count as u32;
        let mut nodes = Vec::with_capacity(2 * count);
        nodes.extend([root, Node::default()]);
        let mut indices: Vec<_> = (0..root.tri_count).collect();
        let workers = if count < 5000 || (threads == 0 && count < 50000) {
            1
        } else {
            crate::parallel::workers(threads)
        };
        if !bonsai.is_some_and(|options| {
            super::bonsai::build::<SIGNED>(
                &fragments,
                &mut nodes,
                &mut indices,
                force,
                workers,
                options,
            )
        }) {
            Builder {
                root,
                fragments: &fragments,
                force,
                sah: true,
                split: |node, root, frags: &[Node], ids: &mut [u32]| {
                    split::<SIGNED>(node, root, frags, ids, force)
                },
            }
            .run(&mut nodes, 0, &mut indices, workers, 0);
        }
        Self {
            watertight: false,
            opacity: None,
            ordered: bonsai.is_none(),
            geometry: Geometry::Soup(mesh),
            nodes,
            indices,
        }
    }
}

// NEON vmin/vmax prefer negative/positive zero respectively.
fn grow<const SIGNED: bool>(n: &mut Node, lo: [f32; 3], hi: [f32; 3]) {
    if !SIGNED {
        n.grow(lo, hi);
        return;
    }
    for k in 0..3 {
        if lo[k].total_cmp(&n.min[k]).is_lt() {
            n.min[k] = lo[k];
        }
        if hi[k].total_cmp(&n.max[k]).is_gt() {
            n.max[k] = hi[k];
        }
    }
}
fn tiny<const SIGNED: bool>(
    node: Node,
    frags: &[Node],
    ids: &mut [u32],
    force: bool,
) -> Option<(Node, Node, u32)> {
    // Enumerate only partitions with the last primitive on the right,
    // exactly in ascending mask order. Reuse the six two-element unions.
    let union = |mut a: Node, b: Node| {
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
    if mask == 0 || (!force && 1. + best / node.surface_area() >= ids.len() as f32) {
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
pub(super) fn split<const SIGNED: bool>(
    node: Node,
    root: Node,
    frags: &[Node],
    ids: &mut [u32],
    force: bool,
) -> Option<(Node, Node, u32)> {
    let area = node.surface_area();
    if ids.len() < 2 || (area == 0. && !force) {
        return None;
    }
    if ids.len() == 2 {
        let (a, b) = (frags[ids[0] as usize], frags[ids[1] as usize]);
        if !force && 1. + (1. / area) * (a.surface_area() + b.surface_area()) >= 2. {
            return None;
        }
        return Some((a, b, node.left_first + 1));
    }
    if ids.len() <= 4 {
        return tiny::<SIGNED>(node, frags, ids, force);
    }
    let scale: [f32; 3] = std::array::from_fn(|k| {
        let d = node.max[k] - node.min[k];
        if d == 0. {
            0.
        } else {
            (8. * 0.49999) / d
        }
    });
    let bin = |f: Node, k: usize| {
        (((f.min[k] + f.max[k] - 2. * node.min[k]) * scale[k]) as u8).min(7) as usize
    };
    let mut bins = [[Node::empty(); 8]; 3];
    for &id in ids.iter() {
        let f = frags[id as usize];
        for (k, list) in bins.iter_mut().enumerate() {
            let b = &mut list[bin(f, k)];
            b.grow(f.min, f.max);
            b.tri_count += 1;
        }
    }
    let mut best = FAR;
    let (mut axis, mut pos) = (0, 0);
    for (k, list) in bins.iter().enumerate() {
        if node.max[k] - node.min[k] <= (root.max[k] - root.min[k]) * 1e-7 {
            continue;
        }
        let mut left = [0.; 7];
        let mut right = [0.; 7];
        let mut l = Node::empty();
        let mut r = l;
        let accumulate = |n: &mut Node, b: Node| {
            n.grow(b.min, b.max);
            n.tri_count += b.tri_count;
            if n.tri_count == 0 {
                FAR
            } else {
                n.surface_area() * n.tri_count as f32
            }
        };
        for j in 0..7 {
            left[j] = accumulate(&mut l, list[j]);
            right[6 - j] = accumulate(&mut r, list[7 - j]);
        }
        for j in [3, 2, 4, 5, 1, 0, 6] {
            let cost = left[j] + right[j];
            if cost < best {
                best = cost;
                axis = k;
                pos = j;
            }
        }
    }
    if !force && 1. + (1. / area) * best >= ids.len() as f32 {
        return None;
    }
    let (mut i, mut j) = (0, ids.len());
    let mut a = Node::empty();
    let mut b = a;
    while i < j {
        let f = frags[ids[i] as usize];
        if bin(f, axis) <= pos {
            grow::<SIGNED>(&mut a, f.min, f.max);
            i += 1;
        } else {
            grow::<SIGNED>(&mut b, f.min, f.max);
            j -= 1;
            ids.swap(i, j);
        }
    }
    if force && (i == 0 || i == ids.len()) {
        i = ids.len() / 2;
        a = Node::empty();
        b = a;
        for (k, &id) in ids.iter().enumerate() {
            let f = frags[id as usize];
            grow::<SIGNED>(if k < i { &mut a } else { &mut b }, f.min, f.max);
        }
    }
    Some((a, b, node.left_first + i as u32))
}
