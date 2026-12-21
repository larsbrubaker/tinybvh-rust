// Portable renditions of the ARM and x86 BuildSIMDSubtree kernels.
// Keep NEON's split choices separate from the scalar builder.
use super::{
    geometry::{Faces, Geometry},
    tree::Builder,
    BonsaiOptions, Bvh, Node, Triangle, Vec3, VertexSlice, FAR,
};
impl<'a> Bvh<'a> {
    /// Use the ARM builder's partition order, including exact small splits.
    /// Safe Rust on all CPUs. No target intrinsics required.
    pub fn build_neon(mesh: &'a [Triangle], threads: usize, force: bool) -> Self {
        Self::arm_build(Geometry::Soup(mesh), threads, force, None)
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
        Self::arm_build(Geometry::Soup(mesh), threads, force, Some(options))
    }
    /// ARM binned builder over shared vertices. Face order determines primitive IDs.
    pub fn build_neon_indexed(
        vertices: &'a [Vec3],
        faces: &'a [[u32; 3]],
        threads: usize,
        force: bool,
    ) -> Self {
        Self::arm_build(Geometry::Indexed(vertices, faces), threads, force, None)
    }
    /// ARM Bonsai builder over shared vertices.
    pub fn build_bonsai_indexed(
        vertices: &'a [Vec3],
        faces: &'a [[u32; 3]],
        threads: usize,
        force: bool,
    ) -> Self {
        Self::arm_build(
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
        Self::arm_build(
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
        Self::arm_build(
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            threads,
            force,
            Some(BonsaiOptions::default()),
        )
    }
    /// AVX binned builder. Matches the serial x86 primitive order even
    /// when Rust schedules independent subtrees on separate workers.
    pub fn build_avx(mesh: &'a [Triangle], threads: usize, force: bool) -> Self {
        Self::prepare::<false, true>(Geometry::Soup(mesh), threads, force, None)
    }
    /// AVX binned builder over shared vertices.
    pub fn build_avx_indexed(
        vertices: &'a [Vec3],
        faces: &'a [[u32; 3]],
        threads: usize,
        force: bool,
    ) -> Self {
        Self::prepare::<false, true>(Geometry::Indexed(vertices, faces), threads, force, None)
    }
    /// AVX binned builder over strided vertex records with optional indices.
    pub fn build_avx_strided(
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[u32; 3]]>,
        threads: usize,
        force: bool,
    ) -> Self {
        Self::prepare::<false, true>(
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            threads,
            force,
            None,
        )
    }
    fn arm_build(
        geometry: Geometry<'a>,
        threads: usize,
        force: bool,
        bonsai: Option<BonsaiOptions>,
    ) -> Self {
        // Only signed zero can distinguish total order from ordinary
        // comparisons on finite geometry. Ignore padding in strided records.
        let negative_zero = |v: &f32| v.to_bits() == (-0f32).to_bits();
        let signed = match geometry {
            Geometry::Soup(mesh) => mesh.as_flattened().as_flattened().iter().any(negative_zero),
            Geometry::Indexed(vertices, _) => vertices.as_flattened().iter().any(negative_zero),
            Geometry::Strided(v, _) => (0..v.count).any(|i| v.vertex(i).iter().any(negative_zero)),
            _ => unreachable!(),
        };
        if signed {
            Self::prepare::<true, false>(geometry, threads, force, bonsai)
        } else {
            Self::prepare::<false, false>(geometry, threads, force, bonsai)
        }
    }
    fn prepare<const SIGNED: bool, const AVX: bool>(
        geometry: Geometry<'a>,
        threads: usize,
        force: bool,
        bonsai: Option<BonsaiOptions>,
    ) -> Self {
        let count = geometry.count();
        assert!(count > 0 && count <= u32::MAX as usize / 3);
        let mut root = Node::empty();
        let fragments: Vec<_> = (0..count as u32)
            .map(|i| {
                let mut f = Node::empty();
                for v in geometry.triangle(i) {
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
                    split::<SIGNED, AVX>(node, root, frags, ids, force)
                },
            }
            .run(&mut nodes, 0, &mut indices, workers, 0);
        }
        Self {
            watertight: false,
            opacity: None,
            ordered: bonsai.is_none(),
            spatial: false,
            geometry,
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
fn tiny<const SIGNED: bool, const AVX: bool>(
    node: Node,
    frags: &[Node],
    ids: &mut [u32],
    force: bool,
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
pub(super) fn split<const SIGNED: bool, const AVX: bool>(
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
        return tiny::<SIGNED, AVX>(node, frags, ids, force);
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
        (((f.min[k] + f.max[k] - 2. * node.min[k]) * scale[k]) as u32).min(7) as usize
    };
    // Negated minima and maxima share the same reduction, as on ARM.
    // Keep counts separate so the eight floating lanes can vectorize.
    let mut bins = [[[-FAR; 8]; 8]; 3];
    let mut counts = [[0u32; 8]; 3];
    let union = |a: [f32; 8], b: [f32; 8]| -> [f32; 8] { std::array::from_fn(|i| a[i].max(b[i])) };
    for &id in ids.iter() {
        let f = frags[id as usize];
        let packed = [
            -f.min[0], -f.min[1], -f.min[2], 0., f.max[0], f.max[1], f.max[2], 0.,
        ];
        for (k, list) in bins.iter_mut().enumerate() {
            let j = bin(f, k);
            list[j] = union(list[j], packed);
            counts[k][j] += 1;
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
        let score = |v: [f32; 8], count: u32| {
            if count == 0 {
                return FAR;
            }
            let (x, y, z) = (v[4] + v[0], v[5] + v[1], v[6] + v[2]);
            (x * y + y * z + z * x) * count as f32
        };
        let (mut l, mut r) = (list[0], list[7]);
        let (mut nl, mut nr) = (counts[k][0], counts[k][7]);
        left[0] = score(l, nl);
        right[6] = score(r, nr);
        for j in 1..7 {
            l = union(l, list[j]);
            r = union(r, list[7 - j]);
            nl += counts[k][j];
            nr += counts[k][7 - j];
            left[j] = score(l, nl);
            right[6 - j] = score(r, nr);
        }
        // AVX bfind chooses the highest matching lane. NEON evaluates
        // middle planes first and retains the first minimum.
        let order = if AVX {
            [6, 5, 4, 3, 2, 1, 0]
        } else {
            [3, 2, 4, 5, 1, 0, 6]
        };
        for j in order {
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
    if AVX {
        // Forward partition. Even a right-side fragment swaps with the
        // first unassigned slot, determining later leaf and tie order.
        for k in 0..ids.len() {
            let f = frags[ids[k] as usize];
            let left = bin(f, axis) <= pos;
            grow::<SIGNED>(if left { &mut a } else { &mut b }, f.min, f.max);
            let (slot, next) = crate::partition::avx_step(i, k, ids.len(), left);
            ids.swap(k, slot);
            i = next;
        }
    } else {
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
