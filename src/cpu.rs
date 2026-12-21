// BVH4_CPU / BVH8_CPU cache-line representation, including interleaved Tri4 leaves.
use super::{
    geometry::Geometry,
    ray::{cross, dot, sub},
    tree::{max, min},
    triangle::Opacity,
    BlockLayout, Bvh, Float, Hit, Index, Mbvh, Ray, Triangle, Vec3, WideNode, FAR,
};
const LEAF: u32 = 1 << 30;
const EMPTY: u32 = 1 << 31;
const MASK: u32 = 0x1fffffff;
const S: usize = size_of::<Float>();
const LEAF_LINES: usize = (40 * S).div_ceil(64);

/// One native-endian cache line. Padding is zeroed.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct CacheLine(pub [u8; 64]);

fn write<const N: usize>(lines: &mut [CacheLine], pos: usize, data: [u8; N]) {
    let at = pos % 64;
    lines[pos / 64].0[at..at + N].copy_from_slice(&data);
}
fn read<const N: usize>(lines: &[CacheLine], pos: usize) -> [u8; N] {
    let at = pos % 64;
    lines[pos / 64].0[at..at + N].try_into().unwrap()
}

/// Self-contained four- or eight-way packed triangle hierarchy. Only optional
/// opacity data is borrowed. Conversion splits oversized binary leaves.
#[derive(Debug)]
pub struct CpuBvh<'a, const M: usize> {
    data: Vec<CacheLine>,
    opacity: Option<Opacity<'a>>,
    cost: Float,
    nodes: usize,
    arm: bool,
    pub(super) root: super::Node,
}
impl<const M: usize> CpuBvh<'static, M> {
    pub fn build(mesh: &[Triangle], threads: usize) -> Self {
        Self::construct(Geometry::Soup(mesh), threads)
    }
    pub fn build_indexed(vertices: &[Vec3], faces: &[[Index; 3]], threads: usize) -> Self {
        Self::construct(Geometry::Indexed(vertices, faces), threads)
    }
    fn construct(g: Geometry<'_>, threads: usize) -> Self {
        let mut tree = Bvh::build_geometry(
            g,
            crate::BuildOptions {
                threads,
                keep_splitting: true,
                ..Default::default()
            },
        );
        Self::pack(&mut tree, threads, None)
    }
    pub fn build_hq(mesh: &[Triangle], threads: usize) -> Self {
        let mut tree = Bvh::build_hq_with_options(
            mesh,
            crate::HqOptions {
                leaf_prims: 4,
                threads,
                keep_splitting: true,
            },
        );
        Self::pack(&mut tree, threads, None)
    }
}
impl<'a, const M: usize> CpuBvh<'a, M> {
    const NODE_LINES: usize = (M * (6 * S + 8)).div_ceil(64);
    const CHILD: usize = 6 * M * S;
    pub fn lines(&self) -> &[CacheLine] {
        &self.data
    }
    pub fn node_count(&self) -> usize {
        self.nodes
    }
    pub fn sah_cost(&self) -> Float {
        self.cost
    }
    pub fn from_bvh(tree: &mut Bvh<'a>, threads: usize) -> Self {
        Self::pack(tree, threads, tree.opacity)
    }
    fn pack(tree: &mut Bvh<'_>, threads: usize, opacity: Option<Opacity<'a>>) -> Self {
        assert!(matches!(
            tree.geometry,
            Geometry::Soup(_) | Geometry::Indexed(..) | Geometry::Strided(..)
        ));
        let wide = Mbvh::<M>::for_cpu_layout(tree, threads);
        let layout = wide.block_layout(Self::NODE_LINES as u32, LEAF_LINES as u32);
        let len = layout.blocks[0] as usize + if M == 8 { LEAF_LINES } else { 0 };
        assert!(len <= MASK as usize);
        let mut data = vec![CacheLine([0; 64]); len];
        let n = layout.order.len();
        let workers = if n >= 4096 {
            crate::parallel::workers(threads).min(n / 1024)
        } else {
            1
        };
        let emit = |out: &mut [CacheLine], order: &[Index]| {
            let base = layout.base[order[0] as usize] as usize;
            for &i in order {
                let start = layout.base[i as usize] as usize - base;
                Self::emit(&mut out[start..], i as usize, &layout, wide.nodes(), tree);
            }
        };
        if workers == 1 {
            emit(&mut data, &layout.order)
        } else {
            // Block order gives each worker exclusive access to a contiguous range.
            std::thread::scope(|scope| {
                let end = layout.blocks[0] as usize;
                let mut remaining = &mut data[..end];
                for ids in layout.order.chunks(n.div_ceil(workers)).rev() {
                    let start = layout.base[ids[0] as usize] as usize;
                    let (before, chunk) = remaining.split_at_mut(start);
                    remaining = before;
                    if start == 0 {
                        emit(chunk, ids)
                    } else {
                        scope.spawn(move || emit(chunk, ids));
                    }
                }
            });
        }
        Self {
            data,
            opacity,
            cost: wide.sah_cost(0),
            nodes: wide.nodes().len(),
            arm: false,
            root: tree.nodes()[0],
        }
    }
    fn emit(
        out: &mut [CacheLine],
        id: usize,
        layout: &BlockLayout,
        nodes: &[WideNode<M>],
        tree: &Bvh<'_>,
    ) {
        let node = &nodes[id];
        if M == 4 {
            let mut perm = [0u32; 4];
            for oct in 0..8 {
                let mut keys: [i32; 4] = std::array::from_fn(|i| {
                    let j = node.child[i] as usize;
                    let key = if j == 0 {
                        1e30f32.to_bits() & !3
                    } else {
                        let c = &nodes[j];
                        let p: Vec3 = std::array::from_fn(|k| {
                            if oct & (1 << k) != 0 {
                                c.min[k]
                            } else {
                                -c.max[k]
                            }
                        });
                        ((p[0] + p[1] + p[2]) as f32).to_bits() & !7
                    };
                    let key = (key | i as u32) as i32;
                    key ^ ((key >> 31) & 0x7fffffff)
                });
                keys.sort_unstable_by(|a, b| b.cmp(a));
                for (slot, k) in keys.into_iter().enumerate() {
                    perm[slot] |= (((k ^ (k >> 31)) & 3) as u32) << (2 * oct);
                }
            }
            for (i, x) in perm.into_iter().enumerate() {
                write(out, Self::CHILD + 16 + i * 4, x.to_ne_bytes());
            }
        }
        let mut cursor = Self::NODE_LINES;
        for (i, &index) in node.child.iter().enumerate() {
            let j = index as usize;
            let c = &nodes[j];
            let (lo, hi, addr) = if j == 0 {
                (
                    [FAR; 3],
                    [-FAR; 3],
                    if M == 4 {
                        EMPTY
                    } else {
                        crate::partition::cpu_leaf(layout.blocks[0])
                    },
                )
            } else if c.is_leaf() {
                let addr = layout.base[id] + cursor as u32;
                let leaf = &mut out[cursor..cursor + LEAF_LINES];
                cursor += LEAF_LINES;
                for lane in 0..4 {
                    let p = tree.primitive_indices()
                        [c.first_tri as usize + lane.min(c.tri_count as usize - 1)];
                    let [a, b, d] = tree.geometry.triangle(p);
                    for (k, x) in [a, sub(b, a), sub(d, a)].into_iter().flatten().enumerate() {
                        write(leaf, (4 * k + lane) * S, x.to_ne_bytes());
                    }
                    write(leaf, (36 + lane) * S, p.to_ne_bytes());
                }
                (c.min, c.max, crate::partition::cpu_leaf(addr))
            } else {
                (c.min, c.max, layout.base[j])
            };
            for k in 0..3 {
                write(out, (2 * k * M + i) * S, lo[k].to_ne_bytes());
                write(out, ((2 * k + 1) * M + i) * S, hi[k].to_ne_bytes());
            }
            write(out, Self::CHILD + 4 * i, addr.to_ne_bytes());
        }
    }
}
impl<const M: usize> CpuBvh<'_, M> {
    /// Match the ARM release kernels' fused arithmetic and tie order.
    /// BVH8 stays scalar, as in the upstream ARM build.
    /// The ARM BVH4 kernels return zero for closest-hit traversal cost.
    pub fn set_arm_kernel(&mut self, enabled: bool) {
        self.arm = M == 4 && enabled;
    }

    pub fn intersect(&self, ray: &mut Ray) -> i32 {
        self.trace::<false>(ray, &mut Vec::with_capacity(32))
    }
    pub fn is_occluded(&self, ray: &Ray) -> bool {
        let mut copy = *ray;
        self.trace::<true>(&mut copy, &mut Vec::with_capacity(32)) != 0
    }
    fn trace<const ANY: bool>(&self, ray: &mut Ray, stack: &mut Vec<(u32, Float)>) -> i32 {
        if M == 4 && self.arm {
            self.kernel::<ANY, true>(ray, stack)
        } else {
            self.kernel::<ANY, false>(ray, stack)
        }
    }
    fn kernel<const ANY: bool, const ARM: bool>(
        &self,
        ray: &mut Ray,
        stack: &mut Vec<(u32, Float)>,
    ) -> i32 {
        let mut steps = 0;
        let inv = ray.reciprocal();
        let offset: Vec3 = std::array::from_fn(|k| ray.origin[k] * inv[k]);
        let shift =
            2 * ((inv[0] >= 0.) as u32 + 2 * (inv[1] >= 0.) as u32 + 4 * (inv[2] >= 0.) as u32);
        stack.clear();
        stack.push((0, 0.));
        while let Some((addr, d)) = stack.pop() {
            if !ANY && d > ray.hit.t {
                continue;
            }
            let data = &self.data[(addr & MASK) as usize..];
            if addr & LEAF != 0 {
                let data = &data[..LEAF_LINES];
                // ARM reduces the four distances together and selects the highest
                // matching lane. Scalar traversal accepts the first tie instead.
                let cross = |a: Vec3, b: Vec3| -> Vec3 {
                    if !ARM {
                        return cross(a, b);
                    }
                    let [x, y, z] = a;
                    let [u, v, w] = b;
                    [
                        (-z).mul_add(v, y * w),
                        (-x).mul_add(w, z * u),
                        (-y).mul_add(u, x * v),
                    ]
                };
                let dot = |a: Vec3, b: Vec3| -> Float {
                    if ARM {
                        a[2].mul_add(b[2], a[0].mul_add(b[0], a[1] * b[1]))
                    } else {
                        dot(a, b)
                    }
                };
                let value = |i: usize| Float::from_ne_bytes(read(data, i * S));
                let candidates: [(Float, Float, Float); 4] = std::array::from_fn(|lane| {
                    let vec =
                        |i: usize| -> Vec3 { std::array::from_fn(|k| value((i + k) * 4 + lane)) };
                    let (a, e1, e2) = (vec(0), vec(3), vec(6));
                    let h = cross(ray.direction, e2);
                    let det = dot(e1, h);
                    let f = 1. / det;
                    let s = sub(ray.origin, a);
                    let u = f * dot(s, h);
                    let q = cross(s, e1);
                    let v = f * dot(ray.direction, q);
                    (f * dot(e2, q), u, v)
                });
                for i in 0..4 {
                    let lane = if ARM { 3 - i } else { i };
                    let (t, u, v) = candidates[lane];
                    if !(u >= 0. && v >= 0. && u + v <= 1. && t > 0. && t < ray.hit.t) {
                        continue;
                    }
                    let hit = Hit {
                        t,
                        u,
                        v,
                        prim: Index::from_ne_bytes(read(data, (36 + lane) * S)),
                        inst: 0,
                    };
                    if self.opacity.is_some_and(|m| !m.opaque(hit)) {
                        continue;
                    }
                    if ANY {
                        return 1;
                    }
                    ray.hit = hit;
                }
                continue;
            }
            steps += 1;
            // Gather a complete axis at once before applying the lane permutation.
            // Fixed-width contiguous reads let LLVM vectorize the slab products.
            let data = &data[..Self::NODE_LINES];
            let axis = |k: usize| {
                let plane = |side: usize| -> [Float; M] {
                    std::array::from_fn(|i| {
                        let pos = ((2 * k + side) * M + i) * S;
                        let x = Float::from_ne_bytes(read(data, pos));
                        if ARM {
                            x.mul_add(inv[k], -offset[k])
                        } else {
                            x * inv[k] - offset[k]
                        }
                    })
                };
                let pair = (plane(0), plane(1));
                if inv[k] >= 0. {
                    pair
                } else {
                    (pair.1, pair.0)
                }
            };
            let ((x, a), (y, b), (z, c)) = (axis(0), axis(1), axis(2));
            let near: [Float; M] = std::array::from_fn(|i| max(max(x[i], y[i]), max(z[i], 0.)));
            let far: [Float; M] =
                std::array::from_fn(|i| min(min(a[i], b[i]), min(c[i], ray.hit.t)));
            let word = |i: usize| u32::from_ne_bytes(read(data, Self::CHILD + i * 4));
            let base = stack.len();
            for rank in 0..M {
                let lane = if M == 4 && !ANY {
                    ((word(4 + rank) >> shift) & 3) as usize
                } else {
                    rank
                };
                let child = word(lane);
                if child & EMPTY != 0 {
                    continue;
                }
                let enter = near[lane];
                if enter > far[lane] {
                    continue;
                }
                let mut j = stack.len();
                if M == 8 && !ANY {
                    while j > base && stack[j - 1].1 <= enter {
                        j -= 1;
                    }
                }
                if M == 8 && !ANY {
                    stack.insert(j, (child, enter));
                } else {
                    stack.push((child, enter));
                }
            }
        }
        if ANY || ARM {
            0
        } else {
            steps
        }
    }
}
impl<const M: usize> CpuBvh<'_, M> {
    /// Trace in input order, sharing a traversal stack across each worker's rays.
    pub fn intersect_batch(&self, rays: &mut [Ray], threads: usize) -> Vec<i32> {
        let mut costs = vec![0; rays.len()];
        crate::parallel::chunks(rays, &mut costs, threads, |chunk, results| {
            let mut stack = Vec::with_capacity(32);
            for (r, out) in chunk.iter_mut().zip(results) {
                *out = self.trace::<false>(r, &mut stack);
            }
        });
        costs
    }
    pub fn occluded_batch(&self, rays: &[Ray], threads: usize) -> Vec<bool> {
        let run = |chunk: &[Ray], out: &mut [bool]| {
            let mut stack = Vec::with_capacity(32);
            for (&r, flag) in chunk.iter().zip(out) {
                let mut copy = r;
                *flag = self.trace::<true>(&mut copy, &mut stack) != 0;
            }
        };
        crate::parallel::map_chunks(rays, threads, run)
    }
}

impl CpuBvh<'_, 4> {
    /// Scalar reference kernel, with one reusable traversal stack per bundle.
    pub fn intersect_bundle(&self, rays: &mut [Ray; 64]) -> i32 {
        let mut stack = Vec::with_capacity(32);
        rays.iter_mut()
            .map(|ray| self.trace::<false>(ray, &mut stack))
            .sum()
    }
    pub fn is_occluded_bundle(&self, rays: &[Ray; 64], occluded: &mut [bool; 64]) -> i32 {
        let mut stack = Vec::with_capacity(32);
        for (mut_flag, &ray) in occluded.iter_mut().zip(rays) {
            let mut copy = ray;
            *mut_flag = self.trace::<true>(&mut copy, &mut stack) != 0;
        }
        64
    }
}
