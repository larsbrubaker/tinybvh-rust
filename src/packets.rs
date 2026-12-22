// WiVeC BVH4_CPU and TLAS traversal. A bit represents a whole packet, even
// when just one lane passes a box. Keep original slots across transforms so
// that shadow retirement and hit merging don't need a second index map.
use super::super::instance::Blas;
use super::{
    max, min, read, sub, CacheLine, CpuBvh, Float, Geometry, Hit, Index, Ray, Vec3, EMPTY, FAR,
    LEAF, MASK, S,
};
use crate::partition::bundle_lane;
use std::array::from_fn;

fn packets(mut bits: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if bits == 0 {
            return None;
        }
        let p = bits.trailing_zeros() as usize;
        bits = crate::partition::remaining_packets(bits);
        Some(p)
    })
}
fn lanes(bits: u32) -> impl Iterator<Item = usize> {
    packets(bits).flat_map(|p| (0..8).map(move |k| bundle_lane(p, k)))
}

pub(in super::super) fn run<const ANY: bool, const N: usize>(
    tree: Blas<'_>,
    rays: &mut [Ray; N],
    done: &mut [bool; N],
) -> i32 {
    let selected = crate::partition::bundle_mask(N);
    done.fill(false);
    trace::<ANY, N>(tree, rays, done, selected, 0, rays[0].mask)
}

fn trace<const ANY: bool, const N: usize>(
    tree: Blas<'_>,
    rays: &mut [Ray; N],
    done: &mut [bool; N],
    selected: u32,
    inst: Index,
    mask: u32,
) -> i32 {
    let grouped = match tree {
        Blas::Four(b) => b.opacity.is_none(),
        Blas::Binary(b) => b.is_tlas(),
        _ => false,
    };
    let inv: [Vec3; N] = from_fn(|i| rays[i].reciprocal());
    let octant = |i: usize| {
        inv[i]
            .iter()
            .enumerate()
            .fold(0usize, |o, (k, &d)| o | (((d >= 0.) as usize) << k))
    };
    let mut buckets = [0u32; 8];
    let mut cost = 0;
    for p in packets(selected) {
        let bit = 1 << p;
        if ANY && lanes(bit).all(|i| done[i]) {
            continue;
        }
        let o = octant(p * 8);
        if grouped && lanes(bit).all(|i| octant(i) == o) {
            buckets[o] |= bit;
            continue;
        }
        for i in lanes(bit) {
            if done[i] {
                continue;
            }
            let r = &mut rays[i];
            let mut tmp = Ray::new(r.origin, r.direction, r.hit.t);
            tmp.mask = mask;
            tmp.hit.inst = inst;
            if ANY {
                done[i] = tree.is_occluded(&tmp);
                cost += 1;
            } else {
                cost += tree.intersect(&mut tmp);
                if tmp.hit.t < r.hit.t {
                    r.hit = tmp.hit;
                    if inst != 0 {
                        r.hit.inst = inst
                    }
                }
            }
        }
    }
    for (oct, bits) in buckets.into_iter().enumerate() {
        if bits != 0 {
            let group = Group::new(rays, &inv, oct, bits);
            cost += group.walk::<ANY>(tree, rays, done, inst, mask);
        }
    }
    cost
}

#[derive(Clone, Copy)]
struct Slab {
    near: Vec3,
    far: Vec3,
}
fn distance(a: Vec3, b: Vec3, t: Float) -> Float {
    let enter = max(max(a[0], a[1]), max(a[2], 0.));
    let exit = min(min(b[0], b[1]), min(b[2], t));
    if enter <= exit {
        enter
    } else {
        FAR
    }
}

struct Group<'a, const N: usize> {
    inv: &'a [Vec3; N],
    offset: [Vec3; N],
    oct: usize,
    bits: u32,
    rd_min: Vec3,
    rd_max: Vec3,
    ro_min: Vec3,
    ro_max: Vec3,
}
impl<'a, const N: usize> Group<'a, N> {
    fn new(rays: &[Ray; N], inv: &'a [Vec3; N], oct: usize, bits: u32) -> Self {
        let mut g = Self {
            inv,
            offset: [[0.; 3]; N],
            oct,
            bits,
            rd_min: [Float::MAX; 3],
            rd_max: [Float::MIN; 3],
            ro_min: [Float::MAX; 3],
            ro_max: [Float::MIN; 3],
        };
        for i in lanes(bits) {
            for k in 0..3 {
                let d = inv[i][k];
                let off = rays[i].origin[k] * d;
                g.offset[i][k] = off;
                g.rd_min[k] = min(g.rd_min[k], d);
                g.rd_max[k] = max(g.rd_max[k], d);
                g.ro_min[k] = min(g.ro_min[k], off);
                g.ro_max[k] = max(g.ro_max[k], off);
            }
        }
        g
    }
    fn slab(&self, lo: Vec3, hi: Vec3) -> Slab {
        let side = |k| {
            if self.oct & (1usize << k) != 0 {
                0usize
            } else {
                1
            }
        };
        Slab {
            near: from_fn(|k| [lo, hi][side(k)][k]),
            far: from_fn(|k| [hi, lo][side(k)][k]),
        }
    }
    // The binary TLAS interval uses separate multiply and subtract.
    fn interval(&self, s: Slab, t: Float, fused: bool) -> Float {
        let bound = |x: Float, k: usize, o: Float, reduce: fn(Float, Float) -> Float| {
            let a = self.rd_min[k];
            let b = self.rd_max[k];
            if fused {
                reduce(x.mul_add(a, -o), x.mul_add(b, -o))
            } else {
                reduce(x * a, x * b) - o
            }
        };
        distance(
            from_fn(|k| bound(s.near[k], k, self.ro_max[k], min)),
            from_fn(|k| bound(s.far[k], k, self.ro_min[k], max)),
            t,
        )
    }
    fn entering(&self, s: Slab, rays: &[Ray; N], done: &[bool; N], leaf: bool) -> u32 {
        let mut active = 0;
        for p in packets(self.bits) {
            if lanes(1 << p).any(|i| {
                let project =
                    |b: Vec3| from_fn(|k| b[k].mul_add(self.inv[i][k], -self.offset[i][k]));
                !done[i] && distance(project(s.near), project(s.far), rays[i].hit.t) < FAR
            }) {
                active |= 1 << p;
                if !leaf {
                    break;
                }
            }
        }
        active
    }
    fn walk<const ANY: bool>(
        &self,
        tree: Blas<'_>,
        rays: &mut [Ray; N],
        done: &mut [bool; N],
        inst: Index,
        mask: u32,
    ) -> i32 {
        let mut stack = Vec::with_capacity(32);
        stack.push((0u32, None));
        let mut steps = 0;
        let limit = |r: &[Ray; N], d: &[bool; N]| {
            lanes(self.bits)
                .filter(|&i| !d[i])
                .map(|i| r[i].hit.t)
                .fold(-1., max)
        };
        let mut far = limit(rays, done);
        while let Some((addr, bounds)) = stack.pop() {
            let leaf = match tree {
                Blas::Four(_) => addr & LEAF != 0,
                Blas::Binary(b) => b.nodes[addr as usize].tri_count != 0,
                _ => unreachable!(),
            };
            let active = bounds.map_or(self.bits, |s| self.entering(s, rays, done, leaf));
            if active == 0 {
                continue;
            }
            match tree {
                Blas::Four(b) => {
                    let data = &b.data[(addr & MASK) as usize..];
                    if leaf {
                        if triangles::<ANY, N>(data, rays, done, active, inst) {
                            far = limit(rays, done)
                        }
                    } else {
                        steps += 1;
                        let word =
                            |i: usize| u32::from_ne_bytes(read(data, CpuBvh::<4>::CHILD + i * 4));
                        for rank in 0..4 {
                            let lane = if ANY {
                                rank
                            } else {
                                ((word(4 + rank) >> (2 * self.oct)) & 3) as usize
                            };
                            let child = word(lane);
                            if child & EMPTY != 0 {
                                continue;
                            }
                            let side = |j: usize| {
                                from_fn(|k| {
                                    Float::from_ne_bytes(read(data, ((2 * k + j) * 4 + lane) * S))
                                })
                            };
                            let s = self.slab(side(0), side(1));
                            if self.interval(s, far, true) < FAR {
                                stack.push((child, Some(s)))
                            }
                        }
                    }
                }
                Blas::Binary(b) => {
                    steps += 1;
                    let node = b.nodes[addr as usize];
                    let first = node.left_first as usize;
                    if leaf {
                        let Geometry::Instances(objects) = b.geometry.view() else {
                            unreachable!()
                        };
                        for &id in &b.indices[first..first + node.tri_count as usize] {
                            let obj = &objects[id as usize];
                            if !crate::partition::instance_visible(mask, obj.mask) {
                                continue;
                            }
                            let mut local = *rays;
                            for i in lanes(active) {
                                local[i] = obj.local_ray(&rays[i])
                            }
                            steps += trace::<ANY, N>(obj.blas, &mut local, done, active, id, mask);
                            if !ANY {
                                for i in lanes(active) {
                                    if local[i].hit.t < rays[i].hit.t {
                                        rays[i].hit = local[i].hit
                                    }
                                }
                            }
                        }
                        far = limit(rays, done);
                    } else {
                        let mut children = [first, first + 1].map(|index| {
                            let n = b.nodes[index];
                            let s = self.slab(n.min, n.max);
                            (self.interval(s, far, false), index as u32, s)
                        });
                        if !ANY && children[0].0 < children[1].0 {
                            children.swap(0, 1)
                        }
                        for (d, index, s) in children {
                            if d < FAR {
                                stack.push((index, Some(s)))
                            }
                        }
                    }
                }
                _ => unreachable!(),
            }
            if ANY && far < 0. {
                break;
            }
        }
        steps
    }
}

fn cross([x, y, z]: Vec3, [u, v, w]: Vec3) -> Vec3 {
    [
        y.mul_add(w, -(z * v)),
        z.mul_add(u, -(x * w)),
        x.mul_add(v, -(y * u)),
    ]
}
fn dot(a: Vec3, b: Vec3) -> Float {
    a[2].mul_add(b[2], a[0].mul_add(b[0], a[1] * b[1]))
}

fn triangles<const ANY: bool, const N: usize>(
    data: &[CacheLine],
    rays: &mut [Ray; N],
    done: &mut [bool; N],
    active: u32,
    inst: Index,
) -> bool {
    let id = |i: usize| Index::from_ne_bytes(read(data, (36 + i) * S));
    let mut count = 4;
    while count > 1 && id(count - 1) == id(count - 2) {
        count -= 1
    }
    let mut changed = false;
    for j in 0..count {
        let vec =
            |base: usize| from_fn(|k| Float::from_ne_bytes(read(data, ((base + k) * 4 + j) * S)));
        let (a, e1, e2) = (vec(0), vec(3), vec(6));
        for i in lanes(active) {
            if done[i] {
                continue;
            }
            let ray = &mut rays[i];
            let h = cross(ray.direction, e2);
            let det = dot(e1, h);
            let s = sub(ray.origin, a);
            let q = cross(s, e1);
            let uv_t = [dot(s, h), dot(ray.direction, q), dot(e2, q)];
            if ANY {
                let [u, v, t] = uv_t.map(|x| if det.is_sign_negative() { -x } else { x });
                if u >= 0. && v >= 0. && u + v <= det.abs() && t > 0. && t < ray.hit.t * det.abs() {
                    done[i] = true;
                    changed = true;
                }
            } else {
                let [u, v, t] = uv_t.map(|x| x * (1. / det));
                if u >= 0. && v >= 0. && u + v <= 1. && t > 0. && t < ray.hit.t {
                    ray.hit = Hit {
                        u,
                        v,
                        t,
                        prim: id(j),
                        inst,
                    };
                    changed = true;
                }
            }
        }
    }
    changed
}
