use super::geometry::Geometry;
use super::tree::{max, min};
use super::{Bvh, Float, Index, Node, Triangle, Vec3, FAR, RCP_LIMIT};

/// Distance parameter, barycentric coordinates and original triangle index.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub t: Float,
    pub u: Float,
    pub v: Float,
    pub prim: Index,
    /// Instance index for a top-level hit.
    pub inst: Index,
}

/// Ray with an exclusive upper bound in hit.t.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
    pub hit: Hit,
    /// An instance is visible if any bit overlaps its mask.
    pub mask: u16,
}

pub(super) fn sub(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] - b[i])
}
pub(super) fn dot(a: Vec3, b: Vec3) -> Float {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub(super) fn cross([x, y, z]: Vec3, [a, b, c]: Vec3) -> Vec3 {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}

impl Ray {
    /// Keeps direction unnormalized, as in TinyBVH 1.9.
    pub fn new(origin: Vec3, direction: Vec3, t_max: Float) -> Self {
        Self {
            origin,
            direction,
            mask: u16::MAX,
            hit: Hit {
                t: t_max,
                u: 0.,
                v: 0.,
                prim: 0,
                inst: 0,
            },
        }
    }
    /// Signed reciprocal capped at the precision-specific limit, including for zero components.
    pub fn reciprocal(&self) -> Vec3 {
        let limit = RCP_LIMIT;
        self.direction.map(|x| {
            let r = 1. / x;
            if r.abs() <= limit {
                r
            } else {
                limit.copysign(x)
            }
        })
    }
    /// Explicitly normalize the direction, preserving a zero direction.
    pub fn normalize(&mut self) {
        let length = dot(self.direction, self.direction).sqrt();
        let inv = if length == 0. { 0. } else { 1. / length };
        self.direction = self.direction.map(|x| x * inv);
    }
    /// Entry parameter for the standalone TinyBVH slab test. A ray starting
    /// inside the box can return a negative entry. Misses return FAR.
    pub fn intersect_aabb(&self, lo: Vec3, hi: Vec3) -> Float {
        let inv = self.reciprocal();
        let slab = |i: usize| {
            let a = (lo[i] - self.origin[i]) * inv[i];
            let b = (hi[i] - self.origin[i]) * inv[i];
            (min(a, b), max(a, b))
        };
        let (mut start, mut end) = slab(0);
        for i in 1..3 {
            let (a, b) = slab(i);
            start = max(start, a);
            end = min(end, b);
        }
        if end >= start && start < self.hit.t && end >= 0. {
            start
        } else {
            FAR
        }
    }

    #[inline(always)]
    fn triangle(&self, [a, b, c]: Triangle, prim: Index) -> Option<Hit> {
        let e1 = sub(b, a);
        let e2 = sub(c, a);
        let h = cross(self.direction, e2);
        let det = dot(e1, h);
        if det == 0. {
            return None;
        }
        let f = 1. / det;
        let s = sub(self.origin, a);
        let u = f * dot(s, h);
        let q = cross(s, e1);
        let v = f * dot(self.direction, q);
        if !(u >= 0. && v >= 0. && u + v <= 1.) {
            return None;
        }
        let t = f * dot(e2, q);
        (t >= 0. && t < self.hit.t).then_some(Hit {
            t,
            u,
            v,
            prim,
            inst: 0,
        })
    }
}

#[inline(always)]
fn distance(node: &Node, inv: Vec3, offset: Vec3, limit: Float) -> Float {
    let mut near = [0.; 3];
    let mut far = [0.; 3];
    for k in 0..3 {
        let (a, b) = if inv[k] >= 0. {
            (node.min[k], node.max[k])
        } else {
            (node.max[k], node.min[k])
        };
        // The reference uses fmaf on targets advertising FP_FAST_FMAF.
        let slab = |x: Float| {
            if size_of::<Float>() == 4 && cfg!(any(target_arch = "aarch64", target_feature = "fma"))
            {
                x.mul_add(inv[k], -offset[k])
            } else {
                x * inv[k] - offset[k]
            }
        };
        near[k] = slab(a);
        far[k] = slab(b);
    }
    let start = max(max(near[0], near[1]), max(near[2], 0.));
    let end = min(min(far[0], far[1]), min(far[2], limit));
    if end >= start {
        start
    } else {
        FAR
    }
}

impl Bvh<'_> {
    /// Shortens the ray to the closest hit and returns TinyBVH's traversal cost.
    /// A miss preserves the previous hit.
    pub fn intersect(&self, ray: &mut Ray) -> i32 {
        self.trace::<false>(ray, |_| {}).0
    }
    /// Stops at the first hit in [0, hit.t).
    pub fn is_occluded(&self, ray: &Ray) -> bool {
        self.trace::<true>(&mut { *ray }, |_| {}).1
    }

    /// Instrument closest-hit traversal with the index of every node entered.
    #[cfg(feature = "diagnostics")]
    pub fn intersect_with_visit(&self, ray: &mut Ray, visit: impl FnMut(usize)) -> i32 {
        self.trace::<false>(ray, visit).0
    }

    fn trace<const ANY: bool>(&self, ray: &mut Ray, visit: impl FnMut(usize)) -> (i32, bool) {
        // Select the common triangle path once per query, outside the node loop.
        if let Geometry::Soup(mesh) = self.geometry {
            if !self.watertight && self.opacity.is_none() {
                return self.walk::<ANY, true>(ray, visit, mesh);
            }
        }
        self.walk::<ANY, false>(ray, visit, &[])
    }
    fn walk<const ANY: bool, const PLAIN: bool>(
        &self,
        ray: &mut Ray,
        mut visit: impl FnMut(usize),
        mesh: &[Triangle],
    ) -> (i32, bool) {
        let inv = ray.reciprocal();
        let offset = std::array::from_fn(|i| ray.origin[i] * inv[i]);
        let mut cost = 0.0 as Float;
        // Descend immediately into the nearer child. Only deferred siblings
        // need storage. Unusually deep trees can spill without a depth limit.
        let mut pending = [0usize; 64];
        let mut overflow = Vec::new();
        let mut len = 0;
        let mut i = 0;
        loop {
            visit(i);
            cost += 1.;
            let node = &self.nodes[i];
            let first = node.left_first as usize;
            if node.is_leaf() {
                for &p in &self.indices[first..first + node.tri_count as usize] {
                    let accepted = if PLAIN {
                        cost += 1.;
                        ray.triangle(mesh[p as usize], p)
                    } else {
                        if let Geometry::Instances(instances) = self.geometry {
                            let instance = &instances[p as usize];
                            if ray.mask & instance.mask == 0 {
                                continue;
                            }
                            let mut local = instance.local_ray(ray);
                            if ANY {
                                if instance.blas.is_occluded(&local) {
                                    return (cost as i32, true);
                                }
                            } else {
                                cost += instance.blas.intersect(&mut local) as Float;
                                if local.hit.t < ray.hit.t {
                                    local.hit.inst = p;
                                    ray.hit = local.hit;
                                }
                            }
                            continue;
                        }
                        cost += 1.;
                        match self.geometry {
                            Geometry::Custom(g) if ANY => {
                                if g.is_occluded(ray, p) {
                                    return (cost as i32, true);
                                }
                                continue;
                            }
                            Geometry::Custom(g) => g.intersect(ray, p),
                            geometry => {
                                let tri = geometry.triangle(p);
                                let hit = if self.watertight {
                                    ray.watertight(tri, p, inv)
                                } else {
                                    ray.triangle(tri, p)
                                };
                                hit.filter(|&h| self.opacity.is_none_or(|map| map.opaque(h)))
                            }
                        }
                    };
                    if let Some(hit) = accepted {
                        if ANY {
                            return (cost as i32, true);
                        }
                        ray.hit = hit;
                    }
                }
            } else {
                let pair = &self.nodes[first..first + 2];
                let a = distance(&pair[0], inv, offset, ray.hit.t);
                let b = distance(&pair[1], inv, offset, ray.hit.t);
                let (near, far) = if a > b {
                    ((first + 1, b), (first, a))
                } else {
                    ((first, a), (first + 1, b))
                };
                if near.1 != FAR {
                    if far.1 != FAR {
                        if len < pending.len() {
                            pending[len] = far.0;
                            len += 1;
                        } else {
                            overflow.push(far.0)
                        }
                    }
                    i = near.0;
                    continue;
                }
            }
            if let Some(next) = overflow.pop() {
                i = next
            } else if len != 0 {
                len -= 1;
                i = pending[len]
            } else {
                break;
            }
        }
        (cost as i32, false)
    }
}

impl Bvh<'_> {
    /// Trace rays in input order. Zero selects available native CPUs, one
    /// forces sequential work. Returns one traversal cost per ray.
    pub fn intersect_batch(&self, rays: &mut [Ray], threads: usize) -> Vec<i32> {
        let mut costs = vec![0; rays.len()];
        crate::parallel::chunks(rays, &mut costs, threads, |input, out| {
            for (r, c) in input.iter_mut().zip(out) {
                *c = self.intersect(r);
            }
        });
        costs
    }
    /// Occlusion flags in input order. The same worker policy as intersect_batch applies.
    pub fn occluded_batch(&self, rays: &[Ray], threads: usize) -> Vec<bool> {
        let mut result = vec![false; rays.len()];
        if rays.is_empty() {
            return result;
        }
        let n = if rays.len() < 512 {
            1
        } else {
            crate::parallel::workers(threads).min(rays.len() / 256)
        };
        let process = |input: &[Ray], out: &mut [bool]| {
            for (r, flag) in input.iter().zip(out) {
                *flag = self.is_occluded(r)
            }
        };
        if n == 1 {
            process(rays, &mut result)
        } else {
            let size = rays.len().div_ceil(n);
            std::thread::scope(|scope| {
                let mut chunks = rays.chunks(size).zip(result.chunks_mut(size));
                let (first, out) = chunks.next().unwrap();
                for (x, y) in chunks {
                    scope.spawn(move || process(x, y));
                }
                process(first, out);
            });
        }
        result
    }
}
