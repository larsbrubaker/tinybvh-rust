use super::geometry::Geometry;
use super::instance::Blas;
use super::tree::{max, min};
use super::{saturate_rcp, Bvh, Float, Index, Node, Triangle, Vec3, FAR};
use crate::c_api::{Code, Layout};

/// Distance parameter, barycentric coordinates and original triangle index.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub t: Float,
    pub u: Float,
    pub v: Float,
    pub prim: Index,
    /// Instance that owns the closest hit. During traversal this can differ
    /// from the current object in [Ray::inst_idx].
    pub inst: Index,
}

/// Ray with an exclusive upper bound in hit.t.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
    /// Current BLAS instance, corresponding to TinyBVH's instIdx.
    /// Always unshifted. Packing is applied only to the output hit.
    /// Constructors use zero. TLAS traversal supplies the local placement.
    pub inst_idx: Index,
    pub hit: Hit,
    /// An instance is visible if any bit overlaps its mask.
    pub mask: u32,
}

pub(super) fn sub(a: Vec3, b: Vec3) -> Vec3 {
    super::math::sub(a, b)
}
pub(super) use super::math::cross;
#[inline]
pub(super) fn dot(a: Vec3, b: Vec3) -> Float {
    super::math::dot(a, b)
}

/// Signed reciprocal saturated at TinyBVH's precision-specific limit.
/// For zero or NaN inputs the result retains the input sign.
#[inline]
pub fn safe_rcp(x: Float) -> Float {
    Float::from_bits(saturate_rcp(x.to_bits(), (1. / x).to_bits()))
}

impl Ray {
    /// Keeps direction unnormalized, as in TinyBVH 1.9.
    pub fn new(origin: Vec3, direction: Vec3, t_max: Float) -> Self {
        Self::with_mask(origin, direction, t_max, 0xffff)
    }
    /// Construct a ray as in TinyBVH with `NORMALIZE_RAY_DIR` enabled.
    /// The distance limit is unchanged. Zero-length directions stay zero.
    pub fn new_normalized(origin: Vec3, direction: Vec3, t_max: Float) -> Self {
        Self::normalized_with_mask(origin, direction, t_max, 0xffff)
    }
    /// Normalize the direction and keep the low 16 visibility bits.
    pub fn normalized_with_mask(origin: Vec3, direction: Vec3, t_max: Float, mask: u32) -> Self {
        let mut ray = Self::with_mask(origin, direction, t_max, mask);
        ray.normalize();
        ray
    }
    /// Upstream's four-argument constructor retains the low 16 bits.
    /// Assign `ray.mask` directly to select any of the 32 visibility bits.
    pub fn with_mask(origin: Vec3, direction: Vec3, t_max: Float, mask: u32) -> Self {
        Self {
            origin,
            direction,
            mask: crate::partition::constructor_mask(mask),
            inst_idx: 0,
            hit: Hit {
                t: t_max,
                u: 0.,
                v: 0.,
                prim: 0,
                inst: 0,
            },
        }
    }
    /// Record the primitive and current instance without changing distance
    /// or barycentrics, as in TinyBVH's SetHitPrim.
    #[inline]
    pub fn set_hit_prim(&mut self, prim: Index) {
        super::set_hit_ids(&mut self.hit.prim, &mut self.hit.inst, prim, self.inst_idx);
    }
    /// Signed reciprocal capped at the precision-specific limit, including for zero components.
    pub fn reciprocal(&self) -> Vec3 {
        self.direction.map(safe_rcp)
    }
    /// Explicitly normalize the direction, preserving a zero direction.
    pub fn normalize(&mut self) {
        self.direction = super::math::normalize(self.direction);
    }
    /// Entry parameter for the standalone TinyBVH slab test. A ray starting
    /// inside the box can return a negative entry. Misses return FAR.
    pub fn intersect_aabb(&self, lo: Vec3, hi: Vec3) -> Float {
        self.slab_distance(lo, hi, self.reciprocal())
    }
    #[inline(always)]
    pub(super) fn slab_distance(&self, lo: Vec3, hi: Vec3, inv: Vec3) -> Float {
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
    pub(super) fn triangle(&self, [a, b, c]: Triangle, prim: Index) -> Option<Hit> {
        self.triangle_edges(a, sub(b, a), sub(c, a), prim)
    }
    #[inline(always)]
    pub(super) fn triangle_edges(&self, a: Vec3, e1: Vec3, e2: Vec3, prim: Index) -> Option<Hit> {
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
            inst: self.inst_idx,
        })
    }
}

// Only the common triangle kernel is specialized for all eight octants.
const DYNAMIC: usize = 8;

#[inline(always)]
fn distance<const FUSED: bool, const OCT: usize>(
    node: &Node,
    inv: Vec3,
    offset: Vec3,
    limit: Float,
) -> Float {
    let mut near = [0.; 3];
    let mut far = [0.; 3];
    for k in 0..3 {
        let positive = if OCT == DYNAMIC {
            inv[k] >= 0.
        } else {
            OCT & (1 << k) != 0
        };
        let (a, b) = if positive {
            (node.min[k], node.max[k])
        } else {
            (node.max[k], node.min[k])
        };
        let slab = |x| super::math::fma::<FUSED>(x, inv[k], -offset[k]);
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

const FUSED_SLAB: bool =
    size_of::<Float>() == 4 && cfg!(any(target_arch = "aarch64", target_feature = "fma"));

impl Bvh<'_> {
    /// Shortens the ray to the closest hit and returns TinyBVH's traversal cost.
    /// A miss preserves the previous hit.
    pub fn intersect(&self, ray: &mut Ray) -> i32 {
        self.trace::<false>(ray, |_| {}).0
    }
    /// Match C++ `_DEBUG` costs through nested instances. Only packed
    /// SIMD descendants change their accounting.
    #[cfg(feature = "diagnostics")]
    pub fn intersect_debug(&self, ray: &mut Ray) -> i32 {
        if !self.is_tlas() {
            return self.intersect(ray);
        }
        self.walk_inner::<false, false, FUSED_SLAB, false, true, DYNAMIC>(
            ray,
            |_| {},
            &[],
            ray.reciprocal(),
        )
        .expect("unchecked traversal cannot fail")
        .0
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
        if let Geometry::Soup(mesh) = self.geometry.view() {
            if !self.watertight && self.opacity.is_none() {
                return self.walk::<ANY, true, FUSED_SLAB>(ray, visit, mesh);
            }
        }
        self.walk::<ANY, false, FUSED_SLAB>(ray, visit, &[])
    }
    pub(crate) fn protocol_trace<const ANY: bool>(
        &self,
        ray: &mut Ray,
    ) -> Result<(i32, bool), Code> {
        // Bounds are sufficient to build a TLAS. They require callbacks
        // only when traversal actually dispatches to this BLAS.
        if matches!(self.geometry.view(), Geometry::Custom(None, _)) {
            return Err(crate::c_api::missing_callbacks());
        }
        ray.validate_protocol(Layout::Bvh, ANY)?;
        if !self.is_tlas() {
            return Ok(self.trace::<ANY>(ray, |_| {}));
        }
        self.walk_inner::<ANY, false, FUSED_SLAB, true, false, DYNAMIC>(
            ray,
            |_| {},
            &[],
            ray.reciprocal(),
        )
    }

    pub(super) fn walk<const ANY: bool, const PLAIN: bool, const FUSED: bool>(
        &self,
        ray: &mut Ray,
        visit: impl FnMut(usize),
        mesh: &[Triangle],
    ) -> (i32, bool) {
        let inv = ray.reciprocal();
        macro_rules! walk {
            ($oct:expr) => {
                self.walk_inner::<ANY, PLAIN, FUSED, false, false, $oct>(ray, visit, mesh, inv)
            };
        }
        let result = if PLAIN && FUSED == FUSED_SLAB && !cfg!(target_family = "wasm") {
            match crate::octant_sort::index(inv[0] >= 0., inv[1] >= 0., inv[2] >= 0.) {
                0 => walk!(0),
                1 => walk!(1),
                2 => walk!(2),
                3 => walk!(3),
                4 => walk!(4),
                5 => walk!(5),
                6 => walk!(6),
                7 => walk!(7),
                _ => unreachable!(),
            }
        } else {
            walk!(DYNAMIC)
        };
        result.expect("unchecked traversal cannot fail")
    }

    fn walk_inner<
        const ANY: bool,
        const PLAIN: bool,
        const FUSED: bool,
        const CHECKED: bool,
        const DEBUG: bool,
        const OCT: usize,
    >(
        &self,
        ray: &mut Ray,
        mut visit: impl FnMut(usize),
        mesh: &[Triangle],
        inv: Vec3,
    ) -> Result<(i32, bool), Code> {
        let geometry = self.geometry.view();
        let offset = std::array::from_fn(|i| ray.origin[i] * inv[i]);
        let mut cost = 0.0 as Float;
        // Descend immediately into the nearer child. Only deferred siblings
        // need storage. Unusually deep trees can spill without a depth limit.
        let mut pending = crate::partition::DeferredNodes::new();
        let mut i = 0;
        loop {
            visit(i);
            cost += self.costs.traversal as Float;
            let node = &self.nodes[i];
            let first = node.left_first as usize;
            if node.is_leaf() {
                for &p in &self.indices[first..first + node.tri_count as usize] {
                    let accepted = if PLAIN {
                        cost += self.costs.intersection as Float;
                        ray.triangle(mesh[p as usize], p)
                    } else {
                        if let Geometry::Instances(instances) = geometry {
                            let instance = &instances[p as usize];
                            if !crate::partition::instance_visible(ray.mask, instance.mask) {
                                continue;
                            }
                            let mut local = instance.local_ray(ray);
                            // Keep the previous hit visible to both callbacks.
                            local.inst_idx = p;
                            let (steps, blocked) = if CHECKED {
                                instance
                                    .blas
                                    .protocol_trace::<ANY>(&mut local)
                                    .inspect_err(|_| {
                                        // The wide closest-hit path transforms the caller's
                                        // ray in place and restores it only on success.
                                        if !ANY
                                            && matches!(
                                                instance.blas,
                                                Blas::Four(_) | Blas::Eight(_)
                                            )
                                        {
                                            ray.inst_idx = p;
                                            ray.origin = local.origin;
                                            ray.direction = local.direction;
                                        }
                                    })?
                            } else if ANY {
                                (0, instance.blas.is_occluded(&local))
                            } else {
                                (instance.blas.intersect::<DEBUG>(&mut local), false)
                            };
                            if blocked {
                                return Ok((cost as i32, true));
                            }
                            if !ANY {
                                cost += steps as Float;
                                // IntersectTLASOctant copies the entire accepted
                                // record. A custom callback can resolve a tie
                                // without shortening t. Misses retain the input.
                                ray.hit = local.hit;
                            }
                            continue;
                        }
                        cost += self.costs.intersection as Float;
                        match geometry {
                            Geometry::Custom(Some(g), _) if ANY => {
                                if g.is_occluded(ray, p) {
                                    return Ok((cost as i32, true));
                                }
                                continue;
                            }
                            Geometry::Custom(Some(g), _) => {
                                // SetHitPrim uses the incoming instance even if
                                // the callback supplied a different hit ID.
                                g.intersect(ray, p).map(|hit| Hit {
                                    inst: ray.inst_idx,
                                    ..hit
                                })
                            }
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
                            return Ok((cost as i32, true));
                        }
                        ray.hit = hit;
                    }
                }
            } else {
                let pair = &self.nodes[first..first + 2];
                let a = distance::<FUSED, OCT>(&pair[0], inv, offset, ray.hit.t);
                let b = distance::<FUSED, OCT>(&pair[1], inv, offset, ray.hit.t);
                let (near, far) = if a > b {
                    ((first + 1, b), (first, a))
                } else {
                    ((first, a), (first + 1, b))
                };
                if near.1 != FAR {
                    if far.1 != FAR {
                        pending.push(far.0);
                    }
                    i = near.0;
                    continue;
                }
            }
            if let Some(next) = pending.pop() {
                i = next
            } else {
                break;
            }
        }
        Ok((cost as i32, false))
    }
}

crate::parallel::batch_queries!(Bvh<'_>);

#[cfg(test)]
#[test]
fn deferred_siblings_survive_the_inline_boundary_in_both_query_modes() {
    for depth in [1, 63, 64, 65, 129] {
        // A comb forces a tie at every inner node. Only the last deferred
        // sibling contains the ray, so even any-hit must drain the stack.
        let mut mesh = vec![[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]; depth + 1];
        mesh[1][0] = [1., 1., 0.];
        let mut tree = Bvh::build(&mesh);
        tree.indices = (0..=depth as Index).collect();
        let leaf = Node {
            min: [0.; 3],
            max: [1., 1., 0.],
            left_first: 0,
            tri_count: 1,
        };
        tree.nodes = vec![leaf, Node::default()];
        for level in 0..depth {
            tree.nodes[level * 2] = Node {
                left_first: tree.nodes.len() as Index,
                tri_count: 0,
                ..leaf
            };
            tree.nodes.push(leaf);
            tree.nodes.push(Node {
                left_first: level as Index + 1,
                ..leaf
            });
        }
        let mut ray = Ray::new([0.75, 0.75, 1.], [0., 0., -1.], FAR);
        assert!(tree.is_occluded(&ray));
        assert!(tree.intersect_sphere([0.75, 0.75, 0.], 0.125));
        // Replace the only hit with a duplicate miss. Every box still
        // overlaps so the sphere query must drain all deferred siblings.
        tree.indices[1] = 0;
        assert!(!tree.intersect_sphere([0.75, 0.75, 0.], 0.125));
        tree.indices[1] = 1;
        let mut order = Vec::new();
        tree.trace::<false>(&mut ray, |i| order.push(i));
        assert_eq!(ray.hit.prim, 1);
        let expected = (0..=depth)
            .map(|i| i * 2)
            .chain((1..=depth).rev().map(|i| i * 2 + 1));
        assert!(order.into_iter().eq(expected));
    }
}
