// BVH4_CPU::IntersectOctant and IsOccludedOctant on ARM and AVX2. Keep the
// selected child in a register and stack only its deferred siblings.
// The compiler can vectorize the four independent slab comparisons.
use super::{leaf, read, CpuBvh, Float, Ray, Vec3, LEAF, LEAF_LINES, MASK, S};

macro_rules! dispatch_octant {
    ($octant:expr, $run:ident) => {{
        match $octant {
            0 => $run!(0),
            1 => $run!(1),
            2 => $run!(2),
            3 => $run!(3),
            4 => $run!(4),
            5 => $run!(5),
            6 => $run!(6),
            7 => $run!(7),
            _ => unreachable!(),
        }
    }};
}

impl<const M: usize> CpuBvh<'_, M> {
    // Equal direction bits preserve signed zero. Mixed batches stop
    // scanning at the first mismatch and dispatch per ray.
    pub(super) fn uniform_neon(&self, rays: &[Ray]) -> bool {
        if self.kernel != crate::CpuKernel::Neon || rays.len() < 8 {
            return false;
        }
        let direction = rays[0].direction.map(Float::to_bits);
        rays[1..]
            .iter()
            .all(|r| r.direction.map(Float::to_bits) == direction)
    }

    pub(super) fn neon_closest<const DEBUG: bool>(
        &self,
        rays: &mut [Ray],
        costs: &mut [i32],
        stack: &mut super::TraversalStack,
    ) {
        let inv = rays[0].reciprocal();
        macro_rules! run {
            ($o:literal) => {{
                for (ray, cost) in rays.iter_mut().zip(costs) {
                    *cost = self.fused_octant::<false, DEBUG, false, $o>(ray, stack, inv);
                }
            }};
        }
        dispatch_octant!(
            crate::octant_sort::index(inv[0] >= 0., inv[1] >= 0., inv[2] >= 0.),
            run
        )
    }

    // The caller checked that every ray has identical direction bits.
    // Select one specialized loop per worker, keeping per-ray distance
    // limits, origins and opacity handling in the ordinary shadow kernel.
    pub(super) fn neon_parallel_rays(
        &self,
        rays: &[Ray],
        flags: &mut [bool],
        stack: &mut super::TraversalStack,
    ) {
        let inv = rays[0].reciprocal();
        macro_rules! run {
            ($o:literal) => {{
                for (&ray, flag) in rays.iter().zip(flags) {
                    *flag =
                        self.fused_octant::<true, false, false, $o>(&mut { ray }, stack, inv) != 0;
                }
            }};
        }
        dispatch_octant!(
            crate::octant_sort::index(inv[0] >= 0., inv[1] >= 0., inv[2] >= 0.),
            run
        )
    }

    // Fix all six plane offsets before entering the traversal loop.
    #[inline]
    pub(super) fn fused4<const ANY: bool, const DEBUG: bool, const X86: bool>(
        &self,
        ray: &mut Ray,
        stack: &mut super::TraversalStack,
        inv: Vec3,
        octant: usize,
    ) -> i32 {
        macro_rules! run {
            ($o:literal) => {
                self.fused_octant::<ANY, DEBUG, X86, $o>(ray, stack, inv)
            };
        }
        dispatch_octant!(octant, run)
    }

    fn fused_octant<const ANY: bool, const DEBUG: bool, const X86: bool, const OCT: usize>(
        &self,
        ray: &mut Ray,
        stack: &mut super::TraversalStack,
        inv: Vec3,
    ) -> i32 {
        debug_assert_eq!(M, 4);
        // Upstream enters the outer loop even for a root miss. Only a
        // successful pop after a leaf starts another pass.
        let mut steps = u32::from(DEBUG);
        if ray.hit.t.is_nan() || ray.hit.t < 0. {
            return steps as i32;
        }
        let offset: Vec3 = std::array::from_fn(|k| ray.origin[k] * inv[k]);
        // Only deeper paths need the worker's reusable spill vector.
        // A previous shadow ray may have returned with children pending.
        if ANY {
            stack.shadows.clear();
        } else {
            stack.entries.clear();
        }
        let mut shadows = [0u32; 16];
        let mut local = [(0u32, 0. as Float); 8];
        let mut top = 0;
        let mut addr = 0u32;
        'walk: loop {
            while addr & LEAF == 0 {
                let at = addr as usize;
                let data = &self.data[at..at + Self::NODE_LINES];
                let plane = |k: usize, far: bool| -> [Float; 4] {
                    let side = usize::from((OCT & (1 << k) == 0) ^ far);
                    std::array::from_fn(|i| {
                        let x = Float::from_ne_bytes(read(data, ((2 * k + side) * 4 + i) * S));
                        x.mul_add(inv[k], -offset[k])
                    })
                };
                let (x, y, z) = (plane(0, false), plane(1, false), plane(2, false));
                let (a, b, c) = (plane(0, true), plane(1, true), plane(2, true));
                // x86 MAX/MIN choose the second operand on ties and NaNs.
                // Keep the reference grouping, including the limit and zero.
                let near: [Float; 4] = std::array::from_fn(|i| {
                    if X86 {
                        super::max(super::max(0., x[i]), super::max(y[i], z[i]))
                    } else {
                        x[i].max(y[i]).max(z[i].max(0.))
                    }
                });
                let far: [Float; 4] = std::array::from_fn(|i| {
                    if X86 {
                        super::min(super::min(a[i], ray.hit.t), super::min(b[i], c[i]))
                    } else {
                        a[i].min(b[i]).min(c[i].min(ray.hit.t))
                    }
                });
                let word = |i: usize| u32::from_ne_bytes(read(data, Self::CHILD + 4 * i));
                // ARM FMAX/FMIN propagate unordered operands. Rust max/min
                // can discard a NaN, so require each slab to be ordered too.
                let ordered = |i: usize| (x[i] <= a[i]) & (y[i] <= b[i]) & (z[i] <= c[i]);
                let pack =
                    |lanes: [bool; 4]| u32::from_le_bytes(lanes.map(crate::octant_sort::slab_byte));
                let mask = if X86 && ANY {
                    crate::octant_sort::shadow_mask(std::array::from_fn(|i| near[i] <= far[i]))
                } else if X86 {
                    pack(std::array::from_fn(|i| near[i] <= far[i]))
                } else if ANY && S == 4 {
                    // Separate masks keep both four-wide comparisons vectorized
                    // when shadow traversal consumes fixed lanes on ARM.
                    pack(std::array::from_fn(ordered))
                        & pack(std::array::from_fn(|i| near[i] <= far[i]))
                } else {
                    pack(std::array::from_fn(|i| (near[i] <= far[i]) & ordered(i)))
                };
                // Test the whole AVX2 shadow mask before consuming individual
                // lanes so LLVM can keep the four slab checks together.
                // A deferred child may still hit after all four slabs miss.
                if (!ANY || X86) && mask == 0 {
                    break;
                }
                let active = |lane: usize| crate::octant_sort::active(mask, lane, word(lane));
                // Closest-hit ranks run far to near. Shadows visit lanes
                // zero through three regardless of octant.
                let [l0, l1, l2, l3]: [usize; 4] = std::array::from_fn(|i| {
                    if ANY {
                        3 - i
                    } else {
                        crate::octant_sort::permutation_lane(word(i + 4), OCT)
                    }
                });
                let mut push = |lane: usize| {
                    if active(lane) {
                        if ANY {
                            crate::arm_stack::push(
                                &mut shadows,
                                &mut stack.shadows,
                                top,
                                word(lane),
                            );
                        } else {
                            crate::arm_stack::push(
                                &mut local,
                                &mut stack.entries,
                                top,
                                (word(lane), near[lane]),
                            );
                        }
                        top += 1;
                    }
                };
                addr = if active(l3) {
                    push(l0);
                    push(l1);
                    push(l2);
                    word(l3)
                } else if active(l2) {
                    push(l0);
                    push(l1);
                    word(l2)
                } else if active(l1) {
                    push(l0);
                    word(l1)
                } else if active(l0) {
                    word(l0)
                } else {
                    break;
                };
            }
            if addr & LEAF != 0 {
                let at = (addr & MASK) as usize;
                let data = &self.data[at..at + LEAF_LINES];
                let hit = if let Some(map) = self.opacity {
                    opacity_test::<ANY, X86>(data, ray, map)
                } else {
                    leaf::test::<4, ANY, true, X86, true>(data, ray, None)
                };
                if hit && ANY {
                    return 1;
                }
            }
            while top > 0 {
                top -= 1;
                if ANY {
                    addr = crate::arm_stack::pop(&shadows, &mut stack.shadows, top);
                    continue 'walk;
                }
                let (child, d) = crate::arm_stack::pop(&local, &mut stack.entries, top);
                if d <= ray.hit.t {
                    if DEBUG {
                        steps = crate::octant_sort::resume_pass(steps, addr & LEAF != 0);
                    }
                    addr = child;
                    continue 'walk;
                }
            }
            return steps as i32;
        }
    }
}

// Keep the opacity path shared across the eight specialized octants.
#[inline(never)]
fn opacity_test<const ANY: bool, const X86: bool>(
    data: &[super::CacheLine],
    ray: &mut Ray,
    opacity: super::Opacity<'_>,
) -> bool {
    leaf::test::<4, ANY, true, X86, true>(data, ray, Some(opacity))
}
