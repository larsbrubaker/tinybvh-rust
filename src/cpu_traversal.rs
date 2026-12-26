// BVH4_CPU and BVH8_CPU single-ray entry points and wide slab traversal.
use super::{
    leaf, max, min, read, CpuBvh, CpuKernel, Float, Ray, Vec3, EMPTY, LEAF, LEAF_LINES, MASK, S,
};
use crate::octant_sort::index;

impl<const M: usize> CpuBvh<'_, M> {
    // Fused four-way kernels only allocate when the inline stack overflows.
    #[inline]
    pub(super) fn traversal_stack(&self) -> super::TraversalStack {
        let mut stack = super::TraversalStack::default();
        if M != 4 || !matches!(self.kernel, CpuKernel::Neon | CpuKernel::Avx2) {
            stack.entries.reserve(32);
        }
        stack
    }

    pub fn intersect(&self, ray: &mut Ray) -> i32 {
        self.trace::<false>(ray, &mut self.traversal_stack())
    }
    /// Match TinyBVH compiled with `_DEBUG`. SIMD BVH4 counts outer
    /// traversal passes, including the first pass on a miss. SIMD BVH8
    /// and scalar kernels count interior nodes. Hit records are unchanged
    /// from [Self::intersect] for the same input ray.
    #[cfg(feature = "diagnostics")]
    pub fn intersect_debug(&self, ray: &mut Ray) -> i32 {
        self.counted_trace::<false, true>(ray, &mut self.traversal_stack())
    }

    /// Explicit signs as in [Self::intersect_octant], with the traversal
    /// counter of [Self::intersect_debug].
    #[cfg(feature = "diagnostics")]
    pub fn intersect_octant_debug<const POS_X: bool, const POS_Y: bool, const POS_Z: bool>(
        &self,
        ray: &mut Ray,
    ) -> i32 {
        self.trace_octant::<false, true>(
            ray,
            &mut self.traversal_stack(),
            ray.reciprocal(),
            index(POS_X, POS_Y, POS_Z),
        )
    }

    pub fn is_occluded(&self, ray: &Ray) -> bool {
        let mut copy = *ray;
        self.trace::<true>(&mut copy, &mut self.traversal_stack()) != 0
    }
    /// Enter the packed closest-hit kernel with explicit octant signs.
    /// Supply `ray.reciprocal()[axis] >= 0.` for each of X, Y and Z, in
    /// that order. Negative zero has a negative reciprocal. As in TinyBVH,
    /// incorrect signs can skip hits. Use [Self::intersect] for automatic selection.
    #[inline]
    pub fn intersect_octant<const POS_X: bool, const POS_Y: bool, const POS_Z: bool>(
        &self,
        ray: &mut Ray,
    ) -> i32 {
        self.trace_octant::<false, false>(
            ray,
            &mut self.traversal_stack(),
            ray.reciprocal(),
            index(POS_X, POS_Y, POS_Z),
        )
    }

    /// Enter the packed shadow kernel with explicit octant signs.
    /// See [Self::intersect_octant] for the sign convention.
    #[inline]
    pub fn is_occluded_octant<const POS_X: bool, const POS_Y: bool, const POS_Z: bool>(
        &self,
        ray: &Ray,
    ) -> bool {
        self.trace_octant::<true, false>(
            &mut { *ray },
            &mut self.traversal_stack(),
            ray.reciprocal(),
            index(POS_X, POS_Y, POS_Z),
        ) != 0
    }

    #[inline]
    pub(in super::super) fn trace<const ANY: bool>(
        &self,
        ray: &mut Ray,
        stack: &mut super::TraversalStack,
    ) -> i32 {
        self.counted_trace::<ANY, false>(ray, stack)
    }
    #[inline]
    pub(super) fn counted_trace<const ANY: bool, const DEBUG: bool>(
        &self,
        ray: &mut Ray,
        stack: &mut super::TraversalStack,
    ) -> i32 {
        let inv = ray.reciprocal();
        self.trace_octant::<ANY, DEBUG>(
            ray,
            stack,
            inv,
            index(inv[0] >= 0., inv[1] >= 0., inv[2] >= 0.),
        )
    }
    #[inline]
    fn trace_octant<const ANY: bool, const DEBUG: bool>(
        &self,
        ray: &mut Ray,
        stack: &mut super::TraversalStack,
        inv: Vec3,
        octant: usize,
    ) -> i32 {
        // BVH8 has only a scalar double kernel. Keep unreachable SIMD
        // variants out of the hot loop even with runtime kernel selection.
        if M == 8 && S == 8 {
            return self.kernel::<ANY, DEBUG, false, false>(ray, &mut stack.entries, inv, octant);
        }
        match self.kernel {
            CpuKernel::Scalar => {
                self.kernel::<ANY, DEBUG, false, false>(ray, &mut stack.entries, inv, octant)
            }
            CpuKernel::Neon => self.fused4::<ANY, DEBUG, false>(ray, stack, inv, octant),
            CpuKernel::Avx2 if M == 4 => self.fused4::<ANY, DEBUG, true>(ray, stack, inv, octant),
            CpuKernel::Sse42 => {
                self.kernel::<ANY, DEBUG, true, false>(ray, &mut stack.entries, inv, octant)
            }
            CpuKernel::Avx2 => {
                self.kernel::<ANY, DEBUG, true, true>(ray, &mut stack.entries, inv, octant)
            }
        }
    }
    fn kernel<const ANY: bool, const DEBUG: bool, const X86: bool, const FUSED: bool>(
        &self,
        ray: &mut Ray,
        stack: &mut Vec<(u32, Float)>,
        inv: Vec3,
        octant: usize,
    ) -> i32 {
        // SSE4.2 flattens the two BVH4 loops onto this stack. A leaf
        // ends a pass only if a later pop survives distance pruning.
        let passes = DEBUG && X86 && M == 4;
        let mut steps = u32::from(passes);
        let mut after_leaf = false;
        let offset: Vec3 = std::array::from_fn(|k| ray.origin[k] * inv[k]);
        stack.clear();
        // Upstream visits the root before pruning deferred children,
        // even when the input distance limit is negative.
        stack.push((0, ray.hit.t));
        while let Some((addr, d)) = stack.pop() {
            if !ANY && d > ray.hit.t {
                continue;
            }
            if passes {
                steps = crate::octant_sort::resume_pass(steps, after_leaf);
                after_leaf = addr & LEAF != 0;
            }
            let data = &self.data[(addr & MASK) as usize..];
            if addr & LEAF != 0 {
                let data = &data[..LEAF_LINES];
                if leaf::test::<M, ANY, X86, X86, FUSED>(data, ray, self.opacity) && ANY {
                    return 1;
                }
                continue;
            }
            if !passes {
                steps = steps.wrapping_add(1);
            }
            // Gather a complete axis at once before applying the lane permutation.
            // Fixed-width contiguous reads let LLVM vectorize the slab products.
            let data = &data[..Self::NODE_LINES];
            let (x, a) = planes::<M, FUSED>(data, 0, octant, inv[0], offset[0]);
            let (y, b) = planes::<M, FUSED>(data, 1, octant, inv[1], offset[1]);
            let (z, c) = planes::<M, FUSED>(data, 2, octant, inv[2], offset[2]);
            let near: [Float; M] = std::array::from_fn(|i| {
                if X86 && M == 4 {
                    max(max(0., x[i]), max(y[i], z[i]))
                } else {
                    max(max(x[i], y[i]), max(z[i], 0.))
                }
            });
            let far: [Float; M] = std::array::from_fn(|i| {
                if X86 && M == 4 {
                    min(min(a[i], ray.hit.t), min(b[i], c[i]))
                } else {
                    min(min(a[i], b[i]), min(c[i], ray.hit.t))
                }
            });
            let word = |i: usize| u32::from_ne_bytes(read(data, Self::CHILD + i * 4));
            if M == 8 && ANY && (S == 4 || cfg!(target_arch = "x86_64")) {
                // AVX2 uses ordered <=. Scalar skips only strictly disjoint
                // intervals, retaining unordered lanes. Push low to high so
                // the highest lane is visited first in both kernels.
                let mut mask = u64::from_le_bytes(std::array::from_fn(|lane| {
                    let miss = near[lane] > far[lane];
                    u8::from(if X86 { near[lane] <= far[lane] } else { !miss })
                }));
                while mask != 0 {
                    let (lane, rest) = crate::octant_sort::next_shadow_lane(mask);
                    mask = rest;
                    stack.push((word(lane), near[lane]));
                }
                continue;
            }
            if X86 && M == 8 && !ANY {
                // One or two hits use exact distances. Larger sets use the
                // upstream bitonic sort keys, with the lower lane winning ties.
                let mut mask = 0u32;
                for lane in 0..8 {
                    mask |= u32::from(near[lane] <= far[lane]) << lane;
                }
                if mask.count_ones() > 2 {
                    let mut keys = [i32::MAX; 8];
                    let mut count = 0;
                    while mask != 0 {
                        let lane = mask.trailing_zeros();
                        mask &= mask - 1;
                        keys[count] = crate::partition::octant_key(
                            (near[lane as usize] as f32).to_bits(),
                            lane,
                        ) as i32;
                        count += 1;
                    }
                    keys[..count].sort_unstable();
                    for &key in keys[..count].iter().rev() {
                        let lane = (key & 7) as usize;
                        stack.push((word(lane), near[lane]));
                    }
                    continue;
                }
            }
            let base = stack.len();
            for rank in 0..M {
                let lane = if M == 4 && !ANY {
                    crate::octant_sort::permutation_lane(word(4 + rank), octant)
                } else if X86 && M == 4 && ANY {
                    3 - rank
                } else {
                    rank
                };
                let child = word(lane);
                if child & EMPTY != 0 {
                    continue;
                }
                let enter = near[lane];
                if enter > far[lane] || (X86 && (enter.is_nan() || far[lane].is_nan())) {
                    continue;
                }
                let mut j = stack.len();
                if M == 8 && !ANY {
                    while j > base && stack[j - 1].1 <= enter {
                        j -= 1;
                    }
                }
                if M == 8 && !ANY && j < stack.len() {
                    stack.insert(j, (child, enter));
                } else {
                    stack.push((child, enter));
                }
            }
        }
        if ANY || (X86 && !DEBUG) {
            0
        } else {
            steps as i32
        }
    }
}

// Inline the three axes. In double-precision BVH8 each plane occupies a
// whole cache line, so select the line before loading its eight values.
#[inline(always)]
fn planes<const M: usize, const FUSED: bool>(
    data: &[super::CacheLine],
    k: usize,
    octant: usize,
    inv: Float,
    offset: Float,
) -> ([Float; M], [Float; M]) {
    let plane = |side: usize| -> [Float; M] {
        std::array::from_fn(|i| {
            let pos = ((2 * k + side) * M + i) * S;
            let x = Float::from_ne_bytes(read(data, pos));
            if FUSED {
                x.mul_add(inv, -offset)
            } else {
                x * inv - offset
            }
        })
    };
    let side = usize::from(octant & (1 << k) == 0);
    if M * S == 64 {
        (plane(side), plane(side ^ 1))
    } else {
        let pair = (plane(0), plane(1));
        if side == 0 {
            pair
        } else {
            (pair.1, pair.0)
        }
    }
}
