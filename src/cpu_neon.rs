// BVH4_CPU::IntersectOctant and IsOccludedOctant on ARM. Keep the
// selected child in a register and stack only its deferred siblings.
// The compiler can vectorize the four independent slab comparisons.
use super::{leaf, read, CpuBvh, Float, Ray, Vec3, EMPTY, LEAF, LEAF_LINES, MASK, S};

impl<const M: usize> CpuBvh<'_, M> {
    pub(super) fn neon<const ANY: bool, const OCT: usize>(
        &self,
        ray: &mut Ray,
        stack: &mut Vec<(u32, Float)>,
        inv: Vec3,
    ) -> i32 {
        debug_assert_eq!(M, 4);
        let offset: Vec3 = std::array::from_fn(|k| ray.origin[k] * inv[k]);
        stack.clear();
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
                let near: [Float; 4] = std::array::from_fn(|i| x[i].max(y[i]).max(z[i].max(0.)));
                let far: [Float; 4] =
                    std::array::from_fn(|i| a[i].min(b[i]).min(c[i].min(ray.hit.t)));
                let word = |i: usize| u32::from_ne_bytes(read(data, Self::CHILD + 4 * i));
                let hit: [bool; 4] = std::array::from_fn(|i| near[i] <= far[i]);
                // With fixed shadow order the compiler knows the lane at each
                // use. Closest-hit selects lanes dynamically, so keep the four
                // predicates in one word instead of indexing a boolean array.
                let mask =
                    u32::from_le_bytes(hit.map(|x| crate::octant_sort::slab_byte(x, S == 8)));
                let active = |lane: usize| {
                    if ANY {
                        hit[lane] & (word(lane) & EMPTY == 0)
                    } else {
                        crate::octant_sort::active(mask, lane, word(lane))
                    }
                };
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
                        stack.push((word(lane), if ANY { 0. } else { near[lane] }));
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
                    opacity_test::<ANY>(data, ray, map)
                } else {
                    leaf::test::<4, ANY, true, false, true>(data, ray, None)
                };
                if hit && ANY {
                    return 1;
                }
            }
            while let Some((child, d)) = stack.pop() {
                if ANY || d <= ray.hit.t {
                    addr = child;
                    continue 'walk;
                }
            }
            return 0;
        }
    }
}

// Keep the opacity path shared across the eight specialized octants.
#[inline(never)]
fn opacity_test<const ANY: bool>(
    data: &[super::CacheLine],
    ray: &mut Ray,
    opacity: super::Opacity<'_>,
) -> bool {
    leaf::test::<4, ANY, true, false, true>(data, ray, Some(opacity))
}
