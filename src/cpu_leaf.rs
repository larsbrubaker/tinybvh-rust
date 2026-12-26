// The CPU leaf stores nine consecutive arrays of four coordinates, then IDs.
// Keep each intermediate in lane order through the final distance reduction.
use super::{min, read, CacheLine, Float, Hit, Index, Opacity, Ray, FAR, S};

type Quad = [Float; 4];

#[inline(always)]
fn cross<const X86: bool, const FUSED: bool>(a: Quad, b: Quad, c: Quad, d: Quad) -> Quad {
    std::array::from_fn(|i| {
        if !FUSED {
            a[i] * b[i] - c[i] * d[i]
        } else if X86 {
            a[i].mul_add(b[i], -(c[i] * d[i]))
        } else {
            (-c[i]).mul_add(d[i], a[i] * b[i])
        }
    })
}

#[inline(always)]
fn dot<const FUSED: bool>(a: [Quad; 3], b: [Quad; 3]) -> Quad {
    std::array::from_fn(|i| {
        if FUSED {
            a[2][i].mul_add(b[2][i], a[0][i].mul_add(b[0][i], a[1][i] * b[1][i]))
        } else {
            a[0][i] * b[0][i] + a[1][i] * b[1][i] + a[2][i] * b[2][i]
        }
    })
}

#[inline(always)]
pub(super) fn test<
    const M: usize,
    const ANY: bool,
    const SIMD: bool,
    const X86: bool,
    const FUSED: bool,
>(
    data: &[CacheLine],
    ray: &mut Ray,
    opacity: Option<Opacity<'_>>,
) -> bool {
    let load = |row: usize| -> Quad {
        std::array::from_fn(|lane| Float::from_ne_bytes(read(data, (row * 4 + lane) * S)))
    };
    let [dx, dy, dz] = ray.direction.map(|x| [x; 4]);
    let (ex, ey, ez) = (load(3), load(4), load(5));
    let (fx, fy, fz) = (load(6), load(7), load(8));
    let h = [
        cross::<X86, FUSED>(dy, fz, dz, fy),
        cross::<X86, FUSED>(dz, fx, dx, fz),
        cross::<X86, FUSED>(dx, fy, dy, fx),
    ];
    let det = dot::<FUSED>([ex, ey, ez], h);
    let [sx, sy, sz] = std::array::from_fn(|i| load(i).map(|x| ray.origin[i] - x));
    let q = [
        cross::<X86, FUSED>(sy, ez, sz, ey),
        cross::<X86, FUSED>(sz, ex, sx, ez),
        cross::<X86, FUSED>(sx, ey, sy, ex),
    ];
    let mut u = dot::<FUSED>([sx, sy, sz], h);
    let mut v = dot::<FUSED>([dx, dy, dz], q);
    let mut t = dot::<FUSED>([fx, fy, fz], q);
    let limit = ray.hit.t;
    let sentinel = if S == 4 { 1e34 as Float } else { FAR };
    let any = |m: [bool; 4]| m[0] | m[1] | m[2] | m[3];
    let mut valid = [false; 4];
    let mut divisor = det;
    if X86 && M == 8 {
        // The eight-way AVX2 kernel tests numerators against the original
        // t8 before division. A valid shadow need never form a reciprocal.
        for i in 0..4 {
            if det[i].is_sign_negative() {
                u[i] = -u[i];
                v[i] = -v[i];
                t[i] = -t[i];
            }
            divisor[i] = det[i].abs();
            valid[i] = (u[i] >= 0.)
                & (v[i] >= 0.)
                & (u[i] + v[i] <= divisor[i])
                & (t[i] > 0.)
                & (t[i] < limit * divisor[i]);
        }
        if !any(valid) || (ANY && opacity.is_none()) {
            return any(valid);
        }
    }
    for i in 0..4 {
        let f = 1. / divisor[i];
        u[i] *= f;
        v[i] *= f;
        t[i] *= f;
        if !(X86 && M == 8) {
            valid[i] =
                (u[i] >= 0.) & (v[i] >= 0.) & (u[i] + v[i] <= 1.) & (t[i] > 0.) & (t[i] < limit);
        }
    }
    let prim = |i: usize| Index::from_ne_bytes(read(data, (36 + i) * S));
    let hit = |i: usize| Hit {
        t: t[i],
        u: u[i],
        v: v[i],
        prim: prim(i),
        inst: ray.inst_idx,
    };
    if let Some(map) = opacity {
        // AVX2 BVH8 tests numerators before division. Both query modes
        // need x86 conversion semantics if the reciprocal overflows.
        if SIMD {
            if !any(valid) {
                return false;
            }
            let indices = if X86 && M == 8 {
                super::super::triangle::opmap_indices::<true>(u, v, map.resolution())
            } else {
                super::super::triangle::opmap_indices::<false>(u, v, map.resolution())
            };
            // Every active BVH4 distance is strictly below the limit. If
            // the limit exceeds the sentinel, an inactive lane can win
            // the closest-hit reduction, so keep the full scan below.
            if M == 4 && (ANY || limit <= sentinel) {
                let mut mask = u64::from(crate::octant_sort::shadow_mask(valid));
                let mut best = limit;
                let mut winner = 0;
                while mask != 0 {
                    let (lane, rest) = crate::octant_sort::next_shadow_lane(mask);
                    let opaque = map.opaque_at(prim(lane), indices[lane]);
                    if ANY && opaque {
                        return true;
                    }
                    // Lanes arrive in ascending order. The last tie wins.
                    if opaque && t[lane] <= best {
                        winner = lane;
                        best = t[lane];
                    }
                    mask = rest;
                }
                if ANY || best == limit {
                    return false;
                }
                ray.hit = hit(winner);
                return true;
            }
            for (i, flag) in valid.iter_mut().enumerate() {
                if *flag {
                    *flag = map.opaque_at(prim(i), indices[i]);
                }
            }
        } else {
            for (i, flag) in valid.iter_mut().enumerate() {
                if *flag {
                    *flag = map.opaque(hit(i));
                }
            }
        }
    }
    if ANY || !any(valid) {
        return any(valid);
    }
    // SIMD uses a finite inactive lane sentinel and the highest lane on
    // equal distances. The scalar loop accepts only strict improvements.
    if SIMD {
        let dist: Quad = std::array::from_fn(|i| if valid[i] { t[i] } else { sentinel });
        let (best, lane) = if FUSED && !X86 && M == 4 {
            // NEON tests t after division, so every distance is ordered
            // (positive hit or finite sentinel). Prefer the later lane
            // on ties to reproduce the highest bit of the equality mask.
            let mut lane = 0;
            for i in 1..4 {
                if dist[i] <= dist[lane] {
                    lane = i;
                }
            }
            (dist[lane], lane)
        } else {
            let best = min(min(dist[0], dist[1]), min(dist[2], dist[3]));
            let lane = crate::partition::highest_lane(dist.map(|t| t == best));
            (best, lane)
        };
        ray.hit = hit(lane);
        ray.hit.t = best;
    } else {
        for i in 0..4 {
            if valid[i] && t[i] < ray.hit.t {
                ray.hit = hit(i);
            }
        }
    }
    true
}

use super::{write, Triangle, Vec3, LEAF_LINES};
use crate::block_offsets::tri4_offset;

/// Four independent triangles in the packed CPU layout. Each coordinate
/// row holds four lanes. Unwritten lanes are degenerate triangles.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tri4Leaf([CacheLine; LEAF_LINES]);

impl Default for Tri4Leaf {
    fn default() -> Self {
        Self([CacheLine([0; 64]); LEAF_LINES])
    }
}

// Emit one coordinate across all four lanes, so the compiler can
// vectorize the edge subtractions and write contiguous rows. The single
// slot setter below must preserve its three neighboring lanes.
#[inline(always)]
pub(super) fn store_quad(lines: &mut [CacheLine], triangles: [Triangle; 4], ids: [Index; 4]) {
    for k in 0..3 {
        for (lane, &[a, b, c]) in triangles.iter().enumerate() {
            write(lines, tri4_offset(k, lane, S), a[k].to_ne_bytes());
            write(
                lines,
                tri4_offset(k + 3, lane, S),
                (b[k] - a[k]).to_ne_bytes(),
            );
            write(
                lines,
                tri4_offset(k + 6, lane, S),
                (c[k] - a[k]).to_ne_bytes(),
            );
        }
    }
    for (lane, id) in ids.into_iter().enumerate() {
        write(lines, tri4_offset(9, lane, S), id.to_ne_bytes());
    }
}

impl Tri4Leaf {
    /// Set one lane using the first vertex and two edge vectors.
    pub fn set_data(&mut self, v0: Vec3, e1: Vec3, e2: Vec3, id: Index, slot: usize) {
        assert!(slot < 4);
        for (k, x) in [v0, e1, e2].into_iter().flatten().enumerate() {
            write(&mut self.0, tri4_offset(k, slot, S), x.to_ne_bytes());
        }
        write(&mut self.0, tri4_offset(9, slot, S), id.to_ne_bytes());
    }

    /// Three cache lines at single precision or five at double precision.
    pub fn lines(&self) -> &[CacheLine] {
        &self.0
    }

    /// Test one lane with an explicit exclusive upper bound, independent
    /// of ray.hit.t. An optional opacity map is indexed by primitive ID.
    pub fn intersect(
        &self,
        slot: usize,
        ray: &Ray,
        t_max: Float,
        opacity: Option<(&[u32], u32)>,
    ) -> Option<Hit> {
        assert!(slot < 4);
        let vector = |row: usize| {
            std::array::from_fn(|k| {
                Float::from_ne_bytes(read(&self.0, tri4_offset(row + k, slot, S)))
            })
        };
        let (a, e1, e2) = (vector(0), vector(3), vector(6));
        let prim = Index::from_ne_bytes(read(&self.0, tri4_offset(9, slot, S)));
        let mut query = *ray;
        query.hit.t = t_max;
        // The binary primitive accepts t == 0. Packed CPU leaves exclude it.
        let hit = query.triangle_edges(a, e1, e2, prim).filter(|h| h.t > 0.)?;
        if let Some((data, n)) = opacity {
            if n != 0 {
                let count = usize::try_from(prim).ok()?.checked_add(1)?;
                if !Opacity::new(data, n, count)?.opaque(hit) {
                    return None;
                }
            }
        }
        Some(hit)
    }
}
