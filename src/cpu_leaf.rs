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
    let hit = |i: usize| Hit {
        t: t[i],
        u: u[i],
        v: v[i],
        prim: Index::from_ne_bytes(read(data, (36 + i) * S)),
        inst: 0,
    };
    if let Some(map) = opacity {
        for (i, flag) in valid.iter_mut().enumerate() {
            if *flag {
                *flag = map.opaque(hit(i));
            }
        }
    }
    if ANY || !any(valid) {
        return any(valid);
    }
    // SIMD uses a finite inactive lane sentinel and the highest lane on
    // equal distances. The scalar loop accepts only strict improvements.
    if SIMD {
        let sentinel = if S == 4 { 1e34 as Float } else { FAR };
        let dist: Quad = std::array::from_fn(|i| if valid[i] { t[i] } else { sentinel });
        let best = min(min(dist[0], dist[1]), min(dist[2], dist[3]));
        let lane = crate::partition::highest_lane(dist.map(|t| t == best));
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
