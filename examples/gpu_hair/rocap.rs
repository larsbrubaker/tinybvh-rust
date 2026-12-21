// Roving capsule intersection and shading from kernels/rocap.cl.
// Preserve the fused vector builtins but keep scalar operations separate.
use std::array::from_fn;
use tinybvh_rust::Vec3 as V;

type P = [f32; 4];
type Curve = [P; 4];

fn xyz(p: P) -> V {
    [p[0], p[1], p[2]]
}
fn dot(a: V, b: V) -> f32 {
    a[2].mul_add(b[2], a[1].mul_add(b[1], a[0] * b[0]))
}
fn cross(a: V, b: V) -> V {
    from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        a[j].mul_add(b[k], -(a[k] * b[j]))
    })
}
fn rsqrt(x: f32) -> f32 {
    f64::from(x).sqrt().recip() as f32
}
pub fn unit(v: V) -> V {
    let inv = rsqrt(dot(v, v));
    v.map(|x| x * inv)
}

fn position([a, b, c, d]: P, u: f32) -> f32 {
    let uu = u * u;
    let u3 = (1. / 6.) * uu * u;
    a + (u3 + 0.5 * (u - uu)) * b + (uu - 4. * u3) * c + u3 * d
}
fn point(curve: &Curve, u: f32) -> P {
    from_fn(|k| position(curve.map(|p| p[k]), u))
}
fn velocity([_, a, b, c]: &Curve, u: f32) -> P {
    let v = 1. - u;
    from_fn(|k| 0.5 * v * v * a[k] + 2. * v * u * b[k] + 0.5 * u * u * c[k])
}
fn step([a, b, c, d]: &Curve) -> f32 {
    let l1 = |v: V| v[0].abs() + v[1].abs() + v[2].abs();
    let vel = l1(xyz(*b));
    if vel <= 1e-20 {
        return 0.25;
    }
    let acc = l1(from_fn(|i| 2. * c[i] - b[i]));
    let jerk = l1(from_fn(|i| b[i] + d[i] - 4. * c[i])) * (1. / 3.);
    let rad = (2. * c[3] - b[3]).abs();
    let avg = a[3] + b[3] * 0.125 + c[3] * (1. / 6.) + d[3] * (1. / 24.);
    let mut du = vel / (acc + jerk);
    du *= (0.5 / rad).min(1.);
    du = 0.02 * (1. + du);
    du *= vel.recip().clamp(0.05, 3.);
    du.min(20. * avg / vel).clamp(0.1 * 0.02, 0.25)
}

fn capsule(a: P, b: P, limit: f32) -> Option<(f32, f32)> {
    let [x, y, z, r] = a;
    let [dx, dy, dz, dr]: P = from_fn(|i| b[i] - a[i]);
    let ae = dr * dr - dy.mul_add(dy, dx * dx);
    let e = dz * dz - ae;
    let f = dy.mul_add(y, dx * x) - r * dr;
    let g = y.mul_add(y, x * x) - r * r;
    let disc = (f * f + g * ae) / e;
    if disc < 0. {
        return None;
    }
    let s = dz * disc.sqrt();
    let flip = |u: f32| if u * dr < -r { 1. - u } else { u };
    let a = flip((f + s) / ae);
    let b = flip((f - s) / ae);
    let u = if (dz >= 0.) != (b > a) { b } else { a }.clamp(0., 1.);
    let det = u * (u * ae - 2. * f) - g;
    if det < 0. {
        return None;
    }
    let t = dz * u - det.sqrt() + z;
    (t > 0. && t <= limit).then_some((t, u))
}

// Conservative first root on [start,1]. The inflection point splits
// the convex Newton step from the secant bound.
fn root([a, b, c, d]: P, start: f32) -> f32 {
    let value = |u: f32| a + u * (b + u * (c + d * u));
    let slope = |u: f32| b + u * (2. * c + 3. * u * d);
    let f0 = value(start);
    let f1 = slope(start);
    let convex = 2. * c + 6. * start * d > 0.;
    let mut inf = (-1. / 3.) * c / d;
    let consistent = inf < start || inf > 1.;
    if convex && f1 < 0. {
        let next = start - f0 / f1;
        if consistent || next < inf {
            return next;
        }
    } else if consistent {
        if convex {
            return 1.;
        }
        inf = 1.;
    }
    let fi = value(inf);
    let (left, right, fl, fr) = if fi < 0. {
        (start, inf, f0, fi)
    } else if consistent {
        return 1.;
    } else if !convex {
        let slope = b + c * inf;
        return if slope > 0. { 1. } else { inf - fi / slope };
    } else {
        let fr = value(1.);
        if fr > 0. {
            return 1.;
        }
        (inf, 1., fi, fr)
    };
    let right = right - fr / slope(right);
    let fr = value(right);
    (fr * left - fl * right) / (fr - fl)
}

fn tighten(p: &Curve, [x, y, _, r]: P, start: f32) -> f32 {
    let nn = x * x + y * y;
    if nn <= r * r {
        return start;
    }
    let inv = rsqrt(nn);
    let n = [x * inv, y * inv, 0.];
    let [a, b, c, d] = p.map(|q| dot(xyz(q), n) - q[3]);
    root(
        [a, b * 0.5, c - b * 0.5, (b - 4. * c + d) * (1. / 6.)],
        start,
    )
}
fn minimum([_, a, z, w]: P) -> f32 {
    let b = 2. * z - a;
    let c = 2. * z + b - w;
    let mut det = b * b + a * c;
    if det <= 0. {
        return -1.;
    }
    det = det.sqrt();
    if a < 0. {
        det = -det;
    }
    if a == 0. {
        det = -b;
    } else if c == 0. {
        det = b;
    }
    let first = if b * det <= 0. {
        (b - det) / c
    } else {
        -a / (b + det)
    };
    if det > 0. {
        first
    } else {
        -a / (first * c)
    }
}
fn orthogonal([x, y, z]: V) -> V {
    let sign = if z >= 0. { 1. } else { -1. };
    let a = (sign + z).recip();
    [a * x * x - sign, a * x * y, x]
}

pub struct Segment {
    curve: Curve,
    base: V,
    inv_length: f32,
    h: f32,
}
impl Segment {
    #[cfg(target_arch = "wasm32")]
    pub fn words(self) -> [f32; 24] {
        let mut out = [0.; 24];
        out[..16].copy_from_slice(self.curve.as_flattened());
        out[16..19].copy_from_slice(&self.base);
        out[19] = self.inv_length;
        out[20] = self.h;
        out
    }
    pub fn new(curve: Curve) -> Self {
        let base = xyz(velocity(&curve, 0.5));
        Self {
            curve,
            base,
            inv_length: dot(base, base).sqrt().max(1e-30).recip(),
            h: step(&curve),
        }
    }

    fn project(&self, o: V, d: V) -> Option<Curve> {
        let mut c = self.curve;
        for i in 0..3 {
            c[0][i] -= o[i];
        }
        let mut n = cross(d, self.base).map(|x| x * self.inv_length);
        let length = dot(n, n).sqrt();
        if length < 0.001 {
            n = orthogonal(d);
        } else {
            n = n.map(|x| x * length.recip());
        }
        if dot(xyz(point(&c, 0.5)), n) < 0. {
            n = n.map(|x| -x);
        }
        let x = c.map(|p| dot(n, xyz(p)));
        let offset = from_fn(|i| x[i] - c[i][3]);
        if position(offset, 0.) >= 0. && position(offset, 1.) >= 0. {
            let t = minimum(offset);
            // rocap.cl tests both inequalities. Negating contains() rejects NaN.
            #[allow(clippy::manual_range_contains)]
            if t < 0. || t > 1. || position(offset, t) >= 0. {
                return None;
            }
        }
        let y = cross(d, n);
        Some(from_fn(|i| {
            [x[i], dot(y, xyz(c[i])), dot(d, xyz(c[i])), c[i][3]]
        }))
    }

    pub fn trace(&self, o: V, d: V, mut limit: f32) -> Option<(f32, f32)> {
        let c = self.project(o, d)?;
        let mut best = None;
        let mut end = 0.;
        let mut q = point(&c, end);
        for _ in 0..512 {
            let mut start = end;
            let mut p = q;
            let next = tighten(&c, p, start);
            if next > start {
                if next >= 1. {
                    break;
                }
                start = next.min(1. - self.h);
                p = point(&c, start);
            }
            end = (start + self.h).min(1.);
            q = point(&c, end);
            if let Some((t, u)) = capsule(p, q, limit) {
                limit = t;
                best = Some((t, start * (1. - u) + end * u));
            }
            if end >= 1. {
                break;
            }
        }
        best
    }

    fn tune(&self, pos: V, start: f32) -> f32 {
        let (mut u, mut f, mut h) = (start, 0., 0.);
        for _ in 0..4 {
            let next = u + h;
            let p = point(&self.curve, next);
            let v = velocity(&self.curve, next);
            let error = dot(from_fn(|k| pos[k] - p[k]), xyz(v)) + p[3] * v[3];
            if h == 0. {
                h = 0.1 * self.h;
                if error < 0. {
                    h = -h;
                }
            } else if (error > 0.) != (f > 0.) {
                return ((f * next - error * u) / (f - error)).clamp(0., 1.);
            } else if error.abs() > f.abs() {
                return start;
            }
            u = next;
            f = error;
        }
        u
    }
    pub fn normal(&self, pos: V, u: f32) -> V {
        let u = if u == 0. || u == 1. {
            u
        } else {
            self.tune(pos, u)
        };
        let p = point(&self.curve, u);
        unit(from_fn(|k| pos[k] - p[k]))
    }
}
