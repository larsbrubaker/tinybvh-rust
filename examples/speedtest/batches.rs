// The pinned speed test uses the C runtime's default rand() sequence. Darwin
// uses Park-Miller; glibc uses an additive recurrence after seeding with it.
use super::{cross, normalize};
use tinybvh_rust::{double, Ray, Triangle, Vec3, FAR};

fn park_miller(seed: u32) -> u32 {
    (u64::from(seed) * 16807 % 2147483647) as u32
}
fn glibc() -> impl FnMut() -> u32 {
    let mut words = [1u32; 31];
    for i in 1..31 {
        words[i] = park_miller(words[i - 1]);
    }
    let mut i = 0;
    let mut sample = move || {
        let j = (i + 3) % 31;
        words[j] = words[j].wrapping_add(words[i]);
        i = (i + 1) % 31;
        words[j] >> 1
    };
    for _ in 0..310 {
        sample();
    }
    sample
}
fn random() -> impl FnMut() -> f32 {
    let mut state = 1u32;
    let mut linux = glibc();
    move || {
        let word = if cfg!(target_os = "linux") {
            linux()
        } else {
            state = park_miller(state);
            state
        };
        word as f32 / 2147483647.0
    }
}

fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn advance(p: Vec3, d: Vec3, t: f32) -> Vec3 {
    std::array::from_fn(|k| p[k] + d[k] * t)
}
fn bounce(mesh: &[Triangle], r: &Ray, mut direction: Vec3) -> Ray {
    let t = if r.hit.t < 100. {
        let [a, b, c] = mesh[r.hit.prim as usize];
        let mut normal = normalize(cross(
            std::array::from_fn(|k| b[k] - a[k]),
            std::array::from_fn(|k| c[k] - a[k]),
        ));
        if dot(normal, r.direction) > 0. {
            normal = normal.map(|x| -x);
        }
        if dot(normal, direction) < 0. {
            direction = direction.map(|x| -x);
        }
        r.hit.t
    } else {
        20.
    };
    let point = advance(r.origin, r.direction, t);
    Ray::new(advance(point, direction, 0.001), direction, FAR)
}
fn shadow(r: &Ray, t: f32, epsilon: f32) -> Ray {
    let point = advance(r.origin, r.direction, t.min(1000.));
    let delta = point.map(|x| 0. - x);
    let direction = normalize(delta);
    Ray::new(
        advance(point, direction, epsilon),
        direction,
        dot(delta, delta).sqrt() - epsilon,
    )
}

pub struct Batches<R> {
    pub primary: Vec<R>,
    pub diffuse: [Vec<R>; 3],
    pub shadow: [Vec<R>; 3],
}
impl Batches<Ray> {
    /// The C++ camera loop fills three identical primary batches. Diffuse rays
    /// consume a continuous random stream across all three batches.
    pub fn from_hits(mesh: &[Triangle], hits: Vec<Ray>, reverse_arguments: bool) -> Self {
        let mut sample = random();
        let diffuse = std::array::from_fn(|_| {
            hits.iter()
                .map(|r| {
                    let mut d: Vec3 = std::array::from_fn(|_| sample() - 0.5);
                    if reverse_arguments {
                        d.reverse();
                    }
                    bounce(mesh, r, normalize(d))
                })
                .collect()
        });
        let mut lo = [FAR; 3];
        let mut hi = [-FAR; 3];
        for p in mesh.as_flattened() {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let epsilon = (0..3).map(|k| hi[k] - lo[k]).fold(0f32, f32::max) * 5e-7;
        // TestRays(...,1) warms view 0, resets it and traces view 2. Only
        // the third shadow batch starts at the primary intersection.
        let shadow = std::array::from_fn(|view| {
            hits.iter()
                .map(|r| shadow(r, if view == 2 { r.hit.t } else { FAR }, epsilon))
                .collect()
        });
        let primary = hits
            .into_iter()
            .map(|r| Ray::new(r.origin, r.direction, FAR))
            .collect();
        Self {
            primary,
            diffuse,
            shadow,
        }
    }
    pub fn widen(&self) -> Batches<double::Ray> {
        let convert = |r: &Ray, t: f64| {
            double::Ray::new(r.origin.map(f64::from), r.direction.map(f64::from), t)
        };
        Batches {
            primary: self
                .primary
                .iter()
                .map(|r| convert(r, double::FAR))
                .collect(),
            diffuse: self
                .diffuse
                .each_ref()
                .map(|batch| batch.iter().map(|r| convert(r, double::FAR)).collect()),
            shadow: self
                .shadow
                .each_ref()
                .map(|batch| batch.iter().map(|r| convert(r, r.hit.t.into())).collect()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn host_sequences() {
        let mut random = glibc();
        assert_eq!(
            std::array::from_fn::<_, 5, _>(|_| random()),
            [1804289383, 846930886, 1681692777, 1714636915, 1957747793]
        );
        assert_eq!(park_miller(park_miller(1)), 282475249);
    }
    #[test]
    fn missed_primary_uses_twenty_units() {
        let miss = Ray::new([1., 2., 3.], [0., 0., -1.], FAR);
        let r = bounce(&[], &miss, [0., 1., 0.]);
        assert_eq!(r.origin, [1., 2.001, -17.]);
        assert_eq!(r.direction, [0., 1., 0.]);
    }
}
