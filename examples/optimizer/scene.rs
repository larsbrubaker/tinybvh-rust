// tiny_bvh_optimizer.cpp, AddMesh (identity transform) and RepresentativeRays.
use std::{array::from_fn, io};
use tinybvh_rust::{BuildSettings, Bvh, CpuBvh, CpuKernel, Ray, SahCosts, Triangle, Vec3, FAR};

pub fn read(path: &str) -> io::Result<Vec<Triangle>> {
    parse(&std::fs::read(path)?)
}
pub fn parse(bytes: &[u8]) -> io::Result<Vec<Triangle>> {
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "expected count and three float4 records per triangle",
        )
    };
    let (header, data) = bytes.split_first_chunk::<4>().ok_or_else(invalid)?;
    let (records, extra) = data.as_chunks::<48>();
    if records.is_empty()
        || !extra.is_empty()
        || u32::from_le_bytes(*header) as usize != records.len()
    {
        return Err(invalid());
    }
    Ok(records
        .iter()
        .map(|record| {
            from_fn(|i| {
                from_fn(|j| {
                    let offset = i * 16 + j * 4;
                    f32::from_le_bytes(record[offset..offset + 4].try_into().unwrap()) + 0.
                })
            })
        })
        .collect())
}

fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn normalize(v: Vec3) -> Vec3 {
    let mut r = Ray::new([0.; 3], v, FAR);
    r.normalize();
    r.direction
}
fn sub(a: Vec3, b: Vec3) -> Vec3 {
    from_fn(|i| a[i] - b[i])
}
fn normal([a, b, c]: Triangle) -> Vec3 {
    let [x, y, z] = sub(b, a);
    let [u, v, w] = sub(c, a);
    normalize([y * w - z * v, z * u - x * w, x * v - y * u])
}
pub fn random(seed: &mut u32, reverse: bool) -> Vec3 {
    loop {
        let mut v: Vec3 = from_fn(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 17;
            *seed ^= *seed << 5;
            *seed as f32 * (1. / 4294967296.) - 0.5
        });
        // C++ permits right-to-left evaluation of the three constructor arguments.
        if reverse {
            v.reverse();
        }
        if dot(v, v) <= 0.25 {
            return normalize(v);
        }
    }
}
pub fn settings(base: BuildSettings) -> BuildSettings {
    BuildSettings {
        use_spatial_splits: true,
        costs: SahCosts {
            traversal: 1.2,
            intersection: 1.,
        },
        ..base
    }
}
pub fn representative(
    mesh: &[Triangle],
    cfg: BuildSettings,
    kernel: CpuKernel,
    interior: bool,
    count: usize,
    reverse: bool,
) -> Result<Vec<Ray>, &'static str> {
    if count == 0 || !count.is_multiple_of(4) {
        return Err("ray count must be a positive multiple of four");
    }
    let mut tree = CpuBvh::<4>::build_configured(mesh, cfg);
    tree.set_kernel(kernel);
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in mesh.iter().flatten() {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    let extent = sub(hi, lo);
    let size = extent[0].max(extent[1]).max(extent[2]);
    let short = size * 0.03;
    let long = size * 10.;
    let epsilon = size * 0.00001;
    let too_short = 50. * epsilon;
    let mut seed = 0x123456;
    let sources: [Vec3; 512] = from_fn(|j| {
        if interior {
            from_fn(|i| lo[i] + (((j >> (3 * i)) & 7) as f32 + 1.) * (1. / 9.) * extent[i])
        } else {
            let v = random(&mut seed, reverse);
            from_fn(|i| v[i] * extent[i] * 2.)
        }
    });
    let q = count / 4;
    let mut next = [0, q, 2 * q, 3 * q];
    let end = [if interior { q } else { 2 * q }, 2 * q, 3 * q, count];
    if !interior {
        next[1] = end[1];
    }
    let mut rays = vec![Ray::new([0.; 3], [0.; 3], FAR); count];
    let mut stalled = 0;
    let mut spawn = 0usize;
    while next != end {
        // Unlike the original unbounded loop, diagnose impossible groups (e.g. a flat mesh).
        if stalled == 1_000_000 {
            return Err("no new representative ray in one million paths");
        }
        stalled += 1;
        let mut p = sources[spawn];
        spawn = (spawn + 1) & 511;
        let mut d = if interior {
            random(&mut seed, reverse)
        } else {
            normalize(sub(sources[(spawn * 13) & 511].map(|x| x * 0.1), p))
        };
        for j in 0..8 {
            let ray = Ray::new(from_fn(|i| p[i] + d[i] * epsilon), d, FAR);
            let mut hit = ray;
            tree.intersect(&mut hit);
            let t = hit.hit.t;
            let group = if j == 0 {
                (t < long).then_some(0)
            } else if interior && t < short && t > too_short {
                Some(1)
            } else if next[2] < end[2]
                && if interior {
                    t < long && t > short
                } else {
                    t > too_short
                }
            {
                // RRS_OBJECT fills this group even with misses before filling the sky group.
                Some(2)
            } else {
                (t == FAR).then_some(3)
            };
            if let Some(g) = group.filter(|&g| next[g] < end[g]) {
                rays[next[g]] = ray;
                next[g] += 1;
                stalled = 0;
            }
            if t == FAR {
                break;
            }
            let mut n = normal(mesh[hit.hit.prim as usize]);
            if dot(n, d) > 0. {
                n = n.map(|x| -x);
            }
            d = random(&mut seed, reverse);
            if dot(d, n) < 0. {
                d = d.map(|x| -x);
            }
            // Upstream advances along the new direction, not the incoming ray.
            p = from_fn(|i| p[i] + t * d[i]);
        }
    }
    Ok(rays)
}

// Twice the bin count encodes alternating odd levels. Zero selects the baseline.
pub fn build(mesh: &[Triangle], mut cfg: BuildSettings, bins: u32) -> Bvh<'_> {
    if bins != 0 {
        cfg.binned_bvh = true;
        cfg.spatial_skip_smallest_axis = false;
        cfg.min_spatial_overlap = 1e-3;
        cfg.hq_bins = bins / 2;
        cfg.hq_odd_even = !bins.is_multiple_of(2);
    }
    Bvh::build_configured(mesh, cfg)
}
pub fn trace(tree: &Bvh<'_>, rays: &[Ray], fused: bool) -> (f32, Vec<Ray>, Vec<i32>) {
    let mut hits = rays.to_vec();
    let costs = tree.intersect_mesh_batch_with_fma(&mut hits, 8, fused);
    let sum = costs.iter().fold(0u32, |s, &v| s.wrapping_add(v as u32));
    (sum as f32 / rays.len() as f32, hits, costs)
}

// Stage two calls Verbose::Optimize(1, false, true). The current header
// interprets its last two arguments as mu=0 (clamped to 1) and epsilon=1.
pub fn proposal<'a>(tree: &Bvh<'a>) -> Bvh<'a> {
    // The example sets C_TRAV to 1.2 for both binary and verbose receivers.
    let mut verbose = tinybvh_rust::VerboseBvh::from_bvh_with_costs(tree, tree.costs());
    verbose.optimize(1, 0, 1.);
    verbose.to_bvh()
}
