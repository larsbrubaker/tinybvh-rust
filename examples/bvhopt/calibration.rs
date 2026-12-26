//! Binary FitBinaryCostModel, with separate passes for timing and counting.
use super::{work, Sample};
use tinybvh_rust::{BuildSettings, Bvh, GpuBvh, Ray, Triangle, FAR};
#[path = "fit.rs"]
pub mod fit;
#[path = "schedule.rs"]
mod schedule;
use fit::{Fit, Point};

pub fn split(tree: &Bvh<'_>, rays: &[Sample], fused: bool, min_rays: usize) -> Vec<Vec<Sample>> {
    let mut hits = Vec::with_capacity(rays.len());
    let distances: Vec<_> = rays
        .iter()
        .map(|&(o, d)| {
            // Replay from the reported origin, including unoffset bounce origins.
            let mut ray = Ray::new(o, d, FAR);
            tree.intersect_mesh_with_fma(&mut ray, fused);
            if ray.hit.t < FAR {
                hits.push(ray.hit.t)
            }
            ray.hit.t
        })
        .collect();
    if hits.is_empty() {
        return Vec::new();
    }
    hits.sort_unstable_by(f32::total_cmp);
    let edges = [hits[hits.len() / 3], hits[2 * hits.len() / 3]];
    let mut buckets = vec![Vec::new(); 4];
    for (&ray, t) in rays.iter().zip(distances) {
        let b = if t >= FAR {
            0
        } else {
            1 + edges.partition_point(|&edge| t >= edge)
        };
        buckets[b].push(ray);
    }
    buckets.retain(|b| b.len() >= min_rays);
    buckets
}

const NAMES: [&str; 8] = [
    "nosplit", "ovl.50", "ovl.20", "ovl.05", "ovl1e-2", "ovl1e-3", "pre.15", "pre.60",
];

fn settings(i: usize) -> BuildSettings {
    let mut s = BuildSettings {
        simd: None,
        binned_bvh: true,
        ..Default::default()
    };
    match i {
        1..=5 => {
            s.use_spatial_splits = true;
            s.min_spatial_overlap = [0.50, 0.20, 0.05, 1e-2, 1e-3][i - 1];
        }
        6 | 7 => s.presplit_factor = Some(if i == 6 { 0.15 } else { 0.60 }),
        _ => {}
    }
    s
}

pub struct Candidate<'a> {
    binary: Bvh<'a>,
    gpu: Option<GpuBvh>,
}
impl Candidate<'_> {
    pub fn trace(&self, rays: &[Sample]) -> f32 {
        let mut sink = 0.;
        for &(o, d) in rays {
            let mut ray = Ray::new(o, d, FAR);
            if let Some(gpu) = &self.gpu {
                gpu.intersect(&mut ray);
            } else {
                self.binary.intersect(&mut ray);
            }
            if ray.hit.t != FAR {
                sink += ray.hit.t
            }
        }
        sink
    }
}
pub fn measure(tree: &Candidate<'_>, rays: &[Sample]) -> f64 {
    let start = std::time::Instant::now();
    let sink = tree.trace(rays);
    let ns = start.elapsed().as_secs_f64() * 1e9 / rays.len() as f64;
    if sink >= 0. && ns < 1e30 {
        ns
    } else {
        1e30
    }
}

pub fn binary(
    mesh: &[Triangle],
    buckets: &[Vec<Sample>],
    gpu: bool,
    runs: u32,
    detail: bool,
    mut time: impl FnMut(&Candidate<'_>, &[Sample]) -> f64,
) -> Fit {
    let groups = buckets.len();
    if groups < 2 {
        return Fit::default().refused("the ray set does not split into usable buckets");
    }
    let mut trees = Vec::with_capacity(8);
    let mut points = Vec::with_capacity(8 * groups);
    for i in 0..8 {
        let mut tree = Bvh::build_configured(mesh, settings(i));
        let packed = if gpu {
            if tree.primitive_indices().len() > 0x1000000 {
                return Fit::default().refused("a calibration tree does not fit the layout");
            }
            if tree.nodes().iter().any(|n| n.tri_count > 127) {
                tree.split_leaves(127)
            }
            Some(GpuBvh::from_bvh(&tree))
        } else {
            None
        };
        let mb = (std::mem::size_of_val(tree.nodes())
            + std::mem::size_of_val(tree.primitive_indices())) as f64
            / (1024. * 1024.);
        for (bucket, rays) in buckets.iter().enumerate() {
            let [_, prims, nodes] = work::steps(&tree, mesh, rays, !gpu);
            points.push(Point {
                nodes,
                prims,
                ns: 0.,
                error: 0.,
                mb,
                leaves: prims,
                bucket,
            });
        }
        trees.push(Candidate {
            binary: tree,
            gpu: packed,
        });
    }
    // Alternate which estimate receives the lowest time for each pair.
    let mut best = vec![[1e30; 2]; points.len()];
    for pass in 0..2 * runs as usize {
        for k in 0..8 {
            let (i, side) = schedule::turn(k, pass);
            for (j, rays) in buckets.iter().enumerate() {
                let ns = time(&trees[i], rays);
                let slot = &mut best[i * groups + j][side];
                if ns > 0. && ns < *slot {
                    *slot = ns;
                }
            }
        }
    }
    if detail {
        println!("config,bucket,node/ray,prim/ray,ns/ray,error,MB")
    }
    for (i, (p, [a, b])) in points.iter_mut().zip(best).enumerate() {
        p.ns = 0.5 * (a + b);
        p.error = (a - b).abs();
        if detail {
            println!(
                "{},{},{:.2},{:.2},{:.1},{:.1},{:.1}",
                NAMES[i / groups],
                p.bucket,
                p.nodes,
                p.prims,
                p.ns,
                p.error,
                p.mb
            )
        }
    }
    fit::solve(&points, groups)
}
