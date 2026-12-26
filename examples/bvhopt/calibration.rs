//! FitBinaryCostModel and FitWideCostModel. Count first, then time in rotating order.
use super::{work, Sample};
use tinybvh_rust::{
    BuildSettings, Bvh, BvhSlot, CpuBvh, CpuKernel, CwBvh, CwFormat, DynamicMbvh, Gpu4Bvh, GpuBvh,
    Mbvh, Ray, Triangle, FAR,
};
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Binary,
    BinaryGpu,
    Cpu4,
    Cpu8,
    Gpu4,
    Compressed,
    Amd4,
    Amd8,
}

pub const TARGETS: [(&str, Target); 8] = [
    ("bvh", Target::Binary),
    ("bvhgpu", Target::BinaryGpu),
    ("bvh4cpu", Target::Cpu4),
    ("bvh8cpu", Target::Cpu8),
    ("bvh4gpu", Target::Gpu4),
    ("bvh8cwbvh", Target::Compressed),
    ("bvh4amdhw", Target::Amd4),
    ("cwbvh8amdhw", Target::Amd8),
];
const UNTIMED: &str = "this layout has no CPU traversal to time";

pub enum Candidate<'a> {
    Binary(Box<Bvh<'a>>),
    Gpu(Box<GpuBvh>),
    Cpu4(Box<CpuBvh<'a, 4>>),
    Cpu8(Box<CpuBvh<'a, 8>>),
    Gpu4(Box<Gpu4Bvh>),
    Compressed(Box<CwBvh>),
}

fn trace(rays: &[Sample], mut intersect: impl FnMut(&mut Ray) -> i32) -> f32 {
    let mut sink = 0.;
    for &(o, d) in rays {
        let mut ray = Ray::new(o, d, FAR);
        intersect(&mut ray);
        if ray.hit.t != FAR {
            sink += ray.hit.t;
        }
    }
    sink
}
impl Candidate<'_> {
    pub fn trace(&self, rays: &[Sample]) -> f32 {
        match self {
            Self::Binary(t) => trace(rays, |r| t.intersect(r)),
            Self::Gpu(t) => trace(rays, |r| t.intersect(r)),
            Self::Cpu4(t) => trace(rays, |r| t.intersect(r)),
            Self::Cpu8(t) => trace(rays, |r| t.intersect(r)),
            Self::Gpu4(t) => trace(rays, |r| t.intersect(r)),
            Self::Compressed(t) => trace(rays, |r| t.intersect(r)),
        }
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

struct Workload<'a> {
    mesh: &'a [Triangle],
    buckets: &'a [Vec<Sample>],
    points: Vec<Point>,
}
impl<'a> Workload<'a> {
    fn wide<const M: usize>(&mut self, tree: &Bvh<'_>, wide: &Mbvh<M>, bytes: usize, quads: bool) {
        for (bucket, rays) in self.buckets.iter().enumerate() {
            let [_, raw, nodes, prims] = work::count_wide(tree, wide, self.mesh, rays, quads);
            self.points.push(Point {
                bucket,
                nodes,
                prims,
                leaves: if quads { prims * 0.25 } else { raw },
                mb: bytes as f64 / (1024. * 1024.),
                ns: 0.,
                error: 0.,
            });
        }
    }
    fn cpu<const M: usize>(&mut self, tree: Bvh<'a>, kernel: CpuKernel) -> Box<CpuBvh<'a, M>> {
        let mut source = DynamicMbvh::<M>::from_bvh(tree, 4, true, 0);
        let mut packed = CpuBvh::from_mbvh(&mut source, BuildSettings::default());
        packed.set_kernel(kernel);
        self.wide(
            source.binary(),
            source.wide(),
            packed.lines().len() * 64,
            true,
        );
        Box::new(packed)
    }
    fn build(
        &mut self,
        i: usize,
        target: Target,
        kernel: CpuKernel,
    ) -> Result<Candidate<'a>, &'static str> {
        let mesh = self.mesh;
        let mut config = settings(i);
        let wide = !matches!(target, Target::Binary | Target::BinaryGpu);
        if wide {
            config.costs.intersection = 2.;
        }
        let quads = matches!(target, Target::Cpu4 | Target::Cpu8 | Target::Gpu4);
        let mut slot = BvhSlot::default();
        slot.set_leaf_quads(quads);
        slot.rebuild(mesh, config);
        let mut tree = slot.into_tree().unwrap();
        if wide {
            tree.fit_leaves(if quads { 4 } else { 3 });
        }
        match target {
            Target::Cpu4 => Ok(Candidate::Cpu4(self.cpu(tree, kernel))),
            Target::Cpu8 => Ok(Candidate::Cpu8(self.cpu(tree, kernel))),
            Target::Gpu4 => {
                let wide = Mbvh::<4>::from_bvh(&tree, 0);
                let packed = Gpu4Bvh::from_wide(&tree, &wide);
                self.wide(&tree, &wide, packed.blocks().len() * 16, true);
                Ok(Candidate::Gpu4(Box::new(packed)))
            }
            Target::Compressed => {
                let wide = Mbvh::<8>::from_bvh(&tree, 3);
                let packed = CwFormat::default().from_wide(&tree, &wide, 0);
                self.wide(
                    &tree,
                    &wide,
                    (packed.node_blocks().len() + packed.triangle_blocks().len()) * 16,
                    false,
                );
                Ok(Candidate::Compressed(Box::new(packed)))
            }
            Target::Binary | Target::BinaryGpu => {
                let gpu = target == Target::BinaryGpu;
                if gpu {
                    if tree.primitive_indices().len() > 0x1000000 {
                        return Err("a calibration tree does not fit the layout");
                    }
                    if tree.nodes().iter().any(|n| n.tri_count > 127) {
                        tree.split_leaves(127);
                    }
                }
                let mb = (std::mem::size_of_val(tree.nodes())
                    + std::mem::size_of_val(tree.primitive_indices()))
                    as f64
                    / (1024. * 1024.);
                for (bucket, rays) in self.buckets.iter().enumerate() {
                    let [_, prims, nodes] = work::steps(&tree, mesh, rays, !gpu);
                    self.points.push(Point {
                        nodes,
                        prims,
                        ns: 0.,
                        error: 0.,
                        mb,
                        leaves: prims,
                        bucket,
                    });
                }
                Ok(if gpu {
                    Candidate::Gpu(Box::new(GpuBvh::from_bvh(&tree)))
                } else {
                    Candidate::Binary(Box::new(tree))
                })
            }
            Target::Amd4 | Target::Amd8 => Err(UNTIMED),
        }
    }
}

pub fn calibrate(
    mesh: &[Triangle],
    buckets: &[Vec<Sample>],
    target: Target,
    kernel: CpuKernel,
    runs: u32,
    report: impl FnOnce(&[Point]),
    mut time: impl FnMut(&Candidate<'_>, &[Sample]) -> f64,
) -> Fit {
    if matches!(target, Target::Amd4 | Target::Amd8) {
        return Fit::default().refused(UNTIMED);
    }
    let groups = buckets.len();
    assert!(groups <= 4);
    if groups < 2 {
        return Fit::default().refused("the ray set does not split into usable buckets");
    }
    let mut trees = Vec::with_capacity(8);
    let mut work = Workload {
        mesh,
        buckets,
        points: Vec::with_capacity(8 * groups),
    };
    for i in 0..8 {
        match work.build(i, target, kernel) {
            Ok(t) => trees.push(t),
            Err(reason) => return Fit::default().refused(reason),
        }
    }
    let mut points = work.points;
    let wide = !matches!(target, Target::Binary | Target::BinaryGpu);
    if wide {
        let probe = time(&trees[0], &buckets[0]);
        if probe <= 0. || probe.is_nan() {
            return Fit::default().refused(UNTIMED);
        }
    }
    // Alternate which estimate receives the lowest time for each pair.
    let mut best = vec![[1e30; 2]; points.len()];
    for pass in 0..2 * runs as usize {
        for k in 0..8 {
            let (i, side) = schedule::turn(k, pass);
            for (j, rays) in buckets.iter().enumerate() {
                let ns = time(&trees[i], rays);
                let slot = &mut best[schedule::slot(i, groups, j)][side];
                if ns > 0. && ns < *slot {
                    *slot = ns;
                }
            }
        }
    }
    for (p, [a, b]) in points.iter_mut().zip(best) {
        p.ns = 0.5 * (a + b);
        p.error = (a - b).abs();
    }
    report(&points);
    fit::solve(&points, groups)
}

pub fn report(points: &[Point], groups: usize) {
    println!("config,bucket,node/ray,leaf/ray,prim/ray,ns/ray,error,MB");
    for (i, p) in points.iter().enumerate() {
        println!(
            "{},{},{:.2},{:.2},{:.2},{:.1},{:.1},{:.1}",
            NAMES[i / groups],
            p.bucket,
            p.nodes,
            p.leaves,
            p.prims,
            p.ns,
            p.error,
            p.mb
        );
    }
}
