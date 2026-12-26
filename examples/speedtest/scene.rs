#[path = "builders.rs"]
pub mod builders;
#[path = "grid.rs"]
mod grid;
#[path = "workers.rs"]
pub mod workers;
// tiny_bvh_speedtest.cpp, Crytek Sponza and the 4x4 tiled primary batch.
use std::time::{Duration, Instant};
use tinybvh_rust::{BuildSettings, Bvh, CpuKernel, Mbvh, Ray, Triangle, Vec3, FAR};

pub fn sponza() -> Vec<Triangle> {
    let raw = std::fs::read("cpp-reference/testdata/cryteksponza.bin")
        .expect("initialize cpp-reference to load Sponza");
    let n = u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize;
    assert_eq!(raw.len(), 4 + n * 48);
    raw[4..]
        .as_chunks::<48>()
        .0
        .iter()
        .map(|record| {
            std::array::from_fn(|v| {
                std::array::from_fn(|k| {
                    let at = 16 * v + 4 * k;
                    f32::from_le_bytes(record[at..at + 4].try_into().unwrap())
                })
            })
        })
        .collect()
}

fn normalize(v: Vec3) -> Vec3 {
    let mut ray = Ray::new([0.; 3], v, FAR);
    ray.normalize();
    ray.direction
}
fn cross([x, y, z]: Vec3, [a, b, c]: Vec3) -> Vec3 {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}
pub fn primary() -> impl Iterator<Item = Ray> {
    let eye = [-15.24, 21.5, 2.54];
    let view = normalize([0.826, -0.438, -0.356]);
    let right = normalize(cross([0., 1., 0.], view));
    let up = cross(view, right).map(|x| 0.8 * x);
    let center: Vec3 = std::array::from_fn(|i| eye[i] + 2. * view[i]);
    let p1: Vec3 = std::array::from_fn(|i| center[i] - right[i] + up[i]);
    let p2: Vec3 = std::array::from_fn(|i| center[i] + right[i] + up[i]);
    let p3: Vec3 = std::array::from_fn(|i| center[i] - right[i] - up[i]);
    (0usize..480 * 320 * 16).map(move |i| {
        let (x, y) = grid::sample(i);
        let u = x as f32 / (480. * 4.);
        let v = y as f32 / (320. * 4.);
        let direction = normalize(std::array::from_fn(|k| {
            p1[k] + u * (p2[k] - p1[k]) + v * (p3[k] - p1[k]) - eye[k]
        }));
        Ray::new(eye, direction, FAR)
    })
}

type Timing = (&'static str, Duration, f32);
fn time(mut update: impl FnMut()) -> Duration {
    update();
    let start = Instant::now();
    for _ in 0..9 {
        update();
    }
    start.elapsed() / 9
}
fn wide<const M: usize>(mesh: &[Triangle], cfg: BuildSettings, name: &'static str) -> Timing {
    let source = Bvh::build_configured(mesh, cfg);
    let mut tree = Mbvh::<M>::with_threads(&source, 0, cfg.threads);
    let elapsed = time(|| tree.refit_with_threads(&source, cfg.threads));
    (name, elapsed, tree.sah_cost(0))
}

pub fn refits(mesh: &[Triangle], cfg: BuildSettings) -> (Bvh<'_>, [Timing; 3]) {
    let mut tree = Bvh::build_configured(mesh, cfg);
    let elapsed = time(|| tree.refit_with_threads(mesh, cfg.threads));
    let rows = [
        ("BVH2", elapsed, tree.sah_cost()),
        wide::<4>(mesh, cfg, "MBVH4"),
        wide::<8>(mesh, cfg, "MBVH8"),
    ];
    (tree, rows)
}

#[path = "batches.rs"]
mod batches;
pub use batches::Batches;

type Intersect<'a, R> = &'a dyn Fn(&mut [R]) -> Vec<i32>;
type Occlude<'a, R> = &'a dyn Fn(&[R]) -> Vec<bool>;
pub struct Layout<'a, R> {
    pub name: &'static str,
    pub intersect: Intersect<'a, R>,
    pub occlude: Occlude<'a, R>,
}

macro_rules! layout {
    ($name:literal,$tree:ident,$threads:expr) => {
        Layout {
            name: $name,
            intersect: &|batch| $tree.intersect_batch(batch, $threads),
            occlude: &|batch| $tree.occluded_batch(batch, $threads),
        }
    };
}

fn binary(
    tree: &Bvh<'_>,
    threads: usize,
    fused: bool,
    name: &'static str,
    mut run: impl FnMut(Layout<'_, Ray>),
) {
    run(Layout {
        name,
        intersect: &|rays| tree.intersect_mesh_batch_with_fma(rays, threads, fused),
        occlude: &|rays| tree.occluded_mesh_batch_with_fma(rays, threads, fused),
    });
}
pub fn reference(tree: &Bvh<'_>, threads: usize, fused: bool, run: impl FnMut(Layout<'_, Ray>)) {
    binary(tree, threads, fused, "BVH2 f32", run);
}
pub fn double_precision(
    mesh: &[Triangle],
    threads: usize,
    kernel: CpuKernel,
    mut run: impl FnMut(Layout<'_, tinybvh_rust::double::Ray>, f64),
) {
    use tinybvh_rust::double::{Bvh, CpuBvh};
    let vertices: Vec<_> = mesh
        .iter()
        .map(|tri| tri.map(|p| p.map(f64::from)))
        .collect();
    {
        let tree = Bvh::build_with_threads(&vertices, threads);
        run(layout!("BVH2 f64", tree, threads), tree.sah_cost());
    }
    let mut tree = CpuBvh::<4>::build_hq(&vertices, threads);
    tree.set_kernel(kernel);
    run(layout!("BVH4 HQ f64", tree, threads), tree.sah_cost());
}

pub fn spatial(
    mesh: &[Triangle],
    cfg: BuildSettings,
    kernel: CpuKernel,
    fused: bool,
    mut run: impl FnMut(Layout<'_, Ray>),
) {
    use tinybvh_rust::{CpuBvh, GpuBvh};
    let settings = BuildSettings {
        use_spatial_splits: true,
        ..cfg
    };
    let threads = settings.threads;
    {
        let tree = Bvh::build_configured(mesh, settings);
        binary(&tree, threads, fused, "BVH2 HQ f32", &mut run);
    }
    {
        let tree = GpuBvh::build_configured(mesh, settings);
        run(layout!("BVH_GPU HQ f32", tree, threads));
    }
    {
        let mut tree = CpuBvh::<4>::build_configured(mesh, settings);
        tree.set_kernel(kernel);
        run(layout!("BVH4 HQ f32", tree, threads));
    }
    let mut tree = CpuBvh::<8>::build_configured(mesh, settings);
    tree.set_kernel(kernel);
    run(layout!("BVH8 HQ f32", tree, threads));
}

pub fn optimized_eight(
    mesh: &[Triangle],
    cfg: BuildSettings,
    kernel: CpuKernel,
    mut run: impl FnMut(Layout<'_, Ray>),
) {
    let mut tree = tinybvh_rust::DynamicCpuBvh::<8>::build(mesh, cfg);
    tree.optimize(50, 1);
    tree.set_kernel(kernel);
    let packed = tree.packed();
    run(layout!("BVH8 optimized", packed, cfg.threads));
}

pub fn compressed(
    mesh: &[Triangle],
    cfg: BuildSettings,
    kernel: CpuKernel,
    precomputed: bool,
) -> tinybvh_rust::CwBvh {
    tinybvh_rust::CwFormat {
        precomputed,
        avx2_order: kernel == CpuKernel::Avx2,
    }
    .build(
        mesh,
        BuildSettings {
            use_spatial_splits: true,
            ..cfg
        },
    )
}
