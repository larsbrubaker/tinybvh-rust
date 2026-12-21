// tiny_bvh_speedtest.cpp, Crytek Sponza and the 4x4 tiled primary batch.
use std::time::{Duration, Instant};
use tinybvh_rust::{BuildSettings, Bvh, Mbvh, Ray, Triangle, Vec3, FAR};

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
        let tile = i / 256;
        let pixel = (i / 16) % 16;
        let x = (tile % 120) * 4 + pixel % 4;
        let y = (tile / 120) * 4 + pixel / 4;
        let u = (x * 4 + i % 4) as f32 / (480. * 4.);
        let v = (y * 4 + (i % 16) / 4) as f32 / (320. * 4.);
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
    let elapsed = time(|| tree.refit(&source));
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

// Upstream widens the already normalized single-precision rays and mesh.
// Construct new rays so a prior closest-hit query cannot shorten the batch.
pub fn double_precision(
    mesh: &[Triangle],
    primary: &[Ray],
    threads: usize,
    mut report: impl FnMut(&str, f64, Duration, &[tinybvh_rust::double::Ray], &[i32]),
) {
    use tinybvh_rust::double::{Bvh, CpuBvh, Ray, FAR};
    let vertices: Vec<_> = mesh
        .iter()
        .map(|tri| tri.map(|p| p.map(f64::from)))
        .collect();
    let rays = || {
        primary
            .iter()
            .map(|r| Ray::new(r.origin.map(f64::from), r.direction.map(f64::from), FAR))
            .collect::<Vec<_>>()
    };
    {
        let tree = Bvh::build_with_threads(&vertices, threads);
        let mut batch = rays();
        let start = Instant::now();
        let costs = tree.intersect_batch(&mut batch, threads);
        let duration = start.elapsed();
        report("BVH2 f64", tree.sah_cost(), duration, &batch, &costs);
    }
    let tree = CpuBvh::<4>::build_hq(&vertices, threads);
    let mut batch = rays();
    let start = Instant::now();
    let costs = tree.intersect_batch(&mut batch, threads);
    let duration = start.elapsed();
    report("BVH4 HQ f64", tree.sah_cost(), duration, &batch, &costs);
}
