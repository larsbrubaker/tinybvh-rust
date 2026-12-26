use std::time::{Duration, Instant};
use tinybvh_rust::{double, BuildSettings, BvhSlot, SimdBuilder, Triangle};

#[derive(Debug)]
pub struct Report {
    pub name: &'static str,
    pub time: Duration,
    pub nodes: usize,
    pub sah: f64,
    pub epo: Option<f32>,
    pub cost: Option<f32>,
}

// TestRays includes the warmup in the unsigned accumulator but divides
// by the three measured passes. All primary views use the same camera.
fn ray_cost<R: Copy>(primary: &[R], trace: impl Fn(&mut [R]) -> Vec<i32>) -> f32 {
    let mut total = 0u32;
    let mut work = primary.to_vec();
    for _ in 0..4 {
        work.copy_from_slice(primary);
        for cost in trace(&mut work) {
            total = total.wrapping_add(cost as u32);
        }
    }
    total as f32 / (3 * primary.len()) as f32
}

pub fn compare<'a>(
    mesh: &'a [Triangle],
    cfg: BuildSettings,
    fused: bool,
    mut emit: impl FnMut(Report),
) {
    let primary: Vec<_> = super::primary().step_by(8).collect();
    let mut main = BvhSlot::default();
    main.rebuild(mesh, cfg);
    let build = |slot: &mut BvhSlot<'a>, name, settings, passes, quick, epo: bool| {
        let start = Instant::now();
        for _ in 0..passes {
            if quick {
                slot.rebuild_quick(mesh, settings);
            } else {
                slot.rebuild(mesh, settings);
            }
        }
        let time = start.elapsed() / passes;
        let tree = slot.tree().unwrap();
        Report {
            name,
            time,
            nodes: tree.nodes().len(),
            sah: tree.sah_cost().into(),
            cost: (!quick).then(|| {
                ray_cost(&primary, |rays| {
                    tree.intersect_mesh_batch_with_fma(rays, cfg.threads, fused)
                })
            }),
            epo: epo.then(|| tree.subtree_epo_cost(0, cfg.threads)),
        }
    };
    emit(build(&mut main, "Midpoint", cfg, 3, true, false));
    emit(build(&mut main, "Reference", cfg, 3, false, true));
    let sweep = BuildSettings {
        use_full_sweep: true,
        ..cfg
    };
    emit(build(
        &mut BvhSlot::default(),
        "Full sweep",
        sweep,
        1,
        false,
        true,
    ));
    let mut split = BvhSlot::default();
    for (name, post) in [("Presplit", false), ("Presplit + post", true)] {
        let settings = BuildSettings {
            presplit_factor: Some(0.3),
            presplit_post_pass: post,
            ..sweep
        };
        emit(build(&mut split, name, settings, 3, false, true));
    }
    let start = Instant::now();
    let vertices: Vec<_> = mesh
        .iter()
        .map(|tri| tri.map(|p| p.map(f64::from)))
        .collect();
    let tree = double::Bvh::build_with_threads(&vertices, cfg.threads);
    let time = start.elapsed();
    let wide: Vec<_> = primary
        .iter()
        .map(|r| {
            double::Ray::new(
                r.origin.map(f64::from),
                r.direction.map(f64::from),
                double::FAR,
            )
        })
        .collect();
    emit(Report {
        name: "Double",
        time,
        nodes: tree.nodes().len(),
        sah: tree.sah_cost(),
        epo: None,
        cost: Some(ray_cost(&wide, |rays| {
            tree.intersect_batch(rays, cfg.threads)
        })),
    });
    if let Some(simd) = cfg.simd {
        let avx = simd == SimdBuilder::Avx;
        emit(build(
            &mut main,
            if avx { "AVX" } else { "NEON" },
            cfg,
            3,
            false,
            avx,
        ));
    }
    let hq = BuildSettings {
        use_spatial_splits: true,
        ..cfg
    };
    emit(build(&mut main, "HQ (SBVH)", hq, 2, false, true));
}

pub struct Optimization {
    pub name: &'static str,
    pub time: Duration,
    pub nodes: u32,
    pub before: f32,
    pub after: f32,
    pub cost: f32,
}

pub fn optimize(
    mesh: &[Triangle],
    cfg: BuildSettings,
    fused: bool,
    mut emit: impl FnMut(Optimization),
) {
    let primary: Vec<_> = super::primary().step_by(8).collect();
    let mut slot = BvhSlot::default();
    for (name, use_full_sweep) in [("Reference", false), ("Full sweep", true)] {
        slot.rebuild(
            mesh,
            BuildSettings {
                use_full_sweep,
                ..cfg
            },
        );
        let tree = slot.tree_mut().unwrap();
        let before = tree.sah_cost();
        let start = Instant::now();
        // In the pinned header Optimize(50, true) converts true to mu = 1.
        tree.optimize_with_threads(50, 1, 0.1, cfg.threads);
        emit(Optimization {
            name,
            time: start.elapsed(),
            nodes: tree.node_count(),
            before,
            after: tree.sah_cost(),
            cost: ray_cost(&primary, |rays| {
                tree.intersect_mesh_batch_with_fma(rays, cfg.threads, fused)
            }),
        });
    }
}
