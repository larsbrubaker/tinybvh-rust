use std::{sync::Mutex, thread};
use tinybvh_rust::{BuildSettings, Bvh, Ray, Triangle};

#[path = "worker_ranges.rs"]
mod worker_ranges;

// The last Optimize(50, true) before TRAVERSE_2WAY_MT uses full sweep.
pub fn build(mesh: &[Triangle], cfg: BuildSettings) -> Bvh<'_> {
    let mut tree = Bvh::build_configured(
        mesh,
        BuildSettings {
            use_full_sweep: true,
            ..cfg
        },
    );
    tree.optimize_with_threads(50, 1, 0.1, cfg.threads);
    tree
}

fn distribute<T: Send>(items: &mut [T], workers: usize, run: impl Fn(&mut [T]) + Sync) -> usize {
    let workers = if workers == 0 {
        thread::available_parallelism().map_or(1, usize::from)
    } else {
        workers
    };
    let (initial, end) = worker_ranges::ranges(items.len(), workers);
    let (first, rest) = items[..end].split_at_mut(initial);
    // A locked iterator hands out disjoint mutable slices. Release the
    // lock before traversing any rays, including the first batch.
    let queue = Mutex::new(rest.as_chunks_mut::<10_000>().0.iter_mut());
    thread::scope(|scope| {
        for batch in first.as_chunks_mut::<10_000>().0 {
            scope.spawn(|| {
                run(batch);
                loop {
                    let next = queue.lock().unwrap().next();
                    let Some(batch) = next else { break };
                    run(batch);
                }
            });
        }
    });
    end
}

pub fn trace(tree: &Bvh<'_>, rays: &mut [Ray], threads: usize, fused: bool) -> usize {
    distribute(rays, threads, |batch| {
        for ray in batch {
            tree.intersect_mesh_with_fma(ray, fused);
        }
    })
}

#[test]
fn whole_batches_exactly_once() {
    for n in [0, 1, 9999, 10000, 10001, 20000, 73919, 2457600] {
        for workers in [0, 1, 4, 8] {
            let mut visits = vec![0u8; n];
            let end = distribute(&mut visits, workers, |batch| {
                assert_eq!(batch.len(), 10000);
                for v in batch {
                    *v += 1;
                }
            });
            assert_eq!(end, n - n % 10000);
            assert!(visits[..end].iter().all(|&v| v == 1));
            assert!(visits[end..].iter().all(|&v| v == 0));
        }
    }
}
