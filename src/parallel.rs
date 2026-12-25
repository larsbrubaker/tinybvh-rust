// Explicit requests are capped by the
// host. WebAssembly's single-thread target always takes the serial path.
pub(crate) fn workers(limit: usize) -> usize {
    if limit == 1 || cfg!(target_family = "wasm") {
        return 1;
    }
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    if limit == 0 {
        available
    } else {
        limit.min(available)
    }
}

pub(crate) fn chunks<T: Send, U: Send>(
    a: &mut [T],
    b: &mut [U],
    limit: usize,
    f: impl Fn(&mut [T], &mut [U]) + Sync,
) {
    assert_eq!(a.len(), b.len());
    let n = if a.len() < 512 {
        1
    } else {
        workers(limit).min(a.len() / 256)
    };
    if n <= 1 {
        f(a, b);
        return;
    }
    let size = a.len().div_ceil(n);
    std::thread::scope(|scope| {
        let mut chunks = a.chunks_mut(size).zip(b.chunks_mut(size));
        let (first, out) = chunks.next().unwrap();
        let fun = &f;
        for (x, y) in chunks {
            scope.spawn(move || fun(x, y));
        }
        f(first, out);
    });
}

pub(crate) fn map_chunks<T: Sync, U: Send + Default + Clone>(
    input: &[T],
    threads: usize,
    process: impl Fn(&[T], &mut [U]) + Sync,
) -> Vec<U> {
    let mut result = vec![U::default(); input.len()];
    map_into(input, &mut result, threads, process);
    result
}

pub(crate) fn map_into<T: Sync, U: Send>(
    input: &[T],
    result: &mut [U],
    threads: usize,
    process: impl Fn(&[T], &mut [U]) + Sync,
) {
    assert_eq!(input.len(), result.len());
    let process = &process;
    if input.is_empty() {
        return;
    }
    let n = if input.len() < 512 {
        1
    } else {
        workers(threads).min(input.len() / 256)
    };
    if n == 1 {
        process(input, result)
    } else {
        let size = input.len().div_ceil(n);
        std::thread::scope(|scope| {
            let mut chunks = input.chunks(size).zip(result.chunks_mut(size));
            let (first, out) = chunks.next().unwrap();
            for (x, y) in chunks {
                scope.spawn(move || process(x, y));
            }
            process(first, out);
        });
    }
}

macro_rules! batch_queries {
    ($tree:ty) => {
        impl $tree {
            /// Trace rays in input order. Zero selects available native CPUs, one
            /// forces sequential work. Returns one traversal cost per ray.
            pub fn intersect_batch(&self, rays: &mut [Ray], threads: usize) -> Vec<i32> {
                let mut costs = vec![0; rays.len()];
                crate::parallel::chunks(rays, &mut costs, threads, |input, out| {
                    for (r, c) in input.iter_mut().zip(out) {
                        *c = self.intersect(r);
                    }
                });
                costs
            }
            /// Occlusion flags in input order. The same worker policy as intersect_batch applies.
            pub fn occluded_batch(&self, rays: &[Ray], threads: usize) -> Vec<bool> {
                let process = |input: &[Ray], out: &mut [bool]| {
                    for (r, flag) in input.iter().zip(out) {
                        *flag = self.is_occluded(r)
                    }
                };
                crate::parallel::map_chunks(rays, threads, process)
            }
        }
    };
}
pub(crate) use batch_queries;

// Consecutive groups of already-sized subtree or slice jobs.
pub(crate) fn batches<T: Send>(jobs: &mut [T], workers: usize, process: impl Fn(&mut [T]) + Sync) {
    if workers <= 1 || jobs.len() < 2 {
        return process(jobs);
    }
    let size = jobs.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let mut parts = jobs.chunks_mut(size);
        let first = parts.next().unwrap();
        let process = &process;
        for part in parts {
            scope.spawn(move || process(part));
        }
        process(first)
    });
}

// Process disjoint ranges of a non-empty, parent-before-child array.
// Each worker returns unresolved parent indices in descending order.
// Joining in reverse range order restores that order across boundaries.
pub(crate) fn reverse_chunks<T: Send>(
    items: &mut [T],
    workers: usize,
    process: impl Fn(usize, &mut [T]) -> Vec<usize> + Sync,
) -> impl Iterator<Item = usize> {
    let size = items.len().div_ceil(workers);
    let lists = std::thread::scope(|scope| {
        let mut parts = items.chunks_mut(size).enumerate();
        let (_, first) = parts.next().unwrap();
        let process = &process;
        let jobs: Vec<_> = parts
            .map(|(i, part)| scope.spawn(move || process(i * size, part)))
            .collect();
        let mut lists = vec![process(0, first)];
        lists.extend(jobs.into_iter().map(|job| job.join().unwrap()));
        lists
    });
    lists.into_iter().rev().flatten()
}
