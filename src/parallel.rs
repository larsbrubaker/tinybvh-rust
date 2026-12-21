// No global pool or external scheduler. Explicit requests are capped by the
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
                let mut result = vec![false; rays.len()];
                if rays.is_empty() {
                    return result;
                }
                let n = if rays.len() < 512 {
                    1
                } else {
                    crate::parallel::workers(threads).min(rays.len() / 256)
                };
                let process = |input: &[Ray], out: &mut [bool]| {
                    for (r, flag) in input.iter().zip(out) {
                        *flag = self.is_occluded(r)
                    }
                };
                if n == 1 {
                    process(rays, &mut result)
                } else {
                    let size = rays.len().div_ceil(n);
                    std::thread::scope(|scope| {
                        let mut chunks = rays.chunks(size).zip(result.chunks_mut(size));
                        let (first, out) = chunks.next().unwrap();
                        for (x, y) in chunks {
                            scope.spawn(move || process(x, y));
                        }
                        process(first, out);
                    });
                }
                result
            }
        }
    };
}
pub(crate) use batch_queries;
