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
