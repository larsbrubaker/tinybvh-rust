// BVHBase::TaskCount uses PoolAvailable, independent of the physical CPU
// count. Even one worker must preserve these partial sums for convergence.
pub(crate) fn schedule(n: usize, threads: usize, available: usize) -> (usize, usize) {
    let slices = if threads == 1 {
        1
    } else {
        (n / 8192).clamp(1, 256)
    };
    (slices, available.min(slices))
}
