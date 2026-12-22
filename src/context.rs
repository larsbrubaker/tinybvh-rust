//! Threading hooks from TinyBVH's BVHContext.
type Spawn<'a> = dyn Fn(Box<dyn FnOnce() + Send>) + Sync + 'a;
type Loop<'a> = dyn Fn(u32, &(dyn Fn(u32) + Sync)) + Sync + 'a;

/// A borrowed scheduler. Capture scheduler state in the callbacks in place of
/// C++ userdata. A missing hook falls back independently to serial execution.
///
/// `spawn` accepts an owned job. Pair an asynchronous scheduler with a
/// `barrier` that waits for its pending jobs. The `parallel_for` hook must run
/// each index in `0..n` exactly once and finish before returning. Its body
/// can borrow the caller's data.
///
/// ```
/// use tinybvh_rust::{Bvh, BvhContext};
/// let reverse = |n: u32, body: &(dyn Fn(u32) + Sync)| (0..n).rev().for_each(body);
/// let ctx = BvhContext { parallel_for: Some(&reverse), ..BvhContext::serial() };
/// let mesh = [[[0.,0.,0.], [1.,0.,0.], [0.,1.,0.]],
///             [[2.,0.,0.], [3.,0.,0.], [2.,1.,0.]]];
/// let bvh = Bvh::build_quick(&mesh);
/// let cost = bvh.subtree_epo_cost_with_context(0, true, &ctx);
/// assert_eq!(cost.to_bits(), bvh.epo_cost().to_bits());
/// ```
#[derive(Clone, Copy)]
pub struct BvhContext<'a> {
    /// Submit one owned job.
    pub spawn: Option<&'a Spawn<'a>>,
    /// Wait for pending jobs.
    pub barrier: Option<&'a (dyn Fn() + Sync)>,
    /// Execute an indexed loop synchronously.
    pub parallel_for: Option<&'a Loop<'a>>,
}

impl Default for BvhContext<'_> {
    /// Use the process pool for owned jobs and scoped workers for borrowed loops.
    fn default() -> Self {
        Self {
            spawn: Some(&crate::builtin_spawn),
            barrier: Some(&crate::builtin_barrier),
            parallel_for: Some(&scoped_loop),
        }
    }
}

impl BvhContext<'_> {
    /// A context with all three hooks unset.
    pub const fn serial() -> Self {
        Self {
            spawn: None,
            barrier: None,
            parallel_for: None,
        }
    }

    /// Dispatch a job, or execute it immediately when the hook is absent.
    pub fn spawn(&self, job: impl FnOnce() + Send + 'static) {
        match self.spawn {
            Some(spawn) => spawn(Box::new(job)),
            None => job(),
        }
    }

    /// Invoke the barrier hook if present.
    pub fn barrier(&self) {
        if let Some(wait) = self.barrier {
            wait();
        }
    }

    /// Forward even empty and single-item loops to a supplied hook, matching
    /// the free function `tinybvh_parallel_for`.
    pub fn parallel_for(&self, n: u32, body: impl Fn(u32) + Sync) {
        match self.parallel_for {
            Some(run) => run(n, &body),
            None => (0..n).for_each(body),
        }
    }
}

fn scoped_loop(n: u32, body: &(dyn Fn(u32) + Sync)) {
    if n <= 1 {
        return (0..n).for_each(body);
    }
    let parts = crate::parallel::workers(n as usize) as u32;
    if parts == 1 {
        return (0..n).for_each(body);
    }
    std::thread::scope(|scope| {
        for part in 1..parts {
            scope.spawn(move || crate::pool_ranges::range(n, parts, part).for_each(body));
        }
        crate::pool_ranges::range(n, parts, 0).for_each(body);
    });
}

// Lend each independent job exactly once to a caller-supplied schedule.
// Take the borrow out of its slot before running the job. No user code
// executes with a lock held, even if the scheduler reenters the library.
pub(crate) fn dispatch<T: Send>(
    items: &mut [T],
    workers: usize,
    ctx: Option<&BvhContext<'_>>,
    body: impl Fn(&mut [T]) + Sync,
) {
    let Some(ctx) = ctx else {
        return crate::parallel::batches(items, workers, body);
    };
    if items.len() < 2 || ctx.parallel_for.is_none() {
        return body(items);
    }
    let slots: Vec<_> = items
        .iter_mut()
        .map(|item| std::sync::Mutex::new(Some(item)))
        .collect();
    ctx.parallel_for(u32::try_from(slots.len()).unwrap(), |i| {
        let item = slots[i as usize]
            .lock()
            .unwrap()
            .take()
            .expect("duplicate task");
        body(std::slice::from_mut(item));
    });
    assert!(
        slots
            .into_iter()
            .all(|slot| slot.into_inner().unwrap().is_none()),
        "missing task"
    );
}
