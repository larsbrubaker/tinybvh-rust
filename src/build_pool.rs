//! Reusable workers for owned jobs. Borrowed subtrees use thread::scope.
use std::{
    cell::{Cell, RefCell},
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    sync::{mpsc, Arc, Mutex},
    thread::{self, JoinHandle},
};

type Job = Box<dyn FnOnce() + Send>;
struct Task(Mutex<Option<Job>>);

impl Task {
    // A joining thread may help its own group, even when every worker is
    // waiting for descendants. Never hold a scheduler lock across user code.
    fn run(&self) {
        let job = self.0.lock().unwrap().take();
        if let Some(job) = job {
            job();
        }
    }
}

struct Pool {
    sender: mpsc::SyncSender<Arc<Task>>,
    receiver: Arc<Mutex<mpsc::Receiver<Arc<Task>>>>,
    workers: Vec<JoinHandle<()>>,
    limit: usize,
}

impl Pool {
    fn new() -> Self {
        let limit = crate::parallel::workers(0).saturating_sub(1).max(1);
        let (sender, receiver) = mpsc::sync_channel(64 * limit);
        Self {
            sender,
            receiver: Arc::new(Mutex::new(receiver)),
            workers: vec![],
            limit,
        }
    }

    fn enqueue(&mut self, task: &Arc<Task>, requested: usize) -> bool {
        while self.workers.len() < requested.min(self.limit) {
            let queue = self.receiver.clone();
            let name = format!("tinybvh_{}", self.workers.len());
            let worker = thread::Builder::new().name(name).spawn(move || loop {
                let next = queue.lock().unwrap().recv();
                let Ok(task) = next else { break };
                task.run();
            });
            let Ok(worker) = worker else { break };
            self.workers.push(worker);
        }
        // Never block recursive producers on a full queue.
        !self.workers.is_empty() && self.sender.try_send(task.clone()).is_ok()
    }
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);
thread_local! {
    static CHILDREN: RefCell<Vec<Pending<()>>> = const { RefCell::new(Vec::new()) };
    static IN_JOB: Cell<bool> = const { Cell::new(false) };
}

struct Pending<T> {
    task: Arc<Task>,
    result: mpsc::Receiver<thread::Result<T>>,
}

impl<T> Pending<T> {
    fn join(self) -> thread::Result<T> {
        self.task.run();
        self.result.recv().unwrap()
    }
}

fn drain() -> thread::Result<()> {
    let mut result = Ok(());
    for child in CHILDREN.take() {
        result = result.and(child.join());
    }
    result
}

// Isolate children when a host helps a job. A child's completion includes
// all of its descendants, even if the callback unwound before its barrier.
fn grouped<T>(f: impl FnOnce() -> T) -> thread::Result<T> {
    let parent = CHILDREN.take();
    let nested = IN_JOB.replace(true);
    let result = catch_unwind(AssertUnwindSafe(f));
    let children = drain();
    IN_JOB.set(nested);
    CHILDREN.set(parent);
    result.and_then(|value| children.map(|()| value))
}

fn submit<T: Send + 'static>(workers: usize, f: impl FnOnce() -> T + Send + 'static) -> Pending<T> {
    let (sender, result) = mpsc::channel();
    let task = Arc::new(Task(Mutex::new(Some(Box::new(move || {
        let _ = sender.send(grouped(f));
    })))));
    let queued = !cfg!(target_family = "wasm")
        && POOL
            .lock()
            .unwrap()
            .get_or_insert_with(Pool::new)
            .enqueue(&task, workers);
    if !queued {
        task.run();
    }
    Pending { task, result }
}

fn finish<T>(result: thread::Result<T>) -> T {
    result.unwrap_or_else(|panic| resume_unwind(panic))
}

/// Schedule an owned job in the calling thread's current build group.
/// Jobs may also execute on the caller. Use independent, nonblocking jobs.
pub fn builtin_spawn(job: impl FnOnce() + Send + 'static) {
    let child = submit(usize::MAX, job);
    CHILDREN.with_borrow_mut(|children| children.push(child));
}

/// Wait for this host's jobs and their descendants. Inside a callback this
/// waits for that callback's children. Resumes a job panic after all joins.
pub fn builtin_barrier() {
    finish(drain());
}

/// Run the independent indices `0..n` and wait for this loop's jobs.
/// The first observed panic is resumed after the other workers finish.
pub fn builtin_parallel_for(n: u32, body: impl Fn(u32) + Send + Sync + 'static) {
    if n == 0 {
        return;
    }
    let parts = crate::parallel::workers(n as usize) as u32;
    let body = Arc::new(body);
    let mut jobs = Vec::with_capacity(parts as usize - 1);
    for part in 1..parts {
        let body = body.clone();
        jobs.push(submit(parts as usize - 1, move || {
            crate::pool_ranges::range(n, parts, part).for_each(&*body)
        }));
    }
    let mut result = grouped(|| crate::pool_ranges::range(n, parts, 0).for_each(&*body));
    for job in jobs {
        result = result.and(job.join());
    }
    finish(result);
}

/// Drain and join the current workers between builds. The next submission
/// starts a fresh pool. Finish all builds and call [`builtin_barrier`] on
/// each submitting host first. Otherwise jobs still being submitted can
/// start a new pool while the old workers are joining.
///
/// # Panics
/// Panics inside a pool callback, which could otherwise join itself.
pub fn shutdown_builtin_pool() {
    assert!(!IN_JOB.get(), "cannot shut down the pool inside a job");
    let pool = POOL.lock().unwrap().take();
    if let Some(pool) = pool {
        drop(pool.sender);
        for worker in pool.workers {
            worker.join().unwrap();
        }
    }
}

pub(crate) fn join2<T, U: Send + 'static>(
    x: impl FnOnce() -> T,
    y: impl FnOnce() -> U + Send + 'static,
) -> (T, U) {
    let y = submit(1, y);
    let x = grouped(x);
    let y = y.join();
    (finish(x), finish(y))
}

pub(crate) fn join3<T: Send + 'static>(
    x: impl FnOnce() -> T,
    y: impl FnOnce() -> T + Send + 'static,
    z: impl FnOnce() -> T + Send + 'static,
) -> [T; 3] {
    let y = submit(2, y);
    let z = submit(2, z);
    let x = grouped(x);
    let y = y.join();
    let z = z.join();
    [finish(x), finish(y), finish(z)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    #[test]
    fn reuse_drain_and_recover() {
        let worker = || {
            let (send, recv) = mpsc::channel();
            builtin_spawn(move || send.send(thread::current().id()).unwrap());
            let id = recv
                .recv_timeout(std::time::Duration::from_secs(10))
                .unwrap();
            builtin_barrier();
            assert_ne!(id, thread::current().id());
            let pool = POOL.lock().unwrap();
            Arc::downgrade(&pool.as_ref().unwrap().receiver)
        };
        let before = worker();
        assert!(before.ptr_eq(&worker()));
        let count = Arc::new(AtomicUsize::new(0));
        let pending = count.clone();
        builtin_spawn(move || {
            pending.fetch_add(1, SeqCst);
        });
        shutdown_builtin_pool();
        assert!(before.upgrade().is_none());
        assert_eq!(count.load(SeqCst), 1);
        builtin_barrier();
        assert!(!before.ptr_eq(&worker()));

        let nested = count.clone();
        builtin_spawn(move || {
            builtin_parallel_for(32, move |_| {
                let nested = nested.clone();
                builtin_spawn(move || {
                    nested.fetch_add(1, SeqCst);
                });
                builtin_barrier();
            });
            builtin_spawn(shutdown_builtin_pool);
        });
        assert!(catch_unwind(builtin_barrier).is_err());
        assert_eq!(count.load(SeqCst), 33);
        let last = count.clone();
        assert!(catch_unwind(|| {
            join3(
                || panic!("caller"),
                || panic!("worker"),
                move || {
                    last.fetch_add(1, SeqCst);
                },
            );
        })
        .is_err());
        assert_eq!(count.load(SeqCst), 34);
        assert_eq!(join2(|| 1, || 2), (1, 2));
        shutdown_builtin_pool();
    }
}
