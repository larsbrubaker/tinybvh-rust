//! The host barrier must only surface panics in its own submitted work.
use std::panic::catch_unwind;
use std::sync::{
    atomic::{AtomicUsize, Ordering::SeqCst},
    Arc, Barrier,
};
use tinybvh_rust::{builtin_barrier, builtin_parallel_for, builtin_spawn, shutdown_builtin_pool};

#[test]
fn concurrent_hosts_keep_independent_groups() {
    let start = Barrier::new(4);
    std::thread::scope(|scope| {
        for host in 0..4 {
            let start = &start;
            scope.spawn(move || {
                let seen = Arc::new(AtomicUsize::new(0));
                start.wait();
                for round in 0..8 {
                    let fail = round % 4 == host;
                    builtin_spawn(move || {
                        builtin_spawn(move || assert!(!fail, "host {host} round {round}"));
                    });
                    // This loop must complete without joining the pending spawn.
                    let count = seen.clone();
                    builtin_parallel_for(17, move |_| {
                        count.fetch_add(1, SeqCst);
                    });
                    assert_eq!(seen.load(SeqCst), (round + 1) * 17);
                    assert_eq!(catch_unwind(builtin_barrier).is_err(), fail);
                    builtin_barrier();
                }
            });
        }
    });
    shutdown_builtin_pool();
}
