#[path = "../src/optimize_schedule.rs"]
mod optimize_schedule;
#[allow(dead_code)]
#[path = "../src/spawn_rules.rs"]
mod spawn_rules;
#[path = "../src/task_slices.rs"]
mod task_slices;

#[test]
fn reduction_boundaries_ignore_worker_supply() {
    let exe = format!("target/optimize-schedule-{}", std::process::id());
    let compiler = std::env::var_os("CXX").unwrap_or_else(|| "c++".into());
    assert!(std::process::Command::new(compiler)
        .args([
            "-std=c++17",
            "-pthread",
            "-Icpp-reference",
            "tests/optimize_schedule.cpp",
            "-o",
            &exe
        ])
        .status()
        .unwrap()
        .success());
    let output = std::process::Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(output.status.success());
    let raw = std::str::from_utf8(&output.stdout).unwrap();
    let mut expected = raw.split_whitespace().map(|v| v.parse::<usize>().unwrap());
    for width in [32, 64] {
        for threads in [1, 0] {
            for n in [
                1,
                8191,
                8192,
                16383,
                16384,
                24577,
                2097151,
                2097152,
                u32::MAX as usize,
            ] {
                let count = expected.next().unwrap();
                let cuts = expected.by_ref().take(count + 1).collect::<Vec<_>>();
                for available in [1, 2, 8] {
                    let cap = if threads == 1 { 1 } else { available };
                    let (tasks, workers) = optimize_schedule::schedule(n, threads, cap);
                    assert_eq!(
                        tasks, count,
                        "f{width}, {n} nodes, requested {threads}, {available} CPUs"
                    );
                    assert_eq!(workers, count.min(cap));
                    for (s, &cut) in cuts.iter().enumerate() {
                        assert_eq!(task_slices::slice_start(n, s, tasks), cut);
                    }
                }
            }
        }
    }
    assert!(expected.next().is_none());
}

#[test]
fn winner_prefixes_preserve_order_with_gaps_and_overlap() {
    for n in 1..=12 {
        for tasks in 1..=n {
            let mut slots = vec![usize::MAX; n];
            let mut counts = vec![0; tasks];
            let mut expected = Vec::new();
            for mask in 0..1usize << n {
                expected.clear();
                slots.fill(usize::MAX);
                for (k, count) in counts.iter_mut().enumerate() {
                    let first = task_slices::slice_start(n, k, tasks);
                    let end = task_slices::slice_start(n, k + 1, tasks);
                    *count = 0;
                    for i in first..end {
                        if mask & (1 << i) != 0 {
                            slots[first + *count] = i;
                            *count += 1;
                            expected.push(i);
                        }
                    }
                }
                assert_eq!(
                    optimize_schedule::pack_winners(&mut slots, &counts),
                    expected
                );
            }
        }
    }
}

#[test]
fn sorted_prefix_keeps_spare_references() {
    let original = [11u64, 23, 41, 97, u64::MAX];
    let sorted = [41, 11, 11, 23, 97];
    for n in 0..=original.len() {
        let mut out = original;
        optimize_schedule::publish_sorted(&mut out, &sorted[..n]);
        assert_eq!(&out[..n], &sorted[..n]);
        assert_eq!(&out[n..], &original[n..]);
    }
}
