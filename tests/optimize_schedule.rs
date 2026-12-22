#[path = "../src/optimize_schedule.rs"]
mod optimize_schedule;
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
