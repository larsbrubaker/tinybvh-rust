//! CPU stages of tiny_bvh_optimizer.cpp. With no options, sweep 8..=127.5
//! bins over two million Sponza rays. Statistics go to stdout as CSV.
//!
//! See the README for a short Suzanne sweep. Stage one saves a tree only
//! when its ray cost beats the baseline. Pass --iterations N to continue it.
//! Use the same input mesh for both commands. Cache files omit geometry.
//! With --epo, report endpoint overlap in stage one and select by endpoint
//! overlap in stage two, matching CALCULATE_EPO with default weight 0.71.
//! Use --reverse-rng for C++ compilers evaluating arguments right to left.
//! Pass --report for the CPU comparison in stage three, including any
//! available stage one and two caches under the selected prefix.
#[path = "optimizer/report.rs"]
mod report;
#[path = "optimizer/scene.rs"]
mod scene;
use std::{fs, time::Instant};
use tinybvh_rust::{BuildSettings, Bvh, CpuKernel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut options = std::env::args().skip(1);
    let mut mesh = "cpp-reference/testdata/cryteksponza.bin".to_owned();
    let mut prefix = "target/optimizer".to_owned();
    let mut count = 2_000_000;
    let mut max = 127u32;
    let mut iterations = 0u32;
    let mut interior = true;
    let mut epo = false;
    let mut reverse = false;
    let mut compare = false;
    let mut cfg = scene::settings(BuildSettings::default());
    let mut kernel = CpuKernel::native();
    while let Some(option) = options.next() {
        let mut value = || options.next().ok_or("missing option value");
        match option.as_str() {
            "--mesh" => mesh = value()?,
            "--prefix" => prefix = value()?,
            "--rays" => count = value()?.parse()?,
            "--iterations" => iterations = value()?.parse()?,
            "--max-bins" => max = value()?.parse()?,
            "--report" => compare = true,
            "--object" => interior = false,
            "--epo" => epo = true,
            "--reverse-rng" => reverse = true,
            "--scalar" => {
                cfg.simd = None;
                kernel = CpuKernel::Scalar;
            }
            _ => return Err(format!("unknown argument {option}").into()),
        }
    }
    if !(8..=127).contains(&max) {
        return Err("--max-bins must be 8 through 127".into());
    }
    if compare && iterations > 0 {
        return Err("--report and --iterations select different optimizer stages".into());
    }
    let mesh = scene::read(&mesh)?;
    let rays = if iterations > 0 && epo {
        Vec::new()
    } else {
        scene::representative(&mesh, cfg, kernel, interior, count, reverse)?
    };
    let fused = cfg!(any(target_arch = "aarch64", target_feature = "fma"));
    let rrs_cost = |tree: &Bvh<'_>| scene::trace(tree, &rays, fused).0;
    let best_file = format!("{prefix}-best.bin");
    let optimized_file = format!("{prefix}-optimized.bin");
    if compare {
        let report = report::Report {
            rays: &rays,
            kernel,
            fused,
            epo,
            settings: cfg,
        };
        let print =
            |name: &str, [sah, rrs, overlap]: [f32; 3], packed: &tinybvh_rust::CpuBvh<'_, 8>| {
                let seconds = report.time(packed);
                println!("{name},{sah:.6},{rrs:.6},{overlap:.6},{seconds:.6}");
            };
        println!("builder,sah,rrs,epo,cpu_seconds");
        report.run(&mesh, print);
        for (label, path) in [
            ("sbvh best bins", best_file),
            ("sbvh (ours)", optimized_file),
        ] {
            let bytes = match fs::read(path) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                result => result?,
            };
            let mut tree = Bvh::load_with_mesh(&bytes, &mesh)?;
            report.row(label, &mut tree, epo, print);
        }
    } else if iterations == 0 {
        let baseline = scene::build(&mesh, cfg, 0);
        let mut best = rrs_cost(&baseline);
        if epo {
            eprintln!("Reference EPO {:.2}", baseline.epo_cost());
        }
        let baseline_cost = best;
        drop(baseline);
        eprintln!("Reference RRS {best:.2}");
        for bins in 16..=max * 2 + 1 {
            let start = Instant::now();
            let tree = scene::build(&mesh, cfg, bins);
            let seconds = start.elapsed().as_secs_f32();
            let sah = tree.sah_cost();
            let rrs = rrs_cost(&tree);
            let overlap = if epo { tree.epo_cost() } else { 0. };
            let b = bins as f32 * 0.5;
            println!("bins,{b:.1},time,{seconds:.6},SAH,{sah:.6},RRS,{rrs:.6},EPO,{overlap:.6}");
            if rrs < best {
                tree.save(fs::File::create(&best_file)?, false)?;
                best = rrs;
                eprintln!("Saved {best_file} at {b:.1} bins");
            }
        }
        if best == baseline_cost {
            eprintln!("No bins improved on the baseline. No new cache was written.");
        }
    } else {
        let input = match fs::read(&optimized_file) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                fs::read(&best_file).map_err(|e| {
                    if e.kind() == std::io::ErrorKind::NotFound {
                        std::io::Error::new(e.kind(), format!(
                            "No optimizer cache for {prefix}. Run a bin sweep without --iterations until a tree beats the baseline."
                        ))
                    } else {
                        e
                    }
                })?
            }
            result => result?,
        };
        let mut tree = Bvh::load_with_mesh(&input, &mesh)?;
        let metric = if epo { "epo" } else { "rrs" };
        let cost = |tree: &Bvh<'_>| if epo { tree.epo_cost() } else { rrs_cost(tree) };
        let mut best = cost(&tree);
        println!("iteration,sah_before,sah_after,{metric}_before,{metric}_after,accepted");
        for i in 0..iterations {
            let candidate = scene::proposal(&tree);
            let score = cost(&candidate);
            println!(
                "{i},{},{},{best},{score},{}",
                tree.sah_cost(),
                candidate.sah_cost(),
                score < best
            );
            if score < best {
                candidate.save(fs::File::create(&optimized_file)?, false)?;
                best = score;
                tree = candidate;
            }
        }
    }
    Ok(())
}
