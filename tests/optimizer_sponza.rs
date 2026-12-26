//! Full stage-one acceptance run. The two programs each trace 482 million
//! queries after generating the representative set. Run in release mode.
#![cfg(not(debug_assertions))]

#[path = "support/kernels.rs"]
pub mod kernels;
#[path = "../examples/optimizer/scene.rs"]
pub mod scene;

use std::{
    fs,
    io::{BufReader, Read},
    path::Path,
    process::{Command, Stdio},
};
use tinybvh_rust::{BuildSettings, CpuKernel};

fn reference(dir: &Path, kernel: CpuKernel) -> std::process::Child {
    let src = fs::read_to_string("cpp-reference/examples/tiny_bvh_optimizer.cpp").unwrap();
    let section = |begin: &str, end: &str| {
        let start = src.find(begin).unwrap();
        &src[start..start + src[start..].find(end).unwrap()]
    };
    // Keep the original scene constants, generator, threaded reduction,
    // baseline, sweep, CSV and cache writes. Omit unused OpenCL sources.
    let mut cpp = String::new();
    for (begin, end) in [
        ("#define C_INT", "#define SKIP_MESSAGEBOXA"),
        ("// Includes, needful things", "tinyocl::Buffer* gpuNodes"),
        ("struct Timer", "// RRS cost"),
        ("uint32_t splitSum", "float RRSTraceTimeCPU"),
        ("void AddMesh", "// BVH quality"),
    ] {
        cpp.push_str(section(begin, end));
    }
    cpp.push_str(
        r#"
template<class T> void emit(T v) {
    if (fwrite(&v,sizeof(v),1,stdout)!=1) std::abort();
}
void rays() {
    uint32_t seed=0x123456;
    emit(tinybvh_rndvec3(seed).x);
    volatile float a=1.0f+0x1p-23f, b=1.0f-0x1p-23f;
    emit(uint32_t(tinybvh_fma(a,b,-1.f)!=0.f));
    emit(uint32_t(RRS_SIZE));
    for(int i=0;i<RRS_SIZE;i++) {
        for(int j=0;j<3;j++) emit(rayset[i].O[j]);
        for(int j=0;j<3;j++) emit(rayset[i].D[j]);
    }
    fflush(stdout);
}
void row(unsigned bins,float sah,float cost) {
    emit(bins); emit(sah); emit(cost);
    for(int i=0;i<8;i++) emit(splitSum[i]);
    fflush(stdout);
}
"#,
    );
    let stage = section("int main()", "#elif STAGE == 2")
        .replace(
            "RepresentativeRays( RAYSET_TYPE );",
            "RepresentativeRays( RAYSET_TYPE ); rays();",
        )
        .replace(
            "baseSAH = bvh.SAHCost();",
            "baseSAH = bvh.SAHCost(); row(0,baseSAH,baseCost);",
        )
        .replace(
            "float RRSpercentage =",
            "row(bins*2 + bvh.hqbvhoddeven,sah,RRScost); float RRSpercentage =",
        );
    cpp.push_str(&stage);
    cpp.push_str("\n#endif\n delete[] rayset; tinybvh::free64(tris); return 0;\n}\n");
    // Route upstream progress messages away from the binary stream.
    let cpp = cpp.replace(
        "struct Timer",
        "#define printf(...) fprintf(stderr, __VA_ARGS__)\nstruct Timer",
    );
    let path = dir.join("sweep.cpp");
    fs::write(&path, cpp).unwrap();
    let exe = dir.join("sweep");
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(kernels::flags(kernel))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference"
            ])
            .arg(path)
            .arg("-o")
            .arg(&exe)
            .status()
            .unwrap()
            .success()
    );
    Command::new(exe)
        .current_dir(dir)
        .stdout(Stdio::piped())
        .stderr(fs::File::create(dir.join("progress.log")).unwrap())
        .spawn()
        .unwrap()
}

#[test]
fn stage_one() {
    let dir = std::env::current_dir()
        .unwrap()
        .join(format!("target/optimizer-sponza-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::create_dir_all(dir.join("testdata/opt_rrs")).unwrap();
    let path = "cpp-reference/testdata/cryteksponza.bin";
    fs::copy(path, dir.join("testdata/cryteksponza.bin")).unwrap();
    let kernel = CpuKernel::native();
    let mut child = reference(&dir, kernel);
    let mut input = BufReader::new(child.stdout.take().unwrap());
    let mut word = || {
        let mut b = [0; 4];
        input.read_exact(&mut b).unwrap();
        u32::from_ne_bytes(b)
    };
    let reverse = word() != scene::random(&mut 0x123456, false)[0].to_bits();
    let fused = word() != 0;
    assert_eq!(word(), 2_000_000);
    let mesh = scene::read(path).unwrap();
    let mut cfg = scene::settings(BuildSettings::default());
    if !matches!(kernel, CpuKernel::Neon | CpuKernel::Avx2) {
        cfg.simd = None;
    }
    let rays = scene::representative(&mesh, cfg, kernel, true, 2_000_000, reverse).unwrap();
    for (i, r) in rays.iter().enumerate() {
        for (k, v) in r.origin.into_iter().chain(r.direction).enumerate() {
            assert_eq!(word(), v.to_bits(), "ray {i} component {k}");
        }
    }
    eprintln!("All {} representative rays matched", rays.len());
    let mut best = (0, f32::INFINITY);
    for bins in std::iter::once(0).chain(16..=255) {
        let tree = scene::build(&mesh, cfg, bins);
        let (mean, _, costs) = scene::trace(&tree, &rays, fused);
        assert_eq!(word(), bins);
        assert_eq!(word(), tree.sah_cost().to_bits(), "SAH step {bins}");
        let expected = word();
        for (i, chunk) in costs.chunks_exact(250_000).enumerate() {
            let sum = chunk
                .iter()
                .fold(0u32, |sum, &v| sum.wrapping_add(v as u32));
            assert_eq!(word(), sum, "RRS step {bins} group {i}");
        }
        assert_eq!(expected, mean.to_bits(), "mean step {bins}");
        if mean < best.1 {
            best = (bins, mean);
        }
        eprintln!("step {bins}, mean {mean}, best {:?}", best);
    }
    assert_eq!(input.read(&mut [0]).unwrap(), 0);
    assert!(child.wait().unwrap().success());
    let output = dir.join("testdata/opt_rrs");
    let cache = output.join("sbvh_cryteksponza_33.5bins.bin");
    assert_eq!(cache.exists(), best.0 != 0);
    if best.0 != 0 {
        let bytes = fs::read(cache).unwrap();
        let loaded = tinybvh_rust::Bvh::load_with_mesh(&bytes, &mesh).unwrap();
        assert_eq!(
            scene::trace(&loaded, &rays, fused).0.to_bits(),
            best.1.to_bits()
        );
    }
    fs::remove_dir_all(dir).unwrap();
}
