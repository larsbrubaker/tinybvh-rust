use std::{fs, process::Command};
const MESH: &str = "cpp-reference/testdata/suzanne.bin";
fn oracle() -> Vec<u8> {
    let base = format!("target/bvhopt-cal-{}", std::process::id());
    let header = format!("{base}.inc");
    let output = format!("{base}.bin");
    let src = fs::read_to_string("cpp-reference/tools/bvhopt.cpp").unwrap();
    let mut code = String::new();
    for (start, end) in [
        ("struct SampleRNG", "// TreeDepth:"),
        ("struct RaySet", "// CountPassTests:"),
        ("static void CountBinarySteps(", "// per-layout plumbing"),
        ("struct CostFit", "static void ReportCostFit"),
        (
            "static const uint32_t CAL_BUCKETS",
            "template <typename T, int M> static CostFit FitWideCostModel",
        ),
        (
            "static bool FitsGPULayout( tinybvh::BVH& bvh );",
            "static CostFit CalibrateCostModel",
        ),
        (
            "static bool FitsGPULayout( tinybvh::BVH& bvh )\n{",
            "// The BVH_GPU target:",
        ),
    ] {
        let part = &src[src.find(start).unwrap()..];
        code.push_str(&part[..part.find(end).unwrap()]);
    }
    fs::write(&header, code).unwrap();
    let include = format!(
        "-DCALIBRATION=\"{}\"",
        fs::canonicalize(&header).unwrap().display()
    );
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                &include,
                "tests/bvhopt_calibration.cpp",
                "-o",
                &base
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(Command::new(&base)
        .args([MESH, &output])
        .status()
        .unwrap()
        .success());
    let bytes = fs::read(&output).unwrap();
    for f in [base, header, output] {
        fs::remove_file(f).unwrap();
    }
    bytes
}
#[path = "../examples/bvhopt.rs"]
mod tool;
use tool::calibration::{
    self,
    fit::{self, Fit, Point},
};
struct Read<'a>(&'a [u8]);
impl Read<'_> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let (head, tail) = self.0.split_first_chunk::<N>().unwrap();
        self.0 = tail;
        *head
    }
    fn word(&mut self) -> u32 {
        u32::from_ne_bytes(self.take())
    }
    fn value(&mut self) -> f64 {
        f64::from_ne_bytes(self.take())
    }
    fn fit(&mut self, f: &Fit) {
        assert_eq!(self.word() as usize, f.points);
        assert_eq!(self.word() as usize, f.groups);
        assert_eq!(self.word(), 1f32.to_bits());
        assert_eq!(self.word(), f.intersection.to_bits());
        for (i, x) in [
            f.r2,
            f.pooled,
            f.corr,
            f.residual,
            f.noise,
            f.with_size,
            f.per_mb,
            f.per_node,
            f.per_prim,
        ]
        .into_iter()
        .enumerate()
        {
            let expected = self.value();
            assert_eq!(
                expected.to_bits(),
                x.to_bits(),
                "field {i}, expected {expected}, got {x}, {f:?}"
            );
        }
        assert_eq!(self.word() != 0, f.reason.is_none());
        let n = self.word() as usize;
        let (why, tail) = self.0.split_at(n);
        self.0 = tail;
        assert_eq!(std::str::from_utf8(why).unwrap(), f.reason.unwrap_or("ok"));
    }
}
#[test]
fn calibration() {
    let bytes = oracle();
    let mut data = Read(&bytes);
    let mesh = tool::load(&fs::read(MESH).unwrap()).unwrap();
    let tree = tool::build(&mesh);
    let (reverse, fused) = (data.word() != 0, data.word() != 0);
    let mut rays = Vec::new();
    tool::generate(
        &tree,
        24576,
        0x12345678u32 ^ 0x9e3779b9,
        false,
        reverse,
        fused,
        |r, _, _| rays.push(r),
    );
    let buckets = calibration::split(&tree, &rays, fused, 4000);
    assert_eq!(data.word() as usize, buckets.len());
    assert_eq!(buckets.len(), 4);
    for bucket in &buckets {
        assert_eq!(data.word() as usize, bucket.len());
        for &(o, d) in bucket {
            for x in o.into_iter().chain(d) {
                assert_eq!(data.word(), x.to_bits());
            }
        }
    }
    for gpu in [false, true] {
        let mut tick = 0;
        let result = calibration::binary(&mesh, &buckets, gpu, 5, false, |tree, rays| {
            let k = tick;
            tick += 1;
            if k < 32 {
                let expected = f32::from_bits(data.word());
                let actual = tree.trace(rays);
                assert_eq!(
                    expected.to_bits(),
                    actual.to_bits(),
                    "gpu {gpu} tree {} bucket {} expected {expected} got {actual}",
                    k / 4,
                    k % 4
                );
            }
            100. + f64::from((k * 223 + 7) % 503) / 16.
        });
        data.fit(&result);
        assert_eq!(tick, data.word());
        assert_eq!(tick, 320);
    }
    let mut reasons = std::collections::HashSet::new();
    for _ in 0..15 {
        let n = data.word();
        let groups = data.word() as usize;
        let points: Vec<_> = (0..n)
            .map(|_| Point {
                bucket: data.word() as usize,
                nodes: data.value(),
                prims: data.value(),
                ns: data.value(),
                error: data.value(),
                mb: data.value(),
                leaves: data.value(),
            })
            .collect();
        let f = fit::solve(&points, groups);
        data.fit(&f);
        reasons.insert(f.reason);
    }
    assert_eq!(reasons.len(), 8, "{reasons:?}");
    assert!(data.0.is_empty());
}

#[test]
fn equal_distances_move_to_last_band_and_small_buckets_drop() {
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    let tree = tool::build(&mesh);
    let hit = ([0.25, 0.25, -1.], [0., 0., 1.]);
    let miss = ([2., 2., -1.], [0., 0., 1.]);
    let mut rays = vec![hit; 4000];
    rays.push(miss);
    let split = calibration::split(&tree, &rays, false, 4000);
    assert_eq!(split, vec![vec![hit; 4000]]);
    assert!(calibration::split(&tree, &[miss], false, 1).is_empty());
    let failed = calibration::binary(&mesh, &split, false, 5, false, |_, _| {
        panic!("no timing for one bucket")
    });
    assert_eq!(
        failed.reason,
        Some("the ray set does not split into usable buckets")
    );
    assert_eq!(failed.intersection, 2.);
}
