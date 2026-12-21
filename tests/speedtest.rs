#[path = "../examples/speedtest/scene.rs"]
mod scene;
use std::{
    fs,
    io::{BufReader, Read},
    process::{Command, Stdio},
};
use tinybvh_rust::BuildSettings;

#[test]
fn sponza_refit_and_primary_batch() {
    let src = fs::read_to_string("cpp-reference/examples/tiny_bvh_speedtest.cpp").unwrap();
    let defs = &src[src.find("#define SCRWIDTH").unwrap()..src.find("// GPU ray tracing").unwrap()];
    let view = &src
        [src.find("// setup view pyramid").unwrap()..src.find("// generate primary rays").unwrap()];
    let (_, batch) = src.split_once("// generate primary rays").unwrap();
    let (batch, _) = batch.split_once("//  T I N Y _ B V H   P E R F").unwrap();
    let tile = &batch[batch
        .find("for (int ty = 0; ty < SCRHEIGHT / 4; ty++)")
        .unwrap()..];
    let tile = tile.trim().strip_suffix('}').unwrap();
    let base = format!("target/speedtest-{}", std::process::id());
    let camera = format!("{base}.inc");
    fs::write(&camera, format!("{defs}\n{view}\n{tile}")).unwrap();
    let include = format!(
        "-DSPEEDTEST_CAMERA=\"{}\"",
        fs::canonicalize(&camera).unwrap().display()
    );
    let status = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-Icpp-reference",
            &include,
            "tests/speedtest.cpp",
            "-o",
            &base,
        ])
        .status()
        .unwrap();
    fs::remove_file(camera).unwrap();
    assert!(status.success());
    let mut child = Command::new(&base).stdout(Stdio::piped()).spawn().unwrap();
    let mut input = BufReader::new(child.stdout.take().unwrap());
    let mut word = || {
        let mut buf = [0; 4];
        input.read_exact(&mut buf).unwrap();
        u32::from_ne_bytes(buf)
    };
    let mesh = scene::sponza();
    let cfg = BuildSettings {
        simd: None,
        threads: 1,
        ..Default::default()
    };
    let (tree, stats) = scene::refits(&mesh, cfg);
    for (_, _, sah) in stats {
        assert_eq!(word(), sah.to_bits());
    }
    assert_eq!(word(), 480 * 320 * 16);
    assert_eq!(word(), 480 * 320 * 2);
    let mut small = vec![];
    for (i, r) in scene::primary().enumerate() {
        for v in r.direction {
            assert_eq!(word(), v.to_bits(), "ray {i}");
        }
        if i % 8 == 0 {
            small.push(r);
        }
    }
    let costs = tree.intersect_batch(&mut small, 4);
    for (i, r) in small.iter().enumerate() {
        for value in [
            costs[i] as u32,
            r.hit.t.to_bits(),
            r.hit.u.to_bits(),
            r.hit.v.to_bits(),
            r.hit.prim,
        ] {
            assert_eq!(word(), value, "small ray {i}");
        }
    }
    scene::double_precision(&mesh, &small, 4, |name, sah, _, rays, costs| {
        let mut data = [0; 8];
        input.read_exact(&mut data).unwrap();
        assert_eq!(u64::from_ne_bytes(data), sah.to_bits(), "{name} SAH");
        for (i, (r, cost)) in rays.iter().zip(costs).enumerate() {
            let mut data = [0; 4];
            input.read_exact(&mut data).unwrap();
            assert_eq!(i32::from_ne_bytes(data), *cost, "{name} cost {i}");
            for value in [
                r.hit.t.to_bits(),
                r.hit.u.to_bits(),
                r.hit.v.to_bits(),
                r.hit.prim,
            ] {
                let mut data = [0; 8];
                input.read_exact(&mut data).unwrap();
                assert_eq!(u64::from_ne_bytes(data), value, "{name} record {i}");
            }
        }
    });
    assert_eq!(input.read(&mut [0]).unwrap(), 0);
    let status = child.wait().unwrap();
    fs::remove_file(base).unwrap();
    assert!(status.success());
}
