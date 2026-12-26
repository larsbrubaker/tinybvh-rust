#![cfg(feature = "diagnostics")]

#[path = "../examples/dobb_test/render.rs"]
mod render;
#[path = "../examples/dobb_test/report.rs"]
mod report;
#[path = "../examples/dobb_test/scene.rs"]
mod scene;
#[path = "../examples/dobb_test/tile.rs"]
mod tile;
#[path = "../examples/dobb_test/traverse.rs"]
mod traverse;
use std::{
    fs,
    io::{BufReader, Read},
    process::{Command, Stdio},
};
use tinybvh_rust::{Bvh, DobbBvh, DobbOptions};
use traverse::{Layout, Stats};

struct Oracle {
    child: std::process::Child,
    program: std::path::PathBuf,
}
impl Drop for Oracle {
    fn drop(&mut self) {
        // A failed assertion can leave the writer blocked on a full pipe.
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_file(&self.program);
    }
}

fn reference(index: usize, data: &std::path::Path) -> Oracle {
    let program = std::env::current_dir()
        .unwrap()
        .join(format!("target/dobb-sweep-{}", std::process::id()));
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++20",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/dobb_sweep.cpp",
                "-o"
            ])
            .arg(&program)
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&program)
        .arg(index.to_string())
        .arg(data)
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    Oracle {
        child: out,
        program,
    }
}

fn word<const N: usize>(input: &mut impl Read) -> [u8; N] {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes).unwrap();
    bytes
}

#[test]
fn camera_sweep() {
    let full = std::env::var_os("TINYBVH_FULL_DOBB").is_some();
    let data = std::env::var_os("TINYBVH_DOBB_DATA")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "cpp-reference/testdata".into());
    let selected = std::env::var("TINYBVH_DOBB_SCENE").unwrap_or_else(|_| "sponza".to_string());
    let title = scene::title(&selected);
    let index = scene::SCENES
        .iter()
        .position(|s| s.0 == selected)
        .expect("unknown scene");
    let (_, radius, files) = scene::SCENES[index];
    let mesh = scene::load(&data, files).unwrap();
    let mut oracle = reference(index, &data);
    let input = &mut BufReader::new(oracle.child.stdout.take().unwrap());
    let reverse = u32::from_ne_bytes(word(input)) != 0;
    assert_eq!(mesh.len(), u32::from_ne_bytes(word(input)) as usize);
    let cams = scene::cameras(&mesh, radius);
    for (i, c) in cams.iter().enumerate() {
        for (j, v) in c.0.iter().flatten().enumerate() {
            assert_eq!(
                v.to_bits(),
                u32::from_ne_bytes(word(input)),
                "view {i} component {j}"
            );
        }
    }
    let mut tree = Bvh::build(&mesh);
    let (dobb, mut wide) = DobbBvh::from_bvh_with_source_nodes(
        &mut tree,
        DobbOptions {
            force_internal_aabb: true,
            ..Default::default()
        },
    );
    traverse::compress(&mut wide);
    let mut next = || u32::from_ne_bytes(word(input));
    assert_eq!(wide.len(), next() as usize);
    eprintln!("Checking {} compressed MBVH8 nodes", wide.len());
    for (i, n) in wide.iter().enumerate() {
        for (k, v) in n.min.into_iter().chain(n.max).enumerate() {
            assert_eq!(v.to_bits(), next(), "node {i}, bound {k}");
        }
        assert_eq!(n.first_tri, next(), "node {i}, first");
        assert_eq!(n.tri_count, next(), "node {i}, count");
        assert_eq!(n.child_count, next(), "node {i}, child count");
        assert_eq!(
            n.child,
            std::array::from_fn(|_| next()),
            "node {i}, children"
        );
    }
    for (i, &id) in tree.primitive_indices().iter().enumerate() {
        assert_eq!(id, next(), "primitive {i}");
    }
    let mut tables = report::hierarchy(&wide, &dobb);
    for (name, layout) in [
        ("MBVH8", Layout::Wide(&wide, tree.primitive_indices())),
        ("DOBB", Layout::Oriented(&dobb)),
    ] {
        for heat in [false, true] {
            let mut total = [Stats::default(); 3];
            for (i, camera) in cams.iter().enumerate() {
                let view = render::View {
                    layout,
                    camera,
                    mesh: &mesh,
                    reverse,
                    heat,
                };
                if full {
                    let mut tiles = render::tiles();
                    for spp in 1..=8 {
                        let (pixels, stats) = view.frame(&mut tiles, spp, 4);
                        let mut next = || u64::from_ne_bytes(word(input));
                        let expected = std::array::from_fn(|_| Stats {
                            rays: next(),
                            nodes: next(),
                            boxes: next(),
                            triangles: next(),
                        });
                        render::add_stats(&mut total, stats);
                        assert_eq!(stats, expected, "{name} view {i}, heat {heat}, spp {spp}");
                        for (j, pixel) in pixels.into_iter().enumerate() {
                            assert_eq!(
                                pixel,
                                u32::from_ne_bytes(word(input)),
                                "{name} view {i}, heat {heat}, spp {spp}, pixel {j}"
                            );
                        }
                    }
                    eprintln!("Matched {name} view {i}, heat {heat}");
                    continue;
                }
                let first = i * 157 % 400;
                let end = if i == 0 { 400 } else { first + 1 };
                let mut acc = [[0.; 3]; 400];
                for spp in 1..=if i == 0 { 1 } else { 8 } {
                    let mut stats = [Stats::default(); 3];
                    let mut pixels = Vec::new();
                    for tile in first..end {
                        if spp == 1 {
                            acc.fill([0.; 3])
                        }
                        pixels.extend(view.sample(tile, spp, &mut acc, &mut stats));
                    }
                    let mut next = || u64::from_ne_bytes(word(input));
                    let expected = std::array::from_fn(|_| Stats {
                        rays: next(),
                        nodes: next(),
                        boxes: next(),
                        triangles: next(),
                    });
                    render::add_stats(&mut total, stats);
                    assert_eq!(stats, expected, "{name} view {i}, heat {heat}, spp {spp}");
                    for (j, pixel) in pixels.into_iter().enumerate() {
                        assert_eq!(
                            pixel,
                            u32::from_ne_bytes(word(input)),
                            "{name} view {i}, heat {heat}, spp {spp}, pixel {j}"
                        );
                    }
                }
            }
            report::traversal(&mut tables, &format!("{name} BVH, scene: {title}"), total);
        }
    }
    let mut expected = String::new();
    input.read_to_string(&mut expected).unwrap();
    assert_eq!(tables.lines().count(), expected.lines().count());
    for (i, (a, b)) in tables.lines().zip(expected.lines()).enumerate() {
        assert_eq!(a, b, "report line {i}");
    }
    assert_eq!(tables, expected);
    let status = oracle.child.wait().unwrap();
    assert!(status.success(), "{status}");
}
