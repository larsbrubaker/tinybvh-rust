use std::{fs, process::Command};
const SUZANNE: &str = "cpp-reference/testdata/suzanne.bin";
fn corpus() -> Vec<u8> {
    let mut state = 0x12345678u32;
    let mut bytes = 320u32.to_le_bytes().to_vec();
    for i in 0..320 {
        let [x, y, z] = std::array::from_fn(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as f32 / 16.
        });
        let t = if i % 13 == 0 {
            [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]
        } else {
            [
                [x, y, z],
                [x + if i % 5 == 0 { 10. } else { 1. }, y, z + 1.],
                [x, y + 2., z],
            ]
        };
        for v in t {
            for x in v.into_iter().chain([0.]) {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    bytes
}
fn oracle(mesh: &[u8]) -> Vec<u8> {
    let src = fs::read_to_string("cpp-reference/tools/bvhopt.cpp").unwrap();
    let part = |a: &str, b: &str| {
        let tail = &src[src.find(a).unwrap()..];
        &tail[..tail.find(b).unwrap()]
    };
    let mut code = String::new();
    for (a, b) in [
        ("static bool LoadMesh(", "static void GenerateRays("),
        ("enum WideTargetId", "// the measured round gate"),
        ("struct GeometryIssues", "static void ReportGeometry("),
        ("struct CandidateInfo", "struct WideSettings"),
    ] {
        code.push_str(part(a, b));
    }
    code.push_str("struct Optimizer {\n");
    code.push_str(part("struct Ref\n", "struct Settings\n"));
    code.push_str("};\n");
    code.push_str(part("static Optimizer::Ref RecoverRef(", "// ray sampling"));
    let build = part(
        "const CandidateInfo& cand = g_candidate[candidate];",
        "if (!cand.binned && metric",
    );
    let exe = format!("target/bvhopt-prepare-{}", std::process::id());
    let mut headers = Vec::new();
    let mut compiler = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    for (key, body) in [("CANDIDATES", code.as_str()), ("BUILD_LAMBDA", build)] {
        let path = format!("{exe}-{key}.inc");
        fs::write(&path, body).unwrap();
        compiler.arg(format!(
            "-D{key}=\"{}\"",
            fs::canonicalize(&path).unwrap().display()
        ));
        headers.push(path);
    }
    assert!(compiler
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-Icpp-reference",
            "tests/bvhopt_candidates.cpp",
            "-o",
            &exe
        ])
        .status()
        .unwrap()
        .success());
    let input = format!("{exe}.bin");
    let out = format!("{exe}.out");
    fs::write(&input, mesh).unwrap();
    assert!(Command::new(&exe)
        .args([&input, SUZANNE, &out])
        .status()
        .unwrap()
        .success());
    let bytes = fs::read(&out).unwrap();
    for f in headers.into_iter().chain([input, out, exe]) {
        fs::remove_file(f).unwrap();
    }
    bytes
}
#[path = "../examples/bvhopt.rs"]
mod tool;
use tool::candidates::{run, Prepared, Search};

fn check(mut bytes: &[u8], trees: &[Prepared]) -> usize {
    let start = bytes.len();
    for t in trees {
        macro_rules! word {
            ($x:expr) => {{
                let x = $x.to_ne_bytes();
                let (expected, rest) = bytes.split_at(x.len());
                assert_eq!(
                    x,
                    expected,
                    "{} {} offset {}",
                    t.name,
                    stringify!($x),
                    start - bytes.len()
                );
                bytes = rest;
            }};
        }
        word!((t.name.len() as u32));
        assert!(bytes.starts_with(t.name.as_bytes()));
        bytes = &bytes[t.name.len()..];
        word!(t.sah);
        word!(t.epo);
        word!(t.gain);
        word!(t.final_sah);
        word!(t.final_epo);
        word!((t.nodes.len() as u32));
        word!((t.refs.len() as u32));
        for (i, n) in t.nodes.iter().enumerate() {
            if i == 1 && t.gain == 0. {
                continue;
            }
            for v in n.min.into_iter().chain(n.max) {
                word!(v);
            }
            word!(n.left_first);
            word!(n.tri_count);
        }
        for r in &t.refs {
            for v in r.min.into_iter().chain(r.max) {
                word!(v);
            }
            word!(r.prim);
            word!((r.clipped as u32));
        }
    }
    start - bytes.len()
}
#[test]
fn prepare() {
    let small = corpus();
    let bytes = oracle(&small);
    assert_eq!(&bytes[..4], &53u32.to_ne_bytes());
    let mut data = &bytes[4..];
    let real = fs::read(SUZANNE).unwrap();
    for (input, count, limit, explode, no_splits, filtered, prepass) in [
        (&small, 53, 0, true, false, false, false),
        (&small, 6, 4, false, false, true, false),
        (&small, 2, 3, true, true, false, true),
        (&small, 2, 0, false, false, false, true),
        (&real, 2, 0, true, false, false, false),
        (&real, 2, 0, true, false, false, true),
        (&small, 6, 0, true, false, false, true),
    ] {
        let mesh = tool::load(input).unwrap();
        let filter = tool::geometry::audit(&mesh, filtered);
        let search = Search {
            count,
            threads: 1,
            prepass,
            no_splits,
            explode,
        };
        let trees = run(&mesh, &filter, limit, search, |t| t);
        let used = check(data, &trees);
        if prepass && !no_splits {
            assert!(trees.iter().any(|t| t.gain > 0.));
        }
        if count > 2 {
            let parallel = run(
                &mesh,
                &filter,
                limit,
                Search {
                    threads: 4,
                    ..search
                },
                |t| t,
            );
            assert_eq!(check(data, &parallel), used);
        }
        data = &data[used..];
    }
    assert!(data.is_empty());
}

// A rebuild must read the same vertices that the initial indexed build
// used. Upstream's direct lookup into verts skips the keep-list mapping.
#[test]
fn filtered_rebuild_matches_dense_input() {
    let mesh = tool::load(&corpus()).unwrap();
    let filter = tool::geometry::audit(&mesh, true);
    assert!(!filter.keep.is_empty());
    let dense: Vec<_> = filter.keep.iter().map(|&p| mesh[p as usize]).collect();
    let search = Search {
        prepass: true,
        explode: false,
        ..Default::default()
    };
    let indexed = run(&mesh, &filter, 0, search, |t| t);
    let compact = run(&dense, &Default::default(), 0, search, |t| t);
    assert!(indexed.iter().any(|t| t.gain > 0.));
    for (a, b) in indexed.iter().zip(compact) {
        assert_eq!(a.gain.to_bits(), b.gain.to_bits());
        assert_eq!(a.final_epo.to_bits(), b.final_epo.to_bits());
        assert_eq!(a.nodes, b.nodes);
        assert_eq!(a.refs.len(), b.refs.len());
        for (x, y) in a.refs.iter().zip(b.refs) {
            assert_eq!(x.prim, y.prim);
            assert_eq!(x.min.map(f32::to_bits), y.min.map(f32::to_bits));
            assert_eq!(x.max.map(f32::to_bits), y.max.map(f32::to_bits));
        }
    }
}
