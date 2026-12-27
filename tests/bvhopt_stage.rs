use std::{fs, process::Command};
const SUZANNE: &str = "cpp-reference/testdata/suzanne.bin";
fn oracle() -> Vec<u8> {
    let src = fs::read_to_string("cpp-reference/tools/bvhopt.cpp").unwrap();
    let part = |a: &str, b: &str| {
        let tail = &src[src.find(a).unwrap()..];
        &tail[..tail.find(b).unwrap()]
    };
    let exe = format!("target/bvhopt-stage-{}", std::process::id());
    let path = format!("{exe}.inc");
    fs::write(
        &path,
        [
            part("static const uint32_t MAX_TREELET", "// PropagateHeight:"),
            part("void Optimizer::PropagateHeight(", "// reinsertion\n"),
            part(
                "void Optimizer::OptExTreeletSweep(",
                "// OptExRebuildSubtrees:",
            ),
            part("float Optimizer::OptExPrimAreaSum(", "// OptExCombined:"),
            part(
                "void DensityField::BeginBuild(",
                "void Optimizer::Progress(",
            ),
            part("static Optimizer::Ref RecoverRef(", "// ray sampling"),
            part("struct GeometryIssues", "static void ReportGeometry("),
            part("struct PrePass", "struct WideSettings"),
            part("static bool LoadMesh(", "static void GenerateRays("),
        ]
        .concat(),
    )
    .unwrap();
    let input = format!("{exe}.bin");
    fs::write(&input, mesh::corpus()).unwrap();
    let out = format!("{exe}.out");
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .arg(format!(
                "-DFIELD=\"{}\"",
                fs::canonicalize(&path).unwrap().display()
            ))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/bvhopt_stage.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(Command::new(&exe)
        .args([&input, SUZANNE, &out])
        .status()
        .unwrap()
        .success());
    let result = fs::read(&out).unwrap();
    for file in [input, path, out, exe] {
        fs::remove_file(file).unwrap();
    }
    result
}
#[path = "common/bvhopt_mesh.rs"]
mod mesh;
#[path = "../examples/bvhopt.rs"]
mod tool;
use tinybvh_rust::{Node, SahCosts};
use tool::candidates::{
    stage::{Options, Stage},
    Reference,
};
struct Reader<'a>(&'a [u8]);
impl Reader<'_> {
    fn word(&mut self) -> u32 {
        let (head, rest) = self.0.split_first_chunk().unwrap();
        self.0 = rest;
        u32::from_ne_bytes(*head)
    }
    fn vec(&mut self) -> [f32; 3] {
        std::array::from_fn(|_| f32::from_bits(self.word()))
    }
}
#[test]
fn stage() {
    let data = oracle();
    let mut input = Reader(&data);
    let small = tool::load(&mesh::corpus()).unwrap();
    let real = tool::load(&fs::read(SUZANNE).unwrap()).unwrap();
    let mut wins = [0; 2];
    for (case, (mesh, filtered, guide, explode)) in [
        (&small, false, 0., true),
        (&small, false, 1., true),
        (&small, true, 0.5, false),
        (&small, true, 0.5, true),
        (&small, false, 1., true),
        (&real, false, 0.5, true),
        (&small, false, 0.5, false),
        (&small, false, 0.5, true),
    ]
    .into_iter()
    .enumerate()
    {
        let filter = tool::geometry::audit(mesh, filtered);
        let count = input.word();
        let slots = input.word();
        let nodes: Vec<_> = (0..count)
            .map(|_| Node {
                min: input.vec(),
                max: input.vec(),
                left_first: input.word(),
                tri_count: input.word(),
            })
            .collect();
        let refs: Vec<_> = (0..slots)
            .map(|_| Reference {
                min: input.vec(),
                max: input.vec(),
                prim: input.word(),
                clipped: true,
            })
            .collect();
        let mut tree = Stage::prepare(
            &nodes,
            &refs,
            mesh,
            &filter,
            Options {
                guide,
                resolution: 12,
                max_depth: 16,
                explode,
                costs: SahCosts {
                    intersection: 1.75,
                    traversal: 0.875,
                },
            },
        )
        .unwrap();
        assert_eq!(tree.prim_area.to_bits(), input.word(), "case {case} area");
        assert_eq!(tree.lambda.to_bits(), input.word(), "case {case} lambda");
        assert_eq!(
            tree.repairs,
            [input.word(), input.word()],
            "case {case} repairs"
        );
        if case >= 6 {
            assert!(tree.repairs[0] > 0);
        }
        if case == 7 {
            assert!(tree.repairs[1] > 0);
        }
        for pass in 0..3 {
            if pass != 0 {
                let (tiny, large, agglom) = if case == 5 { (4, 5, 0) } else { (6, 8, 12) };
                let [dp, cluster] = tree.sweep(
                    tiny,
                    large,
                    agglom,
                    if pass == 1 { 2. } else { 0. },
                    0x12345678,
                );
                wins[0] += dp;
                wins[1] += cluster;
            }
            assert_eq!(tree.nodes.len(), input.word() as usize, "case {case} slots");
            assert_eq!(tree.order.len(), input.word() as usize);
            for (i, &id) in tree.order.iter().enumerate() {
                assert_eq!(id, input.word(), "case {case} order {i}");
            }
            for (i, (n, m)) in tree.nodes.iter().zip(&tree.info).enumerate() {
                assert_eq!(
                    n.min.map(f32::to_bits),
                    input.vec().map(f32::to_bits),
                    "case {case} min {i}"
                );
                assert_eq!(
                    n.max.map(f32::to_bits),
                    input.vec().map(f32::to_bits),
                    "case {case} max {i}"
                );
                for (name, value) in [
                    ("parent", n.parent),
                    ("left", n.left),
                    ("right", n.right),
                    ("first", n.first_tri),
                    ("count", n.tri_count),
                    ("cost", m.cost.to_bits()),
                    ("own", m.own.to_bits()),
                    ("refs", m.refs),
                    ("height", m.height),
                    ("depth", m.depth),
                ] {
                    assert_eq!(value, input.word(), "case {case} node {i} {name}");
                }
                if n.is_leaf() && explode {
                    assert_eq!(n.tri_count, 1);
                }
            }
            let mut seen = vec![false; tree.nodes.len()];
            let mut stack = vec![0usize];
            while let Some(i) = stack.pop() {
                assert!(!std::mem::replace(&mut seen[i], true));
                let n = tree.nodes[i];
                if !n.is_leaf() {
                    for child in [n.left as usize, n.right as usize] {
                        assert_eq!(tree.nodes[child].parent, i as u32);
                        assert_eq!(tree.info[child].depth, tree.info[i].depth + 1);
                        stack.push(child);
                    }
                }
            }
            assert_eq!(tree.info[0].refs, slots);
            if case <= 1 || case >= 6 {
                assert!(tree.info[0].height <= 16);
            }
            if case == 4 {
                assert!(seen[1]);
            }
        }
    }
    assert!(wins.iter().all(|&n| n > 0), "{wins:?}");
    assert!(input.0.is_empty());
}
