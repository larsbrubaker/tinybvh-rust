use super::{Bin, Float, Fragment, Geometry, Grid, Index, Node, Vec3};
use std::process::Command;

fn take<const N: usize>(input: &mut &[u8]) -> [u8; N] {
    let (n, rest) = input.split_first_chunk().unwrap();
    *input = rest;
    *n
}

fn point(input: &mut &[u8]) -> Vec3 {
    std::array::from_fn(|_| Float::from_ne_bytes(take(input)))
}

#[test]
fn spatial_clip_matches_every_bin() {
    // The source package contains no upstream C++ or oracle executables.
    // Keep the analytic plane-boundary case runnable in an unpacked crate.
    let triangle = [[-1., 0., 0.], [1., 0., 0.], [-1., 2., 0.]];
    let mesh = [triangle];
    let geometry = Geometry::Soup(&mesh);
    let fragment = Fragment {
        bounds: geometry.fragment(0),
        id: 0,
        clipped: false,
    };
    let grid = Grid::new(
        Node {
            min: [-1.; 3],
            max: [(2. * 0.9999f32) as Float - 1.; 3],
            ..Node::default()
        },
        0,
        2,
    );
    let mut bins = [Bin::<false>::empty(); 2];
    grid.insert(fragment, geometry, &mut bins);
    assert_eq!(bins[0].bounds.min, [-1., 0., 0.]);
    assert_eq!(bins[0].bounds.max, [0., 2., 0.]);
    assert_eq!(bins[1].bounds.min, [0., 0., 0.]);
    assert_eq!(bins[1].bounds.max, [1., 1., 0.]);
    if std::path::Path::new(".cargo_vcs_info.json").is_file()
        && !std::path::Path::new("tests/hq_clip.cpp").exists()
    {
        return;
    }
    compare_cpp();
}

fn compare_cpp() {
    let width = size_of::<Float>();
    let exe = format!("target/hq-clip-{}-{width}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-fno-access-control",
                "-Icpp-reference",
                "tests/hq_clip.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let output = Command::new(&exe).arg(width.to_string()).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(output.status.success());
    let mut input = &output.stdout[..];
    let mut cases = 0;
    let mut clipped_cases = 0;
    while !input.is_empty() {
        let axis = u32::from_ne_bytes(take(&mut input)) as usize;
        let count = u32::from_ne_bytes(take(&mut input)) as usize;
        let step = Float::from_ne_bytes(take(&mut input));
        let clipped = u32::from_ne_bytes(take(&mut input)) != 0;
        let mesh = [std::array::from_fn(|_| point(&mut input))];
        let bounds = Node {
            min: point(&mut input),
            max: point(&mut input),
            ..Node::default()
        };
        // Set the grid width so hand-picked cases hit integer planes exactly.
        let grid = Grid::new(
            Node {
                min: [-4.; 3],
                max: [if step == 1. {
                    (8. * 0.9999f32) as Float - 4.
                } else {
                    4.
                }; 3],
                ..Node::default()
            },
            axis,
            count,
        );
        assert_eq!(grid.step.to_bits(), step.to_bits());
        let mut bins = vec![Bin::<false>::empty(); count];
        grid.insert(
            Fragment {
                bounds,
                id: 0,
                clipped,
            },
            Geometry::Soup(&mesh),
            &mut bins,
        );
        for (i, bin) in bins.iter().enumerate() {
            let counts: [usize; 2] =
                std::array::from_fn(|_| Index::from_ne_bytes(take(&mut input)) as usize);
            assert_eq!([bin.enter, bin.exit], counts, "case {cases}, bin {i}");
            for actual in [bin.bounds.min, bin.bounds.max] {
                assert_eq!(
                    actual.map(Float::to_bits),
                    point(&mut input).map(Float::to_bits),
                    "case {cases}, axis {axis}, bin {i}/{count}, clipped {clipped}, mesh {mesh:?}"
                );
            }
        }
        cases += 1;
        clipped_cases += usize::from(clipped);
    }
    assert_eq!(cases - clipped_cases, 3 * 512);
    assert_eq!(clipped_cases, 3009);
}
