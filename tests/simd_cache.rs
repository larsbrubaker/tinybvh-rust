#[path = "support/cache_fields.rs"]
mod cache_fields;
use std::{fs, path::Path, process::Command};
use tinybvh_rust::{
    c_api::{Layout, Quality, SingleHandle},
    BonsaiOptions, BonsaiTopTree, BuildSettings, Bvh, SimdBuildOptions, SimdBuilder, Triangle,
    VertexSlice,
};

fn compare(cpp: &[u8], rust: &[u8], label: &str) {
    let (base, size) = cache_fields::compare(cpp, rust, 4, label);
    assert_eq!(&cpp[..base], &rust[..base], "{label}");
    // ownsGeometry is initialized by the constructor and restored by Load.
    assert_eq!(cpp[base + 216], rust[base + 216], "{label} ownership");
    let payload = base + size;
    if let Some(i) = (payload..cpp.len()).find(|&i| cpp[i] != rust[i]) {
        panic!(
            "{label} byte {} of payload C++ {} Rust {}",
            i - payload,
            cpp[i],
            rust[i]
        );
    }
}

fn check(
    dir: &Path,
    builder: SimdBuilder,
    mesh: &[Triangle],
    layout: usize,
    mode: usize,
    direct: bool,
    threaded: bool,
) {
    let force = threaded != (layout >= 2);
    let indexed = layout & 1 != 0;
    let strided = layout & 2 != 0;
    let label = format!(
        "n={} layout={layout} mode={mode} direct={direct} force={force} threaded={threaded}",
        mesh.len()
    );
    let run = |reload: bool| {
        let status = Command::new(dir.join("oracle"))
            .current_dir(dir)
            .args(
                [
                    mesh.len(),
                    mode,
                    layout,
                    force as usize,
                    threaded as usize,
                    direct as usize,
                    reload as usize,
                ]
                .map(|v| v.to_string()),
            )
            .status()
            .unwrap();
        assert!(status.success(), "{label} {status}");
    };
    run(false);
    let opts = SimdBuildOptions {
        builder,
        bonsai: (!matches!(mode, 0 | 3 | 4)).then_some(BonsaiOptions {
            grid_prims: 64,
            prune_factor: 0.125,
            top_tree: [
                BonsaiTopTree::Binned,
                BonsaiTopTree::FullSweep,
                BonsaiTopTree::Hploc,
                BonsaiTopTree::Cheapest,
            ][(mode + 2 * usize::from(threaded)) % 4],
        }),
        presplit_factor: (mode >= 3).then_some(0.375),
        presplit_post_pass: !threaded,
        spatial_splits: matches!(mode, 2 | 4 | 5),
        keep_splitting: force,
        threads: usize::from(!threaded),
    };
    let settings = BuildSettings {
        simd: Some(builder),
        binned_bvh: opts.bonsai.is_none(),
        bonsai: opts.bonsai.unwrap_or_default(),
        presplit_factor: opts.presplit_factor,
        presplit_post_pass: opts.presplit_post_pass,
        use_spatial_splits: opts.spatial_splits,
        keep_splitting: force,
        threads: opts.threads,
        ..Default::default()
    };
    let vertices = mesh.as_flattened();
    let faces: Vec<_> = (0..mesh.len() as u32)
        .map(|i| [3 * i + 1, 3 * i + 2, 3 * i])
        .collect();
    let records: Vec<_> = vertices
        .iter()
        .flat_map(|&[x, y, z]| {
            [x, y, z, 0., 123., 123., 123., 123.]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
        })
        .collect();
    let view = VertexSlice::new(&records, vertices.len(), 32).unwrap();
    let mut tree = match (direct, strided, indexed) {
        (true, true, _) => Bvh::build_simd_strided(view, indexed.then_some(&faces), opts),
        (true, false, true) => Bvh::build_simd_indexed(vertices, &faces, opts),
        (true, false, false) => Bvh::build_simd(mesh, opts),
        (false, true, _) => {
            Bvh::build_strided_configured(view, indexed.then_some(&faces), settings)
        }
        (false, false, true) => Bvh::build_indexed_configured(vertices, &faces, settings),
        (false, false, false) => Bvh::build_configured(mesh, settings),
    };
    if mesh.len() >= 50000 {
        tree.compact_with_threads(opts.threads);
    }
    let cpp = fs::read(dir.join("cpp")).unwrap();
    let mut rust = Vec::new();
    let external = indexed && (matches!(mode, 3 | 6) || (mode == 4 && direct));
    tree.save(&mut rust, !external).unwrap();
    compare(&cpp, &rust, &label);
    fs::write(dir.join("rust"), &rust).unwrap();
    run(true);
    let mut padded = faces.clone();
    let loaded = if external {
        let count = u32::from_ne_bytes(cpp[4..8].try_into().unwrap()) as usize;
        assert!(count > faces.len() && count <= faces.len() * 2, "{label}");
        padded.extend(faces.iter().rev().take(count - faces.len()));
        assert!(Bvh::load_indexed(&cpp, vertices, &faces).is_err());
        if strided {
            Bvh::load_strided(&cpp, view, Some(&padded)).unwrap()
        } else {
            Bvh::load_indexed(&cpp, vertices, &padded).unwrap()
        }
    } else {
        Bvh::load(&cpp).unwrap()
    };
    let mut image = Vec::new();
    loaded.save(&mut image, true).unwrap();
    let embedded = fs::read(dir.join("loaded")).unwrap();
    compare(&embedded, &image, &format!("{label} reload"));
    let mut handle = SingleHandle::new(Layout::Bvh as i32).unwrap();
    if builder == SimdBuilder::Avx {
        handle.set_kernel(tinybvh_rust::CpuKernel::Avx2);
    }
    handle
        .load_bytes("cpp", if external { &embedded } else { &cpp }, None)
        .unwrap();
    handle.build(&mesh[..17], Quality::Default).unwrap();
    compare(
        &fs::read(dir.join("rebuilt")).unwrap(),
        &handle.save_bytes().unwrap(),
        &format!("{label} rebuild"),
    );
}

#[test]
fn native_simd_cache_exchange() {
    let Some(builder) = SimdBuilder::native() else {
        return;
    };
    let root = std::env::temp_dir().join(format!("simd-cache-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let mut cmd = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    if builder == SimdBuilder::Avx {
        cmd.arg("-mavx");
    }
    assert!(cmd
        .args([
            "-std=c++17",
            "-O2",
            "-pthread",
            "-ffp-contract=off",
            "-Icpp-reference",
            "tests/simd_cache.cpp",
            "-o"
        ])
        .arg(root.join("oracle"))
        .status()
        .unwrap()
        .success());
    let input = fs::read("cpp-reference/testdata/bunny.bin").unwrap();
    let mut mesh: Vec<Triangle> = input[4..]
        .as_chunks::<48>()
        .0
        .iter()
        .map(|t| {
            std::array::from_fn(|i| {
                std::array::from_fn(|k| {
                    let start = 16 * i + 4 * k;
                    f32::from_le_bytes(t[start..start + 4].try_into().unwrap())
                })
            })
        })
        .collect();
    assert_eq!(mesh.len(), 69630);
    write_mesh(&root, &mesh);
    for mode in [0, 1, 2, 3] {
        check(&root, builder, &mesh, 0, mode, true, true);
    }
    mesh.truncate(1025);
    for i in (0..mesh.len()).step_by(13) {
        mesh[i][1][0] += 10.;
    }
    write_mesh(&root, &mesh);
    for mode in 0..7 {
        for layout in 0..4 {
            for direct in [true, false] {
                for threaded in [false, true] {
                    check(&root, builder, &mesh, layout, mode, direct, threaded);
                }
            }
        }
    }
    fs::remove_dir_all(root).unwrap();
}

fn write_mesh(root: &Path, mesh: &[Triangle]) {
    fs::write(
        root.join("mesh"),
        mesh.as_flattened()
            .as_flattened()
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
}
