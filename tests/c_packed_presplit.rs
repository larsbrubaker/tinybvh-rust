use std::{fs, path::Path, process::Command};
use tinybvh_rust::{c_api::*, CpuKernel};

fn inspect(source: &mut &[u8], actual: Info, label: &str) {
    let (record, rest) = source.split_at(size_of::<Info>());
    *source = rest;
    let word = |i: usize| u64::from_ne_bytes(record[i..i + 8].try_into().unwrap());
    assert_eq!(actual.layout.to_ne_bytes(), record[..4], "{label}");
    assert_eq!(actual.flags.to_ne_bytes(), record[4..8], "{label}");
    for (i, n) in [actual.prim_count, actual.index_count, actual.node_count]
        .into_iter()
        .enumerate()
    {
        assert_eq!(n, word(8 + i * 8), "{label} count {i}");
    }
    for (i, v) in actual
        .aabb_min
        .into_iter()
        .chain(actual.aabb_max)
        .enumerate()
    {
        assert_eq!(v.to_bits(), word(32 + i * 8), "{label} bound {i}");
    }
}

fn check_cpu<const M: usize>(image: &[u8], declared: u32) {
    let mut tree = tinybvh_rust::CpuBvh::<M>::load(image).unwrap();
    assert_eq!(tree.source_count(), 19);
    assert_eq!(tree.reference_count(), declared as usize);
    tree.reload(image, declared).unwrap();
    assert!(tree.reload(image, 19).is_err());
    assert_eq!(tree.source_count(), 19);
}

fn check_invalid_ids(image: &[u8], declared: u32) {
    // CWBVH stores three float4 blocks per triangle after the node stream.
    let nodes = u32::from_ne_bytes(image[220..224].try_into().unwrap());
    let start = 8 + 848 + nodes as usize * 16;
    for replacement in [0, declared] {
        let mut bad = image.to_vec();
        for tri in bad[start..].chunks_exact_mut(48) {
            if tri[44..] == 1u32.to_ne_bytes() {
                tri[44..].copy_from_slice(&replacement.to_ne_bytes());
            }
        }
        assert_ne!(bad, image);
        let mut tree = SingleHandle::new(Layout::Cw as i32).unwrap();
        tree.load_bytes("packed", image, None).unwrap();
        let original = tree.save_bytes().unwrap();
        assert!(tree.load_bytes("packed", &bad, None).is_err());
        assert_eq!(tree.save_bytes().unwrap(), original);
    }
}

// A reused f32 CPU leaf can contain bytes from a former interior node
// after its 40 live words. Follow the actual links to skip only this padding.
fn compare_payload(layout: i32, cpp: &[u8], rust: &[u8], label: &str) {
    let mut padding = vec![false; cpp.len()];
    if layout == Layout::Cpu4 as i32 || layout == Layout::Cpu8 as i32 {
        let lanes = if layout == Layout::Cpu4 as i32 { 4 } else { 8 };
        let mut stack = vec![0];
        while let Some(node) = stack.pop() {
            let start = node + 24 * lanes;
            for word in cpp[start..start + 4 * lanes].chunks_exact(4) {
                let child = u32::from_ne_bytes(word.try_into().unwrap());
                if child >> 31 != 0 {
                    continue;
                }
                let offset = (child as usize & 0x1fff_ffff) * 64;
                assert!(offset > node);
                if child >> 30 != 0 {
                    padding[offset + 160..offset + 192].fill(true);
                } else {
                    stack.push(offset);
                }
            }
        }
    }
    assert_eq!(cpp.len(), rust.len(), "{label}");
    if let Some(i) = (0..cpp.len()).find(|&i| !padding[i] && cpp[i] != rust[i]) {
        panic!(
            "{label} payload byte {i} Rust {} vs C++ {}",
            rust[i], cpp[i]
        );
    }
}

fn cases(dir: &Path, mut records: Option<&mut &[u8]>) {
    macro_rules! compare {
        ($handle:ident,$layout:ident,$float:ty,$index:ty) => {{
            let layout = Layout::$layout as i32;
            let w = size_of::<$index>();
            let mesh: Vec<_> = (0..19)
                .map(|i| {
                    let x = (2 * i) as $float;
                    [[x, 0., 0.], [x + 1.5, 0., 0.], [x, 1., 0.]]
                })
                .collect();
            let f: Vec<[$index; 3]> = (0..19)
                .rev()
                .map(|i| [3 * i, 3 * i + 1, 3 * i + 2])
                .collect();
            for mode in 0..64 {
                let label = format!("{} mode {mode}", stringify!($layout));
                let mut settings = Settings {
                    flags: BUILD_PRESPLIT,
                    presplit_factor: 1.5,
                    // More expensive traversal keeps duplicate IDs together
                    // so the postpass removes references inside each leaf.
                    c_trav: if mode & 16 == 0 { 1. } else { 4. },
                    ..Default::default()
                };
                if mode & 2 != 0 {
                    settings.flags |= BUILD_FULL_SWEEP;
                }
                if mode & 4 != 0 {
                    settings.flags |= BUILD_PRESPLIT_POST_PASS;
                }
                let mut h = $handle::new(layout).unwrap();
                h.set_kernel(CpuKernel::Scalar);
                h.set_settings(settings).unwrap();
                if mode & 1 != 0 {
                    h.build_indexed(mesh.as_flattened(), &f, Quality::Default)
                        .unwrap();
                } else {
                    h.build(&mesh, Quality::Default).unwrap();
                }
                if mode & 32 != 0 {
                    h.optimize(1).unwrap();
                }
                if mode & 8 != 0 {
                    settings.flags &= !BUILD_PRESPLIT;
                    h.set_settings(settings).unwrap();
                }
                let saved = h.save_bytes().unwrap();
                let Some(input) = records.as_deref_mut() else {
                    fs::write(dir.join(format!("rust-{layout}-{mode}")), saved).unwrap();
                    continue;
                };
                let info = h.info().unwrap();
                inspect(input, info, &label);
                assert!(info.prim_count > 19);
                let cpp = fs::read(dir.join(format!("cpp-{layout}-{mode}"))).unwrap();
                let declared = info.prim_count as u32;
                if layout == Layout::Cpu4 as i32 {
                    check_cpu::<4>(&cpp, declared);
                } else if layout == Layout::Cpu8 as i32 {
                    check_cpu::<8>(&cpp, declared);
                } else if layout == Layout::Cw as i32 {
                    if mode == 20 {
                        let blocks = u32::from_ne_bytes(cpp[844..848].try_into().unwrap());
                        assert!(blocks / 3 < declared);
                    }
                    check_invalid_ids(&cpp, declared);
                }
                let start = 4 + w;
                let obj = if w == 8 {
                    1000
                } else if layout == Layout::Cw as i32 {
                    848
                } else {
                    832
                };
                assert_eq!(saved[..start], cpp[..start], "{label} prefix");
                let count = start + 120 + 3 * w;
                assert_eq!(
                    saved[count..count + 2 * w],
                    cpp[count..count + 2 * w],
                    "{label} counts"
                );
                let data = start + obj;
                compare_payload(layout, &cpp[data..], &saved[data..], &label);
                for image in [&cpp, &saved] {
                    let mut copy = $handle::new(layout).unwrap();
                    copy.load_bytes("packed", image, None)
                        .unwrap_or_else(|e| panic!("{label}: {e:?}"));
                    inspect(input, copy.info().unwrap(), &label);
                    let again = copy.save_bytes().unwrap();
                    assert_eq!(again[..start], cpp[..start], "{label} resave");
                    assert_eq!(again[data..], image[data..], "{label} resave payload");
                }
            }
        }};
    }
    compare!(DoubleHandle, Cpu4Double, f64, u64);
    compare!(SingleHandle, Cpu4, f32, u32);
    compare!(SingleHandle, Cpu8, f32, u32);
    compare!(SingleHandle, Gpu4, f32, u32);
    compare!(SingleHandle, Amd4, f32, u32);
    compare!(SingleHandle, Amd8, f32, u32);
    compare!(SingleHandle, Cw, f32, u32);
}

#[test]
fn packed_presplit_exchange() {
    let dir = Path::new("target").join(format!("packed-presplit-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    // Keep the producer and consumer on the same case matrix even if
    // the checkout changes while the rest of the suite is running.
    let source = dir.join("reference.cpp");
    fs::write(&source, include_bytes!("c_packed_presplit.cpp")).unwrap();
    let exe = dir.join("reference");
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-DTINYBVH_NO_SIMD",
                "-Icpp-reference",
                "cpp-reference/tiny_bvh_c.cpp",
            ])
            .arg(source)
            .arg("-o")
            .arg(&exe)
            .status()
            .unwrap()
            .success()
    );
    cases(&dir, None);
    let out = Command::new(exe.canonicalize().unwrap())
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut records = out.stdout.as_slice();
    cases(&dir, Some(&mut records));
    assert!(records.is_empty());
    fs::remove_dir_all(dir).unwrap();
}
