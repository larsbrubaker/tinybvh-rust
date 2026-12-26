use std::{fs, process::Command};

// Field offsets are for the native 64-bit ABI. The oracle gets its
// offsets from the actual C++ objects before reading their saved images.
fn compare(expected: &mut &[u8], bytes: &[u8], w: usize, binary: bool, layout: &str, stage: &str) {
    let obj = &bytes[4 + w..];
    let resolution = 120 + 5 * w + 16 + 6 * w;
    let (n, rest) = expected.split_at(4);
    assert_eq!(
        &obj[resolution..resolution + 4],
        n,
        "{layout} width {w} {stage} opmapN"
    );
    *expected = rest;
    for (field, at) in [("threadedBuild", 8 + w), ("lQuads", 120 + 5 * w)] {
        let (value, rest) = expected.split_first().unwrap();
        assert_eq!(obj[at], *value, "{layout} width {w} {stage} {field}");
        *expected = rest;
    }
    if binary {
        let verts = if w == 4 { 192 } else { 240 };
        let (owned, rest) = expected.split_first().unwrap();
        assert_eq!(
            obj[verts + 8 + 2 * w + 8],
            *owned,
            "{layout} width {w} {stage} ownsGeometry"
        );
        *expected = rest;
    }
}

fn native_image<'a>(expected: &mut &'a [u8]) -> &'a [u8] {
    let (count, rest) = expected.split_at(4);
    let (image, rest) = rest.split_at(u32::from_ne_bytes(count.try_into().unwrap()) as usize);
    *expected = rest;
    image
}

macro_rules! packed {
    ($expected:expr, $w:expr, $source:ident, $binary:expr, $ty:ty, $build:expr) => {{
        let build = $build;
        let save = |tree: &$ty, stage, expected: &mut &[u8]| {
            let mut bytes = Vec::new();
            tree.save(&mut bytes).unwrap();
            compare(expected, &bytes, $w, false, stringify!($ty), stage);
            bytes
        };
        let mut src = $source(8);
        let mut receiver = $source(3);
        let bytes = save(&build(&mut src), "conversion", $expected);
        save(&<$ty>::load(&bytes).unwrap(), "static load", $expected);
        let mut dst = build(&mut receiver);
        dst.reload(&bytes, 37).unwrap();
        save(&dst, "replacement", $expected);
        let image = native_image($expected);
        let mut replacement = <$ty>::load(&bytes).unwrap();
        save(
            &<$ty>::load(image).unwrap(),
            "native static load",
            $expected,
        );
        replacement.reload(image, 37).unwrap();
        save(&replacement, "native replacement", $expected);
        for binary in $binary {
            save(
                &<$ty>::load(binary).unwrap(),
                "binary conversion",
                $expected,
            );
        }
    }};
}

#[test]
fn mapped_cache_header_fields() {
    let dir = std::path::PathBuf::from(format!("target/cache-maps-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let exe = dir.canonicalize().unwrap().join("oracle");
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-pthread",
                "-O1",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/cache_maps.cpp",
                "-o"
            ])
            .arg(&exe)
            .status()
            .unwrap()
            .success()
    );
    let output = Command::new(&exe).current_dir(&dir).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    fs::remove_dir_all(dir).unwrap();
    let mut expected = output.stdout.as_slice();
    macro_rules! check {
        ($api:path, $float:ty, $($gpu:ident => $make:expr),*) => {{
            use $api as b;
            let w = size_of::<$float>();
            let mesh: Vec<b::Triangle> = (0..37).map(|i| {
                let x = (i*2) as $float;
                [[x,0.,0.],[x+1.,0.,0.],[x,1.,0.]]
            }).collect();
            let maps = [0; 74];
            let source = |n| {
                let mut tree = b::Bvh::build_with_threads(&mesh, 1);
                tree.set_opacity_micro_maps(&maps, n);
                tree
            };
            let save = |tree: &b::Bvh<'_>| {
                let mut bytes = Vec::new();
                tree.save(&mut bytes, true).unwrap();
                bytes
            };
            let binary = save(&source(8));
            compare(&mut expected, &binary, w, true, "BVH2", "build");
            let fresh = b::Bvh::load(&binary).unwrap();
            compare(&mut expected, &save(&fresh), w, true, "BVH2", "static load");
            let mut slot = b::BvhSlot::default();
            slot.set_opacity_micro_maps(&maps, 3);
            // Both Rust storage modes correspond to the same embedded Load.
            let mut owned = expected;
            slot.reload_owned(&binary).unwrap();
            compare(&mut owned, &save(slot.tree().unwrap()), w, true, "BVH2", "owned");
            slot.reload(&binary).unwrap();
            compare(&mut expected, &save(slot.tree().unwrap()), w, true, "BVH2", "borrowed");
            slot.reload_with_mesh(&binary, &mesh).unwrap();
            compare(&mut expected, &save(slot.tree().unwrap()), w, true, "BVH2", "external");
            let alternate = native_image(&mut expected);
            let loaded = b::Bvh::load(alternate).unwrap();
            compare(&mut expected, &save(&loaded), w, true, "BVH2", "native static load");
            let mut replacement = b::BvhSlot::default();
            replacement.reload_owned(alternate).unwrap();
            compare(&mut expected, &save(replacement.tree().unwrap()), w, true, "BVH2", "native replacement");
            packed!(&mut expected, w, source, [&binary[..], alternate], b::CpuBvh<4>, |tree| b::CpuBvh::<4>::from_bvh(tree, 1));
            packed!(&mut expected, w, source, [&binary[..], alternate], b::CpuBvh<8>, |tree| b::CpuBvh::<8>::from_bvh(tree, 1));
            $(packed!(&mut expected, w, source, [&binary[..], alternate], b::$gpu, $make);)*
        }};
    }
    check!(tinybvh_rust, f32,
        Gpu4Bvh => |tree:&mut tinybvh_rust::Bvh<'_>| tinybvh_rust::Gpu4Bvh::from_bvh(tree),
        Amd4Bvh => |tree| tinybvh_rust::Amd4Bvh::from_bvh(tree, 1),
        Amd8Bvh => |tree| tinybvh_rust::Amd8Bvh::from_bvh(tree, 1),
        CwBvh => |tree| tinybvh_rust::CwBvh::from_bvh(tree, 1)
    );
    check!(tinybvh_rust::double, f64,);
    assert!(expected.is_empty());
}
