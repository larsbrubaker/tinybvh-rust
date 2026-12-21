// Read the same unordered, indexed BVH2 cache in Rust and C++.
use std::{fs, process::Command};

macro_rules! snapshot {
    ($tree:expr, $stream:expr) => {{
        let t = &$tree;
        let actual = [
            t.cache_header(),
            t.is_refittable() as u32,
            t.is_rebuildable() as u32,
            t.may_have_holes() as u32,
            t.has_ordered_nodes() as u32,
            t.is_over_aabbs() as u32,
            t.is_over_indices() as u32,
            t.has_opacity_micro_maps() as u32,
        ];
        let expected: [u32; 8] = std::array::from_fn(|_| $stream.next().unwrap());
        assert_eq!(actual, expected, "{}", stringify!($tree));
    }};
}

macro_rules! compare {
    ($api:path, $f:ty, $path:expr, $stream:ident) => {{
        use api::{Bvh, Mbvh, Triangle};
        use $api as api;
        let bytes = fs::read($path).unwrap();
        fs::remove_file($path).unwrap();
        let mesh: Vec<Triangle> = (0..37)
            .map(|i| {
                let x = i as $f;
                [[x, 0., 0.], [x + 0.5, 0., 0.], [x, 1., 0.]]
            })
            .collect();
        let singleton = Bvh::build(&mesh[..1]);
        let spatial = Bvh::build_hq(&mesh);
        macro_rules! width {
            ($m:literal) => {{
                snapshot!(Mbvh::<$m>::from_bvh(&singleton, 0), $stream);
                snapshot!(Mbvh::<$m>::from_bvh(&spatial, 0), $stream);
                let mut tree = Bvh::load(&bytes).unwrap();
                assert!(!tree.has_ordered_nodes());
                snapshot!(tree, $stream);
                tree.set_opacity_micro_maps(&[1; 37], 1);
                let immutable = Mbvh::<$m>::from_bvh(&tree, 0);
                let mut same = $stream.clone();
                snapshot!(immutable, same);
                let slot = api::MbvhSlot::<$m>::convert_from(&mut tree, Default::default());
                snapshot!(slot.wide().unwrap(), $stream);
                snapshot!(slot.binary().unwrap(), $stream);
                assert!(tree.has_ordered_nodes());
                let (wide, binary) = Mbvh::<$m>::load(&bytes).unwrap();
                assert!(binary.has_ordered_nodes());
                snapshot!(wide, $stream);
                assert_eq!(binary.nodes(), tree.nodes());
                assert_eq!(binary.primitive_indices(), tree.primitive_indices());
            }};
        }
        width!(4);
        width!(8);
    }};
}

#[test]
fn mbvh_flags_after_conversion_and_reload() {
    let exe = format!("target/mbvh-flags-{}", std::process::id());
    let single = format!("{exe}.32");
    let double = format!("{exe}.64");
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/mbvh_flags.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&exe)
        .args([&single, &double])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    fs::remove_file(exe).unwrap();
    let (words, rest) = out.stdout.as_chunks::<4>();
    assert!(rest.is_empty());
    let mut stream = words.iter().copied().map(u32::from_ne_bytes);
    compare!(tinybvh_rust, f32, &single, stream);
    compare!(tinybvh_rust::double, f64, &double, stream);
    assert_eq!(stream.next(), None);
}
