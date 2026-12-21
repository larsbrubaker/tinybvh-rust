use super::{compare, fs, Command};
use tinybvh_rust::{Amd4Bvh, Amd8Bvh, CwFormat, Gpu4Bvh, GpuBvh};

macro_rules! wide_bytes {
    ($wide:ident,$ids:expr,$index:ty) => {{
        let mut bytes = ($wide.nodes().len() as $index).to_ne_bytes().to_vec();
        for n in $wide.nodes() {
            for v in n.min {
                bytes.extend(v.to_ne_bytes());
            }
            bytes.extend(n.first_tri.to_ne_bytes());
            for v in n.max {
                bytes.extend(v.to_ne_bytes());
            }
            bytes.extend(n.tri_count.to_ne_bytes());
            for c in n.child {
                bytes.extend(c.to_ne_bytes());
            }
            bytes.extend(n.child_count.to_ne_bytes());
        }
        for id in $ids {
            bytes.extend(id.to_ne_bytes());
        }
        bytes
    }};
}

pub fn check(exe: &str, fmt: CwFormat) {
    let path = format!("{exe}.source");
    let packed = format!("{path}.packed");
    macro_rules! run {
        ($api:path,$w:literal,$index:ty) => {{
            use $api as b;
            let oracle = |layout: &str, op: &str| {
                let output = Command::new(exe)
                    .args([stringify!($w), layout, &path, op])
                    .output()
                    .unwrap();
                assert!(output.status.success(), "{layout} {op} {:?}", output.status);
                output.stdout
            };
            for mode in [
                "soup",
                "indexed",
                "configured",
                "configured_indexed",
                "fit",
                "external",
                "bunny",
            ] {
                if mode == "bunny" && fmt != CwFormat::default() {
                    continue;
                }
                oracle(mode, "save");
                let file = fs::read(&path).unwrap();
                let missing = mode == "external";
                macro_rules! verify {
                    ($name:literal,$load:expr) => {{
                        let result = $load;
                        if missing {
                            assert!(result.is_err());
                        } else {
                            oracle($name, "convert");
                            let mut rust = Vec::new();
                            result.unwrap().save(&mut rust).unwrap();
                            compare(&fs::read(&packed).unwrap(), &rust, $w, $name);
                        }
                    }};
                }
                if fmt == CwFormat::default() {
                    verify!("cpu4", b::CpuBvh::<4>::load(&file));
                    verify!("cpu8", b::CpuBvh::<8>::load(&file));
                    macro_rules! wide {
                        ($m:literal,$name:literal) => {{
                            let result = b::Mbvh::<$m>::load(&file);
                            if missing {
                                assert!(result.is_err());
                            } else {
                                let (wide, source) = result.unwrap();
                                let bytes = wide_bytes!(wide, source.primitive_indices(), $index);
                                let active = b::DynamicMbvh::<$m>::load(&file).unwrap();
                                assert_eq!(active.wide().nodes(), wide.nodes());
                                assert_eq!(active.primitive_indices(), source.primitive_indices());
                                let cpp = oracle($name, "convert");
                                assert_eq!(cpp.len(), bytes.len());
                                for (i, (a, b)) in cpp.iter().zip(bytes).enumerate() {
                                    assert_eq!(*a, b, "{mode} {} byte {i}", $name);
                                }
                            }
                        }};
                    }
                    wide!(4, "wide4");
                    wide!(8, "wide8");
                }
                if $w == 4 {
                    if fmt == CwFormat::default() {
                        let gpu = GpuBvh::load(&file);
                        if missing {
                            assert!(gpu.is_err());
                        } else {
                            let gpu = gpu.unwrap();
                            let cpp = oracle("gpu", "convert");
                            let rust = [gpu.node_bytes(), gpu.vertex_bytes()].concat();
                            assert_eq!(cpp.len(), rust.len());
                            if let Some(i) = cpp.iter().zip(&rust).position(|(a, b)| a != b) {
                                panic!("{mode} GPU byte {i}: {} vs {}", cpp[i], rust[i]);
                            }
                        }
                        verify!("gpu4", Gpu4Bvh::load(&file));
                        verify!("amd", Amd4Bvh::load(&file));
                        verify!("amd8", Amd8Bvh::load(&file));
                    }
                    verify!("cw", fmt.load(&file));
                }
            }
        }};
    }
    if fmt == CwFormat::default() {
        run!(tinybvh_rust::double, 8, u64);
    }
    run!(tinybvh_rust, 4, u32);
    if fmt == CwFormat::default() {
        unordered_wide(exe);
    }
    fs::remove_file(path).unwrap();
    fs::remove_file(packed).unwrap();
}

#[test]
fn binary_conversion_limits() {
    use tinybvh_rust::{Bvh, CpuBvh, Mbvh};
    let triangle = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    for n in [1, 127, 128, 32767, 32768] {
        let mesh = vec![triangle; n];
        let tree = Bvh::build_quick(&mesh);
        assert_eq!(tree.nodes()[0].tri_count as usize, n);
        let mut file = vec![];
        tree.save(&mut file, true).unwrap();
        assert_eq!(GpuBvh::load(&file).is_ok(), n <= 127);
        assert_eq!(Gpu4Bvh::load(&file).is_ok(), n <= 32767);
        assert!(CpuBvh::<3>::load(&file).is_err());
        assert!(Mbvh::<3>::load(&file).is_err());
        file.pop();
        assert!(GpuBvh::load(&file).is_err());
        assert!(CpuBvh::<4>::load(&file).is_err());
        assert!(Mbvh::<8>::load(&file).is_err());
        assert!(CwFormat::default().load(&file).is_err());
    }
}

// C++ MBVH::Load compacts an unordered source before collapsing it.
fn unordered_wide(exe: &str) {
    use tinybvh_rust::{Bvh, Mbvh};
    let mesh: Vec<_> = (0..8192u32)
        .map(|i| {
            let x = ((i * 59) % 101) as f32;
            let y = ((i * 17) % 179) as f32;
            let z = (i % 7) as f32;
            [[x, y, z], [x + 1., y, z], [x, y + 1., z]]
        })
        .collect();
    let binary = Bvh::build_bonsai(&mesh, 1, false);
    assert!(!binary.has_ordered_nodes());
    let mut bytes = Vec::new();
    binary.save(&mut bytes, true).unwrap();
    let path = format!("{exe}.bonsai");
    fs::write(&path, &bytes).unwrap();
    fn check<const M: usize>(exe: &str, path: &str, bytes: &[u8]) {
        let cpp = Command::new(exe)
            .args(["4", &format!("wide{M}"), path, "convert"])
            .output()
            .unwrap();
        assert!(cpp.status.success());
        let (wide, source) = Mbvh::<M>::load(bytes).unwrap();
        assert!(source.has_ordered_nodes());
        let rust = wide_bytes!(wide, source.primitive_indices(), u32);
        assert_eq!(rust.len(), cpp.stdout.len());
        if let Some(i) = rust.iter().zip(&cpp.stdout).position(|(a, b)| a != b) {
            panic!(
                "MBVH{M} Bonsai byte {i} C++ {} Rust {}",
                cpp.stdout[i], rust[i]
            );
        }
    }
    check::<4>(exe, &path, &bytes);
    check::<8>(exe, &path, &bytes);
    let packed = format!("{path}.packed");
    assert!(Command::new(exe)
        .args(["4", "gpu4", &path, "convert"])
        .status()
        .unwrap()
        .success());
    let mut converted = Vec::new();
    Gpu4Bvh::load(&bytes).unwrap().save(&mut converted).unwrap();
    compare(&fs::read(&packed).unwrap(), &converted, 4, "gpu4");
    fs::remove_file(packed).unwrap();
    fs::remove_file(path).unwrap();
}
