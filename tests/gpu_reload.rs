use std::{fs, process::Command};
use tinybvh_rust::{Amd4Bvh, Amd8Bvh, Bvh, CwBvh, Gpu4Bvh, Triangle};

#[test]
fn native_reload_preserves_upload_state() {
    let dir = std::path::PathBuf::from(format!("target/gpu-reload-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let exe = dir.canonicalize().unwrap().join("oracle");
    let mesh: Vec<Triangle> = (0..37)
        .map(|i| {
            let x = (i % 7) as f32;
            let y = (i / 7) as f32;
            let z = (i % 3) as f32;
            [[x, y, z], [x + 0.75, y, z], [x, y + 0.75, z + 0.25]]
        })
        .collect();
    let save = |n, name| {
        let mut bytes = Vec::new();
        Bvh::build_with_threads(&mesh[..n], 1)
            .save(&mut bytes, true)
            .unwrap();
        fs::write(dir.join(name), &bytes).unwrap();
        bytes
    };
    let initial = save(17, "initial");
    let binary = save(37, "binary");
    for precomputed in [false, true] {
        let mut cc = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
        if precomputed {
            cc.arg("-DCWBVH_COMPRESSED_TRIS");
        }
        assert!(cc
            .args([
                "-std=c++17",
                "-pthread",
                "-O2",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/gpu_reload.cpp",
                "-o"
            ])
            .arg(&exe)
            .status()
            .unwrap()
            .success());
        let out = Command::new(&exe).current_dir(&dir).output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let (words, rest) = out.stdout.as_chunks::<4>();
        assert!(rest.is_empty());
        let mut stream = words.iter().copied().map(u32::from_ne_bytes);
        let receiver = || {
            let mut tree = Bvh::load(&initial).unwrap();
            tree.set_opacity_micro_maps(&[0; 37 * 2], 7);
            tree
        };
        macro_rules! check {
            ($name:literal,$make:expr,$($blocks:ident),+) => {{
                let mut tree=$make;
                let native=fs::read(dir.join($name)).unwrap();
                for (bytes,count,change) in [
                    (&native,17,None),(&binary,37,None),(&native,37,None),(&initial,17,None),
                    (&native,37,Some(0)),(&native,17,Some(4)),(&native,37,None)
                ]{
                    if let Some(n)=change { tree.set_opacity_micro_maps(&[0;74], n); }
                    let ok=tree.reload(bytes,count).is_ok();
                    assert_eq!(ok as u32,stream.next().unwrap(),$name);
                    assert_eq!(tree.has_opacity_micro_maps() as u32,stream.next().unwrap());
                    let mut saved=Vec::new();
                    tree.save(&mut saved).unwrap();
                    assert_eq!(u32::from_ne_bytes(saved[4..8].try_into().unwrap()),stream.next().unwrap());
                    // BVHBase::opmapN follows both three-component bounds.
                    assert_eq!(u32::from_ne_bytes(saved[188..192].try_into().unwrap()),stream.next().unwrap(),$name);
                    $(for block in tree.$blocks(){
                        let expected:[u32;4]=std::array::from_fn(|_|stream.next().unwrap());
                        assert_eq!(*block,expected,$name);
                    })+
                }
                let mut before=Vec::new();
                tree.save(&mut before).unwrap();
                for n in [0,4,7,native.len()-1] {
                    assert!(tree.reload(&native[..n],37).is_err());
                    let mut after=Vec::new();
                    tree.save(&mut after).unwrap();
                    assert_eq!(before,after);
                }
            }};
        }
        check!("gpu4", Gpu4Bvh::from_bvh(&receiver()), blocks);
        check!("box32", Amd4Bvh::from_bvh(&mut receiver(), 1), blocks);
        check!("gfx12", Amd8Bvh::from_bvh(&mut receiver(), 1), blocks);
        check!(
            "cw",
            if precomputed {
                CwBvh::from_bvh_precomputed(&mut receiver(), 1)
            } else {
                CwBvh::from_bvh(&mut receiver(), 1)
            },
            node_blocks,
            triangle_blocks
        );
        assert_eq!(stream.next(), None);
    }
    fs::remove_dir_all(dir).unwrap();
}
