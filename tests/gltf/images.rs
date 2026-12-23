use super::scene::texture::Texture;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn collect(dir: &Path, files: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        if entry.file_type().unwrap().is_dir() {
            if entry.file_name() != ".git" {
                collect(&path, files);
            }
        } else if let Some(ext) = path.extension() {
            if matches!(
                ext.to_ascii_lowercase().to_str(),
                Some("jpg" | "jpeg" | "png")
            ) {
                files.push(path);
            }
        }
    }
}

#[test]
fn all_pinned_png_and_jpeg_textures() {
    let exe = PathBuf::from(format!("target/scene-images-{}", std::process::id()));
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-O2",
                "-std=c++17",
                "-ffp-contract=off",
                "-Icpp-reference/external",
                "tests/scene_images.cpp",
                "-o"
            ])
            .arg(&exe)
            .status()
            .unwrap()
            .success()
    );
    let mut files = vec![];
    collect(Path::new("cpp-reference"), &mut files);
    files.sort();
    assert_eq!((files.len(), compare(&exe, &files)), (54, 69_239_614));
    let cases = exe.with_extension("cases");
    assert!(Command::new("python3")
        .arg("tests/gltf/png_cases.py")
        .arg(&cases)
        .status()
        .unwrap()
        .success());
    files.clear();
    collect(&cases, &mut files);
    files.sort();
    assert_eq!(
        (files.len(), compare(&exe, &files)),
        (150, 30 * (1 + 6 + 56 + 176 + 399))
    );
    fs::remove_dir_all(cases).unwrap();
    fs::remove_file(exe).unwrap();
}

fn compare(exe: &Path, files: &[PathBuf]) -> usize {
    let mut count = 0;
    for path in files {
        let reference = Command::new(exe).arg(path).output().unwrap();
        assert!(reference.status.success(), "{path:?}");
        let bytes = &reference.stdout;
        let word = |off| u32::from_ne_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
        let (w, h, n) = (word(0), word(4), word(8));
        assert_eq!(bytes.len(), 12 + w * h * n);
        let texture =
            Texture::decode(&fs::read(path).unwrap()).unwrap_or_else(|e| panic!("{path:?}: {e}"));
        assert_eq!((texture.width, texture.height), (w, h), "{path:?}");
        for (i, p) in bytes[12..].chunks_exact(n).enumerate() {
            let expected = match *p {
                [r, g, b] => [b, g, r, 255],
                [r, g, b, a] => [b, g, r, a],
                [v] => [v, v, v, 255],
                [v, a] => [v, v, v, a],
                _ => unreachable!(),
            };
            assert_eq!(
                texture.pixels[i],
                expected,
                "{path:?} pixel ({},{})",
                i % w,
                i / w
            );
        }
        count += w * h;
    }
    count
}
