// Geometry and companion file names from the optimizer's scene table.
use std::{
    fs, io,
    path::{Path, PathBuf},
};
use tinybvh_rust::Triangle;

const BISTRO: &str = "bistro_ext_part1.bin";

pub fn companion(path: &Path) -> Option<PathBuf> {
    let stem = if path.file_name()? == BISTRO {
        "bistro".as_ref()
    } else {
        path.file_stem()?
    };
    let mut name = stem.to_os_string();
    name.push(".hploc");
    Some(path.parent()?.join("hploc").join(name))
}

pub fn load(path: &str) -> io::Result<(Vec<Triangle>, Vec<u8>)> {
    let path = Path::new(path);
    let mut records = fs::read(path)?;
    let mut mesh = super::scene::parse(&records)?;
    records.drain(..4);
    if path.file_name().is_some_and(|name| name == BISTRO) {
        let extra = fs::read(path.with_file_name("bistro_ext_part2.bin"))?;
        mesh.append(&mut super::scene::parse(&extra)?);
        records.extend_from_slice(&extra[4..]);
    }
    // AddMesh transforms xyz and retains the fourth word (packed color).
    for (dst, xyz) in records
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .zip(mesh.iter().flatten())
    {
        for (field, value) in dst.as_chunks_mut::<4>().0.iter_mut().zip(xyz) {
            field.copy_from_slice(&value.to_ne_bytes());
        }
    }
    Ok((mesh, records))
}

#[test]
fn companion_paths() {
    for (name, stem) in [
        (BISTRO, "bistro"),
        ("cryteksponza.bin", "cryteksponza"),
        ("living_rotated.bin", "living_rotated"),
    ] {
        assert_eq!(
            companion(&Path::new("testdata").join(name)).unwrap(),
            Path::new("testdata/hploc").join(format!("{stem}.hploc"))
        );
    }
}
