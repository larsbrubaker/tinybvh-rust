use std::process::Command;
use tinybvh_rust::DobbLut;

#[test]
fn rotation_for_basis() {
    let exe = format!("target/dobb-basis-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/dobb_basis.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let output = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(output.status.success());
    let lut = DobbLut::get();
    let cells = lut.azimuth_angles.len();
    let (records, rest) = output.stdout.as_chunks::<37>();
    assert!(rest.is_empty());
    assert_eq!(records.len(), 2 * cells + 8 * 17 * 32 + lut.rotations.len());
    for (i, record) in records.iter().enumerate() {
        let basis = std::array::from_fn(|col| {
            std::array::from_fn(|row| {
                let offset = 4 * (col * 3 + row);
                f32::from_ne_bytes(record[offset..offset + 4].try_into().unwrap())
            })
        });
        let rotation = lut.rotation_for_basis(basis);
        assert_eq!(rotation, record[36], "basis {i} {basis:?}");
        assert!((rotation as usize) < lut.rotations.len());
        if i < cells {
            assert_eq!(rotation, lut.azimuth_angles[i], "cell center {i}");
        }
    }
}
