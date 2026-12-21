use std::io::Read;
use std::process::Command;

macro_rules! compare {
    ($input:ident,$api:ident,$f:ty,$index:ty) => {{
        use $api::{Bvh, Instance, Ray};
        let tree = Bvh::build(&[[[-2., -3., -4.], [3., 4., 5.], [0., 1., 0.]]]);
        let ray = Ray::new([8., -2., 3.], [-0.5, 0., 1.], 100.);
        let width = size_of::<$f>();
        let active = 39 * width + 4;
        for i in 0..1024 {
            let mut expected = [0; 316];
            $input.read_exact(&mut expected[..active]).unwrap();
            let matrix = std::array::from_fn(|k| {
                <$f>::from_ne_bytes(expected[k * width..(k + 1) * width].try_into().unwrap())
            });
            let mut item = Instance::new(&tree, matrix);
            item.mask = u32::from_ne_bytes(expected[active - 4..active].try_into().unwrap());
            let bytes = item.to_ne_bytes(!(i as $index));
            assert_eq!(bytes.len(), active.next_multiple_of(64));
            if let Some(pos) = bytes[..active]
                .iter()
                .zip(expected)
                .position(|(a, b)| *a != b)
            {
                panic!(
                    "width {width}, transform {i}, byte {pos}: {} vs {}",
                    bytes[pos], expected[pos]
                );
            }
            assert!(bytes[active..].iter().all(|b| *b == 0));
            if i % 8 == 0 {
                continue;
            }
            let local = item.local_ray(&ray);
            for value in local.origin.into_iter().chain(local.direction) {
                let mut word = [0; size_of::<$f>()];
                $input.read_exact(&mut word).unwrap();
                assert_eq!(value.to_ne_bytes(), word, "transform {i}");
            }
        }
    }};
}

#[test]
fn instance_records_and_local_rays() {
    use tinybvh_rust::double;
    let exe = format!("target/transforms-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-ffp-contract=off",
                "-O2",
                "-pthread",
                "-Icpp-reference",
                "tests/transforms.cpp",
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
    let mut input = &output.stdout[..];
    compare!(input, double, f64, u64);
    compare!(input, tinybvh_rust, f32, u32);
    assert!(input.is_empty());
}
