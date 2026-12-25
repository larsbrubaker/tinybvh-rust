use std::process::Command;
use tinybvh_rust::{c_api::*, CpuKernel};

#[path = "support/kernels.rs"]
#[allow(dead_code)]
mod kernels;

#[path = "support/c_cache_alloc.rs"]
mod cache_alloc;
#[path = "support/c_depth.rs"]
mod depth;
#[path = "support/c_gpu_convert.rs"]
mod gpu_convert;
#[path = "support/c_packed_alloc.rs"]
mod packed_alloc;
#[path = "support/c_cache_transition.rs"]
mod transition;
#[path = "support/c_wide_convert.rs"]
mod wide_convert;

fn oracle(kernel: CpuKernel, dir: &std::path::Path, prefix: &str, transitions: bool) -> Vec<u8> {
    let exe = format!(
        "target/c-external-cache-{transitions}-{}",
        std::process::id()
    );
    let obj = format!("{exe}.o");
    assert!(
        Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args(cfg!(debug_assertions).then_some("-DWIDE_DEBUG"))
            .args([
                "-std=c11",
                "-pthread",
                "-O2",
                "-ffp-contract=off",
                "-Icpp-reference",
                "-c",
                "tests/c_external_cache.c",
                "-o",
                &obj
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(kernels::flags(kernel))
            .args([
                "-std=c++17",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "cpp-reference/tiny_bvh_c.cpp",
                &obj,
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(std::fs::canonicalize(&exe).unwrap())
        .current_dir(dir)
        .arg(prefix)
        .args(transitions.then_some("transitions"))
        .output()
        .unwrap();

    std::fs::remove_file(obj).unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

#[path = "support/c_settings.rs"]
#[allow(dead_code)]
mod settings;

fn take<const N: usize>(input: &mut &[u8]) -> [u8; N] {
    let (a, b) = input.split_first_chunk().unwrap();
    *input = b;
    *a
}
fn info(input: &mut &[u8], actual: Info) {
    for v in [actual.layout, actual.flags] {
        assert_eq!(v, u32::from_ne_bytes(take(input)));
    }
    for v in [actual.prim_count, actual.index_count, actual.node_count] {
        assert_eq!(v, u64::from_ne_bytes(take(input)));
    }
    for v in actual.aabb_min.into_iter().chain(actual.aabb_max) {
        assert_eq!(v.to_ne_bytes(), take(input));
    }
}
#[repr(align(16))]
struct Aligned([u8; 144]);

macro_rules! cases {
    ($input:expr,$prefix:ident,$disk:ident,$custom:ident,$handle:ident,$view:ident,$geometry:ident,$layout:ident,$ray:path,$float:ty,$index:ty,$stride:expr) => {{
        let input = &mut $input;
        let mut data = Aligned([0; 144]);
        let positions: [[$float; 3]; 6] = [
            [0.; 3],
            [0., 1., 0.],
            [1., 0., 0.],
            [2., 0., 0.],
            [3., 0., 0.],
            [2., 1., 0.],
        ];
        for (buf, p) in data.0.chunks_mut($stride).zip(positions) {
            for (v, x) in buf.chunks_mut(size_of::<$float>()).zip(p) {
                v.copy_from_slice(&x.to_ne_bytes())
            }
        }
        let faces: [[$index; 3]; 2] = [[0, 1, 2], [3, 4, 5]];
        for indexed in [false, true] {
            let n = u32::from_ne_bytes(take(input)) as usize;
            let (image, rest) = input.split_at(n);
            *input = rest;
            cache_alloc::requests!(
                input, image, $prefix, $handle, $view, $layout, $geometry, data, indexed, faces,
                $disk
            );
            let payload = 6 * ($stride + usize::from(indexed) * size_of::<$index>());
            let header = if $stride == 24 { 476 } else { 408 };
            let end = n - payload - 8;
            for base in [129u32, 256] {
                let mut extended = image.to_vec();
                let at = 4 + 6 * size_of::<$index>() + 124;
                extended[at..at + 4].copy_from_slice(&base.to_ne_bytes());
                extended[at + 4] = u8::from(base == 256);
                let mut h = if $custom {
                    $handle::new_with_allocator(
                        Layout::$layout as i32,
                        &tinybvh_rust::BvhContext::serial(),
                        std::sync::Arc::new(cache_alloc::Pool::new(0)),
                    )
                } else {
                    $handle::new(Layout::$layout as i32)
                }
                .unwrap();
                if $disk {
                    std::fs::write($prefix, &extended).unwrap();
                    h.load($prefix, None).unwrap();
                } else {
                    h.load_bytes($prefix, &extended, None).unwrap();
                }
                for stage in 0..2 {
                    info(input, h.info().unwrap());
                    let s = h.get_settings().unwrap();
                    settings::snapshot(input, s);
                    let saved = h.save_bytes().unwrap();
                    assert_eq!(&saved[at..at + 5], &extended[at..at + 5]);
                    let mut r = <$ray>::new([0.25, 0.5, -1.], [0., 0., 1.], 10.);
                    assert_eq!(
                        h.intersect(&mut r).unwrap(),
                        i32::from_ne_bytes(take(input))
                    );
                    for v in [r.hit.t, r.hit.u, r.hit.v] {
                        assert_eq!(v.to_ne_bytes(), take(input));
                    }
                    assert_eq!(r.hit.prim.to_ne_bytes(), take(input));
                    if stage == 0 {
                        assert_eq!(
                            h.set_settings(s).unwrap_err() as i32,
                            i32::from_ne_bytes(take(input))
                        );
                        let replacement = $geometry {
                            vertices: Some(&data.0),
                            vertex_count: 6,
                            prim_count: 2,
                            indices: indexed.then_some(&faces),
                            ..Default::default()
                        };
                        // Don't execute the out-of-bounds C++ spatial build.
                        // A rejected Rust build must leave the image unchanged.
                        assert_eq!(
                            h.build_strided(replacement, Quality::High),
                            Err(Code::InvalidArgument)
                        );
                        assert_eq!(h.save_bytes().unwrap(), saved);
                        h.build_strided(replacement, Quality::Default).unwrap();
                    }
                }
            }
            let mut empty = image.to_vec();
            empty[end..end + 4].fill(0);
            let ids = end - 2 * size_of::<$index>();
            let lengths = [
                n,
                n - 1,
                end + 8,
                end + 4,
                end,
                header,
                header + 1,
                end - 1,
                ids,
                ids - 1,
            ];
            let normal = lengths.map(|len| (&image[..len], false));
            let missing = [1, 4, 7, 8].map(|size| (&empty[..end + size], true));
            for (image, zero_count) in normal.into_iter().chain(missing) {
                let len = image.len();
                if $disk {
                    std::fs::write($prefix, &image[..len]).unwrap();
                }
                for mode in 0..5 {
                    if zero_count && mode != 3 {
                        continue;
                    }
                    if len < end && mode == 0 {
                        continue;
                    }
                    if !zero_count && mode == 3 && len != n && len > end {
                        continue;
                    }
                    let mut h = if $custom {
                        $handle::new_with_allocator(
                            Layout::$layout as i32,
                            &tinybvh_rust::BvhContext::serial(),
                            std::sync::Arc::new(cache_alloc::Pool::new(0)),
                        )
                    } else {
                        $handle::new(Layout::$layout as i32)
                    }
                    .unwrap();
                    h.set_settings(Settings {
                        flags: 0,
                        c_int: 4.,
                        ..Default::default()
                    })
                    .unwrap();
                    let mut g = $geometry {
                        vertices: Some(&data.0),
                        vertex_count: 6,
                        prim_count: 1,
                        ..Default::default()
                    };
                    h.build_strided(g, Quality::Default).unwrap();
                    g.prim_count = if matches!(mode, 1 | 4) { 1 } else { 2 };
                    g.indices = (indexed ^ matches!(mode, 2 | 4)).then_some(&faces);
                    let geometry = (mode != 3).then_some(g);
                    let result = if $disk {
                        h.load($prefix, geometry)
                    } else {
                        h.load_bytes($prefix, &image[..len], geometry)
                    };
                    let status = result.err().unwrap_or(Code::Success);
                    let label = format!(
                        "{} indexed={indexed} missing={} zero={zero_count} mode={mode} disk={}",
                        stringify!($layout),
                        n - len,
                        $disk
                    );
                    assert_eq!(status as i32, i32::from_ne_bytes(take(input)), "{label}");
                    if status != Code::Success {
                        let end = input.iter().position(|b| *b == 0).unwrap();
                        assert_eq!(last_error_bytes(), &input[..end], "{label}");
                        *input = &input[end + 1..];
                    }
                    let state = h.info().unwrap();
                    // A wrong count fails before replacement. A wrong
                    // index kind or missing geometry clears the old tree.
                    let expected = match mode {
                        1 | 4 => 1,
                        2 => 0,
                        3 if len != n => 0,
                        _ => 2,
                    };
                    assert_eq!(state.prim_count, expected, "{label}");
                    info(input, state);
                    settings::snapshot(input, h.get_settings().unwrap());
                    if state.prim_count > 0 {
                        let mut r = <$ray>::new([0.25, 0.5, -1.], [0., 0., 1.], 10.);
                        assert_eq!(
                            h.intersect(&mut r).unwrap(),
                            i32::from_ne_bytes(take(input)),
                            "{label}"
                        );
                        for v in [r.hit.t, r.hit.u, r.hit.v] {
                            assert_eq!(v.to_ne_bytes(), take(input), "{label}")
                        }
                        assert_eq!(r.hit.prim.to_ne_bytes(), take(input), "{label}");
                    }
                }
            }
        }
    }};
}

#[test]
fn caller_geometry_overrides_cache_trailer() {
    let dir = std::env::temp_dir().join(format!("external-cache-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("prefix");
    let prefix = path.to_str().unwrap();
    depth::write(&dir);
    let data = oracle(CpuKernel::native(), &dir, prefix, false);
    let mut remaining = &data[..];
    wide_convert::direct(&mut remaining, prefix);
    let mut disk_data = remaining;
    wide_convert::compare(&mut remaining, prefix, false);
    wide_convert::compare(&mut disk_data, prefix, true);
    assert_eq!(remaining.len(), disk_data.len());
    for (disk, custom) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut bytes = remaining;
        gpu_convert::compare(&mut bytes, prefix, disk);
        packed_alloc::compare(&mut bytes, prefix, disk);
        cases!(
            bytes,
            prefix,
            disk,
            custom,
            SingleHandle,
            SingleBuffer,
            SingleGeometry,
            Bvh,
            tinybvh_rust::Ray,
            f32,
            u32,
            16
        );
        cases!(
            bytes,
            prefix,
            disk,
            custom,
            DoubleHandle,
            DoubleBuffer,
            DoubleGeometry,
            Double,
            tinybvh_rust::double::Ray,
            f64,
            u64,
            24
        );
        depth::check(&dir, &mut bytes, disk);
        assert!(bytes.is_empty());
    }
    std::fs::remove_dir_all(dir).unwrap();
}
