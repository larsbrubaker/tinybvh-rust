use std::{
    mem::{align_of, offset_of, size_of, size_of_val},
    process::Command,
};
use tinybvh_rust::c_api::*;

fn compare(output: &[u8]) {
    let mut lines = std::str::from_utf8(output).unwrap().lines();
    macro_rules! record {
        ($ty:ty $(, $field:ident)* $(,)?) => {{
            assert_eq!(lines.next().unwrap(),
                format!("{} {}",size_of::<$ty>(),align_of::<$ty>()), stringify!($ty));
            $(
                assert_eq!(lines.next().unwrap(),
                    format!("{} {}",offset_of!($ty,$field),size_of_val(&<$ty>::default().$field)),
                    stringify!($ty.$field));
            )*
        }};
    }
    macro_rules! values {
        ($($key:path),+ $(,)?) => {$(
            assert_eq!(lines.next().unwrap().parse::<u32>().unwrap(), $key as u32, stringify!($key));
        )+};
    }
    macro_rules! configs {
        ($($field:ident),+ $(,)?) => {{
            record!(Config, $($field),+);
            |mask: u32, delta: u32| {
                // Match the C consumer's zero-filled non-ABI metadata.
                let mut c = Config {
                    version_major: 0, version_minor: 0, version_sub: 0,
                    cache_version: 0, simd: 0, features: 0, bvh_bins: 0,
                    hq_bins_default: 0, hq_bins_max: 0, bundle_rays: 0, stack_size: 0,
                    ..Config::default()
                };
                for (bit, word) in [$(&mut c.$field),+].into_iter().enumerate() {
                    if mask & (1 << bit) != 0 {
                        *word ^= delta;
                    }
                }
                c
            }
        }};
    }
    let config = configs!(
        api_version,
        version_major,
        version_minor,
        version_sub,
        cache_version,
        simd,
        features,
        bvh_bins,
        hq_bins_default,
        hq_bins_max,
        bundle_rays,
        stack_size,
        sizeof_ray,
        sizeof_rayd,
        sizeof_instance,
        sizeof_instanced,
        sizeof_context,
        sizeof_build_settings,
    );
    record!(
        Settings,
        struct_size,
        flags,
        min_spatial_overlap,
        presplit_factor,
        bonsai_grid_prims,
        bonsai_prune_factor,
        bonsai_top_tree,
        optimize_iterations,
        c_int,
        c_trav,
        hq_bins,
        hq_leaf_prims
    );
    record!(
        Info,
        layout,
        flags,
        prim_count,
        index_count,
        node_count,
        aabb_min,
        aabb_max
    );
    record!(Layout);
    values!(
        Layout::Bvh,
        Layout::Gpu,
        Layout::Cpu4,
        Layout::Gpu4,
        Layout::Cpu8,
        Layout::Cw,
        Layout::Amd4,
        Layout::Amd8,
        Layout::Dobb,
        Layout::Double,
        Layout::Cpu4Double
    );
    record!(Code);
    values!(
        Code::Success,
        Code::InvalidArgument,
        Code::InvalidHandle,
        Code::Unsupported,
        Code::WrongPrecision,
        Code::NotBuilt,
        Code::NotRefittable,
        Code::OutOfMemory,
        Code::Io,
        Code::Fatal,
        Code::Internal
    );
    record!(Quality);
    values!(Quality::Default, Quality::High, Quality::Quick);
    record!(Buffer);
    values!(Buffer::Nodes, Buffer::Triangles, Buffer::PrimIndices);
    record!(u32);
    values!(
        BONSAI_TOP_BINNED,
        BONSAI_TOP_FULLSWEEP,
        BONSAI_TOP_HPLOC,
        BONSAI_TOP_CHEAPEST,
        BUILD_PRESPLIT,
        BUILD_SPATIAL_SPLITS,
        BUILD_SPATIAL_SKIP_SMALLEST,
        BUILD_PRESPLIT_POST_PASS,
        BUILD_FULL_SWEEP,
        BUILD_BINNED,
        BUILD_HPLOC,
        BUILD_KEEP_SPLITTING,
        BUILD_POST_OPTIMIZE,
        BUILD_USE_SIMD,
        BUILD_THREADED,
        BUILD_DISCARD_INTERMEDIATES,
        BUILD_MINIMIZE_MEM_USE,
        BUILD_HQ_ODD_EVEN,
        INFO_BUILT,
        INFO_REFITTABLE,
        INFO_TLAS,
        INFO_INDEXED,
        INFO_CUSTOM,
        INFO_DOUBLE,
        Config::SIMD_SSE,
        Config::SIMD_AVX,
        Config::SIMD_AVX2,
        Config::SIMD_NEON,
        Config::FEATURE_DOUBLE,
        Config::FEATURE_THREADED_BUILDS,
        Config::FEATURE_BUILTIN_POOL,
        Config::FEATURE_INDEXED,
        Config::FEATURE_CUSTOM_GEOMETRY,
        Config::FEATURE_RECOVERABLE_ERRORS
    );
    let answers = lines.next().unwrap();
    assert!(lines.next().is_none());
    let (answers, flips) = answers.split_at(1 << 18);
    let mut accepted = 0;
    for (mask, byte) in answers.bytes().enumerate() {
        let ok = config(mask as u32, u32::MAX).abi_ok();
        assert_eq!(byte, b'0' + u8::from(ok), "changed fields {mask:018b}");
        accepted += usize::from(ok);
    }
    // Only the 11 metadata fields may vary independently.
    assert_eq!(accepted, 1 << 11);
    assert_eq!(flips.len(), 18 * 32);
    for (i, byte) in flips.bytes().enumerate() {
        let (field, bit) = (i / 32, i % 32);
        let ok = config(1 << field, 1 << bit).abi_ok();
        assert_eq!(byte, b'0' + u8::from(ok), "field {field} bit {bit}");
    }
}

#[test]
fn header_consumers_agree_with_rust() {
    let exe = format!(
        "target/c-abi-{}{}",
        std::process::id(),
        std::env::consts::EXE_SUFFIX
    );
    for (key, compiler, language, standard) in [
        ("CC", "cc", "c", "-std=c11"),
        ("CXX", "c++", "c++", "-std=c++17"),
    ] {
        let build = Command::new(std::env::var_os(key).unwrap_or_else(|| compiler.into()))
            .args([
                "-x",
                language,
                standard,
                "-O2",
                "-Icpp-reference",
                "tests/c_abi.c",
                "-o",
                &exe,
            ])
            .status()
            .unwrap();
        assert!(build.success(), "{compiler}");
        let output = Command::new(&exe).output().unwrap();
        std::fs::remove_file(&exe).unwrap();
        assert!(output.status.success(), "{compiler}");
        compare(&output.stdout);
    }
}
