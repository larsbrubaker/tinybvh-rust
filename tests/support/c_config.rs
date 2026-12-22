use tinybvh_rust::{
    c_api::{layout_supported, Config},
    CpuKernel,
};

pub fn check(input: &mut &[u8], kernel: CpuKernel) {
    let c = Config::for_kernel(kernel);
    macro_rules! compare {
        ($($field:ident),+) => {$(
            assert_eq!(&input[..4], &c.$field.to_ne_bytes(), "{kernel:?} {}", stringify!($field));
            *input = &input[4..];
        )+};
    }
    compare!(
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
        sizeof_build_settings
    );
    assert_eq!(&input[..4], &u32::from(c.abi_ok()).to_ne_bytes());
    *input = &input[4..];
    for id in 0..256 {
        assert_eq!(input[0], u8::from(layout_supported(id)), "layout {id}");
        *input = &input[1..];
    }
}

#[test]
fn abi_checks_only_protocol_version_and_record_sizes() {
    let mut c = Config::default();
    assert!(c.abi_ok());
    for field in [
        &mut c.version_major,
        &mut c.version_minor,
        &mut c.version_sub,
        &mut c.cache_version,
        &mut c.simd,
        &mut c.features,
        &mut c.bvh_bins,
        &mut c.hq_bins_default,
        &mut c.hq_bins_max,
        &mut c.bundle_rays,
        &mut c.stack_size,
    ] {
        *field = !*field;
    }
    assert!(c.abi_ok());
    macro_rules! reject {
        ($($field:ident),+) => {$(
            assert!(!Config { $field: c.$field + 1, ..c }.abi_ok(), stringify!($field));
        )+};
    }
    reject!(
        api_version,
        sizeof_ray,
        sizeof_rayd,
        sizeof_instance,
        sizeof_instanced,
        sizeof_context,
        sizeof_build_settings
    );
    for raw in [-1, i32::MIN, i32::MAX, 257] {
        assert!(!layout_supported(raw));
    }
}
