use tinybvh_rust::CpuKernel;

pub fn flags(kernel: CpuKernel) -> &'static [&'static str] {
    match kernel {
        CpuKernel::Scalar => &["-DTINYBVH_NO_SIMD"],
        CpuKernel::Neon => &[],
        CpuKernel::Sse42 => &["-msse4.2", "-mno-avx", "-mno-fma"],
        CpuKernel::Avx2 => &["-mavx2", "-mfma"],
    }
}

#[cfg(target_arch = "x86_64")]
pub fn x86(check: impl Fn(CpuKernel)) {
    if is_x86_feature_detected!("sse4.2") {
        check(CpuKernel::Sse42);
    }
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        check(CpuKernel::Avx2);
    }
}
