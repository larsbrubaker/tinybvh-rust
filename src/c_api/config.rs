use super::Layout;
use crate::CpuKernel;

/// All layouts in the pinned C header are enabled in its default build,
/// including both double-precision layouts. SIMD affects their kernels only.
pub fn layout_supported(raw: i32) -> bool {
    Layout::from_raw(raw).is_some()
}

/// Configuration reported by the pinned TinyBVH C implementation.
///
/// Sizes describe C records on the target, including C alignment and padding.
/// Feature bits describe the reference build. Rust uses native workers and
/// safe types, so this record does not imply a C thread pool or Rust FFI.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct Config {
    pub api_version: u32,
    pub version_major: u32,
    pub version_minor: u32,
    pub version_sub: u32,
    pub cache_version: u32,
    pub simd: u32,
    pub features: u32,
    pub bvh_bins: u32,
    pub hq_bins_default: u32,
    pub hq_bins_max: u32,
    pub bundle_rays: u32,
    pub stack_size: u32,
    pub sizeof_ray: u32,
    pub sizeof_rayd: u32,
    pub sizeof_instance: u32,
    pub sizeof_instanced: u32,
    pub sizeof_context: u32,
    pub sizeof_build_settings: u32,
}

impl Config {
    pub const SIMD_SSE: u32 = 1;
    pub const SIMD_AVX: u32 = 1 << 1;
    pub const SIMD_AVX2: u32 = 1 << 2;
    pub const SIMD_NEON: u32 = 1 << 3;

    pub const FEATURE_DOUBLE: u32 = 1;
    pub const FEATURE_THREADED_BUILDS: u32 = 1 << 1;
    pub const FEATURE_BUILTIN_POOL: u32 = 1 << 2;
    pub const FEATURE_INDEXED: u32 = 1 << 3;
    pub const FEATURE_CUSTOM_GEOMETRY: u32 = 1 << 4;
    pub const FEATURE_RECOVERABLE_ERRORS: u32 = 1 << 5;

    /// Match `tbvh_get_config` for the default headers compiled with the
    /// chosen SIMD flags. No CPU feature detection is performed here.
    pub const fn for_kernel(kernel: CpuKernel) -> Self {
        Self {
            api_version: 1,
            version_major: 1,
            version_minor: 9,
            version_sub: 2,
            cache_version: 19200,
            simd: match kernel {
                CpuKernel::Scalar => 0,
                CpuKernel::Neon => Self::SIMD_NEON,
                CpuKernel::Sse42 => Self::SIMD_SSE,
                CpuKernel::Avx2 => Self::SIMD_SSE | Self::SIMD_AVX | Self::SIMD_AVX2,
            },
            features: Self::FEATURE_DOUBLE
                | Self::FEATURE_THREADED_BUILDS
                | Self::FEATURE_BUILTIN_POOL
                | Self::FEATURE_INDEXED
                | Self::FEATURE_CUSTOM_GEOMETRY
                | Self::FEATURE_RECOVERABLE_ERRORS,
            bvh_bins: 8,
            hq_bins_default: 8,
            hq_bins_max: 128,
            bundle_rays: 64,
            stack_size: 128,
            // The first member of each ray and instance has 64-byte alignment.
            sizeof_ray: size_of::<super::SingleRay>() as u32,
            sizeof_rayd: size_of::<super::DoubleRay>() as u32,
            sizeof_instance: size_of::<super::SingleInstance>() as u32,
            sizeof_instanced: size_of::<super::DoubleInstance>() as u32,
            // Five callback pointers and one user pointer.
            sizeof_context: (6 * size_of::<usize>()) as u32,
            sizeof_build_settings: size_of::<super::Settings>() as u32,
        }
    }

    /// Check a supplied configuration using `tbvh_abi_ok`'s seven fields.
    /// This compares the C protocol only. Cache compatibility is separate.
    pub const fn abi_ok(&self) -> bool {
        let header = Self::for_kernel(CpuKernel::Scalar);
        self.api_version == header.api_version
            && self.sizeof_ray == header.sizeof_ray
            && self.sizeof_rayd == header.sizeof_rayd
            && self.sizeof_instance == header.sizeof_instance
            && self.sizeof_instanced == header.sizeof_instanced
            && self.sizeof_context == header.sizeof_context
            && self.sizeof_build_settings == header.sizeof_build_settings
    }
}

impl Default for Config {
    fn default() -> Self {
        Self::for_kernel(CpuKernel::native())
    }
}
