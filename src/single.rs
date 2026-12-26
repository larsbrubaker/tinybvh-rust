// Both precision variants compile the same builder and traversal sources.
use crate::c_api::ray_bits::saturate32 as saturate_rcp;
use crate::hit_ids::set32 as set_hit_ids;
use crate::presplit_leaf::shorten32 as shorten_leaf;
type Float = f32;
type Index = u32;
pub type Vec3 = [Float; 3];
pub type Triangle = [Vec3; 3];
pub const FAR: Float = 1e30;
#[path = "math.rs"]
mod shared_math;
/// TinyBVH scalar and vector helpers. Matrices are row-major.
pub mod math {
    pub use super::shared_math::*;
    use crate::vector_lanes::{pack, xyz};

    /// Read a 32-bit lane as an unsigned word without numeric conversion.
    #[inline]
    pub fn get_lane_u(data: &[u8], lane: usize) -> Option<u32> {
        get_lane(data, lane).map(f32::to_bits)
    }

    /// Write a native-endian float. A missing lane leaves the slice unchanged.
    #[inline]
    pub fn set_lane(data: &mut [u8], lane: usize, value: f32) -> bool {
        set_lane_u(data, lane, value.to_bits())
    }

    /// Write an unsigned word. A missing lane leaves the slice unchanged.
    #[inline]
    pub fn set_lane_u(data: &mut [u8], lane: usize, value: u32) -> bool {
        let Some(start) = crate::vector_lanes::offset(data.len(), lane, 4) else {
            return false;
        };
        data[start..start + 4].copy_from_slice(&value.to_ne_bytes());
        true
    }

    /// Add three coordinates while preserving the fourth component bit for bit.
    #[inline]
    pub fn add_xyz(a: [f32; 4], b: super::Vec3) -> [f32; 4] {
        pack(add(xyz(a), b), a[3])
    }
}
#[path = "ray.rs"]
mod ray;
#[path = "sah.rs"]
mod sah;
#[path = "stats.rs"]
mod stats;
#[path = "tree.rs"]
mod tree;
pub use ray::{safe_rcp, Hit, Ray};
#[path = "packed_hit.rs"]
mod packed_hit;
pub use packed_hit::PackedHit;
pub use tree::{BoundsBvh, Bvh, Node};

#[path = "geometry.rs"]
mod geometry;
pub use geometry::{CustomGeometry, VertexSlice};

#[path = "binned_context.rs"]
mod binned_context;
#[path = "scheduled.rs"]
mod scheduled;
#[path = "sphere.rs"]
mod sphere;
#[path = "sweep.rs"]
pub(crate) mod sweep;

#[path = "instance.rs"]
mod instance;
pub use instance::Instance;

impl Hit {
    /// TinyBVH's packed hit. The upper `instance_bits` store the instance,
    /// the remaining low bits store the primitive. Excess bits are discarded.
    /// Use the separate fields for INST_IDX_BITS=32.
    pub fn packed_prim(&self, instance_bits: u32) -> u32 {
        assert!((1..32).contains(&instance_bits));
        crate::partition::pack(self.inst, self.prim, 32 - instance_bits)
    }
}

#[path = "maintenance.rs"]
pub(crate) mod maintenance;

#[path = "epo.rs"]
mod epo;

#[path = "neon.rs"]
mod neon;
pub use neon::{SimdBuildOptions, SimdBuilder};
#[path = "simd_slicing.rs"]
mod simd_slicing;
pub use simd_slicing::SimdSlicing;

#[path = "bonsai.rs"]
mod bonsai;
#[path = "bonsai_hq.rs"]
pub(crate) mod bonsai_hq;
pub use bonsai::{BonsaiOptions, BonsaiTopTree};

#[path = "hploc.rs"]
mod hploc;

#[path = "triangle.rs"]
mod triangle;

#[path = "gpu.rs"]
mod gpu;
pub use gpu::{DynamicGpuBvh, GpuBoundsBvh, GpuBvh, GpuInstanceBvh, GpuNode};

#[path = "wide.rs"]
mod wide;
pub(crate) use wide::SuppliedWide;
pub use wide::{BlockLayout, Mbvh, WideDecode, WideNode, WideOptions};

#[path = "dynamic_wide.rs"]
mod dynamic_wide;
pub use dynamic_wide::{DynamicMbvh, LayoutState, MbvhSlot};

#[path = "gpu4.rs"]
mod gpu4;
pub use gpu4::Gpu4Bvh;

impl Bvh<'_> {
    pub(crate) fn set_protocol_costs(&mut self, costs: crate::SahCosts) {
        self.costs = costs;
    }

    pub(crate) fn protocol_primitive_count(&self) -> u64 {
        u64::from(self.tri_count)
    }

    /// Replay the C++ slab arithmetic selected by the host compiler.
    /// Only valid for plain triangle soup without opacity or watertight tests.
    pub fn intersect_mesh_with_fma(&self, ray: &mut Ray, fused: bool) -> i32 {
        let mesh = self.plain_mesh();
        if fused {
            self.walk::<false, true, true>(ray, |_| {}, mesh).0
        } else {
            self.walk::<false, true, false>(ray, |_| {}, mesh).0
        }
    }

    fn plain_mesh(&self) -> &[Triangle] {
        let geometry::Geometry::Soup(mesh) = self.geometry.view() else {
            panic!("expected triangle soup")
        };
        assert!(!self.watertight && self.opacity.is_none());
        mesh
    }
    /// Batch variant of `intersect_mesh_with_fma` for replaying a particular
    /// compiler's plain triangle traversal. Zero threads uses the host limit.
    pub fn intersect_mesh_batch_with_fma(
        &self,
        rays: &mut [Ray],
        threads: usize,
        fused: bool,
    ) -> Vec<i32> {
        let mesh = self.plain_mesh();
        let mut costs = vec![0; rays.len()];
        crate::parallel::chunks(rays, &mut costs, threads, |rays, costs| {
            for (ray, cost) in rays.iter_mut().zip(costs) {
                *cost = if fused {
                    self.walk::<false, true, true>(ray, |_| {}, mesh).0
                } else {
                    self.walk::<false, true, false>(ray, |_| {}, mesh).0
                };
            }
        });
        costs
    }

    /// Shadow queries with the same slab rounding as `intersect_mesh_batch_with_fma`.
    pub fn occluded_mesh_batch_with_fma(
        &self,
        rays: &[Ray],
        threads: usize,
        fused: bool,
    ) -> Vec<bool> {
        let mesh = self.plain_mesh();
        crate::parallel::map_chunks(rays, threads, |rays, out| {
            for (&input, flag) in rays.iter().zip(out) {
                let mut ray = input;
                *flag = if fused {
                    self.walk::<true, true, true>(&mut ray, |_| {}, mesh).1
                } else {
                    self.walk::<true, true, false>(&mut ray, |_| {}, mesh).1
                };
            }
        })
    }
}

#[path = "verbose.rs"]
mod verbose;
pub use verbose::{VerboseBvh, VerboseNode};

#[path = "fragment.rs"]
mod fragment;
pub use fragment::Fragment;

#[path = "hq.rs"]
pub(crate) mod hq;

#[path = "cpu.rs"]
mod cpu;
pub use cpu::{CacheLine, CpuBvh, DynamicCpuBvh, Tri4Leaf};

#[path = "cwbvh.rs"]
mod cwbvh;
pub use cwbvh::{CwBvh, CwKernel, DynamicCwBvh};

#[path = "amd4.rs"]
mod amd4;
pub use amd4::Amd4Bvh;
#[path = "amd8.rs"]
mod amd8;
pub use amd8::Amd8Bvh;

#[path = "cache.rs"]
mod cache;
pub use cache::BvhSlot;
#[path = "protocol_binary.rs"]
mod protocol_binary;
pub(crate) use cache::SavedSettings;
pub(crate) use protocol_binary::{ProtocolBinary, ProtocolInput};

#[path = "gpu_cache.rs"]
mod gpu_cache;
pub use gpu_cache::CwFormat;
#[path = "gpu_wide_dynamic.rs"]
mod gpu_wide_dynamic;
pub use gpu_wide_dynamic::{DynamicAmd4Bvh, DynamicAmd8Bvh, DynamicGpu4Bvh};

#[path = "voxel.rs"]
mod voxel;
pub use voxel::VoxelSet;

#[path = "dobb/mod.rs"]
pub(crate) mod dobb;
pub use dobb::{DobbBvh, DobbLut, DobbNode, DobbOptions};

impl Bvh<'_> {
    /// AVX2 bundle semantics for a top-level tree. All rays share ray zero's
    /// visibility mask. Select CpuKernel::Avx2 on packed instance trees too
    /// for the individual rays in mixed-direction packets.
    pub fn intersect_bundle_avx2(&self, rays: &mut [Ray; 64]) -> i32 {
        self.intersect_bundle_avx2_sized(rays)
    }

    /// Like [Self::intersect_bundle_avx2] for any multiple of eight rays from 8 to 256.
    /// Panics if the bundle size is outside that set.
    pub fn intersect_bundle_avx2_sized<const N: usize>(&self, rays: &mut [Ray; N]) -> i32 {
        assert!(self.is_tlas());
        cpu::packets::run::<false, N, false>(instance::Blas::Binary(self), rays, &mut [false; N])
    }

    /// AVX2 TLAS bundle with `_DEBUG` costs for per-ray fallbacks,
    /// including mixed directions and opacity-mapped instances.
    #[cfg(feature = "diagnostics")]
    pub fn intersect_bundle_avx2_debug<const N: usize>(&self, rays: &mut [Ray; N]) -> i32 {
        assert!(self.is_tlas());
        cpu::packets::run::<false, N, true>(instance::Blas::Binary(self), rays, &mut [false; N])
    }

    /// Shadow counterpart of [Self::intersect_bundle_avx2]. Returns work units.
    pub fn is_occluded_bundle_avx2(&self, rays: &[Ray; 64], occluded: &mut [bool; 64]) -> i32 {
        self.is_occluded_bundle_avx2_sized(rays, occluded)
    }

    /// Like [Self::is_occluded_bundle_avx2] for any multiple of eight rays from 8 to 256.
    /// Panics if the bundle size is outside that set.
    pub fn is_occluded_bundle_avx2_sized<const N: usize>(
        &self,
        rays: &[Ray; N],
        occluded: &mut [bool; N],
    ) -> i32 {
        assert!(self.is_tlas());
        cpu::packets::run::<true, N, false>(instance::Blas::Binary(self), &mut { *rays }, occluded)
    }
}

#[path = "settings.rs"]
mod settings;
const SUPPLIED_BONSAI: Option<settings::SuppliedBonsai> = Some(bonsai::storage::build);
const SIMD_PREPARE: Option<settings::SimdPrepare> = Some(neon::context::prepare_supplied);
const SIMD_BUILD: Option<settings::SimdBuild> = Some(configured_simd);
fn configured_simd<'a>(
    g: geometry::Geometry<'a>,
    settings: SimdBuildOptions,
    costs: crate::SahCosts,
    pool: tree::BuildPool,
) -> Bvh<'a> {
    Bvh::simd_weighted(g, settings, costs, pool)
}

pub(crate) enum BundleTree<'b, 'a> {
    Top(&'b Bvh<'a>),
    Cpu4(&'b CpuBvh<'a, 4>),
}

impl BundleTree<'_, '_> {
    pub(crate) fn trace<const ANY: bool>(
        &self,
        kernel: crate::CpuKernel,
        rays: &mut [Ray; 64],
        flags: &mut [bool; 64],
    ) -> Result<i32, crate::c_api::Code> {
        if kernel == crate::CpuKernel::Avx2 {
            let tree = match self {
                Self::Top(b) => instance::Blas::Binary(b),
                Self::Cpu4(b) => instance::Blas::Four(b),
            };
            return cpu::packets::protocol::<ANY>(tree, rays, flags);
        }
        // Scalar dispatch commits each lane before validating the next.
        let mut stack = cpu::TraversalStack::default();
        let mut cost = 0;
        for (ray, flag) in rays.iter_mut().zip(flags) {
            let (steps, blocked) = match self {
                Self::Top(b) => b.protocol_trace::<ANY>(ray)?,
                Self::Cpu4(b) => {
                    ray.validate_protocol(crate::c_api::Layout::Cpu4, ANY)?;
                    let steps = b.trace::<ANY>(ray, &mut stack);
                    (steps, steps != 0)
                }
            };
            if ANY {
                *flag = blocked;
                cost += 1;
            } else {
                cost += steps;
            }
        }
        Ok(cost)
    }
}
