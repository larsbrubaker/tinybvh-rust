macro_rules! edit_tree {
    ($($tokens:tt)*) => { edit_layout!([Packed, Packed8], [Pair, Wide], $($tokens)*) };
}
use super::{fail, Code, Layout, Quality, Settings, BUILD_USE_SIMD};
use crate::{
    Bvh, BvhSlot, CpuBvh, CpuKernel, DynamicCpuBvh, ProtocolBinary, Ray, SimdBuilder, Triangle,
    Vec3,
};

#[path = "protocol_pairs.rs"]
mod pairs;
#[path = "protocol_upload.rs"]
mod upload;
#[path = "protocol_wide.rs"]
mod wide;
use pairs::Pair;
use wide::Wide;

#[path = "cache.rs"]
mod cache;
const LOAD_OP: &str = "tbvh_load";

#[path = "tlas.rs"]
mod tlas;
use super::index_check::valid_single_placements as valid_placements;
pub use super::index_check::SingleInstance;
use crate::{Instance, FAR};
type Placement = SingleInstance;
const TLAS_OP: &str = "tbvh_build_tlas";
const TLAS_LAYOUT: &str = "TBVH_LAYOUT_BVH";

use crate::single::BundleTree;

#[path = "single_custom.rs"]
mod custom;

#[path = "single_input.rs"]
mod input;
use crate::ProtocolInput as Input;
use input::validate_indices;
pub use input::SingleGeometry;

#[path = "single_inspection.rs"]
mod inspection;
pub use inspection::*;

#[path = "maintenance.rs"]
mod maintenance;
type Handle<'a> = SingleHandle<'a>;
type ProtocolGeometry<'a> = SingleGeometry<'a>;
type ProtocolIndex = u32;

enum Tree<'a> {
    Binary(Box<ProtocolBinary<'a>>),
    Pair(Box<Pair<'a>>),
    Wide(Box<Wide<'a>>),
    Packed(Option<Box<DynamicCpuBvh<'a, 4>>>),
    Packed8(Option<Box<DynamicCpuBvh<'a, 8>>>),
}

/// Single-precision handle for the nine layouts in the C interface.
/// The input slices remain borrowed for the lifetime of the handle.
/// A rejected build leaves the previous tree queryable.
///
/// ```
/// use tinybvh_rust::{c_api::{Layout, Quality, SingleHandle, SingleInstance}, Ray};
/// let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
/// let mut part = SingleHandle::new(Layout::Cpu8 as i32)?;
/// part.build(&mesh, Quality::Default)?;
/// let mut placements = [SingleInstance::new(0); 2];
/// placements[1].transform[3] = 2.;
/// let mut scene = SingleHandle::new(Layout::Bvh as i32)?;
/// scene.build_tlas(&mut placements, &[&part])?;
/// let mut ray = Ray::new([2.25, 0.25, 2.], [0., 0., -1.], 4.);
/// scene.intersect(&mut ray)?;
/// assert_eq!((ray.hit.inst, ray.hit.t), (1, 2.));
/// # Ok::<(), tinybvh_rust::c_api::Code>(())
/// ```
pub struct SingleHandle<'a> {
    tree: Tree<'a>,
    context: Option<crate::BvhContext<'static>>,
    settings: Settings,
    kernel: CpuKernel,
    broken: bool,
    packed_prim_count: u64,
}

impl<'a> SingleHandle<'a> {
    pub fn new(raw: i32) -> Result<Self, Code> {
        let tree = match Layout::from_raw(raw) {
            Some(layout @ (Layout::Gpu | Layout::Dobb)) => Tree::Pair(Box::new(Pair::new(layout))),
            Some(layout @ (Layout::Gpu4 | Layout::Cw | Layout::Amd4 | Layout::Amd8)) => {
                Tree::Wide(Box::new(Wide::new(layout)))
            }
            Some(Layout::Bvh) => Tree::Binary(Box::default()),
            Some(Layout::Cpu4) => Tree::Packed(None),
            Some(Layout::Cpu8) => Tree::Packed8(None),
            Some(Layout::Double | Layout::Cpu4Double) => {
                return Err(fail(
                    Code::WrongPrecision,
                    "tbvh_build: double precision layout; use tbvh_buildd",
                ))
            }
            None => {
                return Err(fail(
                    Code::Unsupported,
                    &format!("tbvh_create: layout {raw} is not available"),
                ))
            }
        };
        Ok(Self {
            tree,
            context: None,
            settings: Settings::default(),
            kernel: CpuKernel::native(),
            broken: false,
            packed_prim_count: 0,
        })
    }

    /// Copy the scheduler hooks at creation, as in tbvh_create. Submitted
    /// jobs can spawn descendants, so their hooks must have static lifetimes.
    /// The context applies to scalar binned and full-sweep construction.
    pub fn new_with_context(raw: i32, ctx: &crate::BvhContext<'static>) -> Result<Self, Code> {
        let mut handle = Self::new(raw)?;
        handle.context = Some(*ctx);
        Ok(handle)
    }

    fn ensure_valid(&self, operation: &str) -> Result<(), Code> {
        if self.broken {
            return Err(fail(
                Code::InvalidHandle,
                &format!(
                    "{operation}: handle is unusable after an error inside TinyBVH; destroy it"
                ),
            ));
        }
        Ok(())
    }

    /// Protocol layout ID, or zero after a fatal mutation.
    pub fn layout_id(&self) -> i32 {
        if self.broken {
            0
        } else {
            self.layout() as i32
        }
    }

    /// Original layout selected at creation.
    pub fn layout(&self) -> Layout {
        match &self.tree {
            Tree::Pair(p) => p.layout(),
            Tree::Wide(w) => w.layout(),
            Tree::Binary(_) => Layout::Bvh,
            Tree::Packed(_) => Layout::Cpu4,
            Tree::Packed8(_) => Layout::Cpu8,
        }
    }

    pub fn settings(&self) -> Settings {
        self.settings
    }
    pub fn get_settings(&self) -> Result<Settings, Code> {
        self.ensure_valid("tbvh_get_build_settings")?;
        Ok(self.settings)
    }
    pub fn set_settings(&mut self, settings: Settings) -> Result<(), Code> {
        self.ensure_valid("tbvh_set_build_settings")?;
        let settings = settings.normalized()?;
        let build = settings.to_build_settings()?;
        match &mut self.tree {
            Tree::Binary(slot) => {
                if let Some(tree) = slot.tree_mut() {
                    tree.set_protocol_costs(build.costs)
                }
            }
            Tree::Pair(p) => p.set_settings(build),
            Tree::Wide(w) => w.set_settings(build),
            Tree::Packed(Some(cpu)) => cpu.set_destination_settings(build),
            Tree::Packed8(Some(cpu)) => cpu.set_destination_settings(build),
            Tree::Packed(None) | Tree::Packed8(None) => {}
        }
        self.settings = settings;
        Ok(())
    }

    pub fn set_kernel(&mut self, kernel: CpuKernel) {
        self.kernel = kernel;
        match &mut self.tree {
            Tree::Packed(Some(tree)) => tree.set_kernel(kernel),
            Tree::Packed8(Some(tree)) => tree.set_kernel(kernel),
            _ => {}
        }
    }

    pub fn build(&mut self, mesh: &'a [Triangle], quality: Quality) -> Result<(), Code> {
        self.ensure_valid("tbvh_build")?;
        if mesh.is_empty() {
            return Err(fail(
                Code::InvalidArgument,
                "tbvh_build: fewer than 3 vertices",
            ));
        }
        self.construct(Input::Mesh(mesh), quality)
    }

    pub fn build_indexed(
        &mut self,
        vertices: &'a [Vec3],
        faces: &'a [[u32; 3]],
        quality: Quality,
    ) -> Result<(), Code> {
        self.ensure_valid("tbvh_build")?;
        validate_indices(vertices.len(), faces, "tbvh_build")?;
        self.construct(Input::Indexed(vertices, faces), quality)
    }

    /// Build from interleaved native-endian XYZ floats. As in tbvh_build,
    /// a zero stride means 16 bytes. Without indices, zero primitive count
    /// uses all complete triples. With indices, the count is required.
    pub fn build_strided(&mut self, g: SingleGeometry<'a>, quality: Quality) -> Result<(), Code> {
        self.ensure_valid("tbvh_build")?;
        let (input, _) = Self::strided_input(g, "tbvh_build")?;
        self.construct(input, quality)?;
        if let Tree::Binary(slot) = &mut self.tree {
            slot.cache_faces = g.indices;
        }
        Ok(())
    }

    fn construct(&mut self, input: Input<'a>, quality: Quality) -> Result<(), Code> {
        let mut s = self.settings.to_build_settings()?;
        if self.settings.flags & BUILD_USE_SIMD != 0 {
            s.simd = match self.kernel {
                CpuKernel::Neon => Some(SimdBuilder::Neon),
                CpuKernel::Avx2 => Some(SimdBuilder::Avx),
                CpuKernel::Scalar | CpuKernel::Sse42 => None,
            };
        }
        s.use_spatial_splits |= quality == Quality::High;
        // The protocol accepts 128 on write. An alternating SBVH would
        // need a 129th bin at odd depths, outside the upstream scratch array.
        if quality != Quality::Quick
            && s.use_spatial_splits
            && (s.simd.is_none() || s.binned_bvh)
            && !s.use_full_sweep
            && !s.use_hploc
            && s.hq_odd_even
            && s.hq_bins == 128
        {
            return Err(fail(
                Code::InvalidArgument,
                "tbvh_build: alternating spatial splits require at most 127 base bins",
            ));
        }
        if quality == Quality::Quick && !matches!(self.tree, Tree::Binary(_)) {
            return Err(fail(
                Code::Unsupported,
                "tbvh_build: TBVH_QUALITY_QUICK is TBVH_LAYOUT_BVH only",
            ));
        }
        match &mut self.tree {
            Tree::Pair(p) => {
                let result = p.build(input, s, quality, self.context);
                self.broken = result == Err(Code::Fatal);
                return result;
            }
            Tree::Wide(w) => {
                let result = w.build(input, s, quality, self.kernel, self.context);
                self.broken = result == Err(Code::Fatal);
                return result;
            }
            Tree::Binary(slot) => {
                let quick = quality == Quality::Quick;
                if quick && matches!(input, Input::Indexed(..) | Input::Strided(_, Some(_))) {
                    return Err(fail(
                        Code::Unsupported,
                        "tbvh_build: TBVH_QUALITY_QUICK does not take indices",
                    ));
                }
                input.rebuild(slot, s, quick, self.context);
            }
            dest => {
                // tbvh_set_build_settings also sets the inner binary's HQ bins.
                // Both packed builders force the leaf limit and keepSplitting.
                s.keep_splitting = true;
                s.hq_leaf_prims = 4;
                let binary = input.build(s, self.context);
                self.packed_prim_count = binary.protocol_primitive_count();
                match dest {
                    Tree::Packed(tree) => {
                        *tree = Some(pack(binary, s, self.kernel, self.context).map_err(|e| {
                            self.broken = true;
                            crate::c_api::conversion_error(e)
                        })?)
                    }
                    Tree::Packed8(tree) => {
                        *tree = Some(pack(binary, s, self.kernel, self.context).map_err(|e| {
                            self.broken = true;
                            crate::c_api::conversion_error(e)
                        })?)
                    }
                    _ => unreachable!(),
                }
            }
        }
        if let Tree::Binary(slot) = &mut self.tree {
            slot.triangles_built();
        }
        Ok(())
    }

    pub fn sah_cost(&self) -> Result<f64, Code> {
        self.ensure_valid("tbvh_get_sah_cost")?;
        match &self.tree {
            Tree::Pair(p) => return p.sah_cost(),
            Tree::Wide(w) => return w.sah_cost(),
            Tree::Binary(slot) => slot.tree().map(|b| Ok(f64::from(b.sah_cost()))),
            Tree::Packed(tree) => tree.as_deref().map(packed_cost),
            Tree::Packed8(tree) => tree.as_deref().map(packed_cost),
        }
        .unwrap_or_else(|| Err(fail(Code::NotBuilt, "tbvh_get_sah_cost: not built")))
    }

    /// Trace a protocol packet through CPU4 or a top-level BVH. AVX2
    /// top-level packets use the first lane's visibility mask for all lanes.
    pub fn intersect_bundle(&self, rays: &mut [Ray; 64]) -> Result<i32, Code> {
        self.bundle_tree("tbvh_intersect_bundle")?.trace::<false>(
            self.kernel,
            rays,
            &mut [false; 64],
        )
    }

    pub fn is_occluded_bundle(
        &self,
        rays: &[Ray; 64],
        flags: &mut [bool; 64],
    ) -> Result<i32, Code> {
        self.bundle_tree("tbvh_is_occluded_bundle")?.trace::<true>(
            self.kernel,
            &mut { *rays },
            flags,
        )
    }

    fn bundle_tree(&self, op: &str) -> Result<BundleTree<'_, 'a>, Code> {
        self.ensure_valid(op)?;
        match &self.tree {
            Tree::Packed(tree) => tree
                .as_ref()
                .map(|t| BundleTree::Cpu4(t.packed()))
                .ok_or_else(not_built),
            Tree::Binary(slot) => {
                let tree = slot.tree().ok_or_else(not_built)?;
                if tree.is_tlas() {
                    Ok(BundleTree::Top(tree))
                } else {
                    Err(fail(
                        Code::Unsupported,
                        &format!("{op}: a BVH must be a TLAS"),
                    ))
                }
            }
            Tree::Packed8(_) | Tree::Wide(_) | Tree::Pair(_) => Err(fail(
                Code::Unsupported,
                &format!("{op}: BVH4_CPU or a TLAS only"),
            )),
        }
    }

    fn placement(&'a self, transform: [f32; 16]) -> Instance<'a> {
        match &self.tree {
            Tree::Binary(b) => Instance::new(b.tree().expect("validated binary BLAS"), transform),
            Tree::Packed(Some(c)) => Instance::from_cpu4(c.packed(), transform),
            Tree::Packed8(Some(c)) => Instance::from_cpu8(c.packed(), transform),
            _ => unreachable!("validated instance layout and BLAS"),
        }
    }

    pub fn intersect(&self, ray: &mut Ray) -> Result<i32, Code> {
        self.ensure_valid("tbvh_intersect")?;
        match &self.tree {
            Tree::Pair(p) => p.intersect(ray),
            Tree::Wide(w) => w.intersect(ray),
            Tree::Binary(slot) => slot
                .tree()
                .ok_or_else(not_built)?
                .protocol_trace::<false>(ray)
                .map(|v| v.0),
            Tree::Packed(tree) => tree
                .as_ref()
                .ok_or_else(not_built)?
                .packed()
                .protocol_trace::<false>(ray)
                .map(|v| v.0),
            Tree::Packed8(tree) => tree
                .as_ref()
                .ok_or_else(not_built)?
                .packed()
                .protocol_trace::<false>(ray)
                .map(|v| v.0),
        }
    }

    pub fn is_occluded(&self, ray: &Ray) -> Result<bool, Code> {
        self.ensure_valid("tbvh_is_occluded")?;
        match &self.tree {
            Tree::Pair(p) => p.is_occluded(ray),
            Tree::Wide(w) => w.is_occluded(ray),
            Tree::Binary(slot) => slot
                .tree()
                .ok_or_else(not_built)?
                .protocol_trace::<true>(&mut { *ray })
                .map(|v| v.1),
            Tree::Packed(tree) => tree
                .as_ref()
                .ok_or_else(not_built)?
                .packed()
                .protocol_trace::<true>(&mut { *ray })
                .map(|v| v.1),
            Tree::Packed8(tree) => tree
                .as_ref()
                .ok_or_else(not_built)?
                .packed()
                .protocol_trace::<true>(&mut { *ray })
                .map(|v| v.1),
        }
    }
}

fn not_built() -> Code {
    fail(Code::NotBuilt, "traversal: not built")
}

fn pack<'a, const M: usize>(
    binary: Bvh<'a>,
    settings: crate::BuildSettings,
    kernel: CpuKernel,
    context: Option<crate::BvhContext<'static>>,
) -> Result<Box<DynamicCpuBvh<'a, M>>, crate::convert_tasks::TooDeep> {
    let mut tree = DynamicCpuBvh::from_configured_binary(
        binary,
        settings,
        Some(&context.unwrap_or_default()),
    )?;
    tree.set_kernel(kernel);
    Ok(Box::new(tree))
}

fn packed_cost<const M: usize>(tree: &DynamicCpuBvh<'_, M>) -> Result<f64, Code> {
    if tree.intermediates().is_none() {
        return Err(fail(
            Code::Fatal,
            concat!(
                "Fatal error in cpp-reference/tiny_bvh_base.h, line 5970:\n",
                "MBVH::SAHCost( .. ), mbvhNode == 0.\n"
            ),
        ));
    }
    Ok(f64::from(tree.packed().sah_cost()))
}
