macro_rules! edit_tree {
    ($($tokens:tt)*) => { edit_layout!([Packed], [], $($tokens)*) };
}
use super::{fail, Code, Layout, Settings};
use crate::{
    double::{BvhSlot, CpuBvh, DynamicCpuBvh, ProtocolBinary, Ray, Triangle, Vec3, VertexSlice},
    CpuKernel,
};

#[path = "cache.rs"]
mod cache;
const LOAD_OP: &str = "tbvh_loadd";

#[path = "tlas.rs"]
mod tlas;
use super::index_check::valid_placements;
pub use super::index_check::DoubleInstance;
use crate::double::{Bvh, Instance, FAR};
type Placement = DoubleInstance;
const TLAS_OP: &str = "tbvh_build_tlasd";
const TLAS_LAYOUT: &str = "TBVH_LAYOUT_BVH_DOUBLE";

#[path = "inspection.rs"]
mod inspection;
pub use inspection::*;

#[path = "maintenance.rs"]
mod maintenance;
type Handle<'a> = DoubleHandle<'a>;
type ProtocolGeometry<'a> = DoubleGeometry<'a>;
type ProtocolIndex = u64;

#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Quality {
    #[default]
    Default,
    High,
    Quick,
}

enum Tree<'a> {
    Binary(Box<ProtocolBinary<'a>>),
    Packed(Option<Box<DynamicCpuBvh<'a, 4>>>),
}

/// A safe double-precision handle. Geometry must outlive the handle.
/// Validation failures preserve the previous tree and settings. As with
/// the typed builders, input coordinates and builder options must satisfy
/// their numerical preconditions. TLAS placement storage can be supplied separately.
pub struct DoubleHandle<'a> {
    tree: Tree<'a>,
    context: Option<crate::BvhContext<'static>>,
    settings: Settings,
    kernel: CpuKernel,
    broken: bool,
    packed_prim_count: u64,
}

impl<'a> DoubleHandle<'a> {
    /// Accept the integer layout ID used by the C interface.
    pub fn new(raw: i32) -> Result<Self, Code> {
        let tree = match Layout::from_raw(raw) {
            Some(Layout::Double) => Tree::Binary(Box::default()),
            Some(Layout::Cpu4Double) => Tree::Packed(None),
            Some(_) => {
                return Err(fail(
                    Code::WrongPrecision,
                    "tbvh_buildd: single precision layout; use tbvh_build",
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
        match self.tree {
            Tree::Binary(_) => Layout::Double,
            Tree::Packed(_) => Layout::Cpu4Double,
        }
    }

    /// Read settings with the same failure behavior as tbvh_get_build_settings.
    pub fn get_settings(&self) -> Result<Settings, Code> {
        self.ensure_valid("tbvh_get_build_settings")?;
        Ok(self.settings)
    }

    /// Last accepted settings, including after a fatal error.
    pub fn settings(&self) -> Settings {
        self.settings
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
            Tree::Packed(Some(cpu)) => cpu.set_destination_settings(build),
            Tree::Packed(None) => {}
        }
        self.settings = settings;
        Ok(())
    }

    pub fn set_kernel(&mut self, kernel: CpuKernel) {
        self.kernel = kernel;
        if let Tree::Packed(Some(tree)) = &mut self.tree {
            tree.set_kernel(kernel);
        }
    }

    pub fn build(&mut self, mesh: &'a [Triangle], quality: Quality) -> Result<(), Code> {
        self.ensure_valid("tbvh_buildd")?;
        if mesh.is_empty() {
            return Err(fail(
                Code::InvalidArgument,
                "tbvh_buildd: fewer than 3 vertices",
            ));
        }
        self.construct(Input::Mesh(mesh), quality)
    }

    pub fn build_indexed(
        &mut self,
        vertices: &'a [Vec3],
        faces: &'a [[u64; 3]],
        quality: Quality,
    ) -> Result<(), Code> {
        self.ensure_valid("tbvh_buildd")?;
        validate_indices(vertices.len(), faces, "tbvh_buildd")?;
        self.construct(Input::Indexed(vertices, faces), quality)
    }

    /// Build from interleaved native-endian XYZ doubles. As in tbvh_buildd,
    /// a zero stride means 24 bytes. Without indices, zero primitive count
    /// uses all complete triples. With indices, the count is required.
    pub fn build_strided(&mut self, g: DoubleGeometry<'a>, quality: Quality) -> Result<(), Code> {
        self.ensure_valid("tbvh_buildd")?;
        let (input, _) = Self::strided_input(g, "tbvh_buildd")?;
        self.construct(input, quality)?;
        if let Tree::Binary(slot) = &mut self.tree {
            slot.cache_faces = g.indices;
        }
        Ok(())
    }

    fn strided_input(g: DoubleGeometry<'a>, op: &str) -> Result<(Input<'a>, usize), Code> {
        let Some(bytes) = g.vertices else {
            return Err(fail(Code::InvalidArgument, &format!("{op}: no geometry")));
        };
        let stride = if g.vertex_stride == 0 {
            24
        } else {
            g.vertex_stride
        };
        if bytes.as_ptr().align_offset(8) != 0 {
            return Err(fail(
                Code::InvalidArgument,
                &format!("{op}: vertices must be 8-byte aligned"),
            ));
        }
        if stride < 24 || !stride.is_multiple_of(8) {
            return Err(fail(
                Code::InvalidArgument,
                &format!("{op}: vertex_stride must be a multiple of 8, at least 24"),
            ));
        }
        let (count, faces) = if let Some(indices) = g.indices {
            let faces = indices.get(..g.prim_count).ok_or_else(|| {
                fail(
                    Code::InvalidArgument,
                    &format!("{op}: index buffer too short"),
                )
            })?;
            validate_indices(g.vertex_count, faces, op)?;
            (g.vertex_count, Some(faces))
        } else {
            if g.vertex_count < 3 {
                return Err(fail(
                    Code::InvalidArgument,
                    &format!("{op}: fewer than 3 vertices"),
                ));
            }
            let n = g.vertex_count / 3;
            if g.prim_count > n {
                return Err(fail(
                    Code::InvalidArgument,
                    &format!("{op}: prim_count exceeds vertex_count / 3"),
                ));
            }
            (3 * if g.prim_count == 0 { n } else { g.prim_count }, None)
        };
        let vertices = VertexSlice::new(bytes, count, stride).ok_or_else(|| {
            fail(
                Code::InvalidArgument,
                &format!("{op}: vertex buffer too short"),
            )
        })?;
        Ok((
            Input::Strided(vertices, faces),
            faces.map_or(count / 3, |f| f.len()),
        ))
    }

    fn construct(&mut self, input: Input<'a>, quality: Quality) -> Result<(), Code> {
        let mut s = self.settings.for_build(self.kernel, quality)?;
        // The protocol accepts 128 on write. An alternating SBVH would
        // need a 129th bin at odd depths, outside the upstream scratch array.
        if quality != Quality::Quick
            && s.use_spatial_splits
            && !s.use_full_sweep
            && !s.use_hploc
            && s.hq_odd_even
            && s.hq_bins == 128
        {
            return Err(fail(
                Code::InvalidArgument,
                "tbvh_buildd: alternating spatial splits require at most 127 base bins",
            ));
        }
        match &mut self.tree {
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
            Tree::Packed(dest) => {
                if quality == Quality::Quick {
                    return Err(fail(
                        Code::Unsupported,
                        "tbvh_build: TBVH_QUALITY_QUICK is TBVH_LAYOUT_BVH only",
                    ));
                }
                // tbvh_set_build_settings also sets the inner binary's HQ bins.
                // BVH4_CPU::Build forces the leaf limit and keepSplitting.
                s.keep_splitting = true;
                s.hq_leaf_prims = 4;
                let binary = input.build(s, self.context);
                self.packed_prim_count = binary.protocol_primitive_count();
                let mut packed = DynamicCpuBvh::from_configured_binary(
                    binary,
                    s,
                    Some(&self.context.unwrap_or_default()),
                )
                .map_err(|e| {
                    self.broken = true;
                    crate::c_api::conversion_error(e)
                })?;
                packed.set_kernel(self.kernel);
                *dest = Some(Box::new(packed));
            }
        }
        if let Tree::Binary(slot) = &mut self.tree {
            slot.triangles_built();
        }
        Ok(())
    }

    pub fn sah_cost(&self) -> Result<f64, Code> {
        self.ensure_valid("tbvh_get_sah_cost")?;
        if matches!(&self.tree,Tree::Packed(Some(tree)) if tree.intermediates().is_none()) {
            return Err(fail(
                Code::Fatal,
                concat!(
                    "Fatal error in cpp-reference/tiny_bvh_base.h, line 5970:\n",
                    "MBVH::SAHCost( .. ), mbvhNode == 0.\n"
                ),
            ));
        }
        match &self.tree {
            Tree::Binary(slot) => slot
                .tree()
                .map(|b| b.protocol_sah_cost().map_err(super::sah_error)),
            Tree::Packed(tree) => tree.as_ref().map(|b| Ok(b.packed().sah_cost())),
        }
        .unwrap_or_else(|| Err(fail(Code::NotBuilt, "tbvh_get_sah_cost: not built")))
    }

    fn placement(&'a self, transform: [f64; 16]) -> Instance<'a> {
        match &self.tree {
            Tree::Binary(b) => Instance::new(b.tree().expect("validated binary BLAS"), transform),
            Tree::Packed(Some(c)) => Instance::from_cpu4(c.packed(), transform),
            Tree::Packed(None) => unreachable!("validated packed BLAS"),
        }
    }

    pub fn intersect(&self, ray: &mut Ray) -> Result<i32, Code> {
        self.ensure_valid("tbvh_intersectd")?;
        match &self.tree {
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
        }
    }

    pub fn is_occluded(&self, ray: &Ray) -> Result<bool, Code> {
        self.ensure_valid("tbvh_is_occludedd")?;
        match &self.tree {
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
        }
    }
}
fn not_built() -> Code {
    fail(Code::NotBuilt, "traversal: not built")
}

use crate::double::ProtocolInput as Input;

/// Borrowed equivalent of tbvh_geometryd. Rust checks both slice lengths
/// before use, including when the supplied counts would overflow byte offsets.
#[derive(Clone, Copy, Default, Debug)]
pub struct DoubleGeometry<'a> {
    pub vertices: Option<&'a [u8]>,
    pub vertex_count: usize,
    pub vertex_stride: usize,
    /// Builds use the first `prim_count` faces. Binary presplit caches
    /// also save valid spare faces up to the fragment count when available.
    pub indices: Option<&'a [[u64; 3]]>,
    pub prim_count: usize,
}

fn validate_indices(count: usize, faces: &[[u64; 3]], op: &str) -> Result<(), Code> {
    if faces.is_empty() || count == 0 {
        return Err(fail(
            Code::InvalidArgument,
            &format!("{op}: indexed geometry needs prim_count and vertex_count"),
        ));
    }
    let ids = faces.as_flattened();
    let i = super::index_check::valid_prefix(ids, count as u64);
    if let Some(v) = ids.get(i) {
        return Err(fail(
            Code::InvalidArgument,
            &format!("{op}: index {i} ({v}) out of range"),
        ));
    }
    Ok(())
}
