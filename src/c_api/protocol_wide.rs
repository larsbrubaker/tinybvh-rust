// Each GPU layout keeps its binary and wide hierarchy for Optimize.
// Static Load discards both, even when converting a binary cache.
use super::{fail, not_built, Code, Input, Layout, Quality, SingleBuffer};
use crate::{
    c_api::{Buffer, Info, INFO_BUILT, INFO_INDEXED, INFO_REFITTABLE},
    Amd4Bvh, Amd8Bvh, BuildSettings, CpuKernel, CwBvh, CwFormat, DynamicAmd4Bvh, DynamicAmd8Bvh,
    DynamicCwBvh, DynamicGpu4Bvh, Gpu4Bvh, Ray,
};

#[path = "protocol_wide_source.rs"]
mod source;
use crate::c_api::allocation::{Header, Storage};
use source::{Operation, Source};

pub(in crate::c_api) enum Wide<'a> {
    Empty(Layout),
    Gpu4(DynamicGpu4Bvh<'a>),
    Amd4(DynamicAmd4Bvh<'a>),
    Amd8(DynamicAmd8Bvh<'a>),
    Cw(DynamicCwBvh<'a>),
    DeviceGpu4(Gpu4Bvh, Option<Box<Source<'a, 4>>>),
    DeviceAmd4(Amd4Bvh, Option<Box<Source<'a, 4>>>),
    DeviceAmd8(Amd8Bvh, Option<Box<Source<'a, 8>>>),
    DeviceCw(CwBvh, Option<Box<Source<'a, 8>>>),
}

impl<'a> Wide<'a> {
    pub(super) fn new(layout: Layout) -> Self {
        Self::Empty(layout)
    }

    pub(super) fn layout(&self) -> Layout {
        match self {
            Self::Empty(layout) => *layout,
            Self::Gpu4(_) | Self::DeviceGpu4(..) => Layout::Gpu4,
            Self::Cw(_) | Self::DeviceCw(..) => Layout::Cw,
            Self::Amd4(_) | Self::DeviceAmd4(..) => Layout::Amd4,
            Self::Amd8(_) | Self::DeviceAmd8(..) => Layout::Amd8,
        }
    }

    pub(super) fn build(
        &mut self,
        input: Input<'a>,
        mut settings: BuildSettings,
        quality: Quality,
        header: &mut Storage<Header>,
    ) -> Result<(), Code> {
        if quality == Quality::Quick {
            return Err(fail(
                Code::Unsupported,
                "tbvh_build: TBVH_QUALITY_QUICK is TBVH_LAYOUT_BVH only",
            ));
        }
        // Unlike the typed GPU builders, tbvh_set_build_settings applies
        // the requested HQ parameters directly to the inner binary tree.
        let layout = self.layout();
        settings.keep_splitting |= layout == Layout::Amd4;
        if header.has_allocator() {
            input.presplit_budget(settings, false)?;
            return self.convert_supplied(Operation::Build(input, settings), header);
        }
        let context = header.context;
        let kernel = header.kernel;
        let binary = input.build(settings, context)?;
        let threads = settings.threads;
        // A null context in tbvh_create selects the built-in pool.
        // Its MBVH conversion has the same stack limit as a custom loop.
        let context = context.unwrap_or_default();
        *self = match layout {
            Layout::Gpu4 => Self::Gpu4(
                DynamicGpu4Bvh::from_bvh_in(binary, threads, Some(&context))
                    .map_err(crate::c_api::conversion_error)?,
            ),
            Layout::Cw => Self::Cw(
                DynamicCwBvh::from_bvh_in(
                    binary,
                    threads,
                    CwFormat {
                        precomputed: false,
                        avx2_order: kernel == CpuKernel::Avx2,
                    },
                    Some(&context),
                )
                .map_err(crate::c_api::conversion_error)?,
            ),
            Layout::Amd4 => Self::Amd4(
                DynamicAmd4Bvh::from_bvh_in(binary, threads, Some(&context))
                    .map_err(crate::c_api::conversion_error)?,
            ),
            Layout::Amd8 => Self::Amd8(
                DynamicAmd8Bvh::from_bvh_in(binary, threads, Some(&context))
                    .map_err(crate::c_api::conversion_error)?,
            ),
            _ => unreachable!("not a wide GPU layout"),
        };
        Ok(())
    }

    // The inner MBVH retains the costs from the build. Changing the
    // destination's settings affects traversal immediately.
    pub(super) fn set_settings(&mut self, s: BuildSettings) {
        match self {
            Self::Empty(_) => {}
            Self::Gpu4(b) => b.set_protocol_costs(s.costs),
            Self::Amd4(b) => b.set_protocol_costs(s.costs),
            Self::Amd8(b) => b.set_protocol_costs(s.costs),
            Self::Cw(b) => b.set_protocol_costs(s.costs),
            Self::DeviceGpu4(b, _) => b.set_protocol_costs(s.costs),
            Self::DeviceAmd4(b, _) => b.set_protocol_costs(s.costs),
            Self::DeviceAmd8(b, _) => b.set_protocol_costs(s.costs),
            Self::DeviceCw(b, _) => b.set_protocol_costs(s.costs),
        }
    }

    pub(super) fn info(&self) -> Info {
        let mut info = Info {
            layout: self.layout() as u32,
            flags: INFO_REFITTABLE,
            ..Default::default()
        };
        // triCount includes presplit fragments. The serialized geometry
        // count still describes the source mesh for validating triangle IDs.
        let mut source_info = |tree: &crate::Bvh<'_>, nodes: usize| {
            info.node_count = nodes as u64;
            if tree.is_indexed() {
                info.flags |= INFO_INDEXED;
            }
            tree.protocol_primitive_count()
        };
        macro_rules! retained {
            ($b:ident) => {{
                let mut result = $b.packed().protocol_info();
                result.0 = source_info($b.binary(), $b.wide().nodes().len());
                (result, $b.packed().is_refittable())
            }};
        }
        macro_rules! device {
            ($b:ident,$src:ident) => {{
                let mut result = $b.protocol_info();
                if let Some(source) = $src {
                    result.0 =
                        source_info(source.binary.tree().unwrap(), source.wide.nodes().len());
                }
                (result, $b.is_refittable())
            }};
        }
        let ((count, refs, min, max), refittable) = match self {
            Self::Empty(_) => return info,
            Self::Gpu4(b) => retained!(b),
            Self::Amd4(b) => retained!(b),
            Self::Amd8(b) => retained!(b),
            Self::Cw(b) => retained!(b),
            Self::DeviceGpu4(b, src) => device!(b, src),
            Self::DeviceAmd4(b, src) => device!(b, src),
            Self::DeviceAmd8(b, src) => device!(b, src),
            Self::DeviceCw(b, src) => device!(b, src),
        };
        info.prim_count = count;
        info.index_count = refs;
        info.aabb_min = min.map(f64::from);
        info.aabb_max = max.map(f64::from);
        info.flags |= INFO_BUILT;
        if !refittable {
            info.flags &= !INFO_REFITTABLE;
        }
        info
    }

    pub(super) fn buffer(&self, which: Buffer) -> Option<SingleBuffer<'_>> {
        let blocks = match (which, self) {
            (Buffer::Nodes, Self::Gpu4(b)) => b.packed().blocks(),
            (Buffer::Nodes, Self::Amd4(b)) => b.packed().blocks(),
            (Buffer::Nodes, Self::Amd8(b)) => b.packed().blocks(),
            (Buffer::Nodes, Self::Cw(b)) => b.packed().node_blocks(),
            (Buffer::Triangles, Self::Cw(b)) => b.packed().triangle_blocks(),
            (Buffer::Nodes, Self::DeviceGpu4(b, _)) => b.blocks(),
            (Buffer::Nodes, Self::DeviceAmd4(b, _)) => b.blocks(),
            (Buffer::Nodes, Self::DeviceAmd8(b, _)) => b.blocks(),
            (Buffer::Nodes, Self::DeviceCw(b, _)) => b.node_blocks(),
            (Buffer::Triangles, Self::DeviceCw(b, _)) => b.triangle_blocks(),
            _ => return None,
        };
        Some(SingleBuffer::Blocks(blocks))
    }

    pub(super) fn optimize(
        &mut self,
        iterations: u32,
        header: &mut crate::c_api::allocation::Storage<crate::c_api::allocation::Header>,
    ) -> Result<(), Code> {
        let context = header.context.unwrap_or_default();
        let ctx = Some(&context);
        match self {
            Self::Empty(_) => return Err(fail(Code::NotBuilt, "tbvh_optimize: not built")),
            Self::DeviceGpu4(_, Some(_))
            | Self::DeviceCw(_, Some(_))
            | Self::DeviceAmd4(_, Some(_))
            | Self::DeviceAmd8(_, Some(_)) => {
                return self.convert_supplied(Operation::Optimize(iterations), header)
            }
            Self::Gpu4(b) => b.optimize_in(iterations, 8, ctx),
            Self::Cw(b) => b.optimize_in(iterations, 8, ctx),
            Self::Amd4(b) => b.optimize_in(iterations, 8, ctx),
            Self::Amd8(b) => b.optimize_in(iterations, 8, ctx),
            _ => {
                return Err(fail(
                    Code::Fatal,
                    concat!(
                        "Fatal error in cpp-reference/tiny_bvh_base.h, line 4290:\n",
                        "BVH::Optimize( .. ), bvhNode == 0.\n"
                    ),
                ))
            }
        }
        .map_err(crate::c_api::conversion_error)
    }

    pub(super) fn sah_cost(&self) -> Result<f64, Code> {
        Ok(f64::from(match self {
            Self::Empty(_) => return Err(fail(Code::NotBuilt, "tbvh_get_sah_cost: not built")),
            Self::DeviceGpu4(_, Some(src)) => src.wide.sah_cost(0),
            Self::Gpu4(b) => b.sah_cost(),
            Self::DeviceCw(_, Some(src)) => src.wide.sah_cost(0),
            Self::Cw(b) => b.sah_cost(),
            Self::DeviceAmd4(_, Some(src)) => src.wide.sah_cost(0),
            Self::Amd4(b) => b.sah_cost(),
            Self::DeviceAmd8(_, Some(src)) => src.wide.sah_cost(0),
            Self::Amd8(b) => b.sah_cost(),
            _ => {
                return Err(fail(
                    Code::Fatal,
                    concat!(
                        "Fatal error in cpp-reference/tiny_bvh_base.h, line 5970:\n",
                        "MBVH::SAHCost( .. ), mbvhNode == 0.\n"
                    ),
                ))
            }
        }))
    }

    pub(super) fn intersect(&self, ray: &mut Ray) -> Result<i32, Code> {
        if matches!(self, Self::Gpu4(_) | Self::DeviceGpu4(..)) {
            ray.validate_protocol(self.layout(), false)?;
        }
        match self {
            Self::Gpu4(b) => Ok(b.packed().intersect(ray)),
            Self::Cw(b) => Ok(b.packed().intersect(ray)),
            Self::DeviceGpu4(b, _) => Ok(b.intersect(ray)),
            Self::DeviceCw(b, _) => Ok(b.intersect(ray)),
            Self::Empty(Layout::Gpu4 | Layout::Cw) => Err(not_built()),
            _ => Err(fail(
                Code::Unsupported,
                "tbvh_intersect: no CPU traversal for this layout",
            )),
        }
    }

    pub(super) fn is_occluded(&self, ray: &Ray) -> Result<bool, Code> {
        if matches!(self, Self::Gpu4(_) | Self::DeviceGpu4(..)) {
            ray.validate_protocol(self.layout(), true)?;
        }
        match self {
            Self::Gpu4(b) => Ok(b.packed().is_occluded(ray)),
            Self::Cw(b) => Ok(b.packed().is_occluded(ray)),
            Self::DeviceGpu4(b, _) => Ok(b.is_occluded(ray)),
            Self::DeviceCw(b, _) => Ok(b.is_occluded(ray)),
            Self::Empty(Layout::Gpu4 | Layout::Cw) => Err(not_built()),
            _ => Err(fail(
                Code::Unsupported,
                "tbvh_is_occluded: no CPU traversal for this layout",
            )),
        }
    }
}
