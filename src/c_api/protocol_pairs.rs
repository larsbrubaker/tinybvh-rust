// Binary GPU and DOBB both retain a binary builder, but expose different
// buffers. DOBB rejects high-quality builds and has no SAH or optimize API.
use super::{fail, not_built, Code, Input, Layout, Quality, SingleBuffer};
use crate::{
    c_api::{Buffer, Info, INFO_BUILT, INFO_INDEXED, INFO_REFITTABLE},
    BuildSettings, Bvh, BvhSlot, DobbBvh, DynamicGpuBvh, GpuBvh, Ray,
};

pub(in crate::c_api) enum Pair<'a> {
    Empty(Layout),
    Gpu(DynamicGpuBvh<'a>),
    Loaded((GpuBvh, Info)),
    Dobb((Bvh<'a>, DobbBvh<'a>)),
}

fn fatal(line: u32, reason: &str) -> Code {
    fail(
        Code::Fatal,
        &format!("Fatal error in cpp-reference/tiny_bvh_base.h, line {line}:\n{reason}\n"),
    )
}

fn metadata(layout: Layout, tree: &Bvh<'_>, nodes: usize) -> Info {
    let root = tree.nodes()[0];
    let mut flags = INFO_BUILT;
    if tree.is_refittable() {
        flags |= INFO_REFITTABLE;
    }
    if tree.is_indexed() {
        flags |= INFO_INDEXED;
    }
    Info {
        layout: layout as u32,
        flags,
        prim_count: tree.protocol_primitive_count(),
        index_count: tree.primitive_indices().len() as u64,
        node_count: nodes as u64,
        aabb_min: root.min.map(f64::from),
        aabb_max: root.max.map(f64::from),
    }
}

impl<'a> Pair<'a> {
    pub(super) fn new(layout: Layout) -> Self {
        Self::Empty(layout)
    }

    // BVH_GPU::Load discards the binary builder after conversion.
    pub(super) fn load_gpu(bytes: &[u8]) -> std::io::Result<Self> {
        let tree = Bvh::load(bytes)?;
        let packed = GpuBvh::from_cache_source(&tree)?;
        let mut info = metadata(Layout::Gpu, &tree, packed.nodes().len());
        info.flags &= !INFO_INDEXED;
        Ok(Self::Loaded((packed, info)))
    }

    pub(super) fn layout(&self) -> Layout {
        match self {
            Self::Empty(layout) => *layout,
            Self::Gpu(_) | Self::Loaded(_) => Layout::Gpu,
            Self::Dobb(_) => Layout::Dobb,
        }
    }

    pub(super) fn build(
        &mut self,
        input: Input<'a>,
        settings: BuildSettings,
        quality: Quality,
        context: Option<crate::BvhContext<'static>>,
    ) -> Result<(), Code> {
        let layout = self.layout();
        if layout == Layout::Dobb {
            if quality == Quality::High {
                return Err(fail(
                    Code::Unsupported,
                    "tbvh_build: this layout has no high quality builder",
                ));
            }
            if settings.use_spatial_splits {
                return Err(fatal(
                    8715,
                    "BVH_DOBB::Build( .. ), spatial splits are not supported.",
                ));
            }
            if settings.presplit_factor.is_some() {
                return Err(fatal(
                    8716,
                    "BVH_DOBB::Build( .. ), presplitting is not supported.",
                ));
            }
        }
        input.presplit_budget(settings, false)?;
        // Reuse the actual pool: Bonsai HQ uses the available capacity.
        let mut slot = match std::mem::replace(self, Self::Empty(layout)) {
            Self::Gpu(g) => BvhSlot::from(g.into_binary()),
            Self::Dobb(d) => BvhSlot::from(d.0),
            Self::Empty(_) | Self::Loaded(_) => BvhSlot::default(),
        };
        input.rebuild(&mut slot, settings, false, context);
        let mut source = slot.into_tree().expect("rebuilt binary source");
        *self = match layout {
            Layout::Gpu => Self::Gpu(DynamicGpuBvh::from_bvh_with_pool(
                source,
                settings.threads,
                settings.costs,
                false,
            )),
            Layout::Dobb => {
                let root = source.nodes()[0];
                // Quadify splits a root leaf with more than two primitives.
                if root.is_leaf() && root.tri_count <= 2 {
                    return Err(fatal(
                        8812,
                        "BVH_DOBB::WidenSAHOptimal(), binary root is a leaf.",
                    ));
                }
                let oriented = DobbBvh::build_from_source(
                    &mut source,
                    settings.threads,
                    false,
                    context.as_ref(),
                );
                Self::Dobb((source, oriented))
            }
            _ => unreachable!("pair layout"),
        };
        Ok(())
    }

    pub(super) fn set_settings(&mut self, s: BuildSettings) {
        // Updates affect host traversal immediately. The source retains
        // its original SAH weights until the next build.
        match self {
            Self::Gpu(g) => g.set_traversal_costs(s.costs),
            Self::Loaded(g) => g.0.set_traversal_costs(s.costs),
            _ => (),
        }
    }

    pub(super) fn info(&self) -> Info {
        let layout = self.layout();
        match self {
            Self::Empty(_) => Info {
                layout: layout as u32,
                flags: INFO_REFITTABLE,
                ..Info::default()
            },
            Self::Loaded(g) => g.1,
            Self::Gpu(g) => metadata(layout, g.binary(), g.packed().nodes().len()),
            Self::Dobb(d) => metadata(layout, &d.0, d.1.nodes().len()),
        }
    }

    pub(super) fn buffer(&self, which: Buffer) -> Option<SingleBuffer<'_>> {
        match (self, which) {
            (Self::Loaded(g), _) => gpu_buffer(&g.0, which),
            (Self::Gpu(g), Buffer::PrimIndices) => {
                Some(SingleBuffer::PrimIndices(g.binary().primitive_indices()))
            }
            (Self::Gpu(g), _) => gpu_buffer(g.packed(), which),
            (Self::Dobb(d), Buffer::Nodes) => Some(SingleBuffer::DobbNodes(d.1.nodes())),
            (Self::Dobb(d), Buffer::PrimIndices) => {
                Some(SingleBuffer::PrimIndices(d.1.primitive_indices()))
            }
            _ => None,
        }
    }

    pub(super) fn optimize(
        &mut self,
        iterations: u32,
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Result<(), Code> {
        match self {
            Self::Loaded(_) => Err(fatal(4290, "BVH::Optimize( .. ), bvhNode == 0.")),
            Self::Gpu(g) => {
                g.optimize_in(iterations, 8, ctx);
                Ok(())
            }
            Self::Empty(Layout::Gpu) => Err(fail(Code::NotBuilt, "tbvh_optimize: not built")),
            _ => Err(fail(
                Code::Unsupported,
                "tbvh_optimize: this layout cannot be optimized",
            )),
        }
    }

    pub(super) fn sah_cost(&self) -> Result<f64, Code> {
        match self {
            Self::Loaded(_) => Err(fatal(3918, "BVH::SAHCost( .. ), bvhNode == 0.")),
            Self::Gpu(g) => Ok(f64::from(g.sah_cost())),
            Self::Empty(Layout::Gpu) => Err(fail(Code::NotBuilt, "tbvh_get_sah_cost: not built")),
            _ => Err(fail(
                Code::Unsupported,
                "tbvh_get_sah_cost: not available for this layout",
            )),
        }
    }

    pub(super) fn intersect(&self, ray: &mut Ray) -> Result<i32, Code> {
        if !matches!(self, Self::Empty(_)) {
            ray.validate_protocol(self.layout(), false)?;
        }
        match self {
            Self::Loaded(g) => Ok(g.0.intersect(ray)),
            Self::Gpu(g) => Ok(g.packed().intersect(ray)),
            Self::Dobb(d) => Ok(d.1.intersect(ray)),
            Self::Empty(_) => Err(not_built()),
        }
    }

    pub(super) fn is_occluded(&self, ray: &Ray) -> Result<bool, Code> {
        if !matches!(self, Self::Empty(_)) {
            ray.validate_protocol(self.layout(), true)?;
        }
        match self {
            Self::Loaded(g) => Ok(g.0.is_occluded(ray)),
            Self::Gpu(g) => Ok(g.packed().is_occluded(ray)),
            Self::Dobb(d) => Ok(d.1.is_occluded(ray)),
            Self::Empty(_) => Err(not_built()),
        }
    }
}

fn gpu_buffer(g: &GpuBvh, which: Buffer) -> Option<SingleBuffer<'_>> {
    match which {
        Buffer::Nodes => Some(SingleBuffer::GpuNodes(g.nodes())),
        // Upstream ConvertFrom returns before allocating ordered vertices
        // when only a single leaf is emitted.
        Buffer::Triangles if !(g.nodes().len() == 1 && g.nodes()[0].right == 1 << 31) => {
            Some(SingleBuffer::Vertices(g.vertices()))
        }
        _ => None,
    }
}
