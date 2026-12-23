// Keep the geometry used to build the hierarchy separate from callbacks
// installed afterwards. An unindexed triangle tree may temporarily use
// callbacks for queries and return to its original triangles on clear.
use super::Node;
use super::{
    geometry::{Faces, Geometry, Storage},
    Bvh, BvhSlot, CustomGeometry, Index, Triangle, Vec3, VertexSlice,
};
use crate::c_api::{
    allocation::{Header, Storage as Buffer},
    Code, HandlePart,
};
use std::ops::{Deref, DerefMut};

#[derive(Default)]
pub(crate) struct ProtocolBinary<'a> {
    buffers: Option<Box<BinaryBuffers>>,
    slot: BvhSlot<'a>,
    pub(crate) callbacks: Option<&'a dyn CustomGeometry>,
    pub(crate) cache_faces: Option<&'a [[Index; 3]]>,
    original: Option<Storage<'a>>,
}

impl<'a> Deref for ProtocolBinary<'a> {
    type Target = BvhSlot<'a>;
    fn deref(&self) -> &Self::Target {
        &self.slot
    }
}

impl DerefMut for ProtocolBinary<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.slot
    }
}

impl<'a> ProtocolBinary<'a> {
    pub(crate) fn replace_cache(&mut self, next: BvhSlot<'a>) {
        *self = Self::default();
        self.slot = next;
    }

    pub(crate) fn replace_bounds(&mut self, next: Bvh<'a>) {
        self.cache_faces = None;
        self.original = None;
        self.release_buffers();
        self.slot = next.into();
        self.bind();
    }

    pub(crate) fn has_vertices(&self) -> bool {
        self.original.is_some() || self.tree().is_some_and(|tree| !tree.is_over_aabbs())
    }

    fn restore(&mut self) {
        if let Some(storage) = self.original.take() {
            self.slot.tree_mut().expect("bound triangle tree").geometry = storage;
        }
    }

    pub(crate) fn bind(&mut self) {
        self.restore();
        let Some(tree) = self.slot.tree_mut() else {
            return;
        };
        // Upstream tests indexed geometry and instances before callbacks.
        if tree.is_indexed() || tree.is_tlas() {
            return;
        }
        let source = tree.geometry.view();
        let records = source.count();
        let geometry = Geometry::Custom(self.callbacks, records).into();
        if matches!(source, Geometry::Custom(..)) {
            tree.geometry = geometry;
        } else if self.callbacks.is_some() {
            self.original = Some(std::mem::replace(&mut tree.geometry, geometry));
        }
    }

    pub(crate) fn refit_vertices(&mut self, update: impl FnOnce(&mut Bvh<'a>)) {
        self.restore();
        update(self.slot.tree_mut().expect("checked refit source"));
        self.bind();
    }

    pub(crate) fn triangles_built(&mut self) {
        self.cache_faces = None;
        self.original = None;
        self.callbacks = None;
    }
}

// Keep the same validated input through binary rebuilds and all conversions.
pub(crate) enum ProtocolInput<'a> {
    Strided(VertexSlice<'a>, Option<&'a [[Index; 3]]>),
    Mesh(&'a [Triangle]),
    Indexed(&'a [Vec3], &'a [[Index; 3]]),
}

impl<'a> ProtocolInput<'a> {
    fn geometry(&self) -> Geometry<'a> {
        match *self {
            Self::Mesh(mesh) => Geometry::Soup(mesh),
            Self::Indexed(vertices, faces) => Geometry::Indexed(vertices, faces),
            Self::Strided(vertices, faces) => Geometry::Strided(vertices, faces.map(Faces::Native)),
        }
    }

    pub(crate) fn rebuild(
        self,
        slot: &mut BvhSlot<'a>,
        settings: crate::BuildSettings,
        quick: bool,
        context: Option<crate::BvhContext<'static>>,
    ) {
        slot.construct_in(self.geometry(), settings, quick, context, None);
    }

    pub(crate) fn build(
        self,
        settings: crate::BuildSettings,
        context: Option<crate::BvhContext<'static>>,
    ) -> Bvh<'a> {
        let pool = context
            .as_ref()
            .map(super::tree::BuildPool::scheduled)
            .unwrap_or_default();
        Bvh::configured_with_pool(self.geometry(), settings, pool)
    }
}

// The live tree owns the node and permutation vectors until replacement.
// Fragments stay here between builds. Return all three to the same allocator.
pub(super) struct BinaryBuffers {
    nodes: Buffer<Node>,
    indices: Buffer<Index>,
    pub(super) fragments: Buffer<Node>,
    pub(super) spatial: Option<Box<super::hq::storage::Workspace>>,
    pub(super) hploc: Option<Box<super::hploc::Workspace>>,
    pub(super) presplit: Option<Node>,
    pub(super) counter: Option<super::scheduled::Counter>,
    pub(super) sweep: Option<Box<super::sweep::Workspace>>,
    slots: usize,
}

impl BinaryBuffers {
    fn reserve(header: &Buffer<Header>, slots: usize) -> Option<Box<Self>> {
        Some(Box::new(Self {
            spatial: None,
            sweep: None,
            hploc: None,
            presplit: None,
            counter: None,
            nodes: header.buffer(HandlePart::Nodes(slots))?,
            indices: header.buffer(HandlePart::Indices(slots / 2))?,
            fragments: header.buffer(HandlePart::Fragments(slots / 2))?,
            slots,
        }))
    }

    fn compact(
        &mut self,
        header: &Buffer<Header>,
        tree: &mut Bvh<'_>,
        enabled: bool,
    ) -> Option<()> {
        if tree.nodes[0].is_leaf() {
            return Some(());
        }
        let ctx = header
            .context
            .filter(|c| enabled && c.parallel_for.is_some());
        let tasks = crate::convert_tasks::count(tree.nodes.len(), ctx.is_some());
        let mut nodes: Buffer<Node> = header.buffer(HandlePart::Nodes(self.slots))?;
        let mut ids: Buffer<Index> = header.buffer(HandlePart::Indices(self.slots / 2))?;
        let mut jobs: Option<Buffer<super::maintenance::compact::Job>> = if tasks > 1 {
            Some(header.buffer(HandlePart::CompactJobs(
                2 * crate::convert_tasks::target(tasks),
            ))?)
        } else {
            None
        };
        let mut output = super::maintenance::compact::Buffers {
            nodes: std::mem::take(nodes.vector()),
            ids: std::mem::take(ids.vector()),
            jobs: jobs
                .as_mut()
                .map(|j| std::mem::take(j.vector()))
                .unwrap_or_default(),
        };
        super::maintenance::reorder_into(
            &mut tree.nodes,
            &mut tree.indices,
            1,
            ctx.as_ref(),
            &mut output,
        );
        if let Some(mut j) = jobs.take() {
            *j.vector() = output.jobs;
        }
        *self.nodes.vector() = output.nodes;
        *self.indices.vector() = output.ids;
        self.nodes = nodes;
        self.indices = ids;
        Some(())
    }

    pub(super) fn attach<'p>(&'p mut self, pool: &mut super::tree::BuildPool<'p>) {
        pool.nodes = std::mem::take(self.nodes.vector());
        pool.indices = std::mem::take(self.indices.vector());
        pool.supplied = Some(self);
    }
}

impl Drop for ProtocolBinary<'_> {
    fn drop(&mut self) {
        self.release_buffers();
    }
}

impl<'a> ProtocolBinary<'a> {
    fn recover_buffers(&mut self) {
        if let Some(storage) = &mut self.buffers {
            let tree = self.slot.tree_mut().expect("live binary storage");
            *storage.nodes.vector() = std::mem::take(&mut tree.nodes);
            *storage.indices.vector() = std::mem::take(&mut tree.indices);
        }
    }

    fn release_buffers(&mut self) {
        self.recover_buffers();
        self.buffers = None;
    }

    pub(crate) fn build_input(
        &mut self,
        input: ProtocolInput<'a>,
        settings: crate::BuildSettings,
        quick: bool,
        header: &mut Buffer<Header>,
    ) -> Result<(), Code> {
        let geometry = input.geometry();
        let count = geometry.count();
        let hploc = settings.use_hploc && !settings.use_full_sweep;
        let scalar = settings.use_full_sweep
            || hploc
            || (!settings.use_spatial_splits && super::SIMD_BUILD.zip(settings.simd).is_none());
        let spatial = !quick
            && !scalar
            && settings.use_spatial_splits
            && (settings.binned_bvh || super::SIMD_BUILD.zip(settings.simd).is_none())
            && header.context.is_some();
        let factor = settings.presplit_factor.filter(|_| !quick && scalar);
        let mut capacity = count;
        if let Some(factor) = factor {
            // PrepareBuild narrows the budget to signed int before reserving
            // nodes. Reject invalid casts before detaching the existing tree.
            let extra = count as f32 * factor;
            capacity = count.saturating_add(extra as usize);
            if !(0.0..2147483648.).contains(&extra) || capacity > Index::MAX as usize / 3 {
                return Err(crate::c_api::fail(
                    Code::InvalidArgument,
                    "presplit budget outside the supported index range",
                ));
            }
        }
        self.recover_buffers();
        // The ordinary handle uses the native parallel presplit preparer.
        // Explicit contexts mirror the reference's serial presplit phase.
        if !quick && !spatial && (!scalar || (factor.is_some() && header.context.is_none())) {
            self.buffers = None;
            input.rebuild(&mut self.slot, settings, quick, header.context);
            return Ok(());
        }
        let slots = crate::reload_policy::node_slots(capacity, !spatial)
            .ok_or_else(|| header.allocation_failed())?;
        if self.buffers.as_ref().is_none_or(|b| b.slots < slots) {
            self.buffers = None;
            self.buffers = Some(
                BinaryBuffers::reserve(header, slots).ok_or_else(|| header.allocation_failed())?,
            );
        }
        let mut storage = self.buffers.take().unwrap();
        let mut actual = count;
        if let Some(factor) = factor {
            let root = super::hq::presplit::prepare_supplied(
                geometry,
                factor,
                capacity,
                storage.fragments.vector(),
                header,
            )
            .ok_or_else(|| header.allocation_failed())?;
            actual = root.tri_count as usize;
            storage.presplit = Some(root);
        }
        let scheduled = header.context.is_some_and(|ctx| {
            super::tree::BuildPool::scheduled(&ctx).use_threads(actual, settings.threads)
        });
        if spatial {
            storage.spatial = Some(
                super::hq::storage::Workspace::prepare(
                    header,
                    geometry,
                    storage.fragments.vector(),
                    scheduled,
                    settings,
                )
                .ok_or_else(|| header.allocation_failed())?,
            );
        } else if !quick && hploc {
            storage.hploc = Some(
                super::hploc::Workspace::reserve(header, actual)
                    .ok_or_else(|| header.allocation_failed())?,
            );
        } else if !quick && scheduled {
            let mut counter: super::scheduled::Counter = header
                .buffer(HandlePart::NodeCounter)
                .ok_or_else(|| header.allocation_failed())?;
            counter
                .vector()
                .push(std::sync::atomic::AtomicUsize::new(2));
            storage.counter = Some(counter);
        }
        if !quick && settings.use_full_sweep && actual > 1 && header.context.is_some() {
            let fragments = storage.fragments.vector();
            let root = storage
                .presplit
                .unwrap_or_else(|| super::tree::prepare_into(geometry, fragments));
            let ctx = header.context.filter(|_| scheduled);
            storage.sweep = Some(
                super::sweep::Workspace::prepare(header, root, fragments, ctx)
                    .ok_or_else(|| header.allocation_failed())?,
            );
        }
        let failed = storage.spatial.as_ref().map(|s| s.failed.clone());
        let mut build = settings;
        if spatial {
            build.post_optimize = None;
        }
        self.slot
            .construct_in(geometry, build, quick, header.context, Some(&mut storage));
        self.buffers = Some(storage);
        if failed.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(header.allocation_failed());
        }
        if spatial {
            let tree = self.slot.tree_mut().unwrap();
            self.buffers
                .as_mut()
                .unwrap()
                .compact(header, tree, settings.threads != 1)
                .ok_or_else(|| header.allocation_failed())?;
            if let Some(iterations) = settings.post_optimize {
                tree.saved_settings = Some(Box::new(settings.into()));
                tree.optimize_in(
                    iterations,
                    8,
                    0.1,
                    settings.threads,
                    header.context.as_ref(),
                );
            }
        }
        Ok(())
    }
}
