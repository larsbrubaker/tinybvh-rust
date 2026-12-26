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

// Transient pools for loaded trees and discarded builders. Declaration
// order matches ~BVH, which releases the permutation before fragments.
pub(super) struct CacheBuffers {
    pub(super) nodes: Option<Buffer<Node>>,
    pub(super) indices: Buffer<Index>,
    pub(super) _fragments: Option<Buffer<Node>>,
}

#[derive(Default)]
pub(crate) struct ProtocolBinary<'a> {
    buffers: Option<Box<BinaryBuffers>>,
    pub(super) cache: Option<Box<CacheBuffers>>,
    pub(super) slot: BvhSlot<'a>,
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

    fn reserve_nodes(
        &mut self,
        header: &mut Buffer<Header>,
        slots: usize,
    ) -> Result<Box<BinaryBuffers>, Code> {
        if let Some(storage) = self.buffers.take().filter(|b| b.slots >= slots) {
            return Ok(storage);
        }
        BinaryBuffers::reserve(header, slots).ok_or_else(|| header.allocation_failed())
    }

    // BuildFromBounds reserves all three arrays before the first callback
    // or instance update. Only the binned split phase can submit jobs.
    pub(crate) fn build_bounds(
        &mut self,
        count: usize,
        settings: crate::BuildSettings,
        header: &mut Buffer<Header>,
        mut bounds: impl FnMut(usize) -> (Vec3, Vec3),
    ) -> Result<(), Code> {
        let slots = crate::reload_policy::node_slots(count, true)
            .ok_or_else(|| header.allocation_failed())?;
        self.recover_buffers();
        let mut storage = self.reserve_nodes(header, slots)?;
        let previous = self.slot.release_ownership();
        let mut root = Node {
            tri_count: count as Index,
            ..Node::empty()
        };
        let fragments = storage.fragments.vector();
        fragments.clear();
        fragments.extend((0..count).map(|i| {
            let (min, max) = bounds(i);
            root.grow(min, max);
            Node {
                min,
                max,
                ..Node::default()
            }
        }));
        storage.presplit = Some(root);
        let mut pool = previous.map(Bvh::into_build_pool).unwrap_or_default();
        pool.context = header.context;
        if pool.context.is_some() && pool.use_threads(count, settings.threads) {
            storage.reserve_counter(header)?;
        }
        storage.attach(&mut pool);
        let mut next = Bvh::build_in(
            Geometry::Custom(self.callbacks, count),
            settings.bounds_options(),
            settings.costs,
            settings.bins,
            pool,
        );
        next.pool = Some(storage.slots);
        self.cache_faces = None;
        self.original = None;
        self.slot = next.into();
        self.buffers = Some(storage);
        Ok(())
    }

    pub(crate) fn build_placements(
        &mut self,
        count: usize,
        settings: crate::BuildSettings,
        header: &mut Buffer<Header>,
        mut placements: Vec<super::Instance<'a>>,
        mut update: impl FnMut(usize) -> super::Instance<'a>,
    ) -> Result<(), Code> {
        self.build_bounds(count, settings, header, |i| {
            let instance = update(i);
            let bounds = instance.bounds();
            placements.push(instance);
            bounds
        })?;
        self.slot.tree_mut().unwrap().geometry = Storage::Instances(placements.into());
        Ok(())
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

    // Called before detaching a binary tree or any converted layout. Full
    // sweep and H-PLOC take precedence over spatial construction, which
    // ignores the presplit flag for both SBVH and Bonsai HQ.
    pub(crate) fn presplit_budget(
        &self,
        settings: crate::BuildSettings,
        quick: bool,
    ) -> Result<(Option<f32>, usize), Code> {
        let n = self.geometry().count();
        let factor = settings.presplit_factor.filter(|_| {
            !quick
                && (settings.use_full_sweep || settings.use_hploc || !settings.use_spatial_splits)
        });
        let Some(f) = factor else {
            return Ok((None, n));
        };
        // PrepareBuild narrows the budget to signed int before reserving nodes.
        let extra = n as f32 * f;
        let capacity = if (0.0..2147483648.).contains(&extra) {
            crate::reload_policy::presplit_capacity(n, extra as usize, Index::MAX as usize)
        } else {
            None
        };
        capacity.map(|c| (factor, c)).ok_or_else(|| {
            crate::c_api::fail(
                Code::InvalidArgument,
                "presplit budget outside the supported index range",
            )
        })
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
    ) -> Result<Bvh<'a>, Code> {
        self.presplit_budget(settings, false)?;
        let pool = context
            .as_ref()
            .map(super::tree::BuildPool::scheduled)
            .unwrap_or_default();
        Ok(Bvh::configured_with_pool(self.geometry(), settings, pool))
    }
}

// The live tree owns the node and permutation vectors until replacement.
// Fragments stay here between builds. Return all three to the same allocator.
pub(super) struct BinaryBuffers {
    pub(super) nodes: Buffer<Node>,
    pub(super) indices: Buffer<Index>,
    pub(super) fragments: Buffer<Node>,
    pub(super) avx: Option<Buffer<std::sync::atomic::AtomicU32>>,
    pub(super) spatial: Option<Box<super::hq::storage::Workspace>>,
    pub(super) hploc: Option<Box<super::hploc::Workspace>>,
    pub(super) presplit: Option<Node>,
    pub(super) counter: Option<super::scheduled::Counter>,
    pub(super) sweep: Option<Box<super::sweep::Workspace>>,
    pub(super) bonsai_ready: bool,
    pub(super) bonsai_temporary: Option<Buffer<Index>>,
    pub(super) slots: usize,
}

impl BinaryBuffers {
    fn reserve_counter(&mut self, header: &mut Buffer<Header>) -> Result<(), Code> {
        let mut counter: super::scheduled::Counter = header
            .buffer(HandlePart::NodeCounter)
            .ok_or_else(|| header.allocation_failed())?;
        counter
            .vector()
            .push(std::sync::atomic::AtomicUsize::new(2));
        self.counter = Some(counter);
        Ok(())
    }
    fn reserve(header: &Buffer<Header>, slots: usize) -> Option<Box<Self>> {
        let nodes = header.buffer(HandlePart::Nodes(slots))?;
        let indices = header.buffer(HandlePart::Indices(slots / 2))?;
        let fragments = header.buffer(HandlePart::Fragments(slots / 2))?;
        Some(Self::new(nodes, indices, fragments, slots))
    }
    pub(super) fn new(
        nodes: Buffer<Node>,
        indices: Buffer<Index>,
        fragments: Buffer<Node>,
        slots: usize,
    ) -> Box<Self> {
        Box::new(Self {
            bonsai_ready: false,
            bonsai_temporary: None,
            avx: None,
            spatial: None,
            sweep: None,
            hploc: None,
            presplit: None,
            counter: None,
            nodes,
            indices,
            fragments,
            slots,
        })
    }

    pub(super) fn attach<'p>(&'p mut self, pool: &mut super::tree::BuildPool<'p>) {
        pool.nodes = std::mem::take(self.nodes.vector());
        pool.indices = std::mem::take(self.indices.vector());
        pool.supplied = Some(self);
    }
}

pub(super) fn compact_supplied(
    old_nodes: &mut Buffer<Node>,
    old_indices: &mut Buffer<Index>,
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
    let mut nodes: Buffer<Node> = header.buffer(HandlePart::Nodes(old_nodes.slots()))?;
    let mut ids: Buffer<Index> = header.buffer(HandlePart::Indices(
        (old_nodes.slots() / 2).max(tree.indices.len()),
    ))?;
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
        crate::MaintenanceSlicing::default(),
        usize::from(ctx.is_none()),
        ctx.as_ref(),
        &mut output,
    );
    if let Some(mut j) = jobs.take() {
        *j.vector() = output.jobs;
    }
    *old_nodes.vector() = output.nodes;
    *old_indices.vector() = output.ids;
    *old_nodes = nodes;
    *old_indices = ids;
    Some(())
}

impl Drop for ProtocolBinary<'_> {
    fn drop(&mut self) {
        self.release_buffers();
    }
}

impl<'a> ProtocolBinary<'a> {
    fn recover_buffers(&mut self) {
        if let Some(mut cache) = self.cache.take() {
            // A failed load without embedded vertices owns the buffers but
            // has no tree. Discarded builders have already released nodes.
            if let Some(tree) = self.slot.release_ownership() {
                if let Some(nodes) = &mut cache.nodes {
                    *nodes.vector() = tree.nodes;
                }
                *cache.indices.vector() = tree.indices;
            }
            self.original = None;
        }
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

    fn detach_builder(&mut self, keep_fragments: bool) -> std::io::Result<()> {
        let buffers = self.buffers.take().ok_or_else(super::cache::invalid)?;
        let BinaryBuffers {
            nodes,
            indices,
            fragments,
            ..
        } = *buffers;
        self.cache = Some(Box::new(CacheBuffers {
            nodes: Some(nodes),
            indices,
            _fragments: keep_fragments.then_some(fragments),
        }));
        Ok(())
    }

    // DOBB always compacts before pairing, even for an ordered source.
    #[allow(dead_code, reason = "DOBB is single precision only")]
    pub(crate) fn compact_for_dobb(
        &mut self,
        header: &mut Buffer<Header>,
        enabled: bool,
    ) -> Result<(), Code> {
        let storage = self.buffers.as_mut().expect("supplied binary pools");
        let tree = self.slot.tree_mut().unwrap();
        compact_supplied(
            &mut storage.nodes,
            &mut storage.indices,
            header,
            tree,
            enabled,
        )
        .ok_or_else(|| header.allocation_failed())?;
        tree.ordered = true;
        Ok(())
    }

    pub(crate) fn prepare_wide_build(
        &mut self,
        header: &Buffer<Header>,
        discard: bool,
    ) -> std::io::Result<()> {
        if discard {
            // BVH4_CPU::Build releases fragments before ConvertFrom.
            self.detach_builder(false)?;
        }
        self.prepare_wide(header, 4)
    }

    pub(crate) fn prepare_wide_edit(
        &mut self,
        header: &Buffer<Header>,
        discard: bool,
    ) -> std::io::Result<()> {
        if discard {
            // Refit and Optimize call ConvertFrom directly. If discard was
            // enabled after Build, the fragments survive until ~BVH.
            self.detach_builder(true)?;
        }
        self.prepare_wide(header, 4)
    }

    // AMD4, AMD8 and CWBVH call SplitLeafs only during Build. GPU4
    // always goes straight to MBVH::ConvertFrom. All four Optimize
    // paths recollapse the existing leaves without another split pass.
    // In both cases ConvertFrom requires an ordered binary source.
    #[allow(dead_code, reason = "GPU layouts only use the f32 instantiation")]
    pub(crate) fn prepare_gpu_build(
        &mut self,
        header: &Buffer<Header>,
        limit: Index,
        editing: bool,
    ) -> std::io::Result<()> {
        self.prepare_wide(header, if editing { 0 } else { limit })
    }

    pub(crate) fn prepare_wide_cache(
        &mut self,
        header: &Buffer<Header>,
        limit: Index,
    ) -> std::io::Result<()> {
        self.prepare_wide(header, limit)
    }

    // Loaded trees start without a trusted leaf-size hint. A direct build
    // can skip the reachability pass if its leaves are already small enough.
    fn prepare_wide(&mut self, header: &Buffer<Header>, limit: Index) -> std::io::Result<()> {
        use super::{
            cache::{invalid, require},
            maintenance::split_into,
        };
        use std::io::ErrorKind::OutOfMemory;
        let (nodes, indices) = if let Some(storage) = &mut self.buffers {
            (&mut storage.nodes, &mut storage.indices)
        } else {
            let cache = self.cache.as_mut().ok_or_else(invalid)?;
            (
                cache.nodes.as_mut().ok_or_else(invalid)?,
                &mut cache.indices,
            )
        };
        let tree = self.slot.tree_mut().ok_or_else(invalid)?;
        if !tree.ordered {
            let threaded = tree.conversion_threads() != 1;
            compact_supplied(nodes, indices, header, tree, threaded).ok_or(OutOfMemory)?;
            tree.ordered = true;
        }
        if limit != 0 && (tree.leaf_limit == 0 || tree.leaf_limit > limit) {
            let count = tree.nodes.len();
            let mut reachable: Buffer<u8> = header
                .buffer(HandlePart::Reachable(count))
                .ok_or(OutOfMemory)?;
            reachable.vector().resize(count, 0u8);
            require(split_into(
                &mut tree.nodes,
                limit,
                reachable.vector(),
                nodes.slots(),
            ))?;
            tree.leaf_limit = limit;
        }
        Ok(())
    }

    // Once MBVH conversion has finished, emission only needs the
    // geometry and the primitive permutation from the source.
    pub(crate) fn discard_nodes(&mut self) {
        let cache = self.cache.as_mut().expect("discardable binary pools");
        if let Some(mut nodes) = cache.nodes.take() {
            let tree = self.slot.tree_mut().expect("live binary tree");
            *nodes.vector() = std::mem::take(&mut tree.nodes);
        }
    }

    // ConvertFrom replaces the discarded MBVH with an empty one. Release
    // the primitive permutation and reset the binary source for a rebuild.
    pub(crate) fn discard_indices(&mut self) {
        debug_assert!(self.cache.as_ref().is_some_and(|c| c.nodes.is_none()));
        *self = Self::default();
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
        let simd = !quick
            && !scalar
            && (!settings.use_spatial_splits || !settings.binned_bvh)
            && super::SIMD_BUILD.zip(settings.simd).is_some();
        let supplied_simd = simd && header.context.is_some();
        let (factor, capacity) = input.presplit_budget(settings, quick)?;
        self.recover_buffers();
        // The ordinary handle uses the native parallel presplit preparer.
        // Explicit contexts mirror the reference's serial presplit phase.
        if !quick
            && !spatial
            && !supplied_simd
            && (!scalar || (factor.is_some() && header.context.is_none()))
        {
            self.buffers = None;
            input.rebuild(&mut self.slot, settings, quick, header.context);
            return Ok(());
        }
        let slots = if supplied_simd && settings.use_spatial_splits {
            crate::reload_policy::fragment_slots(count, count / 2)
        } else {
            crate::reload_policy::node_slots(capacity, !spatial)
        }
        .ok_or_else(|| header.allocation_failed())?;
        let mut storage = self.reserve_nodes(header, slots)?;
        let mut actual = count;
        if let Some(factor) = factor.filter(|_| scalar) {
            let root = super::tree::prepare_into(geometry, storage.fragments.vector());
            let root = super::hq::presplit::prepare_supplied(
                geometry,
                factor,
                capacity,
                root,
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
            storage.reserve_counter(header)?;
        }
        if supplied_simd {
            let builder = settings.simd.unwrap();
            if scheduled && builder == crate::SimdBuilder::Avx {
                let mut scratch: Buffer<std::sync::atomic::AtomicU32> = header
                    .buffer(HandlePart::AvxScratch(capacity))
                    .ok_or_else(|| header.allocation_failed())?;
                scratch.vector().resize_with(capacity, Default::default);
                storage.avx = Some(scratch);
            }
            // SIMD prepares its bounds and creates the counter before
            // presplitting. The scalar builders decide after splitting.
            let mut root = super::SIMD_PREPARE.unwrap()(
                geometry,
                builder,
                storage.fragments.vector(),
                header.context.as_ref().filter(|_| scheduled),
            );
            if let Some(factor) = factor {
                root = super::hq::presplit::prepare_supplied(
                    geometry,
                    factor,
                    capacity,
                    root,
                    storage.fragments.vector(),
                    header,
                )
                .ok_or_else(|| header.allocation_failed())?;
            }
            storage.presplit = Some(root);
            if !settings.binned_bvh {
                storage.bonsai_ready = super::SUPPLIED_BONSAI.unwrap()(
                    header,
                    &mut storage,
                    geometry,
                    settings,
                    scheduled,
                )
                .ok_or_else(|| header.allocation_failed())?;
            }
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
        let defer_optimize = !quick && header.context.is_some() && settings.post_optimize.is_some();
        if defer_optimize {
            build.post_optimize = None;
        }
        self.slot
            .construct_in(geometry, build, quick, header.context, Some(&mut storage));
        debug_assert!(storage.bonsai_temporary.is_none());
        self.buffers = Some(storage);
        if failed.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(header.allocation_failed());
        }
        if spatial {
            let tree = self.slot.tree_mut().unwrap();
            let storage = self.buffers.as_mut().unwrap();
            compact_supplied(
                &mut storage.nodes,
                &mut storage.indices,
                header,
                tree,
                settings.threads != 1,
            )
            .ok_or_else(|| header.allocation_failed())?;
        }
        if let Some(iterations) = settings.post_optimize.filter(|_| defer_optimize) {
            let tree = self.slot.tree_mut().unwrap();
            tree.saved_settings = Some(Box::new(settings.into()));
            tree.optimize_handle(iterations, settings.threads, header)?;
        }
        Ok(())
    }
}
