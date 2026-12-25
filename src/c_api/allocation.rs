// Caller-owned storage for the protocol handle, layout and TLAS list.
// Keep the allocation typed until the elements have been dropped.
use super::{fail, Code, DoubleHandle, Layout, Settings, SingleHandle};
use crate::{BvhContext, CpuKernel};
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

/// Storage requests made by protocol handles.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HandlePart {
    Header,
    Layout(Layout),
    /// One reference per bottom-level handle, including unused entries.
    BlasList(usize),
    /// Binary node slots, including the unused second slot.
    Nodes(usize),
    /// Two child bounds and references per binary GPU node.
    GpuNodes(usize),
    /// Per-binary-node costs and breadth-first queue for DOBB widening.
    DobbDecisions(usize),
    DobbOrder(usize),
    /// Projected bounds, packed oriented nodes and primitive order.
    DobbSideband(usize),
    DobbNodes(usize),
    DobbIndices(usize),
    /// Ordered four-word vertex records (three per reference).
    GpuVertices(usize),
    /// Primitive permutation in the selected index width.
    Indices(usize),
    /// Native CPU cache lines (64 bytes) and GPU blocks (16 bytes).
    CpuLines(usize),
    GpuBlocks(usize),
    /// Leaf splitting, wide collapse, breadth-first decoding and CPU block layout.
    Reachable(usize),
    WideCosts(usize),
    WideDistribution(usize),
    WideFirst(usize),
    WideCount(usize),
    WideFlags(usize),
    WideOutputCounts(usize),
    WideNodes(usize),
    WideSources(usize),
    WideStarts(usize),
    WideRoots(usize),
    CpuLevels(usize),
    CpuSubtrees(usize),
    CpuBlocks(usize),
    CpuBase(usize),
    CpuOrder(usize),
    CpuStack(usize),
    /// Separate CWBVH triangle stream in 16-byte blocks.
    GpuTriangleBlocks(usize),
    /// Output triangle IDs and pending node fields for eight-way GPU conversion.
    GpuTriangleOrder(usize),
    GpuStackNodes(usize),
    GpuStackAddresses(usize),
    GpuStackParents(usize),
    /// Embedded cache records, measured in bytes to preserve padding.
    CacheVertices(usize),
    CacheFaces(usize),
    /// Per-primitive bounds for splitting.
    Fragments(usize),
    /// Ping-pong spatial partition records, including split slack.
    SpatialTemporary(usize),
    /// Next spatial fragment after the original triangles.
    FragmentCounter,
    /// Horizontal spatial binning scratch, shared by successive local nodes.
    SpatialBounds(usize),
    SpatialEnter(usize),
    SpatialExit(usize),
    /// Five index fields per possible compaction subtree.
    CompactJobs(usize),
    /// One grid histogram per input slice.
    BonsaiHistogram(usize),
    /// Occupied cell spans. Each Rust node holds a start and count.
    BonsaiCells(usize),
    /// Cell processing order followed by promotion counts.
    BonsaiOrder(usize),
    /// Copies of the roots surviving the pruning pass.
    BonsaiPromoted(usize),
    /// Free sibling pairs, with one spare entry as in BuildBonsaiTrees.
    BonsaiVacated(usize),
    /// Two classification bytes per possible Bonsai HQ fragment.
    BonsaiMasks(usize),
    /// Per-slice summaries for a partition and its two children.
    BonsaiParts(usize),
    /// A partition submitted to a caller worker.
    BonsaiTask,
    /// Start of each cell after removing gaps.
    BonsaiOffsets(usize),
    /// Parallel AVX scatter, one atomic primitive ID per budgeted fragment.
    AvxScratch(usize),
    /// One priority per original triangle.
    PresplitPriorities(usize),
    /// One piece count per possible fragment, including spare slots.
    PresplitCounts(usize),
    /// H-PLOC leaves followed by temporary interior nodes.
    HplocTree(usize),
    /// Low and high 32-bit words of each Morton key.
    HplocKeys(usize),
    /// Distance between adjacent Morton codes.
    HplocDeltas(usize),
    /// H-PLOC cluster lists, radix scratch, parents and list sizes.
    HplocClusters(usize),
    /// Next sibling pair for a scheduled binary build.
    NodeCounter,
    /// Parent-linked nodes, including the replacement during Compact.
    VerboseNodes(usize),
    /// Gain and destination for each possible reinsertion.
    OptimizeGains(usize),
    OptimizeTargets(usize),
    /// Ownership claims and child arrival flags during parallel refit.
    OptimizeClaims(usize),
    OptimizeArrivals(usize),
    /// Cycle detection, winning nodes and leaf work list.
    OptimizeMoving(usize),
    OptimizeJump(usize),
    OptimizeWinners(usize),
    OptimizeLeaves(usize),
    /// Partial cost and winner count per scheduler slice.
    OptimizePartial(usize),
    OptimizeCounts(usize),
    /// Depth-first leaf reordering after optimization.
    SortIndices(usize),
    SortStack(usize),
    /// Full sweep partition flags, one per input primitive.
    SweepFlags(usize),
    /// Stable sort output for one axis.
    SweepIndices(usize),
    /// Surface areas for the right-to-left pass.
    SweepCosts(usize),
    /// Sorted bounds and primitive IDs for one axis.
    SweepBounds(usize),
    /// Temporary records for stable partitioning.
    SweepTemporary(usize),
}

impl HandlePart {
    /// Minimum capacity of the requested vector in elements.
    pub fn count(self) -> usize {
        match self {
            Self::Header
            | Self::Layout(_)
            | Self::NodeCounter
            | Self::FragmentCounter
            | Self::BonsaiTask => 1,
            Self::BlasList(n)
            | Self::Nodes(n)
            | Self::GpuNodes(n)
            | Self::DobbDecisions(n)
            | Self::DobbOrder(n)
            | Self::DobbSideband(n)
            | Self::DobbNodes(n)
            | Self::DobbIndices(n)
            | Self::GpuVertices(n)
            | Self::Indices(n)
            | Self::CpuLines(n)
            | Self::Reachable(n)
            | Self::WideCosts(n)
            | Self::WideDistribution(n)
            | Self::WideFirst(n)
            | Self::WideCount(n)
            | Self::WideFlags(n)
            | Self::WideOutputCounts(n)
            | Self::WideNodes(n)
            | Self::WideSources(n)
            | Self::WideStarts(n)
            | Self::WideRoots(n)
            | Self::CpuLevels(n)
            | Self::CpuSubtrees(n)
            | Self::CpuBlocks(n)
            | Self::CpuBase(n)
            | Self::CpuOrder(n)
            | Self::CpuStack(n)
            | Self::GpuBlocks(n)
            | Self::GpuTriangleBlocks(n)
            | Self::GpuTriangleOrder(n)
            | Self::GpuStackNodes(n)
            | Self::GpuStackAddresses(n)
            | Self::GpuStackParents(n)
            | Self::CacheVertices(n)
            | Self::CacheFaces(n)
            | Self::Fragments(n)
            | Self::SpatialTemporary(n)
            | Self::CompactJobs(n)
            | Self::SpatialBounds(n)
            | Self::SpatialEnter(n)
            | Self::SpatialExit(n)
            | Self::BonsaiHistogram(n)
            | Self::BonsaiCells(n)
            | Self::BonsaiOrder(n)
            | Self::BonsaiMasks(n)
            | Self::BonsaiParts(n)
            | Self::BonsaiOffsets(n)
            | Self::BonsaiPromoted(n)
            | Self::BonsaiVacated(n)
            | Self::AvxScratch(n)
            | Self::PresplitPriorities(n)
            | Self::PresplitCounts(n)
            | Self::HplocTree(n)
            | Self::HplocKeys(n)
            | Self::HplocDeltas(n)
            | Self::HplocClusters(n)
            | Self::VerboseNodes(n)
            | Self::OptimizeGains(n)
            | Self::OptimizeTargets(n)
            | Self::OptimizeClaims(n)
            | Self::OptimizeArrivals(n)
            | Self::OptimizeMoving(n)
            | Self::OptimizeJump(n)
            | Self::OptimizeWinners(n)
            | Self::OptimizeLeaves(n)
            | Self::OptimizePartial(n)
            | Self::OptimizeCounts(n)
            | Self::SortIndices(n)
            | Self::SortStack(n)
            | Self::SweepFlags(n)
            | Self::SweepIndices(n)
            | Self::SweepCosts(n)
            | Self::SweepBounds(n)
            | Self::SweepTemporary(n) => n,
        }
    }
}

/// Supply the actual handle storage and TLAS reference lists. Rust object
/// sizes can differ from the C++ objects. Binary Quick, H-PLOC, scalar and SIMD binned,
/// full sweep, spatial, Bonsai and Bonsai HQ builds request nodes, indices, fragments
/// and applicable scratch for scheduling, presplitting, grid construction, pruning,
/// adaptive partitioning and top-tree selection.
/// TLAS, custom and AABB builds reserve all three arrays before computing bounds.
/// Binary loads request nodes, primitive IDs and any embedded geometry.
/// Conversions from binary caches into wide CPU and GPU layouts request
/// wide nodes, conversion scratch and retained CPU lines or GPU blocks.
/// Native packed loads request CPU lines or GPU blocks and any separate
/// CWBVH triangle stream.
/// Binary GPU builds also request converted nodes and ordered vertices.
/// DOBB requests binary and wide nodes, widening decisions, queue entries,
/// projected bounds and the final oriented nodes and primitive IDs.
/// Binary and binary GPU optimization also request verbose nodes, reinsertion
/// scratch and depth-first sorting storage.
/// Other layouts and auxiliary scratch can still use separate storage.
pub trait HandleAllocator: Send + Sync + 'static {
    /// Return a vector with capacity for [HandlePart::count] elements or
    /// `None` on failure. The handle clears any existing contents and
    /// returns undersized buffers through [Self::release] before reporting failure.
    fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>>;

    /// Receive the same vector after its contents are dropped. On destruction
    /// the layout is released first, then the BLAS list and finally the header.
    fn release<T>(&self, _part: HandlePart, storage: Vec<T>) {
        drop(storage);
    }
}

pub(crate) struct Header {
    pub(crate) context: Option<BvhContext<'static>>,
    pub(super) settings: Settings,
    pub(super) kernel: CpuKernel,
    pub(super) broken: bool,
    pub(super) packed_prim_count: u64,
}

pub(super) struct System;
impl HandleAllocator for System {
    fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
        let mut v = Vec::new();
        v.try_reserve_exact(part.count()).ok()?;
        Some(v)
    }
}

// Erase the allocator without tying its lifetime to borrowed geometry.
// A shorter-lived TLAS can safely borrow a longer-lived BLAS.
pub(crate) trait Provide<T> {
    fn request(&self, part: HandlePart) -> Option<Vec<T>>;
    fn recycle(&self, part: HandlePart, v: Vec<T>);
}
impl<T, A: HandleAllocator> Provide<T> for A {
    fn request(&self, part: HandlePart) -> Option<Vec<T>> {
        self.allocate(part)
    }
    fn recycle(&self, part: HandlePart, v: Vec<T>) {
        self.release(part, v)
    }
}
#[cfg(target_has_atomic = "64")]
pub(crate) type Claim = std::sync::atomic::AtomicU64;
#[cfg(not(target_has_atomic = "64"))]
pub(crate) type Claim = std::sync::Mutex<u64>;

#[allow(
    private_bounds,
    reason = "Only the protocol can request private layout types. The builders use typed node and index buffers."
)]
pub(crate) trait Pool:
    Send
    + Sync
    + Provide<Header>
    + Provide<crate::WideNode<4>>
    + Provide<crate::WideNode<8>>
    + Provide<crate::double::WideNode<4>>
    + Provide<crate::CacheLine>
    + Provide<crate::double::CacheLine>
    + Provide<[u32; 4]>
    + Provide<crate::GpuNode>
    + Provide<crate::DobbNode>
    + Provide<crate::single::dobb::Decision>
    + Provide<crate::single::dobb::Side>
    + Provide<[f32; 4]>
    + Provide<crate::VerboseNode>
    + Provide<crate::double::VerboseNode>
    + Provide<Claim>
    + Provide<u8>
    + Provide<crate::Node>
    + Provide<crate::double::Node>
    + Provide<crate::single::Fragment>
    + Provide<crate::double::Fragment>
    + Provide<crate::single::maintenance::compact::Job>
    + Provide<crate::double::maintenance::compact::Job>
    + Provide<std::sync::atomic::AtomicU8>
    + Provide<crate::single::bonsai_hq::context::Job>
    + Provide<[[crate::Node; 2]; 2]>
    + Provide<u32>
    + Provide<u64>
    + Provide<usize>
    + Provide<std::sync::atomic::AtomicUsize>
    + Provide<std::sync::atomic::AtomicBool>
    + Provide<std::sync::atomic::AtomicU32>
    + Provide<f32>
    + Provide<f64>
    + Provide<crate::single::sweep::Entry>
    + Provide<crate::double::sweep::Entry>
    + for<'a> Provide<super::single::Tree<'a>>
    + for<'a> Provide<super::handle::Tree<'a>>
    + for<'a> Provide<&'a SingleHandle<'a>>
    + for<'a> Provide<&'a DoubleHandle<'a>>
{
}
impl<A: HandleAllocator> Pool for A {}

pub(crate) struct Storage<T>
where
    dyn Pool: Provide<T>,
{
    values: Vec<T>,
    owner: Option<Arc<dyn Pool>>,
    part: HandlePart,
}

impl<T> Storage<T>
where
    dyn Pool: Provide<T>,
{
    fn request(
        part: HandlePart,
        owner: Option<Arc<dyn Pool>>,
        fill: impl FnOnce(&mut Vec<T>, usize) -> bool,
    ) -> Option<Self> {
        let values = match &owner {
            Some(a) => <dyn Pool as Provide<T>>::request(&**a, part)?,
            None => System.allocate(part)?,
        };
        let capacity = values.capacity();
        let mut storage = Self {
            values,
            owner,
            part,
        };
        fill(&mut storage.values, capacity).then_some(storage)
    }
    pub(crate) fn scratch(header: Option<&Storage<Header>>, part: HandlePart) -> Option<Self> {
        if let Some(header) = header {
            return header.buffer(part);
        }
        Self::request(part, None, |_, n| n >= part.count())
    }
    pub(crate) fn vector(&mut self) -> &mut Vec<T> {
        &mut self.values
    }
    pub(crate) fn slots(&self) -> usize {
        self.part.count()
    }
    pub(crate) fn as_slice(&self) -> &[T] {
        &self.values
    }
}

impl Storage<Header> {
    pub(crate) fn has_allocator(&self) -> bool {
        self.owner.is_some()
    }
    pub(crate) fn verbose_too_deep(&mut self) -> Code {
        self.broken = true;
        fail(Code::Fatal,"Fatal error in cpp-reference/tiny_bvh_base.h, line 5065:\nBVH_Verbose::ConvertFrom( .. ), tree too deep.\n")
    }
    pub(crate) fn allocation_failed(&mut self) -> Code {
        self.broken = true;
        fail(Code::OutOfMemory, "Fatal error in cpp-reference/tiny_bvh_base.h, line 2439:\nBVHBase::AlignedAlloc( .. ), out of memory.\n")
    }
}
impl<U> Storage<U>
where
    dyn Pool: Provide<U>,
{
    pub(crate) fn buffer<T>(&self, part: HandlePart) -> Option<Storage<T>>
    where
        dyn Pool: Provide<T>,
    {
        Storage::request(part, self.owner.clone(), |v, n| {
            super::storage_init::empty(v, n, part.count())
        })
    }
}
impl Storage<Header> {
    pub(super) fn copy_blases<T: Copy>(&self, blases: &[T]) -> Option<Storage<T>>
    where
        dyn Pool: Provide<T>,
    {
        Storage::request(
            HandlePart::BlasList(blases.len()),
            self.owner.clone(),
            |v, n| super::storage_init::list(v, n, blases),
        )
    }
}
impl<T> Deref for Storage<T>
where
    dyn Pool: Provide<T>,
{
    type Target = T;
    fn deref(&self) -> &T {
        &self.values[0]
    }
}
impl<T> DerefMut for Storage<T>
where
    dyn Pool: Provide<T>,
{
    fn deref_mut(&mut self) -> &mut T {
        &mut self.values[0]
    }
}
impl<T> Drop for Storage<T>
where
    dyn Pool: Provide<T>,
{
    fn drop(&mut self) {
        if let Some(owner) = &self.owner {
            self.values.clear();
            <dyn Pool as Provide<T>>::recycle(
                &**owner,
                self.part,
                std::mem::take(&mut self.values),
            );
        }
    }
}

pub(super) fn create<T>(
    layout: Layout,
    tree: T,
    context: Option<BvhContext<'static>>,
    owner: Option<Arc<dyn Pool>>,
) -> Result<(Storage<T>, Storage<Header>), Code>
where
    dyn Pool: Provide<T>,
{
    // Complete rollback before entering a possibly reentrant error handler.
    let acquire = || {
        let header = Storage::<Header>::request(HandlePart::Header, owner.clone(), |v, n| {
            super::storage_init::single(
                v,
                n,
                Header {
                    context,
                    settings: Settings::default(),
                    kernel: CpuKernel::native(),
                    broken: false,
                    packed_prim_count: 0,
                },
            )
        })?;
        let object = Storage::request(HandlePart::Layout(layout), owner, |v, n| {
            super::storage_init::single(v, n, tree)
        })?;
        Some((object, header))
    };
    acquire().ok_or_else(|| fail(Code::OutOfMemory, "tbvh_create: out of memory"))
}
