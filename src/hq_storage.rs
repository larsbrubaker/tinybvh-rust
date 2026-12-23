// PrepareHQBuild dispatches the fragment loop before requesting the
// partition array. A refused array must never launch subdivision jobs.
use super::{schedule, Fragment, Geometry, Index, Node};
use crate::c_api::{
    allocation::{Header, Storage},
    HandlePart,
};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

type Counter = Storage<AtomicUsize>;
pub(super) struct Counters {
    nodes: Counter,
    fragments: Counter,
    slots: usize,
    failed: Arc<std::sync::atomic::AtomicBool>,
}
impl Counters {
    pub(super) fn bins(&self) -> Option<Bins> {
        Some(Bins {
            bounds: self.nodes.buffer(HandlePart::SpatialBounds(self.slots))?,
            enter: self.nodes.buffer(HandlePart::SpatialEnter(self.slots))?,
            exit: self.nodes.buffer(HandlePart::SpatialExit(self.slots))?,
        })
    }
    pub(super) fn reject(&self) {
        self.failed.store(true, Ordering::Relaxed);
    }
    // Each job publishes its new nodes and final leaf references once.
    // Child roots belong to the submitting job. References include unclipped
    // triangles so the reference counter starts at zero.
    pub(super) fn publish(&self, new_nodes: usize, references: usize) {
        self.nodes.fetch_add(new_nodes, Ordering::Relaxed);
        if references != 0 {
            self.fragments.fetch_add(references, Ordering::Relaxed);
        }
    }
    pub(super) fn finish(&self, nodes: usize, fragments: usize) {
        assert_eq!(self.nodes.load(Ordering::Relaxed), nodes);
        assert_eq!(self.fragments.load(Ordering::Relaxed), fragments);
    }
}

pub(in super::super) struct Workspace {
    pub(in super::super) failed: Arc<std::sync::atomic::AtomicBool>,
    pub(super) root: Node,
    pub(super) jobs: Option<schedule::Jobs>,
    pub(super) src: Vec<Fragment>,
    pub(super) tmp: Storage<Fragment>,
}
impl Workspace {
    pub(in super::super) fn prepare(
        header: &Storage<Header>,
        geometry: Geometry<'_>,
        bounds: &mut Vec<Node>,
        scheduled: bool,
        settings: crate::BuildSettings,
    ) -> Option<Box<Self>> {
        let n = geometry.count();
        let capacity = n + n / 2;
        let (root, mut jobs) = if scheduled {
            bounds.clear();
            bounds.resize(n, Node::default());
            let (root, jobs) =
                schedule::prepare(geometry, bounds, |b, _| b, header.context.as_ref().unwrap());
            (root, Some(jobs))
        } else {
            (super::super::tree::prepare_into(geometry, bounds), None)
        };
        // Rust alternates two dense fragment spans instead of indirect
        // indices into a shared array. The active prefix holds original triangles.
        let mut tmp: Storage<Fragment> = header.buffer(HandlePart::SpatialTemporary(capacity))?;
        tmp.vector().resize(capacity, Fragment::default());
        let failed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        if let Some(j) = &mut jobs {
            let counter = |part, value| {
                let mut storage: Counter = header.buffer(part)?;
                storage.vector().push(AtomicUsize::new(value));
                Some(storage)
            };
            j.counters = Some(Arc::new(Counters {
                failed: failed.clone(),
                slots: crate::hq_tasks::bin_slots(settings.hq_bins as usize),
                nodes: counter(HandlePart::NodeCounter, 2)?,
                fragments: counter(HandlePart::FragmentCounter, 0)?,
            }));
            if n > settings.hq_leaf_prims as usize && crate::hq_tasks::bins(n) > 1 {
                j.scratch = Some(j.counters.as_ref().unwrap().bins()?);
            }
        }
        let mut src = Vec::with_capacity(capacity);
        src.extend(bounds.iter().enumerate().map(|(id, &bounds)| Fragment {
            bounds,
            id: id as Index,
            clipped: false,
        }));
        src.resize(capacity, Fragment::default());
        Some(Box::new(Self {
            failed,
            root,
            jobs,
            src,
            tmp,
        }))
    }
}

pub(super) struct Bins {
    bounds: Storage<Node>,
    enter: Storage<Index>,
    exit: Storage<Index>,
}
impl Bins {
    // The object pass assigns all axes of a slice to one job. The spatial
    // pass assigns each axis separately. Both reduce in slice order.
    pub(super) fn reduce<const B: usize, const NEON: bool>(
        &mut self,
        count: usize,
        active: usize,
        axes: usize,
        ctx: &crate::BvhContext<'_>,
        fill: impl Fn(usize, &mut [[super::Bin<NEON>; B]; 3]) + Sync,
    ) -> [[super::Bin<NEON>; B]; 3] {
        let len = count * 3 * active;
        let stride = axes * active;
        let (bounds, enter, exit) = (
            self.bounds.vector(),
            self.enter.vector(),
            self.exit.vector(),
        );
        bounds.resize(len, Node::default());
        enter.resize(len, 0);
        exit.resize(len, 0);
        let mut jobs: Vec<_> = bounds
            .chunks_mut(stride)
            .zip(enter.chunks_mut(stride))
            .zip(exit.chunks_mut(stride))
            .enumerate()
            .collect();
        crate::context::dispatch(&mut jobs, 1, Some(ctx), |batch| {
            for (i, ((b, e), x)) in batch {
                let mut bins = [[super::Bin::empty(); B]; 3];
                fill(*i, &mut bins);
                for k in 0..stride {
                    let v = bins[(*i * axes + k / active) % 3][k % active];
                    b[k] = v.bounds;
                    e[k] = v.enter as Index;
                    x[k] = v.exit as Index;
                }
            }
        });
        let mut bins = [[super::Bin::empty(); B]; 3];
        for i in 0..len {
            let dst = &mut bins[i / active % 3][i % active];
            dst.bounds = super::Bin::<NEON>::merge(dst.bounds, bounds[i]);
            dst.enter += enter[i] as usize;
            dst.exit += exit[i] as usize;
        }
        bins
    }
}

use super::union;
// Initialize independent contiguous ranges. Combining the per-range bounds
// in ascending order retains the last input's sign on equal zero extrema.
pub(super) fn native(g: Geometry<'_>, capacity: usize, workers: usize) -> (Node, Vec<Fragment>) {
    let n = g.count();
    let tasks = workers.min(n.div_ceil(8192));
    let mut src = Vec::with_capacity(capacity);
    let mut root = Node::empty();
    if tasks == 1 {
        for id in 0..n as Index {
            let bounds = g.fragment(id);
            root.grow(bounds.min, bounds.max);
            src.push(Fragment {
                bounds,
                id,
                clipped: false,
            });
        }
        src.resize(capacity, Fragment::default());
    } else {
        src.resize(capacity, Fragment::default());
        let size = n.div_ceil(tasks);
        let fill = |chunk: &mut [Fragment], start: usize| {
            let mut result = Node::empty();
            for (i, f) in chunk.iter_mut().enumerate() {
                let id = (start + i) as Index;
                let bounds = g.fragment(id);
                result.grow(bounds.min, bounds.max);
                *f = Fragment {
                    bounds,
                    id,
                    clipped: false,
                };
            }
            result
        };
        std::thread::scope(|scope| {
            let mut chunks = src[..n].chunks_mut(size).enumerate();
            let (_, first) = chunks.next().unwrap();
            let handles: Vec<_> = chunks
                .map(|(i, chunk)| scope.spawn(move || fill(chunk, i * size)))
                .collect();
            root = fill(first, 0);
            for h in handles {
                root = union(root, h.join().unwrap());
            }
        });
    }
    root.tri_count = n as Index;
    (root, src)
}
