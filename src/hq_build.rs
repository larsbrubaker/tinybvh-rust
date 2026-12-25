// BuildHQTask subdivision shared by native and caller-scheduled builders.
use super::{merge_subtree, schedule, Builder, Fragment, Index, Node};

impl<const NEON: bool> Builder<'_, NEON> {
    // Ping-pong between the two scratch arrays. Each child receives half the
    // unoccupied space, exactly as with the original absolute slice offsets.
    pub(super) fn build<const EVEN: usize, const ODD: usize>(
        &self,
        nodes: &mut Vec<Node>,
        i: usize,
        ids: &mut Vec<Index>,
        work: Work<'_>,
        workers: usize,
        mut jobs: Option<&mut schedule::Jobs>,
    ) {
        let Work {
            src,
            dst,
            start,
            bins,
        } = work;
        let n = nodes[i];
        let count = n.tri_count as usize;
        let from = n.left_first as usize - start;
        let active = &src[from..from + count];
        let plan = if count > self.leaf_prims.max(1) {
            // Use exact-size arrays for compile-time builds and the active
            // prefix of the larger buffer for runtime-selected counts.
            let active_bins = if EVEN == 0 || EVEN == 128 {
                bins[0]
            } else {
                EVEN
            };
            self.partition::<EVEN>(
                n,
                active,
                dst,
                active_bins,
                workers,
                jobs.as_deref_mut().and_then(|j| j.scratch.as_mut()),
            )
        } else {
            None
        };
        let Some((mut l, mut r, a, b)) = plan else {
            // Left-first allocation already gives the compact node order.
            nodes[i].left_first = ids.len() as Index;
            ids.extend(active.iter().map(|f| f.id));
            return;
        };
        l.left_first = start as Index;
        l.tri_count = a as Index;
        r.left_first = (start + b) as Index;
        r.tri_count = (dst.len() - b) as Index;
        let child = nodes.len();
        nodes[i].tri_count = 0;
        nodes[i].left_first = child as Index;
        nodes.extend([l, r]);
        let mid = crate::partition::slack_cut(a, b);
        let (sa, sb) = src.split_at_mut(mid);
        let (da, db) = dst.split_at_mut(mid);

        let left = Work {
            src: da,
            dst: sa,
            bins: [bins[1], bins[0]],
            start,
        };
        let right = Work {
            src: db,
            dst: sb,
            bins: [bins[1], bins[0]],
            start: start + mid,
        };
        if let Some(jobs) = jobs {
            if let Some(spawn_left) =
                crate::spawn_rules::spawn_left(a, r.tri_count as usize, jobs.depth)
            {
                // BuildHQTask advances the depth on both sides of a split.
                jobs.depth += 1;
                let (slot, submitted, local) = if spawn_left {
                    (child, left, right)
                } else {
                    (child + 1, right, left)
                };
                // The placeholder has no local IDs. Its original slice
                // offset is meaningful only inside the submitted job.
                let root = nodes[slot];
                nodes[slot].left_first = 0;
                jobs.submit::<ODD, EVEN, NEON>(self, slot, root, submitted);
                self.build::<ODD, EVEN>(
                    nodes,
                    child + usize::from(spawn_left),
                    ids,
                    local,
                    1,
                    Some(jobs),
                );
                return;
            }
            // Neither descendant can exceed its parent's primitive count,
            // so a small or depth-limited pair cannot submit further work.
        }
        if workers > 1 && count >= 5000 {
            let (lw, rw) = crate::partition::worker_split(workers);
            std::thread::scope(|scope| {
                let handle = scope.spawn(move || {
                    let mut part = vec![r];
                    let mut refs = Vec::with_capacity(r.tri_count as usize);
                    self.build::<ODD, EVEN>(&mut part, 0, &mut refs, right, rw, None);
                    (part, refs)
                });
                self.build::<ODD, EVEN>(nodes, child, ids, left, lw, None);
                let (mut part, refs) = handle.join().unwrap();
                for n in &mut part {
                    if n.is_leaf() {
                        n.left_first += ids.len() as Index;
                    }
                }
                ids.extend_from_slice(&refs);
                merge_subtree(nodes, child + 1, part);
            });
        } else {
            self.build::<ODD, EVEN>(nodes, child, ids, left, 1, None);
            self.build::<ODD, EVEN>(nodes, child + 1, ids, right, 1, None);
        }
    }
}
pub(super) struct Work<'a> {
    pub(super) src: &'a mut [Fragment],
    pub(super) dst: &'a mut [Fragment],
    pub(super) bins: [usize; 2],
    pub(super) start: usize,
}
