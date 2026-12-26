// Bonsai HQ partitions have nonoverlapping capacity ranges. Sibling
// tasks may run concurrently and alternate between the two mask banks.
use super::super::super::{bonsai::storage, protocol_binary::BinaryBuffers};
use super::{
    dispatch, partition_in, ranges, BvhContext, Fragment, Geometry, HandlePart, Header, Node,
    Partition, Plane, Preparation, Storage,
};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::Relaxed};

pub(super) type Part = [[Node; 2]; 2];
pub(super) struct Step {
    pub first: usize,
    pub capacity: usize,
    pub depth: u32,
    pub plane: Plane,
    pub plans: [Option<Plane>; 2],
    pub summary: Option<Part>,
}

fn merge(total: &mut Part, part: &Part) {
    for (dst, n) in total.iter_mut().flatten().zip(part.iter().flatten()) {
        if n.tri_count > 0 {
            dst.grow(n.min, n.max);
            dst.tri_count += n.tri_count;
        }
    }
}

// A predicted plane already has its complete bounds. Only the per-slice
// counts need recomputing when the child uses different slice boundaries.
fn counts(mask: &[AtomicU8]) -> Part {
    let mut part = [[Node::empty(); 2]; 2];
    for byte in mask {
        let m = byte.load(Relaxed);
        let side = (m & 1) as usize;
        part[0][side].tri_count += 1;
        if m >> 2 == 0 {
            part[1][side].tri_count += 1;
        } else {
            part[1][0].tri_count += u32::from(m >> 2 & 1);
            part[1][1].tri_count += u32::from(m >> 3);
        }
    }
    part
}

struct Slice<'a> {
    source: &'a [Fragment],
    mask: &'a [AtomicU8],
    part: &'a mut Part,
    next: &'a mut [Part; 2],
    offsets: [usize; 2],
    out: [Vec<Fragment>; 2],
}

pub(super) struct Workspace {
    pub(super) counter: Option<Storage<AtomicUsize>>,
    pub(super) masks: Storage<AtomicU8>,
    pub(super) failed: AtomicBool,
}
impl Workspace {
    pub(super) fn new(
        header: &Storage<Header>,
        cap: usize,
        n: usize,
        scheduled: bool,
    ) -> Option<Self> {
        let len = cap.checked_mul(2)?;
        let mut masks: Storage<AtomicU8> = header.buffer(HandlePart::BonsaiMasks(len))?;
        masks.vector().resize_with(len, Default::default);
        let counter = if scheduled {
            let mut c: Storage<AtomicUsize> = header.buffer(HandlePart::FragmentCounter)?;
            c.vector().push(AtomicUsize::new(n));
            Some(c)
        } else {
            None
        };
        Some(Self {
            counter,
            masks,
            failed: AtomicBool::new(false),
        })
    }

    pub(super) fn divide(
        &self,
        p: &Partition<'_>,
        source: &[Fragment],
        step: Step,
        summaries: &mut [Option<Part>; 2],
        ctx: &BvhContext<'_>,
    ) -> Option<[Vec<Fragment>; 2]> {
        let Step {
            first,
            capacity,
            depth,
            plane,
            plans,
            summary,
        } = step;
        let slices = if self.counter.is_some() {
            Preparation::DEFAULT.count(source.len())
        } else {
            1
        };
        let mut local = [[[Node::empty(); 2]; 2]; 3];
        let mut buffer: Storage<Part>;
        let parts = if slices > 1 {
            buffer = self.masks.buffer(HandlePart::BonsaiParts(3 * slices))?;
            buffer.vector().resize(3 * slices, local[0]);
            buffer.vector().as_mut_slice()
        } else {
            &mut local
        };
        let mask = self.masks.as_slice();
        let start = crate::hq_tasks::mask_start(mask.len() / 2, first, source.len(), depth);
        let mask = &mask[start..start + source.len()];
        let (current, next) = parts.split_at_mut(slices);
        let mut jobs: Vec<_> = ranges(source.len(), slices)
            .zip(current)
            .zip(next.as_chunks_mut::<2>().0)
            .map(|((r, part), next)| Slice {
                source: &source[r.clone()],
                mask: &mask[r],
                part,
                next,
                offsets: [0; 2],
                out: [Vec::new(), Vec::new()],
            })
            .collect();
        dispatch(&mut jobs, 1, Some(ctx), |batch| {
            for Slice {
                source: src,
                mask,
                part,
                ..
            } in batch
            {
                **part = match summary {
                    Some(sum) if slices == 1 => sum,
                    Some(_) => counts(mask),
                    None => p.classify_with(src, plane, |i, m| mask[i].store(m, Relaxed)),
                };
            }
        });
        let total = summary.unwrap_or_else(|| {
            let mut total = [[Node::empty(); 2]; 2];
            for job in &jobs {
                merge(&mut total, job.part);
            }
            total
        });
        let (split, nl, nr) = Partition::choose(total, capacity);
        if let Some(counter) = &self.counter {
            counter.fetch_add(nl + nr - source.len(), Relaxed);
        }
        let (lc, _) = crate::partition::hq_capacity(capacity, nl, nr);
        let mut at = [first, first + lc];
        for Slice { part, offsets, .. } in &mut jobs {
            *offsets = at;
            for k in 0..2 {
                at[k] += part[usize::from(split)][k].tri_count as usize;
            }
        }
        let plans = std::array::from_fn::<_, 2, _>(|k| {
            plans[k].filter(|_| depth + 1 < 64 && [nl, nr][k] > p.threshold)
        });
        let banks = self.masks.as_slice();
        dispatch(&mut jobs, 1, Some(ctx), |batch| {
            for Slice {
                source: src,
                mask,
                part,
                next,
                offsets,
                out,
            } in batch
            {
                let [a, b] = part[usize::from(split)];
                *out = p.emit(
                    src,
                    plane,
                    split,
                    a.tri_count as usize,
                    b.tri_count as usize,
                    |i| mask[i].load(Relaxed),
                );
                for k in 0..2 {
                    if let Some(plan) = plans[k] {
                        let start = crate::hq_tasks::mask_start(
                            banks.len() / 2,
                            offsets[k],
                            out[k].len(),
                            depth + 1,
                        );
                        next[k] = p.classify_with(&out[k], plan, |i, m| {
                            banks[start + i].store(m, Relaxed)
                        });
                    }
                }
            }
        });
        for k in 0..2 {
            if plans[k].is_some() {
                let mut sum = [[Node::empty(); 2]; 2];
                for job in &jobs {
                    merge(&mut sum, &job.next[k]);
                }
                summaries[k] = Some(sum);
            }
        }
        if slices == 1 {
            return Some(jobs.pop().unwrap().out);
        }
        let mut left = vec![Fragment::default(); nl];
        let mut right = vec![Fragment::default(); nr];
        let mut l = left.as_mut_slice();
        let mut r = right.as_mut_slice();
        let mut copies = Vec::with_capacity(slices);
        for Slice { out: [a, b], .. } in jobs {
            copies.push((
                l.split_off_mut(..a.len()).unwrap(),
                a,
                r.split_off_mut(..b.len()).unwrap(),
                b,
            ));
        }
        dispatch(&mut copies, 1, Some(ctx), |batch| {
            for (l, a, r, b) in batch {
                l.copy_from_slice(a);
                r.copy_from_slice(b);
            }
        });
        Some([left, right])
    }
}

pub(in super::super::super) fn build(
    header: &Storage<Header>,
    main: &mut BinaryBuffers,
    geometry: Geometry<'_>,
    s: crate::BuildSettings,
    ctx: Option<BvhContext<'static>>,
) -> Option<bool> {
    let mut root = main.presplit?;
    let source = main
        .fragments
        .as_slice()
        .iter()
        .enumerate()
        .map(|(id, &bounds)| Fragment::new(bounds, id as u32))
        .collect();
    let (pieces, cells, tmp) = partition_in(
        geometry,
        source,
        main.slots / 2,
        ctx.unwrap_or_else(BvhContext::serial),
        if ctx.is_some() {
            Preparation::DEFAULT
        } else {
            Preparation::SERIAL
        },
        Some(header),
    )?;
    let mut tmp = tmp?;
    root.tri_count = pieces.len() as u32;
    main.presplit = Some(root);
    let frags = main.fragments.vector();
    frags.clear();
    frags.extend(pieces.into_iter().map(|f| Node {
        left_first: f.id,
        ..f.bounds()
    }));
    if cells.len() < 2 {
        if ctx.is_some() {
            main.bonsai_temporary = Some(tmp);
        }
        return Some(false);
    }
    // Each job owns its emitted fragments. The packed fragment array is
    // already in cell order, so its initial permutation is the identity.
    tmp.vector().extend(0..root.tri_count);
    std::mem::swap(&mut tmp, &mut main.indices);
    storage::graft(header, main, root, &cells, s, ctx)?;
    drop(tmp);
    storage::finalize(main, ctx);
    Some(true)
}
