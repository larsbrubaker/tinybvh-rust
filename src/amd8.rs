// TinyBVH CWBVH8_AMD_HW. A record holds either one quantized box or
// one to eight pairs of triangles sharing a compressed vertex dictionary.
use super::{
    gpu_cache::supplied8::{Blocks, Stack},
    Bvh, Mbvh, Triangle, WideNode,
};
use crate::c_api::allocation::{Header, Storage};
use std::io;
type Block = [u32; 4];

/// GFX12 device buffer, stored in 16-byte blocks. Align to 128 bytes on upload.
#[derive(Debug)]
pub struct Amd8Bvh {
    pub(super) cache: super::gpu_cache::Metadata,
    pub(super) blocks: crate::packed_load::Data<Block>,
}

// A candidate record. Copying these fixed arrays avoids allocating while
// trying the remaining leaves in slot order.
#[derive(Clone, Copy, Default)]
struct Record {
    verts: [[u32; 3]; 15],
    count: usize,
    pairs: usize,
    ids: [u32; 16],
    indices: [[u32; 3]; 16],
    second: [bool; 8],
    diff: [u32; 3],
    used: u32,
    id_diff: u32,
}

fn bits(n: u32) -> u32 {
    32 - n.leading_zeros()
}

impl Record {
    fn add(mut self, tree: &Bvh<'_>, leaf: &WideNode<8>) -> Option<Self> {
        assert!((1..=2).contains(&leaf.tri_count));
        self.second[self.pairs] = leaf.tri_count == 2;
        for t in 0..2 {
            let i = 2 * self.pairs + t;
            let prim = tree.primitive_indices()
                [leaf.first_tri as usize + t.min(leaf.tri_count as usize - 1)];
            self.ids[i] = prim;
            self.id_diff |= prim ^ self.ids[0];
            for (j, point) in tree.geometry.view().triangle(prim).into_iter().enumerate() {
                let v = point.map(f32::to_bits);
                let index = if let Some(k) = self.verts[..self.count].iter().position(|&p| p == v) {
                    k
                } else {
                    let k = self.count;
                    *self.verts.get_mut(k)? = v;
                    self.count += 1;
                    for (axis, value) in v.into_iter().enumerate() {
                        self.used |= value;
                        self.diff[axis] |= value ^ self.verts[0][axis];
                    }
                    k
                };
                self.indices[i][j] = index as u32;
            }
        }
        self.pairs += 1;
        Some(self)
    }
    fn widths(&self) -> (u32, [u32; 3], u32) {
        let zeros = self.used.trailing_zeros().min(31);
        let widths = self.diff.map(|n| bits(n).saturating_sub(zeros).max(1));
        let mid = 52 + 3 * (32 - zeros) + (self.count as u32 - 1) * widths.iter().sum::<u32>();
        (zeros, widths, mid)
    }
    fn cost(&self) -> u32 {
        self.widths().2
            + bits(self.ids[0])
            + bits(self.id_diff) * (2 * self.pairs as u32 - 1)
            + 29 * self.pairs as u32
    }
    fn encode(&self) -> [Block; 8] {
        let mut out = [0u32; 32];
        let mut pos = 0;
        let mut write = |pos: &mut u32, value: u32, n: u32| {
            if n == 0 {
                return;
            }
            let i = (*pos / 32) as usize;
            let shift = *pos % 32;
            let v = value & (u32::MAX >> (32 - n));
            out[i] |= v << shift;
            if shift + n > 32 {
                out[i + 1] |= v >> (32 - shift)
            }
            *pos += n;
        };
        let (zeros, widths, mid) = self.widths();
        for w in widths {
            write(&mut pos, w - 1, 5)
        }
        write(&mut pos, zeros, 5);
        // BLAS only, no geometry IDs.
        pos = 28;
        write(&mut pos, self.pairs as u32 - 1, 4);
        write(&mut pos, bits(self.ids[0]), 5);
        write(&mut pos, bits(self.id_diff), 5);
        write(&mut pos, mid, 10);
        for (d, w) in widths.into_iter().enumerate() {
            let n = 32 - zeros - w;
            if n > 0 {
                write(&mut pos, self.verts[0][d] >> (32 - n), n)
            }
        }
        for v in &self.verts[..self.count] {
            for d in 0..3 {
                write(&mut pos, v[d] >> zeros, widths[d])
            }
        }
        debug_assert_eq!(pos, mid);
        write(&mut pos, self.ids[0], bits(self.ids[0]));
        for &id in &self.ids[1..2 * self.pairs] {
            write(&mut pos, id, bits(self.id_diff))
        }
        // Descriptors grow backwards from the end of the record.
        for i in 0..self.pairs {
            pos = crate::partition::pair_offset(i as u32);
            write(&mut pos, 1 + 4 * u32::from(self.second[i]), 3);
            for j in self.indices[2 * i + 1] {
                write(&mut pos, if self.second[i] { j } else { 0 }, 4)
            }
            write(&mut pos, 2, 2);
            for j in self.indices[2 * i] {
                write(&mut pos, j, 4)
            }
        }
        out.as_chunks::<4>().0.try_into().unwrap()
    }
}

fn exponent(extent: f64) -> u32 {
    if extent <= 0.0 {
        return 12;
    }
    let rounded = ((extent as f32).to_bits() + 0x7fffff) & 0x7f800000;
    (rounded >> 23) + u32::from(f64::from(f32::from_bits(rounded)) < extent)
}

impl Amd8Bvh {
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }
    pub fn build(mesh: &[Triangle], threads: usize) -> Self {
        Self::from_bvh(&mut Bvh::build_with_threads(mesh, threads), threads)
    }
    pub fn build_hq(mesh: &[Triangle], threads: usize) -> Self {
        Self::from_bvh(
            &mut Bvh::build_hq_with_threads(mesh, threads, false),
            threads,
        )
    }
    /// Split leaves into pairs, then collapse to eight-way nodes.
    pub fn from_bvh(tree: &mut Bvh<'_>, threads: usize) -> Self {
        tree.split_leaves(2);
        let wide = Mbvh::<8>::with_threads(tree, 2, threads);
        Self::pack_wide(tree, &wide)
    }
    /// Each leaf in the corresponding wide tree must contain one or two triangles.
    pub fn from_wide(tree: &Bvh<'_>, wide: &Mbvh<8>) -> Self {
        Self::from_wide_with_pool(tree, wide, true)
    }
    /// Match CWBVH8_AMD_HW::ConvertFrom. Disable compact to retain spare blocks.
    pub fn from_wide_with_pool(tree: &Bvh<'_>, wide: &Mbvh<8>, compact: bool) -> Self {
        let mut packed = Self::pack_into(tree, wide, compact, Vec::new());
        packed.cache.owns_wide = false;
        packed
    }
    pub(super) fn pack_wide(tree: &Bvh<'_>, wide: &Mbvh<8>) -> Self {
        Self::pack_into(tree, wide, true, Vec::new())
    }
    pub(super) fn pack_into(
        tree: &Bvh<'_>,
        wide: &Mbvh<8>,
        compact: bool,
        mut blocks: Vec<Block>,
    ) -> Self {
        let nodes = wide.nodes();
        blocks.clear();
        blocks.reserve_exact(crate::wide_state::gpu8_initial(tree.tri_count));
        blocks.resize(8, [0; 4]);
        let mut stack = vec![[0, 0, u32::MAX]];
        while let Some(task) = stack.pop() {
            super::gpu_cache::reserve_children(&mut blocks, 64, 1 << 28);
            let Ok(()) = Self::emit_node(tree, nodes, &mut blocks, task, |child| {
                stack.push(child);
                Ok::<_, std::convert::Infallible>(())
            });
        }
        if compact {
            blocks.shrink_to_fit();
        }
        Self {
            blocks: blocks.into(),
            cache: super::gpu_cache::Metadata::new(tree, wide),
        }
    }

    // Build, Optimize and static Load all use compact=true. Release all
    // three pending-node arrays before allocating the trimmed copy.
    pub(crate) fn repack_supplied(
        tree: &Bvh<'_>,
        wide: &Mbvh<8>,
        header: &Storage<Header>,
        previous: Option<Self>,
    ) -> io::Result<Self> {
        let mut blocks = Blocks::new(tree, header, previous.map(|old| old.blocks))?;
        let mut stack = Stack::<3>::new(header)?;
        blocks.vector().resize(8, [0; 4]);
        stack.push([0, 0, u32::MAX])?;
        while let Some(task) = stack.pop() {
            blocks.reserve(64, 1 << 28)?;
            Self::emit_node(tree, wide.nodes(), blocks.vector(), task, |child| {
                stack.push(child)
            })?;
        }
        drop(stack);
        blocks.trim()?;
        let mut cache = super::gpu_cache::Metadata::new(tree, wide);
        cache.info.costs = wide.costs();
        Ok(Self {
            blocks: blocks.finish(),
            cache,
        })
    }

    fn emit_node<E>(
        tree: &Bvh<'_>,
        nodes: &[WideNode<8>],
        blocks: &mut Vec<Block>,
        [idx, base, parent]: [u32; 3],
        mut push: impl FnMut([u32; 3]) -> Result<(), E>,
    ) -> Result<(), E> {
        let idx = idx as usize;
        let node = &nodes[idx];
        let exp: [u32; 3] =
            std::array::from_fn(|d| exponent(node.max[d] as f64 - node.min[d] as f64));
        let mut words = [0u32; 32];
        words[2] = parent;
        words[3..6].copy_from_slice(&node.min.map(f32::to_bits));
        words[7] = 0x7f;
        let mut slots = 0;
        let mut slot = |lo: [f32; 3], hi: [f32; 3], kind: u32| {
            let mut min = [0; 3];
            let mut max = [0; 3];
            for d in 0..3 {
                let scale = 4096.0 / f32::from_bits(exp[d] << 23) as f64;
                min[d] = (((lo[d] as f64 - node.min[d] as f64) * scale).floor() as u32).min(4095);
                max[d] =
                    ((((hi[d] as f64 - node.min[d] as f64) * scale).ceil() - 1.0) as u32).min(4095);
            }
            let at = 8 + 3 * slots;
            words[at] = min[0] | min[1] << 12;
            words[at + 1] = min[2] | max[0] << 12 | 0xff000000;
            words[at + 2] = max[1] | max[2] << 12 | kind << 24;
            slots += 1;
        };
        let mut leaves = [0usize; 8];
        let mut n = 0;
        let mut inner = 0;
        if node.is_leaf() {
            leaves[0] = idx;
            n = 1
        }
        for child in node.child.into_iter().filter(|&x| x != 0) {
            let c = &nodes[child as usize];
            if c.is_leaf() {
                leaves[n] = child as usize;
                n += 1;
                continue;
            }
            if inner == 0 {
                inner = blocks.len() as u32 * 2
            }
            slot(c.min, c.max, 0x15);
            push([
                child,
                blocks.len() as u32,
                crate::partition::amd_address(base, true),
            ])?;
            blocks.resize(blocks.len() + 8, [0; 4]);
        }
        let first = if n == 0 { 0 } else { blocks.len() as u32 * 2 };
        while n > 0 {
            // Start with the first remaining leaf. Prefer the smallest
            // resulting record, breaking ties by original child order.
            let mut order = [0; 8];
            let mut r = Record::default();
            loop {
                let mut best = 1025;
                let mut chosen = None;
                for (i, &id) in leaves[..n].iter().enumerate() {
                    if let Some(candidate) = r.add(tree, &nodes[id]) {
                        let cost = candidate.cost();
                        if cost < best {
                            best = cost;
                            chosen = Some((i, candidate))
                        }
                    }
                    if r.pairs == 0 {
                        break;
                    }
                }
                let Some((i, next)) = chosen else { break };
                order[r.pairs] = leaves[i];
                leaves.copy_within(i + 1..n, i);
                n -= 1;
                r = next;
            }
            assert!(r.pairs > 0);
            blocks.extend(r.encode());
            for (pair, &id) in order[..r.pairs].iter().enumerate() {
                let c = &nodes[id];
                let mut lo = [super::FAR; 3];
                let mut hi = [-super::FAR; 3];
                for &prim in &r.ids[2 * pair..2 * pair + c.tri_count as usize] {
                    for v in tree.geometry.view().triangle(prim) {
                        for d in 0..3 {
                            lo[d] = lo[d].min(v[d]);
                            hi[d] = hi[d].max(v[d]);
                        }
                    }
                }
                for d in 0..3 {
                    lo[d] = lo[d].max(c.min[d]);
                    hi[d] = hi[d].min(c.max[d]);
                }
                let kind =
                    (pair & 3) | ((pair & 4) << 1) | if pair + 1 == r.pairs { 16 } else { 0 };
                slot(lo, hi, kind as u32);
            }
        }
        words[0] = inner;
        words[1] = first;
        words[6] = exp[0] | exp[1] << 8 | exp[2] << 16 | ((slots as u32 - 1) << 28);
        for empty in words[8 + 3 * slots..].as_chunks_mut::<3>().0 {
            empty.copy_from_slice(&[u32::MAX, 4095, 0])
        }
        let base = base as usize;
        blocks[base..base + 8].copy_from_slice(words.as_chunks::<4>().0);
        Ok(())
    }
}
