// Packed blocks are in traversal order. MBVH numbers its nodes breadth first.
use super::super::{wide::weighted_area, Node};
use super::{
    read, BlockLayout, CacheLine, CpuBvh, Float, Index, Mbvh, EMPTY, LEAF, LEAF_LINES, MASK, S,
};
use crate::partition::{count_bytes, read_count, write_count};

// The packer repeats the final primitive to fill unused lanes.
pub(super) fn unpadded_count(ids: [Index; 4]) -> Index {
    let mut n = 4;
    while n > 1 && ids[n - 2] == ids[n - 1] {
        n -= 1;
    }
    n as Index
}

impl<const M: usize> CpuBvh<'_, M> {
    pub(super) fn child_area(lines: &[CacheLine], lane: usize) -> Float {
        let bounds = |side: usize| {
            std::array::from_fn(|k| {
                Float::from_ne_bytes(read(lines, ((2 * k + side) * M + lane) * S))
            })
        };
        Node {
            min: bounds(0),
            max: bounds(1),
            ..Default::default()
        }
        .surface_area()
    }

    // A split primitive can occur twice even in the active lanes. Keep the
    // exact counts for spatial trees. Leaf starts are at least LEAF_LINES
    // apart, so dividing their offsets by that stride gives unique slots.
    pub(super) fn spatial_counts(wide: &Mbvh<M>, layout: &BlockLayout) -> Box<[u8]> {
        let mut counts = vec![0; count_bytes(layout.blocks[0] as usize, LEAF_LINES)];
        for &id in &layout.order {
            let node = &wide.nodes()[id as usize];
            let mut slot = (layout.base[id as usize] as usize + Self::NODE_LINES) / LEAF_LINES;
            for &child in &node.child[..node.child_count as usize] {
                let n = wide.nodes()[child as usize].tri_count;
                if n != 0 {
                    write_count(&mut counts, slot, n as u8);
                    slot += 1;
                }
            }
        }
        counts.into()
    }

    fn child_at(&self, parent: usize, lane: usize) -> u32 {
        u32::from_ne_bytes(read(&self.data[parent..], Self::CHILD + lane * 4))
    }

    // A location fits in the 29-bit block address and three lane bits.
    fn children(&self, parent: usize) -> impl Iterator<Item = u32> + '_ {
        let empty = if M == 4 {
            EMPTY
        } else {
            crate::partition::cpu_leaf((self.data.len() - LEAF_LINES) as u32)
        };
        (0..M).filter_map(move |lane| {
            (self.child_at(parent, lane) != empty).then_some((parent as u32) << 3 | lane as u32)
        })
    }

    fn locations(&self) -> Box<[u32]> {
        let mut ids = Vec::with_capacity(self.nodes - 1);
        ids.extend(self.children(0));
        let mut i = 0;
        while i < ids.len() {
            let loc = ids[i];
            let addr = self.child_at((loc >> 3) as usize, (loc & 7) as usize);
            if addr & LEAF == 0 {
                ids.extend(self.children(addr as usize));
            }
            i += 1;
        }
        ids.into()
    }

    /// SAHCost at a breadth-first MBVH node index. Only zero is normalized.
    /// The first non-root query lazily indexes the blocks (four bytes per non-root node).
    /// Native packed caches omit leaf counts, so repeated trailing IDs are
    /// treated as padding on reload, as for the cached root cost.
    pub fn subtree_sah_cost(&self, index: Index) -> Float {
        if index == 0 {
            return self.sah_cost();
        }
        let ids = self.locations.get_or_init(|| self.locations());
        let mut stack = vec![ids[usize::try_from(index).unwrap() - 1]];
        let mut cost = 0f64;
        while let Some(loc) = stack.pop() {
            let (parent, lane) = ((loc >> 3) as usize, (loc & 7) as usize);
            let area = Self::child_area(&self.data[parent..], lane);
            let addr = self.child_at(parent, lane);
            let block = (addr & MASK) as usize;
            let count = if addr & LEAF == 0 {
                stack.extend(self.children(block));
                0
            } else if self.spatial_counts.is_empty() {
                unpadded_count(std::array::from_fn(|i| {
                    Index::from_ne_bytes(read(&self.data[block..], (36 + i) * S))
                }))
            } else {
                let slot = block / LEAF_LINES;
                read_count(&self.spatial_counts, slot) as Index
            };
            cost += weighted_area(self.costs(), area, count);
        }
        cost as Float
    }
}

#[cfg(test)]
#[test]
fn spatial_leaf_counts_round_trip_every_byte_and_alignment() {
    for start in 0..4 * LEAF_LINES {
        let slot = start / LEAF_LINES;
        let len = count_bytes(start + 4 * LEAF_LINES, LEAF_LINES);
        assert_eq!(len, if slot == 0 { 1 } else { 2 });
        for byte in 0..=u8::MAX {
            let mut data = vec![0; len];
            let counts: [u8; 4] = std::array::from_fn(|i| 1 + ((byte >> (2 * i)) & 3));
            for (i, &n) in counts.iter().enumerate() {
                write_count(&mut data, slot + i, n);
            }
            for (i, &n) in counts.iter().enumerate() {
                let block = start + i * LEAF_LINES;
                assert_eq!(read_count(&data, block / LEAF_LINES), n);
            }
        }
    }
}
