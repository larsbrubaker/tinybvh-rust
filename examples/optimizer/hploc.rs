// Stage three of tiny_bvh_optimizer.cpp reads a little-endian f32 verbose tree.
use std::io::{Error, ErrorKind, Result};
use tinybvh_rust::{Bvh, Node, SahCosts, Triangle};

#[path = "hploc_ranges.rs"]
mod ranges;

fn invalid() -> Error {
    Error::new(ErrorKind::InvalidData, "invalid H-PLOC hierarchy")
}

pub fn load<'a>(bytes: &[u8], mesh: &'a [Triangle], costs: SahCosts) -> Result<Bvh<'a>> {
    // Two vec3 bounds are read but unused by the original importer.
    let (header, data) = bytes.split_first_chunk::<28>().ok_or_else(invalid)?;
    let count = u32::from_le_bytes(header[24..].try_into().unwrap()) as usize;
    let (records, tail) = data.as_chunks::<64>();
    if count == 0
        || count != records.len()
        || !tail.is_empty()
        || count > 2 * mesh.len()
        || mesh.len() > u32::MAX as usize / 3
    {
        return Err(invalid());
    }
    // Fuse SortIndices and ConvertFrom. The input permutation is identity,
    // and conversion assigns each sibling pair before descending left.
    let mut seen = vec![false; count];
    let mut work = vec![(0usize, 0usize)];
    let mut nodes = vec![Node::default(); 2];
    let mut ids = Vec::with_capacity(mesh.len());
    while let Some((src, dst)) = work.pop() {
        let visited = seen.get_mut(src).ok_or_else(invalid)?;
        if *visited {
            return Err(invalid());
        }
        *visited = true;
        let record = &records[src];
        let word = |i: usize| u32::from_le_bytes(record[i * 4..i * 4 + 4].try_into().unwrap());
        let mut node = Node {
            min: std::array::from_fn(|i| f32::from_bits(word(i))),
            max: std::array::from_fn(|i| f32::from_bits(word(i + 4))),
            tri_count: word(8),
            left_first: 0,
        };
        if node.is_leaf() {
            let first = word(9);
            let end = ranges::leaf_end(first, node.tri_count, ids.len() as u32, mesh.len() as u32)
                .ok_or_else(invalid)?;
            node.left_first = ids.len() as u32;
            ids.extend(first..end);
        } else {
            let left = nodes.len();
            if left >= mesh.len() * 2 {
                return Err(invalid());
            }
            node.left_first = left as u32;
            nodes.extend([Node::default(); 2]);
            work.extend([(word(7) as usize, left + 1), (word(3) as usize, left)]);
        }
        nodes[dst] = node;
    }
    // The old optimizer calls CombineLeafs() twice before measuring.
    for _ in 0..2 {
        combine(&mut nodes, costs);
    }
    Bvh::from_ordered_nodes(mesh, nodes, ids, costs)
}

// The public TinyBVH 1.8.0 overload considers only siblings that were
// leaves on entry. A parent made eligible here waits until the next pass.
fn combine(nodes: &mut [Node], costs: SahCosts) {
    let mut pending = vec![0];
    while let Some(i) = pending.pop() {
        let parent = nodes[i];
        if parent.is_leaf() {
            continue;
        }
        let first = parent.left_first as usize;
        let (l, r) = (nodes[first], nodes[first + 1]);
        if !l.is_leaf() || !r.is_leaf() {
            pending.extend([first + 1, first]);
            continue;
        }
        let count = l.tri_count + r.tri_count;
        let inv = 1. / parent.surface_area();
        let price =
            |node: Node| costs.intersection * node.tri_count as f32 * node.surface_area() * inv;
        if costs.intersection * (count as f32) < price(l) + price(r) + costs.traversal
            && r.left_first == l.left_first + l.tri_count
        {
            nodes[i].left_first = l.left_first;
            nodes[i].tri_count = count;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const TRI: Triangle = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];

    // Compact heap numbering uses slot one as a child, unlike BVH2.
    // The final five words deliberately contain nonzero padding.
    fn input(leaves: usize) -> Vec<u8> {
        let count = 2 * leaves - 1;
        let mut bytes = vec![0; 24];
        bytes.extend((count as u32).to_le_bytes());
        for i in 0..count {
            let mut record = [0u32; 16];
            record[4] = 1f32.to_bits();
            record[5] = 1f32.to_bits();
            if i < leaves - 1 {
                record[3] = (2 * i + 1) as u32;
                record[7] = (2 * i + 2) as u32;
            } else {
                record[8] = 1;
                record[9] = (count - i - 1) as u32;
            }
            record[10] = if i == 0 {
                u32::MAX
            } else {
                ((i - 1) / 2) as u32
            };
            record[11..].fill(u32::MAX);
            for v in record {
                bytes.extend(v.to_le_bytes());
            }
        }
        bytes
    }

    #[test]
    fn exactly_two_top_down_passes() {
        let tree = load(&input(8), &[TRI; 8], SahCosts::default()).unwrap();
        assert_eq!(tree.primitive_indices(), &[7, 6, 5, 4, 3, 2, 1, 0]);
        assert_eq!(tree.node_count(), 3);
        assert_eq!(tree.nodes()[2].tri_count, 4);
        assert_eq!(tree.nodes()[3].tri_count, 4);
        let mut tie = input(2);
        tie[44..48].copy_from_slice(&2f32.to_le_bytes());
        let tree = load(&tie, &[TRI; 2], SahCosts::default()).unwrap();
        assert_eq!(tree.node_count(), 3);
        let tree = load(&input(1), &[TRI], SahCosts::default()).unwrap();
        assert_eq!(tree.node_count(), 1);
    }

    #[test]
    fn invalid_links_lengths_and_primitive_ranges() {
        let bytes = input(2);
        let reject = |data: &[u8]| assert!(load(data, &[TRI; 2], SahCosts::default()).is_err());
        for len in 0..bytes.len() {
            reject(&bytes[..len]);
        }
        for (offset, value) in [
            (24, u32::MAX),
            (40, 0),
            (40, 2),
            (40, u32::MAX),
            (124, u32::MAX),
            (128, 2),
            (128, 0),
        ] {
            let mut data = bytes.clone();
            data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            reject(&data);
        }
    }
}
