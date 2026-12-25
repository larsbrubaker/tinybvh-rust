use super::{
    slices::{Bins, Counts},
    Node,
};

#[inline(always)]
pub(super) fn union(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
    std::array::from_fn(|i| a[i].max(b[i]))
}

// BuildSIMDBinTask keeps one fragment in flight. Read all three old boxes,
// prepare the next three indices, then commit the current fragment. Even
// when consecutive fragments share a bin, the next read sees the update.
#[inline(always)]
pub(super) fn fill(
    source: &[u32],
    bins: &mut Bins,
    counts: &mut Counts,
    frags: &[Node],
    bin: impl Fn(&Node, usize) -> u32,
) {
    let Some((&first, rest)) = source.split_first() else {
        return;
    };
    let prepare = |id: u32| {
        let f = &frags[id as usize];
        let packed = [
            -f.min[0], -f.min[1], -f.min[2], 0., f.max[0], f.max[1], f.max[2], 0.,
        ];
        (
            packed,
            [bin(f, 0), bin(f, 1), bin(f, 2)].map(crate::plane_sides::bin_index),
        )
    };
    let (mut packed, mut indices) = prepare(first);
    for &id in rest {
        let merged: [_; 3] = std::array::from_fn(|k| union(bins[k][indices[k]], packed));
        let next = prepare(id);
        for k in 0..3 {
            counts[k][indices[k]] += 1;
            bins[k][indices[k]] = merged[k];
        }
        (packed, indices) = next;
    }
    for k in 0..3 {
        let j = indices[k];
        counts[k][j] += 1;
        bins[k][j] = union(bins[k][j], packed);
    }
}

#[test]
fn every_prefix_including_empty_and_repeated_bins() {
    use super::FAR;
    let fragments: [Node; 24] = std::array::from_fn(|i| {
        let x = i as f32 + 1.;
        Node {
            min: [-x, x, 1.],
            max: [x, 2. * x, 2.],
            left_first: i as u32,
            ..Node::default()
        }
    });
    let bin = |f: &Node, k: usize| match k {
        0 => f.left_first / 3,
        1 => (f.left_first * 7) % 8,
        _ => u32::MAX,
    };
    let ids: Vec<u32> = (0..24).chain([23, 23, 0, 13, 1]).collect();
    for len in 0..=ids.len() {
        let mut bins = [[[-FAR; 8]; 8]; 3];
        let mut counts = [[0; 8]; 3];
        fill(&ids[..len], &mut bins, &mut counts, &fragments, bin);
        for k in 0..3 {
            assert_eq!(counts[k].iter().sum::<u32>(), len as u32);
            for j in 0..8 {
                let mut bounds = Node::empty();
                let mut count = 0;
                for &id in &ids[..len] {
                    let f = fragments[id as usize];
                    if bin(&f, k).min(7) as usize == j {
                        bounds.grow(f.min, f.max);
                        count += 1;
                    }
                }
                assert_eq!(counts[k][j], count);
                for d in 0..3 {
                    assert_eq!(bins[k][j][d].to_bits(), (-bounds.min[d]).to_bits());
                    assert_eq!(bins[k][j][d + 4].to_bits(), bounds.max[d].to_bits());
                }
            }
        }
    }
}
