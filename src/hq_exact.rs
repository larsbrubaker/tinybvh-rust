// TinyBVH SplitSmallExact and SortByCentroid.
use super::{Bin, Builder, Float, Fragment, Index, Node};

#[inline]
fn centroid_key(item: &Fragment, k: usize) -> u64 {
    let b = item.bounds();
    let bits = (b.min[k] + b.max[k]).to_bits();
    crate::hq_tasks::centroid_order(bits as u64, Index::BITS == 64)
}

impl<const NEON: bool> Builder<'_, NEON> {
    pub(super) fn exact(
        &self,
        n: Node,
        f: &[Fragment],
        out: &mut [Fragment],
    ) -> Option<(Node, Node, usize, usize)> {
        let mut best = f.len() as Float * self.costs.intersection as Float;
        let split_cost = self.split_cost(n);
        // Two fragments have just one cut. Reversing the operands
        // preserves its finite SAH score, so the first eligible axis
        // wins all ties. Keep the general sweep for unordered scores.
        if let [a, b] = f {
            let x = Bin::<NEON>::merge(Node::empty(), a.bounds());
            let y = Bin::<NEON>::merge(Node::empty(), b.bounds());
            let cost = split_cost.score(x, 1, y, 1);
            if cost >= best {
                return None;
            }
            if cost < best {
                for k in 0..3 {
                    if n.max[k] - n.min[k] <= self.small[k] {
                        continue;
                    }
                    let end = out.len() - 1;
                    if crate::partition::fragment_key(centroid_key(a, k), 0)
                        < crate::partition::fragment_key(centroid_key(b, k), 1)
                    {
                        out[0] = *a;
                        out[end] = *b;
                        return Some((x, y, 1, end));
                    }
                    out[0] = *b;
                    out[end] = *a;
                    return Some((y, x, 1, end));
                }
                return None;
            }
        }
        let mut plan = None;
        for k in 0..3 {
            if n.max[k] - n.min[k] <= self.small[k] {
                continue;
            }
            let mut keys = [0 as Index; 8];
            for (i, item) in f.iter().enumerate() {
                keys[i] = crate::partition::fragment_key(centroid_key(item, k), i as u64) as Index;
            }
            keys[..f.len()].sort_unstable();
            let order = keys.map(|key| (key & 7) as usize);
            let mut right = [Node::empty(); 8];
            let mut r = Node::empty();
            for j in (1..f.len()).rev() {
                r = Bin::<NEON>::merge(r, f[order[j]].bounds());
                right[j] = r;
            }
            let mut l = Node::empty();
            for j in 1..f.len() {
                l = Bin::<NEON>::merge(l, f[order[j - 1]].bounds());
                let c = split_cost.score(l, j, right[j], f.len() - j);
                if c >= best {
                    continue;
                }
                best = c;
                plan = Some((l, right[j], j, order));
            }
        }
        let (l, r, a, order) = plan?;
        for j in 0..a {
            out[j] = f[order[j]];
        }
        let mut b = out.len();
        for j in a..f.len() {
            b -= 1;
            out[b] = f[order[j]];
        }
        Some((l, r, a, b))
    }
}
