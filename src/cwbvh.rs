// Ylitie et al. compressed wide GPU layout, TinyBVH BVH8_CWBVH.
use super::{
    ray::sub,
    tree::{max, min},
    Bvh, Mbvh, Ray, Vec3, WideNode, FAR,
};

fn exponent(extent: f32) -> u8 {
    if extent <= 0. || extent.is_nan() {
        return 1;
    }
    let bits = (extent * (1. / 255.)).to_bits();
    let e = (bits >> 23) & 255;
    (e + u32::from(bits & 0x7fffff != 0)).clamp(1, 253) as u8
}
fn slots(n: &WideNode<8>, nodes: &[WideNode<8>]) -> [u32; 8] {
    let center = |n: &WideNode<8>| -> Vec3 { std::array::from_fn(|i| (n.min[i] + n.max[i]) * 0.5) };
    let origin = center(n);
    let mut costs = [[FAR; 8]; 8];
    for (i, &id) in n.child.iter().enumerate() {
        if id == 0 {
            continue;
        }
        let [x, y, z] = sub(center(&nodes[id as usize]), origin);
        for (s, row) in costs.iter_mut().enumerate() {
            row[i] = (if s & 4 != 0 { -x } else { x })
                + (if s & 2 != 0 { -y } else { y })
                + (if s & 1 != 0 { -z } else { z });
        }
    }
    // Stable scan order is significant for symmetric bounds.
    let mut out = [0; 8];
    let mut assigned = [false; 8];
    for _ in 0..n.child_count {
        let mut best = FAR;
        let mut pair = None;
        for (s, row) in costs.iter().enumerate() {
            if out[s] != 0 {
                continue;
            }
            for (i, &c) in row.iter().enumerate() {
                if !assigned[i] && c < best {
                    best = c;
                    pair = Some((s, i));
                }
            }
        }
        let Some((slot, i)) = pair else { break };
        out[slot] = n.child[i];
        assigned[i] = true;
    }
    out
}
type Block = [u32; 4];
fn pack([x, y, z]: Vec3, w: u32) -> Block {
    [x.to_bits(), y.to_bits(), z.to_bits(), w]
}
fn xyz(a: Block) -> Vec3 {
    [
        f32::from_bits(a[0]),
        f32::from_bits(a[1]),
        f32::from_bits(a[2]),
    ]
}

/// Eight-way GPU format. Nodes occupy five 16-byte blocks each. Triangles
/// use separate edge and vertex blocks in leaf traversal order.
#[derive(Debug)]
pub struct CwBvh {
    nodes: Vec<Block>,
    triangles: Vec<Block>,
}
impl CwBvh {
    pub fn node_blocks(&self) -> &[Block] {
        &self.nodes
    }
    pub fn triangle_blocks(&self) -> &[Block] {
        &self.triangles
    }
    /// Split oversized leaves in the binary input before collapsing to BVH8.
    pub fn from_bvh(tree: &mut Bvh<'_>, threads: usize) -> Self {
        tree.split_leaves(3);
        let wide = Mbvh::<8>::with_threads(tree, 3, threads);
        let src = wide.nodes();
        let mut nodes = vec![[0; 4]; 5];
        let mut order = Vec::with_capacity(tree.primitive_indices().len());
        let mut stack = vec![(0usize, 0usize)];
        while let Some((id, base)) = stack.pop() {
            let n = &src[id];
            let exp = sub(n.max, n.min).map(exponent);
            let scale = exp.map(|e| f32::from_bits((254 - e as u32) << 23));
            let mut bounds = [[255; 8], [255; 8], [255; 8], [0; 8], [0; 8], [0; 8]];
            let mut meta = [0u8; 8];
            let mut mask = 0u8;
            let mut count = 0u8;
            for (s, j) in slots(n, src).into_iter().enumerate() {
                if j == 0 {
                    continue;
                }
                let child = &src[j as usize];
                for k in 0..3 {
                    bounds[k][s] = ((child.min[k] - n.min[k]) * scale[k]).floor() as u8;
                    bounds[k + 3][s] = ((child.max[k] - n.min[k]) * scale[k]).ceil() as u8;
                }
                if child.is_leaf() {
                    if count == 0 {
                        nodes[base + 1][1] =
                            u32::try_from(3 * order.len()).expect("triangle offset overflow");
                    }
                    let size = child.tri_count;
                    assert!((1..=3).contains(&size));
                    meta[s] = (((1 << size) - 1) << 5) | count;
                    count += size as u8;
                    let first = child.first_tri as usize;
                    order
                        .extend_from_slice(&tree.primitive_indices()[first..first + size as usize]);
                } else {
                    if mask == 0 {
                        nodes[base + 1][0] =
                            u32::try_from(nodes.len() / 5).expect("node index overflow");
                    }
                    mask |= 1 << s;
                    meta[s] = 32 + 24 + s as u8;
                    stack.push((j as usize, nodes.len()));
                    nodes.extend([[0; 4]; 5]);
                }
            }
            nodes[base] = pack(n.min, u32::from_le_bytes([exp[0], exp[1], exp[2], mask]));
            for (j, bytes) in std::iter::once(meta).chain(bounds).enumerate() {
                let block = base + 1 + j.div_ceil(2);
                let lane = 2 * ((j + 1) % 2);
                nodes[block][lane] = u32::from_le_bytes(bytes[..4].try_into().unwrap());
                nodes[block][lane + 1] = u32::from_le_bytes(bytes[4..].try_into().unwrap());
            }
        }
        let triangles = crate::parallel::map_chunks(&order, threads, |ids, output| {
            for (&id, out) in ids.iter().zip(output) {
                let [a, b, c] = tree.geometry.triangle(id);
                let [wa, wb, wc] = tree.geometry.attributes(id);
                *out = [
                    pack(sub(c, a), (wc - wa).to_bits()),
                    pack(sub(b, a), (wb - wa).to_bits()),
                    pack(a, id),
                ];
            }
        })
        .into_flattened();
        Self { nodes, triangles }
    }

    /// Host traversal of the packed records. The upstream kernel returns zero cost.
    pub fn intersect(&self, ray: &mut Ray) -> i32 {
        let inv = ray.reciprocal();
        let [x, y, z] = ray.direction;
        let oct = 7 - ((x < 0.) as usize * 4 + (y < 0.) as usize * 2 + (z < 0.) as usize);
        let mut stack = vec![0usize];
        let mut found = false;
        while let Some(index) = stack.pop() {
            let n = &self.nodes[index * 5..][..5];
            let [ex, ey, ez, mask] = n[0][3].to_le_bytes();
            let exp = [ex, ey, ez];
            let lo = xyz(n[0]);
            let scale: Vec3 =
                std::array::from_fn(|k| f32::from_bits((exp[k] as u32) << 23) * inv[k]);
            let offset: Vec3 = std::array::from_fn(|k| -(ray.origin[k] - lo[k]) * inv[k]);
            let byte = |i: usize| n[i / 16][i % 16 / 4].to_le_bytes()[i % 4];
            let mut hits = 0u32;
            for s in 0..8 {
                let meta = byte(24 + s);
                if meta == 0 {
                    continue;
                }
                let slab = |k: usize| {
                    let v = |j| byte(j) as f32 * scale[k] + offset[k];
                    let i = 32 + 8 * k + s;
                    let pair = (v(i), v(i + 24));
                    if inv[k] < 0. {
                        (pair.1, pair.0)
                    } else {
                        pair
                    }
                };
                let ((x, a), (y, b), (z, c)) = (slab(0), slab(1), slab(2));
                if max(max(max(x, y), z), 0.) <= min(min(min(a, b), c), ray.hit.t) {
                    let bit = if mask & (1 << s) == 0 {
                        (meta & 31) as usize
                    } else {
                        24 + (s ^ oct)
                    };
                    hits |= ((meta >> 5) as u32) << bit;
                }
            }
            // Push interior siblings in ascending priority, then process the
            // leaf group from the highest active triangle bit down.
            let mut inner = hits >> 24;
            while inner != 0 {
                let s = inner.trailing_zeros() as usize ^ oct;
                inner &= inner - 1;
                let rank = (mask & ((1 << s) - 1)).count_ones();
                stack.push((n[1][0] + rank) as usize);
            }
            hits &= 0xffffff;
            while hits != 0 {
                let i = 31 - hits.leading_zeros();
                hits ^= 1 << i;
                let pos = n[1][1] as usize + 3 * i as usize;
                let t = &self.triangles[pos..pos + 3];
                if let Some(hit) = ray.triangle_edges(xyz(t[2]), xyz(t[1]), xyz(t[0]), t[2][3]) {
                    ray.hit = hit;
                    found = true;
                }
            }
        }
        if !found && ray.hit.t < FAR {
            ray.hit.u = 0.;
            ray.hit.v = 0.;
            ray.hit.prim = 0;
        }
        0
    }
    pub fn is_occluded(&self, ray: &Ray) -> bool {
        let mut copy = *ray;
        self.intersect(&mut copy);
        copy.hit.t < ray.hit.t
    }
}
crate::parallel::batch_queries!(CwBvh);
