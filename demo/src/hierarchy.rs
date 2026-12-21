use glam::{Mat3, Vec3};
use tinybvh_rust::{Bvh, DobbBvh, DobbLut, DobbNode, Node, Ray, Triangle};

// A binary node or an occupied slot in a compressed oriented node. Slot
// bounds are in the parent's frame, even when the child uses another frame.
#[derive(Clone, Copy)]
pub struct BoxId(pub usize, pub Option<usize>);
pub enum Hierarchy<'a> {
    Binary(Bvh<'a>),
    Oriented {
        tree: DobbBvh<'a>,
        parent: Vec<BoxId>,
        root: Node,
    },
}
impl<'a> Hierarchy<'a> {
    pub fn oriented(mesh: &'a [Triangle]) -> Self {
        let binary = Bvh::build(mesh);
        let root = binary.nodes()[0];
        let tree = DobbBvh::from_bvh(binary, false);
        let mut parent = vec![BoxId(0, None); tree.nodes().len()];
        for (i, n) in tree.nodes().iter().enumerate() {
            let mut next = n.child_base() as usize;
            for slot in 0..8 {
                if n.interior_mask & (1 << slot) != 0 {
                    parent[next] = BoxId(i, Some(slot));
                    next += 1;
                }
            }
        }
        Self::Oriented { tree, parent, root }
    }
    pub fn binary(&self) -> &Bvh<'a> {
        match self {
            Self::Binary(b) => b,
            _ => unreachable!("GPU batches use the minimal binary scene"),
        }
    }
    pub fn center(&self) -> Vec3 {
        let n = match self {
            Self::Binary(b) => b.nodes()[0],
            Self::Oriented { root, .. } => *root,
        };
        (Vec3::from(n.min) + Vec3::from(n.max)) * 0.5
    }
    pub fn levels(&self) -> Vec<u32> {
        match self {
            Self::Binary(b) => {
                let nodes = b.nodes();
                let mut depth = vec![0; nodes.len()];
                // Bonsai may store children before their parents.
                for i in b.collect_nodes(0) {
                    let n = nodes[i as usize];
                    if !n.is_leaf() {
                        let j = n.left_first as usize;
                        depth[j] = depth[i as usize] + 1;
                        depth[j + 1] = depth[j];
                    }
                }
                depth
            }
            Self::Oriented { parent, .. } => {
                let mut depth = vec![0; parent.len()];
                for i in 1..parent.len() {
                    depth[i] = depth[parent[i].0] + 1
                }
                depth
            }
        }
    }
    pub fn count(&self) -> usize {
        match self {
            Self::Binary(b) => b.nodes().len() - 1,
            Self::Oriented { tree, .. } => tree.nodes().len(),
        }
    }
    pub fn rotated(&self) -> usize {
        match self {
            Self::Binary(_) => 0,
            Self::Oriented { tree, .. } => {
                tree.nodes().iter().filter(|n| n.rotation() != 255).count()
            }
        }
    }
    pub fn intersect(&self, r: &mut Ray) -> i32 {
        match self {
            Self::Binary(b) => b.intersect(r),
            Self::Oriented { tree, .. } => tree.intersect(r),
        }
    }
    // The explorer reports nodes plus primitive tests for both layouts.
    // The library retains the upstream DOBB node-only cost.
    pub fn trace(
        &self,
        r: &mut Ray,
        levels: &[u32],
        mut visit: impl FnMut(BoxId, u32, u32),
    ) -> i32 {
        match self {
            Self::Binary(b) => b.intersect_with_visit(r, |i| {
                visit(BoxId(i, None), levels[i], b.nodes()[i].tri_count)
            }),
            Self::Oriented { tree, parent, .. } => {
                let mut tests = 0;
                let steps = tree.intersect_with_visit(r, |i, slot| {
                    if let Some(s) = slot {
                        let count = (tree.nodes()[i].meta[s] >> 5).count_ones();
                        tests += count;
                        visit(BoxId(i, slot), levels[i] + 1, count);
                    } else {
                        visit(parent[i], levels[i], 0);
                    }
                });
                steps + tests as i32
            }
        }
    }
    pub fn corners(&self, BoxId(i, s): BoxId) -> [Vec3; 8] {
        if let Self::Oriented { tree, .. } = self {
            if let Some(slot) = s {
                return oriented_corners(&tree.nodes()[i], slot);
            }
        }
        let n = match self {
            Self::Binary(b) => b.nodes()[i],
            Self::Oriented { root, .. } => *root,
        };
        std::array::from_fn(|mask| {
            Vec3::from_array(std::array::from_fn(|k| {
                if mask & (1 << k) == 0 {
                    n.min[k]
                } else {
                    n.max[k]
                }
            }))
        })
    }
    pub fn frontier(&self, level: i32, mut show: impl FnMut(BoxId)) {
        match self {
            Self::Binary(b) => {
                let mut stack = vec![(0, 0)];
                while let Some((i, d)) = stack.pop() {
                    let n = b.nodes()[i];
                    if d < level && !n.is_leaf() {
                        let j = n.left_first as usize;
                        stack.extend([(j, d + 1), (j + 1, d + 1)]);
                    } else {
                        show(BoxId(i, None))
                    }
                }
            }
            Self::Oriented { tree, .. } => {
                if level == 0 {
                    return show(BoxId(0, None));
                }
                let mut stack = vec![(0, 1)];
                while let Some((i, d)) = stack.pop() {
                    let n = &tree.nodes()[i];
                    let mut next = n.child_base() as usize;
                    for (s, &meta) in n.meta.iter().enumerate() {
                        if meta == 0 {
                            continue;
                        }
                        if d < level && n.interior_mask & (1 << s) != 0 {
                            stack.push((next, d + 1));
                            next += 1;
                        } else {
                            show(BoxId(i, Some(s)))
                        }
                    }
                }
            }
        }
    }
}
fn oriented_corners(n: &DobbNode, s: usize) -> [Vec3; 8] {
    let inverse = if n.rotation() == 255 {
        Mat3::IDENTITY
    } else {
        let rows = &DobbLut::get().rotations[n.rotation() as usize];
        Mat3::from_cols_array_2d(rows).inverse()
    };
    let scale = n
        .exponent
        .map(|e| f32::from_bits(((e as i32 + 127) as u32) << 23));
    std::array::from_fn(|mask| {
        inverse
            * Vec3::from_array(std::array::from_fn(|d| {
                let q = if mask & (1 << d) == 0 {
                    n.lo[d][s]
                } else {
                    n.hi[d][s]
                };
                n.min[d] + q as f32 * scale[d]
            }))
    })
}
