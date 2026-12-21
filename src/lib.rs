//! Scalar TinyBVH SAH and midpoint construction and ray traversal for triangle meshes.
//!
//! ```
//! use tinybvh_rust::{Bvh, Ray, FAR};
//! let mesh = [[[0.,0.,0.], [1.,0.,0.], [0.,1.,0.]]];
//! let bvh = Bvh::build_quick(&mesh);
//! let mut ray = Ray::new([0.25,0.25,2.], [0.,0.,-1.], FAR);
//! assert!(bvh.is_occluded(&ray));
//! bvh.intersect(&mut ray);
//! assert_eq!(ray.hit.t, 2.0);
//! ```
#![forbid(unsafe_code)]

mod partition;
mod ray;
mod sah;
pub use ray::{Hit, Ray};

/// Three single-precision coordinates.
pub type Vec3 = [f32; 3];
/// Vertices in original winding order.
pub type Triangle = [Vec3; 3];
/// Upstream single-precision distance sentinel.
pub const FAR: f32 = 1e30;

// Preserve operand selection for equal values (especially signed zero).
fn min(a: f32, b: f32) -> f32 {
    if a < b {
        a
    } else {
        b
    }
}
fn max(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

/// Binary node. For a leaf, left_first indexes the primitive permutation.
/// Otherwise it indexes two consecutive children.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Node {
    pub min: Vec3,
    pub left_first: u32,
    pub max: Vec3,
    pub tri_count: u32,
}

impl Node {
    pub fn is_leaf(&self) -> bool {
        self.tri_count > 0
    }
    fn empty() -> Self {
        Self {
            min: [FAR; 3],
            max: [-FAR; 3],
            ..Self::default()
        }
    }
    fn grow(&mut self, lo: Vec3, hi: Vec3) {
        for i in 0..3 {
            self.min[i] = min(self.min[i], lo[i]);
            self.max[i] = max(self.max[i], hi[i]);
        }
    }
}

/// Binary hierarchy borrowing an unindexed triangle mesh.
#[derive(Debug)]
pub struct Bvh<'a> {
    triangles: &'a [Triangle],
    nodes: Vec<Node>,
    indices: Vec<u32>,
}

impl<'a> Bvh<'a> {
    /// Root at zero, unused slot at one, then sibling pairs.
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }
    /// Original triangle numbers in leaf order.
    pub fn primitive_indices(&self) -> &[u32] {
        &self.indices
    }

    /// TinyBVH BuildQuick with default split settings.
    ///
    /// # Panics
    /// Panics for empty meshes or vertex counts exceeding u32.
    pub fn build_quick(triangles: &'a [Triangle]) -> Self {
        Self::construct(triangles, false)
    }

    /// Single-threaded scalar Build with eight SAH bins and default costs.
    ///
    /// # Panics
    /// Panics for empty meshes or vertex counts exceeding u32.
    pub fn build(triangles: &'a [Triangle]) -> Self {
        Self::construct(triangles, true)
    }

    fn construct(triangles: &'a [Triangle], sah: bool) -> Self {
        assert!(!triangles.is_empty() && triangles.len() <= u32::MAX as usize / 3);
        let n = triangles.len() as u32;
        let mut root = Node {
            tri_count: n,
            ..Node::empty()
        };
        let fragments: Vec<_> = triangles
            .iter()
            .map(|&[a, b, c]| {
                let mut f = Node {
                    min: a,
                    max: a,
                    ..Node::default()
                };
                f.grow(b, b);
                f.grow(c, c);
                root.grow(f.min, f.max);
                f
            })
            .collect();
        let mut nodes = vec![root, Node::default()];
        let mut indices: Vec<_> = (0..n).collect();
        let mut tasks = vec![0usize];
        while let Some(i) = tasks.pop() {
            let node = nodes[i];
            let first = node.left_first;
            let end = first + node.tri_count;
            let (mut left, mut right, src) = if sah {
                let Some(split) = sah::split(
                    node,
                    root,
                    &fragments,
                    &mut indices[first as usize..end as usize],
                ) else {
                    continue;
                };
                split
            } else {
                let [x, y, z]: Vec3 = std::array::from_fn(|k| node.max[k] - node.min[k]);
                // Even a y/z tie falls back to x in BuildQuick.
                let axis = if y > x && y > z {
                    1
                } else if z > x && z > y {
                    2
                } else {
                    0
                };
                let split = node.min[axis] + [x, y, z][axis] * 0.5;
                let (mut src, mut j) = (first, end);
                let (mut left, mut right) = (Node::empty(), Node::empty());
                while src < j {
                    let f = fragments[indices[src as usize] as usize];
                    if (f.min[axis] + f.max[axis]) * 0.5 < split {
                        left.grow(f.min, f.max);
                        src += 1;
                    } else {
                        right.grow(f.min, f.max);
                        j -= 1;
                        indices.swap(src as usize, j as usize);
                    }
                }
                (left, right, src)
            };
            // Failed partitions still change the primitive order.
            let Some((l, r)) = partition::split_counts(first, src, end) else {
                continue;
            };
            if tasks.len() == 128 {
                continue;
            }
            left.left_first = first;
            left.tri_count = l;
            right.left_first = src;
            right.tri_count = r;
            let child = nodes.len();
            nodes[i].left_first = child as u32;
            nodes[i].tri_count = 0;
            nodes.extend([left, right]);
            tasks.extend([child + 1, child]);
        }
        Self {
            triangles,
            nodes,
            indices,
        }
    }
}
