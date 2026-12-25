// BVHBase::Fragment is shared by presplitting, SBVH and Bonsai HQ.
use super::{
    tree::{max, min},
    Index, Node, Vec3,
};

/// Bounds of one primitive or a clipped part of it. Several fragments
/// may refer to the same original triangle.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Fragment {
    pub min: Vec3,
    /// Original primitive index.
    pub id: Index,
    pub max: Vec3,
    /// A nonzero value marks a fragment produced by clipping.
    pub clipped: u32,
}

impl Fragment {
    pub(super) fn new(bounds: Node, id: Index) -> Self {
        Self {
            min: bounds.min,
            max: bounds.max,
            id,
            clipped: 0,
        }
    }

    pub(super) fn bounds(&self) -> Node {
        Node {
            min: self.min,
            max: self.max,
            ..Node::default()
        }
    }

    /// Include a point without changing the primitive index or clip flag.
    /// On ties or unordered comparisons, keep the existing bound's bits.
    pub fn extend(&mut self, point: Vec3) {
        self.min = std::array::from_fn(|i| min(point[i], self.min[i]));
        self.max = std::array::from_fn(|i| max(point[i], self.max[i]));
    }
}
