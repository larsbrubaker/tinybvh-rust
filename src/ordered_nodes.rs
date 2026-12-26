// Checked equivalent of populating a BVH's public bvhNode and primIdx arrays.
use super::{require, validate, Bvh, Geometry, Index, Node, Result, Triangle};

impl<'a> Bvh<'a> {
    /// Attach an ordered binary hierarchy to triangle soup without rebuilding.
    ///
    /// The root is slot zero. Slot one is reserved. Each interior node points
    /// forward to an even/odd pair. In left-to-right order the leaves partition
    /// the entire primitive permutation. Detached pairs left by collapsing
    /// siblings are accepted under the same rules as [Self::load].
    ///
    /// Rejects invalid topology, missing or repeated primitives, non-finite
    /// coordinates, and active bounds that do not enclose their contents.
    pub fn from_ordered_nodes(
        mesh: &'a [Triangle],
        nodes: Vec<Node>,
        indices: Vec<Index>,
        costs: crate::SahCosts,
    ) -> Result<Self> {
        let n = mesh.len();
        require(n != 0 && n <= Index::MAX as usize / 3)?;
        require(nodes.len() >= 2 && nodes.len() <= 2 * n && nodes.len().is_multiple_of(2))?;
        validate(&nodes, &indices, n, true, false, false, false)?;

        let mut pending = vec![0usize];
        let mut next = 0;
        while let Some(i) = pending.pop() {
            let node = nodes[i];
            let first = node.left_first as usize;
            let contains = |point: super::Vec3| {
                (0..3).all(|k| node.min[k] <= point[k] && point[k] <= node.max[k])
            };
            require(node.min.into_iter().chain(node.max).all(|v| v.is_finite()))?;
            if node.is_leaf() {
                require(first == next)?;
                next += node.tri_count as usize;
                for &id in &indices[first..next] {
                    require(mesh[id as usize].into_iter().all(contains))?;
                }
            } else {
                for child in [first + 1, first] {
                    require(contains(nodes[child].min) && contains(nodes[child].max))?;
                    pending.push(child);
                }
            }
        }
        Ok(Self {
            geometry: Geometry::Soup(mesh).into(),
            nodes,
            indices,
            costs,
            pool: None,
            reusable_pool: false,
            threaded_build: false,
            next_frag: 0,
            ordered: true,
            over_indices: false,
            saved_settings: None,
            leaf_limit: 0,
            refittable: true,
            tri_count: n as Index,
            spatial: false,
            watertight: false,
            opacity: None,
        })
    }
}
