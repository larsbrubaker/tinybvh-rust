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
        Self::attach_ordered(mesh, nodes, indices, costs, false)
    }

    /// Attach a binary tree with spatially split triangle references.
    ///
    /// The layout follows [Self::from_ordered_nodes], but a triangle can
    /// appear in several leaves and each box may cover only a fragment.
    /// Checks the links, spans, finite coordinates, primitive coverage and
    /// child bounds. The caller is responsible for the union of fragments
    /// covering the original triangles. This tree cannot be refitted.
    pub fn from_ordered_spatial_nodes(
        mesh: &'a [Triangle],
        nodes: Vec<Node>,
        indices: Vec<Index>,
        costs: crate::SahCosts,
    ) -> Result<Self> {
        Self::attach_ordered(mesh, nodes, indices, costs, true)
    }

    fn attach_ordered(
        mesh: &'a [Triangle],
        nodes: Vec<Node>,
        indices: Vec<Index>,
        costs: crate::SahCosts,
        spatial: bool,
    ) -> Result<Self> {
        let n = mesh.len();
        require(n != 0 && n <= Index::MAX as usize / 3)?;
        let slots = if spatial { indices.len() } else { n };
        require(slots <= Index::MAX as usize / 2)?;
        require(nodes.len() >= 2 && nodes.len() <= 2 * slots && nodes.len().is_multiple_of(2))?;
        validate(&nodes, &indices, n, true, spatial, false, false)?;

        let mut pending = vec![0usize];
        let mut next = 0;
        while let Some(i) = pending.pop() {
            let node = nodes[i];
            let first = node.left_first as usize;
            let contains = |point: super::Vec3| {
                (0..3).all(|k| node.min[k] <= point[k] && point[k] <= node.max[k])
            };
            require(node.min.into_iter().chain(node.max).all(|v| v.is_finite()))?;
            require(contains(node.min))?;
            if node.is_leaf() {
                require(first == next)?;
                next += node.tri_count as usize;
                for &id in &indices[first..next] {
                    let tri = mesh[id as usize];
                    if spatial {
                        require(tri.iter().flatten().all(|x| x.is_finite()))?;
                        require((0..3).all(|k| {
                            tri.iter().any(|v| v[k] <= node.max[k])
                                && tri.iter().any(|v| v[k] >= node.min[k])
                        }))?;
                    } else {
                        require(tri.into_iter().all(contains))?;
                    }
                }
            } else {
                for child in [first + 1, first] {
                    require(contains(nodes[child].min) && contains(nodes[child].max))?;
                    pending.push(child);
                }
            }
        }
        require(next == indices.len())?;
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
            refittable: !spatial,
            tri_count: n as Index,
            spatial,
            watertight: false,
            opacity: None,
        })
    }
}
