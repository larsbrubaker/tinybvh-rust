use super::{geometry::Geometry, triangle::Opacity, Bvh, Float, Index, Node, Triangle, Vec3};

/// TinyBVH's parent-linked node for topology edits. The root has parent Index::MAX.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct VerboseNode {
    pub min: Vec3,
    pub left: Index,
    pub max: Vec3,
    pub right: Index,
    pub tri_count: Index,
    pub first_tri: Index,
    pub parent: Index,
    padding: [Float; 5],
}
impl VerboseNode {
    pub fn is_leaf(&self) -> bool {
        self.tri_count != 0
    }
    pub fn surface_area(&self) -> Float {
        Node {
            min: self.min,
            max: self.max,
            ..Node::default()
        }
        .surface_area()
    }
    fn span(self) -> std::ops::Range<usize> {
        self.first_tri as usize..(self.first_tri + self.tri_count) as usize
    }
}
/// Verbose trees own their permutation so editing one leaves the source usable.
#[derive(Debug)]
pub struct VerboseBvh<'a> {
    costs: crate::SahCosts,
    geometry: super::geometry::Storage<'a>,
    indices: Vec<Index>,
    nodes: Vec<VerboseNode>,
    // Logical TinyBVH pool sizes. Never reserve unused space based on a
    // file's triCount (presplit slots can be absent after compaction).
    pool: usize,
    binary_pool: usize,
    // A conversion back keeps the receiver's settings. They do not
    // configure the intermediate verbose tree or a fresh binary tree.
    binary_settings: Option<super::cache::SavedSettings>,
    binary_threaded: bool,
    binary_next_frag: Index,
    refittable: bool,
    ordered: bool,
    over_indices: bool,
    holes: bool,
    tri_count: Index,
    spatial: bool,
    watertight: bool,
    opacity: Option<Opacity<'a>>,
}

impl<'a> VerboseBvh<'a> {
    /// TinyBVH layout tag for the verbose tree, even though it has no Save method.
    pub fn cache_header(&self) -> u32 {
        super::cache::HEADER + (1 << 24)
    }
    pub fn is_refittable(&self) -> bool {
        self.refittable
    }
    /// The verbose tree owns its node pool.
    pub fn is_rebuildable(&self) -> bool {
        true
    }
    /// MergeLeafs sets this conservatively even if no leaf actually merged.
    pub fn may_have_holes(&self) -> bool {
        self.holes
    }
    /// The source's ordering flag is retained until conversion back to BVH2.
    pub fn has_ordered_nodes(&self) -> bool {
        self.ordered
    }
    pub fn is_over_aabbs(&self) -> bool {
        matches!(
            self.geometry.view(),
            Geometry::Instances(_) | Geometry::Custom(..)
        )
    }
    pub fn is_over_indices(&self) -> bool {
        self.over_indices
    }
    pub fn has_opacity_micro_maps(&self) -> bool {
        self.opacity.is_some()
    }
    pub fn set_opacity_micro_maps(&mut self, data: &'a [u32], resolution: u32) {
        self.opacity = Opacity::new(data, resolution, self.geometry.view().count());
    }
    pub fn nodes(&self) -> &[VerboseNode] {
        &self.nodes
    }
    /// TinyBVH verbose node slots, including unused slots after merging.
    /// When source build storage is absent (loaded or converted trees),
    /// stale fragment counts beyond the available indices do not enlarge
    /// the pool. The binary cache still records the source triangle count.
    pub fn allocated_nodes(&self) -> usize {
        self.pool.max(self.nodes.len())
    }
    pub fn primitive_indices(&self) -> &[Index] {
        &self.indices
    }
    fn try_expand(
        source: &[Node],
        bounded: bool,
    ) -> Result<Vec<VerboseNode>, crate::convert_tasks::TooDeep> {
        let mut nodes = Vec::with_capacity(source.len());
        Self::expand_into(source, bounded, &mut nodes)?;
        Ok(nodes)
    }
    fn expand_into(
        source: &[Node],
        bounded: bool,
        nodes: &mut Vec<VerboseNode>,
    ) -> Result<(), crate::convert_tasks::TooDeep> {
        nodes.resize(source.len(), VerboseNode::default());
        nodes[0].parent = Index::MAX;
        let mut work = vec![0];
        while let Some(i) = work.pop() {
            let n = source[i as usize];
            let v = &mut nodes[i as usize];
            v.min = n.min;
            v.max = n.max;
            v.tri_count = n.tri_count;
            if n.is_leaf() {
                v.first_tri = n.left_first;
            } else {
                v.left = n.left_first;
                v.right = n.left_first + 1;
                if !crate::convert_tasks::push_children(&mut work, v.left, v.right, bounded) {
                    return Err(crate::convert_tasks::TooDeep);
                }
                nodes[n.left_first as usize].parent = i;
                nodes[n.left_first as usize + 1].parent = i;
            }
        }
        Ok(())
    }
    /// Convert into a fresh verbose destination using its default SAH costs.
    pub fn from_bvh(tree: &Bvh<'a>) -> Self {
        Self::from_bvh_with_costs(tree, crate::SahCosts::default())
    }

    /// Convert with the destination's traversal and intersection costs.
    pub fn from_bvh_with_costs(tree: &Bvh<'a>, costs: crate::SahCosts) -> Self {
        Self::try_from_binary(tree, costs, false).expect("growable conversion stack")
    }
    fn try_from_binary(
        tree: &Bvh<'a>,
        costs: crate::SahCosts,
        bounded: bool,
    ) -> Result<Self, crate::convert_tasks::TooDeep> {
        let nodes = Self::try_expand(&tree.nodes, bounded)?;
        // A cache can declare stale presplit fragments without backing slots.
        // The original file and a second conversion must both stay bounded.
        let mut count = tree.tri_count as usize;
        if !tree.has_build_pool() {
            count = count.min(tree.indices.len());
        }
        let pool = crate::reload_policy::node_slots(count, tree.refittable)
            .expect("verbose node pool overflow");
        Ok(Self {
            costs,
            pool,
            binary_pool: tree.bounded_pool(),
            binary_settings: tree.saved_settings.as_deref().cloned(),
            binary_threaded: tree.threaded_build,
            binary_next_frag: tree.next_frag,
            over_indices: tree.is_over_indices(),
            geometry: tree.geometry.clone(),
            indices: tree.indices.clone(),
            nodes,
            refittable: tree.refittable,
            ordered: tree.has_ordered_nodes(),
            holes: tree.may_have_holes(),
            tri_count: tree.tri_count,
            spatial: tree.spatial,
            watertight: tree.watertight,
            opacity: tree.opacity,
        })
    }
    pub fn costs(&self) -> crate::SahCosts {
        self.costs
    }

    fn preorder(&self, root: Index) -> Vec<usize> {
        Self::node_order(&self.nodes, root)
    }
    fn node_order(nodes: &[VerboseNode], root: Index) -> Vec<usize> {
        let mut order = Vec::new();
        let mut stack = vec![root];
        while let Some(i) = stack.pop() {
            let n = &nodes[i as usize];
            order.push(i as usize);
            if !n.is_leaf() {
                stack.extend([n.right, n.left]);
            }
        }
        order
    }
    pub fn node_count(&self) -> usize {
        self.preorder(0).len()
    }
    pub fn sah_cost(&self, root: Index) -> Float {
        let mut cost = vec![0.; self.nodes.len()];
        for i in self.preorder(root).into_iter().rev() {
            let n = &self.nodes[i];
            let sa = n.surface_area();
            cost[i] = if n.is_leaf() {
                self.costs.intersection as Float * sa * n.tri_count as Float
            } else {
                let total = self.costs.traversal as Float * sa
                    + cost[n.left as usize]
                    + cost[n.right as usize];
                if i == 0 {
                    total / sa
                } else {
                    total
                }
            };
        }
        cost[root as usize]
    }
    /// Collapse as in a conversion back into the original receiver, keeping
    /// attached faces, binary build settings and the verbose cost model.
    /// For a fresh destination without face indices use [Bvh::from_verbose].
    pub fn to_bvh(&self) -> Bvh<'a> {
        self.collapse_binary(self.binary_settings.clone().map(Box::new))
    }

    fn collapse_binary(&self, saved_settings: Option<Box<super::cache::SavedSettings>>) -> Bvh<'a> {
        self.collapse_into(
            saved_settings,
            Vec::with_capacity(self.nodes.len()),
            Vec::new(),
        )
    }

    fn collapse_into(
        &self,
        saved_settings: Option<Box<super::cache::SavedSettings>>,
        nodes: Vec<Node>,
        mut indices: Vec<Index>,
    ) -> Bvh<'a> {
        let nodes = Self::collapse_nodes(&self.nodes, nodes);
        indices.clone_from(&self.indices);
        Bvh {
            pool: Some(self.binary_pool.max(self.nodes.len())),
            threaded_build: self.binary_threaded,
            next_frag: self.binary_next_frag,
            reusable_pool: false,
            costs: self.costs,
            geometry: self.geometry.clone(),
            indices,
            nodes,
            refittable: self.refittable,
            tri_count: self.tri_count,
            spatial: self.spatial,
            watertight: self.watertight,
            opacity: self.opacity,
            saved_settings,
            leaf_limit: 0,
            ordered: true,
            over_indices: self.over_indices,
        }
    }
    fn collapse_nodes(source: &[VerboseNode], nodes: Vec<Node>) -> Vec<Node> {
        Self::collapse_with(source, nodes, |leaf| leaf.first_tri)
    }

    fn collapse_with(
        source: &[VerboseNode],
        mut nodes: Vec<Node>,
        mut first_tri: impl FnMut(&VerboseNode) -> Index,
    ) -> Vec<Node> {
        // Reuse initialized slots when collapsing into the original BVH.
        // Every reachable slot except the reserved node is overwritten.
        nodes.resize(source.len(), Node::default());
        nodes[1] = Node::default();
        let mut used = 2;
        let mut stack = Vec::new();
        let (mut i, mut dst) = (0usize, 0usize);
        loop {
            let n = &source[i];
            nodes[dst] = Node {
                min: n.min,
                max: n.max,
                left_first: if n.is_leaf() {
                    first_tri(n)
                } else {
                    used as Index
                },
                tri_count: n.tri_count,
            };
            if n.is_leaf() {
                let Some(next) = stack.pop() else { break };
                (i, dst) = next;
            } else {
                stack.push((n.right as usize, used + 1));
                (i, dst) = (n.left as usize, used);
                used += 2;
            }
        }
        nodes.truncate(used);
        nodes
    }
    pub fn compact(&mut self) {
        // Upstream returns before resetting the flag for a single root leaf.
        if !self.nodes[0].is_leaf() {
            self.pool = self.nodes.len();
            Self::compact_nodes(&mut self.nodes);
            self.holes = false;
        }
    }
    fn compact_nodes(nodes: &mut Vec<VerboseNode>) {
        if nodes[0].is_leaf() {
            return;
        }
        let mut out = Vec::with_capacity(nodes.len());
        Self::compact_into(nodes, &mut out);
        *nodes = out;
    }
    fn compact_into(nodes: &[VerboseNode], out: &mut Vec<VerboseNode>) {
        out.extend_from_slice(&nodes[..2]);
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            let n = out[i];
            if n.is_leaf() {
                continue;
            }
            let j = out.len();
            for child in [n.left, n.right] {
                out.push(VerboseNode {
                    parent: i as Index,
                    ..nodes[child as usize]
                });
            }
            out[i].left = j as Index;
            out[i].right = (j + 1) as Index;
            stack.extend([j + 1, j]);
        }
    }
    pub fn sort_indices(&mut self) {
        Self::sort_leaf_indices(&mut self.nodes, &mut self.indices);
    }
    fn sort_leaf_indices(nodes: &mut [VerboseNode], indices: &mut [Index]) {
        let mut ids = Vec::with_capacity(indices.len());
        Self::sort_into(nodes, indices, &mut ids, &mut Vec::new());
    }
    fn sort_into(
        nodes: &mut [VerboseNode],
        indices: &mut [Index],
        ids: &mut Vec<Index>,
        stack: &mut Vec<Index>,
    ) {
        stack.push(0);
        while let Some(i) = stack.pop() {
            let n = &mut nodes[i as usize];
            if n.is_leaf() {
                let span = n.span();
                n.first_tri = ids.len() as Index;
                ids.extend_from_slice(&indices[span]);
            } else {
                stack.extend([n.right, n.left]);
            }
        }
        // SortIndices overwrites only the reachable prefix. Preserve unused
        // slots from a root-only SBVH or a presplit post-pass.
        crate::optimize_schedule::publish_sorted(indices, ids);
    }
    pub fn split_leaves(&mut self, limit: Index) {
        assert!(limit > 0);
        let mut tasks = Vec::new();
        for root in self.preorder(0) {
            if self.nodes[root].tri_count <= limit {
                continue;
            }
            tasks.push(root);
            // The outer walk visits left first. Inside one original leaf
            // the new right half is split first, which determines numbering.
            while let Some(i) = tasks.pop() {
                let n = self.nodes[i];
                if n.tri_count <= limit {
                    continue;
                }
                let j = self.nodes.len();
                let half = n.tri_count / 2;
                for (first_tri, tri_count) in [
                    (n.first_tri, half),
                    (n.first_tri + half, n.tri_count - half),
                ] {
                    let mut child = VerboseNode {
                        parent: i as Index,
                        first_tri,
                        tri_count,
                        ..Default::default()
                    };
                    let mut bounds = Node::empty();
                    for &id in &self.indices[child.span()] {
                        let f = self.geometry.view().fragment(id);
                        bounds.grow(f.min, f.max);
                    }
                    child.min = bounds.min;
                    child.max = bounds.max;
                    self.nodes.push(child);
                }
                self.nodes[i].left = j as Index;
                self.nodes[i].right = (j + 1) as Index;
                self.nodes[i].tri_count = 0;
                tasks.extend([j, j + 1]);
            }
        }
    }
    pub fn merge_leaves(&mut self, cap: Index) {
        let mut sizes = vec![0; self.nodes.len()];
        for i in self.preorder(0).into_iter().rev() {
            let n = &self.nodes[i];
            sizes[i] = if n.is_leaf() {
                n.tri_count
            } else {
                sizes[n.left as usize] + sizes[n.right as usize]
            };
        }
        let mut stack = vec![0usize];
        let mut ids = Vec::with_capacity(self.indices.len());
        while let Some(i) = stack.pop() {
            let n = self.nodes[i];
            let first = ids.len() as Index;
            if n.is_leaf() {
                ids.extend_from_slice(&self.indices[n.span()]);
            } else {
                let (a, b) = (n.left as usize, n.right as usize);
                let weighted = |j: usize| self.nodes[j].surface_area() * sizes[j] as Float;
                if sizes[i] <= cap
                    && super::sah::prefer_merge(
                        self.costs,
                        n.surface_area(),
                        sizes[i],
                        weighted(a),
                        weighted(b),
                    )
                {
                    for k in self.preorder(i as Index) {
                        let v = self.nodes[k];
                        if v.is_leaf() {
                            ids.extend_from_slice(&self.indices[v.span()]);
                        }
                    }
                    self.nodes[i].tri_count = sizes[i];
                    self.nodes[i].left = 0;
                    self.nodes[i].right = 0;
                } else {
                    stack.extend([b, a]);
                    continue;
                }
            }
            self.nodes[i].first_tri = first;
        }
        self.indices = ids;
        self.holes = true;
    }
}

#[path = "optimize.rs"]
mod optimize;

#[path = "verbose_refit.rs"]
mod refit;

impl<'a> Bvh<'a> {
    /// Convert into a fresh binary receiver. Like TinyBVH, this copies the
    /// indexed build flag but leaves the destination's face pointer absent.
    /// Triangles are addressed as consecutive vertex triples. Use
    /// [VerboseBvh::to_bvh] to retain the actual face indices.
    pub fn from_verbose(source: &VerboseBvh<'a>) -> std::io::Result<Self> {
        Self::from_verbose_with_costs(source, crate::SahCosts::default())
    }

    /// Fresh conversion using the supplied destination costs. Reject sources
    /// without sufficient consecutive triangle vertices before traversal.
    pub fn from_verbose_with_costs(
        source: &VerboseBvh<'a>,
        costs: crate::SahCosts,
    ) -> std::io::Result<Self> {
        Self::from_verbose_with_pool(source, costs, true)
    }

    /// Convert into a fresh receiver, choosing the TinyBVH binary pool size.
    /// A compact conversion reserves the source's used slots, including any
    /// holes. Otherwise the full verbose pool is retained. Only reachable
    /// nodes are emitted in either case.
    pub fn from_verbose_with_pool(
        source: &VerboseBvh<'a>,
        costs: crate::SahCosts,
        compact: bool,
    ) -> std::io::Result<Self> {
        let invalid = || {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "fresh verbose conversion requires complete triangle triples",
            )
        };
        let geometry = source.geometry.without_indices().ok_or_else(invalid)?;
        let count = geometry.view().count();
        if count < source.geometry.view().count() {
            // A padded indexed cache may have more faces than consecutive
            // triples. Only the reachable leaf ranges address vertices.
            for i in source.preorder(0) {
                let node = &source.nodes[i];
                if node.is_leaf()
                    && source.indices[node.span()]
                        .iter()
                        .any(|&id| usize::try_from(id).map_or(true, |v| v >= count))
                {
                    return Err(invalid());
                }
            }
        }
        let mut result = source.collapse_binary(None);
        result.threaded_build = true;
        result.next_frag = 0;
        result.pool = Some(if compact {
            source.nodes.len()
        } else {
            source.allocated_nodes()
        });
        result.geometry = geometry;
        result.costs = costs;
        Ok(result)
    }
}
