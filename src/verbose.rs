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
    geometry: Geometry<'a>,
    indices: Vec<Index>,
    nodes: Vec<VerboseNode>,
    refittable: bool,
    ordered: bool,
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
        matches!(self.geometry, Geometry::Instances(_) | Geometry::Custom(_))
    }
    pub fn is_over_indices(&self) -> bool {
        matches!(
            self.geometry,
            Geometry::Indexed(..) | Geometry::Strided(_, Some(_))
        )
    }
    pub fn has_opacity_micro_maps(&self) -> bool {
        self.opacity.is_some()
    }
    pub fn set_opacity_micro_maps(&mut self, data: &'a [u32], resolution: u32) {
        self.opacity = Opacity::new(data, resolution, self.geometry.count());
    }
    pub fn nodes(&self) -> &[VerboseNode] {
        &self.nodes
    }
    pub fn primitive_indices(&self) -> &[Index] {
        &self.indices
    }
    fn expand(source: &[Node]) -> Vec<VerboseNode> {
        let mut nodes = vec![VerboseNode::default(); source.len()];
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
                work.extend([v.right, v.left]);
                nodes[n.left_first as usize].parent = i;
                nodes[n.left_first as usize + 1].parent = i;
            }
        }
        nodes
    }
    pub fn from_bvh(tree: &Bvh<'a>) -> Self {
        let nodes = Self::expand(&tree.nodes);
        Self {
            costs: tree.costs,
            geometry: tree.geometry,
            indices: tree.indices.clone(),
            nodes,
            refittable: tree.refittable,
            ordered: tree.has_ordered_nodes(),
            holes: tree.may_have_holes(),
            tri_count: tree.tri_count,
            spatial: tree.spatial,
            watertight: tree.watertight,
            opacity: tree.opacity,
        }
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
    /// Emit adjacent sibling pairs in depth-first order, omitting holes.
    pub fn to_bvh(&self) -> Bvh<'a> {
        let nodes = Self::collapse(&self.nodes);
        Bvh {
            costs: self.costs,
            geometry: self.geometry,
            indices: self.indices.clone(),
            nodes,
            refittable: self.refittable,
            tri_count: self.tri_count,
            spatial: self.spatial,
            watertight: self.watertight,
            opacity: self.opacity,
            saved_settings: None,
            leaf_limit: 0,
            ordered: true,
        }
    }
    fn collapse(source: &[VerboseNode]) -> Vec<Node> {
        let mut nodes = Vec::with_capacity(source.len());
        nodes.extend([Node::default(); 2]);
        let mut stack = vec![(0, 0)];
        while let Some((i, dst)) = stack.pop() {
            let n = &source[i];
            let mut out = Node {
                min: n.min,
                max: n.max,
                left_first: n.first_tri,
                tri_count: n.tri_count,
            };
            if !n.is_leaf() {
                let j = nodes.len();
                out.left_first = j as Index;
                nodes.extend([Node::default(); 2]);
                stack.extend([(n.right as usize, j + 1), (n.left as usize, j)]);
            }
            nodes[dst] = out;
        }
        nodes
    }
    pub fn compact(&mut self) {
        // Upstream returns before resetting the flag for a single root leaf.
        if !self.nodes[0].is_leaf() {
            Self::compact_nodes(&mut self.nodes);
            self.holes = false;
        }
    }
    fn compact_nodes(nodes: &mut Vec<VerboseNode>) {
        if nodes[0].is_leaf() {
            return;
        }
        let mut out = nodes[..2].to_vec();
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
        *nodes = out;
    }
    pub fn sort_indices(&mut self) {
        Self::sort_leaf_indices(&mut self.nodes, &mut self.indices);
    }
    fn sort_leaf_indices(nodes: &mut [VerboseNode], indices: &mut [Index]) {
        let mut ids = Vec::with_capacity(indices.len());
        for i in Self::node_order(nodes, 0) {
            let n = &mut nodes[i];
            if n.is_leaf() {
                let span = n.span();
                n.first_tri = ids.len() as Index;
                ids.extend_from_slice(&indices[span]);
            }
        }
        // SortIndices overwrites only the reachable prefix. Preserve unused
        // slots from a root-only SBVH or a presplit post-pass.
        indices[..ids.len()].copy_from_slice(&ids);
    }
    pub fn refit(&mut self, mesh: &'a [Triangle]) {
        assert!(!self.spatial);
        assert_eq!(mesh.len(), self.indices.len());
        self.geometry = Geometry::Soup(mesh);
        self.refit_subtree(0, false);
    }
    pub fn refit_subtree(&mut self, root: Index, skip_leaves: bool) {
        assert!(skip_leaves || !self.spatial);
        for i in self.preorder(root).into_iter().rev() {
            let n = &self.nodes[i];
            let mut bounds = Node::empty();
            if n.is_leaf() {
                if skip_leaves {
                    continue;
                }
                for &id in &self.indices[n.span()] {
                    for p in self.geometry.triangle(id) {
                        bounds.grow(p, p);
                    }
                }
            } else {
                let a = &self.nodes[n.left as usize];
                let b = &self.nodes[n.right as usize];
                bounds.min = a.min;
                bounds.max = a.max;
                bounds.grow(b.min, b.max);
            }
            self.nodes[i].min = bounds.min;
            self.nodes[i].max = bounds.max;
        }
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
                        let f = self.geometry.fragment(id);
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
