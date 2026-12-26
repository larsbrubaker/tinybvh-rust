use super::tree::{max, min};
use super::{Bvh, Float, Hit, Index, Node, Ray, Triangle, Vec3};

/// Safe counterpart of the bounds, closest-hit and shadow callbacks.
/// Bounds and intersection routines must refer to the same primitive order.
pub trait CustomGeometry: Sync + std::fmt::Debug {
    fn primitive_count(&self) -> usize;
    fn bounds(&self, id: Index) -> (Vec3, Vec3);
    /// Return an accepted hit or None. A callback can resolve a tie at
    /// the current limit by returning a replacement hit at that distance.
    fn intersect(&self, ray: &Ray, id: Index) -> Option<Hit>;
    fn is_occluded(&self, ray: &Ray, id: Index) -> bool {
        self.intersect(ray, id).is_some()
    }
}

// Embedded cache faces need not be aligned for native index loads.
#[derive(Debug, Clone, Copy)]
pub(super) enum Faces<'a> {
    Native(&'a [[Index; 3]]),
    Bytes(&'a [u8]),
}
impl Faces<'_> {
    pub(super) fn len(self) -> usize {
        match self {
            Self::Native(f) => f.len(),
            Self::Bytes(b) => b.len() / size_of::<[Index; 3]>(),
        }
    }
    pub(super) fn get(self, i: usize) -> [Index; 3] {
        match self {
            Self::Native(f) => f[i],
            Self::Bytes(b) => std::array::from_fn(|k| {
                let start = (3 * i + k) * size_of::<Index>();
                Index::from_ne_bytes(b[start..start + size_of::<Index>()].try_into().unwrap())
            }),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Geometry<'a> {
    Strided(VertexSlice<'a>, Option<Faces<'a>>),
    Soup(&'a [Triangle]),
    // A fresh conversion can retain unused records beyond its final face.
    Triples(&'a [Vec3], usize),
    Indexed(&'a [Vec3], &'a [[Index; 3]]),
    Instances(&'a [super::Instance<'a>]),
    Custom(Option<&'a dyn CustomGeometry>, usize),
}

#[path = "geometry_storage.rs"]
mod storage;
pub(super) use storage::Storage;

impl Geometry<'_> {
    pub(super) fn indexed(self) -> bool {
        matches!(self, Self::Indexed(..) | Self::Strided(_, Some(_)))
    }

    pub(super) fn count(self) -> usize {
        match self {
            Self::Instances(i) => i.len(),
            Self::Strided(v, faces) => faces.map_or(v.triangles, Faces::len),
            Self::Soup(t) => t.len(),
            Self::Triples(_, n) => n,
            Self::Indexed(_, faces) => faces.len(),
            Self::Custom(_, count) => count,
        }
    }
    #[inline]
    pub(super) fn triangle(self, i: Index) -> Triangle {
        match self {
            Self::Strided(v, Some(faces)) => faces
                .get(i as usize)
                .map(|k| v.vertex(usize::try_from(k).unwrap())),
            Self::Strided(v, None) => std::array::from_fn(|k| v.vertex(i as usize * 3 + k)),
            Self::Soup(t) => t[i as usize],
            Self::Triples(v, _) => v.as_chunks::<3>().0[i as usize],
            Self::Indexed(v, faces) => faces[i as usize]
                .map(|k| v[usize::try_from(k).expect("vertex index exceeds address space")]),
            Self::Custom(..) | Self::Instances(_) => unreachable!("expected a triangle mesh"),
        }
    }
    pub(super) fn fragment(self, i: Index) -> Node {
        if let Self::Instances(v) = self {
            return v[i as usize].bounds;
        }
        if let Self::Custom(Some(g), _) = self {
            let (min, max) = g.bounds(i);
            return Node {
                min,
                max,
                ..Node::default()
            };
        }
        let [a, b, c] = self.triangle(i);
        let mut f = Node {
            min: a,
            max: a,
            ..Node::default()
        };
        f.grow(b, b);
        f.grow(c, c);
        f
    }
}

impl<'a> Bvh<'a> {
    /// Build with shared vertices. Each face supplies three zero-based indices.
    pub fn build_indexed(vertices: &'a [Vec3], faces: &'a [[Index; 3]]) -> Self {
        Self::build_indexed_with_threads(vertices, faces, 0)
    }
    pub fn build_indexed_with_threads(
        vertices: &'a [Vec3],
        faces: &'a [[Index; 3]],
        threads: usize,
    ) -> Self {
        Self::construct(Geometry::Indexed(vertices, faces), true, threads)
    }
    /// First word of a native binary cache, including the precision and layout.
    pub fn cache_header(&self) -> u32 {
        super::cache::HEADER
    }
    /// Binary trees always own their node and primitive index buffers.
    pub fn is_rebuildable(&self) -> bool {
        true
    }
    /// TinyBVH clears the holes flag when converting a merged verbose tree
    /// back to binary. Even FitLeafs' detached storage leaves this flag clear.
    pub fn may_have_holes(&self) -> bool {
        false
    }
    /// The upstream builder's refittable flag. Presplit full-sweep trees
    /// can report true even with duplicate references. Refit expands each
    /// referenced fragment to the bounds of its complete triangle.
    /// A top-level tree still requires a rebuild when its instances move.
    pub fn is_refittable(&self) -> bool {
        self.refittable
    }
    /// Whether the builder guarantees that children follow their parent.
    pub fn has_ordered_nodes(&self) -> bool {
        self.ordered
    }
    /// Whether the builder used primitive bounds instead of triangle vertices.
    pub fn is_over_aabbs(&self) -> bool {
        matches!(
            self.geometry.view(),
            Geometry::Instances(_) | Geometry::Custom(..)
        )
    }
    /// Whether the builder used an index buffer to look up vertices.
    pub fn is_over_indices(&self) -> bool {
        self.over_indices
    }
    /// A zero subdivision disables the attached opacity maps.
    pub fn has_opacity_micro_maps(&self) -> bool {
        self.opacity.is_some()
    }
    /// A top-level tree stores instances of other trees.
    pub fn is_tlas(&self) -> bool {
        matches!(self.geometry.view(), Geometry::Instances(_))
    }
    /// A bottom-level tree stores triangle or custom geometry directly.
    pub fn is_blas(&self) -> bool {
        !self.is_tlas()
    }
    /// True when primitive queries use user-provided callbacks.
    pub fn has_custom_geometry(&self) -> bool {
        matches!(self.geometry.view(), Geometry::Custom(Some(_), _))
    }
    pub fn is_indexed(&self) -> bool {
        self.geometry.view().indexed()
    }
    pub fn build_custom(primitives: &'a dyn CustomGeometry) -> Self {
        Self::build_custom_configured(primitives, Default::default())
    }

    /// Build over callback bounds using costs, worker limit and forced splits.
    /// The upstream bounds builder ignores triangle-specific settings.
    pub fn build_custom_configured(
        primitives: &'a dyn CustomGeometry,
        settings: crate::BuildSettings,
    ) -> Self {
        Self::build_weighted(
            Geometry::Custom(Some(primitives), primitives.primitive_count()),
            settings.bounds_options(),
            settings.costs,
            settings.bins,
        )
    }

    /// Recompute bounds bottom-up without changing primitive order or topology.
    /// The replacement mesh must have the original number of triangles.
    pub fn refit(&mut self, triangles: &'a [Triangle]) {
        self.refit_with_threads(triangles, 0);
    }
    /// Zero selects available CPUs. One keeps the single reverse sweep.
    pub fn refit_with_threads(&mut self, triangles: &'a [Triangle], threads: usize) {
        self.update_bounds(Geometry::Soup(triangles), threads);
    }
    /// Refit with new vertex positions or a replacement face list of equal length.
    pub fn refit_indexed(&mut self, vertices: &'a [Vec3], faces: &'a [[Index; 3]]) {
        self.refit_indexed_with_threads(vertices, faces, 0);
    }
    /// Refit with an explicit worker limit. Zero selects available native CPUs.
    pub fn refit_indexed_with_threads(
        &mut self,
        vertices: &'a [Vec3],
        faces: &'a [[Index; 3]],
        threads: usize,
    ) {
        assert!(faces
            .iter()
            .flatten()
            .all(|&i| (i as u64) < vertices.len() as u64));
        self.update_bounds(Geometry::Indexed(vertices, faces), threads);
    }
    pub(super) fn update_bounds(&mut self, storage: impl Into<Storage<'a>>, threads: usize) {
        let storage = storage.into();
        let geometry = storage.view();
        assert!(
            self.refittable,
            "rebuild spatial splits after changing geometry"
        );
        // Full sweep can split one source face into several references.
        // Each leaf reads original face IDs, including repeated IDs.
        assert_eq!(geometry.count(), self.source_count());
        assert!(!matches!(
            self.geometry.view(),
            Geometry::Custom(..) | Geometry::Instances(_)
        ));
        if !self.ordered {
            self.compact_with_threads(threads);
        }
        match geometry {
            Geometry::Soup(triangles) => self.refit_nodes(threads, |id| triangles[id as usize]),
            _ => self.refit_nodes(threads, |id| geometry.triangle(id)),
        }
        self.geometry = storage;
    }

    fn refit_nodes(&mut self, threads: usize, triangle: impl Fn(Index) -> Triangle + Sync) {
        let indices = &self.indices;
        let refit_leaf = |node: &mut Node| {
            let ids = crate::refit_order::leaf_ids(
                indices,
                node.left_first as usize,
                node.tri_count as usize,
            );
            // Avoid the variable-length reduction for a single primitive.
            // Write directly to the node so both precisions can vectorize.
            // Retain the initial far sentinels and right-hand tie order.
            if let &[id] = ids {
                let [a, b, c] = triangle(id);
                for k in 0..3 {
                    node.min[k] = min(min(a[k], super::FAR), min(b[k], c[k]));
                    node.max[k] = max(max(a[k], -super::FAR), max(b[k], c[k]));
                }
                return;
            }
            let mut bounds = Node::empty();
            for &id in ids {
                let [a, b, c] = triangle(id);
                // Keep TinyBVH's operand order for signed zero ties.
                for k in 0..3 {
                    bounds.min[k] = min(min(a[k], bounds.min[k]), min(b[k], c[k]));
                    bounds.max[k] = max(max(a[k], bounds.max[k]), max(b[k], c[k]));
                }
            }
            node.min = bounds.min;
            node.max = bounds.max;
        };
        let workers = if indices.len() < 16384 {
            1
        } else {
            crate::parallel::workers(threads).min(indices.len() / 8192)
        };
        let reduce = |nodes: &mut [Node], i: usize, left: usize| {
            let pair = &nodes[left..left + 2];
            let mut bounds = pair[0];
            bounds.grow(pair[1].min, pair[1].max);
            nodes[i].min = bounds.min;
            nodes[i].max = bounds.max;
        };
        let finish = |nodes: &mut [Node], i: usize| {
            let left = nodes[i].left_first as usize;
            let (left, _) = crate::partition::refit_children(i, left, nodes.len());
            reduce(nodes, i, left);
        };
        if workers == 1 {
            let nodes = &mut self.nodes;
            for i in (0..nodes.len()).rev() {
                if i == 1 {
                    continue;
                }
                if nodes[i].is_leaf() {
                    refit_leaf(&mut nodes[i])
                } else {
                    finish(nodes, i)
                }
            }
            return;
        }
        // Each worker computes all complete subtrees within its range.
        // Defer parents crossing a boundary and their ancestors. The bitmap
        // tracks dependencies even for compacted trees without DFS order.
        let process = |base: usize, nodes: &mut [Node]| {
            let mut pending = vec![false; nodes.len()];
            let mut deferred = Vec::new();
            for i in (0..nodes.len()).rev() {
                if base + i == 1 {
                    continue;
                }
                if nodes[i].is_leaf() {
                    refit_leaf(&mut nodes[i]);
                    continue;
                }
                let left = nodes[i].left_first as usize;
                if let Some(local) =
                    crate::partition::local_children(base, base + i, left, nodes.len())
                {
                    if !pending[local] && !pending[local + 1] {
                        reduce(nodes, i, local);
                        continue;
                    }
                }
                pending[i] = true;
                deferred.push(base + i);
            }
            deferred
        };
        for i in crate::parallel::reverse_chunks(&mut self.nodes, workers, process) {
            finish(&mut self.nodes, i)
        }
    }
}

/// Borrowed native-endian XYZ records. Byte stride includes any trailing
/// attributes or padding. Slice the byte buffer at the first X coordinate.
#[derive(Clone, Copy, Debug)]
pub struct VertexSlice<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) count: usize,
    pub(super) triangles: usize,
    pub(super) stride: usize,
    // Provenance follows this exact slice through conversion and refit.
    pub(super) embedded: bool,
}
impl<'a> VertexSlice<'a> {
    /// Reject overlapping coordinates, truncation and offset overflow.
    pub fn new(bytes: &'a [u8], count: usize, stride: usize) -> Option<Self> {
        let xyz = size_of::<Vec3>();
        if !crate::reload_policy::records_fit(bytes.len(), count, stride, xyz) {
            return None;
        }
        Some(Self {
            bytes,
            count,
            stride,
            triangles: crate::reload_policy::triangle_count(count),
            embedded: false,
        })
    }
    pub(super) fn vertex(self, i: usize) -> Vec3 {
        assert!(i < self.count, "vertex index outside slice");
        let start = i * self.stride;
        std::array::from_fn(|k| {
            let offset = start + k * size_of::<Float>();
            Float::from_ne_bytes(
                self.bytes[offset..offset + size_of::<Float>()]
                    .try_into()
                    .unwrap(),
            )
        })
    }
}
impl<'a> Bvh<'a> {
    /// Construct over interleaved vertex attributes without copying the mesh.
    pub fn build_strided(
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[Index; 3]]>,
        options: crate::BuildOptions,
    ) -> Self {
        Self::build_geometry(
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            options,
        )
    }
    pub fn refit_strided(&mut self, vertices: VertexSlice<'a>, faces: Option<&'a [[Index; 3]]>) {
        self.refit_strided_with_threads(vertices, faces, 0);
    }
    /// Refit with an explicit worker limit. Zero selects available native CPUs.
    pub fn refit_strided_with_threads(
        &mut self,
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[Index; 3]]>,
        threads: usize,
    ) {
        if let Some(faces) = faces {
            assert!(faces
                .iter()
                .flatten()
                .all(|&i| (i as u64) < vertices.count as u64));
        }
        self.update_bounds(
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            threads,
        );
    }
}
