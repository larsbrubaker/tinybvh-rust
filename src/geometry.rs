use super::tree::{max, min};
use super::{Bvh, Float, Hit, Index, Node, Ray, Triangle, Vec3};

/// Safe counterpart of the bounds, closest-hit and shadow callbacks.
/// Bounds and intersection routines must refer to the same primitive order.
pub trait CustomGeometry: Sync + std::fmt::Debug {
    fn primitive_count(&self) -> usize;
    fn bounds(&self, id: Index) -> (Vec3, Vec3);
    /// Return an accepted hit inside the current ray interval, or None.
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
    Indexed(&'a [Vec3], &'a [[Index; 3]]),
    Instances(&'a [super::Instance<'a>]),
    Custom(&'a dyn CustomGeometry),
}

impl Geometry<'_> {
    pub(super) fn count(self) -> usize {
        match self {
            Self::Instances(i) => i.len(),
            Self::Strided(v, faces) => faces.map_or(v.count / 3, Faces::len),
            Self::Soup(t) => t.len(),
            Self::Indexed(_, faces) => faces.len(),
            Self::Custom(g) => g.primitive_count(),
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
            Self::Indexed(v, faces) => faces[i as usize]
                .map(|k| v[usize::try_from(k).expect("vertex index exceeds address space")]),
            Self::Custom(_) | Self::Instances(_) => unreachable!("expected a triangle mesh"),
        }
    }
    pub(super) fn fragment(self, i: Index) -> Node {
        if let Self::Instances(v) = self {
            return v[i as usize].bounds;
        }
        if let Self::Custom(g) = self {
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
    /// A top-level tree stores instances of other trees.
    pub fn is_tlas(&self) -> bool {
        matches!(self.geometry, Geometry::Instances(_))
    }
    /// A bottom-level tree stores triangle or custom geometry directly.
    pub fn is_blas(&self) -> bool {
        !self.is_tlas()
    }
    /// True when primitive queries use user-provided callbacks.
    pub fn has_custom_geometry(&self) -> bool {
        matches!(self.geometry, Geometry::Custom(_))
    }
    pub fn is_indexed(&self) -> bool {
        matches!(
            self.geometry,
            Geometry::Indexed(..) | Geometry::Strided(_, Some(_))
        )
    }
    pub fn build_custom(primitives: &'a dyn CustomGeometry) -> Self {
        Self::construct(Geometry::Custom(primitives), true, 0)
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
    fn update_bounds(&mut self, geometry: Geometry<'a>, threads: usize) {
        assert!(
            !self.spatial,
            "rebuild spatial splits after changing geometry"
        );
        assert_eq!(geometry.count(), self.indices.len());
        assert!(!matches!(
            self.geometry,
            Geometry::Custom(_) | Geometry::Instances(_)
        ));
        if !self.ordered {
            self.compact();
        }
        match geometry {
            Geometry::Soup(triangles) => self.refit_nodes(threads, |id| triangles[id as usize]),
            _ => self.refit_nodes(threads, |id| geometry.triangle(id)),
        }
        self.geometry = geometry;
    }

    fn refit_nodes(&mut self, threads: usize, triangle: impl Fn(Index) -> Triangle + Sync) {
        let indices = &self.indices;
        let refit_leaf = |node: &mut Node| {
            let start = node.left_first as usize;
            let mut bounds = Node::empty();
            for &id in &indices[start..start + node.tri_count as usize] {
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
        // Leaves only read the immutable mesh and permutation. Join before
        // reducing interiors so a child may live in any worker's chunk.
        let workers = if indices.len() < 16384 {
            1
        } else {
            crate::parallel::workers(threads).min(indices.len() / 8192)
        };
        if workers > 1 {
            let chunk_size = self.nodes.len().div_ceil(workers);
            let process = |nodes: &mut [Node]| {
                for node in nodes {
                    if node.is_leaf() {
                        refit_leaf(node);
                    }
                }
            };
            std::thread::scope(|scope| {
                let mut chunks = self.nodes.chunks_mut(chunk_size);
                let first = chunks.next().unwrap();
                for chunk in chunks {
                    scope.spawn(move || process(chunk));
                }
                process(first);
            });
        }
        for i in (0..self.nodes.len()).rev() {
            if i == 1 {
                continue;
            }
            if self.nodes[i].is_leaf() {
                if workers == 1 {
                    refit_leaf(&mut self.nodes[i]);
                }
            } else {
                let start = self.nodes[i].left_first as usize;
                debug_assert!(i < start && start >= 2 && start + 1 < self.nodes.len());
                let (left, right) = crate::partition::refit_children(i, start, self.nodes.len());
                let mut bounds = self.nodes[left];
                let right = self.nodes[right];
                bounds.grow(right.min, right.max);
                self.nodes[i].min = bounds.min;
                self.nodes[i].max = bounds.max;
            }
        }
    }
}

/// Borrowed native-endian XYZ records. Byte stride includes any trailing
/// attributes or padding. Slice the byte buffer at the first X coordinate.
#[derive(Clone, Copy, Debug)]
pub struct VertexSlice<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) count: usize,
    pub(super) stride: usize,
}
impl<'a> VertexSlice<'a> {
    /// Reject overlapping coordinates, truncation and offset overflow.
    pub fn new(bytes: &'a [u8], count: usize, stride: usize) -> Option<Self> {
        let xyz = size_of::<Vec3>();
        if stride < xyz
            || (count != 0 && (count - 1).checked_mul(stride)?.checked_add(xyz)? > bytes.len())
        {
            return None;
        }
        Some(Self {
            bytes,
            count,
            stride,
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
