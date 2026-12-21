use super::tree::{max, min};
use super::{Bvh, Hit, Index, Node, Ray, Triangle, Vec3};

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

#[derive(Debug, Clone, Copy)]
pub(super) enum Geometry<'a> {
    Soup(&'a [Triangle]),
    Indexed(&'a [Vec3], &'a [[Index; 3]]),
    Instances(&'a [super::Instance<'a>]),
    Custom(&'a dyn CustomGeometry),
}

impl Geometry<'_> {
    pub(super) fn count(self) -> usize {
        match self {
            Self::Instances(i) => i.len(),
            Self::Soup(t) => t.len(),
            Self::Indexed(_, faces) => faces.len(),
            Self::Custom(g) => g.primitive_count(),
        }
    }
    #[inline]
    pub(super) fn triangle(self, i: Index) -> Triangle {
        match self {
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
    pub fn is_indexed(&self) -> bool {
        matches!(self.geometry, Geometry::Indexed(..))
    }
    pub fn build_custom(primitives: &'a dyn CustomGeometry) -> Self {
        Self::construct(Geometry::Custom(primitives), true, 0)
    }

    /// Recompute bounds bottom-up without changing primitive order or topology.
    /// The replacement mesh must have the original number of triangles.
    pub fn refit(&mut self, triangles: &'a [Triangle]) {
        self.update_bounds(Geometry::Soup(triangles));
    }
    /// Refit with new vertex positions or a replacement face list of equal length.
    pub fn refit_indexed(&mut self, vertices: &'a [Vec3], faces: &'a [[Index; 3]]) {
        assert!(faces
            .iter()
            .flatten()
            .all(|&i| (i as u64) < vertices.len() as u64));
        self.update_bounds(Geometry::Indexed(vertices, faces));
    }
    fn update_bounds(&mut self, geometry: Geometry<'a>) {
        assert_eq!(geometry.count(), self.indices.len());
        assert!(!matches!(
            self.geometry,
            Geometry::Custom(_) | Geometry::Instances(_)
        ));
        if !self.ordered {
            self.compact();
        }
        for i in (0..self.nodes.len()).rev() {
            if i == 1 {
                continue;
            }
            let node = self.nodes[i];
            let start = node.left_first as usize;
            let mut bounds = Node::empty();
            if node.is_leaf() {
                for &id in &self.indices[start..start + node.tri_count as usize] {
                    let [a, b, c] = geometry.triangle(id);
                    // Keep TinyBVH's operand order for signed zero ties.
                    for k in 0..3 {
                        bounds.min[k] = min(min(a[k], bounds.min[k]), min(b[k], c[k]));
                        bounds.max[k] = max(max(a[k], bounds.max[k]), max(b[k], c[k]));
                    }
                }
            } else {
                bounds = self.nodes[start];
                let right = self.nodes[start + 1];
                bounds.grow(right.min, right.max);
            }
            self.nodes[i].min = bounds.min;
            self.nodes[i].max = bounds.max;
        }
        self.geometry = geometry;
    }
}
