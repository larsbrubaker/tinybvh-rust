// Keep the geometry used to build the hierarchy separate from callbacks
// installed afterwards. An unindexed triangle tree may temporarily use
// callbacks for queries and return to its original triangles on clear.
use super::{
    geometry::{Faces, Geometry, Storage},
    Bvh, BvhSlot, CustomGeometry, Index, Triangle, Vec3, VertexSlice,
};
use std::ops::{Deref, DerefMut};

#[derive(Default)]
pub(crate) struct ProtocolBinary<'a> {
    slot: BvhSlot<'a>,
    pub(crate) callbacks: Option<&'a dyn CustomGeometry>,
    pub(crate) cache_faces: Option<&'a [[Index; 3]]>,
    original: Option<Storage<'a>>,
}

impl<'a> Deref for ProtocolBinary<'a> {
    type Target = BvhSlot<'a>;
    fn deref(&self) -> &Self::Target {
        &self.slot
    }
}

impl DerefMut for ProtocolBinary<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.slot
    }
}

impl<'a> ProtocolBinary<'a> {
    pub(crate) fn replace_cache(&mut self, next: BvhSlot<'a>) {
        *self = Self {
            slot: next,
            ..Default::default()
        };
    }

    pub(crate) fn replace_bounds(&mut self, next: Bvh<'a>) {
        self.cache_faces = None;
        self.original = None;
        self.slot = next.into();
        self.bind();
    }

    pub(crate) fn has_vertices(&self) -> bool {
        self.original.is_some() || self.tree().is_some_and(|tree| !tree.is_over_aabbs())
    }

    fn restore(&mut self) {
        if let Some(storage) = self.original.take() {
            self.slot.tree_mut().expect("bound triangle tree").geometry = storage;
        }
    }

    pub(crate) fn bind(&mut self) {
        self.restore();
        let Some(tree) = self.slot.tree_mut() else {
            return;
        };
        // Upstream tests indexed geometry and instances before callbacks.
        if tree.is_indexed() || tree.is_tlas() {
            return;
        }
        let source = tree.geometry.view();
        let records = source.count();
        let geometry = Geometry::Custom(self.callbacks, records).into();
        if matches!(source, Geometry::Custom(..)) {
            tree.geometry = geometry;
        } else if self.callbacks.is_some() {
            self.original = Some(std::mem::replace(&mut tree.geometry, geometry));
        }
    }

    pub(crate) fn refit_vertices(&mut self, update: impl FnOnce(&mut Bvh<'a>)) {
        self.restore();
        update(self.slot.tree_mut().expect("checked refit source"));
        self.bind();
    }

    pub(crate) fn triangles_built(&mut self) {
        self.cache_faces = None;
        self.original = None;
        self.callbacks = None;
    }
}

// Keep the same validated input through binary rebuilds and all conversions.
pub(crate) enum ProtocolInput<'a> {
    Strided(VertexSlice<'a>, Option<&'a [[Index; 3]]>),
    Mesh(&'a [Triangle]),
    Indexed(&'a [Vec3], &'a [[Index; 3]]),
}

impl<'a> ProtocolInput<'a> {
    fn geometry(self) -> Geometry<'a> {
        match self {
            Self::Mesh(mesh) => Geometry::Soup(mesh),
            Self::Indexed(vertices, faces) => Geometry::Indexed(vertices, faces),
            Self::Strided(vertices, faces) => Geometry::Strided(vertices, faces.map(Faces::Native)),
        }
    }

    pub(crate) fn rebuild(
        self,
        slot: &mut BvhSlot<'a>,
        settings: crate::BuildSettings,
        quick: bool,
        context: Option<crate::BvhContext<'static>>,
    ) {
        slot.construct_in(self.geometry(), settings, quick, context);
    }

    pub(crate) fn build(
        self,
        settings: crate::BuildSettings,
        context: Option<crate::BvhContext<'static>>,
    ) -> Bvh<'a> {
        let pool = context
            .as_ref()
            .map(super::tree::BuildPool::scheduled)
            .unwrap_or_default();
        Bvh::configured_with_pool(self.geometry(), settings, pool)
    }
}
