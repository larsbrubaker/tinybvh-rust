// Keep the geometry used to build the hierarchy separate from callbacks
// installed afterwards. An unindexed triangle tree may temporarily use
// callbacks for queries and return to its original triangles on clear.
use super::{
    geometry::{Geometry, Storage},
    Bvh, BvhSlot, CustomGeometry,
};
use std::ops::{Deref, DerefMut};

#[derive(Default)]
pub(crate) struct ProtocolBinary<'a> {
    slot: BvhSlot<'a>,
    pub(crate) callbacks: Option<&'a dyn CustomGeometry>,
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
        self.original = None;
        self.slot = next.into();
        self.bind();
    }

    pub(crate) fn has_vertices(&self) -> bool {
        self.original.is_some() || self.tree().is_some_and(|tree| !tree.is_over_aabbs())
    }

    pub(crate) fn missing_callbacks(&self) -> bool {
        self.callbacks.is_none()
            && self
                .tree()
                .is_some_and(|tree| tree.is_over_aabbs() && !tree.is_tlas())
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
        self.original = None;
        self.callbacks = None;
    }
}
