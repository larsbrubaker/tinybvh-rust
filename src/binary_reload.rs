// Mutable BVH::Load receivers can be empty. Keep this state separate
// from Bvh, whose traversal and maintenance methods require a root.
use super::super::triangle::Opacity;
use super::{
    invalid, read_costs, require, BinaryImage, Bvh, Faces, Geometry, Index, Result, Triangle, Vec3,
    VertexSlice,
};
use crate::{
    reload_policy::{action, Action},
    SahCosts,
};

#[derive(Debug)]
enum Contents<'a> {
    Loaded(Bvh<'a>),
    Empty {
        flags: [bool; 6],
        costs: SahCosts,
        opacity: Option<Opacity<'a>>,
        watertight: bool,
    },
}

/// Receiver for TinyBVH's in-place binary cache loads.
///
/// A wrong layout or external triangle count leaves the previous tree intact.
/// An index-kind mismatch, a TLAS or missing requested file geometry clears
/// the tree. Check [Self::tree] after an error. Borrowed opacity maps and the
/// watertight traversal setting survive both outcomes.
#[derive(Debug)]
pub struct BvhSlot<'a>(Contents<'a>);

impl<'a> From<Bvh<'a>> for BvhSlot<'a> {
    fn from(tree: Bvh<'a>) -> Self {
        Self(Contents::Loaded(tree))
    }
}

impl Default for BvhSlot<'_> {
    fn default() -> Self {
        Self(Contents::Empty {
            flags: [true, true, false, true, false, false],
            costs: SahCosts::default(),
            opacity: None,
            watertight: false,
        })
    }
}

macro_rules! base_flag {
    ($name:ident, $offset:literal) => {
        pub fn $name(&self) -> bool {
            match &self.0 {
                Contents::Loaded(tree) => tree.$name(),
                Contents::Empty { flags, .. } => flags[$offset],
            }
        }
    };
}

impl<'a> BvhSlot<'a> {
    base_flag!(is_refittable, 0);
    base_flag!(is_rebuildable, 1);
    base_flag!(may_have_holes, 2);
    base_flag!(has_ordered_nodes, 3);
    base_flag!(is_over_aabbs, 4);
    base_flag!(is_over_indices, 5);

    pub fn tree(&self) -> Option<&Bvh<'a>> {
        match &self.0 {
            Contents::Loaded(tree) => Some(tree),
            Contents::Empty { .. } => None,
        }
    }
    pub fn tree_mut(&mut self) -> Option<&mut Bvh<'a>> {
        match &mut self.0 {
            Contents::Loaded(tree) => Some(tree),
            Contents::Empty { .. } => None,
        }
    }
    /// Transfer the tree without copying its buffers, leaving a reusable
    /// empty receiver as in `BVH::ReleaseOwnership`. Flags, costs, opacity
    /// maps and the watertight option survive the transfer. Releasing an
    /// already empty slot returns `None` without changing its settings.
    ///
    /// For a non-owning reference, borrow with [Self::tree] instead.
    pub fn release_ownership(&mut self) -> Option<Bvh<'a>> {
        let tree = self.tree()?;
        let empty = Contents::Empty {
            flags: [
                tree.is_refittable(),
                tree.is_rebuildable(),
                tree.may_have_holes(),
                tree.has_ordered_nodes(),
                tree.is_over_aabbs(),
                tree.is_over_indices(),
            ],
            costs: tree.costs(),
            opacity: tree.opacity,
            watertight: tree.watertight,
        };
        std::mem::replace(self, Self(empty)).into_tree()
    }

    pub fn into_tree(self) -> Option<Bvh<'a>> {
        match self.0 {
            Contents::Loaded(tree) => Some(tree),
            Contents::Empty { .. } => None,
        }
    }
    pub fn costs(&self) -> SahCosts {
        match &self.0 {
            Contents::Loaded(tree) => tree.costs(),
            Contents::Empty { costs, .. } => *costs,
        }
    }
    pub fn has_opacity_micro_maps(&self) -> bool {
        match &self.0 {
            Contents::Loaded(tree) => tree.has_opacity_micro_maps(),
            Contents::Empty { opacity, .. } => opacity.is_some(),
        }
    }
    /// Map capacity is checked again against each newly loaded geometry.
    pub fn set_opacity_micro_maps(&mut self, data: &'a [u32], resolution: u32) {
        match &mut self.0 {
            Contents::Loaded(tree) => tree.set_opacity_micro_maps(data, resolution),
            Contents::Empty { opacity, .. } => *opacity = Opacity::new(data, resolution, 0),
        }
    }

    /// Load nodes and borrow the geometry embedded in the file.
    pub fn reload(&mut self, bytes: &'a [u8]) -> Result<()> {
        self.replace(bytes, None, |g| g.ok_or_else(invalid))
    }
    /// Supply triangles in the original primitive order, overriding file geometry.
    pub fn reload_with_mesh(&mut self, bytes: &[u8], mesh: &'a [Triangle]) -> Result<()> {
        self.external(bytes, Geometry::Soup(mesh))
    }
    /// Supply vertices and faces for a cache built over indexed triangles.
    pub fn reload_indexed(
        &mut self,
        bytes: &[u8],
        vertices: &'a [Vec3],
        faces: &'a [[Index; 3]],
    ) -> Result<()> {
        self.external(bytes, Geometry::Indexed(vertices, faces))
    }
    /// Supply interleaved vertex records with optional face indices.
    pub fn reload_strided(
        &mut self,
        bytes: &[u8],
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[Index; 3]]>,
    ) -> Result<()> {
        self.external(bytes, Geometry::Strided(vertices, faces.map(Faces::Native)))
    }
    fn external(&mut self, bytes: &[u8], geometry: Geometry<'a>) -> Result<()> {
        let (_, faces) = geometry.source()?;
        self.replace(bytes, Some((geometry.count(), faces.is_some())), |_| {
            Ok(geometry)
        })
    }
    fn replace<'b>(
        &mut self,
        bytes: &'b [u8],
        supplied: Option<(usize, bool)>,
        resolve: impl FnOnce(Option<Geometry<'b>>) -> Result<Geometry<'a>>,
    ) -> Result<()> {
        let file = BinaryImage::read(bytes)?;
        let (opacity, watertight) = match &self.0 {
            Contents::Loaded(tree) => (tree.opacity, tree.watertight),
            Contents::Empty {
                opacity,
                watertight,
                ..
            } => (*opacity, *watertight),
        };
        match action(
            supplied,
            file.n,
            file.indexed,
            file.embedded.is_some(),
            file.is_tlas(),
        ) {
            Action::Keep => return Err(invalid()),
            Action::Clear => {
                self.0 = Contents::Empty {
                    flags: std::array::from_fn(|i| file.image[i] != 0),
                    costs: read_costs(&file.image),
                    opacity,
                    watertight,
                };
                return Err(invalid());
            }
            Action::Decode => {}
        }
        let mut next = file.decode(resolve)?;
        if let Some(map) = opacity {
            require(map.covers(next.geometry.count()))?;
        }
        next.watertight = watertight;
        next.opacity = opacity;
        self.0 = Contents::Loaded(next);
        Ok(())
    }
}

#[test]
fn reload_validates_payload_and_preserves_live_options() {
    let mesh = [
        [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
        [[2., 0., 0.], [3., 0., 0.], [2., 1., 0.]],
    ];
    let mut native = Vec::new();
    let mut external = Vec::new();
    let mut small = Vec::new();
    let tree = Bvh::build(&mesh);
    tree.save(&mut native, true).unwrap();
    tree.save(&mut external, false).unwrap();
    Bvh::build(&mesh[..1]).save(&mut small, true).unwrap();

    let mut slot = BvhSlot::default();
    assert!(slot.tree().is_none());
    slot.reload(&small).unwrap();
    slot.tree_mut().unwrap().set_watertight(true);
    slot.set_opacity_micro_maps(&[1], 1);
    assert!(slot.reload(&native).is_err());
    assert_eq!(slot.tree().unwrap().primitive_indices(), &[0]);
    slot.set_opacity_micro_maps(&[1, 1], 1);
    for n in [0, 3, 4, native.len() - 1] {
        assert!(slot.reload(&native[..n]).is_err());
        assert_eq!(slot.tree().unwrap().primitive_indices(), &[0]);
    }
    assert!(slot.reload(&external).is_err());
    assert!(slot.tree().is_none() && slot.has_opacity_micro_maps());
    slot.set_opacity_micro_maps(&[], 0);
    slot.reload(&native).unwrap();
    let transferred = slot.release_ownership().unwrap();
    assert!(slot.tree().is_none());
    assert!(transferred.watertight && !transferred.has_opacity_micro_maps());
    slot.reload(&native).unwrap();
    let result = slot.into_tree().unwrap();
    assert!(result.watertight && !result.has_opacity_micro_maps());
    assert_eq!(result.nodes(), tree.nodes());
}
