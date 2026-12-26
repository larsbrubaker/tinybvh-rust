// Mutable BVH::Load receivers can be empty. Keep this state separate
// from Bvh, whose traversal and maintenance methods require a root.
use super::super::{geometry::Storage, triangle::Opacity, BoundsBvh};
use super::{
    invalid, read_costs, require, BinaryImage, Bvh, Faces, Geometry, Index, Result, Triangle, Vec3,
    VertexSlice,
};
use crate::{
    reload_policy::{action, needs_payload, Action},
    BuildSettings, SahCosts,
};

impl<'b> BinaryImage<'b> {
    fn tree_len(&self) -> Result<usize> {
        use super::{number, INDICES, USED, W};
        crate::reload_policy::tree_bytes(
            number(&self.image, USED)?,
            number(&self.image, INDICES)?,
            W,
        )
        .ok_or_else(invalid)
    }

    // Member Load releases the receiver before reading the tree. A short
    // read leaves the embedded vertex count at zero. Keep just the header
    // for the cleared state without allocating for absent nodes or IDs.
    fn member(bytes: &'b [u8], supplied: Option<(usize, bool)>) -> Result<Self> {
        let mut rest = bytes;
        let file = Self::header(&mut rest)?;
        if !needs_payload(supplied, file.n, file.indexed, file.is_tlas()) {
            return Ok(file);
        }
        if supplied.is_none() && rest.len() < file.tree_len()? {
            return Ok(file);
        }
        file.payload(rest, supplied.is_some())
    }
}

#[derive(Debug)]
enum Contents<'a> {
    Loaded(Bvh<'a>),
    Inactive {
        bounds: Option<BoundsBvh>,
        cleared: Option<(Vec3, Vec3)>,
        flags: [bool; 6],
        threaded_build: bool,
        leaf_quads: bool,
        next_frag: Index,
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
        Self(Contents::Inactive {
            bounds: None,
            cleared: None,
            threaded_build: true,
            leaf_quads: false,
            next_frag: 0,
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
                Contents::Inactive { flags, .. } => flags[$offset],
            }
        }
    };
}

impl Bvh<'_> {
    /// Whether SBVH construction prices partial groups of four as full quads.
    pub fn leaf_quads(&self) -> bool {
        self.saved_settings
            .as_ref()
            .and_then(|s| s.native_quads)
            .unwrap_or(false)
    }

    fn set_leaf_quads(&mut self, enabled: bool) {
        if self.leaf_quads() == enabled {
            return;
        }
        let saved = self.saved_settings.get_or_insert_with(|| {
            // Unconfigured binary trees use the scalar, serial cache defaults.
            Box::new(
                BuildSettings {
                    simd: None,
                    threads: 1,
                    ..Default::default()
                }
                .into(),
            )
        });
        saved.native_quads = Some(enabled);
    }
}

impl<'a> BvhSlot<'a> {
    /// Set TinyBVH's binary `lQuads` flag. SBVH evaluates each leaf as
    /// groups of four primitives. Existing nodes and hit IDs are unchanged.
    /// The flag survives rebuilds and release. Loading replaces it from the file.
    pub fn set_leaf_quads(&mut self, enabled: bool) {
        match &mut self.0 {
            Contents::Loaded(tree) => tree.set_leaf_quads(enabled),
            Contents::Inactive { leaf_quads, .. } => *leaf_quads = enabled,
        }
    }

    base_flag!(is_refittable, 0);
    base_flag!(is_rebuildable, 1);
    base_flag!(may_have_holes, 2);
    base_flag!(has_ordered_nodes, 3);
    base_flag!(is_over_aabbs, 4);
    base_flag!(is_over_indices, 5);

    /// Cached root bounds retained after an incompatible index kind
    /// or missing embedded geometry clears a binary receiver.
    pub fn cleared_bounds(&self) -> Option<(Vec3, Vec3)> {
        match &self.0 {
            Contents::Inactive { cleared, .. } => *cleared,
            _ => None,
        }
    }

    /// Whether this slot still refers to vertices embedded in a cache.
    /// The records may be borrowed from the file or copied by [Self::reload_owned].
    pub fn has_embedded_geometry(&self) -> bool {
        self.tree().is_some_and(
            |tree| matches!(tree.geometry.view(), Geometry::Strided(v, _) if v.embedded),
        )
    }

    /// Presence of an attached vertex index buffer. After FreeGeometry this
    /// can be false while the original build flag [Self::is_over_indices] is true.
    pub fn is_indexed(&self) -> bool {
        self.tree().is_some_and(Bvh::is_indexed)
    }

    /// Detach only file-backed vertices and faces, preserving nodes, costs
    /// and primitive order. Repeated calls and external geometry are unchanged.
    /// Ray queries require a successful reload after detachment.
    pub fn free_geometry(&mut self) {
        if self.has_embedded_geometry() {
            let tree = self.release_ownership().unwrap();
            let Contents::Inactive { bounds, .. } = &mut self.0 else {
                unreachable!()
            };
            *bounds = Some(BoundsBvh::detach(tree));
        }
    }

    /// The surviving hierarchy after [Self::free_geometry].
    pub fn detached_bounds(&self) -> Option<&BoundsBvh> {
        match &self.0 {
            Contents::Inactive { bounds, .. } => bounds.as_ref(),
            Contents::Loaded(_) => None,
        }
    }

    pub fn tree(&self) -> Option<&Bvh<'a>> {
        match &self.0 {
            Contents::Loaded(tree) => Some(tree),
            Contents::Inactive { .. } => None,
        }
    }
    pub fn tree_mut(&mut self) -> Option<&mut Bvh<'a>> {
        match &mut self.0 {
            Contents::Loaded(tree) => Some(tree),
            Contents::Inactive { .. } => None,
        }
    }
    /// Transfer the tree without copying its buffers, leaving a reusable
    /// empty receiver as in `BVH::ReleaseOwnership`. Flags, costs, opacity
    /// maps and the watertight option survive the transfer. Releasing an
    /// inactive slot clears any detached bounds and returns `None`
    /// without changing its settings.
    ///
    /// For a non-owning reference, borrow with [Self::tree] instead.
    pub fn release_ownership(&mut self) -> Option<Bvh<'a>> {
        let tree = match &mut self.0 {
            Contents::Loaded(tree) => tree,
            Contents::Inactive { bounds, .. } => {
                *bounds = None;
                return None;
            }
        };
        let empty = Contents::Inactive {
            bounds: None,
            cleared: None,
            flags: [
                tree.is_refittable(),
                tree.is_rebuildable(),
                tree.may_have_holes(),
                tree.has_ordered_nodes(),
                tree.is_over_aabbs(),
                tree.is_over_indices(),
            ],
            threaded_build: tree.threaded_build,
            leaf_quads: tree.leaf_quads(),
            next_frag: tree.next_frag,
            costs: tree.costs(),
            opacity: tree.opacity,
            watertight: tree.watertight,
        };
        std::mem::replace(self, Self(empty)).into_tree()
    }

    pub fn into_tree(self) -> Option<Bvh<'a>> {
        match self.0 {
            Contents::Loaded(tree) => Some(tree),
            Contents::Inactive { .. } => None,
        }
    }
    pub fn costs(&self) -> SahCosts {
        match &self.0 {
            Contents::Loaded(tree) => tree.costs(),
            Contents::Inactive { costs, .. } => *costs,
        }
    }
    pub fn has_opacity_micro_maps(&self) -> bool {
        match &self.0 {
            Contents::Loaded(tree) => tree.has_opacity_micro_maps(),
            Contents::Inactive { opacity, .. } => opacity.is_some(),
        }
    }
    /// Map capacity is checked again against each newly loaded geometry.
    pub fn set_opacity_micro_maps(&mut self, data: &'a [u32], resolution: u32) {
        match &mut self.0 {
            Contents::Loaded(tree) => tree.set_opacity_micro_maps(data, resolution),
            Contents::Inactive { opacity, .. } => *opacity = Opacity::new(data, resolution, 0),
        }
    }

    /// Build over triangle soup in this receiver. A smaller build retains
    /// the previous construction pool unless the tree came from a cache or
    /// a fresh verbose conversion. Attached maps must cover the new mesh.
    pub fn rebuild(&mut self, mesh: &'a [Triangle], settings: BuildSettings) {
        self.construct(Geometry::Soup(mesh), settings, false)
    }
    /// Rebuild using caller-supplied triangle indices.
    pub fn rebuild_indexed(
        &mut self,
        vertices: &'a [Vec3],
        faces: &'a [[Index; 3]],
        settings: BuildSettings,
    ) {
        self.construct(Geometry::Indexed(vertices, faces), settings, false)
    }
    /// Rebuild from an interleaved vertex slice, with optional faces.
    pub fn rebuild_strided(
        &mut self,
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[Index; 3]]>,
        settings: BuildSettings,
    ) {
        self.construct(
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            settings,
            false,
        )
    }
    /// BuildQuick uses midpoint splits. Builder-selection flags are saved
    /// with the receiver but do not change the midpoint algorithm.
    pub fn rebuild_quick(&mut self, mesh: &'a [Triangle], settings: BuildSettings) {
        self.construct(Geometry::Soup(mesh), settings, true)
    }
    /// Midpoint rebuild over complete triples of interleaved vertices.
    pub fn rebuild_quick_strided(&mut self, vertices: VertexSlice<'a>, settings: BuildSettings) {
        self.construct(Geometry::Strided(vertices, None), settings, true)
    }
    fn construct(&mut self, geometry: Geometry<'a>, settings: BuildSettings, quick: bool) {
        self.construct_in(geometry, settings, quick, None, None)
    }

    pub(in super::super) fn construct_in(
        &mut self,
        geometry: Geometry<'a>,
        settings: BuildSettings,
        quick: bool,
        context: Option<crate::BvhContext<'static>>,
        buffers: Option<&mut super::super::protocol_binary::BinaryBuffers>,
    ) {
        let (opacity, watertight) = self.options();
        if let Some(map) = opacity {
            assert!(
                map.covers(geometry.count()),
                "opacity maps too small for rebuild"
            );
        }
        let mut pool = self
            .release_ownership()
            .map(Bvh::into_build_pool)
            .unwrap_or_default();
        if let Contents::Inactive {
            next_frag,
            threaded_build,
            leaf_quads,
            ..
        } = &self.0
        {
            pool.previous_threaded = Some(*threaded_build);
            pool.next_frag = *next_frag;
            pool.leaf_quads = *leaf_quads;
        }
        pool.context = context;
        if let Some(buffers) = buffers {
            buffers.attach(&mut pool);
        }
        let prior = pool.capacity;
        let quads = pool.leaf_quads;
        let mut next = if quick {
            let mut tree = Bvh::build_in(
                geometry,
                crate::BuildOptions {
                    method: crate::BuildMethod::Midpoint,
                    threads: settings.threads,
                    keep_splitting: false,
                },
                settings.costs,
                8,
                pool,
            );
            tree.pool = Some(crate::wide_state::rebuild_pool(
                prior,
                tree.allocated_nodes(),
                true,
            ));
            tree.leaf_limit = Index::from(settings.keep_splitting);
            tree.saved_settings = Some(Box::new(settings.into()));
            tree
        } else {
            Bvh::configured_with_pool(geometry, settings, pool)
        };
        next.set_leaf_quads(quads);
        next.opacity = opacity;
        next.watertight = watertight;
        self.0 = Contents::Loaded(next);
    }

    // C handles accept only the current ABI. Limit file reads to the
    // fixed header, binary nodes and primitive permutation. No allocation
    // is sized from an untrusted count before reading actual bytes.
    pub(crate) fn read_external_prefix(
        mut reader: impl std::io::Read,
        supplied: (usize, bool),
    ) -> Result<Vec<u8>> {
        use super::{number, OBJECT, W};
        use std::io::Read;
        let mut data = vec![0; 4 + W + OBJECT];
        let (prefix, object) = data.split_at_mut(4 + W);
        reader.read_exact(prefix)?;
        require(
            prefix.starts_with(&super::HEADER.to_ne_bytes()) && number(prefix, 4)? == supplied.0,
        )?;
        reader.read_exact(object)?;
        let mut bytes = &data[..];
        let file = BinaryImage::header(&mut bytes)?;
        require(bytes.is_empty())?;
        if !needs_payload(Some(supplied), file.n, file.indexed, file.is_tlas()) {
            return Ok(data);
        }
        let len = file.tree_len()?;
        let got = reader.take(len as u64).read_to_end(&mut data)?;
        require(got == len)?;
        Ok(data)
    }

    /// Load nodes and borrow the geometry embedded in the file.
    pub fn reload(&mut self, bytes: &'a [u8]) -> Result<()> {
        self.replace(bytes, None, |g| g.map(Storage::from).ok_or_else(invalid))
    }
    /// Copy embedded vertex and index records so the caller can release the
    /// input file immediately. The same validation applies as in [Self::reload].
    pub fn reload_owned(&mut self, bytes: &[u8]) -> Result<()> {
        self.replace(bytes, None, |g| {
            g.and_then(Storage::copy_records).ok_or_else(invalid)
        })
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
            Ok(geometry.into())
        })
    }
    fn options(&self) -> (Option<Opacity<'a>>, bool) {
        match &self.0 {
            Contents::Loaded(tree) => (tree.opacity, tree.watertight),
            Contents::Inactive {
                opacity,
                watertight,
                ..
            } => (*opacity, *watertight),
        }
    }
    fn clear_image(&mut self, file: &BinaryImage<'_>) {
        let (opacity, watertight) = self.options();
        self.0 = Contents::Inactive {
            bounds: None,
            cleared: Some((
                super::point(&file.image, super::INDICES + super::W + 16),
                super::point(&file.image, super::INDICES + 4 * super::W + 16),
            )),
            flags: std::array::from_fn(|i| file.image[i] != 0),
            threaded_build: file.image[8 + super::W] != 0,
            leaf_quads: file.image[crate::reload_policy::base_flag_offsets(super::W).1] != 0,
            next_frag: super::word(&file.image, super::NEXT + super::W),
            costs: read_costs(&file.image),
            opacity,
            watertight,
        };
    }
    fn replace<'b>(
        &mut self,
        bytes: &'b [u8],
        supplied: Option<(usize, bool)>,
        resolve: impl FnOnce(Option<Geometry<'b>>) -> Result<Storage<'a>>,
    ) -> Result<()> {
        let file = BinaryImage::member(bytes, supplied)?;
        let (opacity, watertight) = self.options();
        match action(
            supplied,
            file.n,
            file.indexed,
            file.embedded.is_some(),
            file.is_tlas(),
        ) {
            Action::Keep => return Err(invalid()),
            Action::Clear => {
                self.clear_image(&file);
                return Err(invalid());
            }
            Action::Decode => {}
        }
        let mut next = file.decode(resolve)?;
        if let Some(map) = opacity {
            require(map.covers(next.geometry.view().count()))?;
        }
        next.watertight = watertight;
        next.opacity = opacity;
        self.0 = Contents::Loaded(next);
        Ok(())
    }
}

use super::super::protocol_binary::{CacheBuffers, ProtocolBinary, ProtocolInput};
use crate::c_api::{
    allocation::{Header, Storage as Buffer},
    HandlePart,
};

impl<'a> ProtocolBinary<'a> {
    // BVH::Load frees the old tree after checking count but before checking
    // index kind. Only request buffers after confirming the payload fits.
    pub(crate) fn load_handle(
        &mut self,
        bytes: &[u8],
        input: Option<ProtocolInput<'a>>,
        header: &Buffer<Header>,
    ) -> Result<bool> {
        let geometry = match input {
            Some(ProtocolInput::Strided(v, f)) => Some(Geometry::Strided(v, f.map(Faces::Native))),
            Some(_) => unreachable!("cache geometry is a vertex slice"),
            None => None,
        };
        let supplied = geometry.map(|g| (g.count(), g.indexed()));
        let file = BinaryImage::member(bytes, supplied)?;
        let (operation, allocate) = crate::reload_policy::load_plan(
            supplied,
            file.n,
            file.indexed,
            file.embedded.is_some(),
            file.is_tlas(),
            !file.raw.is_empty(),
        );
        if matches!(operation, Action::Keep) {
            return Err(invalid());
        }
        *self = Self::default();
        if allocate {
            let ids = file.ids.len() / super::W;
            let used = file.raw.len() / (8 * super::W);
            let declared = super::number(&file.image, super::ALLOC)?;
            // Never trust spare capacity from a file beyond the spatial
            // budget. Keep the declared value for subsequent serialization.
            let cap = crate::reload_policy::imported_pool(declared, used, ids);
            let nodes = header
                .buffer(HandlePart::Nodes(cap))
                .ok_or(std::io::ErrorKind::OutOfMemory)?;
            let indices = header
                .buffer(HandlePart::Indices(ids))
                .ok_or(std::io::ErrorKind::OutOfMemory)?;
            self.cache = Some(Box::new(CacheBuffers {
                nodes: Some(nodes),
                indices,
                _fragments: None,
            }));
        }
        if matches!(operation, Action::Clear) {
            self.slot.clear_image(&file);
            return Ok(false);
        }
        let buffers = self.cache.as_mut().unwrap();
        let tree = file.decode_into(
            |embedded| {
                if let Some(g) = geometry {
                    return Ok(g.into());
                }
                Storage::copy_in(embedded.ok_or_else(invalid)?, Some(header))
                    .ok_or_else(|| std::io::ErrorKind::OutOfMemory.into())
            },
            buffers.nodes.as_mut().unwrap().vector(),
            buffers.indices.vector(),
        )?;
        self.slot = tree.into();
        Ok(true)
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

#[test]
fn detach_respects_reload_failure_phases_and_new_external_slices() {
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    let tree = Bvh::build(&mesh);
    let mut file = Vec::new();
    let mut no_geometry = Vec::new();
    tree.save(&mut file, true).unwrap();
    tree.save(&mut no_geometry, false).unwrap();
    let mut slot = BvhSlot::from(Bvh::load(&file).unwrap());
    slot.free_geometry();
    let ptr = slot.detached_bounds().unwrap().nodes().as_ptr();
    assert!(slot.reload_with_mesh(&file, &[]).is_err());
    assert_eq!(ptr, slot.detached_bounds().unwrap().nodes().as_ptr());
    assert!(slot.reload(&no_geometry).is_err());
    assert!(slot.detached_bounds().is_none());
    slot.reload(&file).unwrap();
    slot.free_geometry();
    assert!(slot.release_ownership().is_none());
    assert!(slot.detached_bounds().is_none());

    // Even a byte-for-byte copy of cached records is external when the
    // caller supplies it through the strided overload.
    let stride = super::VERTEX;
    let data = file[file.len() - 3 * stride..].to_vec();
    let records = VertexSlice::new(&data, 3, stride).unwrap();
    slot.reload_strided(&file, records, None).unwrap();
    slot.free_geometry();
    assert!(slot.tree().is_some() && !slot.has_embedded_geometry());
    slot.reload(&file).unwrap();
    slot.tree_mut().unwrap().refit_strided(records, None);
    slot.free_geometry();
    assert!(slot.tree().is_some() && !slot.has_embedded_geometry());
}

#[test]
fn external_reload_needs_exactly_the_tree_and_ids() {
    let mesh = [
        [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
        [[2., 0., 0.], [3., 0., 0.], [2., 1., 0.]],
    ];
    let mut bytes = Vec::new();
    let tree = Bvh::build(&mesh);
    tree.save(&mut bytes, true).unwrap();
    let end = bytes.len() - 6 * super::VERTEX - 8;
    // The file path must stop at the same point as BVH::Load.
    let count_end = 4 + super::W;
    let object_end = count_end + super::OBJECT;
    let mut wrong_count = &bytes[..];
    assert!(BvhSlot::read_external_prefix(&mut wrong_count, (1, true)).is_err());
    assert_eq!(wrong_count, &bytes[count_end..]);
    let mut wrong_kind = &bytes[..];
    assert_eq!(
        BvhSlot::read_external_prefix(&mut wrong_kind, (2, true)).unwrap(),
        bytes[..object_end]
    );
    assert_eq!(wrong_kind, &bytes[object_end..]);
    let mut reader = &bytes[..];
    assert_eq!(
        BvhSlot::read_external_prefix(&mut reader, (2, false)).unwrap(),
        bytes[..end]
    );
    assert_eq!(reader, &bytes[end..]);
    assert!(BvhSlot::read_external_prefix(&bytes[..end - 1], (2, false)).is_err());
    let mut slot = BvhSlot::default();
    for cut in 0..=bytes.len() {
        let input = &bytes[..cut];
        assert_eq!(
            slot.reload_with_mesh(input, &mesh).is_ok(),
            cut >= end,
            "external prefix {cut}"
        );
        assert_eq!(
            Bvh::load(input).is_ok(),
            cut == bytes.len(),
            "embedded prefix {cut}"
        );
    }
    for cut in object_end..=end {
        for owned in [false, true] {
            let mut live = BvhSlot::default();
            live.reload(&bytes).unwrap();
            let result = if owned {
                live.reload_owned(&bytes[..cut])
            } else {
                live.reload(&bytes[..cut])
            };
            assert!(result.is_err(), "short tree at {cut}");
            assert!(live.tree().is_none() && live.cleared_bounds().is_some());
            live.reload(&bytes).unwrap();
            assert_eq!(
                live.tree().unwrap().primitive_indices(),
                tree.primitive_indices()
            );
        }
    }
    let mut damaged = bytes[..end].to_vec();
    damaged[end - super::W..].fill(0xff);
    assert!(slot.reload_with_mesh(&damaged, &mesh).is_err());
    assert_eq!(
        slot.tree().unwrap().primitive_indices(),
        tree.primitive_indices()
    );
}
