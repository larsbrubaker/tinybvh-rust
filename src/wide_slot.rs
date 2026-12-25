// MBVH move, reference and rebuild semantics. References share the live
// slices through a borrow. Neither the alias nor a detached receiver can
// free a buffer owned by another tree.
use super::super::{
    cache::HEADER,
    geometry::{Faces, Geometry},
    triangle::{MapSnapshot, Opacity},
};
use super::{
    BuildSettings, Bvh, DynamicMbvh, Index, Mbvh, Triangle, Vec3, VertexSlice, WideOptions,
};
use crate::{wide_state::after_rebuild, SahCosts};

/// Observable BVHBase fields on either level of an MBVH receiver.
/// Counts fall to zero on release, while flags and costs survive.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayoutState {
    pub cache_header: u32,
    pub refittable: bool,
    pub rebuildable: bool,
    pub may_have_holes: bool,
    pub ordered_nodes: bool,
    pub over_aabbs: bool,
    pub over_indices: bool,
    pub has_opacity_micro_maps: bool,
    pub costs: SahCosts,
    pub used_nodes: Index,
    pub allocated_nodes: Index,
    pub tri_count: Index,
    pub index_count: Index,
}

impl LayoutState {
    fn empty(cache_header: u32) -> Self {
        Self {
            cache_header,
            refittable: true,
            rebuildable: true,
            may_have_holes: false,
            ordered_nodes: true,
            over_aabbs: false,
            over_indices: false,
            has_opacity_micro_maps: false,
            costs: SahCosts::default(),
            used_nodes: 0,
            allocated_nodes: 0,
            tri_count: 0,
            index_count: 0,
        }
    }

    fn released(self) -> Self {
        Self {
            used_nodes: 0,
            allocated_nodes: 0,
            tri_count: 0,
            index_count: 0,
            ..self
        }
    }
}

#[derive(Debug)]
enum Storage<'a, const M: usize> {
    Empty {
        wide: LayoutState,
        opacity: Option<MapSnapshot>,
        build_state: (Index, bool),
        binary: LayoutState,
    },
    Owned {
        wide: Mbvh<M>,
        binary: Bvh<'a>,
    },
    External {
        wide: Mbvh<M>,
        binary: &'a Bvh<'a>,
    },
    Alias {
        wide: &'a Mbvh<M>,
        binary: &'a Bvh<'a>,
    },
}

/// A reusable receiver for MBVH moves, shared references and rebuilds.
/// Empty receivers expose both layers' state but no traversable tree.
/// For in-place geometry updates on an owned hierarchy use [DynamicMbvh].
#[derive(Debug)]
pub struct MbvhSlot<'a, const M: usize> {
    storage: Storage<'a, M>,
    options: WideOptions<'a>,
    owns_binary: bool,
    binary_map: Option<Opacity<'a>>,
}

impl<const M: usize> Default for MbvhSlot<'_, M> {
    fn default() -> Self {
        assert!(M == 4 || M == 8);
        Self {
            storage: Storage::Empty {
                opacity: None,
                build_state: (0, true),
                wide: LayoutState::empty(HEADER + (3 << 24)),
                binary: LayoutState::empty(HEADER),
            },
            options: WideOptions::default(),
            owns_binary: true,
            binary_map: None,
        }
    }
}

impl<'a, const M: usize> From<DynamicMbvh<'a, M>> for MbvhSlot<'a, M> {
    fn from(tree: DynamicMbvh<'a, M>) -> Self {
        let DynamicMbvh {
            binary,
            wide,
            options,
            ..
        } = tree;
        Self {
            options,
            owns_binary: true,
            binary_map: binary.opacity,
            storage: Storage::Owned { binary, wide },
        }
    }
}

// The source counts belong to both layers. Flags and costs can differ.
macro_rules! state {
    ($tree:expr, $binary:expr) => {{
        let tree = $tree;
        let source = $binary;
        LayoutState {
            cache_header: tree.cache_header(),
            refittable: tree.is_refittable(),
            rebuildable: tree.is_rebuildable(),
            may_have_holes: tree.may_have_holes(),
            ordered_nodes: tree.has_ordered_nodes(),
            over_aabbs: tree.is_over_aabbs(),
            over_indices: tree.is_over_indices(),
            has_opacity_micro_maps: tree.has_opacity_micro_maps(),
            costs: tree.costs(),
            used_nodes: Index::try_from(tree.nodes().len()).unwrap(),
            allocated_nodes: Index::try_from(tree.allocated_nodes()).unwrap(),
            tri_count: source.tri_count,
            index_count: Index::try_from(source.primitive_indices().len()).unwrap(),
        }
    }};
}

impl<'a, const M: usize> MbvhSlot<'a, M> {
    /// Own the wide nodes and borrow an ordered binary source. Compact an
    /// unordered input before borrowing it and assigning probabilities.
    pub fn from_bvh(binary: &'a Bvh<'a>, options: WideOptions<'a>) -> Self {
        Self::from_bvh_with_pool(binary, options, true, true)
    }

    /// Convert a borrowed, ordered source using the destination's explicit
    /// pool policy. A subsequent Build retains only the wide allocation.
    pub fn from_bvh_with_pool(
        binary: &'a Bvh<'a>,
        options: WideOptions<'a>,
        compact: bool,
        minimize_mem_use: bool,
    ) -> Self {
        assert!(
            binary.has_ordered_nodes(),
            "compact before borrowing an unordered tree"
        );
        let wide = Mbvh::from_bvh_with_pool(binary, options, compact, minimize_mem_use);
        Self {
            storage: Storage::External { binary, wide },
            options,
            owns_binary: false,
            binary_map: binary.opacity,
        }
    }

    /// Convert an external source, compacting it in place if necessary.
    /// Probability weights must already correspond to an ordered tree.
    pub fn convert_from(binary: &'a mut Bvh<'_>, options: WideOptions<'a>) -> Self {
        if !binary.has_ordered_nodes() {
            assert!(
                options.probabilities.is_none(),
                "unordered tree with node probabilities"
            );
            binary.compact_with_threads(options.threads);
        }
        Self::from_bvh(binary, options)
    }

    /// Read-only MBVH::ReferenceFrom. Both node arrays and the permutation
    /// remain shared with the owner until the last use of the borrow.
    pub fn reference_from(source: &'a Self) -> Self {
        let storage = match source.layers() {
            Some((wide, binary)) => Storage::Alias { wide, binary },
            None => Storage::Empty {
                wide: source.wide_state(),
                opacity: source.opacity().cloned(),
                build_state: source.build_state(),
                binary: source.binary_state(),
            },
        };
        Self {
            storage,
            options: source.options,
            owns_binary: source.owns_binary,
            binary_map: source.binary_map,
        }
    }

    fn layers(&self) -> Option<(&Mbvh<M>, &Bvh<'a>)> {
        match &self.storage {
            Storage::Empty { .. } => None,
            Storage::Owned { wide, binary } => Some((wide, binary)),
            Storage::External { wide, binary } => Some((wide, binary)),
            Storage::Alias { wide, binary } => Some((wide, binary)),
        }
    }

    pub fn wide(&self) -> Option<&Mbvh<M>> {
        self.layers().map(|p| p.0)
    }
    pub fn binary(&self) -> Option<&Bvh<'a>> {
        self.layers().map(|p| p.1)
    }

    /// The upstream ownBVH flag is copied by ReferenceFrom, even though
    /// Rust retains only a shared borrow of the original buffers.
    pub fn owns_binary(&self) -> bool {
        self.owns_binary
    }
    pub fn options(&self) -> WideOptions<'a> {
        self.options
    }

    fn build_state(&self) -> (Index, bool) {
        match &self.storage {
            Storage::Empty { build_state, .. } => *build_state,
            _ => {
                let tree = self.binary().unwrap();
                (tree.next_frag, tree.threaded_build)
            }
        }
    }

    fn opacity(&self) -> Option<&MapSnapshot> {
        match &self.storage {
            Storage::Empty { opacity, .. } => opacity.as_ref(),
            _ => self.wide().unwrap().opacity.as_ref(),
        }
    }

    pub fn wide_state(&self) -> LayoutState {
        match &self.storage {
            Storage::Empty { wide, .. } => *wide,
            _ => {
                let (wide, binary) = self.layers().unwrap();
                state!(wide, binary)
            }
        }
    }

    pub fn binary_state(&self) -> LayoutState {
        match &self.storage {
            Storage::Empty { binary, .. } => *binary,
            _ => {
                let binary = self.binary().unwrap();
                state!(binary, binary)
            }
        }
    }

    /// Transfer both levels together. A second release returns None.
    /// Assign the returned slot to an existing receiver for move assignment.
    pub fn release_ownership(&mut self) -> Option<Self> {
        self.layers()?;
        let empty = Storage::Empty {
            wide: self.wide_state().released(),
            opacity: self.opacity().cloned(),
            build_state: self.build_state(),
            binary: self.binary_state().released(),
        };
        let storage = std::mem::replace(&mut self.storage, empty);
        Some(Self {
            storage,
            options: self.options,
            owns_binary: self.owns_binary,
            binary_map: self.binary_map,
        })
    }

    /// Reset both layers to default settings. Borrowed storage is untouched.
    pub fn drop_reference(&mut self) {
        *self = Self::default();
    }

    /// Rebuild from triangle soup, detaching any borrowed source. The new
    /// settings apply to both levels. Leaf limits, quad pricing and any
    /// per-node weights remain those of the wide receiver.
    pub fn rebuild(&mut self, mesh: &'a [Triangle], settings: BuildSettings) {
        self.replace(Geometry::Soup(mesh), settings);
    }
    pub fn rebuild_indexed(
        &mut self,
        vertices: &'a [Vec3],
        faces: &'a [[Index; 3]],
        settings: BuildSettings,
    ) {
        self.replace(Geometry::Indexed(vertices, faces), settings);
    }
    pub fn rebuild_strided(
        &mut self,
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[Index; 3]]>,
        settings: BuildSettings,
    ) {
        self.replace(
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            settings,
        );
    }

    fn replace(&mut self, geometry: Geometry<'a>, settings: BuildSettings) {
        let (wide_map, retain) = after_rebuild(
            self.owns_binary,
            self.opacity().map_or(0, |map| map.view().resolution()),
            self.binary_map.map_or(0, Opacity::resolution),
        );
        let retain = retain != 0;
        if retain {
            let map = self.binary_map.unwrap();
            assert!(
                map.covers(geometry.count()),
                "insufficient opacity maps for rebuild"
            );
        }
        // Move only owned buffers into the new build. A borrowed tree
        // stays with its caller. Load has no reusable construction pool.
        let (mut pool, mut old) = match self.release_ownership().map(|slot| slot.storage) {
            Some(Storage::Owned { binary, wide }) => (binary.into_build_pool(), Some(wide)),
            Some(Storage::External { wide, .. }) => (Default::default(), Some(wide)),
            _ => (Default::default(), None),
        };
        if self.owns_binary {
            let (next_frag, threaded) = self.build_state();
            pool.next_frag = next_frag;
            pool.previous_threaded = Some(threaded);
        }
        let mut binary = Bvh::configured_with_pool(geometry, settings, pool);
        if retain {
            binary.opacity = self.binary_map;
        }
        if !binary.has_ordered_nodes() {
            assert!(
                self.options.probabilities.is_none(),
                "unordered tree with node probabilities"
            );
            binary.compact_with_threads(settings.threads);
        }
        let options = WideOptions {
            costs: settings.costs,
            threads: settings.threads,
            ..self.options
        };
        let mut wide = Mbvh::convert_into(
            &binary,
            options,
            true,
            settings.minimize_mem_use,
            old.as_mut(),
        );
        if let Some(map) = self.opacity() {
            wide.opacity = Some(map.clone());
        }
        debug_assert_eq!(
            wide_map,
            wide.opacity
                .as_ref()
                .map_or(0, |map| map.view().resolution())
        );
        *self = Self {
            storage: Storage::Owned { binary, wide },
            options,
            owns_binary: true,
            binary_map: if retain { self.binary_map } else { None },
        };
    }
}
