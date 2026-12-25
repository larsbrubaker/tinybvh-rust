// The GPU cache formats store 16-byte blocks after a native host image.
// Only the compressed wide format has a separate triangle stream.
use super::{
    cache::{invalid, put32, require, PackedInfo, HEADER},
    geometry::{Faces, Geometry},
    Amd4Bvh, Amd8Bvh, Bvh, CwBvh, Gpu4Bvh, Mbvh, Node, Triangle, Vec3, VertexSlice, WideOptions,
};
use crate::{
    c_api::HandlePart,
    packed_load::{Allocator, Data},
    BuildSettings, SahCosts,
};
use std::io::{Result, Write};

type Block = [u32; 4];
#[path = "gpu4_supplied.rs"]
mod supplied;
#[path = "gpu8_supplied.rs"]
pub(super) mod supplied8;

// Apply the reference growth policy before assigning any child offsets.
// Vec's default geometric growth would change the saved capacity field.
pub(super) fn reserve_children(blocks: &mut Vec<Block>, extra: usize, limit: usize) {
    let capacity = crate::wide_state::gpu_growth(blocks.capacity(), blocks.len(), extra, limit)
        .expect("GPU block address overflow");
    if capacity > blocks.capacity() {
        blocks.reserve_exact(capacity - blocks.len());
    }
}

const FOUR: u32 = 6;
const CW: u32 = 7;
const AMD: u32 = 10;
const GFX12: u32 = 11;

#[derive(Debug)]
pub(super) struct Metadata {
    pub(super) info: PackedInfo,
    pub(super) root: Node,
    opacity_resolution: u32,
    pub(super) owns_wide: bool,
}
impl Metadata {
    pub(super) fn inherit_maps(&mut self, previous: &Self) {
        self.opacity_resolution =
            crate::wide_state::map_resolution(previous.opacity_resolution, self.opacity_resolution);
    }
    fn id_bitmap(&self, capacity: usize) -> Vec<bool> {
        let slots = crate::reload_policy::packed_id_slots(self.info.declared, capacity);
        vec![false; slots]
    }

    fn check_ids(&mut self, ids: &[bool]) -> Result<()> {
        self.info.triangles = crate::reload_policy::packed_source_count(
            ids,
            self.info.declared,
            self.info.references,
        )
        .ok_or_else(invalid)?;
        Ok(())
    }

    pub fn new<const M: usize>(tree: &Bvh<'_>, wide: &Mbvh<M>) -> Self {
        // CopyBasePropertiesFrom uses the collapsed tree. A borrowed binary
        // source can still be unordered even when its wide copy is ordered.
        let mut info = PackedInfo::from_tree(tree, Default::default());
        info.ordered = wide.has_ordered_nodes();
        info.indexed = wide.is_over_indices();
        info.spatial = !wide.is_refittable();
        Self {
            info,
            root: tree.nodes()[0],
            opacity_resolution: wide
                .opacity
                .as_ref()
                .map_or(0, |map| map.view().resolution()),
            owns_wide: true,
        }
    }
    fn write(
        &self,
        mut out: impl Write,
        layout: u32,
        allocated: usize,
        blocks: &[Block],
        triangles: &[Block],
    ) -> Result<()> {
        let mut obj = vec![0; if layout == CW { 848 } else { 832 }];
        self.info
            .write_base(&mut obj, layout, self.root, self.opacity_resolution)?;
        let offset = if layout == CW { 208 } else { 200 };
        let count = u32::try_from(blocks.len()).map_err(|_| invalid())?;
        put32(
            &mut obj,
            offset,
            u32::try_from(allocated).map_err(|_| invalid())?,
        );
        put32(&mut obj, offset + 4, count);
        obj[offset + 624] = u8::from(self.owns_wide);
        if layout == CW {
            let count = u32::try_from(triangles.len()).map_err(|_| invalid())?;
            put32(&mut obj, 836, count);
            put32(&mut obj, 840, count);
        }
        out.write_all(&(HEADER + ((layout - 1) << 24)).to_ne_bytes())?;
        out.write_all(&(self.info.declared as u32).to_ne_bytes())?;
        out.write_all(&obj)?;
        for b in blocks.iter().chain(triangles) {
            for word in b {
                out.write_all(&word.to_ne_bytes())?;
            }
        }
        out.flush()
    }
    fn read(
        mut bytes: &[u8],
        layout: u32,
        owner: Allocator<'_>,
    ) -> Result<(Self, Data<Block>, Data<Block>)> {
        let (info, root, obj) =
            PackedInfo::read_base(&mut bytes, layout, if layout == CW { 848 } else { 832 })?;
        let count = |offset: usize| {
            u32::from_ne_bytes(obj[offset..offset + 4].try_into().unwrap()) as usize
        };
        let n = count(if layout == CW { 212 } else { 204 });
        let t = if layout == CW { count(836) } else { 0 };
        let (raw, triangle_bytes) =
            crate::reload_policy::gpu_sections(bytes, n, t).ok_or_else(invalid)?;
        let read = |data: &[u8], part| {
            Data::read(
                data.as_chunks::<16>().0.iter().map(|b| {
                    std::array::from_fn(|i| {
                        u32::from_ne_bytes(b[4 * i..4 * i + 4].try_into().unwrap())
                    })
                }),
                owner,
                part,
            )
        };
        let blocks = read(raw, HandlePart::GpuBlocks)?;
        let tris = if layout == CW {
            read(triangle_bytes, HandlePart::GpuTriangleBlocks)?
        } else {
            Vec::new().into()
        };
        Ok((
            Self {
                info,
                root,
                opacity_resolution: 0,
                owns_wide: obj[if layout == CW { 832 } else { 824 }] != 0,
            },
            blocks,
            tris,
        ))
    }
}

fn claim(seen: &mut [bool], start: usize, len: usize) -> Result<()> {
    require(crate::partition::cache_span(start, len, seen.len()))?;
    let range = &mut seen[start..start + len];
    require(!range.iter().any(|&v| v))?;
    range.fill(true);
    Ok(())
}

impl Gpu4Bvh {
    /// Save a BVH4_GPU cache with uncompressed triangle blocks.
    pub fn save(&self, out: impl Write) -> Result<()> {
        self.cache
            .write(out, FOUR, self.allocated_blocks(), &self.blocks, &[])
    }
    pub fn load(bytes: &[u8]) -> Result<Self> {
        Self::load_in(bytes, None, None).map_err(crate::packed_load::Error::into_io)
    }
    fn load_native(bytes: &[u8], owner: Allocator<'_>) -> Result<Self> {
        let (mut cache, blocks, _) = Metadata::read(bytes, FOUR, owner)?;
        let mut used = vec![false; blocks.len()];
        let mut ids = cache.id_bitmap(blocks.len() / 3);
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            claim(&mut used, i, 4)?;
            for child in blocks[i + 3] {
                if child == 0 {
                    continue;
                }
                if child >> 31 == 0 {
                    stack.push(child as usize);
                    continue;
                }
                let start = i + (child & 65535) as usize;
                let len = ((child >> 16) & 32767) as usize * 3;
                require(len > 0)?;
                claim(&mut used, start, len)?;
                for j in (start..start + len).step_by(3) {
                    *ids.get_mut(blocks[j][3] as usize).ok_or_else(invalid)? = true;
                }
            }
        }
        require(used.into_iter().all(|x| x))?;
        cache.check_ids(&ids)?;
        Ok(Self { cache, blocks })
    }
}

impl Amd4Bvh {
    /// Save a BVH4_AMD_HW cache. Addresses remain relative to the buffer.
    pub fn save(&self, out: impl Write) -> Result<()> {
        self.cache
            .write(out, AMD, self.allocated_blocks(), &self.blocks, &[])
    }
    pub fn load(bytes: &[u8]) -> Result<Self> {
        Self::load_in(bytes, None, None).map_err(crate::packed_load::Error::into_io)
    }
    fn load_native(bytes: &[u8], owner: Allocator<'_>) -> Result<Self> {
        let (mut cache, blocks, _) = Metadata::read(bytes, AMD, owner)?;
        let mut used = vec![false; blocks.len()];
        let mut ids = cache.id_bitmap(blocks.len() / 4);
        let mut aligned = true;
        let mut stack = vec![(5u32, u32::MAX)];
        while let Some((addr, parent)) = stack.pop() {
            let i = ((addr & !7) >> 1) as usize;
            require(i < 1 << 28)?;
            match addr & 7 {
                5 => {
                    aligned &= i.is_multiple_of(8);
                    claim(&mut used, i, 8)?;
                    require(blocks[i + 7][3] == parent)?;
                    for child in blocks[i] {
                        if child != u32::MAX {
                            stack.push((child, addr));
                        }
                    }
                }
                0 => {
                    claim(&mut used, i, 4)?;
                    let [id, _, back, flags] = blocks[i + 3];
                    require(back == parent && flags == 9)?;
                    *ids.get_mut(id as usize).ok_or_else(invalid)? = true;
                }
                _ => return Err(invalid()),
            }
        }
        // The pinned conference cache uses contiguous 64-byte records.
        // Current files can pad by one line before each 128-byte node.
        for (i, &claimed) in used.iter().enumerate() {
            if !claimed {
                let next = (i + 1).next_multiple_of(8);
                require(aligned && i % 8 >= 4 && used.get(next) == Some(&true))?;
            }
        }
        cache.check_ids(&ids)?;
        Ok(Self {
            cache,
            blocks,
            aligned,
        })
    }
}

impl CwBvh {
    /// Save a BVH8_CWBVH cache, including the separate triangle stream.
    pub fn save(&self, out: impl Write) -> Result<()> {
        self.cache.write(
            out,
            CW,
            self.allocated_blocks(),
            &self.nodes,
            &self.triangles,
        )
    }
    pub fn load(bytes: &[u8]) -> Result<Self> {
        Self::load_in(bytes, None, None).map_err(crate::packed_load::Error::into_io)
    }
    fn load_native(bytes: &[u8], owner: Allocator<'_>) -> Result<Self> {
        let (mut cache, nodes, triangles) = Metadata::read(bytes, CW, owner)?;
        require(nodes.len() % 5 == 0)?;
        let mut used = vec![false; nodes.len() / 5];
        let mut stack = vec![0usize];
        let mut spans = Vec::new();
        let mut total = 0usize;
        while let Some(i) = stack.pop() {
            claim(&mut used, i, 1)?;
            let base = i * 5;
            let mask = nodes[base][3] >> 24;
            let [inner, first, a, b] = nodes[base + 1];
            let mut count = 0usize;
            let mut children = 0usize;
            for (s, meta) in a
                .to_le_bytes()
                .into_iter()
                .chain(b.to_le_bytes())
                .enumerate()
            {
                if mask & (1 << s) != 0 {
                    require(meta == 56 + s as u8)?;
                    stack.push((inner as usize).checked_add(children).ok_or_else(invalid)?);
                    children += 1;
                } else if meta != 0 {
                    require(matches!(meta >> 5, 1 | 3 | 7) && (meta & 31) as usize == count)?;
                    count += (meta >> 5).count_ones() as usize;
                }
            }
            require(children + count > 0)?;
            if count > 0 {
                spans.push((first as usize, count));
                total += count;
            }
        }
        require(used.into_iter().all(|x| x) && total != 0)?;
        // TinyBVH uses the same header for both compile-time formats.
        let stride = triangles.len() / total;
        require(matches!(stride, 3 | 4) && triangles.len() % total == 0)?;
        let mut covered = vec![false; triangles.len()];
        for (start, count) in spans {
            require(start % stride == 0)?;
            claim(&mut covered, start, count * stride)?;
        }
        let mut ids = cache.id_bitmap(total);
        for tri in triangles.chunks_exact(stride) {
            *ids.get_mut(tri[stride - 1][3] as usize)
                .ok_or_else(invalid)? = true;
        }
        cache.check_ids(&ids)?;
        Ok(Self {
            cache,
            nodes,
            triangles,
            stride,
            kernel: Default::default(),
        })
    }
}

impl Amd8Bvh {
    /// Write a TinyBVH CWBVH8_AMD_HW cache with relative GFX12 addresses.
    pub fn save(&self, out: impl Write) -> Result<()> {
        self.cache
            .write(out, GFX12, self.allocated_blocks(), &self.blocks, &[])
    }
    /// Check the graph, record boundaries and triangle references before
    /// exposing the buffer. Use trusted caches for GPU submissions.
    pub fn load(bytes: &[u8]) -> Result<Self> {
        Self::load_in(bytes, None, None).map_err(crate::packed_load::Error::into_io)
    }
    fn load_native(bytes: &[u8], owner: Allocator<'_>) -> Result<Self> {
        let (mut cache, blocks, _) = Metadata::read(bytes, GFX12, owner)?;
        require(blocks.len().is_multiple_of(8) && blocks.len() <= 1 << 28)?;
        let mut used = vec![false; blocks.len() / 8];
        let mut ids = cache.id_bitmap(used.len() * 16);
        let mut stack = vec![(0usize, u32::MAX)];
        while let Some((i, parent)) = stack.pop() {
            claim(&mut used, i, 1)?;
            let words = blocks[8 * i..8 * i + 8].as_flattened();
            let mut inner = (words[0] / 16) as usize;
            let mut leaf = (words[1] / 16) as usize;
            require((words[0] | words[1]) & 15 == 0 && words[2] == parent && words[7] == 127)?;
            let children = 1 + (words[6] >> 28) as usize;
            require(children <= 8)?;
            let mut pair = 0;
            let mut started = false;
            for c in words[8..8 + 3 * children].as_chunks::<3>().0 {
                let tag = c[2] >> 24;
                if tag == 0x15 {
                    require(!started && inner > 0)?;
                    stack.push((inner, crate::partition::amd_address((i * 8) as u32, true)));
                    inner += 1;
                } else {
                    started = true;
                    require(tag & !16 == ((pair & 3) | ((pair & 4) << 1)))?;
                    pair += 1;
                    if tag & 16 != 0 {
                        claim(&mut used, leaf, 1)?;
                        check_record(
                            blocks[8 * leaf..8 * leaf + 8].as_flattened(),
                            pair,
                            &mut ids,
                        )?;
                        leaf += 1;
                        pair = 0;
                    }
                }
            }
            require(pair == 0)?;
        }
        require(used.into_iter().all(|v| v))?;
        cache.check_ids(&ids)?;
        Ok(Self { cache, blocks })
    }
}

// Check compressed vertex widths, the midpoint and both ends of the ID
// stream. Primitive IDs share their high bits with the first triangle.
fn check_record(words: &[u32], pairs: u32, ids: &mut [bool]) -> Result<()> {
    let read = |pos: u32, n: u32| {
        let index = (pos / 32) as usize;
        let v = words[index] as u64 | ((words.get(index + 1).copied().unwrap_or(0) as u64) << 32);
        ((v >> (pos % 32)) as u32) & ((1u32 << n) - 1)
    };
    require(read(20, 8) == 0 && read(28, 4) + 1 == pairs)?;
    let zeros = read(15, 5);
    let mut width = 0;
    for d in 0..3 {
        let w = read(5 * d, 5) + 1;
        require(w + zeros <= 32)?;
        width += w;
    }
    let mid = read(42, 10);
    let start = 52 + 3 * (32 - zeros) - width;
    require(mid > start && (mid - start).is_multiple_of(width))?;
    let count = (mid - start) / width;
    require(count <= 15)?;
    let base = read(32, 5);
    let diff = read(37, 5);
    require(mid + base + diff * (2 * pairs - 1) <= crate::partition::pair_offset(pairs - 1))?;
    let first = read(mid, base);
    let high = first & !((1 << diff) - 1);
    // The pinned conference cache writes one uncompressed pair per
    // record, with both opacity bits clear and three vertices per triangle.
    let legacy = pairs == 1
        && width == 96
        && base == 31
        && diff == 31
        && matches!(count, 3 | 6)
        && read(1011, 1) == 0;
    for i in 0..pairs {
        let desc = crate::partition::pair_offset(i);
        require(read(desc, 1) == 1 && (legacy || read(desc + 16, 1) == 1))?;
        let second = if legacy {
            u32::from(count == 6)
        } else {
            read(desc + 2, 1)
        };
        for t in 0..=second {
            let at = desc + if t == 0 { 17 } else { 3 };
            for d in 0..3 {
                require(read(at + 4 * d, 4) < count)?
            }
            let slot = i * 2 + t;
            let prim = if slot == 0 {
                first
            } else {
                high | read(mid + base + (slot - 1) * diff, diff)
            };
            *ids.get_mut(prim as usize).ok_or_else(invalid)? = true;
        }
    }
    Ok(())
}

// The four packed layouts share PassSettingsTo and keep the caller's
// original settings in their cache header. Leaf restrictions apply only
// to the intermediate BVH2 and MBVH.
macro_rules! packed_build {
    ($layout:ident, $id:ident, $buffer:ident, $width:literal, $split:literal, $merge:literal, $pack:expr $(, $runtime:ident)?) => {
        impl $layout {
            /// Reserved 16-byte node blocks, including unused space. For CWBVH
            /// the separate triangle stream is excluded. Reload trims the pool.
            pub fn allocated_blocks(&self) -> usize {
                self.$buffer.capacity()
            }
            /// First word of this layout's native cache.
            pub fn cache_header(&self) -> u32 {
                HEADER + (($id - 1) << 24)
            }
            /// Replace the upload buffers from a native cache with a matching
            /// layout and triangle count. Keep the caller's opacity resolution.
            /// Failed reads leave the current buffers intact.
            pub fn reload(&mut self, bytes: &[u8], expected_triangles: u32) -> Result<()> {
                require(bytes.get(..4) == Some(self.cache_header().to_ne_bytes().as_slice())
                    && bytes.get(4..8) == Some(expected_triangles.to_ne_bytes().as_slice()))?;
                let mut next = Self::load(bytes)?;
                next.cache.opacity_resolution = self.cache.opacity_resolution;
                $(next.$runtime = self.$runtime;)?
                *self = next;
                Ok(())
            }
            /// Reports the source flag. Packed blocks alone cannot be refitted.
            pub fn is_refittable(&self) -> bool {
                !self.cache.info.spatial
            }
            pub fn is_rebuildable(&self) -> bool {
                self.cache.info.rebuildable
            }
            /// MBVH collapse emits consecutive nodes.
            pub fn may_have_holes(&self) -> bool {
                false
            }
            pub fn has_ordered_nodes(&self) -> bool {
                self.cache.info.ordered
            }
            /// These four upload layouts require triangles.
            pub fn is_over_aabbs(&self) -> bool {
                false
            }
            pub fn is_over_indices(&self) -> bool {
                self.cache.info.indexed
            }
            /// Records whether maps were attached at conversion. The blocks
            /// do not include caller-owned maps, so a fresh load clears it.
            pub fn has_opacity_micro_maps(&self) -> bool {
                self.cache.opacity_resolution != 0
            }
            /// GPU blocks do not embed map words. As in TinyBVH, only the
            /// resolution is saved in the native header and kept on reload.
            pub fn set_opacity_micro_maps(&mut self, _data: &[u32], resolution: u32) {
                self.cache.opacity_resolution = resolution;
            }
            pub(super) fn prepare_wide(tree: &mut Bvh<'_>, threads: usize) -> u32 {
                if !tree.has_ordered_nodes() {
                    tree.compact_with_threads(threads);
                }
                if $split != 0 {
                    tree.split_leaves($split);
                }
                $merge
            }
            pub(crate) fn protocol_info(&self) -> (u64, u64, Vec3, Vec3) {
                (self.cache.info.declared as u64, self.cache.info.references as u64,
                 self.cache.root.min, self.cache.root.max)
            }
            pub(crate) fn set_protocol_costs(&mut self, costs: SahCosts) {
                self.cache.info.costs = costs;
            }
            pub fn costs(&self) -> SahCosts {
                self.cache.info.costs
            }
            pub fn build_configured(mesh: &[Triangle], settings: BuildSettings) -> Self {
                Self::configured(Geometry::Soup(mesh), settings)
            }
            pub fn build_indexed_configured(
                vertices: &[Vec3],
                faces: &[[u32; 3]],
                settings: BuildSettings,
            ) -> Self {
                Self::configured(Geometry::Indexed(vertices, faces), settings)
            }
            pub fn build_strided_configured(
                vertices: VertexSlice<'_>,
                faces: Option<&[[u32; 3]]>,
                settings: BuildSettings,
            ) -> Self {
                Self::configured(
                    Geometry::Strided(vertices, faces.map(Faces::Native)),
                    settings,
                )
            }
            fn pack_default(tree: &Bvh<'_>, wide: &Mbvh<$width>, threads: usize) -> Result<Self> {
                ($pack)(tree, wide, threads)
            }
            /// Use the caller's loop for BVH2 conversion when enabled in the file.
            /// Native packed caches bypass the scheduler.
            pub fn load_with_context(bytes: &[u8], ctx: &crate::BvhContext<'_>) -> Result<Self> {
                Self::load_in(bytes, Some(ctx), None).map_err(crate::packed_load::Error::into_io)
            }
            pub(crate) fn load_in(
                bytes: &[u8],
                ctx: Option<&crate::BvhContext<'_>>,
                owner: Allocator<'_>,
            ) -> crate::packed_load::Result<Self> {
                Self::convert_cache(bytes, ctx, owner, Self::pack_default)
            }
            fn convert_cache(
                bytes: &[u8],
                ctx: Option<&crate::BvhContext<'_>>,
                owner: Allocator<'_>,
                pack: impl FnOnce(&Bvh<'_>, &Mbvh<$width>, usize) -> Result<Self>,
            ) -> crate::packed_load::Result<Self> {
                if !bytes.starts_with(&HEADER.to_ne_bytes()) {
                    return Ok(Self::load_native(bytes, owner)?);
                }
                let mut tree = Bvh::load(bytes)?;
                let threads = tree.conversion_threads();
                let mut result = Self::collapse(&mut tree, threads, SahCosts::default(), pack, ctx)?;
                result.cache.info.saved_settings = tree.conversion_settings();
                Ok(result)
            }
            fn configured(g: Geometry<'_>, settings: BuildSettings) -> Self {
                Self::configured_with(g, settings, Self::pack_default)
            }
            pub(super) fn configured_source<'a>(
                g: Geometry<'a>,
                settings: BuildSettings,
            ) -> Bvh<'a> {
                Bvh::configured(
                    g,
                    BuildSettings {
                        keep_splitting: $split == 1 || settings.keep_splitting,
                        hq_leaf_prims: 0,
                        hq_bins: 8,
                        hq_odd_even: false,
                        ..settings
                    },
                )
            }
            fn configured_with(
                g: Geometry<'_>,
                settings: BuildSettings,
                pack: impl FnOnce(&Bvh<'_>, &Mbvh<$width>, usize) -> Result<Self>,
            ) -> Self {
                let mut tree = Self::configured_source(g, settings);
                let mut packed = Self::collapse(&mut tree, settings.threads, settings.costs, pack, None)
                    .expect("tree exceeds packed layout limits");
                packed.cache.info.saved_settings = Some(Box::new(settings.into()));
                packed
            }
            fn collapse(
                tree: &mut Bvh<'_>,
                threads: usize,
                costs: SahCosts,
                pack: impl FnOnce(&Bvh<'_>, &Mbvh<$width>, usize) -> Result<Self>,
                ctx: Option<&crate::BvhContext<'_>>,
            ) -> crate::packed_load::Result<Self> {
                tree.ensure_ordered(threads, ctx);
                let leaf_limit = Self::prepare_wide(tree, threads);
                let wide = Mbvh::<$width>::convert_using(
                    tree,
                    WideOptions {
                        costs,
                        threads,
                        leaf_limit,
                        ..Default::default()
                    }, true, true, None, ctx
                )?;
                let mut packed = pack(tree, &wide, threads)?;
                packed.cache.info.costs = costs;
                Ok(packed)
            }
        }
    };
}
packed_build!(Gpu4Bvh, FOUR, blocks, 4, 0, 0, |tree, wide, _| {
    Gpu4Bvh::try_from_wide(tree, wide, true, Vec::new())
});
packed_build!(Amd4Bvh, AMD, blocks, 4, 1, 0, |tree, wide, _| Ok(
    Amd4Bvh::pack_wide(tree, wide)
));
packed_build!(Amd8Bvh, GFX12, blocks, 8, 2, 2, |tree, wide, _| Ok(
    Amd8Bvh::pack_wide(tree, wide)
));
packed_build!(
    CwBvh,
    CW,
    nodes,
    8,
    3,
    3,
    |tree, wide, threads| Ok(CwBvh::pack(tree, wide, false, false, threads)),
    kernel
);

/// C++ compile-time choices for the compressed wide GPU layout.
/// These control the packed bytes independently of the builder and host CPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CwFormat {
    /// Store four transform blocks per triangle instead of three edge blocks.
    pub precomputed: bool,
    /// Reproduce the AVX2 slot-selection rules on any architecture.
    pub avx2_order: bool,
}
impl CwFormat {
    /// Convert an external MBVH8 with up to three primitives per leaf.
    /// The binary tree must supply the corresponding primitive permutation.
    pub fn from_wide(self, tree: &Bvh<'_>, wide: &Mbvh<8>, threads: usize) -> CwBvh {
        self.from_wide_with_pool(tree, wide, threads, true)
    }

    /// As in BVH8_CWBVH::ConvertFrom, compact trims unused node blocks.
    pub fn from_wide_with_pool(
        self,
        tree: &Bvh<'_>,
        wide: &Mbvh<8>,
        threads: usize,
        compact: bool,
    ) -> CwBvh {
        let mut packed = CwBvh::pack_with_pool(
            tree,
            wide,
            self.precomputed,
            self.avx2_order,
            threads,
            compact,
        );
        packed.cache.owns_wide = false;
        packed
    }

    /// Apply the selected order and encoding when converting a BVH2 cache.
    /// Native compressed caches already encode those choices.
    pub fn load(self, bytes: &[u8]) -> Result<CwBvh> {
        self.load_in(bytes, None, None)
            .map_err(crate::packed_load::Error::into_io)
    }
    /// Apply this encoding and the caller's scheduler to BVH2 conversion.
    pub fn load_with_context(self, bytes: &[u8], ctx: &crate::BvhContext<'_>) -> Result<CwBvh> {
        self.load_in(bytes, Some(ctx), None)
            .map_err(crate::packed_load::Error::into_io)
    }
    pub(crate) fn load_in(
        self,
        bytes: &[u8],
        ctx: Option<&crate::BvhContext<'_>>,
        owner: Allocator<'_>,
    ) -> crate::packed_load::Result<CwBvh> {
        CwBvh::convert_cache(bytes, ctx, owner, |tree, wide, threads| {
            Ok(CwBvh::pack(
                tree,
                wide,
                self.precomputed,
                self.avx2_order,
                threads,
            ))
        })
    }

    pub fn build(self, mesh: &[Triangle], settings: BuildSettings) -> CwBvh {
        self.configured(Geometry::Soup(mesh), settings)
    }
    pub fn build_indexed(
        self,
        vertices: &[Vec3],
        faces: &[[u32; 3]],
        settings: BuildSettings,
    ) -> CwBvh {
        self.configured(Geometry::Indexed(vertices, faces), settings)
    }
    pub fn build_strided(
        self,
        vertices: VertexSlice<'_>,
        faces: Option<&[[u32; 3]]>,
        settings: BuildSettings,
    ) -> CwBvh {
        self.configured(
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            settings,
        )
    }
    fn configured(self, g: Geometry<'_>, settings: BuildSettings) -> CwBvh {
        CwBvh::configured_with(g, settings, |tree, wide, threads| {
            Ok(CwBvh::pack(
                tree,
                wide,
                self.precomputed,
                self.avx2_order,
                threads,
            ))
        })
    }
}

#[test]
fn native_reload_switches_encoding_and_keeps_cw_kernel() {
    let mesh: Vec<Triangle> = (0..17)
        .map(|i| {
            let x = i as f32;
            [[x, 0., 0.], [x + 0.5, 0., 0.], [x, 1., 0.]]
        })
        .collect();
    let mut source = Bvh::build_with_threads(&mesh, 1);
    let mut tree = CwBvh::from_bvh(&mut source, 1);
    tree.set_kernel(super::CwKernel::OpenClFused);
    let mut bytes = Vec::new();
    CwBvh::from_bvh_precomputed(&mut source, 1)
        .save(&mut bytes)
        .unwrap();
    assert_eq!(tree.triangle_stride(), 3);
    tree.reload(&bytes, 17).unwrap();
    assert_eq!(tree.triangle_stride(), 4);
    assert_eq!(tree.kernel, super::CwKernel::OpenClFused);
}
