// TinyBVH 1.9.2 BVH::Save/Load, default 64-bit threaded ABI. The C++
// object image is NOT a wire struct. Read fields individually, ignore
// process addresses and never cast the (possibly unaligned) file buffer.
use super::geometry::{Faces, Geometry, Storage};
use super::{Bvh, Index, Node, Triangle, Vec3, VertexSlice};
use crate::partition::cache_span;
use std::io::{Error, ErrorKind, Result, Write};

#[path = "ordered_nodes.rs"]
mod ordered_nodes;
#[path = "binary_reload.rs"]
mod reload;
pub use reload::BvhSlot;

const W: usize = size_of::<Index>();
pub(super) const HEADER: u32 = 19200 + ((W as u32) << 16) + ((W as u32) << 20) + (1 << 24);
const OBJECT: usize = if W == 4 { 400 } else { 464 };
const VERTEX: usize = if W == 4 { 16 } else { 24 };
// Byte offsets in impl::BVH<Float, Index>. tests/cache.cpp probes both ABIs.
const ALLOC: usize = 120 + W;
const USED: usize = ALLOC + W;
const TRIS: usize = USED + W;
const INDICES: usize = TRIS + W;
const VERTS: usize = if W == 4 { 192 } else { 240 };
const FACES: usize = VERTS + 8 + 2 * W;
const INST: usize = FACES + 24;
const NEXT: usize = INST + 32;
const BAD: &str = "invalid or incompatible TinyBVH binary cache";

pub(super) fn invalid() -> Error {
    Error::new(ErrorKind::InvalidData, BAD)
}
pub(super) fn require(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(invalid())
    }
}
fn word(data: &[u8], pos: usize) -> Index {
    Index::from_ne_bytes(data[pos..pos + W].try_into().unwrap())
}
fn number(data: &[u8], pos: usize) -> Result<usize> {
    usize::try_from(word(data, pos)).map_err(|_| invalid())
}
fn point(data: &[u8], pos: usize) -> Vec3 {
    std::array::from_fn(|i| super::math::get_lane(&data[pos..], i).unwrap())
}
pub(super) fn take<'a>(input: &mut &'a [u8], n: usize, size: usize) -> Result<&'a [u8]> {
    let (head, tail) = crate::reload_policy::split_records(input, n, size).ok_or_else(invalid)?;
    *input = tail;
    Ok(head)
}
pub(super) fn u32_word(input: &mut &[u8]) -> Result<u32> {
    Ok(u32::from_ne_bytes(take(input, 1, 4)?.try_into().unwrap()))
}

// The checked-in float caches have layout at 112 and a shorter base
// class, including each nested base. Expand the fields we read into the
// current offsets. Require the duplicate triangle count as a discriminator.
fn object(bytes: &mut &[u8], layout: u32, n: usize, size: usize) -> Result<Vec<u8>> {
    let prefix = bytes.get(..TRIS + W).ok_or_else(invalid)?;
    let matches = |offset| {
        prefix[120 - offset..124 - offset] == layout.to_ne_bytes()
            && number(prefix, TRIS - offset).ok() == Some(n)
    };
    if matches(0) {
        return Ok(take(bytes, 1, size)?.to_vec());
    }
    require(W == 4 && matches(8))?;
    let packed = layout != 1;
    let raw = take(bytes, 1, size - if packed { 24 } else { 8 })?;
    let mut obj = vec![0; size];
    // Legacy BVHBuildSettings lacked bonsaiTopTree. Leave it zero
    // (BINNED) and shift the rest of the settings and both SAH costs
    // by one word. Skip the context and its alignment gap entirely.
    obj[..44].copy_from_slice(&raw[..44]);
    obj[48..68].copy_from_slice(&raw[44..64]);
    obj[120..raw.len() + 8].copy_from_slice(&raw[112..]);
    if packed {
        obj[size - 16..].copy_from_slice(&raw[raw.len() - 16..]);
    }
    Ok(obj)
}

impl<'a> Bvh<'a> {
    pub(super) fn memory_settings(&self) -> (bool, bool) {
        self.saved_settings
            .as_ref()
            .map_or((false, true), |s| (s.build[42] != 0, s.build[43] != 0))
    }

    // Static Load copies BVHBuildSettings but keeps the destination's
    // default SAH costs and separate HQ tuning fields.
    pub(super) fn conversion_threads(&self) -> usize {
        let flag = self.saved_settings.as_ref().map_or(1, |s| s.build[41]);
        crate::convert_tasks::cache_threads(flag)
    }

    pub(super) fn conversion_settings(mut self) -> Option<Box<SavedSettings>> {
        self.take_conversion_settings()
    }

    pub(super) fn take_conversion_settings(&mut self) -> Option<Box<SavedSettings>> {
        self.saved_settings.take().map(|mut saved| {
            saved.native_quads = None;
            saved.hq = [0; 12];
            put32(&mut saved.hq, 0, 8);
            saved
        })
    }

    /// Borrow embedded triangle data from a TinyBVH binary cache. The nodes
    /// and primitive permutation are decoded into owned, editable vectors.
    pub fn load(bytes: &'a [u8]) -> Result<Self> {
        BinaryImage::read(bytes, false)?.decode(|g| g.map(Storage::from).ok_or_else(invalid))
    }
    /// Use caller-supplied triangles instead of the optional file geometry.
    /// Only the prefix through the last primitive ID is required.
    pub fn load_with_mesh(bytes: &[u8], mesh: &'a [Triangle]) -> Result<Self> {
        Self::decode_external(bytes, Geometry::Soup(mesh))
    }
    /// Use caller-supplied indexed triangles. Their order must match the cache.
    pub fn load_indexed(
        bytes: &[u8],
        vertices: &'a [Vec3],
        faces: &'a [[Index; 3]],
    ) -> Result<Self> {
        Self::decode_external(bytes, Geometry::Indexed(vertices, faces))
    }
    /// Load a cache over caller-supplied interleaved vertices.
    pub fn load_strided(
        bytes: &[u8],
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[Index; 3]]>,
    ) -> Result<Self> {
        Self::decode_external(bytes, Geometry::Strided(vertices, faces.map(Faces::Native)))
    }
    fn decode_external(bytes: &[u8], geometry: Geometry<'a>) -> Result<Self> {
        BinaryImage::read(bytes, true)?.decode(|_| Ok(geometry.into()))
    }
}

// Keep the file count distinct from geometry.count() and the decoded
// tri_count. Presplitting can make these three quantities differ.
struct BinaryImage<'b> {
    image: Vec<u8>,
    n: usize,
    indexed: bool,
    vertices: usize,
    raw: &'b [u8],
    ids: &'b [u8],
    embedded: Option<Geometry<'b>>,
}

impl<'b> BinaryImage<'b> {
    fn read(mut bytes: &'b [u8], external: bool) -> Result<Self> {
        Self::header(&mut bytes)?.payload(bytes, external)
    }

    fn header(bytes: &mut &'b [u8]) -> Result<Self> {
        require(u32_word(bytes)? == HEADER)?;
        let n = number(take(bytes, 1, W)?, 0)?;
        let image = object(bytes, 1, n, OBJECT)?;
        let obj = &image[..];
        let used = number(obj, USED)?;
        let indexed = obj[FACES..FACES + 8].iter().any(|&x| x != 0);
        require(
            n > 0
                && number(obj, TRIS)? == n
                && used >= 2
                && used % 2 == 0
                && used <= number(obj, ALLOC)?
                && obj[120..124] == 1u32.to_ne_bytes()
                && obj[0] <= 1
                && obj[3] <= 1
                && obj[5] <= 1,
        )?;
        Ok(Self {
            image,
            n,
            indexed,
            vertices: 0,
            raw: &[],
            ids: &[],
            embedded: None,
        })
    }

    fn payload(mut self, mut bytes: &'b [u8], external: bool) -> Result<Self> {
        let obj = &self.image[..];
        self.raw = take(&mut bytes, number(obj, USED)?, 8 * W)?;
        self.ids = take(&mut bytes, number(obj, INDICES)?, W)?;
        // BVH::Load initializes vertCount to zero before a possibly short
        // read. Zero ends a file-geometry load regardless of idxEntries.
        if external || crate::reload_policy::no_vertices(bytes) {
            return Ok(self);
        }
        let indexed = self.indexed;
        let n = self.n;
        let vertices = u32_word(&mut bytes)? as usize;
        let entries = u32_word(&mut bytes)? as usize;
        let xyz = take(&mut bytes, vertices, VERTEX)?;
        let faces = take(&mut bytes, entries, W)?;
        require(
            entries
                == if indexed {
                    n.checked_mul(3).ok_or_else(invalid)?
                } else {
                    0
                },
        )?;
        let mut records = VertexSlice::new(xyz, vertices, VERTEX).ok_or_else(invalid)?;
        records.embedded = true;
        // ConvertFrom(verbose) can copy the complete vertex slice but
        // leave vertIdx null. Unused triples still round-trip on Save.
        if !indexed {
            records.triangles = crate::reload_policy::unindexed_count(vertices, n, obj[5] != 0);
        }
        self.vertices = vertices;
        self.embedded = Some(Geometry::Strided(
            records,
            indexed.then_some(Faces::Bytes(faces)),
        ));
        Ok(self)
    }

    fn is_tlas(&self) -> bool {
        self.image[INST..INST + 16].iter().any(|&x| x != 0)
    }

    fn decode<'a>(
        self,
        resolve: impl FnOnce(Option<Geometry<'b>>) -> Result<Storage<'a>>,
    ) -> Result<Bvh<'a>> {
        self.decode_into(resolve, &mut Vec::new(), &mut Vec::new())
    }

    fn decode_into<'a>(
        self,
        resolve: impl FnOnce(Option<Geometry<'b>>) -> Result<Storage<'a>>,
        nodes: &mut Vec<Node>,
        indices: &mut Vec<Index>,
    ) -> Result<Bvh<'a>> {
        require(!self.is_tlas() && self.image[4] == 0)?;
        let Self {
            image,
            n,
            indexed,
            vertices,
            raw,
            ids,
            embedded,
        } = self;
        let obj = &image[..];
        let slots = ids.len() / W;
        let saved = SavedSettings::read(obj);
        let presplit = saved.presplit_factor().is_some();
        let storage = resolve(embedded)?;
        let geometry = storage.view();
        let (vertex_count, face_list) = geometry.source()?;
        // PrepareBuild stores the number of fragments in triCount. The
        // geometry and remapped primitive IDs still use the original count.
        let primitives = geometry.count();
        require(primitives > 0 && face_list.is_some() == indexed)?;
        // Compact and fresh verbose conversion can shrink both idxCount
        // and allocatedNodes below triCount. Bound live IDs by actual
        // geometry and slots, never allocate from the saved fragment count.
        let fragments = !indexed && primitives < n;
        require(primitives == n || fragments)?;
        let mut referenced = primitives;
        let mut padded = presplit && primitives == n;
        if let Some(f) = face_list {
            for i in 0..f.len() {
                for id in f.get(i) {
                    require(usize::try_from(id).is_ok_and(|k| k < vertex_count))?;
                }
            }
        } else {
            // BVH::Load checks count / 3. One or two trailing records
            // belong to the saved vertex slice but never form a primitive.
            if vertices != 0 {
                let original = crate::reload_policy::unindexed_count(vertices, n, obj[5] != 0);
                // Member Load can take an external array padded to the file's
                // fragment count. The smaller embedded array still bounds IDs.
                require(original == primitives || (padded && original < primitives))?;
                referenced = original;
            }
        }
        nodes.extend(raw.as_chunks::<{ 8 * W }>().0.iter().map(|b| Node {
            min: point(b, 0),
            left_first: word(b, 3 * W),
            max: point(b, 4 * W),
            tri_count: word(b, 7 * W),
        }));
        indices.extend(ids.as_chunks::<W>().0.iter().map(|b| word(b, 0)));
        let ordered = obj[3] != 0;
        // A short embedded index slice stores the original face count.
        // Extra slots still reveal splits after conversion drops settings.
        let indexed_fragments = indexed && slots > n && slots <= number(obj, ALLOC)? / 2;
        // A fresh verbose destination retains overIndices but loses both
        // the face buffer and presplit settings. A missing final ID can
        // indicate spare triples. Validate the entire live prefix below.
        let converted =
            !indexed && obj[5] != 0 && primitives == n && !indices.contains(&((n - 1) as Index));
        padded |= converted;
        let spatial = obj[0] == 0 || presplit || fragments || indexed_fragments || converted;
        let spatial = validate(
            nodes,
            indices,
            referenced,
            ordered,
            spatial,
            padded && referenced == n,
            indexed && obj[5] != 0,
        )?;
        Ok(Bvh {
            pool: Some(number(obj, ALLOC)?),
            reusable_pool: false,
            threaded_build: obj[crate::reload_policy::base_flag_offsets(W).0] != 0,
            next_frag: word(obj, NEXT + W),
            geometry: storage,
            nodes: std::mem::take(nodes),
            indices: std::mem::take(indices),
            ordered,
            costs: read_costs(obj),
            saved_settings: Some(Box::new(saved)),
            leaf_limit: 0, // Load discards the untrusted leaf size hint.
            spatial,
            refittable: obj[0] != 0,
            tri_count: if indexed_fragments && (presplit || obj[0] != 0) {
                slots as Index
            } else {
                n as Index
            },
            over_indices: obj[5] != 0,
            watertight: false,
            opacity: None,
        })
    }
}

// A loaded tree must be safe for traversal and subsequent maintenance.
// Reject shared children, cycles, overlapping leaves and out-of-range IDs.
fn validate(
    nodes: &[Node],
    ids: &[Index],
    n: usize,
    ordered: bool,
    spatial: bool,
    padded: bool,
    indexed: bool,
) -> Result<bool> {
    let mut seen = vec![false; nodes.len()];
    seen[1] = true;
    let mut covered = vec![false; ids.len()];
    // Compact can reduce idxCount below the padded face count. A
    // contiguous prefix of live IDs can never exceed the number of slots.
    let mut repeated = false;
    let mut present = vec![false; n.min(ids.len())];
    let mut pending = vec![0usize];
    while let Some(i) = pending.pop() {
        require(!seen[i])?;
        seen[i] = true;
        let node = nodes[i];
        let start = usize::try_from(node.left_first).map_err(|_| invalid())?;
        if node.is_leaf() {
            let len = usize::try_from(node.tri_count).map_err(|_| invalid())?;
            require(cache_span(start, len, ids.len()))?;
            for k in start..start + len {
                let id = usize::try_from(ids[k]).map_err(|_| invalid())?;
                require(!covered[k] && id < present.len())?;
                repeated |= present[id];
                present[id] = true;
                covered[k] = true;
            }
        } else {
            require(
                start >= 2
                    && start % 2 == 0
                    && cache_span(start, 2, nodes.len())
                    && (!ordered || i < start),
            )?;
            pending.extend([start + 1, start]);
        }
    }
    let inferred = crate::reload_policy::indexed_padding(&present, n, indexed, repeated);
    let spatial = spatial || inferred;
    require(spatial || (!repeated && n == ids.len()))?;
    require(padded || inferred || n <= ids.len())?;
    require(crate::reload_policy::valid_face_prefix(
        &present,
        padded || inferred,
    ))?;
    if seen.iter().all(|&x| x) {
        return Ok(spatial);
    }
    // FitLeafs retains the old children in storage. They may cover the
    // same primitives as a newly merged leaf, but cannot be reached from
    // that leaf. A later FitLeafs can split these detached nodes again.
    require(ordered && covered.into_iter().all(|slot| slot))?;
    let mut detached = vec![None; nodes.len()];
    for i in (2..nodes.len()).rev() {
        if seen[i] {
            continue;
        }
        let node = nodes[i];
        let start = usize::try_from(node.left_first).map_err(|_| invalid())?;
        let span = if node.is_leaf() {
            let len = usize::try_from(node.tri_count).map_err(|_| invalid())?;
            require(cache_span(start, len, ids.len()))?;
            (start, len)
        } else {
            require(i < start && start % 2 == 0 && cache_span(start, 2, nodes.len()))?;
            let (a, l) = detached[start].take().ok_or_else(invalid)?;
            let (b, r) = detached[start + 1].take().ok_or_else(invalid)?;
            require(a + l == b)?;
            (a, l + r)
        };
        detached[i] = Some(span);
    }
    // Each detached root pair was once the two halves of one leaf.
    for pair in detached[2..].as_chunks::<2>().0 {
        match pair {
            [Some((a, l)), Some((b, r))] => require(a + l == *b || b + r == *a)?,
            [None, None] => {}
            _ => return Err(invalid()),
        }
    }
    Ok(spatial)
}

impl<'a> Geometry<'a> {
    fn source(self) -> Result<(usize, Option<Faces<'a>>)> {
        match self {
            Self::Custom(None, _) => Ok((0, None)),
            Self::Soup(t) => Ok((t.len() * 3, None)),
            Self::Triples(v, _) => Ok((v.len(), None)),
            Self::Indexed(v, f) => Ok((v.len(), Some(Faces::Native(f)))),
            Self::Strided(v, f) => Ok((v.count, f)),
            _ => Err(Error::new(
                ErrorKind::InvalidInput,
                "expected a triangle BLAS",
            )),
        }
    }
}

fn put(data: &mut [u8], pos: usize, value: usize) -> Result<()> {
    let x = Index::try_from(value).map_err(|_| invalid())?;
    data[pos..pos + W].copy_from_slice(&x.to_ne_bytes());
    Ok(())
}
pub(super) fn put32(data: &mut [u8], pos: usize, x: u32) {
    data[pos..pos + 4].copy_from_slice(&x.to_ne_bytes());
}
fn put_point(data: &mut [u8], pos: usize, p: Vec3) {
    for (i, x) in p.into_iter().enumerate() {
        data[pos + i * W..pos + (i + 1) * W].copy_from_slice(&x.to_ne_bytes());
    }
}
impl Bvh<'_> {
    /// Write a binary BVH cache readable by TinyBVH 1.9.2's 64-bit threaded
    /// build. Pointer fields and padding are cleared. Only the indexed flag
    /// uses a nonzero pointer marker, which C++ Load replaces before use.
    /// External caches record the fragment count. For indexed presplit
    /// meshes, embed geometry to reload without spare face records.
    pub fn save(&self, out: impl Write, include_geometry: bool) -> Result<()> {
        self.save_with_faces(out, include_geometry, None)
    }

    pub(crate) fn save_with_faces(
        &self,
        mut out: impl Write,
        include_geometry: bool,
        supplied: Option<&[[Index; 3]]>,
    ) -> Result<()> {
        let (vertices, faces) = self.geometry.view().source()?;
        let n = self.geometry.view().count();
        let fragments = self.tri_count as usize;
        // A handle can provide more index records than its build count.
        // Keep unused records out of construction and traversal.
        let faces = faces.map(|active| {
            supplied
                .filter(|f| {
                    fragments > n
                        && f.get(n..fragments).is_some_and(|extra| {
                            extra
                                .iter()
                                .flatten()
                                .all(|&id| usize::try_from(id).is_ok_and(|k| k < vertices))
                        })
                })
                .map(Faces::Native)
                .unwrap_or(active)
        });
        let file_count = match faces {
            Some(f) => {
                crate::reload_policy::indexed_save_count(n, f.len(), fragments, include_geometry)
            }
            None => fragments,
        };
        let count = if include_geometry {
            u32::try_from(vertices).map_err(|_| invalid())?
        } else {
            0
        };
        let entries = if include_geometry && faces.is_some() {
            u32::try_from(file_count)
                .ok()
                .and_then(|n| n.checked_mul(3))
                .ok_or_else(invalid)?
        } else {
            0
        };
        let mut obj = [0u8; OBJECT];
        obj[0] = u8::from(self.is_refittable());
        obj[1] = 1;
        obj[3] = u8::from(self.ordered);
        obj[4] = u8::from(self.is_over_aabbs());
        obj[5] = u8::from(self.is_over_indices());
        obj[crate::reload_policy::base_flag_offsets(W).0] = u8::from(self.threaded_build);
        obj[8..8 + W].copy_from_slice(&self.leaf_limit.to_ne_bytes());
        settings(
            &mut obj,
            self.costs,
            self.opacity.map_or(0, super::triangle::Opacity::resolution),
        );
        put32(&mut obj, 120, 1);
        put(&mut obj, ALLOC, self.allocated_nodes())?;
        put(&mut obj, USED, self.nodes.len())?;
        put(&mut obj, TRIS, file_count)?;
        put(&mut obj, INDICES, self.indices.len())?;
        put32(&mut obj, INDICES + W + 4, 8);
        if let Some(settings) = &self.saved_settings {
            settings.write(&mut obj);
        }
        put_point(&mut obj, INDICES + W + 16, self.nodes[0].min);
        put_point(&mut obj, INDICES + 4 * W + 16, self.nodes[0].max);
        put(&mut obj, VERTS + 8, vertices)?;
        let stride = match self.geometry.view() {
            Geometry::Strided(v, _) => v.stride,
            Geometry::Custom(None, _) => 0,
            _ => VERTEX,
        };
        put(&mut obj, VERTS + 8 + W, stride)?;
        obj[FACES] = u8::from(faces.is_some());
        // ownsGeometry describes the source of this tree's vertices.
        // include_geometry independently selects the file payload.
        obj[FACES + 8] =
            u8::from(matches!(self.geometry.view(), Geometry::Strided(v, _) if v.embedded));
        put(&mut obj, NEXT, self.nodes.len())?;
        obj[NEXT + W..NEXT + 2 * W].copy_from_slice(&self.next_frag.to_ne_bytes());
        out.write_all(&HEADER.to_ne_bytes())?;
        out.write_all(&obj[TRIS..TRIS + W])?;
        out.write_all(&obj)?;
        for (i, node) in self.nodes.iter().enumerate() {
            let mut b = [0; 8 * W];
            if i != 1 {
                put_point(&mut b, 0, node.min);
                b[3 * W..4 * W].copy_from_slice(&node.left_first.to_ne_bytes());
                put_point(&mut b, 4 * W, node.max);
                b[7 * W..].copy_from_slice(&node.tri_count.to_ne_bytes());
            }
            out.write_all(&b)?;
        }
        for id in &self.indices {
            out.write_all(&id.to_ne_bytes())?;
        }
        out.write_all(&count.to_ne_bytes())?;
        out.write_all(&entries.to_ne_bytes())?;
        if include_geometry {
            for i in 0..vertices {
                let mut b = [0; VERTEX];
                match self.geometry.view() {
                    Geometry::Soup(t) => put_point(&mut b, 0, t[i / 3][i % 3]),
                    Geometry::Triples(v, _) | Geometry::Indexed(v, _) => put_point(&mut b, 0, v[i]),
                    Geometry::Strided(v, _) => {
                        let start = i * v.stride;
                        let len = v.stride.min(VERTEX).min(v.bytes.len() - start);
                        b[..len].copy_from_slice(&v.bytes[start..start + len]);
                    }
                    _ => unreachable!(),
                }
                out.write_all(&b)?;
            }
            if let Some(f) = faces {
                for i in 0..file_count {
                    for index in f.get(i) {
                        out.write_all(&index.to_ne_bytes())?;
                    }
                }
            }
        }
        out.flush()
    }
}

fn read_costs(obj: &[u8]) -> crate::SahCosts {
    let (trav, intersect) = crate::partition::cost_offsets(W);
    let field = |offset: usize| f32::from_ne_bytes(obj[offset..offset + 4].try_into().unwrap());
    crate::SahCosts {
        traversal: field(trav),
        intersection: field(intersect),
    }
}
fn settings(obj: &mut [u8], costs: crate::SahCosts, resolution: u32) {
    put32(obj, crate::reload_policy::opacity_offset(W), resolution);
    // Default scalar BVHBuildSettings. Runtime allocator, scheduler and
    // opacity map pointers are restored by C++ Load, never serialized.
    let s = 12 + W;
    put32(obj, s + 4, 0.001f32.to_bits());
    obj[s + 8] = 1;
    obj[s + 9] = 1;
    put32(obj, s + 12, 0.3f32.to_bits());
    put32(obj, s + 20, 256);
    put32(obj, s + 24, 0.1f32.to_bits());
    put32(obj, s + 36, 25);
    obj[s + 43] = 1;
    let (trav, intersect) = crate::partition::cost_offsets(W);
    put32(obj, trav, costs.traversal.to_bits());
    put32(obj, intersect, costs.intersection.to_bits());
}

// Packed CPU caches embed a discarded MBVH object, followed by a block
// count. C++ Load drops the intermediate tree and uses the cache lines alone.
const CPU_SIZE: usize = if W == 4 { 832 } else { 1000 };
#[derive(Debug)]
pub(super) struct PackedInfo {
    pub costs: crate::SahCosts,
    pub saved_settings: Option<Box<SavedSettings>>,
    // Native triCount includes fragments. Triangle IDs and opacity maps
    // use the smaller original geometry count.
    pub declared: usize,
    pub triangles: usize,
    pub(super) references: usize,
    pub(super) indexed: bool,
    pub(super) spatial: bool,
    pub(super) ordered: bool,
    pub(super) rebuildable: bool,
    threaded_build: bool,
}
impl PackedInfo {
    pub fn from_tree(tree: &Bvh<'_>, costs: crate::SahCosts) -> Self {
        Self {
            costs,
            saved_settings: None,
            declared: tree.tri_count as usize,
            triangles: tree.geometry.view().count(),
            references: tree.indices.len(),
            indexed: tree.is_over_indices(),
            spatial: !tree.is_refittable(),
            ordered: tree.ordered,
            rebuildable: true,
            threaded_build: true,
        }
    }
    pub(super) fn layout(lanes: usize) -> Result<u32> {
        match lanes {
            4 => Ok(5),
            8 => Ok(8),
            _ => Err(invalid()),
        }
    }
    pub fn write(
        &self,
        mut out: impl Write,
        lanes: usize,
        root: Node,
        lines: &[super::CacheLine],
        allocated: usize,
        resolution: u32,
    ) -> Result<()> {
        let layout = Self::layout(lanes)?;
        let mut obj = [0; CPU_SIZE];
        self.write_base(&mut obj, layout, root, resolution)?;
        obj[CPU_SIZE - 16] = u8::from(self.rebuildable);
        let count = u32::try_from(lines.len()).map_err(|_| invalid())?;
        put32(
            &mut obj,
            CPU_SIZE - 12,
            u32::try_from(allocated).map_err(|_| invalid())?,
        );
        put32(&mut obj, CPU_SIZE - 8, count);
        out.write_all(&(HEADER + ((layout - 1) << 24)).to_ne_bytes())?;
        out.write_all(&obj[TRIS..TRIS + W])?;
        out.write_all(&obj)?;
        for line in lines {
            out.write_all(&line.0)?;
        }
        out.flush()
    }
    pub fn read(
        mut bytes: &[u8],
        lanes: usize,
        owner: crate::packed_load::Allocator<'_>,
    ) -> Result<(Self, Node, crate::packed_load::Data<super::CacheLine>)> {
        let layout = Self::layout(lanes)?;
        let (info, root, obj) = Self::read_base(&mut bytes, layout, CPU_SIZE)?;
        let count =
            u32::from_ne_bytes(obj[CPU_SIZE - 8..CPU_SIZE - 4].try_into().unwrap()) as usize;
        require(count <= 0x1fffffff)?;
        let lines = crate::packed_load::Data::read(
            take(&mut bytes, count, 64)?
                .as_chunks::<64>()
                .0
                .iter()
                .copied()
                .map(super::CacheLine),
            owner,
            crate::c_api::HandlePart::CpuLines,
        )?;
        Ok((info, root, lines))
    }
    pub fn write_base(
        &self,
        obj: &mut [u8],
        layout: u32,
        root: Node,
        resolution: u32,
    ) -> Result<()> {
        settings(obj, self.costs, resolution);
        obj[0] = u8::from(!self.spatial);
        obj[1] = u8::from(self.rebuildable);
        obj[3] = u8::from(self.ordered);
        obj[5] = u8::from(self.indexed);
        let (threaded, quads) = crate::reload_policy::base_flag_offsets(W);
        obj[threaded] = u8::from(self.threaded_build);
        put32(obj, 120, layout);
        put(obj, TRIS, self.declared)?;
        put(obj, INDICES, self.references)?;
        obj[quads] = u8::from(layout == 5 || layout == 8);
        put32(obj, INDICES + W + 4, 8);
        if let Some(saved) = &self.saved_settings {
            saved.write(obj);
        }
        put_point(obj, INDICES + W + 16, root.min);
        put_point(obj, INDICES + 4 * W + 16, root.max);
        Ok(())
    }
    pub fn read_base(bytes: &mut &[u8], layout: u32, size: usize) -> Result<(Self, Node, Vec<u8>)> {
        require(u32_word(bytes)? == HEADER + ((layout - 1) << 24))?;
        let triangles = number(take(bytes, 1, W)?, 0)?;
        let image = object(bytes, layout, triangles, size)?;
        let obj = &image[..];
        let references = number(obj, INDICES)?;
        require(
            obj[120..124] == layout.to_ne_bytes()
                && triangles > 0
                && triangles == number(obj, TRIS)?
                && references >= triangles,
        )?;
        let root = Node {
            min: point(obj, INDICES + W + 16),
            max: point(obj, INDICES + 4 * W + 16),
            ..Node::default()
        };
        Ok((
            Self {
                costs: read_costs(obj),
                saved_settings: Some(Box::new(SavedSettings::read(obj))),
                declared: triangles,
                triangles,
                references,
                indexed: obj[5] != 0,
                spatial: obj[0] == 0,
                ordered: obj[3] != 0,
                rebuildable: obj[1] != 0,
                threaded_build: obj[crate::reload_policy::base_flag_offsets(W).0] != 0,
            },
            root,
            image,
        ))
    }
}

#[path = "cache_settings.rs"]
mod saved;
pub(crate) use saved::SavedSettings;
