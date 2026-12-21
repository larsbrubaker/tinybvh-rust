// The GPU cache formats store 16-byte blocks after a native host image.
// Only the compressed wide format has a separate triangle stream.
use super::{
    cache::{invalid, put32, require, take, PackedInfo, HEADER},
    Amd4Bvh, Bvh, CwBvh, Gpu4Bvh, Node,
};
use std::io::{Result, Write};

type Block = [u32; 4];
const FOUR: u32 = 6;
const CW: u32 = 7;
const AMD: u32 = 10;

#[derive(Debug)]
pub(super) struct Metadata {
    info: PackedInfo,
    root: Node,
    wide_nodes: Option<usize>,
}
impl Metadata {
    pub fn new(tree: &Bvh<'_>, wide_nodes: usize) -> Self {
        Self {
            info: PackedInfo::from_tree(tree),
            root: tree.nodes()[0],
            wide_nodes: Some(wide_nodes),
        }
    }
    fn write(
        &self,
        mut out: impl Write,
        layout: u32,
        blocks: &[Block],
        triangles: &[Block],
    ) -> Result<()> {
        let mut obj = vec![0; if layout == CW { 848 } else { 832 }];
        self.info.write_base(&mut obj, layout, self.root)?;
        let offset = if layout == CW { 208 } else { 200 };
        let count = u32::try_from(blocks.len()).map_err(|_| invalid())?;
        let allocated = match (layout, self.wide_nodes) {
            (FOUR, Some(n)) => 4 * n as u64 + 6 * self.info.triangles as u64,
            (AMD, Some(n)) => 12 * n as u64 + 4 * self.info.triangles as u64,
            _ => count as u64,
        };
        put32(
            &mut obj,
            offset,
            u32::try_from(allocated).map_err(|_| invalid())?,
        );
        put32(&mut obj, offset + 4, count);
        obj[offset + 624] = 1;
        if layout == CW {
            let count = u32::try_from(triangles.len()).map_err(|_| invalid())?;
            put32(&mut obj, 836, count);
            put32(&mut obj, 840, count);
        }
        out.write_all(&(HEADER + ((layout - 1) << 24)).to_ne_bytes())?;
        out.write_all(&(self.info.triangles as u32).to_ne_bytes())?;
        out.write_all(&obj)?;
        for b in blocks.iter().chain(triangles) {
            for word in b {
                out.write_all(&word.to_ne_bytes())?;
            }
        }
        out.flush()
    }
    fn read(mut bytes: &[u8], layout: u32) -> Result<(Self, Vec<Block>, Vec<Block>)> {
        let (info, root, obj) =
            PackedInfo::read_base(&mut bytes, layout, if layout == CW { 848 } else { 832 })?;
        let mut read = |offset: usize| -> Result<Vec<Block>> {
            let count = u32::from_ne_bytes(obj[offset..offset + 4].try_into().unwrap()) as usize;
            Ok(take(&mut bytes, count, 16)?
                .as_chunks::<16>()
                .0
                .iter()
                .map(|b| {
                    std::array::from_fn(|i| {
                        u32::from_ne_bytes(b[4 * i..4 * i + 4].try_into().unwrap())
                    })
                })
                .collect())
        };
        let blocks = read(if layout == CW { 212 } else { 204 })?;
        let tris = if layout == CW { read(836)? } else { Vec::new() };
        require(
            info.triangles
                <= if layout == CW {
                    tris.len() / 3
                } else {
                    blocks.len() / 3
                },
        )?;
        Ok((
            Self {
                info,
                root,
                wide_nodes: None,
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
        self.cache.write(out, FOUR, &self.blocks, &[])
    }
    pub fn load(bytes: &[u8]) -> Result<Self> {
        let (cache, blocks, _) = Metadata::read(bytes, FOUR)?;
        let mut used = vec![false; blocks.len()];
        let mut ids = vec![false; cache.info.triangles];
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
        require(used.into_iter().all(|x| x) && ids.into_iter().all(|x| x))?;
        Ok(Self { cache, blocks })
    }
}

impl Amd4Bvh {
    /// Save a BVH4_AMD_HW cache. Addresses remain relative to the buffer.
    pub fn save(&self, out: impl Write) -> Result<()> {
        self.cache.write(out, AMD, &self.blocks, &[])
    }
    pub fn load(bytes: &[u8]) -> Result<Self> {
        let (cache, blocks, _) = Metadata::read(bytes, AMD)?;
        let mut used = vec![false; blocks.len()];
        let mut ids = vec![false; cache.info.triangles];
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
        require(ids.into_iter().all(|x| x))?;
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
        self.cache.write(out, CW, &self.nodes, &self.triangles)
    }
    pub fn load(bytes: &[u8]) -> Result<Self> {
        let (cache, nodes, triangles) = Metadata::read(bytes, CW)?;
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
        let mut ids = vec![false; cache.info.triangles];
        for tri in triangles.chunks_exact(stride) {
            *ids.get_mut(tri[stride - 1][3] as usize)
                .ok_or_else(invalid)? = true;
        }
        require(ids.into_iter().all(|x| x))?;
        Ok(Self {
            cache,
            nodes,
            triangles,
            stride,
        })
    }
}
