// TinyBVH BVH4_AMD_HW, legacy BOX32 records and uncompressed triangle nodes.
// Addresses are offsets relative to the start of the uploaded device buffer.
use super::{Bvh, Mbvh, Triangle};
use crate::partition::amd_address;

type Block = [u32; 4];
const INVALID: u32 = u32::MAX;

/// AMD hardware ray tracing buffer. The source tree remains available for
/// CPU queries. Align the start of the device buffer to 128 bytes on upload.
#[derive(Debug)]
pub struct Amd4Bvh {
    pub(super) cache: super::gpu_cache::Metadata,
    pub(super) blocks: crate::packed_load::Data<Block>,
    pub(super) aligned: bool,
}

impl Amd4Bvh {
    /// Current builders align BOX32 nodes to 128 bytes. Older caches may
    /// use 64-byte offsets. Rebuild those before uploading to hardware
    /// that requires 128-byte node alignment.
    pub fn has_aligned_nodes(&self) -> bool {
        self.aligned
    }
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }
    pub fn build(mesh: &[Triangle], threads: usize) -> Self {
        let mut tree = Bvh::build_with_options(
            mesh,
            crate::BuildOptions {
                keep_splitting: true,
                threads,
                ..Default::default()
            },
        );
        Self::from_bvh(&mut tree, threads)
    }
    pub fn build_hq(mesh: &[Triangle], threads: usize) -> Self {
        let mut tree = Bvh::build_hq_with_threads(mesh, threads, true);
        Self::from_bvh(&mut tree, threads)
    }
    /// Split the input tree into one triangle per leaf before collapsing.
    pub fn from_bvh(tree: &mut Bvh<'_>, threads: usize) -> Self {
        tree.split_leaves(1);
        let wide = Mbvh::<4>::with_threads(tree, 0, threads);
        Self::pack_wide(tree, &wide)
    }
    /// The wide tree must use the same leaf ranges and primitive order as tree.
    pub fn from_wide(tree: &Bvh<'_>, wide: &Mbvh<4>) -> Self {
        let mut packed = Self::pack_wide(tree, wide);
        packed.cache.owns_wide = false;
        packed
    }
    pub(super) fn pack_wide(tree: &Bvh<'_>, wide: &Mbvh<4>) -> Self {
        Self::pack_into(tree, wide, true, Vec::new())
    }
    pub(super) fn pack_into(
        tree: &Bvh<'_>,
        wide: &Mbvh<4>,
        _compact: bool,
        mut blocks: Vec<Block>,
    ) -> Self {
        let nodes = wide.nodes();
        let capacity =
            crate::wide_state::gpu4_pool(nodes.len(), tree.geometry.view().count(), true)
                .expect("AMD device offset exceeds 32 bits");
        blocks.clear();
        blocks.reserve_exact(capacity);
        Self::emit_blocks(tree, wide, &mut blocks);
        Self {
            blocks: blocks.into(),
            aligned: true,
            cache: super::gpu_cache::Metadata::new(tree, wide),
        }
    }

    pub(super) fn emit_blocks(tree: &Bvh<'_>, wide: &Mbvh<4>, blocks: &mut Vec<[u32; 4]>) {
        let nodes = wide.nodes();
        let mut pending = vec![(0usize, None::<(usize, usize)>)];
        while let Some((index, parent)) = pending.pop() {
            let base = blocks.len().next_multiple_of(8);
            assert!(base < (1 << 28), "AMD device offset exceeds 32 bits");
            let id = amd_address(base as u32, true);
            let parent_id = if let Some((p, slot)) = parent {
                blocks[p][slot] = id;
                amd_address(p as u32, true)
            } else {
                INVALID
            };
            blocks.resize(base + 8, [0; 4]);
            blocks[base] = [INVALID; 4];
            blocks[base + 7][3] = parent_id;
            // Twelve floats per pair of children, crossing block boundaries.
            let n = &nodes[index];
            for (slot, &child) in n.child.iter().enumerate() {
                let c = &nodes[child as usize];
                let bounds = if child == 0 {
                    [f32::NAN; 6]
                } else {
                    [c.min[0], c.min[1], c.min[2], c.max[0], c.max[1], c.max[2]]
                };
                for (lane, v) in bounds.into_iter().enumerate() {
                    let word = 4 + 6 * slot + lane;
                    blocks[base + word / 4][word % 4] = v.to_bits();
                }
                if child == 0 {
                    continue;
                }
                if !c.is_leaf() {
                    pending.push((child as usize, Some((base, slot))));
                    continue;
                }
                assert_eq!(c.tri_count, 1);
                let prim = tree.primitive_indices()[c.first_tri as usize];
                let [a, b, c] = tree.geometry.view().triangle(prim);
                assert!(
                    blocks.len() < (1 << 28),
                    "AMD device offset exceeds 32 bits"
                );
                blocks[base][slot] = amd_address(blocks.len() as u32, false);
                blocks.extend([
                    [a[0], a[1], a[2], b[0]].map(f32::to_bits),
                    [b[1], b[2], c[0], c[1]].map(f32::to_bits),
                    [c[2].to_bits(), 0, 0, 0],
                    [prim, 0, id, 9],
                ]);
            }
        }
    }
}
