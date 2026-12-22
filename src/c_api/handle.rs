use super::{fail, Code, Layout, Settings};
use crate::{
    double::{BvhSlot, CpuBvh, Ray, Triangle, Vec3, VertexSlice},
    CpuKernel,
};

#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Quality {
    #[default]
    Default,
    High,
    Quick,
}

enum Tree<'a> {
    Binary(Box<BvhSlot<'a>>),
    Packed(Option<Box<CpuBvh<'a, 4>>>),
}

/// A safe double-precision handle. Geometry must outlive the handle.
/// Validation failures preserve the previous tree and settings. As with
/// the typed builders, input coordinates and builder options must satisfy
/// their numerical preconditions. No allocator callbacks are involved.
pub struct DoubleHandle<'a> {
    tree: Tree<'a>,
    settings: Settings,
    kernel: CpuKernel,
}

impl<'a> DoubleHandle<'a> {
    /// Accept the integer layout ID used by the C interface.
    pub fn new(raw: i32) -> Result<Self, Code> {
        let tree = match Layout::from_raw(raw) {
            Some(Layout::Double) => Tree::Binary(Box::default()),
            Some(Layout::Cpu4Double) => Tree::Packed(None),
            Some(_) => {
                return Err(fail(
                    Code::WrongPrecision,
                    "tbvh_buildd: single precision layout; use tbvh_build",
                ))
            }
            None => {
                return Err(fail(
                    Code::Unsupported,
                    &format!("tbvh_create: layout {raw} is not available"),
                ))
            }
        };
        Ok(Self {
            tree,
            settings: Settings::default(),
            kernel: CpuKernel::native(),
        })
    }

    pub fn layout(&self) -> Layout {
        match self.tree {
            Tree::Binary(_) => Layout::Double,
            Tree::Packed(_) => Layout::Cpu4Double,
        }
    }

    pub fn settings(&self) -> Settings {
        self.settings
    }

    pub fn set_settings(&mut self, settings: Settings) -> Result<(), Code> {
        self.settings = settings.normalized()?;
        Ok(())
    }

    pub fn set_kernel(&mut self, kernel: CpuKernel) {
        self.kernel = kernel;
        if let Tree::Packed(Some(tree)) = &mut self.tree {
            tree.set_kernel(kernel);
        }
    }

    pub fn build(&mut self, mesh: &'a [Triangle], quality: Quality) -> Result<(), Code> {
        if mesh.is_empty() {
            return Err(fail(
                Code::InvalidArgument,
                "tbvh_buildd: fewer than 3 vertices",
            ));
        }
        self.construct(Input::Mesh(mesh), quality)
    }

    pub fn build_indexed(
        &mut self,
        vertices: &'a [Vec3],
        faces: &'a [[u64; 3]],
        quality: Quality,
    ) -> Result<(), Code> {
        validate_indices(vertices.len(), faces)?;
        self.construct(Input::Indexed(vertices, faces), quality)
    }

    /// Build from interleaved native-endian XYZ doubles. As in tbvh_buildd,
    /// a zero stride means 24 bytes. Without indices, zero primitive count
    /// uses all complete triples. With indices, the count is required.
    pub fn build_strided(&mut self, g: DoubleGeometry<'a>, quality: Quality) -> Result<(), Code> {
        let Some(bytes) = g.vertices else {
            return Err(fail(Code::InvalidArgument, "tbvh_buildd: no geometry"));
        };
        let stride = if g.vertex_stride == 0 {
            24
        } else {
            g.vertex_stride
        };
        if bytes.as_ptr().align_offset(8) != 0 {
            return Err(fail(
                Code::InvalidArgument,
                "tbvh_buildd: vertices must be 8-byte aligned",
            ));
        }
        if stride < 24 || !stride.is_multiple_of(8) {
            return Err(fail(
                Code::InvalidArgument,
                "tbvh_buildd: vertex_stride must be a multiple of 8, at least 24",
            ));
        }
        let (count, faces) = if let Some(indices) = g.indices {
            let faces = indices.get(..g.prim_count).ok_or_else(|| {
                fail(Code::InvalidArgument, "tbvh_buildd: index buffer too short")
            })?;
            validate_indices(g.vertex_count, faces)?;
            (g.vertex_count, Some(faces))
        } else {
            if g.vertex_count < 3 {
                return Err(fail(
                    Code::InvalidArgument,
                    "tbvh_buildd: fewer than 3 vertices",
                ));
            }
            let n = g.vertex_count / 3;
            if g.prim_count > n {
                return Err(fail(
                    Code::InvalidArgument,
                    "tbvh_buildd: prim_count exceeds vertex_count / 3",
                ));
            }
            (3 * if g.prim_count == 0 { n } else { g.prim_count }, None)
        };
        let vertices = VertexSlice::new(bytes, count, stride).ok_or_else(|| {
            fail(
                Code::InvalidArgument,
                "tbvh_buildd: vertex buffer too short",
            )
        })?;
        self.construct(Input::Strided(vertices, faces), quality)
    }

    fn construct(&mut self, input: Input<'a>, quality: Quality) -> Result<(), Code> {
        let mut s = self.settings.to_build_settings()?;
        s.use_spatial_splits |= quality == Quality::High;
        // The protocol accepts 128 on write. An alternating SBVH would
        // need a 129th bin at odd depths, outside the upstream scratch array.
        if quality != Quality::Quick
            && s.use_spatial_splits
            && !s.use_full_sweep
            && !s.use_hploc
            && s.hq_odd_even
            && s.hq_bins == 128
        {
            return Err(fail(
                Code::InvalidArgument,
                "tbvh_buildd: alternating spatial splits require at most 127 base bins",
            ));
        }
        match &mut self.tree {
            Tree::Binary(slot) => match (input, quality) {
                (Input::Mesh(t), Quality::Quick) => slot.rebuild_quick(t, s),
                (Input::Mesh(t), _) => slot.rebuild(t, s),
                (Input::Strided(v, None), Quality::Quick) => slot.rebuild_quick_strided(v, s),
                (Input::Indexed(..) | Input::Strided(_, Some(_)), Quality::Quick) => {
                    return Err(fail(
                        Code::Unsupported,
                        "tbvh_build: TBVH_QUALITY_QUICK does not take indices",
                    ))
                }
                (Input::Strided(v, f), _) => slot.rebuild_strided(v, f, s),
                (Input::Indexed(v, f), _) => slot.rebuild_indexed(v, f, s),
            },
            Tree::Packed(dest) => {
                if quality == Quality::Quick {
                    return Err(fail(
                        Code::Unsupported,
                        "tbvh_build: TBVH_QUALITY_QUICK is TBVH_LAYOUT_BVH only",
                    ));
                }
                // tbvh_set_build_settings also sets the inner binary's HQ bins.
                // BVH4_CPU::Build forces the leaf limit and keepSplitting.
                s.keep_splitting = true;
                s.hq_leaf_prims = 4;
                let mut binary = match input {
                    Input::Strided(v, f) => crate::double::Bvh::build_strided_configured(v, f, s),
                    Input::Mesh(t) => crate::double::Bvh::build_configured(t, s),
                    Input::Indexed(v, f) => crate::double::Bvh::build_indexed_configured(v, f, s),
                };
                let mut packed = CpuBvh::from_bvh_with_costs(&mut binary, s.threads, s.costs);
                packed.set_kernel(self.kernel);
                *dest = Some(Box::new(packed));
            }
        }
        Ok(())
    }

    pub fn sah_cost(&self) -> Result<f64, Code> {
        match &self.tree {
            Tree::Binary(slot) => slot.tree().map(|b| b.sah_cost()),
            Tree::Packed(tree) => tree.as_ref().map(|b| b.sah_cost()),
        }
        .ok_or_else(|| fail(Code::NotBuilt, "tbvh_get_sah_cost: not built"))
    }

    pub fn intersect(&self, ray: &mut Ray) -> Result<i32, Code> {
        match &self.tree {
            Tree::Binary(slot) => slot.tree().map(|b| b.intersect(ray)),
            Tree::Packed(tree) => tree.as_ref().map(|b| b.intersect(ray)),
        }
        .ok_or_else(not_built)
    }

    pub fn is_occluded(&self, ray: &Ray) -> Result<bool, Code> {
        match &self.tree {
            Tree::Binary(slot) => slot.tree().map(|b| b.is_occluded(ray)),
            Tree::Packed(tree) => tree.as_ref().map(|b| b.is_occluded(ray)),
        }
        .ok_or_else(not_built)
    }
}
fn not_built() -> Code {
    fail(Code::NotBuilt, "traversal: not built")
}

enum Input<'a> {
    Strided(VertexSlice<'a>, Option<&'a [[u64; 3]]>),
    Mesh(&'a [Triangle]),
    Indexed(&'a [Vec3], &'a [[u64; 3]]),
}

/// Borrowed equivalent of tbvh_geometryd. Rust checks both slice lengths
/// before use, including when the supplied counts would overflow byte offsets.
#[derive(Clone, Copy, Default, Debug)]
pub struct DoubleGeometry<'a> {
    pub vertices: Option<&'a [u8]>,
    pub vertex_count: usize,
    pub vertex_stride: usize,
    pub indices: Option<&'a [[u64; 3]]>,
    pub prim_count: usize,
}

fn validate_indices(count: usize, faces: &[[u64; 3]]) -> Result<(), Code> {
    if faces.is_empty() || count == 0 {
        return Err(fail(
            Code::InvalidArgument,
            "tbvh_buildd: indexed geometry needs prim_count and vertex_count",
        ));
    }
    let ids = faces.as_flattened();
    let i = super::index_check::valid_prefix(ids, count as u64);
    if let Some(v) = ids.get(i) {
        return Err(fail(
            Code::InvalidArgument,
            &format!("tbvh_buildd: index {i} ({v}) out of range"),
        ));
    }
    Ok(())
}
