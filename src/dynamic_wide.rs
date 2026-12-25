// MBVH::Build, Optimize and Refit, tiny_bvh_base.h.
use super::geometry::{Faces, Geometry};
use super::triangle::Opacity;
use super::{Bvh, Index, Mbvh, Triangle, Vec3, VertexSlice, WideOptions};
use crate::BuildSettings;

/// A wide hierarchy that keeps the binary source and its primitive order for
/// subsequent edits. Use `settings.use_spatial_splits` for upstream BuildHQ.
/// The width M must be 4 or 8.
#[derive(Debug)]
pub struct DynamicMbvh<'a, const M: usize> {
    pub(super) binary: Bvh<'a>,
    wide: Mbvh<M>,
    pub(super) opacity: Option<Opacity<'a>>,
    options: WideOptions<'static>,
}

impl<'a, const M: usize> DynamicMbvh<'a, M> {
    pub fn build(mesh: &'a [Triangle], settings: BuildSettings) -> Self {
        Self::from_bvh(
            Bvh::build_configured(mesh, settings),
            0,
            false,
            settings.threads,
        )
    }

    pub fn build_indexed(
        vertices: &'a [Vec3],
        faces: &'a [[Index; 3]],
        settings: BuildSettings,
    ) -> Self {
        let binary = Bvh::build_indexed_configured(vertices, faces, settings);
        Self::from_bvh(binary, 0, false, settings.threads)
    }

    pub fn build_strided(
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[Index; 3]]>,
        settings: BuildSettings,
    ) -> Self {
        let binary = Bvh::build_strided_configured(vertices, faces, settings);
        Self::from_bvh(binary, 0, false, settings.threads)
    }

    /// Take ownership of a triangle hierarchy and apply its SAH weights to
    /// the collapse. Zero disables leaf merging. Set quads to price groups
    /// of four triangles. These options also apply after optimization.
    pub fn from_bvh(binary: Bvh<'a>, leaf_limit: Index, quads: bool, threads: usize) -> Self {
        Self::from_bvh_in(binary, leaf_limit, quads, threads, None)
            .expect("native conversion uses a growable stack")
    }

    pub(super) fn from_bvh_in(
        mut binary: Bvh<'a>,
        leaf_limit: Index,
        quads: bool,
        threads: usize,
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Result<Self, crate::convert_tasks::TooDeep> {
        assert!(!binary.is_tlas() && !binary.has_custom_geometry());
        binary.ensure_ordered(threads, ctx);
        let options = WideOptions {
            costs: binary.costs(),
            leaf_limit,
            quads,
            threads,
            probabilities: None,
        };
        let exact = binary.memory_settings().1;
        let wide = match ctx {
            Some(ctx) => Mbvh::from_bvh_scheduled(&binary, options, true, exact, ctx)?,
            None => Mbvh::from_bvh_with_pool(&binary, options, true, exact),
        };
        Ok(Self {
            opacity: binary.opacity,
            binary,
            wide,
            options,
        })
    }

    /// Retain the embedded BVH2 geometry and permutation for later edits.
    /// Static Load uses the destination's default costs for the wide layout.
    pub fn load(bytes: &'a [u8]) -> std::io::Result<Self> {
        let (wide, binary) = Mbvh::<M>::load(bytes)?;
        let options = WideOptions {
            threads: binary.conversion_threads(),
            ..Default::default()
        };
        Ok(Self {
            opacity: binary.opacity,
            binary,
            wide,
            options,
        })
    }

    /// Retained source for geometry and primitive order. After a wide-only
    /// refit its binary bounds still describe the previous geometry.
    pub fn binary(&self) -> &Bvh<'a> {
        &self.binary
    }

    pub fn wide(&self) -> &Mbvh<M> {
        &self.wide
    }

    /// Set this layout's opacity maps without changing the underlying BVH2.
    /// A subsequent conversion inherits the binary maps if these are cleared.
    pub fn set_opacity_micro_maps(&mut self, data: &'a [u32], resolution: u32) {
        self.wide.set_opacity_micro_maps(data, resolution);
        self.opacity = Opacity::new(data, resolution, self.binary.geometry.view().count());
    }

    /// Leaf spans in the wide tree address this permutation.
    pub fn primitive_indices(&self) -> &[Index] {
        self.binary.primitive_indices()
    }

    /// Optimize the retained binary hierarchy and collapse it again.
    /// As in TinyBVH, a preceding wide refit does not update binary bounds.
    pub fn optimize(&mut self, iterations: u32, mu: u32) {
        self.optimize_in(iterations, mu, None)
            .expect("native conversion uses a growable stack");
    }

    pub(crate) fn optimize_in(
        &mut self,
        iterations: u32,
        mu: u32,
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Result<(), crate::convert_tasks::TooDeep> {
        self.binary
            .optimize_in(iterations, mu, 0.1, self.options.threads, ctx);
        self.recollapse(ctx)
    }

    fn recollapse(
        &mut self,
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Result<(), crate::convert_tasks::TooDeep> {
        let exact = self.binary.memory_settings().1;
        let maps = Opacity::inherit(self.opacity, self.binary.opacity);
        self.wide
            .reconvert(&self.binary, self.options, exact, ctx)?;
        self.opacity = maps;
        Ok(())
    }

    pub(super) fn prepare_cpu(&mut self, costs: crate::SahCosts) {
        self.prepare_cpu_in(costs, None)
            .expect("native conversion uses a growable stack");
    }

    pub(super) fn prepare_cpu_in(
        &mut self,
        costs: crate::SahCosts,
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Result<(), crate::convert_tasks::TooDeep> {
        self.options.costs = costs;
        self.options.quads = true;
        self.options.leaf_limit = 4;
        self.binary.split_leaves(4);
        self.recollapse(ctx)
    }

    /// Refit wide nodes in place without changing topology or primitive order.
    /// MBVH::Refit uses whole triangle bounds even for spatially split leaves.
    pub fn refit(&mut self, mesh: &'a [Triangle]) {
        self.update(Geometry::Soup(mesh));
    }

    pub fn refit_indexed(&mut self, vertices: &'a [Vec3], faces: &'a [[Index; 3]]) {
        Self::validate_indices(vertices.len(), faces);
        self.update(Geometry::Indexed(vertices, faces));
    }

    /// As in Build, an unindexed slice contributes only complete triples.
    pub fn refit_strided(&mut self, vertices: VertexSlice<'a>, faces: Option<&'a [[Index; 3]]>) {
        if let Some(f) = faces {
            Self::validate_indices(vertices.count, f);
        }
        self.update(Geometry::Strided(vertices, faces.map(Faces::Native)));
    }

    fn validate_indices(count: usize, faces: &[[Index; 3]]) {
        assert!(faces
            .iter()
            .flatten()
            .all(|&i| usize::try_from(i).is_ok_and(|id| id < count)));
    }

    fn update(&mut self, geometry: Geometry<'a>) {
        assert_eq!(self.binary.geometry.view().count(), geometry.count());
        self.binary.geometry = geometry.into();
        self.wide
            .refit_with_threads(&self.binary, self.options.threads);
    }
}

#[path = "wide_slot.rs"]
mod slot;
pub use slot::{LayoutState, MbvhSlot};
