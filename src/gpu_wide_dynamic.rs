// BVH4_GPU, BVH4_AMD_HW and CWBVH8_AMD_HW retain a binary hierarchy,
// collapse it again after optimization, then regenerate the device upload.
use super::triangle::MapConflict;
use super::{
    geometry::{Faces, Geometry},
    Amd4Bvh, Amd8Bvh, Bvh, DynamicMbvh, Gpu4Bvh, Mbvh, Triangle, Vec3, VertexSlice,
};
use crate::BuildSettings;

macro_rules! retained {
    ($name:ident, $packed:ident, $width:literal) => {
        #[doc = concat!("Editable ", stringify!($packed), " with its binary and wide source trees.")]
        #[derive(Debug)]
        pub struct $name<'a> {
            conflict: MapConflict,
            source: DynamicMbvh<'a, $width>,
            packed: $packed,
        }

        impl<'a> $name<'a> {
            /// Set use_spatial_splits for the upstream BuildHQ path.
            pub fn build(mesh: &'a [Triangle], settings: BuildSettings) -> Self {
                Self::configured(Geometry::Soup(mesh), settings)
            }
            pub fn build_indexed(
                vertices: &'a [Vec3],
                faces: &'a [[u32; 3]],
                settings: BuildSettings,
            ) -> Self {
                Self::configured(Geometry::Indexed(vertices, faces), settings)
            }
            pub fn build_strided(
                vertices: VertexSlice<'a>,
                faces: Option<&'a [[u32; 3]]>,
                settings: BuildSettings,
            ) -> Self {
                Self::configured(
                    Geometry::Strided(vertices, faces.map(Faces::Native)),
                    settings,
                )
            }
            fn configured(g: Geometry<'a>, settings: BuildSettings) -> Self {
                let binary = $packed::configured_source(g, settings);
                let mut tree = Self::from_bvh(binary, settings.threads);
                tree.packed.cache.info.saved_settings = Some(Box::new(settings.into()));
                tree
            }

            /// Take ownership of the triangle hierarchy and enforce the device leaf limit.
            pub fn from_bvh(binary: Bvh<'a>, threads: usize) -> Self {
                Self::from_bvh_in(binary, threads, None)
                    .expect("native conversion uses a growable stack")
            }
            pub(crate) fn from_bvh_in(
                mut binary: Bvh<'a>,
                threads: usize,
                ctx: Option<&crate::BvhContext<'_>>,
            ) -> Result<Self, crate::convert_tasks::TooDeep> {
                binary.ensure_ordered(threads, ctx);
                assert!(!binary.is_tlas() && !binary.has_custom_geometry());
                let leaf_limit = $packed::prepare_wide(&mut binary, threads);
                let source = DynamicMbvh::from_bvh_in(binary, leaf_limit, false, threads, ctx)?;
                let mut packed = $packed::pack_wide(source.binary(), source.wide());
                packed.cache.info.costs = source.binary().costs();
                Ok(Self {
                    source,
                    packed,
                    conflict: MapConflict::default(),
                })
            }

            pub fn binary(&self) -> &Bvh<'a> {
                self.source.binary()
            }
            pub fn wide(&self) -> &Mbvh<$width> {
                self.source.wide()
            }
            pub fn packed(&self) -> &$packed {
                &self.packed
            }
            /// Set map metadata on the upload layout independently of its source.
            pub fn set_opacity_micro_maps(&mut self, data: &[u32], resolution: u32) {
                self.conflict = MapConflict::new(self.source.opacity, data, resolution);
                self.packed.set_opacity_micro_maps(data, resolution);
            }

            /// Drop the source trees and retain just the upload and cache metadata.
            pub fn into_packed(self) -> $packed {
                self.packed
            }

            pub(crate) fn set_protocol_costs(&mut self, costs: crate::SahCosts) {
                self.packed.set_protocol_costs(costs);
            }

            pub fn sah_cost(&self) -> f32 {
                self.subtree_sah_cost(0)
            }
            /// Upstream SAHCost uses the wide node index, not a device block offset.
            pub fn subtree_sah_cost(&self, index: u32) -> f32 {
                self.wide().sah_cost(index)
            }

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
                self.source.optimize_in(iterations, mu, ctx)?;
                self.conflict.check();
                let blocks = self.packed.blocks.take_for_repack();
                let mut packed = $packed::pack_into(self.binary(), self.wide(), true, blocks);
                packed.cache.inherit_maps(&self.packed.cache);
                packed.cache.info.costs = self.packed.costs();
                packed.cache.info.saved_settings = self.packed.cache.info.saved_settings.take();
                self.packed = packed;
                Ok(())
            }
        }
    };
}
retained!(DynamicGpu4Bvh, Gpu4Bvh, 4);
retained!(DynamicAmd4Bvh, Amd4Bvh, 4);
retained!(DynamicAmd8Bvh, Amd8Bvh, 8);
