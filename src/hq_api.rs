use super::{Bvh, Geometry, Index, Triangle, Vec3};
impl<'a> Bvh<'a> {
    /// Scalar binned spatial-split builder. The same original primitive
    /// may occur in multiple leaves. Rebuild after geometry changes.
    pub fn build_hq(mesh: &'a [Triangle]) -> Self {
        Self::build_hq_with_threads(mesh, 0, false)
    }
    pub fn build_hq_with_threads(mesh: &'a [Triangle], threads: usize, force: bool) -> Self {
        Self::build_hq_with_options(
            mesh,
            crate::HqOptions {
                threads,
                keep_splitting: force,
                ..Default::default()
            },
        )
    }
    pub fn build_hq_with_options(mesh: &'a [Triangle], options: crate::HqOptions) -> Self {
        Self::build_hq_binned::<8, 8>(mesh, options)
    }
    /// Number of bins per axis on even and odd levels, with the root at level zero.
    /// Use `<32,32>` for a fixed count or `<8,9>` for upstream odd/even binning.
    /// Cache files store the even count and one flag for `ODD == EVEN + 1`.
    /// Other nonstandard pairs reload with the even count at both depths.
    pub fn build_hq_binned<const EVEN: usize, const ODD: usize>(
        mesh: &'a [Triangle],
        options: crate::HqOptions,
    ) -> Self {
        Self::spatial_build::<EVEN, ODD>(Geometry::Soup(mesh), options)
    }
    /// Spatial splits over interleaved XYZ records with optional triangle indices.
    pub fn build_hq_strided(
        vertices: super::super::VertexSlice<'a>,
        faces: Option<&'a [[Index; 3]]>,
        options: crate::HqOptions,
    ) -> Self {
        Self::spatial_build::<8, 8>(
            Geometry::Strided(vertices, faces.map(super::super::geometry::Faces::Native)),
            options,
        )
    }
    pub fn build_hq_indexed(
        vertices: &'a [Vec3],
        faces: &'a [[Index; 3]],
        threads: usize,
        force: bool,
    ) -> Self {
        Self::spatial_build::<8, 8>(
            Geometry::Indexed(vertices, faces),
            crate::HqOptions {
                threads,
                keep_splitting: force,
                ..Default::default()
            },
        )
    }
}
