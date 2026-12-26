use super::math::{transform_point, transform_vector};
use super::{geometry::Geometry, Bvh, CpuBvh, Float, Index, Node, Ray, Vec3};

// The shared tree supports additional layouts at single precision.
pub(super) trait SingleTraversal: Sync + std::fmt::Debug {
    fn intersect(&self, ray: &mut Ray) -> i32;
    fn is_occluded(&self, ray: &Ray) -> bool;
}
#[derive(Debug, Clone, Copy)]
pub(super) enum Blas<'a> {
    Binary(&'a Bvh<'a>),
    #[allow(
        dead_code,
        reason = "Voxel and compressed wide instances are single precision only"
    )]
    Single(&'a dyn SingleTraversal),
    Four(&'a CpuBvh<'a, 4>),
    Eight(&'a CpuBvh<'a, 8>),
}
impl Blas<'_> {
    pub(super) fn protocol_trace<const ANY: bool>(
        self,
        ray: &mut Ray,
    ) -> Result<(i32, bool), crate::c_api::Code> {
        match self {
            Self::Binary(b) => b.protocol_trace::<ANY>(ray),
            Self::Four(b) => b.protocol_trace::<ANY>(ray),
            Self::Eight(b) => b.protocol_trace::<ANY>(ray),
            Self::Single(_) => unreachable!("unsupported protocol instance"),
        }
    }
    pub(super) fn intersect<const DEBUG: bool>(self, ray: &mut Ray) -> i32 {
        #[cfg(feature = "diagnostics")]
        if DEBUG {
            return match self {
                Self::Binary(b) => b.intersect_debug(ray),
                Self::Single(b) => b.intersect(ray),
                Self::Four(b) => b.intersect_debug(ray),
                Self::Eight(b) => b.intersect_debug(ray),
            };
        }
        match self {
            Self::Binary(b) => b.intersect(ray),
            Self::Single(b) => b.intersect(ray),
            Self::Four(b) => b.intersect(ray),
            Self::Eight(b) => b.intersect(ray),
        }
    }
    pub(super) fn is_occluded(self, ray: &Ray) -> bool {
        match self {
            Self::Binary(b) => b.is_occluded(ray),
            Self::Single(b) => b.is_occluded(ray),
            Self::Four(b) => b.is_occluded(ray),
            Self::Eight(b) => b.is_occluded(ray),
        }
    }
}

// C++ rounds the BLASInstance stride up to 64 bytes.
const INSTANCE_BYTES: usize = (39 * size_of::<Float>() + 4).next_multiple_of(64);

/// A bottom-level tree placed in world space by a row-major 4x4 matrix.
#[derive(Debug, Clone, Copy)]
pub struct Instance<'a> {
    pub(super) blas: Blas<'a>,
    pub(super) bounds: Node,
    transform: [Float; 16],
    inverse: [Float; 16],
    /// Direct visibility mask. Defaults to the low 16 bits set.
    pub mask: u32,
}
impl<'a> Instance<'a> {
    /// Use nonsingular transforms for ray traversal. For singular matrices
    /// the upstream inversion routine leaves the unscaled adjugate in place.
    pub fn new(blas: &'a Bvh<'a>, transform: [Float; 16]) -> Self {
        Self::place(Blas::Binary(blas), blas.nodes[0], transform)
    }
    /// Bind an already updated instance to a binary BLAS. As in a TinyBVH TLAS
    /// build with a null BLAS list, the supplied inverse and world-space bounds
    /// are used verbatim. The retained BLAS keeps the Rust TLAS traversable.
    ///
    /// For correct queries, `inverse` must invert the row-major `transform`,
    /// and the (minimum, maximum) bounds must enclose the transformed geometry.
    pub fn from_precomputed(
        blas: &'a Bvh<'a>,
        transform: [Float; 16],
        inverse: [Float; 16],
        bounds: (Vec3, Vec3),
    ) -> Self {
        Self::precomputed(Blas::Binary(blas), transform, inverse, bounds, 0xffff)
    }

    /// Replace the placement of any supported BLAS, preserving its visibility
    /// mask. The same requirements as [Self::from_precomputed] apply.
    pub fn with_precomputed(
        self,
        transform: [Float; 16],
        inverse: [Float; 16],
        bounds: (Vec3, Vec3),
    ) -> Self {
        Self::precomputed(self.blas, transform, inverse, bounds, self.mask)
    }

    fn precomputed(
        blas: Blas<'a>,
        transform: [Float; 16],
        inverse: [Float; 16],
        (min, max): (Vec3, Vec3),
        mask: u32,
    ) -> Self {
        Self {
            blas,
            bounds: Node {
                min,
                max,
                ..Node::default()
            },
            transform,
            inverse,
            mask,
        }
    }

    pub fn from_cpu4(blas: &'a CpuBvh<'a, 4>, transform: [Float; 16]) -> Self {
        Self::place(Blas::Four(blas), blas.root, transform)
    }
    pub fn from_cpu8(blas: &'a CpuBvh<'a, 8>, transform: [Float; 16]) -> Self {
        Self::place(Blas::Eight(blas), blas.root, transform)
    }
    pub(super) fn place(blas: Blas<'a>, root: Node, transform: [Float; 16]) -> Self {
        let mut bounds = Node::empty();
        for j in 0..8 {
            let corner = std::array::from_fn(|k| {
                if j & (1 << k) != 0 {
                    root.max[k]
                } else {
                    root.min[k]
                }
            });
            let p = transform_point(corner, &transform);
            bounds.grow(p, p);
        }
        Self::precomputed(
            blas,
            transform,
            invert(&transform),
            (bounds.min, bounds.max),
            0xffff,
        )
    }
    /// Serialize the aligned TinyBVH BLASInstance record. The caller supplies
    /// the BLAS list index used by the receiving scene. Padding is zeroed.
    /// Single precision uses 192 bytes and double precision uses 320 bytes.
    pub fn to_ne_bytes(&self, blas_index: Index) -> [u8; INSTANCE_BYTES] {
        let mut bytes = [0u8; INSTANCE_BYTES];
        let mut fields = bytes.as_chunks_mut::<{ size_of::<Float>() }>().0.iter_mut();
        for v in self
            .transform
            .iter()
            .chain(&self.inverse)
            .chain(&self.bounds.min)
        {
            fields.next().unwrap().copy_from_slice(&v.to_ne_bytes());
        }
        fields
            .next()
            .unwrap()
            .copy_from_slice(&blas_index.to_ne_bytes());
        for v in self.bounds.max {
            fields.next().unwrap().copy_from_slice(&v.to_ne_bytes());
        }
        fields.next().unwrap()[..4].copy_from_slice(&self.mask.to_ne_bytes());
        bytes
    }
    pub fn transform(&self) -> &[Float; 16] {
        &self.transform
    }
    pub fn inverse(&self) -> &[Float; 16] {
        &self.inverse
    }
    pub fn bounds(&self) -> (Vec3, Vec3) {
        (self.bounds.min, self.bounds.max)
    }
    pub fn local_ray(&self, ray: &Ray) -> Ray {
        Ray {
            origin: transform_point(ray.origin, &self.inverse),
            direction: transform_vector(ray.direction, &self.inverse),
            ..*ray
        }
    }
}
impl<'a> Bvh<'a> {
    /// Build a top-level tree that owns its placements and borrows each
    /// referenced bottom-level hierarchy.
    pub fn build_owned_instances(
        instances: Vec<Instance<'a>>,
        settings: crate::BuildSettings,
    ) -> Self {
        Self::build_in(
            super::geometry::Storage::Instances(instances.into()),
            settings.bounds_options(),
            settings.costs,
            settings.bins,
            Default::default(),
        )
    }

    /// Build a top-level acceleration structure over transformed trees.
    pub fn build_instances(instances: &'a [Instance<'a>]) -> Self {
        Self::build_instances_with_threads(instances, 0)
    }
    pub fn build_instances_with_threads(instances: &'a [Instance<'a>], threads: usize) -> Self {
        Self::build_instances_configured(
            instances,
            crate::BuildSettings {
                threads,
                ..Default::default()
            },
        )
    }

    /// Build a scalar binned TLAS. Only the TLAS uses these costs, worker limit and
    /// forced split flag. Each bottom-level hierarchy retains its own settings.
    pub fn build_instances_configured(
        instances: &'a [Instance<'a>],
        settings: crate::BuildSettings,
    ) -> Self {
        Self::build_weighted(
            Geometry::Instances(instances),
            settings.bounds_options(),
            settings.costs,
            settings.bins,
        )
    }
}
// TinyBVH BLASInstance::InvertTransform, preserving the MESA cofactor order.
fn invert(m: &[Float; 16]) -> [Float; 16] {
    let mut inv = [0.; 16];
    inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15]
        + m[9] * m[7] * m[14]
        + m[13] * m[6] * m[11]
        - m[13] * m[7] * m[10];
    inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15]
        - m[9] * m[3] * m[14]
        - m[13] * m[2] * m[11]
        + m[13] * m[3] * m[10];
    inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15]
        + m[5] * m[3] * m[14]
        + m[13] * m[2] * m[7]
        - m[13] * m[3] * m[6];
    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11]
        - m[5] * m[3] * m[10]
        - m[9] * m[2] * m[7]
        + m[9] * m[3] * m[6];
    inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15]
        - m[8] * m[7] * m[14]
        - m[12] * m[6] * m[11]
        + m[12] * m[7] * m[10];
    inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15]
        + m[8] * m[3] * m[14]
        + m[12] * m[2] * m[11]
        - m[12] * m[3] * m[10];
    inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15]
        - m[4] * m[3] * m[14]
        - m[12] * m[2] * m[7]
        + m[12] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11]
        + m[4] * m[3] * m[10]
        + m[8] * m[2] * m[7]
        - m[8] * m[3] * m[6];
    inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15]
        + m[8] * m[7] * m[13]
        + m[12] * m[5] * m[11]
        - m[12] * m[7] * m[9];
    inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15]
        - m[8] * m[3] * m[13]
        - m[12] * m[1] * m[11]
        + m[12] * m[3] * m[9];
    inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15]
        + m[4] * m[3] * m[13]
        + m[12] * m[1] * m[7]
        - m[12] * m[3] * m[5];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11]
        - m[4] * m[3] * m[9]
        - m[8] * m[1] * m[7]
        + m[8] * m[3] * m[5];
    inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14]
        - m[8] * m[6] * m[13]
        - m[12] * m[5] * m[10]
        + m[12] * m[6] * m[9];
    inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14]
        + m[8] * m[2] * m[13]
        + m[12] * m[1] * m[10]
        - m[12] * m[2] * m[9];
    inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14]
        - m[4] * m[2] * m[13]
        - m[12] * m[1] * m[6]
        + m[12] * m[2] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10]
        + m[4] * m[2] * m[9]
        + m[8] * m[1] * m[6]
        - m[8] * m[2] * m[5];
    let det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    if det == 0. {
        inv
    } else {
        inv.map(|v| v * (1. / det))
    }
}

impl Bvh<'_> {
    /// Scalar TinyBVH TLAS bundle fallback. Sum traversal costs in ray order.
    pub fn intersect_bundle(&self, rays: &mut [Ray; 64]) -> i32 {
        self.intersect_bundle_sized(rays)
    }

    /// Like [Self::intersect_bundle] for any multiple of eight rays from 8 to 256.
    /// Panics if the bundle size is outside that set.
    pub fn intersect_bundle_sized<const N: usize>(&self, rays: &mut [Ray; N]) -> i32 {
        crate::partition::bundle_mask(N);
        assert!(matches!(self.geometry.view(), Geometry::Instances(_)));
        rays.iter_mut().map(|ray| self.intersect(ray)).sum()
    }
    /// Scalar TLAS bundle fallback with upstream `_DEBUG` costs for
    /// packed instance trees. Accepts the same sizes as [Self::intersect_bundle_sized].
    #[cfg(feature = "diagnostics")]
    pub fn intersect_bundle_debug<const N: usize>(&self, rays: &mut [Ray; N]) -> i32 {
        crate::partition::bundle_mask(N);
        assert!(self.is_tlas());
        rays.iter_mut().map(|ray| self.intersect_debug(ray)).sum()
    }

    /// Shadow bundle cost is one per ray, regardless of the traversal path.
    pub fn is_occluded_bundle(&self, rays: &[Ray; 64], occluded: &mut [bool; 64]) -> i32 {
        self.is_occluded_bundle_sized(rays, occluded)
    }

    /// Like [Self::is_occluded_bundle] for any multiple of eight rays from 8 to 256.
    /// Panics if the bundle size is outside that set.
    pub fn is_occluded_bundle_sized<const N: usize>(
        &self,
        rays: &[Ray; N],
        occluded: &mut [bool; N],
    ) -> i32 {
        crate::partition::bundle_mask(N);
        assert!(matches!(self.geometry.view(), Geometry::Instances(_)));
        for (r, out) in rays.iter().zip(occluded) {
            *out = self.is_occluded(r);
        }
        rays.len() as i32
    }
}

#[test]
fn owned_tlas_keeps_placement_allocation() {
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    let part = Bvh::build_quick(&mesh);
    let mut placements = Vec::with_capacity(8);
    placements.push(Instance::new(
        &part,
        std::array::from_fn(|i| if i % 5 == 0 { 1. } else { 0. }),
    ));
    let buffer = placements.as_ptr();
    let top = Bvh::build_owned_instances(placements, Default::default());
    let Geometry::Instances(instances) = top.geometry.view() else {
        panic!("expected TLAS")
    };
    assert_eq!(buffer, instances.as_ptr());
    assert_eq!(instances.len(), 1);
}
