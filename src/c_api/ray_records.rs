// The C protocol includes application storage and a cached reciprocal.
// Keep that layout separate from the compact Ray used by the Rust kernels.
use super::{Code, DoubleHandle, SingleHandle};
pub use crate::{double::safe_rcp as safe_rcpd, safe_rcp};

macro_rules! records {
    ($record:ident, $hit:ident, $handle:ident, $api:ident, $f:ty, $i:ty) => {
        /// Four-byte-packed C hit record. Read numeric fields by value since
        /// a standalone record can be less aligned than its field types.
        #[repr(C, packed(4))]
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct $hit {
            pub inst: $i,
            pub t: $f,
            pub u: $f,
            pub v: $f,
            pub prim: $i,
            /// Opaque application word in the C pointer slot. Never dereferenced.
            pub aux_data: usize,
            /// Native bytes of the C user union. Use native-endian conversions
            /// for its integer and floating-point views.
            pub user: [u8; 56],
        }

        /// Cache-line-aligned C ray record. Change direction with
        /// `set_direction` to keep its signed reciprocal in sync.
        #[repr(C, align(64))]
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct $record {
            pub origin: [$f; 3],
            pub mask: u32,
            direction: [$f; 3],
            pub inst_idx: $i,
            reciprocal: [$f; 3],
            pub hit: $hit,
        }

        impl $record {
            /// Construct a ray with empty application storage.
            pub fn new(origin: [$f; 3], direction: [$f; 3], t_max: $f) -> Self {
                Self::from(crate::$api::Ray::new(origin, direction, t_max))
            }

            /// Reset the ray as in the C initializer, retaining both
            /// application fields even when resetting a previous hit.
            pub fn init(&mut self, origin: [$f; 3], direction: [$f; 3], t_max: $f) {
                let ray = crate::$api::Ray::new(origin, direction, t_max);
                self.origin = ray.origin;
                self.mask = ray.mask;
                self.set_direction(direction);
                self.update_hit(&ray);
            }

            pub fn direction(&self) -> &[$f; 3] {
                &self.direction
            }

            pub fn reciprocal(&self) -> &[$f; 3] {
                &self.reciprocal
            }

            /// Set an unnormalized direction without changing the previous hit.
            pub fn set_direction(&mut self, direction: [$f; 3]) {
                self.direction = direction;
                self.reciprocal = direction.map(crate::$api::safe_rcp);
            }

            fn update_hit(&mut self, ray: &crate::$api::Ray) {
                self.inst_idx = ray.inst_idx;
                self.hit.inst = ray.hit.inst;
                self.hit.t = ray.hit.t;
                self.hit.u = ray.hit.u;
                self.hit.v = ray.hit.v;
                self.hit.prim = ray.hit.prim;
            }
        }

        impl From<crate::$api::Ray> for $record {
            fn from(ray: crate::$api::Ray) -> Self {
                Self {
                    origin: ray.origin,
                    mask: ray.mask,
                    direction: ray.direction,
                    inst_idx: ray.inst_idx,
                    reciprocal: ray.reciprocal(),
                    hit: $hit {
                        inst: ray.hit.inst,
                        t: ray.hit.t,
                        u: ray.hit.u,
                        v: ray.hit.v,
                        prim: ray.hit.prim,
                        aux_data: 0,
                        user: [0; 56],
                    },
                }
            }
        }

        impl From<&$record> for crate::$api::Ray {
            fn from(r: &$record) -> Self {
                Self {
                    origin: r.origin,
                    direction: r.direction,
                    mask: r.mask,
                    inst_idx: r.inst_idx,
                    hit: crate::$api::Hit {
                        inst: r.hit.inst,
                        t: r.hit.t,
                        u: r.hit.u,
                        v: r.hit.v,
                        prim: r.hit.prim,
                    },
                }
            }
        }

        impl $handle<'_> {
            /// Trace a C-layout record, preserving caller-owned application data.
            pub fn intersect_record(&self, record: &mut $record) -> Result<i32, Code> {
                let mut ray = crate::$api::Ray::from(&*record);
                let result = self.intersect(&mut ray);
                record.update_hit(&ray);
                result
            }

            pub fn is_occluded_record(&self, record: &$record) -> Result<bool, Code> {
                self.is_occluded(&record.into())
            }
        }
    };
}

records!(SingleRay, SingleHit, SingleHandle, single, f32, u32);
records!(DoubleRay, DoubleHit, DoubleHandle, double, f64, u64);

impl SingleHandle<'_> {
    /// Copy results back by lane, including any partial updates on error.
    pub fn intersect_record_bundle(&self, records: &mut [SingleRay; 64]) -> Result<i32, Code> {
        let mut rays = records.each_ref().map(crate::Ray::from);
        let result = self.intersect_bundle(&mut rays);
        for (record, ray) in records.iter_mut().zip(&rays) {
            record.update_hit(ray);
        }
        result
    }

    pub fn is_occluded_record_bundle(
        &self,
        records: &[SingleRay; 64],
        flags: &mut [bool; 64],
    ) -> Result<i32, Code> {
        let rays = records.each_ref().map(crate::Ray::from);
        self.is_occluded_bundle(&rays, flags)
    }
}
