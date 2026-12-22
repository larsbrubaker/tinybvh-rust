use super::{fail, Code, DoubleHandle, Tree};
use crate::double::{Bvh, Instance, FAR};

use super::super::index_check::{valid_placements, DoubleInstance};

impl DoubleInstance {
    pub fn new(blas_index: u64) -> Self {
        let identity = std::array::from_fn(|i| if i % 5 == 0 { 1. } else { 0. });
        Self {
            transform: identity,
            inverse: identity,
            aabb_min: [FAR; 3],
            blas_index,
            aabb_max: [-FAR; 3],
            mask: 0xffff,
        }
    }

    /// C layout with zeroed trailing padding.
    pub fn to_ne_bytes(&self) -> [u8; 320] {
        let mut out = [0u8; 320];
        let mut fields = out.as_chunks_mut::<8>().0.iter_mut();
        for x in self
            .transform
            .iter()
            .chain(&self.inverse)
            .chain(&self.aabb_min)
        {
            *fields.next().unwrap() = x.to_ne_bytes();
        }
        *fields.next().unwrap() = self.blas_index.to_ne_bytes();
        for x in self.aabb_max {
            *fields.next().unwrap() = x.to_ne_bytes();
        }
        fields.next().unwrap()[..4].copy_from_slice(&self.mask.to_ne_bytes());
        out
    }
}

impl<'a> DoubleHandle<'a> {
    /// Build a two-level scene over binary or packed double-precision trees.
    /// The top level borrows the bottom levels and owns a snapshot of their
    /// placements. Rebuild after editing a transform or mask.
    pub fn build_tlas(
        &mut self,
        instances: &mut [DoubleInstance],
        blases: &[&'a DoubleHandle<'a>],
    ) -> Result<(), Code> {
        self.ensure_valid("tbvh_build_tlasd")?;
        let Tree::Binary(slot) = &mut self.tree else {
            return Err(fail(
                Code::Unsupported,
                "tbvh_build_tlasd: the TLAS must be TBVH_LAYOUT_BVH_DOUBLE",
            ));
        };
        if instances.is_empty() || blases.is_empty() {
            return Err(fail(
                Code::InvalidArgument,
                "tbvh_build_tlasd: need instances and BLASes",
            ));
        }
        for (i, b) in blases.iter().enumerate() {
            if b.broken {
                return Err(fail(
                    Code::InvalidHandle,
                    &format!("tbvh_build_tlasd: BLAS {i} is not a valid handle"),
                ));
            }
            let empty = match &b.tree {
                Tree::Binary(s) => s.tree().is_none(),
                Tree::Packed(p) => p.is_none(),
            };
            if empty {
                return Err(fail(
                    Code::NotBuilt,
                    &format!("tbvh_build_tlasd: BLAS {i} is not built"),
                ));
            }
        }
        // Check the entire input before writing any computed fields.
        let i = valid_placements(instances, blases.len());
        if let Some(inst) = instances.get(i) {
            return Err(fail(
                Code::InvalidArgument,
                &format!(
                    "tbvh_build_tlasd: instance {i} refers to BLAS {} of {}",
                    inst.blas_index,
                    blases.len()
                ),
            ));
        }
        let settings = self.settings.to_build_settings()?;
        let placements = instances
            .iter_mut()
            .map(|record| {
                let mut instance = match &blases[record.blas_index as usize].tree {
                    Tree::Binary(b) => {
                        Instance::new(b.tree().expect("validated binary BLAS"), record.transform)
                    }
                    Tree::Packed(Some(c)) => Instance::from_cpu4(c.packed(), record.transform),
                    Tree::Packed(None) => unreachable!("validated packed BLAS"),
                };
                instance.mask = record.mask;
                record.inverse = *instance.inverse();
                (record.aabb_min, record.aabb_max) = instance.bounds();
                instance
            })
            .collect();
        **slot = Bvh::build_owned_instances(placements, settings).into();
        Ok(())
    }
}
