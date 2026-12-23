use super::{
    fail, valid_placements, Bvh, Code, Handle, Instance, Placement, ProtocolIndex, Tree, FAR,
    TLAS_LAYOUT, TLAS_OP,
};

const SIZE: usize = size_of::<Placement>();
const WORD: usize = size_of::<ProtocolIndex>();

impl Placement {
    pub fn new(blas_index: ProtocolIndex) -> Self {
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
    pub fn to_ne_bytes(&self) -> [u8; SIZE] {
        let mut out = [0u8; SIZE];
        let mut fields = out.as_chunks_mut::<WORD>().0.iter_mut();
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

impl<'a> Handle<'a> {
    /// Build a two-level scene over binary or packed CPU trees.
    /// The top level borrows the bottom levels and owns a snapshot of their
    /// placements. Rebuild after editing a transform or mask.
    pub fn build_tlas(
        &mut self,
        instances: &mut [Placement],
        blases: &[&'a Handle<'a>],
    ) -> Result<(), Code> {
        self.build_tlas_with_allocator(instances, blases, |count| {
            let mut storage = Vec::new();
            storage.try_reserve_exact(count).ok()?;
            Some(storage)
        })
    }

    /// Supply storage for the owned placement snapshot. Rust stores the BLAS
    /// reference in each instance, so the count is the number of instances.
    /// The allocator runs once after validation. Return a vector with capacity
    /// for at least that many instances. Its previous contents are discarded.
    ///
    /// Returning `None` or insufficient capacity reports [`Code::OutOfMemory`]
    /// without updating the instance records or replacing the previous tree.
    /// The handle allocator supplies the BLAS list before this callback
    /// runs. Tree nodes still use standard Rust storage.
    pub fn build_tlas_with_allocator(
        &mut self,
        instances: &mut [Placement],
        blases: &[&'a Handle<'a>],
        allocate: impl FnOnce(usize) -> Option<Vec<Instance<'a>>>,
    ) -> Result<(), Code> {
        self.ensure_valid(TLAS_OP)?;
        let Tree::Binary(slot) = &mut *self.tree else {
            return Err(fail(
                Code::Unsupported,
                &format!("{TLAS_OP}: the TLAS must be {TLAS_LAYOUT}"),
            ));
        };
        if instances.is_empty() || blases.is_empty() {
            return Err(fail(
                Code::InvalidArgument,
                &format!("{TLAS_OP}: need instances and BLASes"),
            ));
        }
        for (i, b) in blases.iter().enumerate() {
            if b.header.broken {
                return Err(fail(
                    Code::InvalidHandle,
                    &format!("{TLAS_OP}: BLAS {i} is not a valid handle"),
                ));
            }
            let empty = edit_tree!(&*b.tree, s => s.tree().is_none(), _cpu => false, true,
                _device => return Err(fail(Code::Unsupported,
                    &format!("{TLAS_OP}: BLAS {i} has a layout that a TLAS cannot traverse"))));
            if empty {
                return Err(fail(
                    Code::NotBuilt,
                    &format!("{TLAS_OP}: BLAS {i} is not built"),
                ));
            }
        }
        // Check the entire input before writing any computed fields.
        let i = valid_placements(instances, blases.len());
        if let Some(inst) = instances.get(i) {
            return Err(fail(
                Code::InvalidArgument,
                &format!(
                    "{TLAS_OP}: instance {i} refers to BLAS {} of {}",
                    inst.blas_index,
                    blases.len()
                ),
            ));
        }
        let settings = self.header.settings.to_build_settings()?;
        let oom = || {
            crate::c_api::fail_parts(Code::OutOfMemory, &[TLAS_OP.as_bytes(), b": out of memory"])
        };
        let list = self.header.copy_blases(blases).ok_or_else(oom)?;
        let mut placements = allocate(instances.len())
            .filter(|v| v.capacity() >= instances.len())
            .ok_or_else(oom)?;
        placements.clear();
        for record in instances {
            let mut instance =
                list.as_slice()[record.blas_index as usize].placement(record.transform);
            instance.mask = record.mask;
            record.inverse = *instance.inverse();
            (record.aabb_min, record.aabb_max) = instance.bounds();
            placements.push(instance);
        }
        slot.replace_bounds(match self.header.context {
            Some(ctx) => Bvh::build_owned_instances_with_context(placements, settings, &ctx),
            None => Bvh::build_owned_instances(placements, settings),
        });
        self.blases = Some(list);
        Ok(())
    }
}
