use super::{fail, Code, ProtocolBinary, SingleHandle, Tree};
use crate::c_api::allocation::{Header, Storage};
use crate::{CustomGeometry, Vec3};

impl<'a> SingleHandle<'a> {
    fn binary_mut(
        &mut self,
        op: &str,
    ) -> Result<(&mut ProtocolBinary<'a>, &mut Storage<Header>), Code> {
        self.ensure_valid(op)?;
        match &mut *self.tree {
            Tree::Binary(slot) => Ok((slot, &mut self.header)),
            _ => Err(fail(
                Code::Unsupported,
                &format!("{op}: TBVH_LAYOUT_BVH only"),
            )),
        }
    }

    /// Install both query callbacks together or clear both with None.
    /// The primitive order and enclosing boxes must match the tree. Triangle
    /// builds clear these callbacks. A bounds build retains them.
    pub fn set_custom_geometry(
        &mut self,
        callbacks: Option<&'a dyn CustomGeometry>,
    ) -> Result<(), Code> {
        let (slot, _) = self.binary_mut("tbvh_set_custom_geometry")?;
        if let Some(tree) = slot.tree().filter(|b| !b.is_tlas() && !b.is_indexed()) {
            check_count(callbacks, tree.source_count())?;
        }
        slot.callbacks = callbacks;
        slot.bind();
        Ok(())
    }

    /// Build from callback bounds. The bounds provider is used only during
    /// construction. Install query callbacks with [Self::set_custom_geometry].
    pub fn build_custom(&mut self, source: &dyn CustomGeometry) -> Result<(), Code> {
        let settings = self.header.settings;
        let (slot, header) = self.binary_mut("tbvh_build_custom")?;
        let count = source.primitive_count();
        if count == 0 {
            return Err(fail(
                Code::InvalidArgument,
                "tbvh_build_custom: need aabb_fn and prim_count",
            ));
        }
        check_count(slot.callbacks, count)?;
        slot.build_bounds(count, settings.to_build_settings()?, header, |i| {
            source.bounds(i as u32)
        })
    }

    /// Build from min/max pairs. The input boxes can be dropped immediately.
    /// Traversal requires [Self::set_custom_geometry].
    pub fn build_aabbs(&mut self, boxes: &[[Vec3; 2]]) -> Result<(), Code> {
        let settings = self.header.settings;
        let (slot, header) = self.binary_mut("tbvh_build_aabbs")?;
        if boxes.is_empty() {
            return Err(fail(
                Code::InvalidArgument,
                "tbvh_build_aabbs: need aabbs and prim_count",
            ));
        }
        check_count(slot.callbacks, boxes.len())?;
        let settings = settings.to_build_settings()?;
        slot.build_bounds(boxes.len(), settings, header, |i| {
            (boxes[i][0], boxes[i][1])
        })
    }
}

fn check_count(callbacks: Option<&dyn CustomGeometry>, count: usize) -> Result<(), Code> {
    if count > u32::MAX as usize / 2 {
        return Err(fail(
            Code::InvalidArgument,
            "custom geometry: too many primitives",
        ));
    }
    if callbacks.is_some_and(|c| c.primitive_count() != count) {
        return Err(fail(
            Code::InvalidArgument,
            "custom geometry: primitive count mismatch",
        ));
    }
    Ok(())
}
