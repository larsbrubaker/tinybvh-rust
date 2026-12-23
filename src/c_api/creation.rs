// Shared by the two protocol precisions. Validate the layout before
// invoking caller code, including the first storage request.
use super::{fail, Code, Handle, Layout, Tree};
use crate::{
    c_api::{allocation, HandleAllocator},
    BvhContext,
};
use std::sync::Arc;

impl<'a> Handle<'a> {
    /// Accept the integer layout ID used by the C interface.
    pub fn new(raw: i32) -> Result<Self, Code> {
        Self::create(raw, None, None)
    }

    /// Copy the scheduler hooks at creation. Submitted jobs can spawn
    /// descendants, so their hooks must have static lifetimes.
    pub fn new_with_context(raw: i32, ctx: &BvhContext<'static>) -> Result<Self, Code> {
        Self::create(raw, Some(*ctx), None)
    }

    /// Supply handle and TLAS list storage and copy the scheduler hooks.
    /// A rejected layout allocation releases the header before reporting
    /// [Code::OutOfMemory]. Tree nodes and build scratch use separate storage.
    pub fn new_with_allocator<A: HandleAllocator>(
        raw: i32,
        ctx: &BvhContext<'static>,
        allocator: Arc<A>,
    ) -> Result<Self, Code> {
        Self::create(raw, Some(*ctx), Some(allocator))
    }

    fn create(
        raw: i32,
        context: Option<BvhContext<'static>>,
        owner: Option<Arc<dyn allocation::Pool>>,
    ) -> Result<Self, Code> {
        let layout = Layout::from_raw(raw).ok_or_else(|| {
            fail(
                Code::Unsupported,
                &format!("tbvh_create: layout {raw} is not available"),
            )
        })?;
        let (tree, header) = allocation::create(layout, Tree::empty(layout)?, context, owner)?;
        Ok(Self {
            tree,
            blases: None,
            header,
        })
    }
}
