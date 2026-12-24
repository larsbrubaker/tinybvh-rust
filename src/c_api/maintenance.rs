use super::{
    fail, validate_indices, Code, Handle, Input, ProtocolCpu, ProtocolGeometry, ProtocolIndex,
    Tree, Triangle, Vec3,
};
use crate::c_api::{BUILD_DISCARD_INTERMEDIATES, BUILD_THREADED};

fn empty(operation: &str) -> Code {
    fail(Code::NotBuilt, &format!("tbvh_{operation}: not built"))
}

// Fatal errors report the source line of each layout in the pinned header.
fn discarded<const M: usize>(_: &ProtocolCpu<'_, M>) -> Code
where
    dyn crate::c_api::allocation::Pool: crate::c_api::allocation::Provide<super::WideNode<M>>,
{
    let line = if M == 4 { 7459 } else { 7845 };
    fail(Code::Fatal, &format!(
        "Fatal error in cpp-reference/tiny_bvh_base.h, line {line}:\nBVH{M}_CPU::Optimize( .. ), no BVH{M} to optimize (discarded, or loaded from file).\n"
    ))
}

impl<'a> Handle<'a> {
    /// Reinsert subtrees with the C interface's batch size of eight.
    /// Zero selects the configured iteration count. As in the reference,
    /// optimizing a discarded CPU tree permanently invalidates the handle.
    pub fn optimize(&mut self, iterations: u32) -> Result<(), Code> {
        self.ensure_valid("tbvh_optimize")?;
        let iterations = if iterations == 0 {
            self.header.settings.optimize_iterations
        } else {
            iterations
        };
        edit_tree!(
            &mut *self.tree,
            slot => {
                let tree = slot.tree_mut().ok_or_else(|| empty("optimize"))?;
                if tree.is_tlas() {
                    return Err(fail(Code::Unsupported, "tbvh_optimize: not for a TLAS"));
                }
                let threads = self.header.settings.to_build_settings()?.threads;
                tree.optimize_handle(iterations, threads, &mut self.header)?;
            },
            cpu => {
                if cpu.intermediates().is_none() {
                    self.header.broken = true;
                    return Err(discarded(cpu));
                }
                if self.header.has_allocator(){
                    return cpu.edit_supplied(None,iterations,&mut self.header);
                }
                let cpu = cpu.native_mut();
                cpu.optimize_in(iterations, 8, Some(&self.header.context.unwrap_or_default())).map_err(|e| {
                    self.header.broken = true;
                    crate::c_api::conversion_error(e)
                })?;
                if self.header.settings.flags & BUILD_DISCARD_INTERMEDIATES != 0 {
                    cpu.discard_source();
                }
            },
            return Err(empty("optimize")),
            device => {
                let result = device.optimize(iterations, &mut self.header);
                self.header.broken = matches!(result, Err(Code::Fatal | Code::OutOfMemory));
                return result
            }
        );
        Ok(())
    }

    /// Refit with replacement positions. Rust callers pass new slices in
    /// place of the C caller mutating the original vertex allocation.
    pub fn refit(&mut self, mesh: &'a [Triangle]) -> Result<(), Code> {
        self.check_refit(mesh.len())?;
        self.update(Input::Mesh(mesh))
    }

    /// Refit indexed triangles. All indices are checked before any edit.
    pub fn refit_indexed(
        &mut self,
        vertices: &'a [Vec3],
        faces: &'a [[ProtocolIndex; 3]],
    ) -> Result<(), Code> {
        self.check_refit(faces.len())?;
        validate_indices(vertices.len(), faces, "tbvh_refit")?;
        self.update(Input::Indexed(vertices, faces))
    }

    /// Refit interleaved vertex records, optionally indexed.
    pub fn refit_strided(&mut self, g: ProtocolGeometry<'a>) -> Result<(), Code> {
        self.ensure_valid("tbvh_refit")?;
        let (input, count) = Self::strided_input(g, "tbvh_refit")?;
        self.check_refit(count)?;
        self.update(input)
    }

    fn check_refit(&self, count: usize) -> Result<(), Code> {
        self.ensure_valid("tbvh_refit")?;
        let not_refittable = || {
            fail(
                Code::NotRefittable,
                "tbvh_refit: built with spatial splits or presplitting",
            )
        };
        let binary = edit_tree!(
            &*self.tree,
            slot => slot.tree().ok_or_else(|| empty("refit"))?,
            cpu => {
                if !cpu.packed().is_refittable() {
                    return Err(not_refittable());
                }
                cpu.intermediates().ok_or_else(|| fail(
                    Code::NotRefittable,
                    "tbvh_refit: the intermediate BVH was discarded or never built over triangles",
                ))?.0
            },
            return Err(empty("refit")),
            _device => return Err(fail(Code::Unsupported, "tbvh_refit: this layout cannot be refitted"))
        );
        if !binary.is_refittable() {
            return Err(not_refittable());
        }
        if binary.is_tlas() {
            return Err(fail(
                Code::Unsupported,
                "tbvh_refit: rebuild a TLAS instead",
            ));
        }
        if matches!(&*self.tree, Tree::Binary(slot) if !slot.has_vertices()) {
            return Err(fail(
                Code::NotRefittable,
                "tbvh_refit: the intermediate BVH was discarded or never built over triangles",
            ));
        }
        if count != binary.source_count() {
            return Err(fail(
                Code::InvalidArgument,
                "tbvh_refit: primitive count changed",
            ));
        }
        Ok(())
    }

    fn update(&mut self, input: Input<'a>) -> Result<(), Code> {
        edit_tree!(
            &mut *self.tree,
            slot => {
                let threads = usize::from(self.header.settings.flags & BUILD_THREADED == 0);
                slot.refit_vertices(|b| {
                    let threads = if let Some(ctx) = &self.header.context {
                        // BVH::Refit compacts an unordered source, then
                        // performs the reverse sweep on the caller.
                        if !b.has_ordered_nodes() {
                            b.compact_with_context(threads != 1, ctx);
                        }
                        1
                    } else {
                        threads
                    };
                    match input {
                        Input::Mesh(t) => b.refit_with_threads(t, threads),
                        Input::Indexed(v, f) => b.refit_indexed_with_threads(v, f, threads),
                        Input::Strided(v, f) => b.refit_strided_with_threads(v, f, threads),
                    }
                });
            },
            b => {
                if self.header.has_allocator(){
                    return b.edit_supplied(Some(input),0,&mut self.header);
                }
                let b = b.native_mut();
                let ctx = self.header.context.unwrap_or_default();
                match input {
                    Input::Mesh(t) => b.refit_in(t, Some(&ctx)),
                    Input::Indexed(v, f) => b.refit_indexed_in(v, f, Some(&ctx)),
                    Input::Strided(v, f) => b.refit_strided_in(v, f, Some(&ctx)),
                }.map_err(|e| {
                    self.header.broken = true;
                    crate::c_api::conversion_error(e)
                })?;
                if self.header.settings.flags & BUILD_DISCARD_INTERMEDIATES != 0 {
                    b.discard_source();
                }
            },
            unreachable!("checked refit source"),
            _device => unreachable!("checked refit layout")
        );
        Ok(())
    }
}
