use super::{
    fail, BvhSlot, Code, CpuBvh, DynamicCpuBvh, Handle, Input, ProtocolGeometry, Settings, Tree,
    LOAD_OP,
};
use crate::c_api::{
    allocation::{Header, Storage},
    fail_parts,
};
use crate::CpuKernel;
use std::path::Path;

enum Source<'a, 'b> {
    Borrowed(&'a [u8]),
    File(&'b [u8]),
}

impl Source<'_, '_> {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Borrowed(bytes) => bytes,
            Self::File(bytes) => bytes,
        }
    }
}

fn load_error(name: &[u8], packed: bool) -> Code {
    let reason = if packed {
        "is missing, or is not a file of this layout or a BVH file with geometry, for this version"
    } else {
        "is missing, or does not match this layout, version or geometry"
    };
    load_diagnostic(name, reason)
}

fn load_diagnostic(name: &[u8], reason: &str) -> Code {
    fail_parts(
        Code::Io,
        &[LOAD_OP.as_bytes(), b": '", name, b"' ", reason.as_bytes()],
    )
}

impl<'a> Handle<'a> {
    /// Serialize a native cache. Binary caches include vertex and index records.
    /// Process addresses and unused bytes in the C object image are sanitized.
    pub fn save_bytes(&self) -> Result<Vec<u8>, Code> {
        self.ensure_valid("tbvh_save")?;
        let mut out = Vec::new();
        let empty = || fail(Code::NotBuilt, "tbvh_save: not built");
        edit_tree!(
            &*self.tree,
            slot => {
                let b = slot.tree().ok_or_else(empty)?;
                if b.is_tlas() || slot.callbacks.is_some() {
                    return Err(fail(
                        Code::Unsupported,
                        "tbvh_save: a TLAS or custom geometry cannot be saved",
                    ));
                }
                b.save_with_faces(&mut out, true, slot.cache_faces)
                    .map_err(|_| fail(Code::Io, "tbvh_save: cannot encode binary cache"))?;
            },
            cpu => {
                cpu.packed()
                    .save(&mut out)
                    .map_err(|_| fail(Code::Io, "tbvh_save: cannot encode packed cache"))?;
            },
            return Err(empty()),
            device => device.save_upload(&mut out)?
        );
        self.header.settings.write_cache(&mut out, self.layout());
        Ok(out)
    }

    /// Write a cache to disk, reporting a failed open or incomplete write.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), Code> {
        let bytes = self.save_bytes()?;
        let path = path.as_ref();
        std::fs::write(path, bytes).map_err(|_| {
            fail_parts(
                Code::Io,
                &[
                    b"tbvh_save: cannot write '",
                    path.as_os_str().as_encoded_bytes(),
                    b"'",
                ],
            )
        })
    }

    /// Load a file. Without external geometry the binary tree owns the
    /// embedded records. Packed loads retain only traversal blocks.
    pub fn load(
        &mut self,
        path: impl AsRef<Path>,
        geometry: Option<ProtocolGeometry<'a>>,
    ) -> Result<(), Code> {
        let supplied = self.cache_geometry(geometry)?;
        let path = path.as_ref();
        let name = path.as_os_str().as_encoded_bytes();
        let data = if let (Some(_), Some(g)) = (&supplied, geometry) {
            let expected = (geometry_count(g), g.indices.is_some());
            std::fs::File::open(path).and_then(|f| BvhSlot::read_external_prefix(f, expected))
        } else {
            std::fs::read(path)
        }
        .map_err(|_| load_error(name, !matches!(*self.tree, Tree::Binary(_))))?;
        self.load_image(name, Source::File(&data), supplied, geometry)
    }

    /// Load an in-memory image. Binary trees can borrow embedded records
    /// directly. The name appears only in diagnostics.
    pub fn load_bytes(
        &mut self,
        name: &str,
        bytes: &'a [u8],
        geometry: Option<ProtocolGeometry<'a>>,
    ) -> Result<(), Code> {
        let supplied = self.cache_geometry(geometry)?;
        self.load_image(name.as_bytes(), Source::Borrowed(bytes), supplied, geometry)
    }

    fn cache_geometry(
        &self,
        geometry: Option<ProtocolGeometry<'a>>,
    ) -> Result<Option<Input<'a>>, Code> {
        self.ensure_valid(LOAD_OP)?;
        if self.layout() == crate::c_api::Layout::Dobb {
            return Err(fail(
                Code::Unsupported,
                "tbvh_load: this layout cannot be loaded",
            ));
        }
        if matches!(*self.tree, Tree::Binary(_)) {
            if let Some(g) = geometry {
                return Self::strided_input(g, LOAD_OP).map(|(input, _)| Some(input));
            }
        }
        Ok(None)
    }

    fn load_image(
        &mut self,
        name: &[u8],
        source: Source<'a, '_>,
        supplied: Option<Input<'a>>,
        geometry: Option<ProtocolGeometry<'a>>,
    ) -> Result<(), Code> {
        let ctx = self.header.context.unwrap_or_default();
        let packed = !matches!(*self.tree, Tree::Binary(_));
        let settings = Settings::from_cache(source.bytes(), self.layout())
            .ok_or_else(|| load_error(name, packed))?;
        let kernel = self.header.kernel;
        edit_tree!(
            &mut *self.tree,
            slot => {
                if self.header.has_allocator() {
                    let loaded = slot.load_handle(source.bytes(), supplied, &self.header)
                        .map_err(|e| cache_failure(e, name, false, &mut self.header))?;
                    self.header.settings = settings;
                    return if loaded { Ok(()) } else { Err(load_error(name, false)) };
                }
                // Decode into a fresh slot to distinguish failures before
                // release from failures which install an empty receiver.
                let mut next = BvhSlot::default();
                let result = match supplied {
                    Some(Input::Strided(vertices, faces)) => {
                        next.reload_strided(source.bytes(), vertices, faces)
                    }
                    Some(_) => unreachable!("cache geometry is a vertex slice"),
                    None => match source {
                        Source::Borrowed(bytes) => next.reload(bytes),
                        Source::File(bytes) => next.reload_owned(bytes),
                    },
                };
                if result.is_ok() || next.cleared_bounds().is_some() {
                    slot.replace_cache(next);
                    self.header.settings = settings;
                }
                result.map_err(|_| load_error(name, false))
            },
            dest => {
                let (cpu, count) = decode_packed(
                    name, source.bytes(), geometry, kernel, &ctx, &mut self.header,
                )?;
                *dest = Some(cpu);
                self.header.packed_prim_count = count as u64;
                self.header.settings = settings;
                Ok(())
            },
            device => {
                let next = device.load_upload(source.bytes(), kernel, &ctx, &self.header)
                    .map_err(|e| conversion_failed(e, name, &mut self.header))?;
                check_count(name, next.info().prim_count as usize, geometry)?;
                *device = next;
                self.header.settings = settings;
                Ok(())
            }
        )
    }
}

fn cache_failure(
    e: std::io::Error,
    name: &[u8],
    packed: bool,
    header: &mut Storage<Header>,
) -> Code {
    if e.kind() == std::io::ErrorKind::OutOfMemory {
        header.allocation_failed()
    } else {
        load_error(name, packed)
    }
}

fn conversion_failed(
    e: crate::packed_load::Error,
    name: &[u8],
    header: &mut Storage<Header>,
) -> Code {
    match e {
        crate::packed_load::Error::Io(e) => cache_failure(e, name, true, header),
        crate::packed_load::Error::Depth(depth) => {
            header.broken = true;
            crate::c_api::conversion_error(depth)
        }
    }
}

// A native packed load and a BVH2 conversion both consume the image
// completely. The caller replaces the destination only after count validation.
fn decode_packed<'a, const M: usize>(
    name: &[u8],
    bytes: &[u8],
    geometry: Option<ProtocolGeometry<'_>>,
    kernel: CpuKernel,
    ctx: &crate::BvhContext<'_>,
    header: &mut Storage<Header>,
) -> Result<(DynamicCpuBvh<'a, M>, usize), Code>
where
    dyn crate::c_api::allocation::Pool: crate::c_api::allocation::Provide<super::WideNode<M>>,
{
    let mut cpu = CpuBvh::<M>::load_handle(bytes, ctx, header)
        .map_err(|e| conversion_failed(e, name, header))?;
    let count = cpu.source_count();
    check_count(name, count, geometry)?;
    cpu.set_kernel(kernel);
    Ok((DynamicCpuBvh::from_packed(cpu), count))
}

fn geometry_count(g: ProtocolGeometry<'_>) -> usize {
    if g.prim_count == 0 {
        g.vertex_count / 3
    } else {
        g.prim_count
    }
}

fn check_count(
    name: &[u8],
    count: usize,
    geometry: Option<ProtocolGeometry<'_>>,
) -> Result<(), Code> {
    if let Some(g) = geometry {
        let expected = geometry_count(g);
        if count != expected {
            return Err(load_diagnostic(
                name,
                &format!("holds {count} primitives, the geometry {expected}"),
            ));
        }
    }
    Ok(())
}
