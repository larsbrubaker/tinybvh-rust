use super::{fail, Code, SingleHandle};
use crate::{Triangle, Vec3, VertexSlice};

impl<'a> SingleHandle<'a> {
    pub(super) fn strided_input(
        g: SingleGeometry<'a>,
        op: &str,
    ) -> Result<(Input<'a>, usize), Code> {
        let Some(bytes) = g.vertices else {
            return Err(fail(Code::InvalidArgument, &format!("{op}: no geometry")));
        };
        if [g.vertex_count, g.prim_count, g.vertex_stride]
            .into_iter()
            .any(|v| u32::try_from(v).is_err())
        {
            return Err(fail(
                Code::InvalidArgument,
                &format!("{op}: geometry field exceeds u32"),
            ));
        }
        let stride = if g.vertex_stride == 0 {
            16
        } else {
            g.vertex_stride
        };
        if bytes.as_ptr().align_offset(16) != 0 {
            return Err(fail(
                Code::InvalidArgument,
                &format!("{op}: vertices must be 16-byte aligned"),
            ));
        }
        if stride < 16 || !stride.is_multiple_of(16) {
            return Err(fail(
                Code::InvalidArgument,
                &format!("{op}: vertex_stride must be a multiple of 16, at least 16"),
            ));
        }
        let (count, faces) = if let Some(indices) = g.indices {
            let faces = indices.get(..g.prim_count).ok_or_else(|| {
                fail(
                    Code::InvalidArgument,
                    &format!("{op}: index buffer too short"),
                )
            })?;
            validate_indices(g.vertex_count, faces, op)?;
            (g.vertex_count, Some(faces))
        } else {
            if g.vertex_count < 3 {
                return Err(fail(
                    Code::InvalidArgument,
                    &format!("{op}: fewer than 3 vertices"),
                ));
            }
            let n = g.vertex_count / 3;
            if g.prim_count > n {
                return Err(fail(
                    Code::InvalidArgument,
                    &format!("{op}: prim_count exceeds vertex_count / 3"),
                ));
            }
            (3 * if g.prim_count == 0 { n } else { g.prim_count }, None)
        };
        let vertices = VertexSlice::new(bytes, count, stride).ok_or_else(|| {
            fail(
                Code::InvalidArgument,
                &format!("{op}: vertex buffer too short"),
            )
        })?;
        Ok((
            Input::Strided(vertices, faces),
            faces.map_or(count / 3, |f| f.len()),
        ))
    }
}

pub(super) enum Input<'a> {
    Strided(VertexSlice<'a>, Option<&'a [[u32; 3]]>),
    Mesh(&'a [Triangle]),
    Indexed(&'a [Vec3], &'a [[u32; 3]]),
}

/// Borrowed equivalent of tbvh_geometry. Rust checks both slice lengths
/// before use, including when the supplied counts would overflow byte offsets.
#[derive(Clone, Copy, Default, Debug)]
pub struct SingleGeometry<'a> {
    pub vertices: Option<&'a [u8]>,
    pub vertex_count: usize,
    pub vertex_stride: usize,
    pub indices: Option<&'a [[u32; 3]]>,
    pub prim_count: usize,
}

pub(super) fn validate_indices(count: usize, faces: &[[u32; 3]], op: &str) -> Result<(), Code> {
    if faces.is_empty() || count == 0 {
        return Err(fail(
            Code::InvalidArgument,
            &format!("{op}: indexed geometry needs prim_count and vertex_count"),
        ));
    }
    let count = u32::try_from(count).map_err(|_| {
        fail(
            Code::InvalidArgument,
            &format!("{op}: vertex_count exceeds u32"),
        )
    })?;
    let ids = faces.as_flattened();
    let i = super::super::index_check::valid_prefix_single(ids, count);
    if let Some(v) = ids.get(i) {
        return Err(fail(
            Code::InvalidArgument,
            &format!("{op}: index {i} ({v}) out of range"),
        ));
    }
    Ok(())
}
