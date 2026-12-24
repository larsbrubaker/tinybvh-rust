// A file load must outlive the read buffer. Keep the input records, not
// pointers into that buffer. Copies of an editable tree can share records
// until one of them refits with new geometry.
use super::{Faces, Geometry, VertexSlice};
use crate::c_api::{
    allocation::{Header, Storage as Buffer},
    HandlePart,
};
use std::sync::Arc;

#[derive(Clone)]
pub(in super::super) enum Records {
    Owned(Arc<[u8]>),
    Supplied(Arc<Buffer<u8>>),
}

impl std::ops::Deref for Records {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Supplied(bytes) => bytes.as_slice(),
        }
    }
}

impl std::fmt::Debug for Records {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Records").field(&self.len()).finish()
    }
}

#[derive(Clone, Debug)]
pub(in super::super) enum Storage<'a> {
    Borrowed(Geometry<'a>),
    // Keep the caller-supplied placement allocation when sharing a TLAS.
    Instances(Arc<Vec<super::super::Instance<'a>>>),
    Embedded {
        vertices: Records,
        faces: Option<Records>,
        count: usize,
        triangles: usize,
        stride: usize,
        embedded: bool,
    },
}

impl<'a> From<Geometry<'a>> for Storage<'a> {
    fn from(g: Geometry<'a>) -> Self {
        Self::Borrowed(g)
    }
}

impl<'a> Storage<'a> {
    pub(in super::super) fn copy_records(g: Geometry<'_>) -> Option<Self> {
        Self::copy_in(g, None)
    }

    pub(in super::super) fn copy_in(
        g: Geometry<'_>,
        header: Option<&Buffer<Header>>,
    ) -> Option<Self> {
        let copy = |data: &[u8], part| {
            let Some(header) = header else {
                return Some(Records::Owned(Arc::from(data)));
            };
            let mut bytes: Buffer<u8> = header.buffer(part)?;
            bytes.vector().extend_from_slice(data);
            Some(Records::Supplied(Arc::new(bytes)))
        };
        let Geometry::Strided(v, indices) = g else {
            return None;
        };
        let vertices = copy(v.bytes, HandlePart::CacheVertices(v.bytes.len()))?;
        let faces = match indices {
            None => None,
            Some(Faces::Bytes(data)) => Some(copy(data, HandlePart::CacheFaces(data.len()))?),
            Some(Faces::Native(_)) => return None,
        };
        Some(Self::Embedded {
            vertices,
            faces,
            count: v.count,
            triangles: v.triangles,
            stride: v.stride,
            embedded: true,
        })
    }

    #[inline]
    pub(in super::super) fn view(&self) -> Geometry<'_> {
        match self {
            Self::Borrowed(g) => *g,
            Self::Instances(instances) => Geometry::Instances(instances),
            Self::Embedded {
                vertices,
                faces,
                count,
                triangles,
                stride,
                embedded,
            } => Geometry::Strided(
                VertexSlice {
                    bytes: vertices,
                    count: *count,
                    triangles: *triangles,
                    stride: *stride,
                    embedded: *embedded,
                },
                faces.as_deref().map(Faces::Bytes),
            ),
        }
    }

    // Fresh verbose conversions retain the vertex records and drop indices.
    // The caller checks that every live ID fits if spare faces were dropped.
    pub(in super::super) fn without_indices(&self) -> Option<Self> {
        match self {
            Self::Instances(_) => None,
            Self::Borrowed(g) => Some(
                match *g {
                    Geometry::Soup(_) | Geometry::Triples(..) => *g,
                    Geometry::Indexed(v, f) => Geometry::Triples(v, f.len().min(v.len() / 3)),
                    Geometry::Strided(mut v, f) => {
                        if let Some(f) = f {
                            v.triangles = v.triangles.min(f.len());
                        }
                        v.embedded = false;
                        Geometry::Strided(v, None)
                    }
                    _ => return None,
                }
                .into(),
            ),
            Self::Embedded {
                vertices,
                count,
                triangles,
                stride,
                ..
            } => {
                let n = self.view().count().min(*triangles);
                Some(Self::Embedded {
                    vertices: vertices.clone(),
                    faces: None,
                    count: *count,
                    triangles: n,
                    stride: *stride,
                    embedded: false,
                })
            }
        }
    }
}
