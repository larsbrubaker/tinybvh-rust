// A file load must outlive the read buffer. Keep the input records, not
// pointers into that buffer. Copies of an editable tree can share records
// until one of them refits with new geometry.
use super::{Faces, Geometry, VertexSlice};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(in super::super) enum Storage<'a> {
    Borrowed(Geometry<'a>),
    // Keep the caller-supplied placement allocation when sharing a TLAS.
    Instances(Arc<Vec<super::super::Instance<'a>>>),
    Embedded {
        vertices: Arc<[u8]>,
        faces: Option<Arc<[u8]>>,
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
        let Geometry::Strided(v, indices) = g else {
            return None;
        };
        let faces = match indices {
            None => None,
            Some(Faces::Bytes(data)) => Some(Arc::from(data)),
            Some(Faces::Native(_)) => return None,
        };
        Some(Self::Embedded {
            vertices: Arc::from(v.bytes),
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
    pub(in super::super) fn without_indices(&self) -> Option<Self> {
        match self {
            Self::Instances(_) => None,
            Self::Borrowed(g) => Some(
                match *g {
                    Geometry::Soup(_) | Geometry::Triples(..) => *g,
                    Geometry::Indexed(v, f) if v.len() / 3 >= f.len() => {
                        Geometry::Triples(v, f.len())
                    }
                    Geometry::Strided(mut v, f) => {
                        if let Some(f) = f {
                            if v.triangles < f.len() {
                                return None;
                            }
                            v.triangles = f.len();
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
                let n = self.view().count();
                if *triangles < n {
                    return None;
                }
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
