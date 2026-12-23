//! TinyScene LoadGeometryFromOBJ for triangulated meshes with MTL references.
use super::{invalid, material::Material, math::*};
#[path = "obj_index.rs"]
mod obj_index;
use std::{fs, io, path::Path};
use tinybvh_rust::Triangle;

pub struct Mesh {
    pub positions: Vec<Triangle>,
    pub materials: Vec<Material>,
    pub faces: Vec<Face>,
}

// The renderer uses the normals. The oracle also checks the interpolation
// limits and the texture basis before any material is applied.
pub struct Face {
    pub material: Option<usize>,
    pub normal: V,
    pub corners: [V; 3],
    pub uv: [[f32; 2]; 3],
    pub tangent: V,
    pub bitangent: V,
    pub alpha: V,
}

fn vector<const N: usize>(fields: &mut std::str::SplitWhitespace<'_>) -> io::Result<[f32; N]> {
    let mut v = [0f32; N];
    for x in &mut v {
        *x = fields
            .next()
            .ok_or_else(invalid)?
            .parse()
            .map_err(|_| invalid())?;
        if !x.is_finite() {
            return Err(invalid());
        }
    }
    Ok(v)
}

fn index(text: &str, count: usize) -> io::Result<usize> {
    let value: isize = text.parse().map_err(|_| invalid())?;
    obj_index::resolve(value, count).ok_or_else(invalid)
}

fn basis(e1: V, e2: V, normal: V, uv: [[f32; 2]; 3]) -> (V, V) {
    let [x, y] = [uv[1][0] - uv[0][0], uv[1][1] - uv[0][1]];
    let [u, v] = [uv[2][0] - uv[0][0], uv[2][1] - uv[0][1]];
    if x * x + y * y == 0. || u * u + v * v == 0. {
        let t = norm(e1);
        (t, norm(cross(normal, t)))
    } else {
        (
            norm(sub(mul(e1, v), mul(e2, y))),
            norm(sub(mul(e2, x), mul(e1, u))),
        )
    }
}

impl Mesh {
    pub fn parse(obj: &str) -> io::Result<Self> {
        Self::parse_at(obj, None, false)
    }
    pub fn load(path: &Path, cache_textures: bool) -> io::Result<Self> {
        Self::parse_at(&fs::read_to_string(path)?, path.parent(), cache_textures)
    }
    fn parse_at(obj: &str, dir: Option<&Path>, cache_textures: bool) -> io::Result<Self> {
        let mut materials = Vec::new();
        let mut material = None;
        let mut points = Vec::new();
        let mut tex = Vec::new();
        let mut normals = Vec::new();
        let mut limits = Vec::<f32>::new();
        let mut positions = Vec::new();
        let mut faces = Vec::new();
        let mut authored = Vec::new();
        for line in obj.lines() {
            let mut fields = line.split('#').next().unwrap().split_whitespace();
            match fields.next() {
                None | Some("g" | "o" | "s") => continue,
                Some("mtllib") => {
                    let name = fields.next().ok_or_else(invalid)?;
                    Material::read(
                        dir.ok_or_else(invalid)?,
                        name,
                        &mut materials,
                        cache_textures,
                    )?;
                }
                Some("usemtl") => {
                    let name = fields.next().ok_or_else(invalid)?;
                    material = materials.iter().position(|m| m.name == name);
                }
                Some("v") => points.push(vector::<3>(&mut fields)?),
                Some("vt") => tex.push(vector::<2>(&mut fields)?),
                Some("vn") => {
                    normals.push(vector::<3>(&mut fields)?);
                    limits.push(1.);
                }
                Some("f") => {
                    let mut raw = [[0.; 3]; 3];
                    let mut uv = [[0.; 2]; 3];
                    let mut ids = [0; 3];
                    let mut format = (false, false);
                    for i in 0..3 {
                        let mut parts = fields.next().ok_or_else(invalid)?.split('/');
                        raw[i] = points[index(parts.next().unwrap(), points.len())?];
                        let vt = parts.next();
                        let vn = parts.next();
                        let has_uv = vt.is_some_and(|s| !s.is_empty());
                        let layout = (has_uv, vn.is_some());
                        if parts.next().is_some()
                            || (i > 0 && layout != format)
                            || (vt == Some("") && vn.is_none())
                        {
                            return Err(invalid());
                        }
                        format = layout;
                        if let Some(s) = vt.filter(|s| !s.is_empty()) {
                            uv[i] = tex[index(s, tex.len())?];
                        }
                        if let Some(s) = vn {
                            ids[i] = index(s, normals.len())?;
                        }
                    }
                    // The identity transform still adds a zero translation.
                    let t = raw.map(|p| add(p, [0.; 3]));
                    let e1 = sub(t[1], t[0]);
                    let e2 = sub(t[2], t[0]);
                    let mut normal = norm(cross(e1, e2));
                    let mut corners = [normal; 3];
                    if format.1 {
                        corners = ids.map(|i| normals[i]);
                        // The limit pass flips only if all three normals
                        // disagree. The stored face uses just corner zero.
                        let mut n = norm(cross(sub(raw[1], raw[0]), sub(raw[2], raw[0])));
                        if corners.iter().all(|&v| dot(n, v) < 0.) {
                            n = mul(n, -1.);
                        }
                        for id in ids {
                            limits[id] = limits[id].min(0.7f32.max(dot(normals[id], n)));
                        }
                        authored.push((faces.len(), ids));
                        if dot(normal, corners[0]) < 0. {
                            normal = mul(normal, -1.);
                        }
                    }
                    let (tangent, bitangent) = basis(e1, e2, normal, uv);
                    positions.push(t);
                    faces.push(Face {
                        material,
                        normal,
                        corners,
                        uv,
                        tangent,
                        bitangent,
                        alpha: [0.; 3],
                    });
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "expected triangulated OBJ with MTL references",
                    ))
                }
            }
            if fields.next().is_some() {
                return Err(invalid());
            }
        }
        if positions.is_empty() {
            return Err(invalid());
        }
        for value in &mut limits {
            let d = 1. - *value;
            *value = value.acos() * (1. + 0.03632 * d * d);
        }
        for (face, ids) in authored {
            faces[face].alpha = ids.map(|i| limits[i]);
        }
        Ok(Self {
            positions,
            faces,
            materials,
        })
    }
}
