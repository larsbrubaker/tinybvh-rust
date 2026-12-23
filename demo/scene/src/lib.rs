#![forbid(unsafe_code)]
//! Static, indexed glTF path shared by the TinyScene examples.
pub mod host;
mod math;
pub mod mixed;
mod opacity;
use image::RgbaImage;
use math::*;
use std::{array::from_fn, path::Path};
use tinybvh_rust::{CpuBvh, Instance, Triangle};
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub struct Scene {
    pub meshes: Vec<Mesh>,
    pub materials: Vec<Material>,
    pub textures: Vec<RgbaImage>,
    pub placements: Vec<(usize, Matrix)>,
}
pub struct Material {
    pub color: Option<usize>,
    pub normal: Option<usize>,
}
#[derive(Default)]
pub struct Mesh {
    pub positions: Vec<Triangle>,
    pub shading: Vec<Shading>,
    pub maps: Vec<u32>,
}
pub struct Shading {
    pub material: usize,
    pub normals: [V; 3],
    pub uv: [[f32; 2]; 3],
    pub basis: [V; 3],
}
impl Shading {
    fn pixel(&self, texture: &RgbaImage, u: f32, v: f32) -> [u8; 4] {
        let coord = |k: usize, n: u32| {
            let t = u * self.uv[1][k] + v * self.uv[2][k] + (1. - u - v) * self.uv[0][k];
            (((t - t.floor()) * n as f32) as u32).min(n - 1)
        };
        texture
            .get_pixel(coord(0, texture.width()), coord(1, texture.height()))
            .0
    }
}
impl Scene {
    /// Read a trusted, static TinyScene fixture with external buffer and image files.
    pub fn load(path: &Path, world: Matrix, opacity_root: Option<&str>) -> Result<Self> {
        let base = path.parent().ok_or("missing base path")?;
        Self::decode(&std::fs::read(path)?, world, opacity_root, |uri| {
            Ok(std::fs::read(base.join(uri))?)
        })
    }
    pub fn decode(
        bytes: &[u8],
        world: Matrix,
        opacity_root: Option<&str>,
        mut read: impl FnMut(&str) -> Result<Vec<u8>>,
    ) -> Result<Self> {
        let doc = gltf::Gltf::from_slice(bytes)?;
        let mut buffers = Vec::new();
        for buf in doc.buffers() {
            let gltf::buffer::Source::Uri(uri) = buf.source() else {
                return Err("expected external buffer".into());
            };
            buffers.push(read(uri)?);
        }
        let mut textures = Vec::new();
        for t in doc.textures() {
            let gltf::image::Source::Uri { uri, .. } = t.source().source() else {
                return Err("expected external image".into());
            };
            textures.push(image::load_from_memory(&read(uri)?)?.into_rgba8());
        }
        let materials = doc
            .materials()
            .map(|m| Material {
                color: m
                    .pbr_metallic_roughness()
                    .base_color_texture()
                    .map(|t| t.texture().index()),
                normal: m.normal_texture().map(|t| t.texture().index()),
            })
            .collect();
        let mut meshes = Vec::new();
        for source in doc.meshes() {
            let mut mesh = Mesh::default();
            for p in source.primitives() {
                if p.mode() != gltf::mesh::Mode::Triangles {
                    return Err("expected triangles".into());
                }
                let reader = p.reader(|b| Some(&buffers[b.index()]));
                let material = p.material().index().ok_or("missing material")?;
                let positions: Vec<_> = reader
                    .read_positions()
                    .ok_or("missing positions")?
                    .collect();
                let normals: Vec<_> = reader.read_normals().ok_or("missing normals")?.collect();
                let tex: Vec<_> = reader
                    .read_tex_coords(0)
                    .ok_or("missing UVs")?
                    .into_f32()
                    .collect();
                let indices: Vec<_> = reader
                    .read_indices()
                    .ok_or("missing indices")?
                    .into_u32()
                    .collect();
                let (faces, tail) = indices.as_chunks::<3>();
                if !tail.is_empty() {
                    return Err("incomplete triangle".into());
                }
                for face in faces {
                    let ix = face.map(|i| i as usize);
                    if ix
                        .iter()
                        .any(|&i| i >= positions.len().min(normals.len()).min(tex.len()))
                    {
                        return Err("index outside attributes".into());
                    }
                    let tri = ix.map(|i| positions[i]);
                    let uv = ix.map(|i| tex[i]);
                    mesh.positions.push(tri);
                    mesh.shading.push(Shading {
                        material,
                        normals: ix.map(|i| normals[i]),
                        uv,
                        basis: basis(tri, uv),
                    });
                }
            }
            meshes.push(mesh);
        }
        let mut scene = Self {
            textures,
            materials,
            meshes,
            placements: Vec::new(),
        };
        for node in doc.default_scene().ok_or("missing default scene")?.nodes() {
            scene.place(node, world, opacity_root, false);
        }
        Ok(scene)
    }
    fn place(&mut self, node: gltf::Node<'_>, parent: Matrix, root: Option<&str>, inherited: bool) {
        let m = node.transform().matrix();
        let world = compose(parent, from_fn(|i| m[i % 4][i / 4]));
        let masked = inherited || root.is_some() && node.name() == root;
        for child in node.children() {
            self.place(child, world, root, masked)
        }
        if let Some(mesh) = node.mesh() {
            let id = mesh.index();
            self.placements.push((id, world));
            if masked && self.meshes[id].maps.is_empty() {
                self.meshes[id].maps = self.opacity_maps(id);
            }
        }
    }
    pub fn build(&self) -> Vec<CpuBvh<'_, 4>> {
        self.meshes
            .iter()
            .map(|mesh| {
                let mut tree = CpuBvh::<4>::build_hq(&mesh.positions, 0);
                if !mesh.maps.is_empty() {
                    tree.set_opacity_micro_maps(&mesh.maps, 32)
                }
                tree
            })
            .collect()
    }
    pub fn instances<'a>(&self, trees: &'a [CpuBvh<'a, 4>]) -> Vec<Instance<'a>> {
        self.placements
            .iter()
            .map(|&(id, m)| Instance::from_cpu4(&trees[id], m))
            .collect()
    }
    fn opacity_maps(&self, id: usize) -> Vec<u32> {
        // TinyScene samples a 4x4 subgrid per cell. All coordinates are exact
        // multiples of 1/256 at N=32. Keep the sample order and alpha threshold.
        let mut samples = Vec::new();
        for y in 0..128 {
            for x in 0..127 - y {
                let u = (2 * x + 1) as f32 / 256.;
                let v = (2 * y + 1) as f32 / 256.;
                let bit = opacity::sample_bit(x, y);
                samples.push((u, v, bit / 32, 1u32 << (bit % 32)));
            }
        }
        let tris = &self.meshes[id].shading;
        let mut words = vec![0; 32 * tris.len()];
        let fill = |faces: &[Shading], output: &mut [u32]| {
            let samples = &samples;
            for (face, map) in faces.iter().zip(output.as_chunks_mut::<32>().0) {
                if let Some(tex) = self.materials[face.material].color {
                    for &(u, v, word, mask) in samples {
                        if face.pixel(&self.textures[tex], u, v)[3] > 2 {
                            map[word] |= mask
                        }
                    }
                } else {
                    map.fill(u32::MAX)
                }
            }
        };
        chunks(
            tris.len(),
            &mut words,
            32,
            |start, out| fill(&tris[start..], out),
            worker_count(),
        );
        words
    }
}

pub fn worker_count() -> usize {
    if cfg!(target_arch = "wasm32") {
        1
    } else {
        std::thread::available_parallelism().map_or(1, usize::from)
    }
}
fn chunks(
    count: usize,
    out: &mut [u32],
    stride: usize,
    f: impl Fn(usize, &mut [u32]) + Sync,
    workers: usize,
) {
    if workers <= 1 || count <= 1 || cfg!(target_arch = "wasm32") {
        return f(0, out);
    }
    let size = count.div_ceil(workers);
    std::thread::scope(|scope| {
        let f = &f;
        for (i, slice) in out.chunks_mut(size * stride).enumerate() {
            scope.spawn(move || f(i * size, slice));
        }
    });
}
pub mod foliage;
pub mod portable;
