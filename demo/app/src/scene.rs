use crate::assets::*;
use std::io::Read;
use tinybvh_demo::{
    ascii_frame,
    dragon::Dragons,
    foliage::FoliageView,
    hair::HairView,
    spheres::{
        dobb_view::view::DobbView, pt::view::PathTracer, view::SphereView, voxel::view::VoxelView,
    },
    wavefront::WavefrontView,
    Viewer,
};

pub enum Scene {
    Mesh(Viewer),
    Sphere(Box<SphereView>),
    Ascii(String, usize),
    Path(Box<PathTracer>),
    Voxel(Box<VoxelView>),
    Xray(Box<DobbView>),
    Dragon(Box<Dragons>, Vec<u8>, Vec<u8>),
    Hair(Box<HairView>),
    Tree(Box<FoliageView>, usize),
    Wave(Box<WavefrontView>),
}
pub fn kind(id: &str) -> u8 {
    match id {
        "optimizer" => 8,
        "hair_curly" | "hair_straight" => 7,
        "gpu2" => 6,
        "xray" => 5,
        "voxel" => 4,
        "viewer" | "raybundle" | "pt" | "wavefront" => 3,
        "collide" => 2,
        "custom" | "custom_double" | "instancing" | "instancing_double" | "foliage"
        | "foliage_raw" | "foliage_voxel" => 1,
        _ => 0,
    }
}
impl Scene {
    pub fn load(id: &str, mut f: Files, builder: u8) -> Result<Self, String> {
        let first = || &f[names(id)[0]];
        Ok(match id {
            "flake" => Self::Mesh(Viewer::sphere_flake(builder)),
            "minimal" | "minimal_gpu" | "minimal_amd" | "cw_edges" | "cw_transform" => {
                Self::Mesh(Viewer::minimal())
            }
            "renderer" => {
                let mut stats = [0];
                Self::Ascii(ascii_frame(&mut stats), stats[0] as usize)
            }
            "pt" => {
                let mut scene = PathTracer::new(false);
                for part in PARTS {
                    scene.append(&f.remove(part).unwrap())?;
                }
                scene.build()?;
                Self::Path(Box::new(scene))
            }
            "voxel" => {
                let mut data = vec![];
                flate2::read::GzDecoder::new(first().as_slice())
                    .read_to_end(&mut data)
                    .map_err(|e| e.to_string())?;
                Self::Voxel(Box::new(VoxelView::new(&data)?))
            }
            "xray" => Self::Xray(Box::new(DobbView::new(first())?)),
            "gpu2" => Self::Dragon(
                Box::new(Dragons::new(first())?),
                f.remove("dragon.bin").unwrap(),
                f.remove(NOISE).unwrap(),
            ),
            "hair_curly" | "hair_straight" => Self::Hair(Box::new(HairView::new(first())?)),
            "foliage" | "foliage_raw" | "foliage_voxel" => {
                let mut s = FoliageView::new();
                // Host libm and Wasm can select adjacent texels at projection boundaries.
                if let Some(compressed) = f.remove("sky-uv.bin.gz") {
                    let mut bytes = Vec::new();
                    flate2::read::GzDecoder::new(compressed.as_slice())
                        .read_to_end(&mut bytes)
                        .map_err(|e| e.to_string())?;
                    s.projection(
                        &bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .copied()
                            .map(u32::from_le_bytes)
                            .collect::<Vec<_>>(),
                    )?;
                }
                for &name in &TREE[1..] {
                    s.file(
                        name.trim_start_matches("mangotree/").into(),
                        f.remove(name).unwrap(),
                    );
                }
                let count = s.build(&f[TREE[0]], id != "foliage_raw", id == "foliage_voxel")?;
                Self::Tree(Box::new(s), count)
            }
            "wavefront" => {
                let noise = f.remove(NOISE).unwrap();
                Self::Wave(Box::new(WavefrontView::new(&f[SPONZA], noise)?))
            }
            "optimizer" => Self::Mesh(Viewer::optimizer(first(), 67, false)?),
            "custom" | "custom_double" | "instancing" | "instancing_double" | "collide"
            | "viewer" | "raybundle" => Self::Sphere(Box::new(SphereView::new(
                &f[SPONZA],
                id.ends_with("_double"),
                f.get("bunny.bin").map_or(&[], Vec::as_slice),
                id == "collide",
                false,
                id == "viewer",
                id == "raybundle",
            )?)),
            _ => Self::Mesh(Viewer::new(first(), builder)?),
        })
    }
    pub fn nodes(&self) -> usize {
        match self {
            Self::Mesh(s) => s.nodes(),
            Self::Sphere(s) => s.nodes(),
            Self::Ascii(_, n) | Self::Tree(_, n) => *n,
            Self::Path(s) => s.nodes(),
            Self::Voxel(s) => s.nodes(),
            Self::Xray(s) => s.nodes(),
            Self::Dragon(s, ..) => s.nodes(),
            Self::Hair(s) => s.nodes(),
            Self::Wave(s) => s.nodes(),
        }
    }
    pub fn cpu(&mut self, id: &str, tick: u32) -> Result<(u32, Vec<u8>), String> {
        Ok(match self {
            Self::Sphere(s) => (
                match id {
                    "viewer" => 1600,
                    _ => 800,
                },
                s.render(tick as usize),
            ),
            Self::Path(s) => (800, s.render(tick)),
            Self::Voxel(s) => (800, s.render()),
            Self::Xray(s) => (400, s.render()),
            Self::Dragon(s, ..) => (320, s.preview()),
            Self::Hair(s) => (640, colors(s.trace(640)?.chunks_exact(12).map(|r| r[0]))),
            Self::Tree(s, _) => (800, bytemuck::cast_slice(&s.draw()?).to_vec()),
            Self::Wave(s) => (1280, bytemuck::cast_slice(&s.draw(tick)).to_vec()),
            _ => return Err("No CPU image for this view".into()),
        })
    }
}
pub fn colors(words: impl Iterator<Item = u32>) -> Vec<u8> {
    words
        .flat_map(|w| [(w >> 16) as u8, (w >> 8) as u8, w as u8, 255])
        .collect()
}
