//! Fields used by GetShadingData in tiny_bvh_gltf.cpp.
use super::{invalid, math::*, texel, texture::Texture};
use std::{fs, io, path::Path};

#[derive(Default)]
pub struct Material {
    pub name: String,
    pub color: V,
    pub diffuse: Option<Texture>,
    pub normals: Option<Texture>,
}

#[derive(Default)]
struct Maps<'a> {
    diffuse: Option<&'a str>,
    normal: Option<&'a str>,
    bump: Option<&'a str>,
    height: Option<f32>,
}

fn number(word: &str) -> io::Result<f32> {
    word.parse::<f32>()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or_else(invalid)
}

impl Material {
    pub fn read(dir: &Path, filename: &str, materials: &mut Vec<Self>) -> io::Result<()> {
        let text = fs::read_to_string(dir.join(filename))?;
        let mut current = Self::default();
        let mut maps = Maps::default();
        for line in text.lines() {
            let data = line.split('#').next().unwrap().trim();
            let Some((key, arg)) = data.split_once(char::is_whitespace) else {
                continue;
            };
            let arg = arg.trim();
            match key {
                "newmtl" => {
                    if !current.name.is_empty() {
                        materials.push(current.finish(dir, maps)?);
                    }
                    current = Self {
                        name: arg.to_owned(),
                        ..Self::default()
                    };
                    maps = Maps::default();
                }
                "Kd" => {
                    let mut values = arg.split_whitespace();
                    for c in &mut current.color {
                        *c = number(values.next().ok_or_else(invalid)?)?;
                    }
                }
                "map_Kd" => maps.diffuse = Some(arg),
                "norm" => maps.normal = Some(arg),
                "bump" | "map_Bump" | "map_bump" => maps.bump = Some(arg),
                "bump_height" => maps.height = Some(number(arg)?),
                // The example ignores dissolve and other lighting properties.
                _ => {}
            }
        }
        if !current.name.is_empty() {
            materials.push(current.finish(dir, maps)?);
        }
        Ok(())
    }

    fn finish(mut self, dir: &Path, maps: Maps<'_>) -> io::Result<Self> {
        if let Some(file) = maps.diffuse {
            self.diffuse = Some(Texture::load(&dir.join(file))?);
            self.color = [1.; 3];
        }
        if let Some(file) = maps.normal {
            self.normals = Some(Texture::load(&dir.join(file))?);
        } else if let Some(file) = maps.bump {
            let mut tex = Texture::load(&dir.join(file))?;
            tex.bump(maps.height.unwrap_or(1.));
            self.normals = Some(tex);
        }
        Ok(self)
    }

    pub fn sample(&self, uv: [f32; 2], basis: [V; 3]) -> (V, bool, V) {
        let [u, v] = uv.map(|x| x - x.floor());
        let pixel = |tex: &Texture| {
            let x = (u * tex.width as f32) as usize;
            let y = (v * tex.height as f32) as usize;
            // Wrapping a tiny negative coordinate can round to 1. The pin
            // uses a flat address, which can land in the next row or mip.
            // Use black only if that read would exceed the allocation.
            let index = texel::offset(x, y, tex.width, tex.pixels.len());
            let [b, g, r, _] = index
                .and_then(|i| tex.pixels.get(i))
                .copied()
                .unwrap_or_default();
            [b, g, r]
        };
        let (color, opaque) = if let Some(diffuse) = &self.diffuse {
            let p @ [b, g, r] = pixel(diffuse);
            (p.map(|x| x as f32 * (1. / 256.)), texel::opaque(b, g, r))
        } else {
            (self.color, true)
        };
        let [t, b, n] = basis;
        let normal = if let Some(map) = &self.normals {
            let [x, y, z] = pixel(map).map(|x| x as f32 * (1. / 128.) - 1.);
            add(add(mul(t, x), mul(b, y)), mul(n, z))
        } else {
            n
        };
        (color, opaque, normal)
    }
}
