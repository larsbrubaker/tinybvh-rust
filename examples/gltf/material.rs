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

// Match tinyobj::ParseTextureNameAndOption. TinyScene consumes only the
// filename, not the option values. Even nonnumeric words consume slots in
// -o, -s and -t. A line without a filename leaves the previous map intact.
fn texture_name<'a>(mut arg: &'a str, map: &mut Option<&'a str>) {
    while let Some((flag, mut rest)) = arg.split_once([' ', '\t']) {
        let count = match flag {
            "-o" | "-s" | "-t" => 3,
            "-mm" => 2,
            "-blendu" | "-blendv" | "-clamp" | "-boost" | "-bm" | "-type" | "-texres"
            | "-imfchan" | "-colorspace" => 1,
            _ => break,
        };
        for _ in 0..count {
            let Some((_, tail)) = rest.trim_start_matches([' ', '\t']).split_once([' ', '\t'])
            else {
                return;
            };
            rest = tail;
        }
        arg = rest.trim_start_matches([' ', '\t']);
    }
    if !arg.is_empty() {
        *map = Some(arg);
    }
}

impl Material {
    pub fn read(
        dir: &Path,
        filename: &str,
        materials: &mut Vec<Self>,
        cache_textures: bool,
    ) -> io::Result<()> {
        let text = fs::read_to_string(dir.join(filename))?;
        let mut current = Self::default();
        let mut maps = Maps::default();
        for line in text.lines() {
            let data = line.trim();
            let Some((key, arg)) = data.split_once(char::is_whitespace) else {
                continue;
            };
            // The filename extends to end of line, including spaces and '#'.
            let path = arg.trim_start();
            let arg = path.split('#').next().unwrap().trim_end();
            match key {
                "newmtl" => {
                    if !current.name.is_empty() {
                        materials.push(current.finish(dir, maps, cache_textures)?);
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
                "map_Kd" => texture_name(path, &mut maps.diffuse),
                "norm" => texture_name(path, &mut maps.normal),
                "bump" | "map_Bump" | "map_bump" => texture_name(path, &mut maps.bump),
                "bump_height" => maps.height = Some(number(arg)?),
                // The example ignores dissolve and other lighting properties.
                _ => {}
            }
        }
        if !current.name.is_empty() {
            materials.push(current.finish(dir, maps, cache_textures)?);
        }
        Ok(())
    }

    fn finish(mut self, dir: &Path, maps: Maps<'_>, cache_textures: bool) -> io::Result<Self> {
        if let Some(file) = maps.diffuse {
            self.diffuse = Some(Texture::load(&dir.join(file), cache_textures)?);
            self.color = [1.; 3];
        }
        if let Some(file) = maps.normal {
            self.normals = Some(Texture::load(&dir.join(file), cache_textures)?);
        } else if let Some(file) = maps.bump {
            let mut tex = Texture::load(&dir.join(file), cache_textures)?;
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

#[test]
fn map_names_keep_unrecognized_options_and_embedded_spaces() {
    let mut file = None;
    texture_name("-mm 1 2 texture #1.bmp", &mut file);
    assert_eq!(file, Some("texture #1.bmp"));
    texture_name("-bm 2", &mut file);
    assert_eq!(file, Some("texture #1.bmp"));
    texture_name("-unknown 2 foo.jpg", &mut file);
    assert_eq!(file, Some("-unknown 2 foo.jpg"));
}
