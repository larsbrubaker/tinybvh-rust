#[path = "pt.rs"]
mod pt;
#[path = "pt_sequence.rs"]
mod pt_sequence;
pub use pt::{Compiler, PT_PARTS};
pub use pt_sequence::render_pt;

#[path = "spheres.rs"]
mod spheres;
#[path = "viewer.rs"]
mod viewer;
use narrow::{add, cross, scale, unit};
use spheres::{frame, narrow, rows, Lens};
use std::{
    fs,
    io::{self, Write},
    path::PathBuf,
};
use tinybvh_rust::{Bvh, Vec3, VertexSlice};

fn lens(_: Vec3, _: Vec3) -> Option<Lens> {
    None
}
fn lens_at(_: Vec3, _: Vec3, _: f32) -> Option<Lens> {
    None
}

pub struct Pose {
    eye: Vec3,
    view: Vec3,
}
impl Pose {
    pub fn load(bytes: &[u8]) -> io::Result<Self> {
        let words: &[u8; 24] = bytes.try_into().map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "expected 24 bytes in camera.bin",
            )
        })?;
        let words = words.as_chunks::<4>().0;
        let vector = |i: usize| std::array::from_fn(|j| f32::from_ne_bytes(words[i + j]));
        Ok(Self {
            eye: vector(0),
            view: vector(3),
        })
    }
    fn save(&self) -> [u8; 24] {
        let mut bytes = [0; 24];
        for (slot, v) in bytes
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(self.eye.into_iter().chain(self.view))
        {
            *slot = v.to_ne_bytes();
        }
        bytes
    }
    pub fn projection(&self) -> ([Vec3; 5], impl Fn(f32, f32) -> tinybvh_rust::Ray + Sync) {
        viewer::projection(1., self.eye, self.view, 18.)
    }

    // In UpdateCamera the six translations and four turns each use the
    // basis at the start of the tick. Opposing additions round separately.
    pub fn advance(&mut self, dt: f32, input: [bool; 10]) -> bool {
        let right = unit(cross([0., 1., 0.], self.view));
        let up = scale(cross(self.view, right), 0.8);
        for ((axis, speed), active) in [
            (scale(right, -1.), 10.),
            (right, 10.),
            (self.view, 10.),
            (scale(self.view, -1.), 10.),
            (up, 20.),
            (scale(up, -1.), 20.),
        ]
        .into_iter()
        .zip(input)
        {
            if active {
                self.eye = add(self.eye, scale(scale(axis, dt), speed));
            }
        }
        for (axis, active) in [scale(right, -1.), right, scale(up, -1.), up]
            .into_iter()
            .zip(&input[6..])
        {
            if *active {
                self.view = unit(add(self.view, scale(axis, dt)));
            }
        }
        input.into_iter().any(|pressed| pressed)
    }
    fn scripted(&mut self, i: usize, pt: bool) -> bool {
        let step = &spheres::STEPS[i];
        let [x, z, y] = step.movement;
        let mut input = [false; 10];
        input[..6].copy_from_slice(&[x < 0, x > 0, z > 0, z < 0, y > 0, y < 0]);
        if i == 2 {
            // All keys held. Viewer and raybundle take only the first
            // movement per axis, while pt evaluates every branch.
            input[..6].copy_from_slice(&[true, pt, true, pt, true, pt]);
        }
        input[6..].copy_from_slice(&step.turns);
        self.advance(step.seconds, input)
    }
}

pub struct Viewer {
    pub bundle: bool,
    pub fused: bool,
    pub animate: bool,
    pub serial: bool,
}

pub fn render_viewer(
    bytes: &[u8],
    camera: &[u8],
    options: Viewer,
    cache: Option<&mut dyn Write>,
    mut write: impl FnMut(usize, Vec<u8>, usize) -> io::Result<()>,
) -> io::Result<[u8; 24]> {
    let Viewer {
        bundle,
        fused,
        animate,
        serial,
    } = options;
    let mut pose = Pose::load(camera)?;
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid Sponza triangle records",
        )
    };
    let (count, records) = bytes.split_first_chunk::<4>().ok_or_else(invalid)?;
    if records.is_empty()
        || !records.len().is_multiple_of(48)
        || records.len() / 48 != u32::from_le_bytes(*count) as usize
    {
        return Err(invalid());
    }
    let mut render = |draw: &dyn Fn(Vec3, Vec3) -> (Vec<u8>, usize)| {
        let (pixels, nodes) = draw(pose.eye, pose.view);
        write(0, pixels, nodes)?;
        if animate {
            for i in 0..spheres::STEPS.len() {
                pose.scripted(i, false);
                let (pixels, nodes) = draw(pose.eye, pose.view);
                write(i + 1, pixels, nodes)?;
            }
        }
        Ok(pose.save())
    };
    if bundle {
        let tree = viewer::Bundle::load(bytes);
        render(&|eye, view| tree.draw_at(eye, view))
    } else {
        let mesh: Vec<_> = narrow::triangles(bytes).collect();
        let threads = usize::from(serial);
        let mut tree = Bvh::build_with_threads(&mesh, threads);
        let saved = render(&|eye, view| viewer::draw_at(&tree, fused, eye, view))?;
        if let Some(out) = cache {
            // The fused traversal needs triangle soup. Rebind the same geometry
            // for Save so the fourth word of every vertex retains its color.
            let vertices = VertexSlice::new(records, records.len() / 16, 16).ok_or_else(invalid)?;
            tree.refit_strided_with_threads(vertices, None, threads);
            tree.save(out, true)?;
        }
        Ok(saved)
    }
}

pub fn run(name: &str) -> io::Result<()> {
    let mut out = PathBuf::from("target").join(name);
    let mut args = std::env::args_os().skip(1);
    let mut animate = false;
    let mut camera = None;
    let mut save = None;
    let mut cache = None;
    let mut serial = false;
    let viewer = matches!(name, "viewer" | "raybundle" | "pt");
    let mut reverse = false;
    let bundle = name == "raybundle";
    let mut fused = cfg!(any(target_feature = "fma", target_arch = "aarch64"));
    while let Some(arg) = args.next() {
        let mut path = || {
            args.next()
                .map(PathBuf::from)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing path"))
        };
        match arg.to_str() {
            Some("--sequence") => animate = true,
            Some("--out") => out = path()?,
            Some("--camera") if viewer => camera = Some(path()?),
            Some("--save-camera") if viewer => save = Some(path()?),
            Some("--save-bvh") if name == "viewer" => cache = Some(path()?),
            Some("--reverse-rng") if name == "pt" => reverse = true,
            Some("--serial-build") if name == "viewer" => serial = true,
            Some("--fused") if name == "viewer" => fused = true,
            Some("--unfused") if name == "viewer" => fused = false,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("unknown argument {arg:?}"),
                ))
            }
        }
    }
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("cpp-reference/testdata");

    fs::create_dir_all(&out)?;
    let (width, height) = match name {
        "viewer" => (1600, 900),
        "raybundle" => (800, 800),
        _ => (800, 600),
    };
    let write = |tick: usize, pixels: Vec<u8>, nodes: usize| {
        let file = out.join(format!("{name}-{tick:02}.ppm"));
        let mut writer = io::BufWriter::new(fs::File::create(&file)?);
        write!(writer, "P6\n{width} {height}\n255\n")?;
        for &word in pixels.as_chunks::<4>().0 {
            let [_, r, g, b] = u32::from_ne_bytes(word).to_be_bytes();
            writer.write_all(&[r, g, b])?;
        }
        writer.flush()?;
        println!("{}  {nodes} nodes", file.display());
        Ok(())
    };
    if viewer {
        let initial = if let Some(path) = camera {
            fs::read(path)?
        } else {
            Pose {
                eye: [0., 30., 0.],
                view: [-1., 0., 0.],
            }
            .save()
            .to_vec()
        };
        if name == "pt" {
            let compiler = Compiler {
                reverse,
                fused: None,
            };
            let saved = render_pt(&data, &initial, compiler, animate, |i, pass| {
                debug_assert_eq!(pass.sum.len(), width * height);
                println!(
                    "Seed frame {} · {} spp · eye {:?}",
                    pass.index, pass.samples, pass.camera[0]
                );
                write(i, pass.pixels, pass.nodes)
            })?;
            if let Some(path) = save {
                fs::write(path, saved)?;
            }
            return Ok(());
        }
        let room = fs::read(data.join("cryteksponza.bin"))?;
        let mut file = cache
            .map(fs::File::create)
            .transpose()?
            .map(io::BufWriter::new);
        let saved = render_viewer(
            &room,
            &initial,
            Viewer {
                bundle,
                fused,
                animate,
                serial,
            },
            file.as_mut().map(|writer| writer as &mut dyn Write),
            write,
        )?;
        if let Some(path) = save {
            fs::write(path, saved)?;
        }
        Ok(())
    } else {
        let room = fs::read(data.join("cryteksponza.bin"))?;
        let bunny = if name.starts_with("instancing") {
            fs::read(data.join("bunny.bin"))?
        } else {
            Vec::new()
        };
        let steps: &[spheres::Step] = if animate { &spheres::STEPS } else { &[] };
        spheres::sequence(&room, name.ends_with("_double"), &bunny, steps, write)
    }
}

#[cfg(test)]
#[test]
fn camera_preserves_float_bits_and_requires_exact_size() {
    let words = [0u32, 0x80000000, 1, 0x7fc00042, 0x3f800000, 0xbf800000];
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_ne_bytes).collect();
    assert_eq!(Pose::load(&bytes).unwrap().save().as_slice(), bytes);
    for len in [0, 12, 23, 25] {
        assert!(Pose::load(&vec![0; len]).is_err());
    }
}
