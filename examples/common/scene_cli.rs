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

struct Pose {
    eye: Vec3,
    view: Vec3,
}
impl Pose {
    fn load(bytes: &[u8]) -> io::Result<Self> {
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
    fn advance(&mut self, step: &spheres::Step) {
        // UpdateCamera uses the previous frame's basis for every movement and turn.
        let right = unit(cross([0., 1., 0.], self.view));
        let up = scale(cross(self.view, right), 0.8);
        let dt = step.seconds;
        for ((axis, speed), sign) in [(right, 10.), (self.view, 10.), (up, 20.)]
            .into_iter()
            .zip(step.movement)
        {
            if sign != 0 {
                self.eye = add(self.eye, scale(scale(scale(axis, sign as f32), dt), speed));
            }
        }
        for ((axis, sign), turn) in [(right, -1.), (right, 1.), (up, -1.), (up, 1.)]
            .into_iter()
            .zip(step.turns)
        {
            if turn {
                self.view = unit(add(self.view, scale(scale(axis, sign), dt)));
            }
        }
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
            // Viewer and raybundle give A priority over D on the last step.
            let mut steps = spheres::STEPS;
            steps[2].movement[0] = -1;
            for (i, step) in steps.iter().enumerate() {
                pose.advance(step);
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
    let viewer = matches!(name, "viewer" | "raybundle");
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
    let room = fs::read(data.join("cryteksponza.bin"))?;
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
