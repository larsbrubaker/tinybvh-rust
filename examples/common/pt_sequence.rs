use super::{pt, Bvh, Pose, Vec3, PT_PARTS};
use std::{fs, io, path::Path};

pub struct Pass<'a> {
    pub camera: [Vec3; 5],
    pub index: u32,
    pub samples: u32,
    pub sum: &'a [Vec3],
    pub pixels: Vec<u8>,
    pub nodes: usize,
}

pub fn render_pt(
    data: &Path,
    initial: &[u8],
    compiler: pt::Compiler,
    animate: bool,
    mut write: impl FnMut(usize, Pass<'_>) -> io::Result<()>,
) -> io::Result<[u8; 24]> {
    let mut pose = Pose::load(initial)?;
    let mut mesh = pt::Mesh::new();
    for name in PT_PARTS {
        mesh.append(&fs::read(data.join(name))?)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    }
    assert!(mesh.complete());
    let tree = Bvh::build(&mesh.tris);
    let mut sum = vec![[0.; 3]; pt::WIDTH * pt::HEIGHT];
    let mut pass = pt::Progress::default();
    for tick in 0..if animate { 8 } else { 1 } {
        let step = match tick {
            2 => Some(0),
            4 => Some(1),
            5 => Some(2),
            _ => None,
        };
        let moved = step.is_some_and(|i| pose.scripted(i, true));
        pass = pass.advance(moved);
        let (camera, ray) = pose.projection();
        let pixels = pt::draw(&mesh, &tree, &mut sum, pass, ray, compiler);
        write(
            tick,
            Pass {
                camera,
                index: pass.index,
                samples: pass.samples,
                sum: &sum,
                pixels,
                nodes: tree.node_count() as usize,
            },
        )?;
    }
    Ok(pose.save())
}
