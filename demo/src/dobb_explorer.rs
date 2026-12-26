// The native sweep and both AGG shells use the same traversal and tile seeds.
#[path = "dobb_preview.rs"]
mod preview;
#[allow(dead_code)]
#[path = "../../examples/dobb_test/render.rs"]
mod render;
#[allow(dead_code)]
#[path = "../../examples/dobb_test/scene.rs"]
mod scene;
#[path = "../../examples/dobb_test/tile.rs"]
mod tile;
#[path = "../../examples/dobb_test/traverse.rs"]
mod traverse;

use tinybvh_rust::{Bvh, DobbBvh, DobbOptions, Triangle, Vec3, WideNode};
use traverse::{Layout, Stats};

struct Trees<'a> {
    oriented: DobbBvh<'a>,
    wide: Vec<WideNode<8>>,
    indices: Vec<u32>,
}
self_cell::self_cell!(
    struct Scene {
        owner: Vec<Triangle>,
        #[covariant]
        dependent: Trees,
    }
);

pub struct DobbView {
    scene: Scene,
    cameras: [scene::Camera; 25],
    focus: f32,
    pub wide: bool,
    pub heat: bool,
    pub camera: usize,
    tiles: Vec<render::Tile>,
    pub work: [u64; 3],
}
impl DobbView {
    pub fn new(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != 4 + 262267 * 48 || bytes[..4] != 262267u32.to_le_bytes() {
            return Err("Invalid Sponza mesh".into());
        }
        let mesh = super::mesh(bytes);
        let (cameras, focus) = scene::viewpoints(&mesh, 0.15);
        let scene = Scene::new(mesh, |mesh| {
            let mut source = Bvh::build(mesh);
            let (oriented, mut wide) = DobbBvh::from_bvh_with_source_nodes(
                &mut source,
                DobbOptions {
                    force_internal_aabb: true,
                    ..Default::default()
                },
            );
            traverse::compress(&mut wide);
            Trees {
                oriented,
                wide,
                indices: source.primitive_indices().to_vec(),
            }
        });
        Ok(Self {
            scene,
            cameras,
            focus,
            wide: false,
            heat: false,
            camera: 0,
            tiles: render::tiles(),
            work: [0; 3],
        })
    }
    pub fn direction(&self) -> Vec3 {
        self.cameras[self.camera].0[1]
    }
    pub fn nodes(&self) -> usize {
        let trees = self.scene.borrow_dependent();
        if self.wide {
            trees.wide.len()
        } else {
            trees.oriented.nodes().len()
        }
    }
    // Original single-frame interface used by the reference browser harness.
    pub fn render(&self) -> Vec<u8> {
        let mut pixels = super::render(
            &self.scene.borrow_dependent().oriented,
            self.scene.borrow_owner(),
        );
        for p in pixels.as_chunks_mut::<4>().0 {
            p.swap(0, 2);
            p[3] = 255;
        }
        pixels
    }
    pub fn frame(&mut self, sample: u32) -> Vec<u8> {
        self.draw::<400>(sample)
    }
    // While dragging use a 5 × 5 subset of the tile grid. Release always
    // restarts the full accumulation at sample one.
    pub fn preview(&mut self) -> Vec<u8> {
        self.draw::<100>(1)
    }
    fn draw<const WIDTH: usize>(&mut self, sample: u32) -> Vec<u8> {
        let across = WIDTH / 20;
        let tiles = &mut self.tiles[..across * across];
        let tile_id = |id| {
            if WIDTH == 100 {
                preview::source(id)
            } else {
                id
            }
        };
        let trees = self.scene.borrow_dependent();
        let layout = if self.wide {
            Layout::Wide(&trees.wide, &trees.indices)
        } else {
            Layout::Oriented(&trees.oriented)
        };
        let camera = &self.cameras[self.camera];
        let primary = super::super::viewer::camera_at(1., camera.0[0], camera.0[1], self.focus);
        let view = render::View {
            layout,
            camera,
            mesh: self.scene.borrow_owner(),
            heat: self.heat,
            reverse: false,
        };
        let draw = |(id, t): (usize, &mut render::Tile)| {
            if sample == 1 {
                t.acc.fill([0.; 3]);
            }
            t.stats = [Stats::default(); 3];
            t.colors = view.sample_with(tile_id(id), sample, &mut t.acc, &mut t.stats, |x, y| {
                primary(x as f32 / WIDTH as f32, y as f32 / WIDTH as f32)
            });
        };
        #[cfg(all(feature = "rayon", not(target_arch = "wasm32")))]
        {
            use rayon::prelude::*;
            tiles.par_iter_mut().enumerate().for_each(draw);
        }
        #[cfg(not(all(feature = "rayon", not(target_arch = "wasm32"))))]
        tiles.iter_mut().enumerate().for_each(draw);
        let mut pixels = vec![0; WIDTH * WIDTH * 4];
        self.work = [0; 3];
        for (id, t) in tiles.iter().enumerate() {
            for s in t.stats {
                self.work[0] += s.nodes;
                self.work[1] += s.triangles;
                self.work[2] += s.boxes;
            }
            for (i, c) in t.colors.iter().enumerate() {
                let pos = if WIDTH == 100 {
                    preview::rgba(id, i)
                } else {
                    tile::offset(id, i) * 4
                };
                pixels[pos..pos + 4].copy_from_slice(&[
                    (c >> 16) as u8,
                    (c >> 8) as u8,
                    *c as u8,
                    255,
                ]);
            }
        }
        pixels
    }
}
