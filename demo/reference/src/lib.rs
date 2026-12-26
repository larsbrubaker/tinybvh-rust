//! Adapter for the original worker-based C++ comparison tests only.
//! The shipping app has no dependency on this crate or its JS fixtures.
use tinybvh_demo as core_demo;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Viewer(core_demo::Viewer);
#[wasm_bindgen]
impl Viewer {
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8], method: u8) -> Result<Viewer, String> {
        core_demo::Viewer::new(bytes, method).map(Self)
    }
    pub fn minimal() -> Viewer {
        Self(core_demo::Viewer::minimal())
    }
    pub fn sample(&self) -> String {
        self.0.sample()
    }
    pub fn rebuild(&mut self, method: u8) {
        self.0.rebuild(method)
    }
    pub fn reset(&mut self) {
        self.0.reset()
    }
    pub fn offsets(&self) -> Vec<f32> {
        self.0.offsets()
    }
    pub fn restore(&mut self, pose: &[f32], v: &[f32]) {
        self.0.restore(pose, v)
    }
    pub fn pick(&mut self, x: f32, y: f32, zoom: f32) {
        self.0.pick(x, y, zoom)
    }
    pub fn orbit(&mut self, pose: &[f32]) {
        self.0.orbit(pose)
    }
    pub fn pan(&mut self, x: f32, y: f32) {
        self.0.pan(x, y)
    }
    pub fn nodes(&self) -> usize {
        self.0.nodes()
    }
    pub fn rotated(&self) -> usize {
        self.0.rotated()
    }
    pub fn probe(&self, x: f32, y: f32, zoom: f32) -> Vec<f32> {
        self.0.probe(x, y, zoom)
    }
    pub fn render(&self, w: u32, zoom: f32, depth: i32, mode: u8) -> Vec<u8> {
        self.0.render(w, zoom, depth, mode)
    }
    pub fn amd_nodes(&self) -> Vec<u32> {
        self.0.amd_nodes()
    }
    pub fn batch(&self, wide: bool, precomputed: bool) -> Batch {
        Batch(self.0.batch(wide, precomputed))
    }
    pub fn optimizer(bytes: &[u8], bins: u32, proposal: bool) -> Result<Viewer, String> {
        core_demo::Viewer::optimizer(bytes, bins, proposal).map(Self)
    }
    pub fn optimizer_sweep(
        &self,
        interior: bool,
        reverse: bool,
        fused: bool,
    ) -> Result<Vec<f32>, String> {
        self.0.optimizer_sweep(interior, reverse, fused)
    }
    pub fn optimizer_stats(
        &self,
        interior: bool,
        reverse: bool,
        fused: bool,
    ) -> Result<Vec<f32>, String> {
        self.0.optimizer_stats(interior, reverse, fused)
    }
}
#[wasm_bindgen]
pub struct Batch(core_demo::Batch);
#[wasm_bindgen]
impl Batch {
    pub fn nodes(&self) -> Vec<u8> {
        self.0.nodes()
    }
    pub fn vertices(&self) -> Vec<u8> {
        self.0.vertices()
    }
    pub fn input(&self) -> Vec<u32> {
        self.0.input()
    }
    pub fn reference(&self) -> Vec<u32> {
        self.0.reference()
    }
}
#[wasm_bindgen]
pub struct Hud(core_demo::hud::Hud);
#[wasm_bindgen]
impl Hud {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self(core_demo::hud::Hud::new())
    }
    pub fn reset(&mut self, kind: u8) {
        self.0.reset(kind)
    }
    pub fn pose(&self) -> Vec<f32> {
        self.0.pose()
    }
    pub fn restore(&mut self, p: &[f32], mode: &str) {
        self.0.restore(p, mode)
    }
    pub fn shortcut(&mut self, key: char) -> bool {
        self.0.shortcut(key)
    }
    pub fn mode(&self) -> String {
        self.0.mode()
    }
    pub fn active_mode(&self) -> String {
        self.0.active_mode()
    }
    pub fn begin_drag(
        &mut self,
        x: f64,
        y: f64,
        button: i16,
        control: bool,
        shift: bool,
        alt: bool,
    ) {
        self.0.begin_drag(x, y, button, control, shift, alt)
    }
    pub fn end_drag(&mut self) {
        self.0.end_drag()
    }
    pub fn orbit(&mut self, x: f32, y: f32) {
        self.0.orbit(x, y)
    }
    pub fn step(&mut self, dt: f32) -> bool {
        self.0.step(dt)
    }
    pub fn hit(&self, x: f64, y: f64) -> String {
        self.0.hit(x, y)
    }
    pub fn pointer(&mut self, kind: u8, x: f64, y: f64) {
        self.0.pointer(kind, x, y)
    }
    pub fn paint(&mut self) -> Vec<u8> {
        self.0.paint()
    }
}
#[wasm_bindgen]
pub struct Dragons(core_demo::dragon::Dragons);
#[wasm_bindgen]
impl Dragons {
    #[wasm_bindgen(constructor)]
    pub fn new(mesh: &[u8]) -> Result<Dragons, String> {
        core_demo::dragon::Dragons::new(mesh).map(Self)
    }
    pub fn nodes(&self) -> usize {
        self.0.nodes()
    }
    pub fn top(&self) -> Vec<u8> {
        self.0.top()
    }
    pub fn indices(&self) -> Vec<u32> {
        self.0.indices()
    }
    pub fn placements(&self) -> Vec<u8> {
        self.0.placements()
    }
    pub fn wide(&self) -> Vec<u32> {
        self.0.wide()
    }
    pub fn triangles(&self) -> Vec<u32> {
        self.0.triangles()
    }
    pub fn probes(&self) -> Vec<u32> {
        self.0.probes()
    }
    pub fn reference(&self) -> Vec<u32> {
        self.0.reference()
    }
    pub fn camera(&self) -> Vec<f32> {
        self.0.camera()
    }
    pub fn preview(&self) -> Vec<u8> {
        self.0.preview()
    }
}
#[wasm_bindgen]
pub struct HairView(core_demo::hair::HairView);
#[wasm_bindgen]
impl HairView {
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8]) -> Result<HairView, String> {
        core_demo::hair::HairView::new(bytes).map(Self)
    }
    pub fn camera(&self) -> Vec<f32> {
        self.0.camera()
    }
    pub fn nodes(&self) -> usize {
        self.0.nodes()
    }
    pub fn strands(&self) -> usize {
        self.0.strands()
    }
    pub fn segments(&self) -> usize {
        self.0.segments()
    }
    pub fn tree(&self) -> Vec<u8> {
        self.0.tree()
    }
    pub fn order(&self) -> Vec<u32> {
        self.0.order()
    }
    pub fn ranges(&self) -> Vec<u32> {
        self.0.ranges()
    }
    pub fn curves(&self) -> Vec<f32> {
        self.0.curves()
    }
    pub fn reciprocal_table(&self) -> Vec<u8> {
        self.0.reciprocal_table()
    }
    pub fn trace(&self, width: usize) -> Result<Vec<u32>, String> {
        self.0.trace(width)
    }
}
#[wasm_bindgen]
pub struct WavefrontView(core_demo::wavefront::WavefrontView);
#[wasm_bindgen]
impl WavefrontView {
    #[wasm_bindgen(constructor)]
    pub fn new(mesh: &[u8], noise: Vec<u8>) -> Result<Self, String> {
        const ANGLES: [[u32; 2]; 256] = include!(concat!(env!("OUT_DIR"), "/blue_angles.rs"));
        core_demo::wavefront::WavefrontView::with_angles(
            mesh,
            noise,
            ANGLES.map(|pair| pair.map(f32::from_bits)),
        )
        .map(Self)
    }
    pub fn nodes(&self) -> usize {
        self.0.nodes()
    }
    pub fn draw(&mut self, tick: u32) -> Vec<u32> {
        self.0.draw(tick)
    }
}
#[wasm_bindgen]
pub struct FoliageView(core_demo::foliage::FoliageView);
#[wasm_bindgen]
impl FoliageView {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self(core_demo::foliage::FoliageView::new())
    }
    pub fn file(&mut self, path: String, bytes: Vec<u8>) {
        self.0.file(path, bytes)
    }
    pub fn projection(&mut self, deltas: &[u32]) -> Result<(), String> {
        self.0.projection(deltas)
    }
    pub fn build(&mut self, hdr: &[u8], masked: bool, voxel: bool) -> Result<usize, String> {
        self.0.build(hdr, masked, voxel)
    }
    pub fn draw(&self) -> Result<Vec<u32>, String> {
        self.0.draw()
    }
}
#[wasm_bindgen]
pub struct SphereView(core_demo::spheres::view::SphereView);
#[wasm_bindgen]
impl SphereView {
    #[wasm_bindgen(constructor)]
    pub fn new(
        bytes: &[u8],
        double: bool,
        bunny: &[u8],
        collision: bool,
        wide_fabs: bool,
        viewer: bool,
        bundle: bool,
    ) -> Result<SphereView, String> {
        core_demo::spheres::view::SphereView::new(
            bytes, double, bunny, collision, wide_fabs, viewer, bundle,
        )
        .map(Self)
    }
    pub fn nodes(&self) -> usize {
        self.0.nodes()
    }
    pub fn render(&mut self, tick: usize) -> Vec<u8> {
        self.0.render(tick)
    }
}
#[wasm_bindgen]
pub struct PathTracer(core_demo::spheres::pt::view::PathTracer);
#[wasm_bindgen]
impl PathTracer {
    #[wasm_bindgen(constructor)]
    pub fn new(reverse: bool) -> Self {
        Self(core_demo::spheres::pt::view::PathTracer::new(reverse))
    }
    pub fn append(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.0.append(bytes)
    }
    pub fn build(&mut self) -> Result<(), String> {
        self.0.build()
    }
    pub fn nodes(&self) -> usize {
        self.0.nodes()
    }
    pub fn render(&mut self, tick: u32) -> Vec<u8> {
        // The legacy worker replays a saved pose from its first sample.
        if tick == 1 {
            self.0.reset();
        }
        self.0.render(tick)
    }
}
#[wasm_bindgen]
pub struct DobbView(core_demo::spheres::dobb_view::view::DobbView);
#[wasm_bindgen]
impl DobbView {
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8]) -> Result<DobbView, String> {
        core_demo::spheres::dobb_view::view::DobbView::new(bytes).map(Self)
    }
    pub fn nodes(&self) -> usize {
        self.0.nodes()
    }
    pub fn render(&self) -> Vec<u8> {
        self.0.render()
    }
}
#[wasm_bindgen]
pub struct VoxelView(core_demo::spheres::voxel::view::VoxelView);
#[wasm_bindgen]
impl VoxelView {
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8]) -> Result<VoxelView, String> {
        core_demo::spheres::voxel::view::VoxelView::new(bytes).map(Self)
    }
    pub fn nodes(&self) -> usize {
        self.0.nodes()
    }
    pub fn voxels(&self) -> usize {
        self.0.voxels()
    }
    pub fn render(&self) -> Vec<u8> {
        self.0.render()
    }
}
#[wasm_bindgen]
pub fn ascii_frame(stats: &mut [u32]) -> String {
    core_demo::ascii_frame(stats)
}
#[wasm_bindgen]
pub fn example_pose(pose: &[f32]) {
    core_demo::hud::example_pose(pose)
}
#[wasm_bindgen]
pub fn dragon_pixels(sum: &[f32], samples: u32) -> Result<Vec<u8>, String> {
    core_demo::dragon::dragon_pixels(sum, samples)
}
