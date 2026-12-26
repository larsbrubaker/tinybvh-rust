mod assets;
mod gpu;
pub use gpu::MixedQuery;
#[cfg(any(
    all(test, not(target_arch = "wasm32")),
    all(feature = "frame-tests", target_arch = "wasm32")
))]
mod mixed_check;
mod platform;
mod scene;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
mod ui;
use agg_gui::{widget::Widget, App, Point, Rect};
use assets::{Files, Pending, MODELS};
use gpu::{Compute, Gpu, Readback};
use scene::Scene;
use std::sync::Arc;
use tinybvh_demo::{
    hud::{example_pose, Hud},
    Viewer,
};
use web_time::Instant;

pub fn app(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>, initial: Option<String>) -> App {
    agg_gui::theme::set_visuals(agg_gui::Visuals::for_preference(
        agg_gui::ThemePreference::System,
    ));
    agg_gui::widgets::set_scroll_visibility(agg_gui::widgets::ScrollBarVisibility::AlwaysVisible);
    #[cfg(all(feature = "frame-tests", target_arch = "wasm32"))]
    mixed_check::register(device.clone(), queue.clone());
    let mut explorer = Explorer::new(Gpu { device, queue });
    if let Some(name) = initial {
        if let Some(i) = MODELS.iter().position(|v| v.0 == name) {
            explorer.choose(i);
        } else if name.to_ascii_lowercase().ends_with(".stl") {
            explorer.open(std::path::Path::new(&name));
        }
    }
    App::new(Box::new(explorer))
}

struct Explorer {
    comparison: Option<Vec<tinybvh_demo::timing::Timing>>,
    pick: Option<platform::Pick>,
    bounds: Rect,
    children: Vec<Box<dyn Widget>>,
    font: Arc<agg_gui::text::Font>,
    gpu: Gpu,
    compute: Option<Compute>,
    readback: Option<Readback>,
    reference: Vec<u32>,
    scene: Scene,
    model: usize,
    custom: String,
    loading: Option<(usize, Pending)>,
    frame: Arc<Vec<u8>>,
    width: u32,
    dirty: bool,
    started: Instant,
    ms: f64,
    hud: Hud,
    hud_drag: String,
    turning: bool,
    drag: Option<(Point, Point, String)>,
    zoom: f32,
    offset: [f32; 2],
    moved: bool,
    controls: ui::controls::Controls,
    sweep: Option<tinybvh_demo::OptimizerSweep>,
    builder: usize,
    mode: usize,
    depth: i32,
    probe: Vec<f32>,
    show_probe: bool,
    pinned: bool,
    playing: bool,
    tick: u32,
    status: String,
    csv: String,
    optimizer: Vec<u8>,
    variant: usize,
    bins: u32,

    interior: bool,
}
impl Explorer {
    fn new(gpu: Gpu) -> Self {
        let mut hud = Hud::new();
        hud.reset(0);
        Self {
            comparison: None,
            pick: None,
            bounds: Rect::default(),
            children: vec![],
            font: Arc::new(agg_gui::fonts::standard_ui_font()),
            gpu,
            compute: None,
            readback: None,
            reference: vec![],
            scene: Scene::Mesh(Viewer::sphere_flake(1)),
            model: 0,
            custom: String::new(),
            loading: None,
            frame: Arc::default(),
            width: 0,
            dirty: true,
            started: Instant::now(),
            ms: 0.,
            hud,
            hud_drag: String::new(),
            turning: false,
            drag: None,
            zoom: 0.86,
            offset: [0.; 2],
            moved: false,
            controls: Default::default(),
            sweep: None,
            builder: 1,
            mode: 0,
            depth: -1,
            probe: vec![],
            show_probe: true,
            pinned: false,
            playing: false,
            tick: 1,
            status: String::new(),
            csv: String::new(),
            optimizer: vec![],
            variant: 1,
            bins: 67,

            interior: false,
        }
    }
    fn id(&self) -> &'static str {
        MODELS.get(self.model).map_or("stl", |m| m.0)
    }
    fn choose(&mut self, index: usize) {
        self.playing = false;
        self.loading = Some((index, assets::request(MODELS[index].0)));
        self.status = format!("Loading {}…", MODELS[index].1);
    }
    fn open(&mut self, path: &std::path::Path) {
        match std::fs::read(path) {
            Ok(bytes) => self.stl(
                path.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                &bytes,
            ),
            Err(e) => self.status = e.to_string(),
        }
    }
    fn stl(&mut self, name: String, data: &[u8]) {
        match Viewer::new(data, self.builder as u8) {
            Ok(v) => {
                self.loading = None;
                self.custom = name;
                self.install(MODELS.len(), Scene::Mesh(v));
            }
            Err(e) => self.status = e,
        }
    }
    fn load(&mut self, index: usize, files: Files) -> Result<(), String> {
        let id = MODELS[index].0;

        let optimizer = if id == "optimizer" {
            files["suzanne.bin"].clone()
        } else {
            vec![]
        };
        let scene = Scene::load(id, files, self.builder as u8)?;
        self.optimizer = optimizer;
        self.install(index, scene);
        if id == "optimizer" {
            self.optimize()?;
        }
        Ok(())
    }
    fn install(&mut self, index: usize, scene: Scene) {
        self.sweep = None;
        self.controls.invalidate();
        self.compute = None;
        self.readback = None;
        self.reference.clear();
        self.model = index;
        self.scene = scene;
        #[cfg(target_arch = "wasm32")]
        if let Scene::Xray(s) = &mut self.scene {
            s.wide = platform::preference("xray.wide").as_deref() == Some("1");
            s.heat = platform::preference("xray.heat").as_deref() == Some("1");
            s.camera = platform::preference("xray.camera")
                .and_then(|v| v.parse().ok())
                .filter(|&i| i < 25)
                .unwrap_or(0);
        }
        self.frame = Arc::default();
        self.width = 0;
        self.ms = 0.;
        self.csv.clear();
        self.status.clear();
        self.reset();
        let id = self.id();
        let compute = self
            .gpu
            .device
            .limits()
            .max_compute_workgroups_per_dimension
            > 0;
        match &self.scene {
            Scene::Mesh(v)
                if matches!(
                    id,
                    "minimal_gpu" | "minimal_amd" | "cw_edges" | "cw_transform"
                ) =>
            {
                self.builder = 1;
                if compute {
                    let (job, reference) = Compute::batch(&self.gpu, v, id);
                    self.reference = reference;
                    self.readback = Some(job);
                } else {
                    let data = v
                        .batch(id.starts_with("cw_"), id == "cw_transform")
                        .reference();
                    self.batch(&data, false);
                }
            }
            Scene::Mesh(v) if id == "minimal" => {
                self.builder = 1;
                self.status = v.sample();
            }
            Scene::Dragon(v, m, n) if compute => {
                let mut j = Compute::dragons(&self.gpu, v, m, n);
                self.readback = Some(j.check(v));
                self.reference = v.reference();
                self.compute = Some(j);
            }
            Scene::Hair(v) if compute => {
                self.compute = Some(Compute::hair(&self.gpu, v));
            }
            Scene::Dragon(..) | Scene::Hair(_) => {
                self.status = "Compute unavailable · CPU preview".into()
            }
            _ => {}
        }
    }
    fn optimize(&mut self) -> Result<(), String> {
        let Scene::Mesh(v) = &mut self.scene else {
            return Ok(());
        };
        let base = Viewer::optimizer(&self.optimizer, 0, false)?.optimizer_stats(
            self.interior,
            false,
            false,
        )?;
        let mut next = Viewer::optimizer(
            &self.optimizer,
            if self.variant == 0 { 0 } else { self.bins },
            self.variant == 2,
        )?;
        next.restore(&self.hud.pose(), &v.offsets());
        let stats = next.optimizer_stats(self.interior, false, false)?;
        self.status = format!(
            "SAH {:.2}    EPO {:.2}    Mean cost {:.3}    Baseline {:.3}",
            stats[0], stats[1], stats[2], base[2]
        );
        *v = next;
        self.dirty = true;
        self.probe.clear();
        Ok(())
    }
    fn reset(&mut self) {
        if let Scene::Path(s) = &mut self.scene {
            s.reset();
        }
        self.hud.reset(scene::kind(self.id()));
        if let Scene::Xray(s) = &self.scene {
            if s.camera != 0 {
                self.hud.face_example(s.direction());
            }
        }
        self.zoom = if self.id() == "flake" { 0.86 } else { 1. };
        self.offset = [0.; 2];
        self.turning = false;
        if let Scene::Mesh(v) = &mut self.scene {
            v.reset();
            v.orbit(&self.hud.pose());
        }
        self.change();
        self.moved = false;
    }
    fn change(&mut self) {
        self.dirty = true;
        self.moved = true;
        self.tick = 1;
        self.playing = false;
        self.probe.clear();
        self.pinned = false;
        if let Scene::Mesh(v) = &mut self.scene {
            v.orbit(&self.hud.pose());
        }
    }
    fn pixels(&mut self, width: u32, data: Vec<u8>) {
        #[cfg(all(feature = "frame-tests", target_arch = "wasm32"))]
        platform::record(self.id(), &data);
        self.width = width;
        self.frame = Arc::new(data);
        self.ms = self.started.elapsed().as_secs_f64() * 1000.;
    }
    fn batch(&mut self, data: &[u32], gpu: bool) {
        use std::fmt::Write;
        let mut exact = 0;
        let mut hits = 0;
        let mut blocked = 0;
        let mut shadows = 0;
        let wide = data.len() > 16384;
        self.csv = "ray,hit,primitive,t,u,v,exact_match".into();
        if wide {
            self.csv.push_str(",occluded,shadow_limit,shadow_match");
        }
        self.csv.push('\n');
        for i in 0..1024 {
            let j = i * 16 + 12;
            let t = f32::from_bits(data[j]);
            let hit = t < 1e30;
            let same = !gpu || data[j..j + 4] == self.reference[j..j + 4];
            hits += hit as usize;
            exact += same as usize;
            let face = if hit {
                data[j + 3].to_string()
            } else {
                String::new()
            };
            let _ = write!(
                self.csv,
                "{i},{hit},{face},{t},{},{},{same}",
                f32::from_bits(data[j + 1]),
                f32::from_bits(data[j + 2])
            );
            if wide {
                let k = j + 16384;
                let b = data[k] == 1f32.to_bits();
                let matched = !gpu || data[k] == self.reference[k];
                blocked += b as usize;
                shadows += matched as usize;
                let _ = write!(self.csv, ",{b},{},{matched}", 0.5 + (i % 32) as f32 / 64.);
            }
            self.csv.push('\n');
        }
        self.status = if gpu {
            format!("GPU · {hits} hits · {exact}/1024 exact")
        } else {
            format!("CPU · {hits} hits")
        };
        if wide {
            self.status += &format!(" · {blocked} blocked · {shadows} matching shadows");
        }
    }
    fn poll(&mut self) -> Result<(), String> {
        if let Some((index, rx)) = &self.loading {
            let i = *index;
            match rx.try_recv() {
                Ok(files) => {
                    self.loading = None;
                    self.load(i, files?)?;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => return Ok(()),
                Err(_) => {
                    self.loading = None;
                    return Err("Loading cancelled".into());
                }
            }
        }
        if let (Some(sweep), Scene::Mesh(v)) = (&mut self.sweep, &self.scene) {
            if let Some((bins, score)) = sweep.advance(v) {
                self.sweep = None;
                self.variant = 0;
                if score
                    < Viewer::optimizer(&self.optimizer, 0, false)?.optimizer_stats(
                        self.interior,
                        false,
                        false,
                    )?[2]
                {
                    self.bins = bins;
                    self.variant = 1;
                }
                self.optimize()?;
            }
        }
        if let Some(job) = &self.readback {
            if let Some(result) = job.poll(&self.gpu) {
                self.readback = None;
                let words = result?;
                match &self.scene {
                    Scene::Mesh(_) => self.batch(&words, true),
                    Scene::Dragon(..) if !self.reference.is_empty() => {
                        let half = words.len() / 2;
                        let matched = self
                            .reference
                            .chunks_exact(5)
                            .enumerate()
                            .filter(|(i, r)| {
                                let j = i * 16 + 12;
                                words[j..j + 4] == r[..4]
                                    && (words[half + j] == 1f32.to_bits()) as u32 == r[4]
                            })
                            .count();
                        self.status =
                            format!("GPU · {matched}/17775 primary and shadow pairs match Rust");
                    }
                    Scene::Dragon(..) => self.pixels(
                        1280,
                        tinybvh_demo::dragon::dragon_pixels(
                            bytemuck::cast_slice(&words),
                            self.tick,
                        )?,
                    ),
                    Scene::Hair(_) => self.pixels(1280, scene::colors(words.into_iter())),
                    _ => {}
                }
                self.reference.clear();
            } else if !matches!(self.scene, Scene::Mesh(_)) {
                return Ok(());
            }
        }
        if matches!(self.scene, Scene::Xray(_)) && self.tick >= 8 {
            self.playing = false;
        }
        if self.playing && !self.dirty {
            self.tick += 1;
            self.dirty = true;
        }
        if !self.dirty {
            return Ok(());
        }
        self.dirty = false;
        self.started = Instant::now();
        let id = self.id();
        let mut pose = self.hud.pose();
        pose.truncate(5);
        pose.extend(self.offset);
        pose.push(self.zoom);
        example_pose(if self.moved { &pose } else { &[] });
        match &mut self.scene {
            Scene::Mesh(v) => {
                let width = if self.drag.is_some() { 480 } else { 1080 };
                let pixels = v.render(width, self.zoom, self.depth, self.mode as u8);
                self.pixels(width, pixels);
            }
            Scene::Xray(s)
                if self.tick == 1
                    && (self.drag.is_some() || self.hud_drag == "Cube" || self.turning) =>
            {
                let pixels = s.preview();
                self.pixels(100, pixels);
            }
            Scene::Ascii(_t, _) => {
                #[cfg(all(feature = "frame-tests", target_arch = "wasm32"))]
                platform::record(id, _t.as_bytes());
            }
            Scene::Dragon(s, ..) if self.compute.is_some() => {
                self.readback = Some(self.compute.as_mut().unwrap().sample(s, self.tick))
            }
            Scene::Hair(s) if self.compute.is_some() => {
                self.readback = Some(self.compute.as_mut().unwrap().trace(s))
            }
            s => {
                let (w, p) = s.cpu(id, self.tick)?;
                self.pixels(w, p);
            }
        }
        Ok(())
    }
}
