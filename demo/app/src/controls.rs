// AGG owns focus, popups, capture, keyboard input and widget painting.
// Dispatch changes before rendering so callbacks never borrow the widget tree.
use super::*;
use agg_gui::{Button, Checkbox, ComboBox, ComboBoxStyle, Label, SegmentedControl, Slider};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

enum Action {
    Scene(usize),
    Builder(usize),
    Hierarchy(usize),
    Visualization(usize),
    Viewpoint(usize),
    Depth(usize),
    Mode(usize),
    Probe(bool),
    Release,
    Compare,
    Close,
    Reset,
    Open(platform::Pick),
    Play,
    Step,
    Variant(usize),
    Rays(usize),
    Bins(f64),
    Sweep,
    Cancel,
}
#[derive(Clone, Default)]
struct Queue(Rc<RefCell<Vec<Action>>>);
impl Queue {
    fn send(&self, a: Action) {
        self.0.borrow_mut().push(a);
        agg_gui::animation::request_draw();
    }
}
#[derive(PartialEq)]
struct Layout {
    bounds: Rect,
    model: usize,
    pending: Option<usize>,
    pinned: bool,
    playing: bool,
    refined: bool,
    csv: bool,
    comparison: bool,
    sweep: bool,
}
#[derive(Default)]
pub(crate) struct Controls {
    layout: Option<Layout>,
    queue: Queue,
    variant: Rc<Cell<usize>>,
    labels: Vec<(usize, Rect, String)>,
}
impl Controls {
    pub(crate) fn invalidate(&mut self) {
        self.layout = None;
    }
}
impl Explorer {
    pub(super) fn apply_actions(&mut self) {
        let actions = std::mem::take(&mut *self.controls.queue.0.borrow_mut());
        for a in actions {
            match a {
                Action::Scene(i) => {
                    if i < MODELS.len() {
                        #[cfg(target_arch = "wasm32")]
                        platform::remember("scene", MODELS[i].0);
                        self.choose(i)
                    } else {
                        self.loading = None;
                        self.status.clear()
                    }
                }
                Action::Hierarchy(i) | Action::Visualization(i) | Action::Viewpoint(i) => {
                    if let Scene::Xray(s) = &mut self.scene {
                        match a {
                            Action::Hierarchy(_) => s.wide = i == 1,
                            Action::Visualization(_) => s.heat = i == 1,
                            _ => s.camera = i,
                        }
                        #[cfg(target_arch = "wasm32")]
                        {
                            let key = match a {
                                Action::Hierarchy(_) => "xray.wide",
                                Action::Visualization(_) => "xray.heat",
                                _ => "xray.camera",
                            };
                            platform::remember(key, &i.to_string());
                        }
                        if matches!(a, Action::Viewpoint(_)) {
                            self.reset();
                        } else {
                            self.tick = 1;
                            self.playing = false;
                            self.dirty = true;
                        }
                        self.controls.invalidate();
                    }
                }
                Action::Builder(i) => {
                    if let Scene::Mesh(v) = &mut self.scene {
                        self.builder = i;
                        let start = Instant::now();
                        v.rebuild(i as u8);
                        self.status = format!(
                            "{} · built in {:.2} ms",
                            BUILDERS[i],
                            start.elapsed().as_secs_f64() * 1000.
                        );
                        self.probe.clear();
                        self.pinned = false;
                        self.dirty = true;
                    }
                }
                Action::Depth(i) => {
                    self.depth = i as i32 - 1;
                    self.dirty = true;
                }
                Action::Mode(i) => {
                    self.mode = i;
                    self.dirty = true;
                }
                Action::Probe(on) => {
                    self.show_probe = on;
                    self.probe.clear();
                }
                Action::Release => {
                    self.pinned = false;
                    self.probe.clear();
                }
                Action::Compare => self.comparison = Some(vec![]),
                Action::Close => self.comparison = None,
                Action::Open(rx) => self.pick = Some(rx),
                Action::Reset => self.reset(),
                Action::Play => self.playing = !self.playing,
                Action::Step => {
                    if self.readback.is_none()
                        && (!matches!(self.scene, Scene::Xray(_)) || self.tick < 8)
                    {
                        self.playing = false;
                        self.tick += 1;
                        self.dirty = true;
                    }
                }
                Action::Sweep => {
                    if let Scene::Mesh(v) = &self.scene {
                        self.probe.clear();
                        match tinybvh_demo::OptimizerSweep::new(v, self.interior) {
                            Ok(s) => self.sweep = Some(s),
                            Err(e) => self.status = e,
                        }
                    }
                }
                Action::Cancel => self.sweep = None,
                _ => {
                    match a {
                        Action::Variant(i) => self.variant = i,
                        Action::Rays(i) => self.interior = i != 0,
                        Action::Bins(v) => {
                            self.variant = 1;
                            self.bins = (v * 2.).round() as u32;
                        }
                        _ => unreachable!(),
                    }
                    self.controls.variant.set(self.variant);
                    if let Err(e) = self.optimize() {
                        self.status = e;
                    }
                }
            }
        }
    }
    fn add(&mut self, b: Rect, mut widget: impl Widget + 'static) {
        let size = widget.layout(Size::new(b.width, b.height));
        let height = size.height.min(b.height);
        widget.set_bounds(Rect::new(
            b.x,
            b.y + (b.height - height) / 2.,
            b.width,
            height,
        ));
        self.children.push(Box::new(widget));
    }
    fn button(&mut self, b: Rect, name: &str, click: impl FnMut() + 'static) {
        self.add(
            b,
            Button::new(name, self.font.clone())
                .with_font_size(14.)
                .with_min_size(Size::new(b.width, b.height))
                .on_click(click),
        );
    }
    fn command(&mut self, row: usize, name: &str, action: fn() -> Action) {
        let q = self.controls.queue.clone();
        self.button(self.slot(row), name, move || q.send(action()));
    }
    fn combo(
        &mut self,
        row: usize,
        options: Vec<impl Into<String>>,
        selected: usize,
        action: fn(usize) -> Action,
    ) {
        let q = self.controls.queue.clone();
        let mut combo = ComboBox::new(options, selected, self.font.clone())
            .with_font_size(14.)
            .with_max_height(396.)
            .with_style(ComboBoxStyle {
                height: Some(35.),
                ..Default::default()
            })
            .on_change(move |i| q.send(action(i)));
        if row == 1 && self.id() == "optimizer" {
            self.controls.variant.set(self.variant);
            combo = combo.with_selected_cell(self.controls.variant.clone());
        }
        self.add(self.slot(row), combo);
    }
    fn text(&mut self, b: Rect, text: &str, size: f64, color: Color) {
        self.add(
            b,
            Label::new(text, self.font.clone())
                .with_font_size(size)
                .with_color(color)
                .with_ellipsis_if_clipped(true),
        );
    }
    fn build_controls(&mut self) {
        let palette = agg_gui::theme::current_visuals();
        let h = self.bounds.height;
        let x = self.panel();
        let queue = self.controls.queue.clone();
        if self.comparison.is_some() {
            let close = queue.clone();
            self.button(
                Rect::new(self.bounds.width / 2. + 251., h / 2. + 260., 112., 30.),
                "Close ×",
                move || close.send(Action::Close),
            );
            return;
        }
        let mut models: Vec<_> = MODELS.iter().map(|m| m.1.to_string()).collect();
        if self.model == models.len() {
            models.push(self.custom.clone());
        }
        self.combo(
            0,
            models,
            self.loading.as_ref().map_or(self.model, |l| l.0),
            Action::Scene,
        );
        if matches!(self.scene, Scene::Mesh(_)) {
            let depth = std::iter::once("Hide hierarchy".into())
                .chain((0..=9).map(|n| format!("Boxes · level {n}")))
                .collect::<Vec<String>>();
            if self.id() == "optimizer" {
                if self.sweep.is_some() {
                    self.command(2, "Cancel search", || Action::Cancel);
                } else {
                    self.combo(1, VARIANTS.to_vec(), self.variant, Action::Variant);
                    self.combo(
                        2,
                        vec!["256 object rays", "256 interior rays"],
                        self.interior as usize,
                        Action::Rays,
                    );
                    let bins = queue.clone();
                    // Slider reserves 44 px for the value. Keep the unit separate
                    // so the largest setting (127.5) fits without truncation.
                    let row = self.slot(3);
                    self.text(
                        Rect::new(row.x, row.y, 36., row.height),
                        "Bins",
                        14.,
                        palette.text_color,
                    );
                    self.add(
                        Rect::new(row.x + 40., row.y, row.width - 40., row.height),
                        Slider::new(self.bins as f64 * 0.5, 8., 127.5, self.font.clone())
                            .with_step(0.5)
                            .with_decimals(1)
                            .with_show_value(true)
                            .on_change(move |v| bins.send(Action::Bins(v))),
                    );
                    self.command(4, "Find best of 240 settings", || Action::Sweep);
                }
                self.combo(5, depth, (self.depth + 1) as usize, Action::Depth);
            } else {
                self.combo(1, BUILDERS.to_vec(), self.builder, Action::Builder);
                self.combo(2, depth, (self.depth + 1) as usize, Action::Depth);
                if self.pinned {
                    self.command(3, "Release pinned ray", || Action::Release);
                } else {
                    let probe = queue.clone();
                    self.add(
                        self.slot(3),
                        Checkbox::new("Probe boxes", self.font.clone(), self.show_probe)
                            .with_min_size(Size::new(226., 35.))
                            .with_label_color(palette.text_color)
                            .with_font_size(14.)
                            .on_change(move |b| probe.send(Action::Probe(b))),
                    );
                }
                self.command(4, "Compare BVHs", || Action::Compare);
                if !self.csv.is_empty() {
                    let csv = self.csv.clone();
                    self.button(self.slot(5), "Save 1,024 rays as CSV", move || {
                        platform::save(csv.clone())
                    });
                }
            }
            let mode = queue.clone();
            self.add(
                Rect::new(x - 248., h - 94., 228., 32.),
                SegmentedControl::new(
                    MODES.to_vec(),
                    Rc::new(Cell::new(self.mode)),
                    self.font.clone(),
                )
                .with_fit_width(false)
                .with_min_size(Size::new(228., 32.))
                .with_font_size(14.)
                .on_change(move |i| mode.send(Action::Mode(i))),
            );
        } else if let Scene::Xray(s) = &self.scene {
            let (wide, heat, camera) = (s.wide, s.heat, s.camera);
            self.combo(
                1,
                vec!["DOBB · Oriented", "MBVH8 · Axis aligned"],
                wide as usize,
                Action::Hierarchy,
            );
            self.combo(
                2,
                vec!["Leaf X-ray", "Traversal heatmap"],
                heat as usize,
                Action::Visualization,
            );
            self.combo(
                3,
                (1..=25).map(|i| format!("Viewpoint {i} of 25")).collect(),
                camera,
                Action::Viewpoint,
            );
            if heat && self.tick < 8 {
                self.command(
                    4,
                    if self.playing {
                        "Pause"
                    } else {
                        "Refine to 8 samples"
                    },
                    || Action::Play,
                );
                self.command(5, "Add sample", || Action::Step);
            }
        } else if matches!(self.id(), "collide" | "pt" | "wavefront")
            || (self.id() == "gpu2" && self.compute.is_some())
        {
            let animation = self.id() == "collide";
            self.command(
                1,
                if self.playing {
                    "Pause"
                } else if animation {
                    "Play"
                } else {
                    "Refine"
                },
                || Action::Play,
            );
            self.command(2, if animation { "Step" } else { "Add sample" }, || {
                Action::Step
            });
        }
        let reset = queue.clone();
        self.button(
            Rect::new(x - 127., 23., 106., 32.),
            "Reset view",
            move || reset.send(Action::Reset),
        );
        self.button(
            Rect::new(x + 12., 60., PANEL - 42., 35.),
            "Open binary STL…",
            move || queue.send(Action::Open(platform::pick())),
        );
        self.text(
            Rect::new(29., h - 50., 162., 36.),
            "TinyBVH",
            22.,
            palette.text_link,
        );
        self.text(
            Rect::new(29., h - 90., 168., 30.),
            "Ray explorer",
            17.,
            palette.text_color,
        );
        self.text(
            Rect::new(x + 13., h - 52., 200., 28.),
            "SCENE",
            14.,
            palette.text_link,
        );
        self.text(
            Rect::new(27., 23., x - 162., 32.),
            "Drag to orbit  ·  Middle drag to pan  ·  Scroll to zoom",
            13.,
            palette.text_dim,
        );
        self.text(
            Rect::new(x + 15., 23., 227., 32.),
            "Drop a binary STL to open",
            13.,
            palette.text_dim,
        );
        for (b, color) in [
            (
                Rect::new(
                    (x - 384.).max(182.),
                    h - 49.,
                    (x - 204.).clamp(1., 364.),
                    30.,
                ),
                palette.text_link,
            ),
            (Rect::new(28., 56., x - 56., 25.), palette.text_link),
            (Rect::new(x + 15., h - 389., 226., 25.), palette.text_color),
            (Rect::new(x + 15., h - 415., 226., 25.), palette.text_color),
            (Rect::new(x + 15., h - 441., 226., 25.), palette.text_dim),
            (self.slot(1), palette.text_link),
        ] {
            self.controls
                .labels
                .push((self.children.len(), b, String::new()));
            self.text(b, "", 14., color);
        }
    }
    pub(super) fn sync_controls(&mut self) {
        let layout = Layout {
            bounds: self.bounds,
            model: self.model,
            pending: self.loading.as_ref().map(|l| l.0),
            pinned: self.pinned,
            playing: self.playing,
            refined: matches!(self.scene, Scene::Xray(_)) && self.tick >= 8,
            csv: !self.csv.is_empty(),
            comparison: self.comparison.is_some(),
            sweep: self.sweep.is_some(),
        };
        if self.controls.layout.as_ref() != Some(&layout) {
            self.controls.layout = Some(layout);
            self.children.clear();
            self.controls.labels.clear();
            self.build_controls();
        }
        if self.comparison.is_some() {
            return;
        }
        let rate = if self.width > 0 && self.ms > 0. {
            let rays = self.frame.len() as f64 / 4000. / self.ms;
            let kind = if matches!(self.scene, Scene::Mesh(_)) {
                ""
            } else {
                "primary "
            };
            format!(
                "{rays:.2} {kind}MRays/s   ·   {:.1} ms   ·   {} × {}",
                self.ms,
                self.width,
                self.frame.len() as u32 / 4 / self.width
            )
        } else {
            String::new()
        };
        let status = if let Scene::Xray(s) = &self.scene {
            if !self.status.is_empty() {
                self.status.clone()
            } else if s.heat {
                "Red · nodes     Green · triangles     Blue · boxes".into()
            } else {
                "Brighter pixels indicate more leaf tests".into()
            }
        } else if self.probe.len() >= 3 && self.id() != "optimizer" {
            format!(
                "Face {}    Depth {}    {} boxes    {} triangle tests",
                self.probe[0],
                self.probe[1],
                (self.probe.len() - 3) / 16,
                self.probe[2]
            )
        } else {
            self.status.clone()
        };
        let mut count = format!("{} nodes", self.scene.nodes());
        let mut frame = format!("Frame {}", self.tick);
        let detail = match &self.scene {
            Scene::Mesh(m) => format!("{} triangles", m.triangles()),
            Scene::Voxel(v) => {
                count = format!("{} bricks", v.nodes());
                format!("{} voxels", v.voxels())
            }
            Scene::Xray(s) => {
                let primaries = (self.frame.len() / 4).max(1) as f64;
                frame = format!("{} spp", self.tick);
                count = format!("{:.1} box tests / primary", s.work[2] as f64 / primaries);
                format!(
                    "{:.1} nodes · {:.1} triangles",
                    s.work[0] as f64 / primaries,
                    s.work[1] as f64 / primaries
                )
            }
            Scene::Path(p) => {
                frame = format!("{} spp", p.samples());
                format!("{} triangles", p.triangles())
            }
            Scene::Wave(w) => {
                frame = format!("{} spp", w.samples());
                format!("{} triangles", w.triangles())
            }
            _ => String::new(),
        };
        #[cfg(not(target_arch = "wasm32"))]
        let threads = rayon::current_num_threads();
        #[cfg(target_arch = "wasm32")]
        let threads = 1;
        let summary = format!(
            "{threads} CPU thread{}   ·   {frame}",
            if threads == 1 { "" } else { "s" }
        );
        let progress = self.sweep.as_ref().map_or_else(String::new, |s| {
            format!("Testing settings · {} / 240", s.completed())
        });
        for ((i, b, last), value) in self
            .controls
            .labels
            .iter_mut()
            .zip([rate, status, detail, count, summary, progress])
        {
            if *last != value {
                let w = &mut self.children[*i];
                w.set_label_text(&value);
                w.layout(Size::new(b.width, b.height));
                w.set_bounds(*b);
                *last = value;
            }
        }
    }
}
