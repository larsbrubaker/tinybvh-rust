#[path = "comparison.rs"]
mod comparison;
#[path = "controls.rs"]
pub(crate) mod controls;
use super::*;
use agg_gui::{draw_ctx::DrawCtx, event::Key, Color, Event, EventResult, MouseButton, Size};
const BUILDERS: [&str; 10] = [
    "Midpoint",
    "Binned SAH",
    "Full sweep",
    "H-PLOC",
    "NEON",
    "Bonsai",
    "Spatial splits",
    "Optimized",
    "Pre-split",
    "Oriented BVH8",
];
const MODES: [&str; 3] = ["Shaded", "Depth", "Cost"];
const VARIANTS: [&str; 3] = ["Baseline", "Spatial bin sweep", "Proposal"];
const PANEL: f64 = 268.;
fn label(c: &mut dyn DrawCtx, text: &str, x: f64, y: f64, size: f64, color: Color) {
    c.set_font_size(size);
    c.set_fill_color(color);
    c.fill_text(text, x, y);
}
fn fill(c: &mut dyn DrawCtx, b: Rect, color: Color) {
    c.set_fill_color(color);
    c.begin_path();
    c.rounded_rect(b.x, b.y, b.width, b.height, 7.);
    c.fill();
}
impl Explorer {
    fn panel(&self) -> f64 {
        self.bounds.width - PANEL
    }
    fn slot(&self, i: usize) -> Rect {
        Rect::new(
            self.panel() + 12.,
            self.bounds.height - 103. - i as f64 * 43.,
            PANEL - 42.,
            35.,
        )
    }
    fn view(&self) -> Rect {
        let ratio = if self.width == 0 {
            1.5
        } else {
            self.width as f64 * self.width as f64 * 4. / self.frame.len() as f64
        };
        let w = (self.panel() - 38.)
            .min((self.bounds.height - 175.) * ratio)
            .max(1.);
        Rect::new(
            (self.panel() - w) / 2.,
            (self.bounds.height - w / ratio) / 2. - 6.,
            w,
            w / ratio,
        )
    }
    fn inspect(&mut self, p: Point) {
        let v = self.view();
        if !v.contains(p) {
            self.probe.clear();
            return;
        }
        if let Scene::Mesh(mesh) = &self.scene {
            self.probe = mesh.probe(
                ((p.x - v.center().x) / v.height) as f32,
                ((p.y - v.center().y) / v.height) as f32,
                self.zoom,
            );
        }
    }
    fn overlay(&self, c: &mut dyn DrawCtx, v: Rect) {
        if self.probe.len() < 3 {
            return;
        }
        c.save();
        c.clip_rect(v.x, v.y, v.width, v.height);
        c.set_line_width(1.);
        c.set_stroke_color(Color::rgba(0.33, 0.9, 0.83, 0.4));
        c.begin_path();
        for b in self.probe[3..].chunks_exact(16) {
            let point = |i: usize| {
                (
                    v.center().x + v.height * b[2 * i] as f64,
                    v.center().y + v.height * b[2 * i + 1] as f64,
                )
            };
            for i in 0..8 {
                for d in [1, 2, 4] {
                    if i & d == 0 {
                        let (a, b) = point(i);
                        let (x, y) = point(i | d);
                        c.move_to(a, b);
                        c.line_to(x, y);
                    }
                }
            }
        }
        c.stroke();
        c.restore();
    }
}
impl Widget for Explorer {
    fn type_name(&self) -> &'static str {
        "RayExplorer"
    }
    fn bounds(&self) -> Rect {
        self.bounds
    }
    fn set_bounds(&mut self, b: Rect) {
        self.bounds = b;
    }
    fn children(&self) -> &[Box<dyn Widget>] {
        &self.children
    }
    fn children_mut(&mut self) -> &mut Vec<Box<dyn Widget>> {
        &mut self.children
    }
    fn layout(&mut self, available: Size) -> Size {
        self.sync_controls();
        available
    }
    fn is_focusable(&self) -> bool {
        true
    }
    fn needs_draw(&self) -> bool {
        self.sweep.is_some()
            || self.children.iter().any(|w| w.needs_draw())
            || self.loading.is_some()
            || self.dirty
            || self.playing
            || self.turning
            || self.readback.is_some()
            || self.pick.is_some()
            || self
                .comparison
                .as_ref()
                .is_some_and(|r| r.len() < BUILDERS.len())
    }
    fn paint(&mut self, c: &mut dyn DrawCtx) {
        // Check the OS even while the scene is stationary.
        let preference = agg_gui::system_theme::system_theme_cached();
        if agg_gui::theme::current_visuals().is_dark()
            != (preference == agg_gui::ThemePreference::Dark)
        {
            agg_gui::theme::set_visuals(agg_gui::Visuals::for_preference(preference));
            self.controls.invalidate();
        }
        agg_gui::animation::request_draw_after(agg_gui::system_theme::SYSTEM_THEME_REFRESH);
        let palette = agg_gui::theme::current_visuals();
        self.apply_actions();
        if let Some(rx) = &self.pick {
            if let Ok(file) = rx.try_recv() {
                self.pick = None;
                if let Some((name, bytes)) = file {
                    self.stl(name, &bytes);
                }
            }
        }
        if self.turning {
            self.turning = self.hud.step(1. / 60.);
            self.change();
        }
        if let Err(e) = self.poll() {
            self.status = e;
            self.playing = false;
            self.dirty = false;
        }
        let h = self.bounds.height;
        let x = self.panel();
        c.set_font(self.font.clone());
        fill_rect(c, Rect::new(0., 0., self.bounds.width, h), palette.bg_color);
        fill(c, Rect::new(12., 12., x - 24., h - 24.), palette.panel_fill);
        fill(
            c,
            Rect::new(x - 3., 12., PANEL - 9., h - 24.),
            palette.panel_fill,
        );
        let v = self.view();
        if let Scene::Ascii(t, _) = &self.scene {
            let step = (v.width / 122.).min(v.height / 64.);
            for (i, line) in t.lines().enumerate() {
                for (j, ch) in line.chars().enumerate() {
                    if ch != ' ' {
                        label(
                            c,
                            &ch.to_string(),
                            v.x + j as f64 * step,
                            v.top() - (i + 1) as f64 * step * 1.2,
                            step * 1.2,
                            palette.text_color,
                        );
                    }
                }
            }
        } else {
            if self.width > 0 {
                c.draw_image_rgba_arc(
                    &self.frame,
                    self.width,
                    self.frame.len() as u32 / 4 / self.width,
                    v.x,
                    v.y,
                    v.width,
                    v.height,
                );
            }
            self.overlay(c, v);
            // The borrowed-image cache samples transparent edge bytes and can
            // reuse an old orientation when the allocator recycles a buffer.
            let hud = Arc::new(self.hud.paint());
            #[cfg(all(feature = "frame-tests", target_arch = "wasm32"))]
            platform::record_cube(&hud);
            c.draw_image_rgba_arc(&hud, 360, 360, v.right() - 180., v.top() - 180., 180., 180.);
        }
        self.sync_controls();
        if self.comparison.is_some() {
            self.paint_comparison(c);
        }
        if self.needs_draw() {
            agg_gui::animation::request_draw();
        }
    }
    fn on_event(&mut self, e: &Event) -> EventResult {
        self.input(e)
    }
}
impl Explorer {
    fn input(&mut self, e: &Event) -> EventResult {
        use EventResult::*;
        if self.comparison.is_some() {
            if matches!(
                e,
                Event::MouseDown { .. }
                    | Event::KeyDown {
                        key: Key::Escape,
                        ..
                    }
            ) {
                self.comparison = None;
                return Consumed;
            }
            return Ignored;
        }
        let v = self.view();
        let hud_xy = |p: Point| (p.x - v.right() + 180., v.top() - p.y);
        match e {
            Event::MouseDown {
                pos,
                button,
                modifiers,
            } => {
                if !v.contains(*pos) {
                    return Ignored;
                }
                let (x, y) = hud_xy(*pos);
                self.hud_drag = self.hud.hit(x, y);
                if !self.hud_drag.is_empty() {
                    self.hud.pointer(0, x, y);
                    return Consumed;
                }
                let b = match button {
                    MouseButton::Middle => 1,
                    MouseButton::Right => 2,
                    _ => 0,
                };
                self.hud.begin_drag(
                    pos.x,
                    pos.y,
                    b,
                    modifiers.ctrl || modifiers.meta,
                    modifiers.shift,
                    modifiers.alt,
                );
                self.drag = Some((*pos, *pos, self.hud.active_mode()));
                if let Scene::Mesh(mesh) = &mut self.scene {
                    mesh.pick(
                        ((pos.x - v.center().x) / v.height) as f32,
                        ((pos.y - v.center().y) / v.height) as f32,
                        self.zoom,
                    );
                }
            }
            Event::MouseMove { pos } => {
                let (x, y) = hud_xy(*pos);
                if !self.hud_drag.is_empty() {
                    self.hud.pointer(1, x, y);
                    if self.hud_drag == "Cube" {
                        self.change();
                    }
                    return Consumed;
                }
                if let Some((start, last, mode)) = &mut self.drag {
                    let dx = ((pos.x - last.x) / v.height) as f32;
                    let dy = ((pos.y - last.y) / v.height) as f32;
                    if *start == *last && (pos.x - start.x).hypot(pos.y - start.y) < 3. {
                        return ConsumedQuiet;
                    }
                    *last = *pos;
                    match mode.as_str() {
                        "Translate" => {
                            if let Scene::Mesh(mesh) = &mut self.scene {
                                mesh.pan(dx / (0.39 * self.zoom), dy / (0.39 * self.zoom));
                            } else {
                                self.offset[0] -= dx * 30. / self.zoom;
                                self.offset[1] += dy * 24. / self.zoom;
                            }
                        }
                        "Scale" => self.zoom = (self.zoom * (dy * 6.).exp()).clamp(0.08, 40.),
                        _ => self.hud.orbit(-dx / 0.225, dy / 0.225),
                    }
                    self.change();
                } else {
                    self.hud.pointer(1, x, y);
                    if self.show_probe && !self.pinned && self.sweep.is_none() {
                        self.inspect(*pos);
                    }
                }
            }
            Event::MouseUp { pos, .. } => {
                if !self.hud_drag.is_empty() {
                    let (x, y) = hud_xy(*pos);
                    let action = std::mem::take(&mut self.hud_drag);
                    self.hud.pointer(2, x, y);
                    match action.as_str() {
                        "Home" | "Fit" => self.reset(),
                        "Cube" => {
                            self.turning = true;
                            self.change();
                        }
                        "Projection" | "Turntable" => self.change(),
                        _ => {}
                    }
                } else if let Some((start, last, _)) = self.drag.take() {
                    self.hud.end_drag();
                    if start == last && self.show_probe {
                        self.inspect(*pos);
                        self.pinned = !self.pinned && !self.probe.is_empty();
                    } else {
                        self.dirty = true;
                    }
                }
            }
            Event::MouseCaptureLost | Event::FocusLost => {
                self.hud.end_drag();
                self.hud.pointer(3, 0., 0.);
                let cube_drag = std::mem::take(&mut self.hud_drag) == "Cube";
                if self.drag.take().is_some() || cube_drag {
                    self.dirty = true;
                }
            }
            Event::MouseWheel { pos, delta_y, .. } if v.contains(*pos) => {
                self.zoom = (self.zoom * (*delta_y as f32 * 0.15).exp()).clamp(0.08, 40.);
                self.change();
            }
            Event::KeyDown { key, .. } => match key {
                Key::Home | Key::Char('0' | 'f') => self.reset(),
                Key::Escape => {
                    self.pinned = false;
                    self.probe.clear();
                }
                Key::Char(k) if self.hud.shortcut(*k) => self.change(),
                _ => return Ignored,
            },
            Event::FileDropped { paths, .. } if !paths.is_empty() => self.open(&paths[0]),
            Event::FileDataDropped { files, .. } if !files.is_empty() => {
                self.stl(files[0].name.clone(), &files[0].bytes)
            }
            _ => return Ignored,
        }
        Consumed
    }
}

fn fill_rect(c: &mut dyn DrawCtx, b: Rect, color: Color) {
    // clear_rect takes physical pixels. Paths follow the same transform as labels.
    c.set_fill_color(color);
    c.begin_path();
    c.rect(b.x, b.y, b.width, b.height);
    c.fill();
}
