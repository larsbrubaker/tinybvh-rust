// Draw AGG's shared camera overlay separately from the worker's ray-traced pixels.
use agg_gui::{Event, Framebuffer, GfxCtx, MouseButton, Point, Rect};
use agg_view3d::{
    camera::{OrbitMode, Projection},
    navigation::{HudElement, NavigationMode, PressKeys},
    MeshViewer,
};
use glam::{Quat, Vec3};

// Crop the top-right corner of a full-sized logical viewport.
const RECT: Rect = Rect::new(-180., -70., 360., 250.);

#[derive(Default)]
pub struct Hud(MeshViewer);

impl Hud {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn reset(&mut self, kind: u8) {
        self.0 = MeshViewer::default();
        self.0.camera.projection = if kind == 0 || kind == 8 {
            Projection::Orthographic
        } else {
            Projection::Perspective
        };
        self.0.camera.orientation = if kind == 0 {
            super::camera::rotation(-0.45, 1.05)
        } else if kind == 8 {
            // The optimizer mesh uses Y up and faces +Z.
            Quat::from_rotation_y(-0.36) * Quat::from_rotation_x(-0.12)
        } else {
            let view = match kind {
                7 => Vec3::new(-1., -0.1, 0.5),
                6 => Vec3::Z,
                1 => Vec3::new(0.826, -0.438, -0.356),
                2 => Vec3::new(0.83, -0.44, -0.36),
                4 => Vec3::new(0.350, -0.402, 0.717),
                5 => {
                    let height = 1f32 - 1. / 25.;
                    Vec3::new(-(1. - height * height).sqrt(), -height, 0.)
                }
                _ => Vec3::NEG_X,
            }
            .normalize();
            example_rotation(view)
        };
    }
    pub fn face_example(&mut self, direction: [f32; 3]) {
        self.0.camera.orientation = example_rotation(Vec3::from_array(direction));
    }
    pub fn pose(&self) -> Vec<f32> {
        let mut q = self.0.camera.orientation.to_array().to_vec();
        q.push((self.0.camera.projection == Projection::Perspective) as u8 as f32);
        q.push((self.0.camera.orbit_mode == OrbitMode::Turntable) as u8 as f32);
        q
    }
    pub fn restore(&mut self, p: &[f32], mode: &str) {
        self.0.camera.orientation = Quat::from_slice(p);
        self.0.camera.projection = if p[4] == 1. {
            Projection::Perspective
        } else {
            Projection::Orthographic
        };
        self.0.camera.orbit_mode = if p[5] == 1. {
            OrbitMode::Turntable
        } else {
            OrbitMode::Trackball
        };
        self.0.navigation.mode = NavigationMode::ALL
            .into_iter()
            .find(|m| m.name() == mode)
            .unwrap_or(NavigationMode::Rotate);
    }
    pub fn shortcut(&mut self, key: char) -> bool {
        match agg_view3d::ViewAction::from_key(key) {
            Some(a @ (agg_view3d::ViewAction::Ortho | agg_view3d::ViewAction::Trackball)) => {
                a.apply(&mut self.0);
                true
            }
            _ => false,
        }
    }
    pub fn mode(&self) -> String {
        self.0.navigation.mode.name().into()
    }
    pub fn active_mode(&self) -> String {
        self.0.navigation.active_mode().name().into()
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
        self.0.navigation.begin_scene_drag(
            Point::new(x, y),
            PressKeys {
                middle_button: button == 1,
                right_button: button == 2,
                control,
                shift,
                alt,
            },
        );
    }
    pub fn end_drag(&mut self) {
        self.0.navigation.end_scene_drag();
    }
    pub fn orbit(&mut self, x: f32, y: f32) {
        self.0.navigation.cancel_turn();
        self.0.camera.orbit_drag(x, y);
    }
    pub fn step(&mut self, dt: f32) -> bool {
        self.0.navigation.step(&mut self.0.camera, dt)
    }
    pub fn hit(&self, x: f64, y: f64) -> String {
        match self.0.navigation.control_at(RECT, Point::new(x, 180. - y)) {
            Some(HudElement::Home) => "Home",
            Some(HudElement::ZoomToSelection) => "Fit",
            Some(HudElement::Mode(NavigationMode::PartSelect)) => "Select",
            Some(HudElement::Mode(m)) => m.name(),
            Some(HudElement::TumbleCube) => "Cube",
            Some(HudElement::Turntable) => "Turntable",
            Some(HudElement::Projection) => "Projection",
            None => "",
        }
        .into()
    }
    pub fn pointer(&mut self, kind: u8, x: f64, y: f64) {
        let pos = Point::new(x, 180. - y);
        let button = MouseButton::Left;
        let modifiers = Default::default();
        let event = match kind {
            0 => Event::MouseDown {
                pos,
                button,
                modifiers,
            },
            1 => Event::MouseMove { pos },
            2 => Event::MouseUp {
                pos,
                button,
                modifiers,
            },
            _ => Event::MouseCaptureLost,
        };
        self.0.on_navigation_event(RECT, &event);
    }
    pub fn paint(&mut self) -> Vec<u8> {
        let old_scale = agg_gui::device_scale();
        agg_gui::device_scale::set_device_scale(2.);
        let mut fb = Framebuffer::new(360, 360);
        let mut ctx = GfxCtx::new(&mut fb);
        ctx.scale(2., 2.);
        self.0.navigation.paint(&mut ctx, RECT, &self.0.camera);
        let mut pixels = fb.pixels_flipped();
        agg_gui::device_scale::set_device_scale(old_scale);
        agg_gui::framebuffer::unpremultiply_rgba_inplace(&mut pixels);
        pixels
    }
}

// The upstream examples are Y-up and write their first scanline at the top.
// Map (x,y,z) to CAD coordinates (x,z,-y) so world up on screen is +Z.
pub fn example_rotation(view: Vec3) -> Quat {
    let back = Vec3::new(-view.x, -view.z, view.y);
    let right = Vec3::Z.cross(back).normalize();
    Quat::from_mat3(&glam::Mat3::from_cols(right, back.cross(right), back)).normalize()
}

// Each worker owns one upstream example. Resolve its optional navigation
// transform once per frame, before generating any primary rays.
thread_local! {
    static OVERRIDE: std::cell::Cell<Option<[f32;8]>> = const { std::cell::Cell::new(None) };
}

pub fn example_pose(pose: &[f32]) {
    OVERRIDE.set(pose.try_into().ok());
}

pub struct Lens {
    pub eye: Vec3,
    pub dir: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub ortho: bool,
}

pub fn lens(eye: Vec3, dir: Vec3) -> Option<Lens> {
    lens_at(eye, dir, 18.)
}

pub fn lens_at(eye: Vec3, dir: Vec3, focus: f32) -> Option<Lens> {
    let p = OVERRIDE.get()?;
    let q = Quat::from_slice(&p);
    let to_scene = |axis| {
        let v: Vec3 = q * axis;
        Vec3::new(v.x, -v.z, v.y)
    };
    let (right, up, forward) = (
        to_scene(Vec3::X),
        to_scene(Vec3::NEG_Y),
        to_scene(Vec3::NEG_Z),
    );

    let center = eye + dir * focus + right * p[5] + up * p[6];
    let ortho = p[4] == 0.;
    let scale = if ortho { focus / 1.2 } else { 1. } / p[7];
    Some(Lens {
        eye: center - forward * focus,
        dir: forward,
        right: right * scale,
        up: up * (0.8 * scale),
        ortho,
    })
}
