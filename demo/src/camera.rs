use glam::{Quat, Vec3};

pub fn rotation(yaw: f32, pitch: f32) -> Quat {
    Quat::from_rotation_z(yaw) * Quat::from_rotation_x(pitch)
}

// Orbit. Keep the picked point at its original screen coordinates.
#[derive(Clone, Copy)]
pub struct Camera {
    pub rot: Quat,
    pub units: f32,
    pub perspective: bool,
    pub center: Vec3,
    pub pivot: Vec3,
    pub local: Vec3,
}

impl Camera {
    pub fn new(center: Vec3) -> Self {
        Self {
            units: 1.,
            rot: rotation(-0.45, 1.05),
            perspective: false,
            center,
            pivot: center,
            local: Vec3::ZERO,
        }
    }
    pub fn pick(&mut self, rot: Quat, local: Vec3) {
        self.pivot = self.center + rot * local;
        self.local = local;
    }
    pub fn orbit(&mut self, rot: Quat) {
        self.center = self.pivot - rot * self.local;
    }
}

#[test]
fn off_center_pick_stays_under_pointer() {
    let mut camera = Camera::new(Vec3::new(0.2, 0.7, -0.5));
    let local = Vec3::new(0.5, -0.7, 0.25);
    camera.pick(rotation(0.3, 1.), local);
    let after = rotation(-0.8, 1.3);
    camera.orbit(after);
    let projected = after.conjugate() * (camera.pivot - camera.center);
    assert!(projected.abs_diff_eq(local, 1e-6));
}

impl Camera {
    pub fn ray(&self, x: f32, y: f32) -> tinybvh_rust::Ray {
        let (o, d) = if self.perspective {
            (Vec3::Z * 4., Vec3::new(x, y, -4.).normalize())
        } else {
            (Vec3::new(x, y, 4.), -Vec3::Z)
        };
        tinybvh_rust::Ray::new(
            (self.center + self.rot * o * self.units).to_array(),
            (self.rot * d).to_array(),
            tinybvh_rust::FAR,
        )
    }
    pub fn project(&self, p: Vec3) -> Vec3 {
        let v = self.rot.conjugate() * (p - self.center) / self.units;
        if self.perspective {
            v * (4. / (4. - v.z).max(0.01))
        } else {
            v
        }
    }
}

#[test]
fn projection_inverts_primary_rays() {
    let mut c = Camera::new(Vec3::ONE);
    for (units, perspective) in [(1., true), (1., false), (4.25, true), (4.25, false)] {
        c.units = units;
        c.perspective = perspective;
        let r = c.ray(0.6, -0.3);
        let p = c.project(Vec3::from(r.origin) + Vec3::from(r.direction) * 2.);
        assert!((p.x - 0.6).abs() < 1e-5 && (p.y + 0.3).abs() < 1e-5);
    }
}
