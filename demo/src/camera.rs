use glam::{Quat, Vec3};

pub fn rotation(yaw: f32, pitch: f32) -> Quat {
    Quat::from_rotation_z(yaw) * Quat::from_rotation_x(pitch)
}

// Orthographic orbit. Keep the picked point at its original screen coordinates.
#[derive(Clone, Copy)]
pub struct Camera {
    pub center: Vec3,
    pub pivot: Vec3,
    local: Vec3,
}

impl Camera {
    pub fn new(center: Vec3) -> Self {
        Self {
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
