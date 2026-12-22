// Use original mesh coordinates for both the optimizer and the inspected
// hierarchy. Fitting the camera leaves all builder and ray inputs unchanged.
use super::{Camera, Hierarchy, Scene, Viewer};
use tinybvh_rust::{BuildSettings, CpuKernel};

#[allow(dead_code)]
#[path = "../../examples/optimizer/scene.rs"]
mod scene;

impl Viewer {
    /// Zero selects the baseline. Other values are twice the displayed
    /// bin count, so the low bit selects alternating levels.
    pub fn optimizer(bytes: &[u8], bins: u32, proposal: bool) -> Result<Viewer, String> {
        if bins != 0 && !(16..=255).contains(&bins) {
            return Err("Invalid bin count".into());
        }
        let mesh = scene::parse(bytes).map_err(|e| e.to_string())?;
        if mesh.len() != 15488 || mesh.iter().flatten().flatten().any(|x| !x.is_finite()) {
            return Err("Expected the pinned Suzanne mesh".into());
        }
        let scene = Scene::new(mesh, |m| {
            let tree = scene::build(m, settings(), bins);
            Hierarchy::Binary(if proposal {
                scene::proposal(&tree)
            } else {
                tree
            })
        });
        let tree = scene.borrow_dependent();
        let mut camera = Camera::new(tree.center());
        camera.units = 4.25;
        let levels = tree.levels();
        Ok(Self(scene, levels, camera))
    }

    /// Return stage-one mean traversal costs in half-bin order, from
    /// 8 through 127.5. Use one representative ray set for all builds.
    pub fn optimizer_sweep(
        &self,
        interior: bool,
        reverse: bool,
        fused: bool,
    ) -> Result<Vec<f32>, String> {
        let mesh = self.0.borrow_owner();
        let rays =
            scene::representative(mesh, settings(), CpuKernel::Scalar, interior, 256, reverse)
                .map_err(str::to_owned)?;
        Ok((16..=255)
            .map(|bins| {
                let tree = scene::build(mesh, settings(), bins);
                scene::trace(&tree, &rays, fused).0
            })
            .collect())
    }

    // The two switches reproduce host C++ argument order and FMA policy.
    pub fn optimizer_stats(
        &self,
        interior: bool,
        reverse: bool,
        fused: bool,
    ) -> Result<Vec<f32>, String> {
        let rays = scene::representative(
            self.0.borrow_owner(),
            settings(),
            CpuKernel::Scalar,
            interior,
            256,
            reverse,
        )
        .map_err(str::to_owned)?;
        let tree = self.0.borrow_dependent().binary();
        Ok(vec![
            tree.sah_cost(),
            tree.epo_cost(),
            scene::trace(tree, &rays, fused).0,
        ])
    }
}
fn settings() -> BuildSettings {
    scene::settings(BuildSettings {
        simd: None,
        threads: 1,
        ..Default::default()
    })
}

/// Run a bounded number of builds per repaint on both native and web.
pub struct OptimizerSweep {
    rays: Vec<tinybvh_rust::Ray>,
    next: u32,
    best: (u32, f32),
}
impl OptimizerSweep {
    pub fn new(view: &Viewer, interior: bool) -> Result<Self, String> {
        let rays = scene::representative(
            view.0.borrow_owner(),
            settings(),
            CpuKernel::Scalar,
            interior,
            256,
            false,
        )
        .map_err(str::to_owned)?;
        Ok(Self {
            rays,
            next: 16,
            best: (16, f32::INFINITY),
        })
    }
    pub fn completed(&self) -> u32 {
        self.next - 16
    }
    pub fn advance(&mut self, view: &Viewer) -> Option<(u32, f32)> {
        let mesh = view.0.borrow_owner();
        for bins in self.next..(self.next + 6).min(256) {
            let tree = scene::build(mesh, settings(), bins);
            let score = scene::trace(&tree, &self.rays, false).0;
            if score < self.best.1 {
                self.best = (bins, score);
            }
            self.next += 1;
        }
        (self.next == 256).then_some(self.best)
    }
}
