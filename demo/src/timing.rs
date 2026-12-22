use super::{binary_tree, Hierarchy, Viewer, FAR};
use std::hint::black_box;
use web_time::Instant;
pub struct Timing {
    pub build_ms: f64,
    pub nearest: f64,
    pub any: f64,
    pub hits: [usize; 2],
}

impl Viewer {
    /// One builder per UI update. Generate the same primary rays outside each
    /// timed region, warm both paths, then take the median of three passes.
    pub fn measure(&self, method: u8, zoom: f32) -> Timing {
        let mesh = self.0.borrow_owner();
        let rays: Vec<_> = (0..384 * 256)
            .map(|i| {
                let scale = 256. * 0.39 * zoom;
                self.2.ray(
                    ((i % 384) as f32 - 191.5) / scale,
                    ((i / 384) as f32 - 127.5) / scale,
                )
            })
            .collect();
        let start = Instant::now();
        let tree = if method == 9 && mesh.len() >= 3 {
            Hierarchy::oriented(mesh)
        } else {
            Hierarchy::Binary(binary_tree(mesh, method))
        };
        let build_ms = start.elapsed().as_secs_f64() * 1000.;
        let mut hits = [0; 2];
        let mut rate = [0.; 2];
        for mode in 0..2 {
            let mut times = [0.; 3];
            for pass in 0..4 {
                let start = Instant::now();
                let count = rays
                    .iter()
                    .filter(|&&r| {
                        if mode == 0 {
                            let mut ray = r;
                            tree.intersect(&mut ray);
                            black_box(ray.hit.t) < FAR
                        } else {
                            match &tree {
                                Hierarchy::Binary(b) => b.is_occluded(&r),
                                Hierarchy::Oriented { tree, .. } => tree.is_occluded(&r),
                            }
                        }
                    })
                    .count();
                let elapsed = start.elapsed().as_secs_f64();
                hits[mode] = black_box(count);
                if pass > 0 {
                    times[pass - 1] = elapsed;
                }
            }
            times.sort_by(f64::total_cmp);
            rate[mode] = rays.len() as f64 / (times[1] * 1e6);
        }
        Timing {
            build_ms,
            nearest: rate[0],
            any: rate[1],
            hits,
        }
    }
}
