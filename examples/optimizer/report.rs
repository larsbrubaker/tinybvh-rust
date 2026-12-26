// CPU portion of tiny_bvh_optimizer.cpp, STAGE == 3.
use std::{hint::black_box, time::Instant};
use tinybvh_rust::{BuildSettings, Bvh, CpuBvh, CpuKernel, Ray, Triangle};

pub struct Report<'a> {
    pub rays: &'a [Ray],
    pub kernel: CpuKernel,
    pub fused: bool,
    pub epo: bool,
    pub settings: BuildSettings,
}

impl Report<'_> {
    pub fn run(
        &self,
        mesh: &[Triangle],
        mut imported: Option<&mut Bvh<'_>>,
        mut emit: impl FnMut(&str, [f32; 3], &CpuBvh<'_, 8>),
    ) {
        for (name, optimized, use_full_sweep, bins) in [
            ("full sweep", Some("full sweep optimized"), true, 0),
            ("binned[8]", Some("binned[8] optimized"), false, 0),
            ("sbvh[8]", None, false, 8),
            ("sbvh[32]", Some("sbvh[32] optimized"), false, 32),
        ] {
            let settings = BuildSettings {
                use_full_sweep,
                use_spatial_splits: bins != 0,
                hq_bins: bins.max(8),
                ..self.settings
            };
            let mut tree = Bvh::build_configured(mesh, settings);
            // Upstream always computes EPO for the unoptimized 32-bin SBVH.
            self.row(name, &mut tree, self.epo || bins == 32, &mut emit);
            if let Some(label) = optimized {
                tree.optimize_with_threads(50, 8, 0.1, settings.threads);
                self.row(label, &mut tree, self.epo, &mut emit);
            }
            if use_full_sweep {
                if let Some(tree) = imported.take() {
                    self.row("hploc", tree, self.epo, &mut emit);
                }
            }
        }
    }

    pub fn row(
        &self,
        name: &str,
        tree: &mut Bvh<'_>,
        epo: bool,
        mut emit: impl FnMut(&str, [f32; 3], &CpuBvh<'_, 8>),
    ) {
        let metrics = [
            tree.sah_cost(),
            super::scene::trace(tree, self.rays, self.fused).0,
            if epo { tree.epo_cost() } else { 0. },
        ];
        let mut packed =
            CpuBvh::<8>::from_bvh_with_costs(tree, self.settings.threads, self.settings.costs);
        packed.set_kernel(self.kernel);
        emit(name, metrics, &packed);
    }

    pub fn time(&self, packed: &CpuBvh<'_, 8>) -> f32 {
        let pass = || {
            let mut sum = 0u32;
            for mut ray in self.rays.iter().copied() {
                sum = sum.wrapping_add(packed.intersect(&mut ray) as u32);
            }
            black_box(sum);
        };
        pass();
        let timer = Instant::now();
        for _ in 0..10 {
            pass();
        }
        timer.elapsed().as_secs_f32() * 0.1
    }
}
