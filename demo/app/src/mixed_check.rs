// Native and browser tests exercise the same Rust upload and readback code.
#[path = "../../../tests/support/mixed_expected.rs"]
mod mixed_expected;
#[path = "../../../tests/support/mixed_scene.rs"]
mod mixed_scene;

use super::MixedQuery;
use mixed_scene::Layout;
use std::sync::Arc;
use tinybvh_demo::host;
use wgpu::{Device, Queue};

struct Case {
    query: MixedQuery,
    expected: Vec<[u32; 6]>,
    layout: Layout,
    affine: bool,
}

struct Check {
    pending: Vec<Case>,
    checked: usize,
}

impl Check {
    fn start(device: Arc<Device>, queue: Arc<Queue>) -> Result<Self, String> {
        let mut pending = Vec::new();
        for layout in Layout::ALL {
            for affine in [false, true] {
                let scene = mixed_scene::scene(layout, affine);
                let expected = mixed_expected::expected(&scene, layout, affine);
                let query = MixedQuery::submit_with_format(
                    device.clone(),
                    queue.clone(),
                    scene,
                    layout != Layout::Edges,
                )?;
                pending.push(Case {
                    query,
                    expected,
                    layout,
                    affine,
                });
            }
        }
        Ok(Self {
            pending,
            checked: 0,
        })
    }

    fn poll(&mut self) -> Result<usize, String> {
        while let Some(case) = self.pending.last() {
            let Some(records) = case.query.poll() else {
                return Ok(0);
            };
            let records = records?;
            if records.len() != case.expected.len() {
                return Err(format!("unexpected record count {}", records.len()));
            }
            for (i, (a, b)) in records.iter().zip(&case.expected).enumerate() {
                if a != b {
                    return Err(format!(
                        "mixed ray {i} (layout={:?}, affine={}): got {a:08x?}, expected {b:08x?}",
                        case.layout, case.affine
                    ));
                }
            }
            self.checked += records.len();
            self.pending.pop();
        }
        Ok(self.checked)
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "requires a compute device"]
fn mixed_descriptors() {
    let gpu = agg_gui_wgpu::HeadlessGpu::shared().unwrap();
    let mut check = Check::start(gpu.device().clone(), gpu.queue().clone()).unwrap();
    let start = std::time::Instant::now();
    loop {
        match check.poll().unwrap() {
            0 => assert!(start.elapsed().as_secs() < 120),
            n => {
                assert_eq!(n, 11_880);
                break;
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

#[cfg(target_arch = "wasm32")]
thread_local! {
    static GPU: std::cell::OnceCell<super::gpu::Gpu> = const {std::cell::OnceCell::new()};
    static PENDING: std::cell::RefCell<Option<Check>> = const {std::cell::RefCell::new(None)};
}
#[cfg(target_arch = "wasm32")]
pub fn register(device: Arc<Device>, queue: Arc<Queue>) {
    GPU.with(|slot| {
        slot.get_or_init(|| super::gpu::Gpu { device, queue });
    });
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn check_mixed() -> Result<usize, String> {
    PENDING.with(|state| {
        let mut slot = state.borrow_mut();
        if slot.is_none() {
            let Some(gpu) = GPU.with(|slot| slot.get().cloned()) else {
                return Ok(0);
            };
            *slot = Some(Check::start(gpu.device, gpu.queue)?);
        }
        let n = slot.as_mut().unwrap().poll()?;
        if n > 0 {
            *slot = None;
        }
        Ok(n)
    })
}
