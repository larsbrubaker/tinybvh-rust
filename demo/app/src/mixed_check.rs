// Native and browser tests exercise the same Rust upload and readback code.
#[path = "../../../tests/support/mixed_expected.rs"]
mod mixed_expected;
#[path = "../../../tests/support/mixed_scene.rs"]
mod mixed_scene;

use super::MixedQuery;
use std::sync::Arc;
use wgpu::{Device, Queue};

struct Check {
    query: MixedQuery,
    expected: Vec<[u32; 6]>,
}

impl Check {
    fn start(device: Arc<Device>, queue: Arc<Queue>) -> Result<Self, String> {
        let scene = mixed_scene::scene();
        let expected = mixed_expected::expected(&scene);
        Ok(Self {
            query: MixedQuery::submit(device, queue, scene)?,
            expected,
        })
    }
    fn poll(&self) -> Result<usize, String> {
        let Some(records) = self.query.poll() else {
            return Ok(0);
        };
        let records = records?;
        if records.len() != self.expected.len() {
            return Err(format!("unexpected record count {}", records.len()));
        }
        for (i, (a, b)) in records.iter().zip(&self.expected).enumerate() {
            if a != b {
                return Err(format!("mixed ray {i}: got {a:08x?}, expected {b:08x?}"));
            }
        }
        Ok(records.len())
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "requires a compute device"]
fn mixed_descriptors() {
    let gpu = agg_gui_wgpu::HeadlessGpu::shared().unwrap();
    let check = Check::start(gpu.device().clone(), gpu.queue().clone()).unwrap();
    let start = std::time::Instant::now();
    loop {
        match check.poll().unwrap() {
            0 => assert!(start.elapsed().as_secs() < 120),
            n => {
                assert_eq!(n, 1980);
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
        let n = slot.as_ref().unwrap().poll()?;
        if n > 0 {
            *slot = None;
        }
        Ok(n)
    })
}
