#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn start() {
    use agg_gui_web_shell::{Backend, NoHost, WebShellConfig};
    let config = WebShellConfig::new("canvas")
        .with_backend(Backend::PreferWebGpu)
        .with_app_name("TinyBVH");
    agg_gui_web_shell::start(config, |init| {
        let gpu = init.gpu();
        let model = web_sys::window()
            .and_then(|w| w.location().search().ok())
            .and_then(|query| web_sys::UrlSearchParams::new_with_str(&query).ok())
            .and_then(|args| args.get("model"))
            .or_else(|| preference("scene"));
        Ok((
            super::app(gpu.device.clone(), gpu.queue.clone(), model),
            NoHost,
        ))
    })
    .expect("AGG web shell");
}
#[cfg(target_arch = "wasm32")]
pub fn preference(key: &str) -> Option<String> {
    web_sys::window()?
        .local_storage()
        .ok()??
        .get_item(&format!("tinybvh.{key}"))
        .ok()?
}

#[cfg(target_arch = "wasm32")]
pub fn remember(key: &str, value: &str) {
    if let Some(storage) = web_sys::window().and_then(|w| w.local_storage().ok().flatten()) {
        let _ = storage.set_item(&format!("tinybvh.{key}"), value);
    }
}

pub type Pick = std::sync::mpsc::Receiver<Option<(String, Vec<u8>)>>;
pub fn pick() -> Pick {
    let (tx, rx) = std::sync::mpsc::channel();
    #[cfg(target_arch = "wasm32")]
    wasm_bindgen_futures::spawn_local(async move {
        let result = match rfd::AsyncFileDialog::new()
            .add_filter("Binary STL", &["stl"])
            .pick_file()
            .await
        {
            Some(f) => Some((f.file_name(), f.read().await)),
            None => None,
        };
        let _ = tx.send(result);
    });
    #[cfg(not(target_arch = "wasm32"))]
    {
        let result = rfd::FileDialog::new()
            .add_filter("Binary STL", &["stl"])
            .pick_file()
            .and_then(|p| {
                Some((
                    p.file_name()?.to_string_lossy().into_owned(),
                    std::fs::read(&p).ok()?,
                ))
            });
        let _ = tx.send(result);
    }
    rx
}
pub fn save(csv: String) {
    #[cfg(target_arch = "wasm32")]
    wasm_bindgen_futures::spawn_local(async move {
        if let Some(file) = rfd::AsyncFileDialog::new()
            .set_file_name("rays.csv")
            .save_file()
            .await
        {
            let _ = file.write(csv.as_bytes()).await;
        }
    });
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(path) = rfd::FileDialog::new().set_file_name("rays.csv").save_file() {
        if let Err(e) = std::fs::write(path, csv) {
            eprintln!("{e}");
        }
    }
}

// Optional, read-only test interface. Normal builds do not export frame data.
#[cfg(all(feature = "frame-tests", target_arch = "wasm32"))]
mod test_frames {
    use wasm_bindgen::prelude::*;
    thread_local! {pub static LAST:std::cell::RefCell<(String,Vec<u8>)>=Default::default();}
    #[wasm_bindgen]
    pub fn cube() -> Vec<u8> {
        CUBE.with(|c| c.borrow().clone())
    }
    thread_local! {pub static CUBE:std::cell::RefCell<Vec<u8>>=Default::default();}
    #[wasm_bindgen]
    pub fn scene_id() -> String {
        LAST.with(|s| s.borrow().0.clone())
    }
    #[wasm_bindgen]
    pub fn frame() -> Vec<u8> {
        LAST.with(|s| s.borrow().1.clone())
    }
}
#[cfg(all(feature = "frame-tests", target_arch = "wasm32"))]
pub fn record(id: &str, bytes: &[u8]) {
    test_frames::LAST.with(|s| *s.borrow_mut() = (id.to_owned(), bytes.to_vec()));
}

#[cfg(all(feature = "frame-tests", target_arch = "wasm32"))]
pub fn record_cube(data: &[u8]) {
    test_frames::CUBE.with(|c| *c.borrow_mut() = data.to_vec());
}
