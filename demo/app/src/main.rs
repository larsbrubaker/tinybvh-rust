#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), agg_gui_shell::ShellError> {
    use agg_gui_shell::{NoHost, ShellConfig};
    let config = ShellConfig::new("TinyBVH · Ray Explorer")
        .with_logical_size(1200., 740.)
        .with_min_logical_size(790., 630.);
    agg_gui_shell::run(config, |init| {
        let gpu = init.gpu();
        Ok((
            tinybvh_explorer::app(
                gpu.device().clone(),
                gpu.queue().clone(),
                std::env::args().nth(1),
            ),
            NoHost,
        ))
    })
}
#[cfg(target_arch = "wasm32")]
fn main() {}
