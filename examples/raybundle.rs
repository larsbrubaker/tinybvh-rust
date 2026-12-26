//! Headless Rust port of tiny_bvh_raybundle.cpp.
//! Pass --sequence to render three camera moves after the first frame.
//! Use --camera FILE and --save-camera FILE to exchange camera.bin with C++.
#[path = "common/scene_cli.rs"]
mod cli;

fn main() -> std::io::Result<()> {
    cli::run(env!("CARGO_CRATE_NAME"))
}
