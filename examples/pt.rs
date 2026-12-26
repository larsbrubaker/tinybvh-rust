//! Native path tracer. --sequence runs eight progressive and moving frames.
//! Use --camera FILE and --save-camera FILE for TinyBVH's camera.bin.
//! --reverse-rng reproduces right-to-left C++ constructor evaluation.
#[path = "common/scene_cli.rs"]
mod cli;

fn main() -> std::io::Result<()> {
    cli::run(env!("CARGO_CRATE_NAME"))
}
