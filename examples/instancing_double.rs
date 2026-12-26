//! Headless Rust port of tiny_bvh_instancing_double.cpp.
//! Pass --sequence to render three camera moves after the first frame.
#[path = "common/sphere_cli.rs"]
mod cli;

fn main() -> std::io::Result<()> {
    cli::run("instancing_double", true, true)
}
