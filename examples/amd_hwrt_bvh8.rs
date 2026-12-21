//! Host stages of tiny_bvh_amd_hwrt_bvh8.cpp. Exports device inputs and a launch
//! plan for inspection. Running the AMD OpenCL kernels requires a separate backend.
//! cargo run --release --example amd_hwrt_bvh8 -- --mouse 640 360 --units 32 --out target/amd_hwrt_bvh8
#[path = "amd/cli.rs"]
mod cli;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    cli::run(8)
}
