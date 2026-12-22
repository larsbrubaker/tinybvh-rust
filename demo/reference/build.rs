// Use the same host math as the C++ oracle for the 256 blue-noise
// directions. The table is independent of geometry, camera and lighting.
#[path = "../../examples/gpu/angles.rs"]
mod angles;

fn main() {
    println!("cargo:rerun-if-changed=../../examples/gpu/angles.rs");
    let dir = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let bits = angles::blue_angles().map(|pair| pair.map(f32::to_bits));
    std::fs::write(dir.join("blue_angles.rs"), format!("{bits:?}")).unwrap();
}
