//! Compile the home camera's equirectangular UVs using the build host's libm.
//! This requires no scene assets and contains no visibility or color data.
use std::io::{self, Write};
use tinybvh_scene::foliage::*;
fn main() -> io::Result<()> {
    let camera = Camera::default();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut last = 0u32;
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let next = sky_index(camera.ray(x, y).direction, 5000, 2500);
            out.write_all(&next.wrapping_sub(last).to_le_bytes())?;
            last = next;
        }
    }
    out.flush()
}
