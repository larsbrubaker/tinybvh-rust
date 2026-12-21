// wavefront2.cl Finalize, with RGBA bytes in browser order.
pub fn rgba(sum: &[f32], samples: u32) -> Result<Vec<u8>, &'static str> {
    assert!(samples != 0 && sum.len().is_multiple_of(4));
    let scale = 1.0 / samples as f32;
    let channel = |v: f32| ((v * scale).sqrt().min(1.) * 255.) as u8;
    let mut pixels = Vec::with_capacity(sum.len());
    for &[r, g, b, status] in sum.as_chunks::<4>().0 {
        if status < 0. {
            return Err("Dragon traversal stack exceeded");
        }
        pixels.extend_from_slice(&[channel(r), channel(g), channel(b), 255]);
    }
    Ok(pixels)
}
