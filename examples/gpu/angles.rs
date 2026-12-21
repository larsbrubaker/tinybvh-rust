// Keep the two scalar calls separate. On Apple, sincosf and sinf
// can disagree at grazing angles even for the same f32 argument.
#[inline(never)]
fn sine(x: f32) -> f32 {
    x.sin()
}
#[inline(never)]
fn cosine(x: f32) -> f32 {
    x.cos()
}

pub fn angle(r: f32) -> [f32; 2] {
    let phi = 4. * std::f32::consts::PI * r;
    [cosine(phi), sine(phi)]
}

pub fn blue_angles() -> [[f32; 2]; 256] {
    std::array::from_fn(|i| angle(i as f32 * 0.00392))
}
