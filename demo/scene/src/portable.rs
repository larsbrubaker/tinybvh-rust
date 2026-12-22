//! Explorer sampling uses a single pure-Rust implementation. Evaluate only
//! the transcendental functions in f64, then round back to f32 before the
//! original texel selection and ray arithmetic.
use crate::foliage::sky_index_from_angles;
use std::f32::consts::PI;

pub fn angle(r: f32) -> [f32; 2] {
    let phi = f64::from(4. * PI * r);
    [libm::cos(phi) as f32, libm::sin(phi) as f32]
}

pub fn blue_angles() -> [[f32; 2]; 256] {
    std::array::from_fn(|i| angle(i as f32 * 0.00392))
}

pub fn sky([x, y, z]: [f32; 3], w: u32, h: u32) -> u32 {
    let longitude = libm::atan2(f64::from(z), f64::from(x)) as f32;
    let polar = libm::acos(f64::from(y)) as f32;
    sky_index_from_angles(longitude, polar, w, h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foliage::{Camera, HEIGHT, WIDTH};

    fn fingerprint(words: impl Iterator<Item = u32>) -> u64 {
        words.fold(0xcbf29ce484222325, |hash, word| {
            (hash ^ u64::from(word)).wrapping_mul(0x100000001b3)
        })
    }

    #[test]
    fn portable_blue_noise() {
        let angles = blue_angles();
        assert_eq!(angles[33][0].to_bits(), 3177205294);
        assert_eq!(angles[134][1].to_bits(), 1050668512);
        let bits = angles.into_iter().flatten().map(f32::to_bits);
        assert_eq!(fingerprint(bits), 0x8cee0685964ae2d9);
    }

    #[test]
    fn portable_sky_texels() {
        let camera = Camera::default();
        let index = |x, y| sky(camera.ray(x, y).direction, 5000, 2500);
        assert_eq!(index(630, 166), 6839329);
        assert_eq!(index(444, 532), 9929567);
        let indices = (0..HEIGHT).flat_map(|y| (0..WIDTH).map(move |x| index(x, y)));
        assert_eq!(fingerprint(indices), 0x09696a2654e29b5a);
    }
}
