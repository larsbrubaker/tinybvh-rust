// tiny_bvh_minimal.cpp uses the host C rand(). Pin a Park-Miller stream
// here so native Rust, WebAssembly and the parity test share one input.
use tinybvh_rust::{Ray, Triangle, FAR};

pub fn stream() -> impl FnMut() -> f32 {
    let mut state = 1u64;
    move || {
        state = state * 16807 % 2147483647;
        state as f32 / 2147483647f32
    }
}
pub fn triangles() -> Vec<Triangle> {
    let mut sample = stream();
    (0..8192)
        .map(|_| {
            let p = [sample(), sample(), sample()];
            std::array::from_fn(|_| p.map(|x| x + 0.1 * sample()))
        })
        .collect()
}

pub fn ray() -> Ray {
    Ray::new([0.5, 0.5, -1.], [0.1, 0., 2.], FAR)
}
