pub fn corpus() -> Vec<u8> {
    let mut state = 0x12345678u32;
    let mut bytes = 320u32.to_le_bytes().to_vec();
    for i in 0..320 {
        let [x, y, z] = std::array::from_fn(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as f32 / 16.
        });
        let t = if i % 13 == 0 {
            [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]
        } else {
            [
                [x, y, z],
                [x + if i % 5 == 0 { 10. } else { 1. }, y, z + 1.],
                [x, y + 2., z],
            ]
        };
        for v in t {
            for x in v.into_iter().chain([0.]) {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    bytes
}
