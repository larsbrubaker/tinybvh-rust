#[path = "zero_block.rs"]
mod block;

// The scalar fast path can use ordinary comparisons only if no input
// coordinate is -0. Compare the representation, including subnormals.
pub(super) fn has_negative_zero(values: &[f32]) -> bool {
    // Reducing a whole block lets LLVM compare multiple coordinates
    // per instruction while still stopping early on signed geometry.
    let negative_zero = |x: &f32| x.to_bits() == (-0f32).to_bits();
    let (blocks, tail) = values.as_chunks::<64>();
    blocks
        .iter()
        .any(|block| block::contains_negative_zero(&block.map(f32::to_bits)))
        || tail.iter().any(negative_zero)
}

#[test]
fn any_negative_zero_including_tail_and_unaligned_subslices() {
    let mut input = [0.; 266];
    for (i, x) in input.iter_mut().enumerate() {
        *x = [
            0.,
            f32::from_bits(1),
            -f32::from_bits(1),
            -1.,
            f32::NEG_INFINITY,
            f32::NAN,
        ][i % 6];
    }
    for start in 0..4 {
        for len in [
            0, 1, 3, 4, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257,
        ] {
            let slice = &mut input[start..start + len];
            assert!(!has_negative_zero(slice));
            for i in 0..len {
                let orig = std::mem::replace(&mut slice[i], -0.);
                assert!(has_negative_zero(slice), "start {start} len {len} lane {i}");
                slice[i] = orig;
            }
        }
    }
}
