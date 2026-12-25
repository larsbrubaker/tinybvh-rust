use super::{double, single, CpuKernel, Records};

// Cover every subset of the four primitives and one mixed bit pattern.
// Add storage for the last triangle's outer edge.
fn maps(count: usize, n: usize) -> Vec<Vec<u32>> {
    let stride = (n * n).div_ceil(32);
    let words = count * stride + (2 * n + 1).div_ceil(32);
    (0..=16u32)
        .map(|mask| {
            (0..words)
                .map(|j| {
                    if mask == 16 {
                        0x5a3c9741 ^ (j as u32).wrapping_mul(0x9e3779b9)
                    } else if (mask >> (j / stride)) & 1 != 0 {
                        u32::MAX
                    } else {
                        0
                    }
                })
                .collect()
        })
        .collect()
}

pub(super) fn compare(input: &mut Records<'_>, kernel: CpuKernel) {
    macro_rules! trace {
        ($module:ident, $float:ty, $width:literal) => {{
            use $module::{CpuBvh, Ray};
            type F = $float;
            for count in 1..=4 {
                let mut mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]; 4];
                if count == 2 {
                    mesh[1] = [[1., 1., 0.], [0., 1., 0.], [1., 0., 0.]];
                }
                for n in [1, 2, 3, 4, 5, 6, 7, 8, 16, 31, 32, 33, 127, 256] {
                    let maps = maps(count, n);
                    let mut tree = CpuBvh::<$width>::build(&mesh[..count], 1);
                    tree.set_kernel(kernel);
                    for (mask, map) in maps.iter().enumerate() {
                        tree.set_opacity_micro_maps(map, n as u32);
                        let e = (n / 2) as F / n as F;
                        let lo = if e == 0. { 0. } else { e.next_down() };
                        for x in [0., 0.125, 0.5, 1., e, lo, e.next_up()] {
                            for y in [0., 0.125, 1. - x] {
                                for side in [-1., 1.] {
                                    let mut ray = Ray::new([x, y, side], [-0., 0., -side], 2.);
                                    ray.hit.u = -0.25;
                                    ray.hit.v = 0.75;
                                    ray.hit.prim = 901;
                                    ray.hit.inst = 123;
                                    ray.inst_idx = 7;
                                    let shadow = tree.is_occluded(&ray);
                                    let cost = tree.intersect(&mut ray);
                                    let h = ray.hit;
                                    let actual = (
                                        [shadow as u8], cost.to_ne_bytes(), h.t.to_ne_bytes(),
                                        h.u.to_ne_bytes(), h.v.to_ne_bytes(),
                                        h.prim.to_ne_bytes(), h.inst.to_ne_bytes(),
                                    );
                                    let expected = (
                                        input.take(), input.take(), input.take(), input.take(),
                                        input.take(), input.take(), input.take(),
                                    );
                                    assert_eq!(
                                        actual, expected,
                                        "{kernel:?} {} CPU{} {count} primitives N={n} mask={mask} ({x:?},{y:?}) side={side}",
                                        stringify!($float), $width,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }};
    }
    trace!(double, f64, 4);
    trace!(single, f32, 4);
    trace!(single, f32, 8);
}
