// ConvertFrom selects three signed proxy planes per direction. Only the
// plane distances vary between children. Keep the division after the sum,
// since multiplying by a precomputed reciprocal changes the rounded apex.
use super::{cross, dot, lut, DobbLut, Side, Vec3};

struct Plane {
    direction: Vec3,
    endpoints: [u8; 3],
    cofactors: [Vec3; 3],
    denominator: f32,
}

pub(super) struct Frame([Plane; 6]);

impl Frame {
    pub(super) fn table() -> &'static [Self] {
        static TABLE: std::sync::OnceLock<Box<[Frame]>> = std::sync::OnceLock::new();
        TABLE.get_or_init(|| Self::build(DobbLut::get()))
    }

    fn build(lut: &DobbLut) -> Box<[Self]> {
        lut.rotations
            .iter()
            .zip(&lut.reprojections)
            .map(|(&rotation, projections)| {
                let axes = lut::columns(rotation);
                Self(std::array::from_fn(|i| {
                    let axis = axes[i / 2];
                    let projection = projections[i];
                    let [a, b, c] =
                        projection.map(|(k, s)| lut.axes[k as usize].map(|v| v * s as f32));
                    let u = cross(b, c);
                    Plane {
                        direction: if i % 2 == 0 { axis } else { axis.map(|x| -x) },
                        endpoints: projection
                            .map(|(k, s)| crate::partition::dobb_endpoint(k, s == 1)),
                        cofactors: [u, cross(c, a), cross(a, b)],
                        denominator: dot(a, u),
                    }
                }))
            })
            .collect()
    }

    #[inline]
    pub(super) fn bounds(&self, child: &Side) -> [Vec3; 2] {
        let extents = child.extent.as_flattened();
        let h: [f32; 6] = std::array::from_fn(|i| {
            let plane = &self.0[i];
            let [x, y, z] = plane.endpoints.map(|e| {
                let v = extents[e as usize];
                if e & 1 == 1 {
                    v
                } else {
                    -v
                }
            });
            let [u, v, w] = plane.cofactors;
            let apex =
                std::array::from_fn(|d| (u[d] * x + v[d] * y + w[d] * z) / plane.denominator);
            dot(plane.direction, apex)
        });
        [[-h[1], -h[3], -h[5]], [h[0], h[2], h[4]]]
    }
}

#[test]
fn cached_planes_match_direct_reprojection() {
    let lut = DobbLut::get();
    let mut seed = 1234567u32;
    for (rotation, frame) in Frame::table().iter().enumerate() {
        for sample in 0..256 {
            let extent = std::array::from_fn(|_| {
                let mut value = || {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed as i32 as f32) * f32::from_bits((sample % 160 + 32) << 23)
                };
                let (a, b) = (value(), value());
                match sample {
                    0 => [-0., 0.],
                    1 => [0., -0.],
                    2 => [a, a],
                    _ => [a.min(b), a.max(b)],
                }
            });
            let side = Side {
                extent,
                ..Default::default()
            };
            let bits = |bounds: [Vec3; 2]| bounds.map(|v| v.map(f32::to_bits));
            assert_eq!(
                bits(frame.bounds(&side)),
                bits(side.oriented(lut, rotation)),
                "rotation {rotation} sample {sample}"
            );
        }
    }
}
