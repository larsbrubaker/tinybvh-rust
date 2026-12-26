use super::{max, min, power, DobbNode, Ray, Vec3, FAR};

impl DobbNode {
    // Decode a whole row of quantized planes at once. Keep the same
    // multiply/add order and second-operand ties as Ray::slab_distance.
    #[inline(always)]
    pub(super) fn child_hits(&self, ray: &Ray, inv: Vec3) -> ([f32; 8], u64) {
        let scale = self.exponent.map(|e| power(e as i32));
        let mut near = [0.; 8];
        let mut hits = [0; 8];
        for s in 0..8 {
            let slab = |k: usize| {
                let decode = |v: u8| (self.min[k] + v as f32 * scale[k] - ray.origin[k]) * inv[k];
                let a = decode(self.lo[k][s]);
                let b = decode(self.hi[k][s]);
                (min(a, b), max(a, b))
            };
            let (x, a) = slab(0);
            let (y, b) = slab(1);
            let (z, c) = slab(2);
            let start = max(max(x, y), z);
            let end = min(min(a, b), c);
            near[s] = start;
            hits[s] = u8::from(
                (self.meta[s] != 0)
                    & (end >= start)
                    & (start < ray.hit.t)
                    & (end >= 0.)
                    & (start < FAR),
            );
        }
        (near, u64::from_le_bytes(hits))
    }
}

#[test]
fn child_hits_match_scalar_slabs() {
    // Deliberately include holes, zero extents and ties on the slab boundary.
    let mut node = DobbNode {
        min: [-2., -1., 0.],
        exponent: [-1, 0, -126],
        lo: [[0, 2, 4, 6, 1, 3, 5, 7], [0; 8], [0; 8]],
        hi: [[4, 4, 5, 8, 7, 9, 6, 7], [2; 8], [255; 8]],
        ..Default::default()
    };
    for mask in 0..=255u8 {
        node.meta = std::array::from_fn(|s| mask & (1 << s));
        for direction in [[0., -0., -1.], [-1., 0., 0.], [1., -1., -0.], [0.5, 1., 1.]] {
            for t in [-0., 1., FAR, f32::INFINITY] {
                for origin in [[0.; 3], [0., 0., 1.], [1.5, 1., -0.]] {
                    let ray = Ray::new(origin, direction, t);
                    let (near, hits) = node.child_hits(&ray, ray.reciprocal());
                    for (s, byte) in hits.to_le_bytes().into_iter().enumerate() {
                        let decode = |v: &[[u8; 8]; 3]| {
                            std::array::from_fn(|k| {
                                node.min[k] + v[k][s] as f32 * power(node.exponent[k] as i32)
                            })
                        };
                        let d = ray.intersect_aabb(decode(&node.lo), decode(&node.hi));
                        assert_eq!(byte, u8::from(node.meta[s] != 0 && d < FAR));
                        if byte != 0 {
                            assert_eq!(near[s].to_bits(), d.to_bits());
                        }
                    }
                }
            }
        }
    }
}
