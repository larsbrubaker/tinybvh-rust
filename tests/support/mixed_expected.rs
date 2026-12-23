// Independent oracle for mixed_scene.rs. All triangles are unit right
// triangles in local XY planes. Invert the affine map by hand. The
// coordinates are dyadic so the analytic answers are exact in f32.
use super::mixed_scene::Layout;
const PLACEMENTS: [usize; 12] = [2, 0, 3, 1, 1, 3, 0, 2, 3, 1, 2, 0];
type Buffers = [Vec<u8>; 11];

fn word(bytes: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())
}

fn offset(i: usize) -> [f32; 3] {
    [
        12. * (i % 4) as f32,
        10. * ((i / 4) % 2) as f32,
        2. * (i / 8) as f32,
    ]
}

struct Walk<'a> {
    buffers: &'a Buffers,
    layout: Layout,
    distances: [[f32; 20]; 12],
    world_direction: [f32; 3],
    local_direction: [f32; 3],
    translated_origin: [f32; 3],
    limit: f32,
}

impl Walk<'_> {
    // traverse_tlas.cl counts every visited TLAS or binary BLAS node,
    // including leaves. The compressed kernel has no step counter.
    fn steps(&mut self, node: u32, origin: [f32; 3], instance: Option<usize>) -> u32 {
        let buffers = self.buffers;
        let mut total = 1;
        if node >> 31 != 0 {
            let first = (node & 0xffffff) as usize;
            let count = ((node >> 24) & 127) as usize;
            for k in first..first + count {
                if let Some(i) = instance {
                    let start = word(&buffers[3], PLACEMENTS[i] * 8 + 2) as usize;
                    let prim = word(&buffers[6], (start + k) * 12 + 3) as usize;
                    self.limit = self.limit.min(self.distances[i][prim]);
                } else {
                    let i = word(&buffers[1], k) as usize;
                    if PLACEMENTS[i] < 2 || (self.layout == Layout::Host && PLACEMENTS[i] == 3) {
                        let xyz = offset(i);
                        let local = std::array::from_fn(|j| self.translated_origin[j] - xyz[j]);
                        total += self.steps(0, local, Some(i));
                    } else {
                        self.limit = self.distances[i].iter().copied().fold(self.limit, f32::min);
                    }
                }
            }
            return total;
        }
        let (nodes, start, direction) = match instance {
            None => (&buffers[0], 0, self.world_direction),
            Some(i) => (
                &buffers[4],
                word(&buffers[3], PLACEMENTS[i] * 8),
                self.local_direction,
            ),
        };
        let base = (start + node) as usize * 16;
        // Evaluate both children with the same incoming limit. A deferred
        // child still costs a step even when the first child improved it.
        let mut children = [(f32::INFINITY, 0); 2];
        for (side, child) in children.iter_mut().enumerate() {
            let (mut near, mut far) = (0f32, self.limit);
            for (axis, &o) in origin.iter().enumerate() {
                let lo = base + side * 8 + axis;
                let distance = |i| (f32::from_bits(word(nodes, i)) - o) / direction[axis];
                let (a, b) = (distance(lo), distance(lo + 4));
                near = near.max(a.min(b));
                far = far.min(a.max(b));
            }
            if near <= far {
                *child = (near, word(nodes, base + 3 + 4 * side));
            }
        }
        if children[1].0 < children[0].0 {
            children.swap(0, 1);
        }
        for (near, child) in children {
            if near.is_finite() {
                total += self.steps(child, origin, instance);
            }
        }
        total
    }
}

/// Return distance and barycentric bits, packed ID, shadow flag and steps.
pub fn expected(buffers: &[Vec<u8>; 11], layout: Layout, affine: bool) -> Vec<[u32; 6]> {
    let mut rejected = 0;
    let mut out = Vec::new();
    assert_eq!(buffers[10].len(), 1980 * 48);
    for ray in buffers[10].as_chunks::<48>().0 {
        let [x, y, z, far, dx, dy, dz, shadow] =
            std::array::from_fn(|i| f32::from_bits(word(ray, i)));
        let origin = [x, y, z];
        let world_direction = [dx, dy, dz];
        let inverse = |[a, b, c]: [f32; 3]| {
            if affine {
                [2. * c - 0.25 * a, 0.5 * a, -b]
            } else {
                [a, b, c]
            }
        };
        let [x, y, z] = inverse(origin);
        let [dx, dy, dz] = inverse(world_direction);
        let mut walk = Walk {
            buffers,
            layout,
            distances: [[f32::INFINITY; 20]; 12],
            world_direction,
            local_direction: [dx, dy, dz],
            translated_origin: [x, y, z],
            limit: far,
        };
        let (mut t, mut u, mut v, mut id, mut blocked) = (far, 0f32, 0f32, 0, false);
        // Enumerate the original 240 triangles without reading the GPU
        // vertex arrays, descriptors, opacity maps or tree bounds.
        for (i, &blas) in PLACEMENTS.iter().enumerate() {
            let [ox, oy, oz] = offset(i);
            for (p, distance) in walk.distances[i].iter_mut().enumerate() {
                let tile = (7 * p + 3 * blas) % 20;
                let d = (oz + 0.25 * ((p + 2 * blas) % 4) as f32 - z) / dz;
                let a = x + d * dx - (ox + 2. * (tile % 5) as f32);
                let b = y + d * dy - (oy + 2. * (tile / 5) as f32);
                if d <= 0. || a < 0. || b < 0. || a + b > 1. {
                    continue;
                }
                if a + b == 1.
                    && (layout == Layout::Precomputed && blas >= 2
                        || layout == Layout::Host && blas == 2)
                {
                    continue;
                }
                assert!(a > 0. && b > 0.);
                if blas == 1 {
                    // The rigid mesh alternates the covered cells on
                    // each primitive. Cell parity determines visibility.
                    let row = ((a + b) * 32.) as usize;
                    let diag = ((1. - a) * 32.) as usize;
                    let cell = row * row + (b * 32.) as usize + diag + row - 31;
                    if cell % 2 == p % 2 {
                        rejected += 1;
                        continue;
                    }
                }
                *distance = d;
                if d < t {
                    (t, u, v, id) = (d, a, b, ((i as u32) << 24) | p as u32);
                }
                blocked |= d < shadow;
            }
        }
        let steps = walk.steps(0, origin, None);
        assert_eq!(walk.limit.to_bits(), t.to_bits());
        out.push([
            t.to_bits(),
            u.to_bits(),
            v.to_bits(),
            id,
            u32::from(blocked),
            steps,
        ]);
    }
    assert_eq!(rejected, 270);
    out
}
