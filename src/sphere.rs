use super::geometry::Geometry;
use super::ray::{cross, dot, sub};
use super::{Bvh, Float, Node, Triangle, Vec3};

impl Node {
    /// Strict overlap on all three axes, as in BVHNode::Intersect.
    pub fn intersects_box(&self, min: Vec3, max: Vec3) -> bool {
        (0..3).all(|i| min[i] < self.max[i] && max[i] > self.min[i])
    }

    fn squared_distance(&self, pos: Vec3) -> Float {
        let mut d = 0.;
        for (k, p) in pos.into_iter().enumerate() {
            let dx = if p < self.min[k] {
                self.min[k] - p
            } else if p > self.max[k] {
                p - self.max[k]
            } else {
                0.
            };
            d += dx * dx;
        }
        d
    }
}

fn overlaps([a, b, c]: Triangle, pos: Vec3, rr: Float) -> bool {
    let [a, b, c] = [a, b, c].map(|p| sub(p, pos));
    let v = cross(sub(b, a), sub(c, a));
    let d = dot(a, v);
    if d * d > rr * dot(v, v) {
        return false;
    }
    let (aa, bb, cc) = (dot(a, a), dot(b, b), dot(c, c));
    let (ab, bc, ac) = (dot(a, b), dot(b, c), dot(a, c));
    if (aa > rr && ab > aa && ac > aa)
        || (bb > rr && ab > bb && bc > bb)
        || (cc > rr && ac > cc && bc > cc)
    {
        return false;
    }
    let separated = |p: Vec3, other: Vec3, opposite: Vec3, delta: Float| {
        let edge = sub(other, p);
        let e = dot(edge, edge);
        let q = std::array::from_fn(|k| p[k] * e - edge[k] * delta);
        let qo = std::array::from_fn(|k| opposite[k] * e - q[k]);
        dot(q, q) > rr * e * e && dot(q, qo) >= 0.
    };
    !(separated(a, b, c, ab - aa) || separated(b, c, a, bc - bb) || separated(c, a, b, ac - cc))
}

impl Bvh<'_> {
    /// Test a sphere against the triangle mesh.
    /// Panics on custom geometry, which has no triangle data.
    pub fn intersect_sphere(&self, pos: Vec3, radius: Float) -> bool {
        let geometry = self.geometry.view();
        assert!(!matches!(
            geometry,
            Geometry::Custom(..) | Geometry::Instances(_)
        ));
        let min = pos.map(|p| p - radius);
        let max = pos.map(|p| p + radius);
        let rr = radius * radius;
        let mut work = vec![0usize];
        while let Some(i) = work.pop() {
            let n = &self.nodes[i];
            let j = n.left_first as usize;
            if n.is_leaf() {
                if n.squared_distance(pos) <= rr
                    && self.indices[j..j + n.tri_count as usize]
                        .iter()
                        .any(|&id| overlaps(geometry.triangle(id), pos, rr))
                {
                    return true;
                }
            } else {
                for child in [j + 1, j] {
                    if self.nodes[child].intersects_box(min, max) {
                        work.push(child)
                    }
                }
            }
        }
        false
    }
}
