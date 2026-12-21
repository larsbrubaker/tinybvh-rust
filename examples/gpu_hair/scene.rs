// Host side of tiny_bvh_gpu_hair.cpp. The pinned loader reads a prefix
// of consecutive strands while advancing its loop counter by 100.
use tinybvh_rust::{Bvh, GpuNode, Vec3, FAR};

pub struct Hair {
    pub strands: Vec<[u32; 2]>,
    pub vertices: Vec<[f32; 4]>,
    pub bounds: Vec<[Vec3; 2]>,
    pub indices: Vec<u32>,
    pub nodes: Vec<GpuNode>,
}

fn word(input: &mut &[u8]) -> Result<u32, &'static str> {
    let (bytes, rest) = input
        .split_first_chunk::<4>()
        .ok_or("truncated strand file")?;
    *input = rest;
    Ok(u32::from_le_bytes(*bytes))
}

impl Hair {
    pub fn load(mut input: &[u8]) -> Result<Self, &'static str> {
        const RADIUS: f32 = 0.2;
        let count = word(&mut input)?.div_ceil(100);
        if count == 0 {
            return Err("empty strand file");
        }
        let mut bounds = Vec::new();
        let mut vertices = Vec::new();
        let mut strands = Vec::new();
        for _ in 0..count {
            let n = word(&mut input)?;
            if n == 0 {
                return Err("empty strand");
            }
            let first = u32::try_from(vertices.len()).map_err(|_| "vertex index overflow")?;
            first.checked_add(n).ok_or("vertex index overflow")?;
            strands.push([first, n]);
            let mut lo = [FAR; 3];
            let mut hi = [-FAR; 3];
            for _ in 0..n {
                let mut v = [RADIUS; 4];
                for k in 0..3 {
                    let x = f32::from_bits(word(&mut input)?);
                    if !x.is_finite() {
                        return Err("invalid vertex");
                    }
                    lo[k] = lo[k].min(x);
                    hi[k] = hi[k].max(x);
                    v[k] = x;
                }
                vertices.push(v);
            }
            bounds.push([lo.map(|v| v - RADIUS), hi.map(|v| v + RADIUS)]);
        }
        let tree = Bvh::build_aabb(&bounds);
        Ok(Self {
            strands,
            vertices,
            bounds,
            indices: tree.primitive_indices().to_vec(),
            nodes: tree.gpu_nodes(),
        })
    }
}

pub fn camera() -> [Vec3; 4] {
    fn unit(v: Vec3) -> Vec3 {
        let s = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().recip();
        v.map(|x| x * s)
    }
    fn cross(a: Vec3, b: Vec3) -> Vec3 {
        std::array::from_fn(|i| {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            a[j] * b[k] - a[k] * b[j]
        })
    }
    let eye = [35., 5., -20.];
    let view = unit([-1., -0.1, 0.5]);
    let right = unit(cross([0., 1., 0.], view));
    let up = cross(view, right).map(|x| x * 0.8);
    let corner =
        |x: f32, y: f32| std::array::from_fn(|k| eye[k] + 1.2 * view[k] + x * right[k] + y * up[k]);
    [eye, corner(-1., 1.), corner(1., 1.), corner(-1., -1.)]
}

#[path = "indices.rs"]
pub(super) mod indices;

impl Hair {
    pub fn segments(&self, id: usize) -> impl Iterator<Item = [[f32; 4]; 4]> + '_ {
        let [first, n] = self.strands[id];
        let count = indices::segment_span(first, n, id as u32).1;
        let v = &self.vertices[first as usize..(first + n) as usize];
        (0..count as usize).map(move |s| {
            let (a, b, c, d) = indices::controls(s, v.len());
            let diff = |i: usize, j: usize| std::array::from_fn(|k| v[i][k] - v[j][k]);
            let base = std::array::from_fn(|k| (v[a][k] + 4. * v[b][k] + v[c][k]) * (1. / 6.));
            [base, diff(c, a), diff(c, b), diff(d, b)]
        })
    }
}
