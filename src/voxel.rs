// TinyBVH VoxelSet. Traverse groups, bricks and individual voxels with
// Amanatides and Woo stepping. Only the outer traversal checks the distance
// limit between cells. The inner traversals check it when they find a value.
use super::{
    tree::{max, min},
    Ray, Vec3,
};
use crate::partition::voxel_offset;

/// Sparse 256³ voxel grid in the unit cube. A nonzero value is returned
/// as the primitive ID. Call update_top_grid after filling new bricks.
#[derive(Debug)]
pub struct VoxelSet {
    grid: Vec<u32>,
    bricks: Vec<[u32; 512]>,
    top: [u32; 16],
    opacity: bool,
}
struct Walker<'a> {
    ray: &'a Ray,
    inv: Vec3,
    step: [i32; 3],
    nudge: Vec3,
    delta: Vec3,
}
struct Level {
    pos: [usize; 3],
    next: Vec3,
    delta: Vec3,
}

impl Walker<'_> {
    fn level(&self, t: f32, base: [usize; 3], size: usize, dim: usize) -> Level {
        let mut next = [0.; 3];
        let mut delta = [0.; 3];
        let pos = std::array::from_fn(|i| {
            let ratio = dim as f32 / 256.;
            let p = (self.ray.origin[i] + self.ray.direction[i] * t) * dim as f32
                + self.nudge[i] * ratio;
            let plane = (p.ceil() - f32::from(self.step[i] < 0)) * (1. / dim as f32);
            next[i] = (plane - self.ray.origin[i]) * self.inv[i];
            delta[i] = self.delta[i] * (8. / dim as f32);
            (p as i32)
                .saturating_sub(base[i] as i32)
                .clamp(0, size as i32 - 1) as usize
        });
        Level { pos, next, delta }
    }
    #[inline]
    fn advance(&self, level: &mut Level, t: &mut f32, size: usize) -> bool {
        let [x, y, z] = level.next;
        // Strict comparisons select Z, then Y, then X on ties.
        let axis = if x < y {
            if x < z {
                0
            } else {
                2
            }
        } else if y < z {
            1
        } else {
            2
        };
        let pos = (level.pos[axis] as i32 + self.step[axis]) as usize;
        if pos >= size {
            return false;
        }
        level.pos[axis] = pos;
        *t = level.next[axis];
        level.next[axis] += level.delta[axis];
        true
    }
}

impl Default for VoxelSet {
    fn default() -> Self {
        Self::new()
    }
}
impl VoxelSet {
    pub const OBJECT_DIM: usize = 256;
    pub fn new() -> Self {
        Self {
            grid: vec![0; 32768],
            bricks: vec![[0; 512]],
            top: [0; 16],
            opacity: false,
        }
    }
    /// BVHBase header for layout 9. VoxelSet has no native Save method.
    pub fn cache_header(&self) -> u32 {
        super::cache::HEADER + (8 << 24)
    }
    /// The inherited BVHBase flag. Update occupancy with [Self::update_top_grid].
    pub fn is_refittable(&self) -> bool {
        true
    }
    pub fn is_rebuildable(&self) -> bool {
        true
    }
    pub fn may_have_holes(&self) -> bool {
        false
    }
    pub fn has_ordered_nodes(&self) -> bool {
        true
    }
    pub fn is_over_aabbs(&self) -> bool {
        false
    }
    pub fn is_over_indices(&self) -> bool {
        false
    }
    pub fn has_opacity_micro_maps(&self) -> bool {
        self.opacity
    }
    /// Voxel traversal tests nonzero values and never reads triangle maps.
    /// Only the inherited presence flag is observable.
    pub fn set_opacity_micro_maps(&mut self, _data: &[u32], resolution: u32) {
        self.opacity = resolution != 0;
    }
    /// Set a voxel. Zero clears its value but keeps its brick allocated.
    pub fn set(&mut self, x: usize, y: usize, z: usize, value: u32) {
        assert!(x < 256 && y < 256 && z < 256);
        let id = &mut self.grid[x / 8 + y / 8 * 32 + z / 8 * 1024];
        if *id == 0 {
            *id = self.bricks.len() as u32;
            self.bricks.push([0; 512]);
        }
        self.bricks[*id as usize][voxel_offset(x % 8, y % 8, z % 8)] = value;
    }
    /// Recompute occupancy of each group of 4³ bricks.
    pub fn update_top_grid(&mut self) {
        self.top.fill(0);
        for (i, &id) in self.grid.iter().enumerate() {
            if id != 0 {
                let index = voxel_offset(i / 4 % 8, i / 128 % 8, i / 4096);
                self.top[index / 32] |= 1 << (index % 32);
            }
        }
    }
    pub fn brick_count(&self) -> usize {
        self.bricks.len() - 1
    }
    /// Normal of the nearest voxel boundary at a hit, preferring X on ties.
    pub fn normal(&self, ray: &Ray) -> Vec3 {
        let d: Vec3 = std::array::from_fn(|i| {
            let p = (ray.origin[i] + ray.hit.t * ray.direction[i]) * 256.;
            let f = p - p.floor();
            min(f, 1. - f)
        });
        let m = min(min(d[0], d[1]), d[2]);
        let axis = if m == d[0] {
            0
        } else if m == d[1] {
            1
        } else {
            2
        };
        let mut n = [0.; 3];
        n[axis] = if ray.direction[axis] > 0. { -1. } else { 1. };
        n
    }
    /// Returns the upstream voxel step count, including zero when traversal
    /// leaves the volume. A hit lowers the ray's exclusive distance limit.
    pub fn intersect(&self, ray: &mut Ray) -> u32 {
        let (steps, hit) = self.trace(ray);
        if let Some((t, value)) = hit {
            ray.hit.t = t;
            ray.set_hit_prim(value);
        }
        steps
    }
    pub fn is_occluded(&self, ray: &Ray) -> bool {
        self.trace(ray).1.is_some()
    }
    fn trace(&self, ray: &Ray) -> (u32, Option<(f32, u32)>) {
        let inv = ray.reciprocal();
        let mut t = 0.;
        if !ray.origin.iter().all(|x| (0.0..=1.).contains(x)) {
            let slab = |i: usize| {
                let a = -ray.origin[i] * inv[i];
                let b = (1. - ray.origin[i]) * inv[i];
                (min(a, b), max(a, b))
            };
            let (mut lo, mut hi) = slab(0);
            for i in 1..3 {
                let (a, b) = slab(i);
                lo = max(lo, a);
                hi = min(hi, b);
            }
            if hi < lo || lo > ray.hit.t || hi < 0. {
                return (0, None);
            }
            t = lo;
        }
        let eps = 1024. * f32::EPSILON * ray.origin.map(f32::abs).into_iter().fold(1., max);
        let step = ray
            .direction
            .map(|v| if v.is_sign_negative() { -1 } else { 1 });
        let walk = Walker {
            ray,
            inv,
            step,
            nudge: step.map(|s| s as f32 * eps),
            delta: std::array::from_fn(|i| step[i] as f32 * 0.125 * inv[i]),
        };
        let mut outer = walk.level(t, [0; 3], 8, 8);
        let mut steps = 0;
        while t < ray.hit.t {
            let [x, y, z] = outer.pos;
            let cell = voxel_offset(x, y, z);
            if self.top[cell / 32] & (1 << (cell % 32)) != 0 {
                let base = outer.pos.map(|p| 4 * p);
                let mut group = walk.level(t, base, 4, 32);
                loop {
                    let coords: [usize; 3] = std::array::from_fn(|i| base[i] + group.pos[i]);
                    let [x, y, z] = coords;
                    let id = self.grid[x + y * 32 + z * 1024];
                    if id != 0 {
                        let brick = &self.bricks[id as usize];
                        let mut inner = walk.level(t, coords.map(|p| p * 8), 8, 256);
                        loop {
                            steps += 1;
                            let [x, y, z] = inner.pos;
                            let v = brick[voxel_offset(x, y, z)];
                            if v != 0 {
                                return (steps, (t < ray.hit.t).then_some((t, v)));
                            }
                            if !walk.advance(&mut inner, &mut t, 8) {
                                break;
                            }
                        }
                    }
                    if !walk.advance(&mut group, &mut t, 4) {
                        break;
                    }
                }
            }
            if !walk.advance(&mut outer, &mut t, 8) {
                break;
            }
        }
        (0, None)
    }
}

impl super::instance::SingleTraversal for VoxelSet {
    fn intersect(&self, ray: &mut Ray) -> i32 {
        self.intersect(ray) as i32
    }
    fn is_occluded(&self, ray: &Ray) -> bool {
        self.is_occluded(ray)
    }
}
impl<'a> super::Instance<'a> {
    /// Place a voxel volume in a single-precision top-level tree.
    pub fn from_voxels(grid: &'a VoxelSet, transform: [f32; 16]) -> Self {
        Self::place(
            super::instance::Blas::Single(grid),
            super::Node {
                max: [1.; 3],
                ..Default::default()
            },
            transform,
        )
    }
}
