use super::{ray::sub, Bvh, Float, Hit, Index, Ray, Triangle, Vec3};

impl Ray {
    // Woop et al. Preserve the reference's cyclic C,A,B vertex ordering.
    pub(super) fn watertight(&self, [c, a, b]: Triangle, prim: Index, inv: Vec3) -> Option<Hit> {
        let d = self.direction;
        let mut z = if d[0].abs() > d[1].abs() { 0 } else { 1 };
        if d[2].abs() > d[z].abs() {
            z = 2;
        }
        let mut x = (1 << z) & 3;
        let mut y = (1 << x) & 3;
        if d[z] < 0. {
            std::mem::swap(&mut x, &mut y);
        }
        let sz = inv[z];
        let (sx, sy) = (d[x] * sz, d[y] * sz);
        let project = |p| {
            let v = sub(p, self.origin);
            [v[x] - sx * v[z], v[y] - sy * v[z], sz * v[z]]
        };
        let [ax, ay, az] = project(a);
        let [bx, by, bz] = project(b);
        let [cx, cy, cz] = project(c);
        let u = cx * by - cy * bx;
        let v = ax * cy - ay * cx;
        let w = bx * ay - by * ax;
        if !((u >= 0. && v >= 0. && w >= 0.) || (u <= 0. && v <= 0. && w <= 0.)) {
            return None;
        }
        let det = u + v + w;
        if det == 0. {
            return None;
        }
        let reciprocal = 1. / det;
        let t = (u * az + v * bz + w * cz) * reciprocal;
        (t >= 0. && t < self.hit.t).then_some(Hit {
            t,
            u: u * reciprocal,
            v: v * reciprocal,
            prim,
            inst: self.inst_idx,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Opacity<'a> {
    data: &'a [u32],
    n: u32,
    stride: usize,
}
// A standalone MBVH has no lifetime tied to its input. Keep the map
// words (including edge padding) alive independently of later BVH2 edits.
#[derive(Clone, Debug)]
pub(super) struct MapSnapshot {
    data: std::sync::Arc<[u32]>,
    resolution: u32,
    stride: usize,
}

impl MapSnapshot {
    pub(super) fn view(&self) -> Opacity<'_> {
        Opacity {
            data: &self.data,
            n: self.resolution,
            stride: self.stride,
        }
    }
}

// GPU layouts do not sample map words. Their source is read-only to
// callers, so retain only the conflict result until the next conversion.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct MapConflict(bool);
impl MapConflict {
    pub(super) fn new(source: Option<Opacity<'_>>, data: &[u32], resolution: u32) -> Self {
        Self(source.is_some_and(|src| {
            crate::wide_state::map_conflict(resolution, src.n, src.data.as_ptr() == data.as_ptr())
        }))
    }
    pub(super) fn check(self) {
        assert!(
            !self.0,
            "CopyBasePropertiesFrom( .. ), source and target have different opacity micromaps."
        );
    }
}

impl<'a> Opacity<'a> {
    // CopyBasePropertiesFrom compares the starting address and subdivision.
    // Two different slices containing identical words still conflict.
    pub(super) fn inherit(destination: Option<Self>, source: Option<Self>) -> Option<Self> {
        if let Some(dst) = destination {
            MapConflict::new(source, dst.data, dst.n).check();
        }
        destination.or(source)
    }

    pub(super) fn snapshot(self) -> MapSnapshot {
        MapSnapshot {
            data: self.data.into(),
            resolution: self.n,
            stride: self.stride,
        }
    }
    pub(super) fn new(data: &'a [u32], resolution: u32, triangles: usize) -> Option<Self> {
        if resolution == 0 {
            return None;
        }
        let bits = resolution
            .checked_mul(resolution)
            .expect("map resolution overflow");
        assert!(bits <= i32::MAX as u32);
        let stride = bits.div_ceil(32) as usize;
        assert!(data.len() / stride >= triangles);
        Some(Self {
            data,
            n: resolution,
            stride,
        })
    }
    pub(super) fn resolution(self) -> u32 {
        self.n
    }
    pub(super) fn covers(&self, triangles: usize) -> bool {
        self.data.len() / self.stride >= triangles
    }
    pub(super) fn opaque(&self, h: Hit) -> bool {
        let n = self.n as Float;
        let row = ((h.u + h.v) * n) as i64;
        let diag = ((1. - h.u) * n) as i64;
        let index = row * row + (h.v * n) as i64 + diag - (self.n as i64 - 1 - row);
        // At a shared edge the formula can index beyond the last word.
        // Respect supplied padding, treating missing storage as transparent.
        let (offset, bit) = crate::partition::map_bit(index as u32);
        let base = h.prim as usize * self.stride;
        self.data[base..]
            .get(offset as usize)
            .is_some_and(|v| v & (1 << bit) != 0)
    }
}
impl<'a> Bvh<'a> {
    /// Select the upstream WATERTIGHT_TRITEST triangle routine on this tree.
    pub fn set_watertight(&mut self, enabled: bool) {
        self.watertight = enabled;
    }
    /// One bit per microtriangle in original primitive order. Each primitive
    /// starts on a fresh word. Resolution zero disables the maps.
    pub fn set_opacity_micro_maps(&mut self, data: &'a [u32], resolution: u32) {
        self.opacity = Opacity::new(data, resolution, self.geometry.view().count());
    }
}
