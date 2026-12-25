use super::{ray::sub, Bvh, Float, Hit, Index, Ray, Triangle, Vec3};

impl Ray {
    // Woop et al. Preserve the reference's cyclic C,A,B vertex ordering.
    pub(super) fn watertight(&self, [c, a, b]: Triangle, prim: Index, inv: Vec3) -> Option<Hit> {
        let d = self.direction;
        let z = super::math::max_dim(d);
        let (x, y) = crate::dominant_axis::projection(z, d[z] < 0.);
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
        let index = opmap_index(h.u, h.v, self.n);
        self.opaque_at(h.prim, index)
    }
    #[inline]
    pub(super) fn opaque_at(&self, prim: Index, index: u32) -> bool {
        let Some((word, bit)) = crate::opacity_bits::location(prim as usize, self.stride, index)
        else {
            return false;
        };
        self.data
            .get(word)
            .is_some_and(|&v| crate::opacity_bits::opaque(v, bit))
    }
}

#[inline]
fn opmap_index(u: Float, v: Float, resolution: u32) -> u32 {
    let n = resolution as Float;
    let row = ((u + v) * n) as i64;
    let diag = ((1. - u) * n) as i64;
    (row * row + (v * n) as i64 + diag - (resolution as i64 - 1 - row)) as u32
}
// The four coordinates are independent until the masked gather in the
// packed leaf. Compute only the low 32 bits, as in the NEON and x86 headers.
#[inline(always)]
pub(super) fn opmap_indices<const AVX8: bool>(
    u: [Float; 4],
    v: [Float; 4],
    resolution: u32,
) -> [u32; 4] {
    let n = resolution as Float;
    std::array::from_fn(|i| {
        // NEON converts doubles to signed 64-bit lanes before narrowing.
        let truncate = |x: Float| {
            if AVX8 {
                // CVTTPS2DQ returns the signed indefinite value for NaN
                // and out-of-range inputs. Rust already saturates below MIN.
                if x < 2147483648. {
                    x as i32 as u32
                } else {
                    i32::MIN as u32
                }
            } else if size_of::<Float>() == 8 && cfg!(target_arch = "aarch64") {
                x as i64 as u32
            } else {
                x as i32 as u32
            }
        };
        let row = truncate((u[i] + v[i]) * n);
        let diag = truncate((1. - u[i]) * n);
        let col = truncate(v[i] * n);
        crate::opacity_bits::index(row, diag, col, resolution)
    })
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

#[cfg(test)]
#[path = "opacity_test.rs"]
mod opacity_test;
