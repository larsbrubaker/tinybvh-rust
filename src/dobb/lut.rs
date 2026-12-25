// TinyBVH DOBB_LUT. Rows are stored in C++ order. Each column is a frame axis.
use super::{dot, unit, Vec3};
use std::{f32::consts::PI, sync::OnceLock};
type Matrix = [Vec3; 3];
type Projection = [(u8, i8); 3];

/// Discrete rotations, signed proxy axes and the nearest-frame lookup grid.
pub struct DobbLut {
    /// Distinct matrix components in first-occurrence order.
    pub rotation_values: [f32; 44],
    /// Row-major indices into [Self::rotation_values] as in DOBB_LUT::rotations.
    pub rotation_indices: [[[u8; 3]; 3]; 104],
    /// Expanded matrices, equivalent to DOBB_LUT::GetRawEntry.
    pub rotations: [Matrix; 104],
    pub reprojections: [[Projection; 6]; 104],
    pub azimuth_angles: [u8; 8192],
    pub(super) axes: [Vec3; 13],
}
// On Darwin, Clang pairs the two calls into a single sincos routine.
// A standalone debug sinf at angle bin 1 differs by one ULP and changes
// the winning rotation in cell 726. Round the pair once at table precision.
fn trig(x: f32) -> (f32, f32) {
    #[cfg(any(target_vendor = "apple", target_arch = "wasm32"))]
    {
        let (s, c) = f64::from(x).sin_cos();
        (s as f32, c as f32)
    }
    #[cfg(not(any(target_vendor = "apple", target_arch = "wasm32")))]
    x.sin_cos()
}
fn rodrigues([x, y, z]: Vec3, angle: f32) -> Matrix {
    let (s, c) = trig(angle);
    let d = 1. - c;
    [
        [c + d * x * x, d * x * y - s * z, d * x * z + s * y],
        [d * x * y + s * z, c + d * y * y, d * y * z - s * x],
        [d * x * z - s * y, d * y * z + s * x, c + d * z * z],
    ]
}
pub(super) fn columns(m: Matrix) -> Matrix {
    std::array::from_fn(|i| m.map(|row| row[i]))
}
fn major(v: Vec3) -> usize {
    let d = usize::from(v[1] > v[0]);
    if v[2] > v[d] {
        2
    } else {
        d
    }
}
// On wasm the single-precision inverse trig functions can land on the
// other side of an angle bin. Round the result once, as for trig above.
fn acos(x: f32) -> f32 {
    if cfg!(target_arch = "wasm32") {
        f64::from(x).acos() as f32
    } else {
        x.acos()
    }
}
fn atan2(y: f32, x: f32) -> f32 {
    if cfg!(target_arch = "wasm32") {
        f64::from(y).atan2(f64::from(x)) as f32
    } else {
        y.atan2(x)
    }
}
fn cell(b: Matrix) -> usize {
    let diag = [b[0][0], b[1][1], b[2][2]];
    let angle = acos(((diag[0] + diag[1] + diag[2] - 1.) * 0.5).clamp(-1., 1.));
    let axis = if angle.sin() > 1e-4 {
        unit([b[1][2] - b[2][1], b[2][0] - b[0][2], b[0][1] - b[1][0]])
    } else if angle < 1. {
        [0., 0., 1.]
    } else {
        let k = major(diag);
        let s = ((diag[k] + 1.) * 0.5).max(0.).sqrt();
        unit(std::array::from_fn(|i| {
            if i == k {
                s
            } else {
                (b[i][k] + b[k][i]) / (4. * s)
            }
        }))
    };
    let bin = |f: f32, n: usize| ((f * n as f32) as usize).min(n - 1);
    let az = bin((atan2(axis[1], axis[0]) + PI) / (2. * PI), 32);
    let polar = bin(acos(axis[2].clamp(-1., 1.)) / PI, 16);
    crate::partition::dobb_cell(bin(angle / PI, 16), polar, az)
}
fn projection(v: Vec3, axes: &[Vec3; 13]) -> Projection {
    let a = v.map(f32::abs);
    let k = major(a);
    let j = (k + 1) % 3;
    let l = (k + 2) % 3;
    let signs = v.map(|x| if x >= 0. { 1. } else { -1. });
    let mut center = [0.; 3];
    center[k] = signs[k];
    let mut edge = center;
    let d = if a[j] >= a[l] { j } else { l };
    edge[d] = signs[d];
    [center, signs, edge].map(|p| {
        let v = unit(p);
        for (i, &axis) in axes.iter().enumerate() {
            let c = dot(axis, v);
            if c.abs() > 0.999 {
                return (i as u8, if c > 0. { 1 } else { -1 });
            }
        }
        unreachable!("cube direction missing from proxy axes")
    })
}
fn nearest(i: usize, frames: &[Matrix; 104]) -> u8 {
    let angle = ((i / 512) as f32 + 0.5) / 16. * PI;
    let polar = ((i / 32 % 16) as f32 + 0.5) / 16. * PI;
    let az = ((i % 32) as f32 + 0.5) / 32. * 2. * PI - PI;
    let (sp, cp) = trig(polar);
    let (sa, ca) = trig(az);
    let axis = [sp * ca, sp * sa, cp];
    let basis = columns(rodrigues(axis, angle));
    let mut best = -1.;
    let mut id = 0;
    for (idx, m) in frames.iter().enumerate() {
        let a = m.map(|v| basis.map(|b| dot(v, b).abs()));
        for [x, y, z] in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let score = a[0][x] + a[1][y] + a[2][z];
            if score > best {
                best = score;
                id = idx as u8
            }
        }
    }
    id
}
impl DobbLut {
    pub fn get() -> &'static Self {
        static LUT: OnceLock<DobbLut> = OnceLock::new();
        LUT.get_or_init(Self::build)
    }
    pub fn rotation_for_basis(&self, basis: Matrix) -> u8 {
        self.azimuth_angles[cell(basis)]
    }
    fn build() -> Self {
        let axes = [
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [1., 1., 0.],
            [1., -1., 0.],
            [1., 0., 1.],
            [1., 0., -1.],
            [0., 1., 1.],
            [0., 1., -1.],
            [1., 1., 1.],
            [1., 1., -1.],
            [1., -1., 1.],
            [1., -1., -1.],
        ]
        .map(unit);
        // Reuse the first component within the upstream tolerance. The
        // resulting matrix values are compared bit for bit by the oracle.
        let mut values = [0f32; 44];
        let mut used = 0;
        let rotation_indices = std::array::from_fn(|i| {
            let angle = (i % 8 / 2 + 1) as f32 * (PI / 8.);
            let m = rodrigues(axes[i / 8], if i % 2 == 0 { angle } else { -angle });
            m.map(|row| {
                row.map(|v| {
                    let found = values[..used].iter().position(|&x| (x - v).abs() < 1e-6);
                    let (index, next) = crate::wide_state::dobb_component(used, found)
                        .expect("DOBB rotation table exceeds 44 values");
                    if found.is_none() {
                        values[index as usize] = v;
                    }
                    used = next;
                    index
                })
            })
        });
        let rotations = rotation_indices.map(|m| m.map(|row| row.map(|i| values[i as usize])));
        let frames = rotations.map(columns);
        let reprojections = frames.map(|m| {
            std::array::from_fn(|i| {
                let dir = m[i / 2];
                projection(if i % 2 == 0 { dir } else { dir.map(|x| -x) }, &axes)
            })
        });
        let azimuth_angles = std::array::from_fn(|i| nearest(i, &frames));
        Self {
            rotation_values: values,
            rotation_indices,
            rotations,
            reprojections,
            azimuth_angles,
            axes,
        }
    }
}
