//! TinyBVH scalar and vector helpers. Matrices are row-major.
use super::{Float, Vec3, FAR};

/// Select the second operand on equality or unordered comparisons.
#[inline]
pub fn min<T: PartialOrd>(a: T, b: T) -> T {
    if a < b {
        a
    } else {
        b
    }
}

/// Select the second operand on equality or unordered comparisons.
#[inline]
pub fn max<T: PartialOrd>(a: T, b: T) -> T {
    if a > b {
        a
    } else {
        b
    }
}

/// Test the lower bound first, including for unordered inputs.
#[inline]
pub fn clamp<T: PartialOrd>(x: T, lo: T, hi: T) -> T {
    if x > lo {
        if x < hi {
            x
        } else {
            hi
        }
    } else {
        lo
    }
}

#[inline]
pub fn min_components<const N: usize>(a: [Float; N], b: [Float; N]) -> [Float; N] {
    std::array::from_fn(|i| min(a[i], b[i]))
}

#[inline]
pub fn max_components<const N: usize>(a: [Float; N], b: [Float; N]) -> [Float; N] {
    std::array::from_fn(|i| max(a[i], b[i]))
}

/// Accumulate from the first product to preserve signed zero.
#[inline]
pub fn dot<const N: usize>(a: [Float; N], b: [Float; N]) -> Float {
    const {
        assert!(N == 3 || (size_of::<Float>() == 4 && (N == 2 || N == 4)));
    }
    let mut sum = a[0] * b[0];
    for i in 1..N {
        sum += a[i] * b[i];
    }
    sum
}

#[inline]
pub fn cross([x, y, z]: Vec3, [a, b, c]: Vec3) -> Vec3 {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}

#[inline]
pub fn length(v: Vec3) -> Float {
    dot(v, v).sqrt()
}

#[inline]
pub fn normalize(v: Vec3) -> Vec3 {
    let l = length(v);
    let inv = if l == 0. { 0. } else { 1. / l };
    scale(v, inv)
}

/// Half the surface area of a box given its extents, including the empty sentinel.
#[inline]
pub fn half_area([x, y, z]: Vec3) -> Float {
    if x < -FAR {
        0.
    } else {
        x * y + y * z + z * x
    }
}

/// Index of the largest absolute component. Ties prefer Y, then X, then Z.
#[inline]
pub fn max_dim(v: Vec3) -> usize {
    let [x, y, z] = v.map(Float::abs);
    crate::dominant_axis::select(x > y, z > x, z > y)
}

#[inline]
fn row(m: &[Float; 16], v: Vec3, i: usize) -> Float {
    m[i] * v[0] + m[i + 1] * v[1] + m[i + 2] * v[2]
}

/// Apply the linear part of the matrix to a direction.
#[inline]
pub fn transform_vector(v: Vec3, m: &[Float; 16]) -> Vec3 {
    std::array::from_fn(|k| row(m, v, k * 4))
}

/// Apply translation and homogeneous division to a position.
#[inline]
pub fn transform_point(v: Vec3, m: &[Float; 16]) -> Vec3 {
    let p = std::array::from_fn(|k| row(m, v, 4 * k) + m[4 * k + 3]);
    let w = row(m, v, 12) + m[15];
    if w == 1. {
        p
    } else {
        p.map(|x| x * (1. / w))
    }
}

/// TinyBVH's multiply-add with the contraction mode of the reference build.
/// Use false for the double-precision header compiled with contraction off.
#[inline]
pub fn fma<const FUSED: bool>(a: Float, b: Float, c: Float) -> Float {
    if FUSED {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

#[inline]
pub fn neg<const N: usize>(a: [Float; N]) -> [Float; N] {
    a.map(|x| -x)
}

#[inline]
pub fn add<const N: usize>(a: [Float; N], b: [Float; N]) -> [Float; N] {
    std::array::from_fn(|i| a[i] + b[i])
}

#[inline]
pub fn add_assign<const N: usize>(a: &mut [Float; N], b: [Float; N]) {
    *a = add(*a, b);
}

#[inline]
pub fn sub<const N: usize>(a: [Float; N], b: [Float; N]) -> [Float; N] {
    std::array::from_fn(|i| a[i] - b[i])
}

/// Component-wise product.
#[inline]
pub fn mul<const N: usize>(a: [Float; N], b: [Float; N]) -> [Float; N] {
    std::array::from_fn(|i| a[i] * b[i])
}

#[inline]
pub fn scale<const N: usize>(a: [Float; N], s: Float) -> [Float; N] {
    a.map(|x| x * s)
}

/// Compute scalar times vector in that operand order.
#[inline]
pub fn scale_left<const N: usize>(s: Float, a: [Float; N]) -> [Float; N] {
    a.map(|x| s * x)
}

#[inline]
pub fn scale_assign(a: &mut Vec3, s: Float) {
    *a = scale(*a, s);
}

/// Divide the scalar by each component directly, without reciprocal saturation.
#[inline]
pub fn div_from<const N: usize>(s: Float, a: [Float; N]) -> [Float; N] {
    a.map(|x| s / x)
}

#[inline]
pub fn div(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] / b[i])
}

/// Read a native-endian component from a possibly unaligned byte slice.
/// The lane index counts components, including when the base is unaligned.
#[inline]
pub fn get_lane(data: &[u8], lane: usize) -> Option<Float> {
    let width = size_of::<Float>();
    let start = crate::vector_lanes::offset(data.len(), lane, width)?;
    Some(Float::from_ne_bytes(
        data[start..start + width].try_into().unwrap(),
    ))
}
