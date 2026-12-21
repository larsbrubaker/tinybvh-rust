use std::array::from_fn;
pub type V = [f32; 3];
pub type Matrix = [f32; 16];
pub fn add(a: V, b: V) -> V {
    from_fn(|i| a[i] + b[i])
}
pub fn sub(a: V, b: V) -> V {
    from_fn(|i| a[i] - b[i])
}
pub fn mul(a: V, s: f32) -> V {
    a.map(|x| x * s)
}
pub fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: V, b: V) -> V {
    from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        a[j] * b[k] - a[k] * b[j]
    })
}
pub fn norm(a: V) -> V {
    let l = dot(a, a).sqrt();
    mul(a, if l == 0. { 0. } else { 1. / l })
}
pub fn transform(m: Matrix, v: V) -> V {
    from_fn(|i| dot([m[4 * i], m[4 * i + 1], m[4 * i + 2]], v))
}
pub fn compose(a: Matrix, b: Matrix) -> Matrix {
    from_fn(|i| {
        let r = i & 12;
        let c = i & 3;
        a[r] * b[c] + a[r + 1] * b[4 + c] + a[r + 2] * b[8 + c] + a[r + 3] * b[12 + c]
    })
}
pub fn basis([p, q, r]: [V; 3], uv: [[f32; 2]; 3]) -> [V; 3] {
    let a = sub(q, p);
    let b = sub(r, p);
    let n = norm(cross(a, b));
    let [x, y] = [uv[1][0] - uv[0][0], uv[1][1] - uv[0][1]];
    let [u, v] = [uv[2][0] - uv[0][0], uv[2][1] - uv[0][1]];
    let (mut t, mut bit) = if x * x + y * y == 0. || u * u + v * v == 0. {
        let t = if n[0].abs() > n[1].abs() {
            mul([-n[2], 0., n[0]], 1. / (n[0] * n[0] + n[2] * n[2]).sqrt())
        } else {
            mul([0., n[2], -n[1]], 1. / (n[1] * n[1] + n[2] * n[2]).sqrt())
        };
        (t, norm(cross(n, t)))
    } else {
        (
            norm(sub(mul(a, v), mul(b, y))),
            norm(sub(mul(b, x), mul(a, u))),
        )
    };
    if (t[0] + t[1] + t[2] + bit[0] + bit[1] + bit[2]).is_nan() {
        t = norm(a);
        bit = norm(cross(n, t))
    }
    [n, t, bit]
}
