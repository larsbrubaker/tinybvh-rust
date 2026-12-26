//! SolveCostFit and Solve3x3 from the offline optimizer.
#[derive(Debug, Clone, Copy)]
pub struct Point {
    pub nodes: f64,
    pub prims: f64,
    pub ns: f64,
    pub error: f64,
    pub mb: f64,
    pub leaves: f64,
    pub bucket: usize,
}

#[derive(Debug, Default)]
pub struct Fit {
    pub points: usize,
    pub groups: usize,
    pub intersection: f32,
    pub r2: f64,
    pub pooled: f64,
    pub corr: f64,
    pub residual: f64,
    pub noise: f64,
    pub with_size: f64,
    pub per_mb: f64,
    pub per_node: f64,
    pub per_prim: f64,
    pub reason: Option<&'static str>,
}

impl Fit {
    pub fn refused(mut self, reason: &'static str) -> Self {
        self.intersection = 2.;
        self.reason = Some(reason);
        self
    }
}

fn solve3(mut a: [[f64; 3]; 3], mut rhs: [f64; 3]) -> Option<[f64; 3]> {
    for c in 0..3 {
        let mut pivot = c;
        for r in c + 1..3 {
            if a[r][c].abs() > a[pivot][c].abs() {
                pivot = r;
            }
        }
        if a[pivot][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, pivot);
        rhs.swap(c, pivot);
        let row = a[c];
        for r in c + 1..3 {
            let factor = a[r][c] / row[c];
            for (v, x) in a[r][c..].iter_mut().zip(&row[c..]) {
                *v -= factor * x;
            }
            rhs[r] -= factor * rhs[c];
        }
    }
    let mut out = [0.; 3];
    for r in (0..3).rev() {
        let mut v = rhs[r];
        for (x, y) in a[r][r + 1..].iter().zip(&out[r + 1..]) {
            v -= x * y;
        }
        out[r] = v / a[r][r];
    }
    Some(out)
}

pub fn solve(points: &[Point], groups: usize) -> Fit {
    let mut fit = Fit {
        points: points.len(),
        groups,
        ..Default::default()
    };
    if points.len() < 8 || groups == 0 {
        return fit.refused("too few usable samples");
    }
    // Remove the mean of each ray population separately. Memory size is
    // a diagnostic third column and never changes the two fitted costs.
    let mut means = vec![[0.; 4]; groups];
    let mut counts = vec![0usize; groups];
    let mut totals = [0.; 4];
    let values = |p: &Point| [p.nodes, p.prims, p.mb, p.ns];
    for p in points {
        counts[p.bucket] += 1;
        for (k, v) in values(p).into_iter().enumerate() {
            means[p.bucket][k] += v;
            totals[k] += v;
        }
    }
    for (row, count) in means.iter_mut().zip(counts) {
        if count > 0 {
            for v in row {
                *v /= count as f64;
            }
        }
    }
    let n = points.len() as f64;
    let [gn, gp, _, gt] = totals.map(|v| v / n);
    let center = |p: &Point| {
        let [a, b, c, d] = means[p.bucket];
        [p.nodes - a, p.prims - b, p.mb - c, p.ns - d]
    };
    let mut matrix = [[0.; 3]; 3];
    let mut rhs = [0.; 3];
    let mut stt = 0.;
    for p in points {
        let v = center(p);
        for i in 0..3 {
            for j in i..3 {
                matrix[i][j] += v[i] * v[j];
            }
            rhs[i] += v[i] * v[3];
        }
        stt += v[3] * v[3];
    }
    let [nn, np, _] = matrix[0];
    let pp = matrix[1][1];
    let det = nn * pp - np * np;
    fit.corr = if nn > 0. && pp > 0. {
        np / (nn * pp).sqrt()
    } else {
        1.
    };
    if det.abs() <= 1e-12 || det.is_nan() || stt <= 0. || stt.is_nan() {
        return fit.refused("the sample carries no usable variation");
    }
    let a = (pp * rhs[0] - np * rhs[1]) / det;
    let b = (nn * rhs[1] - np * rhs[0]) / det;
    fit.per_node = a;
    fit.per_prim = b;
    let (mut ssr, mut e2, mut sst, mut res) = (0., 0., 0., 0.);
    for p in points {
        let [dn, dp, _, dt] = center(p);
        let e = dt - (a * dn + b * dp);
        ssr += e * e;
        e2 += p.error * p.error;
        let pred = a * (p.nodes - gn) + b * (p.prims - gp);
        let dt = p.ns - gt;
        sst += dt * dt;
        res += (dt - pred) * (dt - pred);
    }
    fit.r2 = 1. - ssr / stt;
    fit.residual = (ssr / n).sqrt();
    fit.noise = 0.5 * (e2 / n).sqrt();
    fit.pooled = if sst > 0. { 1. - res / sst } else { 0. };
    matrix[1][0] = matrix[0][1];
    matrix[2][0] = matrix[0][2];
    matrix[2][1] = matrix[1][2];
    if let Some([x, y, z]) = solve3(matrix, rhs) {
        let mut rss = 0.;
        for p in points {
            let [dn, dp, dm, dt] = center(p);
            let e = dt - (x * dn + y * dp + z * dm);
            rss += e * e;
        }
        fit.with_size = 1. - rss / stt;
        fit.per_mb = z;
    }
    if fit.corr.abs() > 0.98 {
        return fit.refused("the two counts move together; the sample cannot separate them");
    }
    if a <= 0. || b <= 0. || a.is_nan() || b.is_nan() {
        let padded = !points.iter().any(|p| {
            p.leaves > 0. && (p.prims / p.leaves - points[0].prims / points[0].leaves).abs() > 1e-3
        });
        return fit.refused(if padded && b <= 0. {
            "every leaf is padded to a full slot here, so c_int is not identifiable"
        } else {
            "a coefficient came out negative"
        });
    }
    if fit.noise > 0.10 * gt {
        return fit.refused("the clock on this machine is too unsteady to calibrate against");
    }
    let allowed = if fit.noise * 2. > gt * 0.02 {
        fit.noise * 2.
    } else {
        gt * 0.02
    };
    if fit.residual > allowed && fit.r2 < 0.90 {
        return fit
            .refused("what the counts leave unexplained is well above the measurement error");
    }
    fit.intersection = (b / a).clamp(0.05, 50.) as f32;
    fit
}
