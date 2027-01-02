//! Numerical core shared by the `zeta_zero_hunter` and `zeta_sum_at_zero` binaries:
//! complex arithmetic, theta and Gram points, Z(t) by Euler-Maclaurin / Riemann-Siegel,
//! and the Gram-block zero search with Illinois refinement.

use std::f64::consts::{E, PI};
use std::ops::{Add, Div, Mul, Neg, Sub};

use serde::{Deserialize, Serialize};

pub const TAU: f64 = 2.0 * PI;
pub const T_EM: f64 = 5000.0; // below this height use Euler-Maclaurin, above it Riemann-Siegel

// ------------------------------------------------------------------ tables
/// log(n) and 1/sqrt(n) for n = 0..nmax (index 0 unused). One per worker thread.
pub struct Tables {
    pub log: Vec<f64>,
    pub isq: Vec<f64>,
}

impl Tables {
    pub fn new() -> Self {
        Tables { log: vec![0.0], isq: vec![1.0] }
    }

    pub fn ensure(&mut self, nmax: usize) {
        if nmax < self.log.len() {
            return;
        }
        let size = (nmax + 1).max(2 * self.log.len());
        self.log = (0..size).map(|n| if n == 0 { 0.0 } else { (n as f64).ln() }).collect();
        self.isq = (0..size).map(|n| if n == 0 { 1.0 } else { 1.0 / (n as f64).sqrt() }).collect();
    }
}

// ------------------------------------------------------------------ complex numbers
#[derive(Clone, Copy, Debug)]
pub struct C {
    pub re: f64,
    pub im: f64,
}

impl C {
    pub fn new(re: f64, im: f64) -> C {
        C { re, im }
    }
    pub fn exp(self) -> C {
        let m = self.re.exp();
        C::new(m * self.im.cos(), m * self.im.sin())
    }
}

impl Add for C {
    type Output = C;
    fn add(self, o: C) -> C {
        C::new(self.re + o.re, self.im + o.im)
    }
}

impl Sub for C {
    type Output = C;
    fn sub(self, o: C) -> C {
        C::new(self.re - o.re, self.im - o.im)
    }
}

impl Mul for C {
    type Output = C;
    fn mul(self, o: C) -> C {
        C::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
}

impl Mul<f64> for C {
    type Output = C;
    fn mul(self, k: f64) -> C {
        C::new(self.re * k, self.im * k)
    }
}

impl Div for C {
    type Output = C;
    fn div(self, o: C) -> C {
        // Smith's algorithm, as NumPy uses
        if o.re.abs() >= o.im.abs() {
            let r = o.im / o.re;
            let d = o.re + o.im * r;
            C::new((self.re + self.im * r) / d, (self.im - self.re * r) / d)
        } else {
            let r = o.re / o.im;
            let d = o.re * r + o.im;
            C::new((self.re * r + self.im) / d, (self.im * r - self.re) / d)
        }
    }
}

// ------------------------------------------------------------------ theta, Gram points
pub fn theta(t: f64) -> f64 {
    t / 2.0 * (t / TAU).ln() - t / 2.0 - PI / 8.0 + 1.0 / (48.0 * t) + 7.0 / (5760.0 * t.powi(3))
}

/// g_n with theta(g_n) = n*pi, for an integer n >= -1.
pub fn gram_point(n: f64) -> f64 {
    let x = (8.0 * n + 1.0) / (8.0 * E);
    let mut w = x.ln_1p(); // Lambert W(x) by Newton
    for _ in 0..50 {
        let ew = w.exp();
        w -= (w * ew - x) / (ew * (w + 1.0));
    }
    let mut g = TAU * (1.0 + w).exp();
    for _ in 0..12 {
        // polish on the full theta
        g -= (theta(g) - n * PI) / (0.5 * (g / TAU).ln());
    }
    g
}

// ------------------------------------------------------------------ Z(t)
pub fn c0(p: f64) -> f64 {
    let mut p = p;
    let mut c = (TAU * p).cos();
    if c.abs() < 1e-9 {
        // removable singularity at p = 1/4, 3/4
        p += 1e-7;
        c = (TAU * p).cos();
    }
    (TAU * (p * p - p - 1.0 / 16.0)).cos() / c
}

pub fn c1(p: f64) -> f64 {
    let h = 1e-3;
    let d3 = (c0(p + 2.0 * h) - 2.0 * c0(p + h) + 2.0 * c0(p - h) - c0(p - 2.0 * h)) / (2.0 * h.powi(3));
    -d3 / (96.0 * PI * PI)
}

pub fn z_riemann_siegel(t: f64, tab: &mut Tables) -> f64 {
    let a = (t / TAU).sqrt();
    let n_terms = a.floor() as usize;
    let p = a - n_terms as f64;
    let th = theta(t);
    tab.ensure(n_terms);
    let mut acc = 0.0;
    for n in 1..=n_terms {
        acc += (th - t * tab.log[n]).cos() * tab.isq[n];
    }
    let sign = if (n_terms as i64 - 1).rem_euclid(2) == 1 { -1.0 } else { 1.0 };
    2.0 * acc + sign * a.powf(-0.5) * (c0(p) + c1(p) / a)
}

pub const BF: [f64; 10] = [
    1.0 / 12.0,
    -1.0 / 720.0,
    1.0 / 30240.0,
    -1.0 / 1209600.0,
    1.0 / 47900160.0,
    -691.0 / 1307674368000.0,
    1.0 / 74724249600.0,
    -3617.0 / 10670622842880000.0,
    43867.0 / 5109094217170944000.0,
    -174611.0 / 802857662698291200000.0,
];

/// Euler-Maclaurin on a batch; the number of terms depends on the largest t in the batch.
pub fn z_euler_maclaurin(ts: &[f64], tab: &mut Tables) -> Vec<f64> {
    let smax = ts.iter().map(|&t| 0.5f64.hypot(t)).fold(0.0, f64::max);
    let n = (smax / TAU * 2.0).ceil() as usize + 10;
    tab.ensure(n);
    let logn = (n as f64).ln();
    ts.iter()
        .map(|&t| {
            let s = C::new(0.5, t);
            let mut acc = C::new(0.0, 0.0);
            for k in 1..n {
                acc = acc + (s * (-tab.log[k])).exp();
            }
            let ns = (s * (-logn)).exp();
            acc = acc + (ns * (n as f64)) / (s - C::new(1.0, 0.0)) + ns * 0.5;
            let mut r = s;
            let mut npow = 1.0 / n as f64;
            for (k, &bf) in BF.iter().enumerate() {
                let k = (k + 1) as f64;
                acc = acc + (r * (bf * npow)) * ns;
                r = r * (s + C::new(2.0 * k - 1.0, 0.0)) * (s + C::new(2.0 * k, 0.0));
                npow /= (n * n) as f64;
            }
            let th = theta(t);
            (C::new(th.cos(), th.sin()) * acc).re
        })
        .collect()
}

/// Z(t) for a batch of heights.
pub fn z_batch(ts: &[f64], tab: &mut Tables) -> Vec<f64> {
    let mut out = vec![0.0; ts.len()];
    let low: Vec<usize> = (0..ts.len()).filter(|&i| ts[i] < T_EM).collect();
    if !low.is_empty() {
        let lt: Vec<f64> = low.iter().map(|&i| ts[i]).collect();
        let lz = z_euler_maclaurin(&lt, tab);
        for (j, &i) in low.iter().enumerate() {
            out[i] = lz[j];
        }
    }
    for i in 0..ts.len() {
        if !(ts[i] < T_EM) {
            out[i] = z_riemann_siegel(ts[i], tab);
        }
    }
    out
}

// ------------------------------------------------------------------ one chunk
pub fn gram_sign(n: i64) -> f64 {
    if n.rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Smallest Gram index >= n whose Gram point is good.
pub fn first_good_gram(n: i64, tab: &mut Tables) -> i64 {
    let mut n = n;
    loop {
        let ns: Vec<i64> = (n..n + 64).collect();
        let g: Vec<f64> = ns.iter().map(|&k| gram_point(k as f64)).collect();
        let z = z_batch(&g, tab);
        for (i, &k) in ns.iter().enumerate() {
            if gram_sign(k) * z[i] > 0.0 {
                return k;
            }
        }
        n += 64;
    }
}

/// Illinois (modified regula falsi) on many brackets at once.
pub fn refine(lo: &[f64], hi: &[f64], flo: &[f64], fhi: &[f64], tab: &mut Tables) -> Vec<f64> {
    let mut a = lo.to_vec();
    let mut b = hi.to_vec();
    let mut fa = flo.to_vec();
    let mut fb = fhi.to_vec();
    let mut active = vec![true; a.len()];
    for _ in 0..60 {
        let idx: Vec<usize> = (0..a.len()).filter(|&i| active[i]).collect();
        if idx.is_empty() {
            break;
        }
        let c: Vec<f64> = idx
            .iter()
            .map(|&i| {
                let (aa, bb, faa, fbb) = (a[i], b[i], fa[i], fb[i]);
                let c = (aa * fbb - bb * faa) / (fbb - faa);
                if c <= aa.min(bb) || c >= aa.max(bb) {
                    0.5 * (aa + bb)
                } else {
                    c
                }
            })
            .collect();
        let fc = z_batch(&c, tab);
        for (j, &i) in idx.iter().enumerate() {
            let (aa, bb, faa, fbb) = (a[i], b[i], fa[i], fb[i]);
            if fc[j] * fbb < 0.0 {
                a[i] = bb;
                fa[i] = fbb;
            } else {
                a[i] = aa;
                fa[i] = faa * 0.5;
            }
            b[i] = c[j];
            fb[i] = fc[j];
            let done = (b[i] - a[i]).abs() < 1e-12 * 1.0f64.max(c[j]) || fc[j] == 0.0;
            if done {
                active[i] = false;
            }
        }
    }
    b
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Failure {
    pub t_from: f64,
    pub t_to: f64,
    pub expected: i64,
}

pub struct ChunkResult {
    pub chunk: u64,
    pub b0: i64,
    pub b1: i64,
    pub zeros: Vec<f64>,
    pub expected: i64,
    pub failures: Vec<Failure>,
}

pub fn process_chunk(c: u64, n_start: i64, size: i64, tab: &mut Tables) -> ChunkResult {
    let b0 = first_good_gram(n_start + c as i64 * size, tab);
    let b1 = first_good_gram(n_start + (c as i64 + 1) * size, tab);
    let ns: Vec<i64> = (b0..=b1).collect();
    let g: Vec<f64> = ns.iter().map(|&k| gram_point(k as f64)).collect();
    let zg = z_batch(&g, tab);
    let good: Vec<usize> = (0..ns.len()).filter(|&i| gram_sign(ns[i]) * zg[i] > 0.0).collect();

    let (mut lo, mut hi, mut flo, mut fhi) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    // blocks of length 1: the sign change between two good Gram points is guaranteed
    for w in good.windows(2) {
        if w[1] - w[0] == 1 {
            let i = w[0];
            lo.push(g[i]);
            hi.push(g[i + 1]);
            flo.push(zg[i]);
            fhi.push(zg[i + 1]);
        }
    }

    // longer blocks: sample, and resample more finely until the count is right
    let mut pending: Vec<(usize, usize)> =
        good.windows(2).filter(|w| w[1] - w[0] > 1).map(|w| (w[0], w[1])).collect();
    for &m in &[4usize, 32, 256] {
        if pending.is_empty() {
            break;
        }
        let mut pts: Vec<Vec<f64>> = Vec::with_capacity(pending.len());
        for &(i, j) in &pending {
            let mut t = Vec::with_capacity((j - i) * m + 1);
            for k in i..j {
                let d = g[k + 1] - g[k];
                for f in 0..m {
                    t.push(g[k] + d * (f as f64 / m as f64));
                }
            }
            t.push(g[j]);
            pts.push(t);
        }
        let all: Vec<f64> = pts.iter().flatten().copied().collect();
        let allz = z_batch(&all, tab);
        let mut still = Vec::new();
        let mut pos = 0;
        for (&(i, j), t) in pending.iter().zip(&pts) {
            let z = &allz[pos..pos + t.len()];
            pos += t.len();
            let sc: Vec<usize> = (0..t.len() - 1).filter(|&k| z[k] * z[k + 1] < 0.0).collect();
            if sc.len() >= j - i {
                for &k in &sc {
                    lo.push(t[k]);
                    hi.push(t[k + 1]);
                    flo.push(z[k]);
                    fhi.push(z[k + 1]);
                }
            } else {
                still.push((i, j));
            }
        }
        pending = still;
    }
    // Rosser's rule failed or zeros too close
    let failures: Vec<Failure> = pending
        .iter()
        .map(|&(i, j)| Failure { t_from: g[i], t_to: g[j], expected: (j - i) as i64 })
        .collect();

    let mut zeros = refine(&lo, &hi, &flo, &fhi, tab);
    zeros.sort_by(f64::total_cmp);
    ChunkResult { chunk: c, b0, b1, zeros, expected: b1 - b0, failures }
}

// ------------------------------------------------------------------ more complex helpers
impl C {
    /// |z|
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    /// x^z for real x > 0, i.e. exp(z ln x)
    pub fn real_pow(x: f64, z: C) -> C {
        (z * x.ln()).exp()
    }
}

impl Neg for C {
    type Output = C;
    fn neg(self) -> C {
        C::new(-self.re, -self.im)
    }
}

impl Div<f64> for C {
    type Output = C;
    fn div(self, k: f64) -> C {
        C::new(self.re / k, self.im / k)
    }
}

impl Add<f64> for C {
    type Output = C;
    fn add(self, k: f64) -> C {
        C::new(self.re + k, self.im)
    }
}

impl Sub<f64> for C {
    type Output = C;
    fn sub(self, k: f64) -> C {
        C::new(self.re - k, self.im)
    }
}

/// The k-th zero's height t_k (k >= 1), found with the same Gram-block search as the
/// hunter: one 400-interval chunk around k. Returns (t_k, count_check_ok).
pub fn kth_zero(k: i64) -> Result<(f64, bool), String> {
    if k < 1 {
        return Err("--k must be at least 1".into());
    }
    let mut tab = Tables::new();
    let n_start = (-1i64).max(k - 2 - 200);
    let r = process_chunk(0, n_start, 400, &mut tab);
    let i = k - (r.b0 + 2);
    if i < 0 || i as usize >= r.zeros.len() {
        return Err(format!(
            "could not locate zero #{} (the Gram block check failed near it); \
             pass a zeros file with --zeros instead",
            k
        ));
    }
    Ok((r.zeros[i as usize], r.zeros.len() as i64 == r.expected))
}
