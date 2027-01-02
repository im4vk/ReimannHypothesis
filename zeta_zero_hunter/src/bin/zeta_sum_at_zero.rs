//! zeta_sum_at_zero — put a zero into the zeta function and watch the sum go to 0.
//! Rust port of zeta_sum_at_zero.py.
//!
//!     zeta_sum_at_zero 14.134725141734693             # a zero height t (s = 1/2 + it)
//!     zeta_sum_at_zero --k 1                          # the k-th zero (computed, or from --zeros)
//!     zeta_sum_at_zero --k 250000 --zeros zeros.f64   # from zeta_zero_hunter output
//!     zeta_sum_at_zero 14.1347 --sigma 0.6            # move off the line: the sums stop at != 0
//!     zeta_sum_at_zero --k 1 --plot                   # figure with the paths and error curves
//!     zeta_sum_at_zero --k 1 --animate --save eta.gif # term-by-term animation
//!
//! The same terms n^(-s) are added in three ways:
//!   1. raw         S_N = sum_{n<=N} n^(-s)                                  diverges (for contrast)
//!   2. corrected   S_N - N^(-s)/2 + N^(1-s)/(s-1) + s N^(-s-1)/12           -> zeta(s)
//!   3. eta         E_N = sum_{n<=N} (-1)^(n+1) n^(-s)                        -> (1 - 2^(1-s)) zeta(s)
//!      eta, averaged   E_N - (-1)^(N+1) N^(-s)/2                             same limit
//!
//! Differences from the Python version:
//!   * --k without --zeros computes the zero with the zeta_zero_hunter algorithm instead of
//!     mpmath (agrees with mpmath to ~1e-14 for small k, ~1e-10 near k = 100,000).
//!   * There is no interactive window: without --save, --plot writes zeta_sum.png and
//!     --animate writes eta_animation.gif. Animations are GIF only (no .mp4).
//!   * Plotting needs the default "plot" feature (the plotters crate).

use std::error::Error;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use clap::Parser;
use zeta_zero_hunter::{kth_zero, BF, C, TAU};

type Res<T> = Result<T, Box<dyn Error>>;
const ZERO: C = C { re: 0.0, im: 0.0 };

#[derive(Parser)]
#[command(about = "Watch zeta's sums converge to 0 at a zero.")]
struct Args {
    /// zero height t, or a complex s such as 0.5+14.1347i
    #[arg(allow_negative_numbers = true)]
    value: Option<String>,
    /// use the k-th zero
    #[arg(long)]
    k: Option<i64>,
    /// zeros file (.f64) written by zeta_zero_hunter
    #[arg(long)]
    zeros: Option<String>,
    /// real part of s
    #[arg(long, default_value_t = 0.5, allow_negative_numbers = true)]
    sigma: f64,
    /// number of terms to add
    #[arg(long, default_value_t = 1e6)]
    terms: f64,
    /// draw paths and convergence curves
    #[arg(long)]
    plot: bool,
    /// animate the eta terms head to tail
    #[arg(long)]
    animate: bool,
    /// file for the figure (.png) or animation (.gif)
    #[arg(long)]
    save: Option<String>,
}

// ------------------------------------------------------------------ zeta reference value
/// Sum with pairwise splitting, like NumPy's .sum(), to keep rounding error small.
fn pairwise_sum(x: &[C]) -> C {
    if x.len() <= 8 {
        return x.iter().fold(ZERO, |a, &b| a + b);
    }
    let m = x.len() / 2;
    pairwise_sum(&x[..m]) + pairwise_sum(&x[m..])
}

/// zeta(s) by Euler-Maclaurin, accurate to ~1e-12 for |Im s| up to a few thousand.
fn zeta_reference(s: C) -> C {
    let n = (s.abs() / TAU * 2.0).ceil() as usize + 10;
    let nf = n as f64;
    let terms: Vec<C> = (1..n).map(|k| (-s * (k as f64).ln()).exp()).collect();
    let mut total = pairwise_sum(&terms);
    let ns = C::real_pow(nf, -s);
    total = total + (ns * nf) / (s - 1.0) + ns * 0.5;
    let mut r = s;
    let mut npow = 1.0 / nf;
    for (k, &bf) in BF.iter().enumerate() {
        let k = (k + 1) as f64;
        total = total + (r * (bf * npow)) * ns;
        r = r * ((s + (2.0 * k - 1.0)) * (s + 2.0 * k));
        npow /= nf * nf;
    }
    total
}

// ------------------------------------------------------------------ choosing s
fn parse_complex(v: &str) -> Res<C> {
    let body = v.trim_start_matches('(').trim_end_matches(')');
    let body = body
        .strip_suffix('j')
        .ok_or_else(|| format!("could not read {:?} as a complex number", v))?;
    let bytes = body.as_bytes();
    let mut split = None;
    for i in (1..bytes.len()).rev() {
        if (bytes[i] == b'+' || bytes[i] == b'-') && !matches!(bytes[i - 1], b'e' | b'E') {
            split = Some(i);
            break;
        }
    }
    let (re_s, im_s) = match split {
        Some(i) => (&body[..i], &body[i..]),
        None => ("0", body),
    };
    let bad = || format!("could not read {:?} as a complex number", v);
    let im = match im_s {
        "" | "+" => 1.0,
        "-" => -1.0,
        x => x.parse::<f64>().map_err(|_| bad())?,
    };
    let re = re_s.parse::<f64>().map_err(|_| bad())?;
    Ok(C::new(re, im))
}

fn get_zero(args: &Args) -> Res<C> {
    if let Some(v) = &args.value {
        let v = v.replace(' ', "").replace('I', "j").replace('i', "j");
        if v.contains('j') {
            return parse_complex(&v);
        }
        let t: f64 = v.parse().map_err(|_| format!("could not read {:?} as a number", v))?;
        return Ok(C::new(args.sigma, t));
    }
    let k = args
        .k
        .ok_or("Give a zero height t, a complex s like 0.5+14.1347i, or --k K")?;
    if let Some(z) = &args.zeros {
        let mut first = 1i64;
        let meta = Path::new(z).with_extension("json");
        if meta.exists() {
            let j: serde_json::Value = serde_json::from_str(&fs::read_to_string(&meta)?)?;
            first = j.get("first_index").and_then(|v| v.as_i64()).filter(|&v| v != 0).unwrap_or(1);
        }
        let len = (fs::metadata(z)?.len() / 8) as i64;
        let i = k - first;
        if i < 0 || i >= len {
            return Err(format!("{} holds zeros #{}..#{}", z, first, first + len - 1).into());
        }
        let mut f = File::open(z)?;
        f.seek(SeekFrom::Start(i as u64 * 8))?;
        let mut b = [0u8; 8];
        f.read_exact(&mut b)?;
        return Ok(C::new(args.sigma, f64::from_le_bytes(b)));
    }
    // The Python version asks mpmath here; this port finds the zero itself.
    let (t, ok) = kth_zero(k)?;
    if !ok {
        eprintln!("warning: the Gram block count check failed near zero #{}; its index may be off", k);
    }
    Ok(C::new(args.sigma, t))
}

// ------------------------------------------------------------------ the sums
const ROWS: usize = 1024;

/// Cumulative sum with much less rounding drift than one long running sum:
/// short running sums inside rows of 1024, and the row offsets added with compensation.
fn accurate_cumsum(x: &[C], carry: (C, C)) -> (Vec<C>, (C, C)) {
    let (mut hi, mut comp) = carry;
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(ROWS) {
        let off = hi + comp;
        let mut run = ZERO;
        for &v in row {
            run = run + v;
            out.push(run + off);
        }
        let y = run - comp; // Kahan summation on the running carry
        let t = hi + y;
        comp = (t - hi) - y;
        hi = t;
    }
    (out, (hi, comp))
}

fn round_half_even(x: f64) -> f64 {
    if (x - x.trunc()).abs() == 0.5 {
        2.0 * (x / 2.0).round()
    } else {
        x.round()
    }
}

/// Log-spaced record points: 60 of them, plus every power of 10, plus the last term.
fn marks(terms: i64) -> Vec<i64> {
    let top = (terms as f64).log10();
    let step = top / 59.0;
    let mut v: Vec<i64> = (0..60)
        .map(|i| {
            let y = if i == 59 { top } else { i as f64 * step };
            round_half_even(10f64.powf(y)) as i64
        })
        .collect();
    let mut p = 1i64;
    for _ in 0..13 {
        if p <= terms {
            v.push(p);
        }
        p *= 10;
    }
    v.push(terms);
    v.sort_unstable();
    v.dedup();
    v
}

struct Rec {
    raw: Vec<C>,
    corrected: Vec<C>,
    eta: Vec<C>,
    eta_avg: Vec<C>,
}

struct Paths {
    raw: Vec<C>,
    cor: Vec<C>,
    eta: Vec<C>,
}

/// Stream the terms in blocks; record the four sequences at log-spaced N.
fn run_sums(s: C, terms: i64, keep_path: usize, block: i64) -> (Vec<i64>, Rec, Paths) {
    let marks = marks(terms);
    let mut rec = Rec { raw: vec![], corrected: vec![], eta: vec![], eta_avg: vec![] };
    let mut paths = Paths { raw: vec![], cor: vec![], eta: vec![] };
    let (mut carry_s, mut carry_e) = ((ZERO, ZERO), (ZERO, ZERO));
    let (mut start, mut mi) = (1i64, 0usize);
    while start <= terms {
        let stop = terms.min(start + block - 1);
        let a: Vec<C> = (start..=stop).map(|n| (-s * (n as f64).ln()).exp()).collect(); // n^(-s)
        let sign: Vec<f64> = (start..=stop).map(|n| if n % 2 == 1 { 1.0 } else { -1.0 }).collect();
        let (sv, cs) = accurate_cumsum(&a, carry_s);
        carry_s = cs;
        let signed: Vec<C> = a.iter().zip(&sign).map(|(&x, &g)| x * g).collect();
        let (ev, ce) = accurate_cumsum(&signed, carry_e);
        carry_e = ce;
        // corrected sum at position j: S + N^(1-s)/(s-1) - N^(-s)/2 + s N^(-s-1)/12
        let corrected = |j: usize| -> C {
            let n = (start + j as i64) as f64;
            let aj = a[j];
            sv[j] + ((aj * n) / (s - 1.0) - aj * 0.5 + (s * aj) / (12.0 * n))
        };
        if start == 1 {
            let m = keep_path.min(a.len());
            paths.raw = sv[..m].to_vec();
            paths.cor = (0..m).map(|j| corrected(j)).collect();
            paths.eta = ev[..m].to_vec();
        }
        while mi < marks.len() && marks[mi] <= stop {
            let j = (marks[mi] - start) as usize;
            rec.raw.push(sv[j]);
            rec.corrected.push(corrected(j));
            rec.eta.push(ev[j]);
            rec.eta_avg.push(ev[j] - a[j] * (0.5 * sign[j]));
            mi += 1;
        }
        start = stop + 1;
    }
    (marks, rec, paths)
}

// ------------------------------------------------------------------ Python-style number formatting
/// like Python's f"{x:.{p}e}": 1.234e+05
fn py_e(x: f64, p: usize) -> String {
    if !x.is_finite() {
        return if x.is_nan() { "nan".into() } else if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let s = format!("{:.*e}", p, x);
    let (m, e) = s.split_once('e').unwrap();
    let e: i32 = e.parse().unwrap();
    format!("{}e{}{:02}", m, if e < 0 { '-' } else { '+' }, e.abs())
}

/// like Python's f"{x:+.3e}"
fn py_e_signed(x: f64, p: usize) -> String {
    let s = py_e(x, p);
    if s.starts_with('-') { s } else { format!("+{}", s) }
}

fn fmt_c(z: C) -> String {
    format!("{}{}i", py_e_signed(z.re, 3), py_e_signed(z.im, 3))
}

fn group(n: i64) -> String {
    let s = n.unsigned_abs().to_string();
    let len = s.len();
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (len - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    if n < 0 { format!("-{}", out) } else { out }
}

// ------------------------------------------------------------------ main
fn main() {
    if let Err(e) = run() {
        eprintln!("{}", e);
        std::process::exit(1);
    }
}

fn run() -> Res<()> {
    let args = Args::parse();
    let s = get_zero(&args)?;
    let terms = args.terms as i64;
    if terms < 1 {
        return Err("--terms must be at least 1".into());
    }
    let refz = zeta_reference(s);
    let factor = C::new(1.0, 0.0) - C::real_pow(2.0, C::new(1.0, 0.0) - s);
    let eta = factor * refz;
    println!("s = {:.6} + {:.12} i", s.re, s.im);
    println!("zeta(s), reference value:        {}    |zeta(s)| = {}", fmt_c(refz), py_e(refz.abs(), 3));
    println!("eta(s) = (1 - 2^(1-s)) zeta(s): {}    |eta(s)|  = {}\n", fmt_c(eta), py_e(eta.abs(), 3));
    if s.im.abs() / TAU > terms as f64 {
        println!("Note: the corrected sum only converges once N > |t|/(2 pi); add more --terms.\n");
    }

    let (marks, rec, paths) = run_sums(s, terms, 4000, 1_000_000);
    println!("{:>12}  {:>11}  {:>12}  {:>11}  {:>11}", "N", "|raw sum|", "|corrected|", "|eta sum|", "|eta avg|");
    let shown = [1, 10, 100, 1000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000];
    for i in 0..rec.raw.len() {
        if shown.contains(&marks[i]) || i == marks.len() - 1 {
            println!(
                "{:>12}  {:>11}  {:>12}  {:>11}  {:>11}",
                group(marks[i]),
                py_e(rec.raw[i].abs(), 3),
                py_e(rec.corrected[i].abs(), 3),
                py_e(rec.eta[i].abs(), 3),
                py_e(rec.eta_avg[i].abs(), 3)
            );
        }
    }
    let floor = refz.abs();
    println!("\nThe raw sum grows like N^(1-sigma)/|1-s|: the series itself does not converge for Re(s) <= 1.");
    println!("The plain eta sum converges slowly (error about N^(-sigma)/2); averaging two neighbours fixes that.");
    println!(
        "The corrected and eta sums shrink toward |zeta(s)| = {}{}",
        py_e(floor, 1),
        if floor < 1e-5 {
            " (a zero: the floor is set by the digits of t you entered)."
        } else {
            " (not a zero: the sums settle on this nonzero value)."
        }
    );

    if args.plot || args.animate {
        draw(&args, s, &marks, &rec, &paths, floor)?;
    }
    Ok(())
}

#[cfg(feature = "plot")]
fn draw(args: &Args, s: C, marks: &[i64], rec: &Rec, paths: &Paths, floor: f64) -> Res<()> {
    if args.animate {
        let path = args.save.clone().unwrap_or_else(|| "eta_animation.gif".into());
        if !path.to_lowercase().ends_with(".gif") {
            return Err("animations are saved as GIF only; use --save NAME.gif".into());
        }
        plotting::animate(s, &paths.eta, &path, 250)?;
        println!("saved {}", path);
    } else {
        let path = args.save.clone().unwrap_or_else(|| "zeta_sum.png".into());
        plotting::plot(s, marks, rec, paths, floor, &path)?;
        println!("saved {}", path);
    }
    Ok(())
}

#[cfg(not(feature = "plot"))]
fn draw(_: &Args, _: C, _: &[i64], _: &Rec, _: &Paths, _: f64) -> Res<()> {
    Err("this build has no plotting support; rebuild with the default \"plot\" feature".into())
}

// ------------------------------------------------------------------ figures
#[cfg(feature = "plot")]
mod plotting {
    use super::{group, Paths, Rec, Res};
    use plotters::prelude::*;
    use std::ops::Range;
    use zeta_zero_hunter::C;

    const T_BLUE: RGBColor = RGBColor(31, 119, 180);
    const T_RED: RGBColor = RGBColor(214, 39, 40);
    const T_GREEN: RGBColor = RGBColor(44, 160, 44);
    const T_PURPLE: RGBColor = RGBColor(148, 103, 189);
    const T_GRAY: RGBColor = RGBColor(128, 128, 128);
    const GOLD: RGBColor = RGBColor(255, 215, 0);

    /// x and y ranges around the points and the origin, padded, with equal units on both
    /// axes for a plot area `aspect` = width / height.
    fn equal_ranges(pts: &[(f64, f64)], aspect: f64) -> (Range<f64>, Range<f64>) {
        let (mut x0, mut x1, mut y0, mut y1) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for &(x, y) in pts {
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
        let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
        let mut w = (x1 - x0).max(1e-9) * 1.1;
        let mut h = (y1 - y0).max(1e-9) * 1.1;
        if w / h < aspect {
            w = h * aspect;
        } else {
            h = w / aspect;
        }
        (cx - w / 2.0..cx + w / 2.0, cy - h / 2.0..cy + h / 2.0)
    }

    fn xy(z: &C) -> (f64, f64) {
        (z.re, z.im)
    }

    pub fn plot(s: C, marks: &[i64], rec: &Rec, paths: &Paths, floor: f64, path: &str) -> Res<()> {
        let root = BitMapBackend::new(path, (2080, 676)).into_drawing_area();
        root.fill(&WHITE)?;
        let root = root.titled(&format!("s = {} + {:.10} i", s.re, s.im), ("sans-serif", 24))?;
        let panels = root.split_evenly((1, 3));

        // 1. eta terms head to tail
        let m = paths.eta.len().min(400);
        let mut e = vec![(0.0, 0.0)];
        e.extend(paths.eta[..m].iter().map(xy));
        let (xr, yr) = equal_ranges(&e, 1.1);
        let mut ch = ChartBuilder::on(&panels[0])
            .caption(format!("eta terms added head to tail (first {})", m), ("sans-serif", 18))
            .margin(12)
            .x_label_area_size(35)
            .y_label_area_size(55)
            .build_cartesian_2d(xr, yr)?;
        ch.configure_mesh().x_desc("Re").y_desc("Im").draw()?;
        ch.draw_series(LineSeries::new(e.iter().copied(), T_BLUE.stroke_width(1)))?;
        ch.draw_series(e.iter().skip(1).take(39).map(|&p| Circle::new(p, 2, T_BLUE.filled())))?;
        ch.draw_series([Circle::new((0.0, 0.0), 7, GOLD.filled()), Circle::new((0.0, 0.0), 7, BLACK.stroke_width(1))])?;

        // 2. raw vs corrected partial sums
        let n = paths.raw.len().min(4000);
        let raw: Vec<(f64, f64)> = paths.raw[..n].iter().map(xy).collect();
        let cor: Vec<(f64, f64)> = paths.cor[..n].iter().map(xy).collect();
        let mut both = raw.clone();
        both.extend(cor.iter().copied());
        let (xr, yr) = equal_ranges(&both, 1.1);
        let mut ch = ChartBuilder::on(&panels[1])
            .caption(format!("partial sums, N = 1 … {}", group(n as i64)), ("sans-serif", 18))
            .margin(12)
            .x_label_area_size(35)
            .y_label_area_size(55)
            .build_cartesian_2d(xr, yr)?;
        ch.configure_mesh().draw()?;
        ch.draw_series(LineSeries::new(raw.iter().copied(), T_RED.stroke_width(1)))?
            .label("raw  Σ n^-s  (diverges)")
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], T_RED.stroke_width(2)));
        ch.draw_series(LineSeries::new(cor.iter().copied(), T_GREEN.stroke_width(2)))?
            .label("Σ n^-s + tail correction")
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], T_GREEN.stroke_width(2)));
        ch.draw_series([Circle::new((0.0, 0.0), 7, GOLD.filled()), Circle::new((0.0, 0.0), 7, BLACK.stroke_width(1))])?;
        ch.configure_series_labels()
            .position(SeriesLabelPosition::UpperLeft)
            .background_style(WHITE.mix(0.85))
            .border_style(BLACK)
            .draw()?;

        // 3. how close each sum gets to 0 (log-log)
        let rows = rec.raw.len();
        let series: [(&[C], &str, RGBColor); 4] = [
            (&rec.raw, "raw sum", T_RED),
            (&rec.corrected, "corrected", T_GREEN),
            (&rec.eta, "eta sum", T_BLUE),
            (&rec.eta_avg, "eta averaged", T_PURPLE),
        ];
        let fl = floor.max(1e-16);
        let (mut lo, mut hi) = (fl, fl);
        for (vals, _, _) in &series {
            for z in vals.iter() {
                let v = z.abs() + 1e-300;
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        let xmax = (marks[rows - 1].max(2)) as f64;
        let mut ch = ChartBuilder::on(&panels[2])
            .caption("how close each sum gets to 0", ("sans-serif", 18))
            .margin(12)
            .x_label_area_size(35)
            .y_label_area_size(65)
            .build_cartesian_2d((1.0..xmax).log_scale(), (lo / 2.0..hi * 2.0).log_scale())?;
        ch.configure_mesh().x_desc("N terms").y_desc("|value|").draw()?;
        for (vals, label, col) in series {
            let pts: Vec<(f64, f64)> =
                (0..rows).map(|i| (marks[i] as f64, vals[i].abs() + 1e-300)).collect();
            ch.draw_series(LineSeries::new(pts, col.stroke_width(2)))?
                .label(label)
                .legend(move |(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], col.stroke_width(2)));
        }
        ch.draw_series(LineSeries::new(vec![(1.0, fl), (xmax, fl)], T_GRAY.stroke_width(1)))?
            .label("|zeta(s)| (floor)")
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], T_GRAY.stroke_width(1)));
        ch.configure_series_labels()
            .background_style(WHITE.mix(0.85))
            .border_style(BLACK)
            .draw()?;
        root.present()?;
        Ok(())
    }

    pub fn animate(s: C, path_eta: &[C], path: &str, frames: usize) -> Res<()> {
        let mut pts = vec![C::new(0.0, 0.0)];
        pts.extend(path_eta.iter().take(frames).copied());
        let root = BitMapBackend::gif(path, (432, 432), 40)?.into_drawing_area();
        for k in 1..pts.len() {
            root.fill(&WHITE)?;
            let tail = &pts[k.saturating_sub(30)..=k];
            let r = (1.3 * tail.iter().map(|z| z.abs()).fold(0.0, f64::max)).max(0.05);
            let mut ch = ChartBuilder::on(&root)
                .caption(format!("adding (-1)^(n+1) n^-s,  s = ½ + {:.6} i", s.im), ("sans-serif", 15))
                .margin(10)
                .x_label_area_size(25)
                .y_label_area_size(40)
                .build_cartesian_2d(-r..r, -r..r)?;
            ch.configure_mesh().draw()?;
            ch.draw_series([Circle::new((0.0, 0.0), 8, GOLD.filled()), Circle::new((0.0, 0.0), 8, BLACK.stroke_width(1))])?;
            ch.draw_series(LineSeries::new(pts[..=k].iter().map(xy), T_BLUE.stroke_width(1)))?;
            ch.draw_series([Circle::new(xy(&pts[k]), 5, T_RED.filled())])?;
            root.draw(&Text::new(
                format!("N = {:4}   |sum| = {:.4}", k, pts[k].abs()),
                (50, 40),
                ("monospace", 14).into_font(),
            ))?;
            root.present()?;
        }
        Ok(())
    }
}
