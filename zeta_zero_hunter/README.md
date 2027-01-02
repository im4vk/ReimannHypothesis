# Riemann zeta zeros in Rust

Rust ports of two Python programs, in one Cargo project:

| Program | Ported from | What it does |
|---|---|---|
| `zeta_zero_hunter` | `zeta_zero_hunter.py` | Computes long lists of zeta zeros on the critical line; resumable and self-checking |
| `zeta_sum_at_zero` | `zeta_sum_at_zero.py` | Adds the terms n^(-s) in four ways and shows the convergent sums heading to 0 at a zero |

Both programs share the numerical core in `src/lib.rs`: complex arithmetic, theta and
Gram points, Z(t) by Euler-Maclaurin and Riemann-Siegel, and the Gram-block zero search.

## Build

```
cargo build --release
```

The binaries are in `target/release/`. This needs Rust 1.62 or newer.

Plotting (`--plot` / `--animate`) uses the `plotters` crate, which draws text with the
system's fonts. On Debian or Ubuntu, building it may need `sudo apt install pkg-config libfontconfig1-dev`.
To build without plotting:

```
cargo build --release --no-default-features
```

## zeta_zero_hunter

```
zeta_zero_hunter 1000000                          # first million zeros
zeta_zero_hunter 100000 --start-index 10000000 --text
zeta_zero_hunter 50000000 --workers 8             # Ctrl-C, then rerun the same command to resume
```

This uses the same options and output files (`PREFIX.f64`, `PREFIX.txt`, `PREFIX.json`)
as the Python version, with worker threads instead of processes.

## zeta_sum_at_zero

```
zeta_sum_at_zero 14.134725141734693              # a zero height t (s = 1/2 + it)
zeta_sum_at_zero --k 1                           # the k-th zero
zeta_sum_at_zero --k 250000 --zeros zeros.f64    # a zero from zeta_zero_hunter's output
zeta_sum_at_zero 14.1347 --sigma 0.6             # off the critical line: the sums stop at a nonzero value
zeta_sum_at_zero 0.5+21.022039638771i            # s as a complex number
zeta_sum_at_zero --k 1 --plot                    # writes zeta_sum.png
zeta_sum_at_zero --k 1 --animate --save eta.gif  # term-by-term animation
```

Differences from the Python version:

- `--k` without `--zeros` doesn't need mpmath. The zero is found with the same algorithm
  as `zeta_zero_hunter`, and agrees with mpmath to about 1e-14 for small k and about 1e-10
  near k = 100,000. Because |zeta(s)| near a zero is proportional to the error in t, the
  sums can bottom out slightly higher than with mpmath at large k.
- There's no interactive window. Without `--save`, `--plot` writes `zeta_sum.png` and
  `--animate` writes `eta_animation.gif`.
- Animations are GIF only; `.mp4` isn't supported.
- The figure has the same three panels and colors as the Python version, drawn with
  plotters instead of matplotlib, so the layout differs slightly. The gold star marking
  the origin is a gold dot.

## Checking against the Python originals

`reference/` holds outputs from the original Python programs.

**zeta_zero_hunter.** Compare with `compare.py` (needs NumPy), not `diff`. Correct runs can
differ in the 8th to 10th decimal place, because refinement stops once a zero is known to
about 1e-12 × t.

```
./target/release/zeta_zero_hunter 200 --text --chunk 500 --out rustA
./target/release/zeta_zero_hunter 50 --start-index 100000 --text --chunk 500 --out rustB
python3 reference/compare.py reference/refA rustA
python3 reference/compare.py reference/refB rustB
```

**zeta_sum_at_zero.** Each file in `reference/sum_at_zero/` starts with the command that
produced it. Run the same arguments with the Rust binary and compare the printed tables:

```
./target/release/zeta_sum_at_zero 14.134725141734693
./target/release/zeta_sum_at_zero --k 1
./target/release/zeta_sum_at_zero 14.1347 --sigma 0.6
./target/release/zeta_sum_at_zero --k 100 --zeros reference/refA.f64
./target/release/zeta_sum_at_zero 0.5+21.022039638771i
./target/release/zeta_sum_at_zero --k 100000 --terms 1e7
```

What to expect:

- Values well above about 1e-11 should match to all three printed digits.
- Values at the float64 noise floor can differ, such as the corrected sum at large N
  (around 1e-13) or |zeta(s)| at a zero (around 1e-15). Both runs are correct there; the
  digits are rounding noise.
- For the `--k` runs, the zero itself differs from mpmath's in the last digits, so the
  floor values differ more.

`ref_plot.png` and `ref_eta.gif` are the Python figures for `--k 1`, for a visual comparison.
