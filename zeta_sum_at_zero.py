#!/usr/bin/env python3
"""
zeta_sum_at_zero.py — put a zero into the zeta function and watch the sum go to 0.

    python zeta_sum_at_zero.py 14.134725141734693          # a zero height t (s = 1/2 + it)
    python zeta_sum_at_zero.py --k 1                       # the k-th zero (needs mpmath or --zeros)
    python zeta_sum_at_zero.py --k 250000 --zeros zeros.f64  # from zeta_zero_hunter.py output
    python zeta_sum_at_zero.py 14.1347 --sigma 0.6         # move off the line: the sums stop at ≠ 0
    python zeta_sum_at_zero.py --k 1 --plot                # figure with the paths and error curves
    python zeta_sum_at_zero.py --k 1 --animate --save eta.gif   # term-by-term animation

Why not just add 1 + 1/2^s + 1/3^s + ... ?  On Re(s) = 1/2 that series never converges:
its partial sums grow like sqrt(N). So the script adds the SAME terms n^(-s) in three ways:

  1. raw         S_N = sum_{n<=N} n^(-s)                                  diverges (shown for contrast)
  2. corrected   S_N - N^(-s)/2 + N^(1-s)/(s-1) + s N^(-s-1)/12           -> zeta(s)
                 (the Euler-Maclaurin tail: what the missing terms n > N add up to)
  3. eta         E_N = sum_{n<=N} (-1)^(n+1) n^(-s)                        -> (1 - 2^(1-s)) zeta(s)
     eta, averaged   E_N - (-1)^(N+1) N^(-s)/2  (mean of two neighbouring partial sums), same limit

At a zero of zeta, every convergent version heads to 0. How close it gets is limited only
by how many digits of the zero you typed and by float64 rounding (about 1e-13).
"""
import argparse
import math
import os
import sys

import numpy as np

TAU = 2 * math.pi
BF = [1 / 12, -1 / 720, 1 / 30240, -1 / 1209600, 1 / 47900160, -691 / 1307674368000,
      1 / 74724249600, -3617 / 10670622842880000, 43867 / 5109094217170944000,
      -174611 / 802857662698291200000]


def zeta_reference(s):
    """zeta(s) by Euler-Maclaurin, accurate to ~1e-12 for |Im s| up to a few thousand."""
    N = int(math.ceil(abs(s) / TAU * 2.0)) + 10
    n = np.arange(1, N, dtype=np.float64)
    total = complex(np.exp(-s * np.log(n)).sum())
    ns = N ** (-s)
    total += N * ns / (s - 1) + 0.5 * ns
    r, npow = s, 1.0 / N
    for k, bf in enumerate(BF, 1):
        total += bf * npow * r * ns
        r *= (s + 2 * k - 1) * (s + 2 * k)
        npow /= N * N
    return total


def get_zero(args):
    if args.value is not None:
        v = args.value.replace(" ", "").replace("I", "j").replace("i", "j")
        if "j" in v:
            return complex(v)
        return complex(args.sigma, float(v))
    if args.k is None:
        sys.exit("Give a zero height t, a complex s like 0.5+14.1347i, or --k K")
    if args.zeros:
        first = 1
        meta = os.path.splitext(args.zeros)[0] + ".json"
        if os.path.exists(meta):
            import json
            with open(meta) as f:
                first = json.load(f).get("first_index") or 1
        arr = np.memmap(args.zeros, dtype="<f8", mode="r")
        i = args.k - first
        if not 0 <= i < len(arr):
            sys.exit(f"{args.zeros} holds zeros #{first}..#{first + len(arr) - 1}")
        return complex(args.sigma, float(arr[i]))
    try:
        import mpmath
    except ImportError:
        sys.exit("--k needs mpmath (pip install mpmath) or a file from zeta_zero_hunter.py via --zeros")
    return complex(args.sigma, float(mpmath.zetazero(args.k).imag))


def _accurate_cumsum(x, carry, rows=1024):
    """Cumulative sum with much less rounding drift than np.cumsum over a long array:
    short running sums inside rows of 1024, and the row offsets added with compensation."""
    L = len(x)
    pad = (-L) % rows
    blocks = np.concatenate([x, np.zeros(pad, dtype=x.dtype)]).reshape(-1, rows)
    within = np.cumsum(blocks, axis=1)
    offs = np.empty(len(blocks), dtype=np.complex128)
    hi, comp = carry
    for r, tot in enumerate(within[:, -1]):
        offs[r] = hi + comp
        y = tot - comp                      # Kahan summation on the running carry
        t = hi + y
        comp = (t - hi) - y
        hi = t
    return (within + offs[:, None]).ravel()[:L], (hi, comp)


def run_sums(s, terms, keep_path=4000, block=1_000_000):
    """Stream the terms in blocks; record the four sequences at log-spaced N."""
    decades = [10 ** k for k in range(0, 13) if 10 ** k <= terms]
    marks = np.unique(np.concatenate([np.round(np.logspace(0, math.log10(terms), 60)), decades, [terms]]).astype(np.int64))
    rec = {name: [] for name in ("raw", "corrected", "eta", "eta_avg")}
    path_raw = path_cor = path_eta = None
    carry_S = carry_E = (0j, 0j)
    start, mi = 1, 0
    while start <= terms:
        stop = min(terms, start + block - 1)
        n = np.arange(start, stop + 1, dtype=np.float64)
        a = np.exp(-s * np.log(n))                              # n^(-s)
        sign = np.where(np.arange(start, stop + 1) % 2 == 1, 1.0, -1.0)
        S, carry_S = _accurate_cumsum(a, carry_S)
        E, carry_E = _accurate_cumsum(sign * a, carry_E)
        tail = n * a / (s - 1) - 0.5 * a + s * a / (12 * n)     # N^(1-s)/(s-1) - N^(-s)/2 + s N^(-s-1)/12
        C = S + tail
        A = E - 0.5 * sign * a
        if start == 1:
            m = min(keep_path, len(n))
            path_raw, path_cor, path_eta = S[:m].copy(), C[:m].copy(), E[:m].copy()
        while mi < len(marks) and marks[mi] <= stop:
            j = marks[mi] - start
            rec["raw"].append(S[j]); rec["corrected"].append(C[j])
            rec["eta"].append(E[j]); rec["eta_avg"].append(A[j])
            mi += 1
        start = stop + 1
    return marks, {k: np.array(v) for k, v in rec.items()}, (path_raw, path_cor, path_eta)


def fmt(z):
    return f"{z.real:+.3e}{z.imag:+.3e}i"


def main():
    ap = argparse.ArgumentParser(description="Watch zeta's sums converge to 0 at a zero.")
    ap.add_argument("value", nargs="?", help="zero height t, or a complex s such as 0.5+14.1347i")
    ap.add_argument("--k", type=int, help="use the k-th zero")
    ap.add_argument("--zeros", help="zeros file (.f64) written by zeta_zero_hunter.py")
    ap.add_argument("--sigma", type=float, default=0.5, help="real part of s (default 0.5)")
    ap.add_argument("--terms", type=float, default=1e6, help="number of terms to add (default 1e6)")
    ap.add_argument("--plot", action="store_true", help="draw paths and convergence curves")
    ap.add_argument("--animate", action="store_true", help="animate the eta terms head to tail")
    ap.add_argument("--save", help="save the figure or animation (.png, .gif, .mp4) instead of showing it")
    args = ap.parse_args()

    s = get_zero(args)
    terms = int(args.terms)
    ref = zeta_reference(s)
    factor = 1 - 2 ** (1 - s)
    print(f"s = {s.real:.6f} + {s.imag:.12f} i")
    print(f"zeta(s), reference value:        {fmt(ref)}    |zeta(s)| = {abs(ref):.3e}")
    print(f"eta(s) = (1 - 2^(1-s)) zeta(s): {fmt(factor * ref)}    |eta(s)|  = {abs(factor * ref):.3e}\n")
    if abs(s.imag) / TAU > terms:
        print("Note: the corrected sum only converges once N > |t|/(2 pi); add more --terms.\n")

    marks, rec, paths = run_sums(s, terms)
    print(f"{'N':>12}  {'|raw sum|':>11}  {'|corrected|':>12}  {'|eta sum|':>11}  {'|eta avg|':>11}")
    show = [i for i, N in enumerate(marks) if N in (1, 10, 100, 1000, 10**4, 10**5, 10**6, 10**7, 10**8) or i == len(marks) - 1]
    for i in show:
        print(f"{marks[i]:>12,}  {abs(rec['raw'][i]):11.3e}  {abs(rec['corrected'][i]):12.3e}  "
              f"{abs(rec['eta'][i]):11.3e}  {abs(rec['eta_avg'][i]):11.3e}")
    floor = abs(ref)
    print(f"\nThe raw sum grows like N^(1-sigma)/|1-s|: the series itself does not converge for Re(s) <= 1.")
    print("The plain eta sum converges slowly (error about N^(-sigma)/2); averaging two neighbours fixes that.")
    print(f"The corrected and eta sums shrink toward |zeta(s)| = {floor:.1e}" +
          (" (a zero: the floor is set by the digits of t you entered)." if floor < 1e-5
           else " (not a zero: the sums settle on this nonzero value)."))

    if args.plot or args.animate:
        import matplotlib
        if args.save:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if args.animate:
            animate(plt, s, paths[2], args.save)
        else:
            plot(plt, s, marks, rec, paths, floor, args.save)


def plot(plt, s, marks, rec, paths, floor, save):
    path_raw, path_cor, path_eta = paths
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
    m = min(len(path_eta), 400)
    e = np.concatenate([[0], path_eta[:m]])
    ax[0].plot(e.real, e.imag, "-", lw=0.9, color="tab:blue")
    ax[0].plot(e.real[1:40], e.imag[1:40], "o", ms=2.5, color="tab:blue")
    ax[0].plot(0, 0, "*", ms=14, color="gold", mec="k")
    ax[0].set_title(f"eta terms added head to tail (first {m})")
    ax[0].set_aspect("equal"); ax[0].set_xlabel("Re"); ax[0].set_ylabel("Im")
    n = min(len(path_raw), 4000)
    ax[1].plot(path_raw[:n].real, path_raw[:n].imag, lw=0.6, color="tab:red", label="raw  Σ n^-s  (diverges)")
    ax[1].plot(path_cor[:n].real, path_cor[:n].imag, lw=1.2, color="tab:green", label="Σ n^-s + tail correction")
    ax[1].plot(0, 0, "*", ms=14, color="gold", mec="k")
    ax[1].set_title(f"partial sums, N = 1 … {n:,}"); ax[1].set_aspect("equal"); ax[1].legend(loc="upper left", fontsize=8)
    for key, lab, col in (("raw", "raw sum", "tab:red"), ("corrected", "corrected", "tab:green"),
                          ("eta", "eta sum", "tab:blue"), ("eta_avg", "eta averaged", "tab:purple")):
        ax[2].loglog(marks, np.abs(rec[key]) + 1e-300, lw=1.6, label=lab, color=col)
    ax[2].axhline(max(floor, 1e-16), color="gray", ls="--", lw=1, label="|zeta(s)| (floor)")
    ax[2].set_xlabel("N terms"); ax[2].set_ylabel("|value|"); ax[2].legend(fontsize=8)
    ax[2].set_title("how close each sum gets to 0")
    fig.suptitle(f"s = {s.real:g} + {s.imag:.10f} i")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=130); print(f"saved {save}")
    else:
        plt.show()


def animate(plt, s, path_eta, save, frames=250):
    from matplotlib.animation import FuncAnimation
    pts = np.concatenate([[0], path_eta[:frames]])
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(0, 0, "*", ms=16, color="gold", mec="k", zorder=5)
    line, = ax.plot([], [], "-", lw=1, color="tab:blue")
    head, = ax.plot([], [], "o", ms=5, color="tab:red")
    txt = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", family="monospace")
    ax.set_aspect("equal"); ax.set_title(f"adding (-1)^(n+1) n^-s,  s = ½ + {s.imag:.6f} i")

    def update(k):
        k = max(1, k)
        line.set_data(pts.real[:k + 1], pts.imag[:k + 1])
        head.set_data([pts.real[k]], [pts.imag[k]])
        tailpts = pts[max(0, k - 30):k + 1]
        r = max(0.05, 1.3 * np.abs(tailpts).max())
        ax.set_xlim(-r, r); ax.set_ylim(-r, r)
        txt.set_text(f"N = {k:4d}   |sum| = {abs(pts[k]):.4f}")
        return line, head, txt

    anim = FuncAnimation(fig, update, frames=range(1, len(pts)), interval=40, blit=False)
    if save:
        anim.save(save, fps=25, dpi=72); print(f"saved {save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
