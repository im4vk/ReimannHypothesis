#!/usr/bin/env python3
"""
zeta_zero_hunter.py — compute a long list of non-trivial zeros of the Riemann
zeta function on the critical line, fast, resumable, and self-checking.

    python zeta_zero_hunter.py 1000000                  # first million zeros
    python zeta_zero_hunter.py 100000 --start-index 10000000 --text
    python zeta_zero_hunter.py 50000000 --workers 8     # run for days; Ctrl-C and rerun to resume

Outputs (prefix set by --out, default "zeros"):
    zeros.f64    the imaginary parts t_k, as raw little-endian float64 (8 bytes per zero)
                 read with:  numpy.fromfile("zeros.f64")
    zeros.txt    "k  t_k" lines, if --text is given
    zeros.json   progress / checkpoint / verification log. Rerunning the same command resumes.

Method (all vectorised with NumPy, one chunk of Gram points per worker process):
  1. Gram points g_n solve theta(g_n) = n*pi. Z(t) = e^{i theta(t)} zeta(1/2+it) is real,
     and at a "good" Gram point (-1)^n Z(g_n) > 0.
  2. Between two consecutive good Gram points g_a < g_b there are (almost always) exactly
     b - a zeros (Rosser's rule). A single interval needs no search at all: the sign change
     is guaranteed. Longer blocks are sampled at 4, then 32, then 256 points per interval
     until the expected number of sign changes appears. That is how close pairs are caught.
  3. Every bracket is refined with the Illinois method (about 6-10 Z evaluations),
     all brackets at once.
  4. Each chunk checks itself: zeros found must equal b - a. Any shortfall is logged.

  Z(t) is evaluated by Euler-Maclaurin below t = 5000 (error ~1e-10) and by the
  Riemann-Siegel formula with two correction terms above that (error well under 1e-6,
  shrinking with height). Cost per Z(t) is about sqrt(t / 2pi) cosines.

Limits: float64 arithmetic keeps the phase theta(t) - t ln n accurate enough up to
t ~ 1e11 (about 3e11 zeros), far beyond what is reachable in days. Zero indices assume
Gram/Rosser counting, which every chunk verifies.
"""
import argparse
import json
import math
import os
import signal
import sys
import time
from collections import deque
from multiprocessing import Pool

import numpy as np

TAU = 2.0 * math.pi
T_EM = 5000.0            # below this height use Euler-Maclaurin, above it Riemann-Siegel
_LOG = np.zeros(1)
_ISQ = np.zeros(1)


def _tables(nmax):
    """log(n) and 1/sqrt(n) for n = 0..nmax (index 0 unused)."""
    global _LOG, _ISQ
    if nmax < len(_LOG):
        return
    size = max(nmax + 1, 2 * len(_LOG))
    n = np.arange(size, dtype=np.float64)
    n[0] = 1.0
    _LOG = np.log(n)
    _ISQ = 1.0 / np.sqrt(n)


# ------------------------------------------------------------------ theta, Gram points
def theta(t):
    return t / 2 * np.log(t / TAU) - t / 2 - math.pi / 8 + 1 / (48 * t) + 7 / (5760 * t ** 3)


def gram_points(n):
    """g_n with theta(g_n) = n*pi, for an integer array n >= -1."""
    n = np.asarray(n, dtype=np.float64)
    x = (8 * n + 1) / (8 * math.e)
    w = np.log1p(x)                              # Lambert W(x) by Newton
    for _ in range(50):
        ew = np.exp(w)
        w = w - (w * ew - x) / (ew * (w + 1))
    g = TAU * np.exp(1 + w)
    for _ in range(12):                          # polish on the full theta
        g = g - (theta(g) - n * math.pi) / (0.5 * np.log(g / TAU))
    return g


# ------------------------------------------------------------------ Z(t)
def _c0(p):
    c = np.cos(TAU * p)
    bad = np.abs(c) < 1e-9                       # removable singularity at p = 1/4, 3/4
    if bad.any():
        p = np.where(bad, p + 1e-7, p)
        c = np.cos(TAU * p)
    return np.cos(TAU * (p * p - p - 1 / 16)) / c


def _c1(p):
    h = 1e-3
    d3 = (_c0(p + 2 * h) - 2 * _c0(p + h) + 2 * _c0(p - h) - _c0(p - 2 * h)) / (2 * h ** 3)
    return -d3 / (96 * math.pi ** 2)


def z_riemann_siegel(t):
    a = np.sqrt(t / TAU)
    N = np.floor(a).astype(np.int64)
    p = a - N
    th = theta(t)
    nmin, nmax = int(N.min()), int(N.max())
    _tables(nmax)
    acc = np.zeros_like(t)
    for n in range(1, nmax + 1):
        term = np.cos(th - t * _LOG[n]) * _ISQ[n]
        if n > nmin:
            term = np.where(N >= n, term, 0.0)
        acc += term
    sign = np.where((N - 1) % 2 == 1, -1.0, 1.0)
    return 2 * acc + sign * a ** -0.5 * (_c0(p) + _c1(p) / a)


_BF = [1 / 12, -1 / 720, 1 / 30240, -1 / 1209600, 1 / 47900160, -691 / 1307674368000,
       1 / 74724249600, -3617 / 10670622842880000, 43867 / 5109094217170944000,
       -174611 / 802857662698291200000]


def z_euler_maclaurin(t):
    s = 0.5 + 1j * t
    N = int(math.ceil(float(np.abs(s).max()) / TAU * 2.0)) + 10
    _tables(N)
    acc = np.zeros(t.shape, dtype=np.complex128)
    for n in range(1, N):
        acc += np.exp(-s * _LOG[n])
    ns = np.exp(-s * math.log(N))
    acc += N * ns / (s - 1) + 0.5 * ns
    r, npow = s.copy(), 1.0 / N
    for k, bf in enumerate(_BF, 1):
        acc += bf * npow * r * ns
        r = r * (s + 2 * k - 1) * (s + 2 * k)
        npow /= N * N
    return (np.exp(1j * theta(t)) * acc).real


def Z(t):
    t = np.asarray(t, dtype=np.float64)
    out = np.empty_like(t)
    low = t < T_EM
    if low.any():
        out[low] = z_euler_maclaurin(t[low])
    if (~low).any():
        out[~low] = z_riemann_siegel(t[~low])
    return out


# ------------------------------------------------------------------ one chunk
def _gram_sign(n):
    return np.where(np.asarray(n) % 2 == 0, 1.0, -1.0)


def first_good_gram(n):
    """Smallest Gram index >= n whose Gram point is good."""
    while True:
        ns = np.arange(n, n + 64)
        good = _gram_sign(ns) * Z(gram_points(ns)) > 0
        if good.any():
            return int(ns[int(np.argmax(good))])
        n += 64


def refine(a, b, fa, fb):
    """Illinois (modified regula falsi) on many brackets at once."""
    a, b, fa, fb = a.copy(), b.copy(), fa.copy(), fb.copy()
    active = np.ones(a.size, dtype=bool)
    for _ in range(60):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        A, B, FA, FB = a[idx], b[idx], fa[idx], fb[idx]
        c = (A * FB - B * FA) / (FB - FA)
        c = np.where((c <= np.minimum(A, B)) | (c >= np.maximum(A, B)), 0.5 * (A + B), c)
        fc = Z(c)
        flip = fc * FB < 0
        a[idx] = np.where(flip, B, A)
        fa[idx] = np.where(flip, FB, FA * 0.5)
        b[idx], fb[idx] = c, fc
        done = (np.abs(b[idx] - a[idx]) < 1e-12 * np.maximum(1.0, c)) | (fc == 0)
        active[idx[done]] = False
    return b


def process_chunk(job):
    """job = (chunk number, first Gram index of the run, chunk size in Gram intervals)."""
    c, n_start, size = job
    b0 = first_good_gram(n_start + c * size) if c > 0 else first_good_gram(n_start)
    b1 = first_good_gram(n_start + (c + 1) * size)
    ns = np.arange(b0, b1 + 1)
    g = gram_points(ns)
    zg = Z(g)
    good = np.flatnonzero(_gram_sign(ns) * zg > 0)

    lo, hi, flo, fhi = [], [], [], []
    # blocks of length 1: the sign change between two good Gram points is guaranteed
    gi = good[:-1][np.diff(good) == 1]
    lo.append(g[gi]); hi.append(g[gi + 1]); flo.append(zg[gi]); fhi.append(zg[gi + 1])

    # longer blocks: sample, and resample more finely until the count is right
    pending = [(int(i), int(j)) for i, j in zip(good[:-1], good[1:]) if j - i > 1]
    failures = []
    for m in (4, 32, 256):
        if not pending:
            break
        pts, owners = [], []
        for bi, (i, j) in enumerate(pending):
            frac = np.arange(m) / m
            t = (g[i:j][:, None] + np.diff(g[i:j + 1])[:, None] * frac[None, :]).ravel()
            pts.append(np.append(t, g[j]))
            owners.append(bi)
        allt = np.concatenate(pts)
        allz = Z(allt)
        still, pos = [], 0
        for (i, j), t in zip(pending, pts):
            z = allz[pos:pos + t.size]
            pos += t.size
            sc = np.flatnonzero(z[:-1] * z[1:] < 0)
            if sc.size >= j - i:
                lo.append(t[sc]); hi.append(t[sc + 1]); flo.append(z[sc]); fhi.append(z[sc + 1])
            else:
                still.append((i, j))
        pending = still
    for i, j in pending:                       # Rosser's rule failed or zeros too close
        failures.append({"t_from": float(g[i]), "t_to": float(g[j]), "expected": int(j - i)})

    lo, hi = np.concatenate(lo), np.concatenate(hi)
    flo, fhi = np.concatenate(flo), np.concatenate(fhi)
    zeros = np.sort(refine(lo, hi, flo, fhi))
    return {"chunk": c, "b0": b0, "b1": b1, "zeros": zeros,
            "expected": int(b1 - b0), "failures": failures}


# ------------------------------------------------------------------ driver
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("count", type=int, help="number of zeros to compute")
    ap.add_argument("--start-index", type=int, default=1, help="index of the first zero (default 1)")
    ap.add_argument("--out", default="zeros", help="output prefix (default: zeros)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--chunk", type=int, default=20000, help="Gram intervals per task")
    ap.add_argument("--text", action="store_true", help="also write 'k t' lines to PREFIX.txt")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint")
    args = ap.parse_args()

    binf, txtf, ckf = args.out + ".f64", args.out + ".txt", args.out + ".json"
    n_start = max(-1, args.start_index - 2 - 200)
    params = {"count": args.count, "start_index": args.start_index, "chunk": args.chunk, "text": args.text}
    state = {"params": params, "next_chunk": 0, "written": 0, "bin_bytes": 0, "text_bytes": 0,
             "first_index": None, "last_t": None, "failures": [], "count_checks_failed": 0,
             "seconds": 0.0}
    if os.path.exists(ckf) and not args.fresh:
        with open(ckf) as f:
            old = json.load(f)
        if old["params"] != params:
            sys.exit(f"{ckf} belongs to a different run; use the same arguments, another --out, or --fresh")
        state = old
        print(f"Resuming: {state['written']:,} zeros already written, up to t = {state['last_t']}")
    resuming = state["written"] > 0
    for path in [binf] + ([txtf] if args.text else []):
        if resuming and not os.path.exists(path):
            sys.exit(f"Checkpoint {ckf} exists but {path} is missing; rerun with --fresh")
    fb = open(binf, "r+b" if resuming else "wb")
    fb.truncate(state["bin_bytes"]); fb.seek(state["bin_bytes"])      # drop any half-written tail
    ft = None
    if args.text:
        ft = open(txtf, "r+b" if resuming else "wb")
        ft.truncate(state["text_bytes"]); ft.seek(state["text_bytes"])

    def save():
        state["bin_bytes"], state["text_bytes"] = fb.tell(), (ft.tell() if ft else 0)
        fb.flush(); os.fsync(fb.fileno())
        if ft:
            ft.flush(); os.fsync(ft.fileno())
        tmp = ckf + ".tmp"
        with open(tmp, "w") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, ckf)

    t_begin, sec0 = time.time(), state["seconds"]
    written0 = state["written"]
    signal.signal(signal.SIGINT, signal.default_int_handler)
    pool = Pool(args.workers, initializer=signal.signal, initargs=(signal.SIGINT, signal.SIG_IGN))
    queue, c = deque(), state["next_chunk"]
    try:
        while state["written"] < args.count:
            while len(queue) < 2 * args.workers:
                queue.append(pool.apply_async(process_chunk, ((c, n_start, args.chunk),)))
                c += 1
            r = queue.popleft().get()
            zs = r["zeros"]
            k0 = r["b0"] + 2                                   # index of the chunk's first zero
            if len(zs) != r["expected"]:
                state["count_checks_failed"] += 1
            state["failures"].extend(r["failures"])
            ks = k0 + np.arange(len(zs))
            keep = ks >= args.start_index
            zs, ks = zs[keep], ks[keep]
            room = args.count - state["written"]
            zs, ks = zs[:room], ks[:room]
            if len(zs):
                if state["first_index"] is None:
                    state["first_index"] = int(ks[0])
                zs.astype("<f8").tofile(fb)
                if ft:
                    ft.write("".join(f"{k} {t:.9f}\n" for k, t in zip(ks, zs)).encode())
                state["written"] += len(zs)
                state["last_t"] = float(zs[-1])
            state["next_chunk"] = r["chunk"] + 1
            state["seconds"] = sec0 + time.time() - t_begin
            save()
            rate = (state["written"] - written0) / max(1e-9, time.time() - t_begin)
            left = (args.count - state["written"]) / max(rate, 1e-9)
            ok = "ok" if len(r["zeros"]) == r["expected"] else f"MISMATCH ({len(r['zeros'])} of {r['expected']})"
            print(f"{state['written']:>14,} / {args.count:,} zeros   t = {state['last_t']:.3f}   "
                  f"{rate:,.0f} zeros/s   ETA {left / 3600:,.2f} h   count check {ok}", flush=True)
    except KeyboardInterrupt:
        print("\nInterrupted. Progress is saved; rerun the same command to resume.")
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)      # a second Ctrl-C must not lose the save
        save()
        fb.close()
        if ft:
            ft.close()
        pool.terminate()
        pool.join()
    if state["written"] >= args.count:
        print(f"Done: zeros #{state['first_index']:,} to #{state['first_index'] + state['written'] - 1:,} "
              f"in {binf}" + (f" and {txtf}" if args.text else ""))
        print(f"Chunks whose count check failed: {state['count_checks_failed']}, "
              f"unresolved blocks: {len(state['failures'])} (details in {ckf})")


if __name__ == "__main__":
    main()
