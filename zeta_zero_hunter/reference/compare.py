#!/usr/bin/env python3
"""Compare a Rust run against the Python reference:  python3 compare.py refA rustA
Both arguments are --out prefixes; PREFIX.txt (from --text) and PREFIX.f64 are read."""
import sys, numpy as np
ref, new = sys.argv[1], sys.argv[2]
a, b = np.fromfile(ref + ".f64"), np.fromfile(new + ".f64")
ka = [int(l.split()[0]) for l in open(ref + ".txt")]
kb = [int(l.split()[0]) for l in open(new + ".txt")]
if len(a) != len(b) or ka != kb:
    sys.exit(f"FAIL: reference has {len(a)} zeros (#{ka[0]}..#{ka[-1]}), new run has {len(b)} "
             f"(#{kb[0] if kb else '-'}..#{kb[-1] if kb else '-'})")
tol = np.maximum(1e-9, 2e-12 * a)   # refinement stops at ~1e-12 * t; allow twice that
d = np.abs(a - b)
bad = np.flatnonzero(d > tol)
print(f"{len(a)} zeros, indices #{ka[0]}..#{ka[-1]} identical; max |diff| = {d.max():.2e}")
print("PASS" if bad.size == 0 else f"FAIL at {bad.size} zeros, first: #{ka[bad[0]]} ({a[bad[0]]} vs {b[bad[0]]})")
