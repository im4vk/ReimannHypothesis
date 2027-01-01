# The primes are a sum of waves, and every wave comes from a *zero*

Riemann found an exact formula: the count of primes is a smooth curve plus one wave for each zero of the zeta function. **The Riemann Hypothesis says every one of those zeros sits on the line Re(s) = ½.** Below, zeros are found live, up to height 30,000 (more than 35,000 of them), and each one is fed straight into Riemann’s formula to rebuild the primes up to 100,000.

Speed Zeros used

Found **0** zeros up to height 10 Formula is using **0** Count check: waiting for the first Gram point Close pairs recovered: 0

The complex plane. Shaded: the critical strip 0 \< Re(s) \< 1. Dashed: the critical line. Gold marks are zeros found so far; hollow dots at −2, −4 are the “trivial” zeros; × is the pole at s = 1.

Walking up the critical line. Z(t) is ζ(½ + it) rotated to be real, so every place the curve crosses zero is a zero of ζ exactly on the line. The scan moves between Gram points and recounts any stretch that comes up short, which is how close pairs get caught.

Primes up to

π(x), the true count of primes smooth part, no zeros Riemann’s formula with the zeros used

Drag across the chart to zoom in. Hover to compare values.

“Wobble” subtracts the smooth part, leaving only what the zeros have to explain. With zeros up to height T, the formula resolves detail about πx/T wide, so at large x single primes only appear once enough zeros have arrived.

The wave each new zero adds to the formula will appear here.

## How a function about complex numbers ends up counting primes

Each step below is an exact identity. The middle one is where the zeros enter; the last turns prime powers back into primes.

1. \\(\\displaystyle \\zeta(s)=\\sum\_{n=1}^{\\infty}\\frac1{n^s}=\\prod\_{p}\\frac{1}{1-p^{-s}}\\)

   Euler’s product. Unique factorisation means the primes are baked into ζ.
2. \\(\\displaystyle \\ln\\zeta(s)=\\sum\_{p}\\sum\_{m=1}^{\\infty}\\frac{1}{m\\,p^{ms}}\\)

   Taking logs turns the product into a sum over prime powers.
3. \\(\\displaystyle \\ln\\zeta(s)=s\\int\_{1}^{\\infty}J(x)\\,x^{-s-1}\\,dx,\\qquad J(x)=\\sum\_{p^m\\le x}\\frac1m\\)

   The same sum written as an integral against a step function J that jumps by 1/m at each prime power pᵐ.
4. \\(\\displaystyle J(x)=\\operatorname{li}(x)-\\sum\_{\\rho}\\operatorname{li}(x^{\\rho})-\\ln 2+\\int\_{x}^{\\infty}\\frac{dt}{t(t^2-1)\\ln t}\\)

   Invert the integral and factor ζ through its zeros ρ. Every non-trivial zero contributes one term li(xρ), a wave whose size grows like xRe ρ. The trivial zeros give the last integral.
5. \\(\\displaystyle \\pi(x)=\\sum\_{n=1}^{\\infty}\\frac{\\mu(n)}{n}\\,J\\!\\left(x^{1/n}\\right)\\)

   Möbius inversion peels prime powers off J and leaves π(x), the number of primes up to x. This is exactly what the chart above computes.

## Why the line Re(s) = ½ matters

A zero at β + iγ adds a wave of size about xβ/ln x. If β = ½ for every zero, the primes stray from their average by roughly √x, the smallest wobble possible.

Pull the first zero off the line to see what a counterexample would do. The functional equation forces a mirror twin at 1 − β, so the zero becomes a pair.

Real part β 0.80 [ ] Use the rogue pair in the prime formula above

Wave size against x, both on log scales, up to x = 10¹². Blue: a zero on the line. Red: the rogue zero at β. Rose: x/ln x, roughly the number of primes itself. The closer β gets to 1, the more the error swamps the count.

The actual waves from the first zero, γ ≈ 14.13, for x up to 10⁶. Same frequency, very different amplitude.

## Analytic continuation, drawn as a curve

Pick a vertical line Re(s) = σ and walk up it. Each point s on the line lands on one point ζ(s), so the walk traces a curve. On the critical line σ = ½ the curve runs straight through the origin once for every zero. Move σ and watch the whole curve shift: off the line, it misses the origin.

σ 0.500 Height up to

- [ ] Compare with the raw series Σ 1/nˢ (500 terms)

The s-plane. The blue line is Re(s) = σ and the gold dot walks up it. Drag sideways on this panel to move the line.

Where ζ sends that line. Gold rings mark ζ(σ + iγ) at the height γ of each zero: at σ = ½ they all sit on the origin, and they drift apart as soon as σ moves. The faint curve is σ = ½ for reference.

Everything is computed in your browser. Z(t) uses the Riemann–Siegel formula with two correction terms, so accuracy improves with height: about 0.002 at the first zero and under 10⁻⁵ from the hundredth on. The scan checks itself at every good Gram point gk, where exactly k + 1 zeros should lie below; a match means every zero up to there was found on the line. li(xρ) is evaluated as Ei(ρ ln x), by continued fraction for low zeros and by its asymptotic series for high ones. With finitely many zeros the reconstruction rings near each jump, as any finite Fourier sum does.

The hypothesis had already been checked numerically for more than 10¹³ zeros. On 20 November 2026 Levent Alpöge released a formal proof in the Lean proof assistant, developed with Claude, and the next day the Lean and Mathlib communities certified that it proves Mathlib’s statement of the Riemann Hypothesis. A human-readable account, peer review and any Clay prize decision are still to come.
