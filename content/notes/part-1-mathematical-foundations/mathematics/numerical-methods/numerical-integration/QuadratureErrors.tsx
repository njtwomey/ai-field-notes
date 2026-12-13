import { useCallback, useMemo } from 'react'
import { simpson as simpsonRule, trapezoid as trapezoidRule } from 'omai-engine/numerics/quadrature'
import { item } from 'omai-engine/tensor'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type FnId = 'exp' | 'sqrt' | 'periodic' | 'runge'

type Integrand = { label: string; f: (x: number) => number; a: number; b: number; exact: number }

const INTEGRANDS: Record<FnId, Integrand> = {
  exp: { label: '$e^x$ on $[0, 1]$', f: Math.exp, a: 0, b: 1, exact: Math.E - 1 },
  sqrt: { label: '$\\sqrt{x}$ on $[0, 1]$', f: Math.sqrt, a: 0, b: 1, exact: 2 / 3 },
  periodic: {
    label: '$e^{\\cos 2\\pi x}$ on $[0, 1]$',
    f: (x) => Math.exp(Math.cos(2 * Math.PI * x)),
    a: 0,
    b: 1,
    // I₀(1), the modified Bessel function of the first kind at 1.
    exact: 1.2660658777520082,
  },
  runge: {
    label: '$1/(1 + 25x^2)$ on $[-1, 1]$',
    f: (x) => 1 / (1 + 25 * x * x),
    a: -1,
    b: 1,
    exact: 0.4 * Math.atan(5),
  },
}

/** Panels m = 2^k for k = 1..10; every rule below uses m + 1 function evaluations. */
const KS = Array.from({ length: 10 }, (_, i) => i + 1)
const FLOOR = 1e-17

/**
 * Gauss–Legendre nodes and weights on [−1, 1], by Newton's method on the Legendre polynomial P_n. Kept here because the
 * engine's `gaussLegendre` (Golub–Welsch on a dense Jacobi matrix) takes over a minute at n = 1025; this costs O(n²).
 */
function gaussLegendre(n: number): { x: number[]; w: number[] } {
  const x: number[] = []
  const w: number[] = []
  for (let i = 1; i <= n; i++) {
    let z = Math.cos((Math.PI * (i - 0.25)) / (n + 0.5))
    let dp = 1
    for (let it = 0; it < 100; it++) {
      // Three-term recurrence for P_n(z), then P_n'(z) from P_n and P_{n−1}.
      let p0 = 1
      let p1 = z
      for (let k = 2; k <= n; k++) [p0, p1] = [p1, ((2 * k - 1) * z * p1 - (k - 1) * p0) / k]
      dp = (n * (z * p1 - p0)) / (z * z - 1)
      const step = p1 / dp
      z -= step
      if (Math.abs(step) < 1e-16) break
    }
    x.push(z)
    w.push(2 / ((1 - z * z) * dp * dp))
  }
  return { x, w }
}

/** The m + 1 equally spaced samples of f on [a, b], and their spacing. */
function samples(g: Integrand, m: number): { y: number[]; dx: number } {
  const dx = (g.b - g.a) / m
  return { y: Array.from({ length: m + 1 }, (_, j) => g.f(g.a + j * dx)), dx }
}

function trapezoid(g: Integrand, m: number): number {
  const { y, dx } = samples(g, m)
  return item(trapezoidRule(y, { dx }))
}

/** Composite Simpson on m panels; m is even here, so the engine applies the classical rule to every pair. */
function simpson(g: Integrand, m: number): number {
  const { y, dx } = samples(g, m)
  return item(simpsonRule(y, { dx }))
}

function gauss(g: Integrand, rule: { x: number[]; w: number[] }): number {
  const half = (g.b - g.a) / 2
  const mid = (g.a + g.b) / 2
  return half * rule.x.reduce((s, z, i) => s + rule.w[i] * g.f(half * z + mid), 0)
}

/** Error against the number of function evaluations for the trapezoid rule, Simpson's rule and Gauss–Legendre. */
export function QuadratureErrors() {
  const tk = useTokens()
  const { values: state, set } = useParams({ id: 'exp' as FnId })
  const rules = useMemo(() => KS.map((k) => gaussLegendre(2 ** k + 1)), [])
  const g = INTEGRANDS[state.id]

  const { curves, errs } = useMemo(() => {
    const err = (v: number) => Math.max(FLOOR, Math.abs(v - g.exact))
    const t = KS.map((k) => err(trapezoid(g, 2 ** k)))
    const s = KS.map((k) => err(simpson(g, 2 ** k)))
    const q = KS.map((_, i) => err(gauss(g, rules[i])))
    const out: Curve[] = [
      { name: 'trapezoid', x: KS, y: t, colour: tk.tab0 },
      { name: 'Simpson', x: KS, y: s, colour: tk.tab1 },
      { name: 'Gauss–Legendre', x: KS, y: q, colour: tk.tab2 },
    ]
    return { curves: out, errs: { t: t[2], s: s[2], q: q[2] } }
  }, [g, rules, tk])

  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: '$k$ ($2^k + 1$ evaluations)', limits: [1, 10] },
        y: { label: 'absolute error', scale: 'log', limits: [FLOOR, 1] },
      }),
    [curves],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Quadrature error against the number of evaluations"
      controls={
        <Select
          label="integrand"
          value={state.id}
          options={(Object.keys(INTEGRANDS) as FnId[]).map((k) => ({ value: k, label: INTEGRANDS[k].label }))}
          onChange={(id) => set({ id })}
        />
      }
      caption="Each rule uses $2^k + 1$ evaluations of $f$. On a log scale, the trapezoid error falls by 4 per doubling (slope $h^2$) and Simpson's by 16 ($h^4$) for smooth integrands; Gauss–Legendre falls faster than any power. $\sqrt{x}$ has an infinite derivative at 0, which slows every rule. For a smooth periodic integrand over a full period the plain trapezoid rule is the best of the three."
      readouts={[
        { label: 'exact', value: g.exact.toPrecision(12) },
        { label: 'errors with 9 evaluations: trapezoid', value: formatNumber(errs.t) },
        { label: 'Simpson', value: formatNumber(errs.s) },
        { label: 'Gauss', value: formatNumber(errs.q) },
      ]}
    >
      <ResponsiveChart aspect={2.2} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
