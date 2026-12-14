import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { brentq } from 'omai-engine/numerics/roots'
import { linspace, toFlat } from 'omai-engine/tensor'

type Fn = { label: string; f: (x: number) => number; df: (x: number) => number; range: [number, number] }

const FUNCTIONS: Record<'cubic' | 'sin' | 'bump', Fn> = {
  cubic: { label: '$x^3 - 3x$', f: (x) => x ** 3 - 3 * x, df: (x) => 3 * x * x - 3, range: [-4, 4] },
  sin: {
    label: '$\\sin 2x + x/2$',
    f: (x) => Math.sin(2 * x) + x / 2,
    df: (x) => 2 * Math.cos(2 * x) + 0.5,
    range: [-2.5, 2.5],
  },
  bump: { label: '$e^{-x^2}$', f: (x) => Math.exp(-x * x), df: (x) => -2 * x * Math.exp(-x * x), range: [-0.4, 1.4] },
}
const DOMAIN: [number, number] = [-2.2, 2.2]
const GRID = toFlat(linspace(DOMAIN[0], DOMAIN[1], 2001))
/** Half-width of the tangent segments drawn at each mean-value point. */
const HALF = 0.6

/** A secant over [a, b] and every point c in between where the tangent is parallel to it. */
export function MeanValue() {
  const tokens = useTokens()
  const { values, set } = useParams({ name: 'cubic' as keyof typeof FUNCTIONS })
  const [a, setA] = useState(-1.8)
  const [b, setB] = useState(1.5)
  const fn = FUNCTIONS[values.name]
  const [lo, hi] = a < b ? [a, b] : [b, a]

  const r = useMemo(() => {
    const slope = (fn.f(hi) - fn.f(lo)) / (hi - lo || 1e-9)
    // The points c in (lo, hi) with f'(c) = slope: sign changes of f' − slope on a fine grid, refined by Brent's method.
    const cs: number[] = []
    for (let i = 1; i < GRID.length; i++) {
      const [x0, x1] = [GRID[i - 1], GRID[i]]
      if (x0 <= lo || x1 >= hi) continue
      const [g0, g1] = [fn.df(x0) - slope, fn.df(x1) - slope]
      if (g0 === 0) cs.push(x0)
      else if (g0 * g1 < 0) cs.push(brentq((x) => fn.df(x) - slope, x0, x1).root)
    }
    const xs = toFlat(linspace(DOMAIN[0], DOMAIN[1], 300))
    // The tangents at the points c, as one curve broken between segments.
    const tx: number[] = []
    const ty: number[] = []
    for (const c of cs) {
      tx.push(c - HALF, c + HALF, NaN)
      ty.push(fn.f(c) - HALF * slope, fn.f(c) + HALF * slope, NaN)
    }
    return { xs, fy: xs.map(fn.f), slope, cs, tx, ty }
  }, [fn, lo, hi])

  const clamp = (x: number) => Math.round(Math.min(Math.max(x, DOMAIN[0]), DOMAIN[1]) * 100) / 100

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: `$f(x)$ = ${fn.label}`, x: r.xs, y: r.fy, colour: tokens.tab0 },
            { name: 'secant over $[a, b]$', x: [lo, hi], y: [fn.f(lo), fn.f(hi)], colour: tokens.tab1 },
            ...(r.tx.length > 0 ? [{ x: r.tx, y: r.ty, colour: tokens.fg, width: 1.5 }] : []),
          ]),
          ...(r.cs.length > 0
            ? [points([{ name: 'mean-value points $c$', x: r.cs, y: r.cs.map(fn.f), colour: tokens.fg }])]
            : []),
        ],
        { figure: fig, x: { label: '$x$', limits: DOMAIN }, y: { label: '$y$', limits: fn.range } },
      ),
    [fn, r, lo, hi, tokens],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A tangent parallel to every secant"
      caption="Drag the lines labelled $a$ and $b$. The secant joins the curve's values at the two ends; its slope is the average rate of change over $[a, b]$. The marked points $c$ are where the curve's own slope equals that average. The mean value theorem guarantees at least one such point for every interval."
      controls={
        <Select
          label="function"
          value={values.name}
          onChange={(v) => set({ name: v })}
          options={Object.entries(FUNCTIONS).map(([value, f]) => ({
            value: value as keyof typeof FUNCTIONS,
            label: f.label,
          }))}
        />
      }
      readouts={[
        { label: 'average slope over $[a, b]$', value: formatNumber(r.slope) },
        { label: 'points $c$', value: r.cs.map((c) => formatNumber(c)).join(', ') || '—' },
      ]}
    >
      <ResponsiveChart
        aspect={2.1}
        narrowAspect={1.4}
        build={build}
        overlay={
          <>
            <DraggableLine
              colour={tokens.tab2}
              axis="x"
              value={a}
              onChange={(x) => setA(clamp(x))}
              min={DOMAIN[0]}
              max={DOMAIN[1]}
              label="$a$"
            />
            <DraggableLine
              colour={tokens.tab2}
              axis="x"
              value={b}
              onChange={(x) => setB(clamp(x))}
              min={DOMAIN[0]}
              max={DOMAIN[1]}
              label="$b$"
            />
          </>
        }
      />
    </FigureFrame>
  )
}
