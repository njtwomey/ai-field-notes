import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

type Integrator = 'smooth' | 'jump' | 'brownian'

const FINE = 2 ** 14
const K_MAX = 14

/** The integrator on a fine grid over [0, 1]: t², a unit jump at 0.5, or one Brownian path. */
function fineGrid(kind: Integrator): Float64Array {
  const g = new Float64Array(FINE + 1)
  if (kind === 'brownian') {
    const g5 = new Generator(5)
    const sd = Math.sqrt(1 / FINE)
    for (let i = 1; i <= FINE; i++) g[i] = g[i - 1] + sd * item(g5.normal([]))
  } else {
    for (let i = 0; i <= FINE; i++) {
      const t = i / FINE
      // The jump sits strictly inside a coarse step for every resolution, so one step always straddles it.
      g[i] = kind === 'smooth' ? t * t : t < 0.5 + 1 / (3 * FINE) ? 0 : 1
    }
  }
  return g
}

/** Left and right Riemann–Stieltjes sums of ∫ g dg over 2^k equal steps, with the variation and squared increments. */
function sums(g: Float64Array, k: number) {
  const m = 2 ** k
  const stride = FINE / m
  let left = 0
  let right = 0
  let variation = 0
  for (let j = 0; j < m; j++) {
    const a = g[j * stride]
    const b = g[(j + 1) * stride]
    left += a * (b - a)
    right += b * (b - a)
    variation += Math.abs(b - a)
  }
  return { left, right, gap: right - left, variation }
}

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/**
 * Left- against right-point sums of ∫₀¹ g dg. Their gap is Σ(Δg)²: it vanishes for a smooth g, stays at 1 for a jump
 * shared by integrand and integrator, and settles at 1 = T for a Brownian path, whose variation also grows without
 * bound. Only in the first case does the Riemann–Stieltjes integral exist.
 */
export function EvaluationGap() {
  const tokens = useTokens()
  const { values, set } = useParams({ kind: 'brownian' as Integrator, k: 6 })
  const { kind, k } = values
  const g = useMemo(() => fineGrid(kind), [kind])
  const now = useMemo(() => sums(g, k), [g, k])

  const series = useMemo(() => {
    const ks = Array.from({ length: K_MAX }, (_, i) => i + 1)
    const all = ks.map((kk) => sums(g, kk))
    return [
      { name: 'left-point sum', x: ks, y: all.map((s) => s.left), colour: tokens.tab0 },
      { name: 'right-point sum', x: ks, y: all.map((s) => s.right), colour: tokens.tab1 },
      { name: 'gap Σ(Δg)²', x: ks, y: all.map((s) => s.gap), colour: tokens.tab2, dash: 'dashed' as const },
    ]
  }, [g, tokens])

  const yRange = useHeldRange(niceRange(padRange(extentOf(series.flatMap((s) => s.y)) ?? [0, 1], 0.04)))
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(series)], {
        figure: fig,
        x: { label: 'k (2ᵏ steps)', limits: [1, K_MAX] },
        y: { label: 'sum', limits: yRange },
      }),
    [series, yRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="When the evaluation point matters"
      caption="∫₀¹ g dg computed with 2ᵏ equal steps, evaluating the integrand at the left or the right end of each step. The gap between the two sums is Σ(Δg)². For the smooth g = t² it shrinks to 0 and both sums reach ½. For a unit jump at 0.5 the gap stays at 1: the integral does not exist. For a Brownian path the gap settles at the elapsed time 1 while the total variation Σ|Δg| keeps growing. Drag the vertical line or use the slider to change the resolution."
      controls={
        <>
          <Choice
            label="integrator g"
            value={kind}
            onChange={(v) => set({ kind: v })}
            options={[
              { value: 'smooth', label: 'smooth t²' },
              { value: 'jump', label: 'jump at 0.5' },
              { value: 'brownian', label: 'Brownian path' },
            ]}
            width="auto"
          />
          <NumberField
            label="k (2ᵏ steps)"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={K_MAX}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'left sum', value: formatNumber(now.left) },
        { label: 'right sum', value: formatNumber(now.right) },
        { label: 'gap Σ(Δg)²', value: formatNumber(now.gap) },
        { label: 'variation Σ|Δg|', value: formatNumber(now.variation) },
      ]}
    >
      <ResponsiveChart
        aspect={2.4}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine axis="x" value={k} onChange={(v) => set({ k: v })} min={1} max={K_MAX} step={1} label="k" />
        }
      />
    </FigureFrame>
  )
}
