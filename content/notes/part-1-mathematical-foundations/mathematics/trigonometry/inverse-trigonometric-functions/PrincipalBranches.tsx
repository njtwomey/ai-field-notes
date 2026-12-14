import { useCallback, useMemo } from 'react'
import { cartesian, lines, type Layer, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { grid } from '../_shared/geometry'

type Fn = 'sin' | 'cos' | 'tan'
const SPAN = 2 * Math.PI
const TH = grid(-SPAN, SPAN, 1601)
const CAP = 3.2

const SPEC: Record<
  Fn,
  { f: (t: number) => number; inv: (y: number) => number; branch: [number, number]; period: number; name: string }
> = {
  sin: { f: Math.sin, inv: Math.asin, branch: [-Math.PI / 2, Math.PI / 2], period: 2 * Math.PI, name: 'arcsin' },
  cos: { f: Math.cos, inv: Math.acos, branch: [0, Math.PI], period: 2 * Math.PI, name: 'arccos' },
  tan: { f: Math.tan, inv: Math.atan, branch: [-Math.PI / 2, Math.PI / 2], period: Math.PI, name: 'arctan' },
}

/** Every θ in view with f(θ) = y, from the principal value and the function's symmetries. */
function solutions(fn: Fn, y: number): number[] {
  const s = SPEC[fn]
  if (fn !== 'tan' && Math.abs(y) > 1) return []
  const p = s.inv(y)
  // sin θ = y also at π − p; cos θ = y also at −p; tan has one solution per period.
  const seeds = fn === 'sin' ? [p, Math.PI - p] : fn === 'cos' ? [p, -p] : [p]
  const out: number[] = []
  for (const seed of seeds) {
    for (let k = -4; k <= 4; k++) {
      const t = seed + k * s.period
      if (t >= -SPAN - 1e-9 && t <= SPAN + 1e-9 && !out.some((u) => Math.abs(u - t) < 1e-9)) out.push(t)
    }
  }
  return out.sort((a, b) => a - b)
}

/**
 * Solving f(θ) = y for θ. A horizontal line at height y meets the graph of sin, cos or tan infinitely often; the
 * inverse function returns the one solution on the principal branch, drawn bold.
 */
export function PrincipalBranches() {
  const { values, set } = useParams<{ fn: Fn; y: number }>({ fn: 'sin', y: 0.5 })
  const { fn, y } = values
  const tokens = useTokens()
  const s = SPEC[fn]

  const curves = useMemo(() => {
    const all = TH.map((t) => {
      const v = s.f(t)
      return Math.abs(v) > CAP + 0.5 ? NaN : v
    })
    const bt = grid(s.branch[0] + 1e-3, s.branch[1] - 1e-3, 401)
    const bv = bt.map((t) => {
      const v = s.f(t)
      return Math.abs(v) > CAP + 0.5 ? NaN : v
    })
    return { all, bt, bv }
  }, [s])

  const roots = useMemo(() => solutions(fn, y), [fn, y])
  const has = fn === 'tan' || Math.abs(y) <= 1
  const principal = has ? s.inv(y) : NaN
  const general =
    fn === 'sin'
      ? 'θ = arcsin y + 2πk  or  π − arcsin y + 2πk'
      : fn === 'cos'
        ? 'θ = ± arccos y + 2πk'
        : 'θ = arctan y + πk'

  const build = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [
        lines([
          { name: `${fn} θ`, x: TH, y: curves.all, colour: tokens.muted },
          { name: 'principal branch', x: curves.bt, y: curves.bv, colour: tokens.tab0, width: 4 },
        ]),
      ]
      // An empty point layer is left out.
      if (roots.length > 0)
        layers.push(points([{ name: 'solutions', x: roots, y: roots.map(() => y), colour: tokens.tab1, size: 7 }]))
      if (has) layers.push(points([{ name: 'principal value', x: [principal], y: [y], colour: tokens.fg, size: 10 }]))
      return cartesian(layers, {
        figure: fig,
        x: { label: 'θ (rad)', limits: [-SPAN, SPAN] },
        y: { label: `${fn} θ`, limits: [-CAP, CAP] },
      })
    },
    [fn, y, curves, roots, has, principal, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Principal branches"
      caption="Drag the horizontal line to a value $y$. Every marked point on the graph is an angle $\theta$ with $f(\theta) = y$; there are infinitely many, a whole family repeating with the period. The bold stretch is the principal branch: $[-\pi/2, \pi/2]$ for sine, $[0, \pi]$ for cosine and $(-\pi/2, \pi/2)$ for tangent. On it the function is one-to-one and takes every value in its range once, so the inverse function returns the single solution there (the ink point). For sine and cosine, a line above 1 or below $-1$ meets the graph nowhere and the inverse is undefined."
      controls={
        <Choice<Fn> label="function" value={fn} options={['sin', 'cos', 'tan']} onChange={(v) => set({ fn: v })} />
      }
      readouts={[
        { label: 'y', value: formatNumber(y) },
        { label: `principal value ${s.name} y`, value: has ? formatNumber(principal) : 'undefined' },
        { label: 'in degrees', value: has ? `${formatNumber((principal * 180) / Math.PI)}°` : '–' },
        { label: 'all solutions', value: general },
        { label: 'solutions in view', value: String(roots.length) },
      ]}
    >
      <ResponsiveChart
        aspect={1.8}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            colour={tokens.tab2}
            axis="y"
            value={y}
            onChange={(v) => set({ y: v })}
            min={-CAP}
            max={CAP}
            step={0.01}
            label="y"
          />
        }
      />
    </FigureFrame>
  )
}
