import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, type Curve, heatmap, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, type Range, unionRange } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Vec = [number, number]
type Variant = 'strong' | 'convex'

/** f(x, y) = ½(μx² + Ly²) with L = 1: the flat direction is x, the steep direction is y. */
const L = 1
const RANGE: Vec = [-1.2, 1.2]
const GRID = 81
/** Floor for f − f* on a log axis once a run has reached machine precision. */
const FLOOR = 1e-14
const TARGET = 1e-6

const METHODS = [
  { id: 'gd', label: 'gradient descent', slot: 'tab1' },
  { id: 'hb', label: 'heavy ball', slot: 'tab2' },
  { id: 'nag', label: 'Nesterov', slot: 'tab3' },
] as const

const VARIANTS: { value: Variant; label: string }[] = [
  { value: 'strong', label: 'knows $\\mu$' },
  { value: 'convex', label: 'convex schedule' },
]

const clamp = (v: number) => Math.round(Math.min(Math.max(v, RANGE[0]), RANGE[1]) * 100) / 100

function run(method: (typeof METHODS)[number]['id'], mu: number, start: Vec, steps: number, variant: Variant) {
  const f = ([x, y]: Vec) => 0.5 * (mu * x * x + L * y * y)
  const grad = ([x, y]: Vec): Vec => [mu * x, L * y]
  const rootK = Math.sqrt(L / mu)
  let x: Vec = [...start]
  let prev: Vec = [...start]
  let t = 1
  const path: Vec[] = [x]
  const values: number[] = [f(x)]
  for (let k = 0; k < steps; k++) {
    let next: Vec
    if (method === 'gd') {
      const g = grad(x)
      next = [x[0] - g[0] / L, x[1] - g[1] / L]
    } else if (method === 'hb') {
      // Polyak's tuned parameters for a quadratic with curvatures in [μ, L].
      const alpha = 4 / (Math.sqrt(L) + Math.sqrt(mu)) ** 2
      const beta = ((rootK - 1) / (rootK + 1)) ** 2
      const g = grad(x)
      next = [x[0] - alpha * g[0] + beta * (x[0] - prev[0]), x[1] - alpha * g[1] + beta * (x[1] - prev[1])]
    } else {
      let beta: number
      if (variant === 'strong') beta = (rootK - 1) / (rootK + 1)
      else if (k === 0) beta = 0
      else {
        // t_1 = 1 and β_k = (t_k − 1)/t_{k+1}, as in the O(1/k²) proof; the first two steps are plain gradient steps.
        const tNext = (1 + Math.sqrt(1 + 4 * t * t)) / 2
        beta = (t - 1) / tNext
        t = tNext
      }
      const y: Vec = [x[0] + beta * (x[0] - prev[0]), x[1] + beta * (x[1] - prev[1])]
      const g = grad(y)
      next = [y[0] - g[0] / L, y[1] - g[1] / L]
    }
    prev = x
    x = next
    path.push(x)
    values.push(f(x))
  }
  return { path, values }
}

/** A range that covers every range shown so far and never shrinks, so the axes hold still while the controls move. */
function useHeld(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** The whole decades around the positive values, for a log axis. */
function decades(values: readonly number[]): Range {
  const [lo, hi] = extentOf(values.filter((v) => v > 0)) ?? [0.1, 1]
  return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
}

export function AccelerationExplorer() {
  const tokens = useTokens()
  const { values: state, set } = useParams({ logKappa: 2, steps: 150, variant: 'strong' as Variant })
  const [start, setStart] = useState<Vec>([-1, 0.8])

  const kappa = 10 ** state.logKappa
  const mu = L / kappa

  const surface = useMemo(() => {
    const x = toFlat(linspace(RANGE[0], RANGE[1], GRID))
    const y = toFlat(linspace(RANGE[0], RANGE[1], GRID))
    const z = y.map((yv) => x.map((xv) => Math.log10(0.5 * (mu * xv * xv + L * yv * yv) + 1e-4)))
    return heatmap(z, { x, y, ramp: palette.sequential, label: '$\\log_{10} f$' })
  }, [mu])

  const runs = useMemo(
    () => METHODS.map((m) => run(m.id, mu, start, state.steps, state.variant)),
    [mu, start, state.steps, state.variant],
  )

  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          lines(
            METHODS.map((m, i) => ({
              name: m.label,
              x: runs[i].path.map((p) => p[0]),
              y: runs[i].path.map((p) => p[1]),
              colour: tokens[m.slot],
            })),
          ),
          points([{ name: 'minimum', x: [0], y: [0], colour: tokens.fg }]),
        ],
        {
          figure: fig,
          x: { label: '$x$ (flat, curvature $\\mu$)', limits: RANGE },
          y: { label: '$y$ (steep, curvature $L$)', limits: RANGE },
        },
      ),
    [surface, runs, tokens],
  )

  const curves = useMemo((): { list: Curve[]; values: number[] } => {
    const f0 = runs[0].values[0]
    const r2 = start[0] ** 2 + start[1] ** 2
    const ks = Array.from({ length: state.steps + 1 }, (_, k) => k)
    const floor = (v: number) => Math.max(v, FLOOR)
    const gdBound = ks.map((k) => floor(Math.min(f0 * (1 - mu / L) ** k, k > 0 ? (L * r2) / (2 * k) : f0)))
    const nagBound = ks.map((k) =>
      floor(
        state.variant === 'strong'
          ? (f0 + (mu / 2) * r2) * (1 - Math.sqrt(mu / L)) ** k
          : Math.min(f0, (2 * L * r2) / (k + 1) ** 2),
      ),
    )
    const values = runs.map((r) => r.values.map(floor))
    return {
      list: [
        ...METHODS.map((m, i): Curve => ({ name: m.label, x: ks, y: values[i], colour: tokens[m.slot] })),
        { name: 'bound: gradient descent', x: ks, y: gdBound, colour: tokens.tab1, dash: 'dashed' },
        { name: 'bound: Nesterov', x: ks, y: nagBound, colour: tokens.tab3, dash: 'dashed' },
      ],
      values: [...values.flat(), ...gdBound, ...nagBound],
    }
  }, [runs, start, state.steps, mu, state.variant, tokens])

  const kRange = useHeld([0, state.steps])
  const top = useHeld(decades(curves.values))
  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves.list)], {
        figure: fig,
        x: { label: 'iteration $k$', limits: kRange },
        y: { label: '$f - f^*$', scale: 'log', limits: [FLOOR, top[1]] },
      }),
    [curves, kRange, top],
  )

  const stepsTo = (values: number[]) => {
    const hit = values.findIndex((v) => v <= TARGET * values[0])
    return hit < 0 ? `> ${state.steps}` : String(hit)
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Acceleration on an ill-conditioned quadratic"
      caption="Left: $\log_{10} f$ for $f = \frac{1}{2}(\mu x^2 + y^2)$, with each method's path from the same start; drag the blue start point to move it. Right: $f - f^*$ per iteration on a log scale, with the guaranteed bounds dashed. Gradient descent uses step $1/L$; heavy ball uses Polyak's tuned step and momentum; Nesterov uses step $1/L$ with momentum $(\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$ when $\mu$ is known, or the $(t_k - 1)/t_{k+1}$ schedule when it is not. Raise $\kappa$ and compare the slopes."
      controls={
        <>
          <NumberField
            label="condition number $\kappa = L/\mu$"
            value={kappa}
            onChange={(v) => set({ logKappa: Math.round(Math.log10(v) * 20) / 20 })}
            min={10 ** 0.5}
            max={1000}
            log
          />
          <NumberField
            label="iterations"
            value={state.steps}
            onChange={(steps) => set({ steps })}
            min={20}
            max={500}
            step={10}
            integer
          />
          <Choice
            label="Nesterov momentum"
            value={state.variant}
            options={VARIANTS}
            onChange={(variant) => set({ variant })}
          />
        </>
      }
      readouts={[
        { label: '$\\kappa$', value: formatNumber(kappa) },
        { label: '$\\sqrt{\\kappa}$', value: formatNumber(Math.sqrt(kappa)) },
        ...METHODS.map((m, i) => ({ label: `${m.label}: steps to $10^{-6} f_0$`, value: stepsTo(runs[i].values) })),
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1}
          build={buildPaths}
          overlay={
            <DraggablePoints
              points={[start]}
              onChange={(pts) => {
                const p = pts[0]
                if (p) setStart([clamp(p[0]), clamp(p[1])])
              }}
              colour={tokens.tab0}
              labels={['start']}
            />
          }
        />
        <ResponsiveChart aspect={1} build={buildCurves} />
      </div>
    </FigureFrame>
  )
}
