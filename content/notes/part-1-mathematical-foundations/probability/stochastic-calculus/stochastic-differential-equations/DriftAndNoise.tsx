import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { joinPaths } from '../_shared/sde'
import { Generator } from 'omai-engine/random'
import { ndtr } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

/** Brownian paths simulated once; the paths field draws the first few. */
const MAX_PATHS = 50
const STEPS = 250
const T = 5
const TIMES = toFlat(linspace(0, T, STEPS + 1))
const Z90 = 1.6449 // 95th percentile of N(0, 1)

type Model = 'drift' | 'gbm'
const MODELS: { value: Model; label: string }[] = [
  { value: 'drift', label: '$dX = \\mu\\,dt + \\sigma\\,dW$' },
  { value: 'gbm', label: '$dX = \\mu X\\,dt + \\sigma X\\,dW$' },
]
/** The start x₀ of each model: its range and step. */
const START = { drift: { min: -3, max: 3, step: 0.1 }, gbm: { min: 0.2, max: 3, step: 0.05 } } as const
const Y_RANGE: Record<Model, [number, number]> = { drift: [-6, 8], gbm: [0, 6] }
const snap = (v: number, step: number) => Number((Math.round(v / step) * step).toFixed(2))

/**
 * Exact solutions of two SDEs driven by the same Brownian paths. Brownian motion with drift, X = x₀ + μt + σW, has a
 * Gaussian band that widens like √t. Geometric Brownian motion, X = x₀ exp((μ − σ²/2)t + σW), has a mean and a median
 * that separate as noise grows.
 */
export function DriftAndNoise() {
  const tk = useTokens()
  const { values: state, set } = useParams({
    model: 'drift' as Model,
    count: 25,
    mu: 0.3,
    sigma: 0.8,
    x0: 0,
    gmu: 0.1,
    gsigma: 0.5,
    gx0: 1,
  })
  const x0 = state.model === 'drift' ? state.x0 : state.gx0
  const mu = state.model === 'drift' ? state.mu : state.gmu
  const sigma = state.model === 'drift' ? state.sigma : state.gsigma

  const w = useMemo(() => {
    const rs = new Generator(5)
    const sd = Math.sqrt(T / STEPS)
    return Array.from({ length: MAX_PATHS }, () => {
      const out = [0]
      for (let k = 1; k <= STEPS; k++) out.push(out[k - 1] + sd * item(rs.normal([])))
      return out
    })
  }, [])

  const curves = useMemo(() => {
    const drawn = w.slice(0, state.count)
    const thin = state.count > 1 ? { width: 1, opacity: 0.45 } : {}
    if (state.model === 'drift') {
      const paths = joinPaths(drawn.map((wp) => ({ x: TIMES, y: wp.map((wk, k) => x0 + mu * TIMES[k] + sigma * wk) })))
      return [
        { name: 'paths', ...paths, colour: tk.tab3, ...thin },
        { name: 'mean $x_0 + \\mu t$', x: TIMES, y: TIMES.map((t) => x0 + mu * t), colour: tk.tab0 },
        {
          name: '5% and 95% quantiles',
          ...joinPaths(
            [-1, 1].map((s) => ({ x: TIMES, y: TIMES.map((t) => x0 + mu * t + s * Z90 * sigma * Math.sqrt(t)) })),
          ),
          colour: tk.tab1,
          dash: 'dashed' as const,
        },
      ]
    }
    const drift = mu - (sigma * sigma) / 2
    const paths = joinPaths(
      drawn.map((wp) => ({ x: TIMES, y: wp.map((wk, k) => x0 * Math.exp(drift * TIMES[k] + sigma * wk)) })),
    )
    return [
      { name: 'paths', ...paths, colour: tk.tab3, ...thin },
      { name: 'mean $x_0 e^{\\mu t}$', x: TIMES, y: TIMES.map((t) => x0 * Math.exp(mu * t)), colour: tk.tab0 },
      {
        name: 'median $x_0 e^{(\\mu - \\sigma^2/2)t}$',
        x: TIMES,
        y: TIMES.map((t) => x0 * Math.exp(drift * t)),
        colour: tk.tab2,
      },
      {
        name: '5% and 95% quantiles',
        ...joinPaths(
          [-1, 1].map((s) => ({
            x: TIMES,
            y: TIMES.map((t) => x0 * Math.exp(drift * t + s * Z90 * sigma * Math.sqrt(t))),
          })),
        ),
        colour: tk.tab1,
        dash: 'dashed' as const,
      },
    ]
  }, [state.model, w, x0, mu, sigma, state.count, tk])

  const lossProb = useMemo(() => {
    // P(X_T < x₀) for GBM: Φ(−(μ − σ²/2)√T / σ).
    if (state.model !== 'gbm' || sigma === 0) return null
    const z = (-(mu - (sigma * sigma) / 2) * Math.sqrt(T)) / sigma
    return item(ndtr(z))
  }, [state.model, mu, sigma])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [lines(curves), points([{ x: [0], y: [x0], symbol: 'none', labels: ['$x_0$'], labelOffset: [8, -10] }])],
        {
          figure: fig,
          x: { label: '$t$', limits: [0, T] },
          y: { label: '$X_t$', limits: Y_RANGE[state.model] },
        },
      ),
    [curves, x0, state.model],
  )

  const range = START[state.model]
  const handle = (
    <DraggablePoints
      colour={tk.tab4}
      points={[[0, x0]]}
      labels={['x₀']}
      constrain={chain(alongAxis('y', 0), inBox([0, 0], [range.min, range.max]))}
      onChange={(pts) => {
        const p = pts[0]
        if (!p) return
        const v = snap(p[1], range.step)
        set(state.model === 'drift' ? { x0: v } : { gx0: v })
      }}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Drift plus noise"
      caption="Paths of each SDE, drawn as light lines and driven by the same Brownian paths; the paths field sets how many (25 by default). Brownian motion with drift moves its mean in a straight line and its 90% band widens like $\sqrt{t}$. Geometric Brownian motion multiplies the noise by the current value: its mean grows like $e^{\mu t}$, but its median grows only like $e^{(\mu - \sigma^2/2)t}$, and with $\sigma^2/2 > \mu$ most paths decay while the mean still grows. Drag the start point at $t = 0$."
      controls={
        <>
          <Choice label="SDE" value={state.model} options={MODELS} onChange={(v) => set({ model: v })} />
          <NumberField
            label="paths"
            value={state.count}
            onChange={(v) => set({ count: v })}
            min={1}
            max={MAX_PATHS}
            step={1}
            integer
            ladder={[1, 5, 25, 50]}
          />
          {state.model === 'drift' ? (
            <>
              <NumberField
                label="drift $\mu$"
                value={state.mu}
                onChange={(v) => set({ mu: v })}
                min={-1}
                max={1}
                step={0.05}
              />
              <NumberField
                label="noise $\sigma$"
                value={state.sigma}
                onChange={(v) => set({ sigma: v })}
                min={0}
                max={1.5}
                step={0.05}
              />
              <NumberField
                label="start $x_0$"
                value={state.x0}
                onChange={(v) => set({ x0: v })}
                min={-3}
                max={3}
                step={0.1}
              />
            </>
          ) : (
            <>
              <NumberField
                label="drift $\mu$"
                value={state.gmu}
                onChange={(v) => set({ gmu: v })}
                min={-0.3}
                max={0.4}
                step={0.01}
              />
              <NumberField
                label="noise $\sigma$"
                value={state.gsigma}
                onChange={(v) => set({ gsigma: v })}
                min={0}
                max={0.8}
                step={0.01}
              />
              <NumberField
                label="start $x_0$"
                value={state.gx0}
                onChange={(v) => set({ gx0: v })}
                min={0.2}
                max={3}
                step={0.05}
              />
            </>
          )}
        </>
      }
      readouts={
        state.model === 'drift'
          ? [
              { label: 'mean at $t = 5$', value: formatNumber(x0 + mu * T) },
              { label: 'sd at $t = 5$', value: formatNumber(sigma * Math.sqrt(T)) },
            ]
          : [
              { label: 'mean at $t = 5$', value: formatNumber(x0 * Math.exp(mu * T)) },
              { label: 'median at $t = 5$', value: formatNumber(x0 * Math.exp((mu - (sigma * sigma) / 2) * T)) },
              { label: '$P(X_5 < x_0)$', value: lossProb === null ? '–' : formatNumber(lossProb) },
            ]
      }
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.4} build={build} overlay={handle} />
    </FigureFrame>
  )
}
