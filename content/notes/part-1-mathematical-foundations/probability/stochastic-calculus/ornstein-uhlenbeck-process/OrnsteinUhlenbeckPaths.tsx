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
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { joinPaths } from '../_shared/sde'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const STEPS = 200
const T = 4
const TIMES = toFlat(linspace(0, T, STEPS + 1))
const snap = (v: number, step: number) => Number((Math.round(v / step) * step).toFixed(2))

/**
 * Ornstein–Uhlenbeck paths dX = −θX dt + σ dW, simulated with the exact Gaussian transition, against the exact mean
 * x₀e^{−θt} and the ±2 sd band, which widens to the stationary ±2σ/√(2θ).
 */
export function OrnsteinUhlenbeckPaths() {
  const tk = useTokens()
  const { values: state, set } = useParams({ theta: 1, sigma: 1, x0: 3, count: 20 })

  // Fixed standard normals, one stream per path: changing a parameter moves every path smoothly instead of redrawing
  // the noise, and raising the count adds paths without changing the existing ones.
  const z = useMemo(
    () =>
      Array.from({ length: state.count }, (_, k) => {
        const rs = new Generator(keyFromPath(0, 9 * 1000 + k))
        return Float64Array.from({ length: STEPS }, () => item(rs.normal([])))
      }),
    [state.count],
  )

  const curves = useMemo(() => {
    const th = state.theta
    const sg = state.sigma
    const h = T / STEPS
    const decay = Math.exp(-th * h)
    const stepSd = Math.sqrt(((sg * sg) / (2 * th)) * (1 - decay * decay))
    const paths = joinPaths(
      z.map((zi) => {
        const y = [state.x0]
        for (let k = 0; k < STEPS; k++) y.push(y[k] * decay + stepSd * zi[k])
        return { x: TIMES, y }
      }),
    )
    const mean = TIMES.map((t) => state.x0 * Math.exp(-th * t))
    const sd = TIMES.map((t) => Math.sqrt(((sg * sg) / (2 * th)) * (1 - Math.exp(-2 * th * t))))
    const stat = sg / Math.sqrt(2 * th)
    return [
      { name: 'sample paths', ...paths, colour: tk.tab2, ...(z.length > 1 ? { width: 1, opacity: 0.45 } : {}) },
      { name: 'mean $x_0 e^{-\\theta t}$', x: TIMES, y: mean, colour: tk.tab0 },
      {
        name: 'mean $\\pm$ 2 sd',
        ...joinPaths([1, -1].map((s) => ({ x: TIMES, y: mean.map((m, k) => m + 2 * s * sd[k]) }))),
        colour: tk.tab1,
      },
      {
        name: 'stationary $\\pm 2\\sigma/\\sqrt{2\\theta}$',
        ...joinPaths([1, -1].map((s) => ({ x: [0, T], y: [2 * s * stat, 2 * s * stat] }))),
        dash: 'dashed' as const,
        colour: tk.fg,
      },
    ]
  }, [z, state.x0, state.theta, state.sigma, tk])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [lines(curves), points([{ x: [0], y: [state.x0], symbol: 'none', labels: ['$x_0$'], labelOffset: [8, -10] }])],
        { figure: fig, x: { label: '$t$', limits: [0, T] }, y: { label: '$X_t$', limits: [-5, 5] } },
      ),
    [curves, state.x0],
  )

  const th = state.theta
  const sg = state.sigma
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Ornstein–Uhlenbeck paths and their Gaussian band"
      caption="Sample paths of $dX = -\theta X\,dt + \sigma\,dW$ started at $x_0$, drawn as light lines; the paths field sets how many. The mean decays to 0 at rate $\theta$ and the band of $\pm 2$ standard deviations widens from zero to the stationary $\pm 2\sigma/\sqrt{2\theta}$ (dashed). Large $\theta$ forgets the start quickly and holds the paths in a narrow band; large $\sigma$ widens the band. With $\theta = 1/2$ and $\sigma = 1$ the stationary law is $\mathcal{N}(0, 1)$: this is the forward process of a variance-preserving diffusion model. Drag the start point at $t = 0$."
      controls={
        <>
          <NumberField
            label="pull $\theta$"
            value={state.theta}
            onChange={(v) => set({ theta: v })}
            min={0.1}
            max={4}
            step={0.05}
          />
          <NumberField
            label="noise $\sigma$"
            value={state.sigma}
            onChange={(v) => set({ sigma: v })}
            min={0}
            max={2}
            step={0.05}
          />
          <NumberField
            label="start $x_0$"
            value={state.x0}
            onChange={(v) => set({ x0: v })}
            min={-4}
            max={4}
            step={0.1}
          />
          <NumberField
            label="paths"
            value={state.count}
            onChange={(v) => set({ count: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'half-life $\\ln 2 / \\theta$', value: formatNumber(Math.log(2) / th) },
        { label: 'stationary sd $\\sigma/\\sqrt{2\\theta}$', value: formatNumber(sg / Math.sqrt(2 * th)) },
        { label: 'mean at $t = 1$', value: formatNumber(state.x0 * Math.exp(-th)) },
        { label: 'sd at $t = 1$', value: formatNumber(Math.sqrt(((sg * sg) / (2 * th)) * (1 - Math.exp(-2 * th)))) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggablePoints
            colour={tk.tab3}
            points={[[0, state.x0]]}
            labels={['x₀']}
            constrain={chain(alongAxis('y', 0), inBox([0, 0], [-4, 4]))}
            onChange={(pts) => {
              const p = pts[0]
              if (p) set({ x0: snap(p[1], 0.1) })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
