import { useCallback, useMemo } from 'react'
import { cartesian, points, segments } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { spearman } from 'omai-engine/stats'
import { rampPoints } from '../_shared/colour'
import { heatEigenmaps } from '../_shared/graphs'
import { swissRollSample } from '../_shared/rolls'

const N = 300
/** An edge whose ends lie more than half a turn apart along the roll joins two layers: a short circuit. */
const HALF_TURN = Math.PI

export function HeatKernelRoll() {
  const tk = useTokens()
  const data = useMemo(() => swissRollSample(N, { noise: 0.2, seed: 1 }), [])
  const { values: state, set } = useParams({ k: 10, width: 5 })

  const fit = useMemo(() => {
    const r = heatEigenmaps(data.x, state.k, state.width, 2)
    // Orient the first coordinate to increase along the roll.
    const f1 = r.embedding.map((v) => v[0])
    const sign = spearman(f1, data.t).statistic >= 0 ? 1 : -1
    const short = r.edges.map(([i, j]) => Math.abs(data.t[i] - data.t[j]) > HALF_TURN)
    const total = r.weights.reduce((s, w) => s + w, 0)
    const shortWeight = r.weights.reduce((s, w, e) => s + (short[e] ? w : 0), 0)
    const segment = ([i, j]: [number, number, number]) => ({
      from: [data.x[i][0], data.x[i][2]] as [number, number],
      to: [data.x[j][0], data.x[j][2]] as [number, number],
    })
    return {
      f1: f1.map((v) => sign * v),
      f2: r.embedding.map((v) => v[1]),
      eigenvalues: r.eigenvalues,
      shortCount: short.filter(Boolean).length,
      shortShare: total > 0 ? shortWeight / total : 0,
      shorts: r.edges.filter((_, e) => short[e]).map(segment),
    }
  }, [data, state.k, state.width])
  const rho = Math.abs(spearman(fit.f1, data.t).statistic)

  const key = `${state.k}:${state.width}`
  const xRange = useHeldRange(fitRange(fit.f1), key)
  const yRange = useHeldRange(fitRange(fit.f2), key)

  const buildRoll = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(fit.shorts.length > 0
            ? [segments(fit.shorts, { name: 'short circuits', colour: tk.tab1, width: 1 })]
            : []),
          points(
            rampPoints(
              data.t,
              data.x.map((r) => r[0]),
              data.x.map((r) => r[2]),
              'points (colour: position along the roll)',
              { size: 5 },
            ),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-15, 15] },
          y: { label: '$x_3$', limits: [-15, 15] },
        },
      ),
    [data, fit, tk],
  )
  const buildEmbedding = useCallback(
    (fig: Figure) =>
      cartesian([points(rampPoints(data.t, fit.f1, fit.f2, 'embedding', { size: 5 }))], {
        figure: fig,
        x: { label: '$f_1$', limits: xRange },
        y: { label: '$f_2$', limits: yRange },
      }),
    [data, fit, xRange, yRange],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The heat-kernel width decides whether short circuits count"
      controls={
        <>
          <NumberField
            label="$k$ (neighbours)"
            value={state.k}
            onChange={(k) => set({ k })}
            min={4}
            max={20}
            step={1}
            integer
            ladder={[6, 8, 10, 12, 15]}
          />
          <NumberField
            label="heat-kernel width $t$"
            value={state.width}
            onChange={(width) => set({ width })}
            min={0.5}
            max={1000}
            step={0.5}
            ladder={[1, 2, 5, 10, 25, 1000]}
          />
        </>
      }
      caption="Left: 300 points of the engine's Swiss roll seen end on, coloured by their position along the roll; orange lines are edges of the $k$-nearest-neighbour graph that join two layers. Right: the first two Laplacian eigenmap coordinates, with weights $\exp(-d^2/t)$ on the graph's edges, $t$ the heat-kernel width. With $k = 10$, a width of 5 leaves the 79 short-circuit edges 0.007% of the total weight and $f_1$ follows the position along the roll (rank correlation 0.99). At a width of 10 they hold 0.2% of the weight, enough to mix the layers (0.22); at 1000 every edge weighs about 1 (0.06). A width of 1 makes all weights tiny, and the graph falls apart numerically ($\lambda_1$ near 0). $f_2$ does not follow the height of the roll (correlation 0.18), for the reason given under Repeated directions."
      readouts={[
        { label: 'short circuits', value: String(fit.shortCount) },
        { label: 'their share of the weight', value: formatNumber(fit.shortShare) },
        {
          label: '$\\lambda_1$, $\\lambda_2$',
          value: `${formatNumber(fit.eigenvalues[0])}, ${formatNumber(fit.eigenvalues[1])}`,
        },
        { label: 'rank correlation of $f_1$ with position', value: formatNumber(rho) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildRoll} />
        <ResponsiveChart className="min-w-0" square build={buildEmbedding} />
      </div>
    </FigureFrame>
  )
}
