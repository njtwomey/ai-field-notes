import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import type { NeighbourWeighting } from 'omai-engine/learn'
import { grid2, moonsData, scaledKnn, type Vec2 } from '../_shared/neighbours'

type Metric = 'euclidean' | 'manhattan' | 'chebyshev'

const X_RANGE: Vec2 = [-1.5, 2.5]
const Y_RANGE: Vec2 = [-1, 1.5]
const NX = 61
const NY = 41
const GRID = grid2(X_RANGE, Y_RANGE, NX, NY)
const WEIGHTS = [
  { value: 'uniform', label: 'uniform votes' },
  { value: 'distance', label: 'votes weighted by $1/d$' },
] as const
const METRICS = [
  { value: 'euclidean', label: 'Euclidean' },
  { value: 'manhattan', label: 'Manhattan' },
  { value: 'chebyshev', label: 'Chebyshev' },
] as const

/**
 * k-nearest-neighbour decision regions on two moons when the second feature is recorded in another unit: the
 * classifier sees x₂ multiplied by a factor, optionally standardised, under a chosen metric and vote weighting.
 */
export function KnnMetricScaling() {
  const t = useTokens()
  const { values, set } = useParams({
    k: 15,
    scale: 10,
    standardise: false as boolean,
    weights: 'uniform' as NeighbourWeighting,
    metric: 'euclidean' as Metric,
    seed: 1,
  })
  const { k, scale, standardise, weights, metric, seed } = values

  const data = useMemo(() => ({ train: moonsData(200, 0.25, seed, 0), test: moonsData(1000, 0.25, seed, 1) }), [seed])
  const fit = useMemo(
    () => scaledKnn(data.train, data.test, GRID.pts, NY, NX, { k, weights, metric, scale, standardise }),
    [data, k, weights, metric, scale, standardise],
  )
  const reference = useMemo(
    () => scaledKnn(data.train, data.test, [], 0, 0, { k, weights, metric, scale: 1, standardise: true }),
    [data, k, weights, metric],
  )

  const build = useCallback(
    (fig: Figure) => {
      const of = (c: number) => data.train.x.filter((_, i) => data.train.y[i] === c)
      const [c0, c1] = [of(0), of(1)]
      return cartesian(
        [
          heatmap(fit.p1, {
            x: GRID.gx,
            y: GRID.gy,
            ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
            range: [0, 1],
            centre: 0.5,
            label: 'share of the vote for class 1',
            opacity: 0.6,
          }),
          contours(fit.p1, { x: GRID.gx, y: GRID.gy, levels: [0.5], colour: t.fg, labels: false, width: 1.5 }),
          points([
            { name: 'class 0', x: c0.map((p) => p[0]), y: c0.map((p) => p[1]), colour: t.tab0, size: 4 },
            {
              name: 'class 1',
              x: c1.map((p) => p[0]),
              y: c1.map((p) => p[1]),
              colour: t.tab1,
              size: 4,
              symbol: 'rect',
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: X_RANGE },
          y: { label: '$x_2$', limits: Y_RANGE },
        },
      )
    },
    [fit, data, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="k-nearest neighbours: the unit of a feature, the metric and the vote"
      caption="Two moons, 200 training points (dots and squares), drawn in their own units. The classifier measures $x_2$ in a unit the factor times smaller: it multiplies $x_2$ by the factor before it takes distances. The shading (blue 0 to red 1) is the share of the $k$ neighbours' vote for class 1 and the ink line is where it crosses one half. At factor 10, vertical gaps of 0.1 count as much as horizontal gaps of 1, so the neighbourhoods are flat slabs and the boundary follows $x_2$ alone; at factor 0.1 the reverse happens. Standardising the features first removes the factor entirely. The readouts give the accuracy on 1,000 test points, and the same with standardised features at factor 1."
      controls={
        <>
          <NumberField
            label="neighbours $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={99}
            step={1}
            integer
            ladder={[1, 5, 15, 45]}
          />
          <NumberField
            label="factor on $x_2$"
            value={scale}
            onChange={(v) => set({ scale: v })}
            min={0.01}
            max={100}
            step={0.01}
            ladder={[0.1, 1, 10]}
          />
          <Toggle label="standardise features" value={standardise} onChange={(v) => set({ standardise: v })} />
          <Select label="vote" value={weights} options={WEIGHTS} onChange={(v) => set({ weights: v })} />
          <Select label="distance" value={metric} options={METRICS} onChange={(v) => set({ metric: v })} />
          <NumberField
            label="data seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'test accuracy', value: formatNumber(fit.accuracy) },
        { label: 'standardised, factor 1', value: formatNumber(reference.accuracy) },
      ]}
    >
      <ResponsiveChart aspect={720 / 450} build={build} />
    </FigureFrame>
  )
}
