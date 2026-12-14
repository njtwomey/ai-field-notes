import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import type { NeighbourWeighting } from 'omai-engine/learn'
import { knnRegress, neighboursOf, regressionErrorByK, sineData } from '../_shared/neighbours'

const NOISE = 0.3
const N_TEST = 500
const K_MAX = 40
const PLOT_X = Array.from({ length: 201 }, (_, i) => i / 200)
const WEIGHTS = [
  { value: 'uniform', label: 'plain mean' },
  { value: 'distance', label: 'mean weighted by $1/d$' },
] as const

/** k-nearest-neighbour regression of a noisy sine: the fit, one query's neighbours, and test error against k. */
export function KnnRegressionFit() {
  const t = useTokens()
  const { values, set } = useParams({ k: 5, weights: 'uniform' as NeighbourWeighting, n: 40, seed: 1, query: 0.62 })
  const { k, weights, n, seed, query } = values

  const data = useMemo(() => sineData(n, NOISE, seed, N_TEST, PLOT_X), [n, seed])
  const kk = Math.min(k, n)
  const fit = useMemo(() => knnRegress(data.x, data.y, kk, weights, PLOT_X), [data, kk, weights])
  const near = useMemo(() => neighboursOf(data.x, query, kk), [data, query, kk])
  const atQuery = useMemo(() => knnRegress(data.x, data.y, kk, weights, [query])[0], [data, kk, weights, query])
  const errors = useMemo(() => {
    const top = Math.min(K_MAX, n)
    return { uniform: regressionErrorByK(data, top, 'uniform'), distance: regressionErrorByK(data, top, 'distance') }
  }, [data, n])
  const current = errors[weights]
  const best = current.ks[current.test.indexOf(Math.min(...current.test))]

  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true function', x: PLOT_X, y: data.truth, colour: t.muted, dash: 'dashed' },
            { name: `${kk}-NN fit`, x: PLOT_X, y: fit, colour: t.tab1, width: 2 },
          ]),
          points([
            { name: 'training data', x: data.x, y: data.y, colour: t.tab0, size: 4 },
            {
              name: 'neighbours of the query',
              x: near.map((i) => data.x[i]),
              y: near.map((i) => data.y[i]),
              colour: t.fg,
              symbol: 'diamond',
              size: 8,
            },
            { name: 'prediction', x: [query], y: [atQuery], colour: t.tab1, size: 9 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$y$', limits: [-2, 2] } },
      ),
    [data, fit, near, query, atQuery, kk, t],
  )

  const buildErrors = useCallback(
    (fig: Figure) => {
      const top = errors.uniform.ks.length
      return cartesian(
        [
          lines([
            { name: 'plain mean', x: errors.uniform.ks, y: errors.uniform.test, colour: t.tab0 },
            { name: 'weighted by $1/d$', x: errors.distance.ks, y: errors.distance.test, colour: t.tab2 },
            { name: 'noise variance', x: [1, top], y: [data.bayes, data.bayes], colour: t.muted, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$k$', limits: [1, top] },
          y: { label: 'test mean squared error', limits: [0, 0.7] },
        },
      )
    },
    [errors, data, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="k-nearest-neighbour regression of a noisy sine"
      caption="Left: training points (blue) from $y = \sin(2\pi x)$ plus Gaussian noise of standard deviation 0.3 (dashed grey: the true function) and the $k$-nearest-neighbour fit (orange). Drag the vertical line to move the query; its $k$ neighbours are the ink diamonds and the large orange dot is their mean. The fit is a step function: it changes only where the set of $k$ nearest points changes. Right: mean squared error on 500 test points against $k$, for the plain (blue) and the $1/d$-weighted (green) mean, with the noise variance 0.09 (dashed grey) that no predictor beats. Small $k$ chases the noise; large $k$ flattens the peaks. Drag the vertical line at $k$, or type it."
      controls={
        <>
          <NumberField
            label="neighbours $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={K_MAX}
            step={1}
            integer
            ladder={[1, 5, 15, 40]}
          />
          <Select label="average" value={weights} options={WEIGHTS} onChange={(v) => set({ weights: v })} />
          <NumberField
            label="training points"
            value={n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={200}
            step={1}
            integer
            ladder={[20, 40, 100, 200]}
          />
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
        { label: 'prediction at the query', value: formatNumber(atQuery) },
        { label: 'test error at k', value: formatNumber(current.test[kk - 1]) },
        { label: 'best k (test)', value: String(best) },
        { label: 'noise variance', value: formatNumber(data.bayes) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildFit}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={query}
              onChange={(v) => set({ query: Math.round(v * 200) / 200 })}
              min={0}
              max={1}
              step={0.005}
              label="query x"
            />
          }
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildErrors}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={kk}
              onChange={(v) => set({ k: Math.round(v) })}
              min={1}
              max={Math.min(K_MAX, n)}
              step={1}
              label="k"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
