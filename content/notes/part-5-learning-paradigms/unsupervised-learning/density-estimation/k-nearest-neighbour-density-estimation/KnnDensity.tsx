import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { bandwidthSilverman, gaussianKde, std } from 'omai-engine/stats'
import { linspace, toFlat } from 'omai-engine/tensor'
import { DOMAIN, integrate, ise, sample, trueDensityAt } from '../_shared/bimodal'
import { knnDensity } from '../_shared/knn'

const GRID = Array.from(toFlat(linspace(DOMAIN[0], DOMAIN[1], 300)))
const QUERIES = GRID.map((x) => [x])
const TRUTH = trueDensityAt(GRID)
const Y_LIMITS: [number, number] = [-0.05, 0.6]
const RUG = -0.025

/**
 * The k-nearest-neighbour density estimate of a bimodal sample beside a Gaussian kernel density estimate with
 * Silverman's bandwidth. At the query point, the interval reaching the k-th neighbour and the estimate's height form a
 * box of area k/n.
 */
export function KnnDensity() {
  const t = useTokens()
  const { values, set } = useParams({ k: 20, n: 200, x0: 1.5 })
  const { k, n, x0 } = values
  const data = useMemo(() => sample(n, 17), [n])
  const rows = useMemo(() => data.map((x) => [x]), [data])
  const kk = Math.min(k, n)
  const knn = useMemo(() => knnDensity(rows, QUERIES, kk), [rows, kk])
  const kde = useMemo(() => {
    const h = bandwidthSilverman(data)
    const fit = gaussianKde(data, { bandwidth: h / std(data, { ddof: 1 }) })
    return Array.from(toFlat(fit.evaluate(GRID)))
  }, [data])
  const at = useMemo(() => knnDensity(rows, [[x0]], kk), [rows, x0, kk])
  const r = at.radius[0]
  const height = at.density[0]
  const truthAt = trueDensityAt([x0])[0]
  const errors = useMemo(() => ({ knn: ise(GRID, knn.density, TRUTH), kde: ise(GRID, kde, TRUTH) }), [knn, kde])
  const mass = useMemo(() => integrate(GRID, knn.density), [knn])

  const build = useCallback(
    (fig: Figure) => {
      const near = at.neighbours[0].map((i) => data[i])
      const box = Math.min(height, Y_LIMITS[1])
      return cartesian(
        [
          lines([
            { name: 'true density', x: GRID, y: TRUTH, colour: t.muted, width: 2, dash: 'dashed' },
            { name: 'kernel estimate (Silverman)', x: GRID, y: kde, colour: t.tab2, width: 1.5 },
            { name: `${kk}-nearest-neighbour estimate`, x: GRID, y: knn.density, colour: t.tab0, width: 2 },
            {
              name: 'box of area $k/n$',
              x: [x0 - r, x0 - r, x0 + r, x0 + r],
              y: [0, box, box, 0],
              colour: t.fg,
              width: 1.5,
            },
          ]),
          points([
            { name: 'sample', x: data, y: data.map(() => RUG), colour: t.muted, size: 4, opacity: 0.6 },
            {
              name: '$k$ nearest to the query',
              x: near,
              y: near.map(() => RUG),
              colour: t.fg,
              symbol: 'diamond',
              size: 7,
            },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: DOMAIN }, y: { label: 'density', limits: Y_LIMITS } },
      )
    },
    [at, data, height, kde, kk, knn, r, t, x0],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fixing the count instead of the width"
      caption="A sample from $0.7\,\mathcal{N}(0, 1) + 0.3\,\mathcal{N}(3, 0.5^2)$ (grey, dashed), estimated by $k$ nearest neighbours (blue) and by a Gaussian kernel density estimate with Silverman's bandwidth (green). Drag the vertical line to move the query point: the box spans the interval that reaches the query's $k$-th nearest neighbour (ink diamonds on the rug), its height is the estimate there, and its area is always $k/n$. In the gap between the modes and in the tails the box widens and the estimate falls only as $1/|x|$, so it stays far above the true density. Small $k$ gives spikes at the data; the estimate's integral over the window exceeds 1 for every $k$."
      controls={
        <>
          <NumberField
            label="neighbours k"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={200}
            step={1}
            integer
            ladder={[1, 5, 20, 60]}
          />
          <NumberField
            label="sample size n"
            value={n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={1000}
            step={10}
            integer
            ladder={[50, 200, 1000]}
          />
          <NumberField
            label="query point"
            value={x0}
            onChange={(v) => set({ x0: v })}
            min={DOMAIN[0]}
            max={DOMAIN[1]}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'radius to the k-th neighbour', value: formatNumber(r) },
        { label: 'estimate at the query', value: formatNumber(height) },
        { label: 'true density there', value: formatNumber(truthAt) },
        { label: 'integral over the window', value: formatNumber(mass) },
        { label: 'ISE, nearest neighbours', value: formatNumber(errors.knn) },
        { label: 'ISE, kernel estimate', value: formatNumber(errors.kde) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab1}
            axis="x"
            value={x0}
            min={DOMAIN[0]}
            max={DOMAIN[1]}
            step={0.01}
            label="query point"
            onChange={(v) => set({ x0: v })}
          />
        }
      />
    </FigureFrame>
  )
}
