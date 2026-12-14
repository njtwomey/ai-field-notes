import { useCallback, useMemo } from 'react'
import { cartesian, contours, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { correlatedClasses, grid2, metricField, type Vec2 } from '../_shared/neighbours'

type Metric = 'euclidean' | 'manhattan' | 'chebyshev' | 'cosine' | 'mahalanobis'

const BOX: Vec2 = [-5, 5]
const NG = 81
const GRID = grid2(BOX, BOX, NG, NG)
const METRICS = [
  { value: 'euclidean', label: 'Euclidean' },
  { value: 'manhattan', label: 'Manhattan' },
  { value: 'chebyshev', label: 'Chebyshev' },
  { value: 'cosine', label: 'cosine' },
  { value: 'mahalanobis', label: 'Mahalanobis (data covariance)' },
] as const

/** The k nearest neighbours of a draggable query under five distances, with the ball that holds them. */
export function MetricNeighbours() {
  const t = useTokens()
  const { values, set } = useParams({ metric: 'euclidean' as Metric, k: 7, seed: 1, qx: 0.6, qy: -0.8 })
  const { metric, k, seed, qx, qy } = values
  const q = useMemo((): Vec2 => [qx, qy], [qx, qy])

  const data = useMemo(() => correlatedClasses(120, seed), [seed])
  const field = useMemo(() => metricField(data.x, q, metric, k, GRID.pts, NG), [data, q, metric, k])
  const euclid = useMemo(() => metricField(data.x, q, 'euclidean', k, [], NG), [data, q, k])
  const shared = field.nearest.filter((i) => euclid.nearest.includes(i)).length

  const build = useCallback(
    (fig: Figure) => {
      const of = (c: number) => data.x.filter((_, i) => data.y[i] === c)
      const [c0, c1] = [of(0), of(1)]
      return cartesian(
        [
          contours(field.field, {
            x: GRID.gx,
            y: GRID.gy,
            levels: [field.radius],
            colour: t.fg,
            labels: false,
            width: 1.5,
          }),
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
            {
              name: `${k} nearest`,
              x: field.nearest.map((i) => data.x[i][0]),
              y: field.nearest.map((i) => data.x[i][1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: '$x_1$', limits: BOX }, y: { label: '$x_2$', limits: BOX } },
      )
    },
    [data, field, k, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The same query under five distances"
      caption="Two classes of 120 points share a correlated covariance. Drag the query (the handle); its $k$ nearest points are the ink diamonds, and the ink curve is the set of points at the $k$-th distance, the ball that holds them. Euclidean balls are discs, Manhattan balls diamonds and Chebyshev balls squares. The cosine distance ignores length, so its ball is a wedge from the origin and the neighbours can lie far from the query. The Mahalanobis ball is an ellipse stretched along the direction in which the data vary most, so it reaches along the cloud rather than across it. The readout counts the neighbours shared with the Euclidean answer."
      controls={
        <>
          <Select label="distance" value={metric} options={METRICS} onChange={(v) => set({ metric: v })} />
          <NumberField
            label="neighbours $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={60}
            step={1}
            integer
            ladder={[1, 7, 30]}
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
        { label: 'k-th distance', value: formatNumber(field.radius) },
        { label: 'shared with Euclidean', value: `${shared} of ${k}` },
      ]}
    >
      <ResponsiveChart
        square
        build={build}
        overlay={
          <DraggablePoints
            points={[q]}
            labels={['query']}
            colour={t.tab2}
            constrain={inBox([BOX[0] + 0.2, BOX[1] - 0.2], [BOX[0] + 0.2, BOX[1] - 0.2])}
            onChange={(pts) => {
              const p = pts[0]
              if (p) set({ qx: Math.round(p[0] * 100) / 100, qy: Math.round(p[1] * 100) / 100 })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
