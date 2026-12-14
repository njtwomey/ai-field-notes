import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { fitDensity, twoDensityData, type Pt, type Score } from './localDensity'

const X = toFlat(linspace(-3, 10, 40))
const Y = toFlat(linspace(-3.5, 8, 36))
const GRID: Pt[] = Y.flatMap((y) => X.map((x): Pt => [x, y]))
const DATA = twoDensityData()
const PLANTED = new Set(DATA.planted)
const SCORE_OPTIONS: { value: Score; label: string }[] = [
  { value: 'knn', label: 'k-th neighbour distance' },
  { value: 'knnMean', label: 'mean neighbour distance' },
  { value: 'lof', label: 'LOF' },
]
const LABEL: Record<Score, string> = { knn: 'k-th neighbour distance', knnMean: 'mean neighbour distance', lof: 'LOF' }

const PROBE = chain(onGrid(0.05, 0.05), inBox([-3, 10], [-3.5, 8]))

/**
 * Anomaly scores over the plane for a tight and a diffuse cluster. The k-NN distances mark the whole diffuse cluster
 * as unusual; LOF, which divides by the neighbours' own density, is near 1 inside both clusters.
 */
export function LocalDensityFigure({ initialScore = 'lof' }: { initialScore?: Score }) {
  const tk = useTokens()
  const { values: state, set } = useParams({ score: initialScore as Score, k: 10, px: 1.6, py: 1.4 })

  const model = useMemo(() => fitDensity(DATA.points, state.k), [state.k])

  const grid = useMemo(() => {
    const flat = model.score(GRID)
    const rows = (s: number[]) => Y.map((_, i) => s.slice(i * X.length, (i + 1) * X.length))
    // The distance colour scales stop at the 90th percentile of the grid so that the clusters' interiors keep contrast.
    const p90 = (s: number[]) => [...s].sort((a, b) => a - b)[Math.floor(0.9 * s.length)]
    return {
      knn: { z: rows(flat.knn), range: [0, p90(flat.knn)] as [number, number] },
      knnMean: { z: rows(flat.knnMean), range: [0, p90(flat.knnMean)] as [number, number] },
      lof: { z: rows(flat.lof), range: [1, 3] as [number, number] },
    }
  }, [model])

  const trainScores = model.train[state.score]
  const top = useMemo(
    () =>
      trainScores
        .map((s, i) => ({ s, i }))
        .sort((a, b) => b.s - a.s)
        .slice(0, PLANTED.size)
        .map((o) => o.i),
    [trainScores],
  )
  const hits = top.filter((i) => PLANTED.has(i)).length

  const probe: Pt = [state.px, state.py]
  const probeScore = model.score([probe])

  const surface = useMemo(
    () =>
      heatmap(grid[state.score].z, {
        x: X,
        y: Y,
        ramp: palette.sequential,
        range: grid[state.score].range,
        label: LABEL[state.score],
      }),
    [grid, state.score],
  )

  const build = useCallback(
    (fig: Figure) => {
      const pts = DATA.points
      const pick = (planted: boolean) => pts.flatMap((p, i) => (PLANTED.has(i) === planted ? [p] : []))
      const data = pick(false)
      const planted = pick(true)
      return cartesian(
        [
          surface,
          points([
            { name: 'data', x: data.map((p) => p[0]), y: data.map((p) => p[1]), colour: tk.tab0 },
            { name: 'planted outliers', x: planted.map((p) => p[0]), y: planted.map((p) => p[1]), colour: tk.tab1 },
            ...(top.length > 0
              ? [
                  {
                    name: `top ${PLANTED.size} scores`,
                    x: top.map((i) => pts[i][0]),
                    y: top.map((i) => pts[i][1]),
                    colour: tk.fg,
                    symbol: 'diamond',
                    size: 14,
                  },
                ]
              : []),
            {
              x: [state.px],
              y: [state.py],
              labels: ['probe'],
              symbol: 'none',
              labelOffset: [6, -12] as const,
              labelColour: tk.fg,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'x₁', limits: [X[0], X[X.length - 1]] },
          y: { label: 'x₂', limits: [Y[0], Y[Y.length - 1]] },
        },
      )
    },
    [surface, top, state.px, state.py, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Global distance against local density"
      caption="A tight cluster at the origin, a diffuse cluster to the upper right and three planted outliers (two just outside the tight cluster, one far from both). The shading is the score a new point would get at each place; darker is more anomalous. Ink diamonds mark the three training points with the highest scores. Drag the probe point to read its scores. Both k-NN distances darken the diffuse cluster's fringe and miss the two local outliers for every k; LOF stays near 1 inside both clusters and ranks all three planted points first for every k from 3 to 37."
      controls={
        <>
          <Choice label="score" value={state.score} options={SCORE_OPTIONS} onChange={(v) => set({ score: v })} />
          <NumberField
            label="neighbours k"
            value={state.k}
            onChange={(v) => set({ k: v })}
            min={2}
            max={40}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'planted outliers in the top 3', value: `${hits} of ${PLANTED.size}` },
        { label: 'probe k-th neighbour distance', value: formatNumber(probeScore.knn[0]) },
        { label: 'probe mean neighbour distance', value: formatNumber(probeScore.knnMean[0]) },
        { label: 'probe LOF', value: formatNumber(probeScore.lof[0]) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 420}
        build={build}
        overlay={
          <DraggablePoints
            points={[probe]}
            labels={['probe']}
            colour={tk.tab2}
            constrain={PROBE}
            onChange={(p) => {
              const q = p[0]
              if (q) set({ px: q[0], py: q[1] })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
