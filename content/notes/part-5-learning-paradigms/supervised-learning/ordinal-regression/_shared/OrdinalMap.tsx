import { useCallback, useMemo } from 'react'
import { cartesian, contours, heatmap, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { chain, DraggablePoints, inBox, ResponsiveChart, useTokens } from 'omai-render/react'
import { classAxis, classBars, useClassColors, useClassRamp } from './classColor'
import { expectedClass, type Dataset, type Fitted, type Point } from './ordinal'
import { useGrid, type FillMode, type Resolution } from './useOrdinalData'

/** Marker shape by the size of the model's error on a training point (circle, square, triangle). */
const ERROR_GROUPS = ['exact', 'off by one', 'off by two or more']
const ERROR_SYMBOLS = ['circle', 'rect', 'triangle']

type Props = {
  fitted: Fitted
  data: Dataset
  resolution: Resolution
  fill: FillMode
  query: Point
  setQuery: (p: Point) => void
}

/**
 * The shared view of a fitted ordinal model on 2-D data: the muted fill (expected class or decision) on the class
 * colour scale with contours of E[y | x] at k + ½, the training points in their class colours with marker shapes for
 * the model's error, and the class probabilities at a draggable query point.
 */
export function OrdinalMap({ fitted, data: d, resolution, fill, query, setQuery }: Props) {
  const t = useTokens()
  const grid = useGrid(d.range, resolution)
  const colors = useClassColors(d.k)
  const ramp = useClassRamp()

  // Both fills come from one pass over the grid, so switching between them only recolours.
  const { decision, expected, levels } = useMemo(() => {
    const decision = grid.map((y) => grid.map((x) => fitted.predict([x, y]) + 1))
    const expected = grid.map((y) => grid.map((x) => expectedClass(fitted.probs([x, y]))))
    const levels = Array.from({ length: d.k - 1 }, (_, k) => k + 1.5)
    return { decision, expected, levels }
  }, [fitted, grid, d.k])

  const surface = useMemo(
    () => [
      heatmap(fill === 'expectation' ? expected : decision, {
        x: grid,
        y: grid,
        ramp,
        range: [1, d.k],
        opacity: 0.45,
        label: fill === 'expectation' ? 'E[y | x]' : 'predicted class',
      }),
      contours(expected, { x: grid, y: grid, levels, colour: t.fg, width: 1, labels: false }),
    ],
    [fill, expected, decision, grid, ramp, d.k, levels, t.fg],
  )

  // Training points in their class colours; the marker shape is the size of the model's error on the point. One set
  // per class and error group; the sets of a group share its name, so the legend lists each group once.
  const trainSets = useMemo(() => {
    const sets: PointSet[] = []
    const err = d.train.x.map((p, i) => Math.min(Math.abs(fitted.predict(p) - d.train.y[i]), 2))
    for (let g = 0; g < ERROR_GROUPS.length; g++)
      for (let c = 0; c < d.k; c++) {
        const idx = d.train.y.flatMap((y, i) => (y === c && err[i] === g ? [i] : []))
        if (idx.length === 0) continue
        sets.push({
          name: ERROR_GROUPS[g],
          x: idx.map((i) => d.train.x[i][0]),
          y: idx.map((i) => d.train.x[i][1]),
          colour: colors[c],
          symbol: ERROR_SYMBOLS[g],
        })
      }
    return sets
  }, [d, fitted, colors])

  const probs = fitted.probs(query)
  const lowest = Math.min(0, ...probs)

  const [lo, hi] = d.range
  const buildMap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...surface,
          ...(trainSets.length ? [points(trainSets)] : []),
          points([
            { x: [query[0]], y: [query[1]], symbol: 'none', labels: ['x'], labelOffset: [8, -10], labelColour: t.fg },
          ]),
        ],
        { figure: fig, x: { label: 'x₁', limits: [lo, hi] }, y: { label: 'x₂', limits: [lo, hi] } },
      ),
    [surface, trainSets, query, lo, hi, t.fg],
  )
  const buildBars = useCallback(
    (fig: Figure) =>
      cartesian([classBars(probs, colors, 'P(y = k | x)')], {
        figure: fig,
        legend: false,
        x: classAxis('class k', d.k),
        y: { label: 'probability', limits: [lowest < 0 ? Math.floor(lowest * 10) / 10 : 0, 1] },
      }),
    [probs, colors, d.k, lowest],
  )
  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-[3fr_2fr]">
      <div role="img" aria-label="Expected or predicted class over the input plane, with contours and training points">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 400}
          narrowAspect={430 / 400}
          build={buildMap}
          overlay={
            <DraggablePoints
              points={[query]}
              labels={['x']}
              colour={t.tab0}
              constrain={chain(inBox([lo, hi], [lo, hi]))}
              onChange={(p) => {
                const q = p[0]
                if (q) setQuery([q[0], q[1]])
              }}
            />
          }
        />
      </div>
      <div role="img" aria-label="Class probabilities at the query point">
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={290 / 300} build={buildBars} />
      </div>
    </div>
  )
}
