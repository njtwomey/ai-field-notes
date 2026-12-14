import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, inBox, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { FORRESTER_MIN, FORRESTER_X_MIN, forresterCurve } from '../../_shared/forrester'

/** The Forrester function, rescaled from [0, 1] to the box's first coordinate on [−1, 1]. */
const f = (x1: readonly number[]) => forresterCurve(x1.map((v) => (v + 1) / 2))
/** The minimiser of f in box coordinates, 2 × 0.7572 − 1, and the minimum value. */
const X_STAR = 2 * FORRESTER_X_MIN - 1
const F_MIN = FORRESTER_MIN
/** The embedded coordinate y runs over Y = [−√d, √d] with d = 1. */
const Y_POINTS = 201
const MAP_POINTS = 81
const clip = (v: number) => Math.max(-1, Math.min(1, v))
const MAP_AXIS = Array.from({ length: MAP_POINTS }, (_, i) => -1 + (2 * i) / (MAP_POINTS - 1))
const MAP_ROW = f(MAP_AXIS)
const MAP = heatmap(
  MAP_AXIS.map(() => MAP_ROW),
  { x: MAP_AXIS, y: MAP_AXIS, ramp: palette.sequential, label: 'f(x)', opacity: 0.75 },
)
const TIP = inBox([-2, 2], [-2, 2])

/**
 * Random embedding Bayesian optimisation's picture in two dimensions (Wang et al., 2016): f depends on x₁ only, the
 * embedding is the line x = A y through the origin, and points of the line outside the box are projected onto it.
 */
export function RandomEmbedding() {
  const t = useTokens()
  const { values, set } = useParams({ a1: 0.9, a2: 1.2 })
  const { a1, a2 } = values

  const line = useMemo(() => {
    const y = Array.from({ length: Y_POINTS }, (_, i) => -1 + (2 * i) / (Y_POINTS - 1))
    const projected = y.map((v) => [clip(a1 * v), clip(a2 * v)] as const)
    const g = f(projected.map(([x1]) => x1))
    const best = g.reduce((arg, v, i) => (v < g[arg] ? i : arg), 0)
    return { y, projected, g, best }
  }, [a1, a2])

  const tip = line.projected[line.best]
  const buildBox = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          MAP,
          lines([
            { name: 'the box', x: [-1, 1, 1, -1, -1], y: [-1, -1, 1, 1, -1], colour: t.muted, width: 1, opacity: 0.7 },
            { name: 'minimisers of f', x: [X_STAR, X_STAR], y: [-1, 1], colour: t.fg, width: 2, dash: 'dashed' },
            { name: 'A y, y in Y', x: [-a1, a1], y: [-a2, a2], colour: t.muted, width: 1, opacity: 0.7 },
            {
              name: 'projected onto the box',
              x: line.projected.map((p) => p[0]),
              y: line.projected.map((p) => p[1]),
              colour: t.tab1,
              width: 2,
            },
            { name: 'A', x: [0, a1], y: [0, a2], colour: t.tab1, width: 2 },
          ]),
          points([{ name: 'best point of the embedding', x: [tip[0]], y: [tip[1]], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          title: 'the box and the embedding',
          aspect: 'equal',
          x: { label: 'x₁ (matters)', limits: [-2, 2] },
          y: { label: 'x₂ (does not matter)', limits: [-2, 2] },
        },
      ),
    [a1, a2, line, tip, t],
  )
  const buildSearched = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'global minimum',
              x: [-1, 1],
              y: [F_MIN, F_MIN],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: 'g(y)', x: line.y, y: line.g, colour: t.tab1, width: 2 },
          ]),
          points([{ name: 'minimum of g', x: [line.y[line.best]], y: [line.g[line.best]], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          title: 'the function searched',
          x: { label: 'embedded coordinate y', limits: [-1, 1] },
          y: { label: 'g(y) = f(p(A y))', limits: [-7, 16] },
        },
      ),
    [line, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A random line through a box whose objective depends on one coordinate"
      caption="Left: $f(x_1, x_2)$ on the box $[-1, 1]^2$, which depends on $x_1$ only (the Forrester function); its minimisers form the ink dashed vertical line. The orange segment from the origin is the embedding matrix $A$, here a single column; drag its tip. The thin grey segment is the set $Ay$ for $y \in Y = [-1, 1]$, and the orange path is that set projected onto the box, the points REMBO actually evaluates; the ink dot is its best point. Right: the one-dimensional function $g(y)$ (orange) that Bayesian optimisation would search, with its minimum marked by an ink dot against the global minimum (grey dashed). The embedding contains a minimiser whenever $|A_1| \ge 0.514$, the $x_1$ of the minimiser; a nearly horizontal or long segment always works, and a nearly vertical one never can."
      readouts={[
        { label: '|A₁|', value: formatNumber(Math.abs(a1)) },
        { label: 'min of g', value: formatNumber(line.g[line.best]) },
        { label: 'global minimum of f', value: formatNumber(F_MIN) },
        { label: 'gap', value: formatNumber(line.g[line.best] - F_MIN) },
        { label: 'at y', value: formatNumber(line.y[line.best]) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildBox}
          overlay={
            <DraggablePoints
              points={[[a1, a2]]}
              constrain={TIP}
              colour={t.tab1}
              labels={['A']}
              onChange={(p) => p[0] && set({ a1: p[0][0], a2: p[0][1] })}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 380} narrowAspect={1} build={buildSearched} />
      </div>
    </FigureFrame>
  )
}
