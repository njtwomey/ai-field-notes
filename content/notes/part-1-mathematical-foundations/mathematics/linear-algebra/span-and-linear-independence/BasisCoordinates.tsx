import { useCallback, useMemo, useState } from 'react'
import type { Point2 } from 'omai-engine/numerics/geometry'
import { det, solve } from 'omai-engine/numerics/linalg'
import { item, toFlat } from 'omai-engine/tensor'
import { cartesian, type Curve, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { chain, DraggablePoints, FigureFrame, inBox, onGrid, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Vec = [number, number]
const R = 4
/** Grid lines are drawn for coordinates −N … N along each basis vector. */
const N = 8
const keep = chain(onGrid(0.05), inBox([-R, R], [-R, R]))

/** Coordinates of b in the basis v₁, v₂, with the skewed grid of integer combinations. */
export function BasisCoordinates() {
  const [[v1, v2, b], setPoints] = useState<Vec[]>([
    [1.5, 0.5],
    [0.5, 1.2],
    [2.5, 3],
  ])
  const tk = useTokens()

  const r = useMemo(() => {
    // The basis vectors as the columns of V; coordinates solve V c = b.
    const V = [
      [v1[0], v2[0]],
      [v1[1], v2[1]],
    ]
    // A basis only if |det V| is not tiny; otherwise the two vectors span a line.
    const detV = item(det(V))
    const independent = Math.abs(detV) > 1e-3
    const c: Vec | undefined = independent ? (toFlat(solve(V, b)) as Vec) : undefined
    // The grid as one curve, its segments separated by gaps.
    const grid = { x: [] as number[], y: [] as number[] }
    const segment = (from: Vec, to: Vec) => {
      grid.x.push(from[0], to[0], NaN)
      grid.y.push(from[1], to[1], NaN)
    }
    if (independent) {
      for (let i = -N; i <= N; i++) {
        segment([i * v1[0] - N * v2[0], i * v1[1] - N * v2[1]], [i * v1[0] + N * v2[0], i * v1[1] + N * v2[1]])
        segment([i * v2[0] - N * v1[0], i * v2[1] - N * v1[1]], [i * v2[0] + N * v1[0], i * v2[1] + N * v1[1]])
      }
    }
    const curves: Curve[] = []
    if (c) {
      // The route to b: c₁ v₁ along the first basis vector, then c₂ v₂.
      const corner: Vec = [c[0] * v1[0], c[0] * v1[1]]
      curves.push({
        name: 'c₁ v₁ + c₂ v₂',
        x: [0, corner[0], b[0]],
        y: [0, corner[1], b[1]],
        colour: tk.tab2,
        dash: 'dashed',
      })
    } else {
      // Dependent vectors span only a line (or just the origin).
      const d = Math.hypot(...v1) > 1e-9 ? v1 : v2
      const n = Math.hypot(...d) || 1
      curves.push({
        name: 'span',
        x: [(-3 * R * d[0]) / n, (3 * R * d[0]) / n],
        y: [(-3 * R * d[1]) / n, (3 * R * d[1]) / n],
        colour: tk.tab0,
      })
    }
    return { det: detV, c, grid, curves }
  }, [v1, v2, b, tk])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ ...r.grid, colour: tk.muted, width: 1, opacity: 0.6 }]),
          lines(r.curves),
          vectorField(
            [
              { from: [0, 0], to: v1, magnitude: 1 },
              { from: [0, 0], to: v2, magnitude: 1 },
            ],
            { colour: tk.fg, head: 10, width: 2 },
          ),
          points([{ name: 'b', x: [b[0]], y: [b[1]], colour: tk.tab2 }]),
          points([
            {
              x: [v1[0], v2[0], b[0]],
              y: [v1[1], v2[1], b[1]],
              labels: ['v₁', 'v₂', 'b'],
              symbol: 'none',
              labelOffset: [6, -10],
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: [-R, R] }, y: { label: 'x₂', limits: [-R, R] } },
      ),
    [r, v1, v2, b, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Coordinates in a basis"
      caption="Drag the tips of $v_1$ and $v_2$ (the orange handles), and the point $b$. The grey grid marks the integer combinations of $v_1$ and $v_2$. The dashed route reaches $b$ by going $c_1$ times along $v_1$, then $c_2$ times along $v_2$; $(c_1, c_2)$ are the coordinates of $b$ in this basis. Line the two vectors up and the grid collapses: the vectors become dependent, their span shrinks to a line, and most points $b$ can no longer be reached."
      readouts={[
        { label: 'c₁', value: r.c ? formatNumber(r.c[0]) : 'none' },
        { label: 'c₂', value: r.c ? formatNumber(r.c[1]) : 'none' },
        { label: 'det [v₁ v₂]', value: formatNumber(r.det) },
        { label: 'span', value: r.c ? 'the plane' : 'a line' },
      ]}
    >
      {/* Equal-aspect charts take their height from their width; keep square plots a readable size. */}
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[v1, v2, b] as Point2[]}
              onChange={(p) => setPoints(p.slice(0, 3) as Vec[])}
              constrain={keep}
              colour={(i) => (i === 2 ? tk.tab2 : tk.tab1)}
              labels={['v₁', 'v₂', 'b']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
