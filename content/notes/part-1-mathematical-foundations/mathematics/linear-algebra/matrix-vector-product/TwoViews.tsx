import { useCallback, useMemo, useState } from 'react'
import type { Point2 } from 'omai-engine/numerics/geometry'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { chain, DraggablePoints, FigureFrame, inBox, onGrid, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Vec = [number, number]
const R = 4
const keep = chain(onGrid(0.05), inBox([-R, R], [-R, R]))
const f = formatNumber

/** A x built as x₁ c₁ + x₂ c₂ (the column view), with the row view's dot products in the readout. */
export function TwoViews() {
  const [[c1, c2, x], setPoints] = useState<Vec[]>([
    [1.5, 0.5],
    [-0.5, 1],
    [1.5, 1.5],
  ])
  const tk = useTokens()

  const r = useMemo(() => {
    const first: Vec = [x[0] * c1[0], x[0] * c1[1]]
    const ax: Vec = [first[0] + x[1] * c2[0], first[1] + x[1] * c2[1]]
    // Rows of A = [c₁ c₂] are (c₁[0], c₂[0]) and (c₁[1], c₂[1]).
    const rows: [Vec, Vec] = [
      [c1[0], c2[0]],
      [c1[1], c2[1]],
    ]
    return { first, ax, rows }
  }, [c1, c2, x])

  const [row1, row2] = r.rows

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'x', x: [x[0]], y: [x[1]], colour: tk.tab0 }]),
          lines([
            {
              name: 'x₁ c₁, then + x₂ c₂',
              x: [0, r.first[0], r.ax[0]],
              y: [0, r.first[1], r.ax[1]],
              colour: tk.tab1,
              dash: 'dashed',
            },
          ]),
          points([{ name: 'A x', x: [r.ax[0]], y: [r.ax[1]], colour: tk.fg, size: 10 }]),
          vectorField(
            [
              { from: [0, 0], to: c1, magnitude: 1 },
              { from: [0, 0], to: c2, magnitude: 1 },
            ],
            { colour: tk.fg, head: 10, width: 2 },
          ),
          points([
            {
              x: [c1[0], c2[0], x[0]],
              y: [c1[1], c2[1], x[1]],
              labels: ['c₁', 'c₂', 'x'],
              symbol: 'none',
              labelOffset: [6, -10],
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'first coordinate', limits: [-R, R] },
          y: { label: 'second coordinate', limits: [-R, R] },
        },
      ),
    [r, c1, c2, x, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Two readings of $Ax$"
      caption="The arrows are the columns $c_1$ and $c_2$ of a $2 \times 2$ matrix $A$. Drag their tips (the green handles), and drag the point $x$. The dashed route builds $Ax$ in the column view: go $x_1$ times along $c_1$, then $x_2$ times along $c_2$. The readout computes the same point in the row view, one dot product per row. Both give the same answer for every $A$ and $x$."
      readouts={[
        { label: 'A', value: `[[${f(row1[0])}, ${f(row1[1])}], [${f(row2[0])}, ${f(row2[1])}]]` },
        { label: 'x', value: `(${f(x[0])}, ${f(x[1])})` },
        { label: 'row 1 · x', value: f(row1[0] * x[0] + row1[1] * x[1]) },
        { label: 'row 2 · x', value: f(row2[0] * x[0] + row2[1] * x[1]) },
        { label: 'A x', value: `(${f(r.ax[0])}, ${f(r.ax[1])})` },
      ]}
    >
      {/* Equal-aspect charts take their height from their width; keep square plots a readable size. */}
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[c1, c2, x] as Point2[]}
              onChange={(p) => setPoints(p.slice(0, 3) as Vec[])}
              constrain={keep}
              colour={(i) => (i === 2 ? tk.tab0 : tk.tab2)}
              labels={['c₁', 'c₂', 'x']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
