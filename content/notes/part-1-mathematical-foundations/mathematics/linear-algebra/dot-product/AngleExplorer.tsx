import { useCallback, useMemo, useState } from 'react'
import type { Point2 } from 'omai-engine/numerics/geometry'
import { linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, type Curve, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { chain, DraggablePoints, FigureFrame, inBox, onGrid, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const R = 4
const keep = chain(onGrid(0.05), inBox([-R, R], [-R, R]))

/** The dot product of two draggable vectors, with the angle between them and the shadow of y on the line of x. */
export function AngleExplorer() {
  const [[x, y], setVectors] = useState<Point2[]>([
    [3, 1],
    [1.5, 2.5],
  ])
  const t = useTokens()

  const r = useMemo(() => {
    const dot = x[0] * y[0] + x[1] * y[1]
    const nx = Math.hypot(...x)
    const ny = Math.hypot(...y)
    const ok = nx > 1e-9 && ny > 1e-9
    const cos = ok ? dot / (nx * ny) : NaN
    const theta = ok ? Math.acos(Math.min(1, Math.max(-1, cos))) : NaN
    const curves: Curve[] = []
    if (ok) {
      // Foot of the perpendicular from y onto the line through x.
      const foot: Point2 = [(dot / (nx * nx)) * x[0], (dot / (nx * nx)) * x[1]]
      curves.push(
        {
          name: 'line through x',
          x: [(-2 * R * x[0]) / nx, (2 * R * x[0]) / nx],
          y: [(-2 * R * x[1]) / nx, (2 * R * x[1]) / nx],
          colour: t.tab0,
          dash: 'dashed',
        },
        { name: 'shadow of y, ‖y‖ cos θ', x: [0, foot[0]], y: [0, foot[1]], colour: t.tab1 },
        { name: 'perpendicular', x: [foot[0], y[0]], y: [foot[1], y[1]], colour: t.tab1, dash: 'dashed' },
      )
      // The angle as a small arc, turning from x towards y the short way.
      const a = Math.atan2(x[1], x[0])
      const cross = x[0] * y[1] - x[1] * y[0]
      const ts = toFlat(linspace(0, theta, 40))
      const arc = Math.min(0.6, 0.35 * Math.min(nx, ny))
      curves.push({
        name: 'angle θ',
        x: ts.map((s) => arc * Math.cos(a + Math.sign(cross || 1) * s)),
        y: ts.map((s) => arc * Math.sin(a + Math.sign(cross || 1) * s)),
        colour: t.tab2,
      })
    }
    return { dot, nx, ny, cos, theta, curves }
  }, [x, y, t])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(r.curves),
          vectorField(
            [
              { from: [0, 0], to: x, magnitude: 1 },
              { from: [0, 0], to: y, magnitude: 1 },
            ],
            { colour: t.fg, head: 10, width: 2 },
          ),
          points([{ x: [x[0], y[0]], y: [x[1], y[1]], labels: ['x', 'y'], symbol: 'none', labelOffset: [6, -10] }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: [-R, R] },
          y: { label: 'x₂', limits: [-R, R] },
        },
      ),
    [r, x, y, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Alignment, length and angle"
      caption="Drag the tips of $x$ and $y$. The solid segment along the dashed line is the shadow of $y$ on the line through $x$; its signed length is $\|y\| \cos\theta$, and the dot product is that length times $\|x\|$. At a right angle the shadow vanishes and the dot product is 0. Past a right angle the shadow points backwards and the dot product turns negative. Cosine similarity stays the same when either vector is stretched."
      readouts={[
        { label: 'xᵀy', value: formatNumber(r.dot) },
        { label: '‖x‖', value: formatNumber(r.nx) },
        { label: '‖y‖', value: formatNumber(r.ny) },
        { label: 'cos θ', value: Number.isFinite(r.cos) ? formatNumber(r.cos) : 'undefined' },
        { label: 'θ', value: Number.isFinite(r.theta) ? `${formatNumber((r.theta * 180) / Math.PI)}°` : 'undefined' },
      ]}
    >
      {/* Equal-aspect charts take their height from their width; keep square plots a readable size. */}
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[x, y]}
              onChange={(p) => setVectors(p.slice(0, 2))}
              constrain={keep}
              colour={t.tab3}
              labels={['x', 'y']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
