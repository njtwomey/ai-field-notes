import { useCallback, useMemo, useState } from 'react'
import type { Point2 } from 'omai-engine/numerics/geometry'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onCircle,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Vec = [number, number]
const R = 4
const keepX = chain(onGrid(0.1), inBox([-R, R], [-R, R]))
const onUnitCircle = onCircle([0, 0], 1)

/** Projection of a point onto a line through the origin. Drag the point x, or the tip of u to turn the line. */
export function ProjectionExplorer() {
  const { values: state, set } = useParams({ direction: 25 })
  const angle = state.direction
  const [x, setX] = useState<Vec>([1, 3])
  const tk = useTokens()

  const r = useMemo(() => {
    const t = (angle * Math.PI) / 180
    const u: Vec = [Math.cos(t), Math.sin(t)]
    const c = u[0] * x[0] + u[1] * x[1]
    const p: Vec = [c * u[0], c * u[1]]
    const res: Vec = [x[0] - p[0], x[1] - p[1]]
    return { u, c, p, res }
  }, [angle, x])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'line spanned by u', x: [-R * r.u[0], R * r.u[0]], y: [-R * r.u[1], R * r.u[1]], colour: tk.tab0 },
            { name: 'residual x − p', x: [r.p[0], x[0]], y: [r.p[1], x[1]], colour: tk.tab1, dash: 'dashed' },
          ]),
          points([
            { name: 'x', x: [x[0]], y: [x[1]], colour: tk.tab1 },
            { name: 'projection p', x: [r.p[0]], y: [r.p[1]], colour: tk.fg, size: 10 },
          ]),
          vectorField([{ from: [0, 0], to: r.u, magnitude: 1 }], { colour: tk.fg, head: 10, width: 2 }),
          points([{ x: [x[0], r.u[0]], y: [x[1], r.u[1]], labels: ['x', 'u'], symbol: 'none', labelOffset: [6, -10] }]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: [-R, R] }, y: { label: 'x₂', limits: [-R, R] } },
      ),
    [r, x, tk],
  )

  const dot = r.u[0] * r.res[0] + r.u[1] * r.res[1]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The closest point on a line"
      controls={
        <NumberField
          label="direction of u (degrees)"
          value={state.direction}
          onChange={(direction) => set({ direction })}
          min={0}
          max={180}
          step={1}
        />
      }
      caption="Drag the point $x$ to move it. Drag the green handle at the tip of the arrow $u$, or use the slider, to turn the line. The projection $p$ is the point on the line closest to $x$. The residual $x - p$ always meets the line at a right angle, so its dot product with $u$ is zero."
      readouts={[
        { label: 'coefficient uᵀx', value: formatNumber(r.c) },
        { label: 'p', value: `(${formatNumber(r.p[0])}, ${formatNumber(r.p[1])})` },
        { label: '‖x − p‖', value: formatNumber(Math.hypot(...r.res)) },
        { label: 'uᵀ(x − p)', value: formatNumber(Math.abs(dot) < 1e-12 ? 0 : dot) },
      ]}
    >
      {/* Equal-aspect charts take their height from their width; keep square plots a readable size. */}
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[x, r.u] as Point2[]}
              onChange={([p, [a, b]]) => {
                setX([p[0], p[1]])
                set({ direction: Math.round(((((Math.atan2(b, a) * 180) / Math.PI) % 180) + 180) % 180) })
              }}
              constrainEach={(i) => (i === 0 ? keepX : onUnitCircle)}
              colour={(i) => (i === 0 ? tk.tab1 : tk.tab2)}
              labels={['x', 'u']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
