import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import type { Vec2 } from '../_shared/splines'

const START: Vec2[] = [
  [1.5, 1],
  [2, 4.8],
  [5, 5.4],
  [5.4, 2.6],
  [8.6, 4.6],
  [8.4, 0.8],
]
const X: [number, number] = [0, 10]
const Y: [number, number] = [0, 6]

/** One round of Chaikin's corner cutting on a closed polygon: each edge gives its 1/4 and 3/4 points. */
function chaikin(P: Vec2[]): Vec2[] {
  return P.flatMap((p, i) => {
    const q = P[(i + 1) % P.length]
    return [
      [0.75 * p[0] + 0.25 * q[0], 0.75 * p[1] + 0.25 * q[1]],
      [0.25 * p[0] + 0.75 * q[0], 0.25 * p[1] + 0.75 * q[1]],
    ] as Vec2[]
  })
}

/** The closed uniform quadratic B-spline with control points P, sampled per span. */
function quadraticLimit(P: Vec2[], perSpan = 40): Vec2[] {
  const n = P.length
  const out: Vec2[] = []
  for (let i = 0; i < n; i++) {
    const [a, b, c] = [P[i], P[(i + 1) % n], P[(i + 2) % n]]
    for (let k = 0; k < perSpan; k++) {
      const s = k / perSpan
      const w = [0.5 * (1 - s) ** 2, 0.5 + s - s * s, 0.5 * s * s]
      out.push([w[0] * a[0] + w[1] * b[0] + w[2] * c[0], w[0] * a[1] + w[1] * b[1] + w[2] * c[1]])
    }
  }
  return out
}

function segmentDistance(q: Vec2, a: Vec2, b: Vec2): number {
  const dx = b[0] - a[0]
  const dy = b[1] - a[1]
  const s = Math.min(1, Math.max(0, ((q[0] - a[0]) * dx + (q[1] - a[1]) * dy) / (dx * dx + dy * dy || 1)))
  return Math.hypot(q[0] - a[0] - s * dx, q[1] - a[1] - s * dy)
}

const closeLoop = (P: Vec2[]): Vec2[] => [...P, P[0]]

const IN_VIEW = inBox(X, Y)

/** Chaikin subdivision of a draggable closed polygon, converging to a uniform quadratic B-spline. */
export function ChaikinSubdivision() {
  const [points, setPoints] = useState<Vec2[]>(START)
  const { values, set } = useParams({ rounds: 2, limit: true as boolean })
  const { rounds, limit } = values
  const tokens = useTokens()

  const r = useMemo(() => {
    let refined = points
    for (let k = 0; k < rounds; k++) refined = chaikin(refined)
    const curve = quadraticLimit(points)
    // Distance from each refined vertex to the limit curve, measured to a fine polyline through it.
    const fine = closeLoop(quadraticLimit(points, 120))
    const gap = Math.max(
      ...refined.map((q) => Math.min(...fine.slice(1).map((b, i) => segmentDistance(q, fine[i] ?? b, b)))),
    )
    return { refined, curve, count: refined.length, gap }
  }, [points, rounds])

  const build = useCallback(
    (fig: Figure) => {
      const poly = closeLoop(points)
      const curves: Curve[] = [
        {
          name: 'control polygon',
          x: poly.map((q) => q[0]),
          y: poly.map((q) => q[1]),
          colour: tokens.muted,
          dash: 'dashed',
        },
      ]
      if (rounds > 0) {
        const refined = closeLoop(r.refined)
        curves.push({
          name: `after ${rounds} round${rounds > 1 ? 's' : ''}`,
          x: refined.map((q) => q[0]),
          y: refined.map((q) => q[1]),
          colour: tokens.tab0,
        })
      }
      if (limit) {
        const curve = closeLoop(r.curve)
        curves.push({
          name: 'quadratic B-spline (limit)',
          x: curve.map((q) => q[0]),
          y: curve.map((q) => q[1]),
          colour: tokens.tab1,
          dash: 'dashed',
        })
      }
      return cartesian([lines(curves)], { figure: fig, aspect: 'equal', x: { limits: X }, y: { limits: Y } })
    },
    [points, r, rounds, limit, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Chaikin's corner cutting"
      caption="Drag the control points. Each round replaces every edge by its points at 1/4 and 3/4, cutting every corner. Step through the rounds: the polygon converges to the uniform quadratic B-spline of the original points (dashed), and the largest gap between polygon vertices and the limit curve falls by about 4 each round."
      controls={
        <>
          <NumberField
            label="Rounds of subdivision"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={0}
            max={6}
            step={1}
            integer
            format={(v) => String(v)}
          />
          <Toggle label="limit curve" value={limit} onChange={(v) => set({ limit: v })} />
        </>
      }
      readouts={[
        { label: 'vertices', value: String(r.count) },
        { label: 'max vertex distance to limit', value: formatNumber(r.gap) },
      ]}
    >
      <ResponsiveChart
        aspect={(X[1] - X[0]) / (Y[1] - Y[0])}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggablePoints
            points={points}
            labels={points.map((_, i) => `control point ${i + 1}`)}
            colour={tokens.tab2}
            constrain={IN_VIEW}
            onChange={(pts) => setPoints(pts.map((p): Vec2 => [p[0], p[1]]))}
          />
        }
      />
    </FigureFrame>
  )
}
