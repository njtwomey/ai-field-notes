import { useCallback, useMemo } from 'react'
import { cartesian, lines, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  onGrid,
  Readouts,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { circumcentre, orient } from 'omai-engine/numerics/geometry'
import { arc, circle, polygon, tags, toDegrees, type Vec } from '../_shared/geometry'

const R = 4
const RULE = chain(onGrid(0.05), inBox([-R, R], [-R, R]))
const round = (v: number) => Number(v.toFixed(2))
const dist = (p: Vec, q: Vec) => Math.hypot(p[0] - q[0], p[1] - q[1])

/** The interior angle at p between the rays to q and r, by atan2 of the cross and dot products. */
function angleAt(p: Vec, q: Vec, r: Vec): number {
  const u = [q[0] - p[0], q[1] - p[1]] as const
  const v = [r[0] - p[0], r[1] - p[1]] as const
  return Math.abs(Math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1]))
}

/** A small arc at p marking the interior angle between the rays to q and r. */
function angleArc(p: Vec, q: Vec, r: Vec, radius: number) {
  const a = Math.atan2(q[1] - p[1], q[0] - p[0])
  let b = Math.atan2(r[1] - p[1], r[0] - p[0])
  // Turn the short way round.
  if (b - a > Math.PI) b -= 2 * Math.PI
  if (a - b > Math.PI) b += 2 * Math.PI
  return arc(radius, a, b, 32, p)
}

/**
 * A triangle with draggable vertices A, B and C, and the sides a, b, c opposite them. The readouts check the law of
 * cosines at C and the law of sines, whose common ratio is the diameter of the circumscribed circle (dashed).
 */
export function TriangleLaws() {
  const { values, set } = useParams({ ax: -2.5, ay: -1.5, bx: 2.5, by: -1.5, cx: -0.5, cy: 2 })
  const tokens = useTokens()
  const A: Vec = useMemo(() => [values.ax, values.ay], [values.ax, values.ay])
  const B: Vec = useMemo(() => [values.bx, values.by], [values.bx, values.by])
  const C: Vec = useMemo(() => [values.cx, values.cy], [values.cx, values.cy])

  const t = useMemo(() => {
    const a = dist(B, C)
    const b = dist(C, A)
    const c = dist(A, B)
    const angA = angleAt(A, B, C)
    const angB = angleAt(B, C, A)
    const angC = angleAt(C, A, B)
    // Collinear vertices have no circumscribed circle.
    const o = Math.abs(orient(A, B, C)) < 2e-9 ? null : circumcentre(A, B, C)
    const centre: Vec | null = o === null ? null : [o[0], o[1]]
    const radius = centre ? dist(centre, A) : NaN
    const ring = centre && radius < 50 ? circle(radius, centre) : null
    const arcs = [angleArc(A, B, C, 0.45), angleArc(B, C, A, 0.45), angleArc(C, A, B, 0.45)]
    const mid = (p: Vec, q: Vec): Vec => [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2]
    const labels = {
      at: [mid(B, C), mid(C, A), mid(A, B)],
      text: [`a = ${formatNumber(a)}`, `b = ${formatNumber(b)}`, `c = ${formatNumber(c)}`],
    }
    return { a, b, c, angA, angB, angC, radius, ring, arcs, labels }
  }, [A, B, C])

  const degenerate = !Number.isFinite(t.radius)
  const ratio = (side: number, ang: number) => (Math.sin(ang) > 1e-9 ? formatNumber(side / Math.sin(ang)) : '–')

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          polygons([{ ...polygon([A, B, C], tokens.tab0, 0.12), name: 'triangle' }]),
          lines([
            ...(t.ring
              ? [
                  {
                    name: 'circumscribed circle',
                    x: t.ring.x,
                    y: t.ring.y,
                    colour: tokens.muted,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            { name: 'triangle', x: [A[0], B[0], C[0], A[0]], y: [A[1], B[1], C[1], A[1]], colour: tokens.fg },
            { name: 'angle A', x: t.arcs[0]?.x ?? [], y: t.arcs[0]?.y ?? [], colour: tokens.tab0 },
            { name: 'angle B', x: t.arcs[1]?.x ?? [], y: t.arcs[1]?.y ?? [], colour: tokens.tab1 },
            { name: 'angle C', x: t.arcs[2]?.x ?? [], y: t.arcs[2]?.y ?? [], colour: tokens.tab2 },
          ]),
          tags(t.labels.at, t.labels.text, tokens.muted),
          tags([A, B, C], ['A', 'B', 'C'], tokens.fg),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'x', limits: [-R, R] },
          y: { label: 'y', limits: [-R, R] },
        },
      ),
    [A, B, C, t, tokens],
  )

  const groups = [
    {
      title: 'triangle',
      items: [
        { label: 'A', value: `${formatNumber(toDegrees(t.angA))}°` },
        { label: 'B', value: `${formatNumber(toDegrees(t.angB))}°` },
        { label: 'C', value: `${formatNumber(toDegrees(t.angC))}°` },
        { label: 'A + B + C', value: `${formatNumber(toDegrees(t.angA + t.angB + t.angC))}°` },
      ],
    },
    {
      title: 'law of cosines at C',
      items: [
        { label: 'c²', value: formatNumber(t.c * t.c) },
        { label: 'a² + b²', value: formatNumber(t.a * t.a + t.b * t.b) },
        { label: '− 2ab cos C', value: formatNumber(-2 * t.a * t.b * Math.cos(t.angC)) },
      ],
    },
    {
      title: 'law of sines',
      items: [
        { label: 'a / sin A', value: ratio(t.a, t.angA) },
        { label: 'b / sin B', value: ratio(t.b, t.angB) },
        { label: 'c / sin C', value: ratio(t.c, t.angC) },
        { label: '2R', value: degenerate ? 'unbounded' : formatNumber(2 * t.radius) },
      ],
    },
  ]

  const vertex = (label: string, at: Vec, colour: string, move: (q: Vec) => void) => (
    <DraggablePoints
      points={[at]}
      labels={[label]}
      colour={colour}
      constrain={RULE}
      onChange={(pts) => {
        const p = pts[0]
        if (p !== undefined) move([round(p[0]), round(p[1])])
      }}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The laws of cosines and sines"
      caption="Drag the vertices $A$, $B$ and $C$. Side $a$ is opposite $A$, $b$ opposite $B$ and $c$ opposite $C$. The second group of readouts checks the law of cosines at $C$: $c^2$ equals $a^2 + b^2 - 2ab\cos C$ for every triangle, and the correction $-2ab\cos C$ is zero when $C$ is a right angle, negative when $C$ is acute and positive when $C$ is obtuse. The third group checks the law of sines: the three ratios of a side to the sine of its opposite angle agree, and their common value is $2R$, the diameter of the dashed circumscribed circle. Push $C$ towards the line $AB$ and the circle grows without bound as the triangle flattens."
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <>
              {vertex('A', A, tokens.tab0, ([x, y]) => set({ ax: x, ay: y }))}
              {vertex('B', B, tokens.tab1, ([x, y]) => set({ bx: x, by: y }))}
              {vertex('C', C, tokens.tab2, ([x, y]) => set({ cx: x, cy: y }))}
            </>
          }
        />
      </div>
      <div className="mt-3 grid gap-3 sm:grid-cols-3">
        {groups.map((group) => (
          <div key={group.title}>
            <p className="mb-1 text-xs font-medium text-muted-foreground">{group.title}</p>
            <Readouts items={group.items} />
          </div>
        ))}
      </div>
    </FigureFrame>
  )
}
