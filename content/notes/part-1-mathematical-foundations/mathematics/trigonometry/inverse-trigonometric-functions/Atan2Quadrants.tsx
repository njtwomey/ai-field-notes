import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { arc, toDegrees } from '../_shared/geometry'

const R = 3
const LABELS = [
  { at: [2, 2] as const, text: 'I' },
  { at: [-2, 2] as const, text: 'II' },
  { at: [-2, -2] as const, text: 'III' },
  { at: [2, -2] as const, text: 'IV' },
]
const deg = (a: number) => (Number.isFinite(a) ? `${formatNumber(toDegrees(a))}°` : 'undefined')
const POINT_RULE = chain(onGrid(0.05), inBox([-R, R], [-R, R]))

/** The quadrant of (x, y), or the axis it lies on. */
function quadrant(x: number, y: number): string {
  if (x === 0 && y === 0) return 'origin'
  if (x === 0) return y > 0 ? 'positive y-axis' : 'negative y-axis'
  if (y === 0) return x > 0 ? 'positive x-axis' : 'negative x-axis'
  if (x > 0) return y > 0 ? 'I' : 'IV'
  return y > 0 ? 'II' : 'III'
}

/**
 * arctan(y/x) sees only the ratio, so it cannot tell (x, y) from (−x, −y) and always answers in the right half-plane.
 * atan2(y, x) uses both signs and returns the direction of the point in (−π, π].
 */
export function Atan2Quadrants() {
  const { values, set } = useParams({ x: -2, y: 1.5 })
  const { x, y } = values
  const tokens = useTokens()

  const g = useMemo(() => {
    const a2 = Math.atan2(y, x)
    const a1 = x !== 0 ? Math.atan(y / x) : NaN
    const r = Math.hypot(x, y)
    const sweep = arc(0.6, 0, a2, 64)
    return { a1, a2, r, sweep }
  }, [x, y])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              x: LABELS.map((q) => q.at[0]),
              y: LABELS.map((q) => q.at[1]),
              labels: LABELS.map((q) => q.text),
              labelPosition: 'inside',
              labelColour: tokens.muted,
              symbol: 'none',
            },
          ]),
          lines([
            { name: 'atan2(y, x)', x: g.sweep.x, y: g.sweep.y, colour: tokens.tab0, width: 3 },
            ...(Number.isFinite(g.a1)
              ? [
                  {
                    name: 'arctan(y/x)',
                    x: [0, 2.6 * Math.cos(g.a1)],
                    y: [0, 2.6 * Math.sin(g.a1)],
                    colour: tokens.tab1,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
          ]),
          ...(x === 0 && y === 0
            ? []
            : [vectorField([{ from: [0, 0], to: [x, y], magnitude: 1 }], { colour: tokens.fg, width: 2, head: 10 })]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'x', limits: [-R, R] },
          y: { label: 'y', limits: [-R, R] },
        },
      ),
    [g, x, y, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Why atan2 needs both coordinates"
      caption="Drag the point $(x, y)$. The ink arrow points to it and the blue arc sweeps its angle $\operatorname{atan2}(y, x)$, measured from the positive $x$-axis, anticlockwise positive, in $(-180^\circ, 180^\circ]$. The dashed orange ray is the direction $\arctan(y/x)$. In quadrants I and IV the two agree. In quadrants II and III the ratio $y/x$ is the same as for the opposite point $(-x, -y)$, and arctan returns the direction of that opposite point, off by $180^\circ$. On the $y$-axis the ratio is undefined, but atan2 returns $\pm 90^\circ$."
      readouts={[
        { label: 'quadrant', value: quadrant(x, y) },
        { label: 'r = √(x² + y²)', value: formatNumber(g.r) },
        { label: 'y / x', value: x !== 0 ? formatNumber(y / x) : 'undefined' },
        { label: 'arctan(y/x)', value: deg(g.a1) },
        { label: 'atan2(y, x)', value: x === 0 && y === 0 ? '0° by convention' : deg(g.a2) },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[x, y]]}
              labels={['(x, y)']}
              colour={tokens.tab2}
              constrain={POINT_RULE}
              onChange={(pts) => {
                const q = pts[0]
                if (q !== undefined) set({ x: Number(q[0].toFixed(2)), y: Number(q[1].toFixed(2)) })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
