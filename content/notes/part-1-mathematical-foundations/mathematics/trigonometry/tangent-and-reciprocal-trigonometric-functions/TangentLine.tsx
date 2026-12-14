import { useCallback } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { circle, slotColour, tags, TAU, toDegrees, wrapPositive } from '../_shared/geometry'

const R = 2.6
const FAR = 50
const UNIT = circle(1)
const SLOT = { tan: 0, sec: 1, cot: 2, csc: 3 } as const
const fmt = (v: number) => (Number.isFinite(v) && Math.abs(v) < 1e6 ? formatNumber(v) : 'undefined')

/**
 * The six trigonometric functions as lengths. The ray from the origin through the point P at angle θ meets the
 * tangent line x = 1 at height tan θ, at distance sec θ from the origin; it meets the line y = 1 at x = cot θ, at
 * distance csc θ.
 */
export function TangentLine() {
  const { values, set } = useParams({ theta: 0.9, cot: false as boolean })
  const { theta } = values
  const tokens = useTokens()
  const c = Math.cos(theta)
  const s = Math.sin(theta)
  const tan = s / c
  const cot = c / s

  const build = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [
        { name: 'unit circle', x: UNIT.x, y: UNIT.y, colour: tokens.muted },
        { name: 'tangent line x = 1', x: [1, 1], y: [-FAR, FAR], colour: tokens.muted },
      ]
      if (values.cot)
        curves.push({ name: 'line y = 1', x: [-FAR, FAR], y: [1, 1], colour: tokens.muted, dash: 'dashed' })
      curves.push(
        {
          name: 'line through O and P',
          x: [-FAR * c, FAR * c],
          y: [-FAR * s, FAR * s],
          colour: tokens.fg,
          dash: 'dashed',
          width: 1,
        },
        { name: 'radius', x: [0, c], y: [0, s], colour: tokens.fg, width: 1.5 },
      )
      if (Math.abs(c) > 1e-6) {
        curves.push(
          { name: 'sec θ', x: [0, 1], y: [0, tan], colour: slotColour(tokens, SLOT.sec), width: 4 },
          { name: 'tan θ', x: [1, 1], y: [0, tan], colour: slotColour(tokens, SLOT.tan), width: 4 },
        )
      }
      if (values.cot && Math.abs(s) > 1e-6) {
        curves.push(
          { name: 'csc θ', x: [0, cot], y: [0, 1], colour: slotColour(tokens, SLOT.csc), width: 4 },
          { name: 'cot θ', x: [0, cot], y: [1, 1], colour: slotColour(tokens, SLOT.cot), width: 4 },
        )
      }
      return cartesian(
        [
          lines(curves),
          points([{ name: 'where the line cuts the circle', x: [c, -c], y: [s, -s], colour: tokens.muted, size: 6 }]),
          tags([[c, s]], ['P'], tokens.fg),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x', limits: [-R, R] }, y: { label: 'y', limits: [-R, R] } },
      )
    },
    [c, s, tan, cot, values.cot, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Tangent and secant as lengths"
      caption="Drag the pink point $P$ around the unit circle. The dashed line through the origin and $P$ cuts the circle twice; it meets the tangent line $x = 1$ (grey, touching the circle at $(1, 0)$) at the point $(1, \tan\theta)$. The blue segment along the tangent line has signed length $\tan\theta$, and the orange segment from the origin has length $|\sec\theta|$: the triangle with vertices $(0, 0)$, $(\cos\theta, 0)$ and $P$, scaled by $1/\cos\theta$, is the triangle with vertices $(0, 0)$, $(1, 0)$ and $(1, \tan\theta)$. Near $\theta = \pi/2$ the line becomes vertical and never meets $x = 1$, so $\tan\theta$ and $\sec\theta$ are undefined there. Switch on the second pair to see $\cot\theta$ and $\csc\theta$ on the line $y = 1$."
      controls={
        <>
          <NumberField
            label="angle θ (rad)"
            value={theta}
            onChange={(v) => set({ theta: v })}
            min={0}
            max={TAU}
            step={0.01}
          />
          <Toggle label="show cot θ and csc θ on the line y = 1" value={values.cot} onChange={(v) => set({ cot: v })} />
        </>
      }
      readouts={[
        { label: 'θ', value: `${formatNumber(theta)} rad = ${formatNumber(toDegrees(theta))}°` },
        { label: 'tan θ = sin θ / cos θ', value: fmt(tan) },
        { label: 'sec θ = 1 / cos θ', value: fmt(1 / c) },
        { label: 'cot θ = cos θ / sin θ', value: fmt(cot) },
        { label: 'csc θ = 1 / sin θ', value: fmt(1 / s) },
        { label: '1 + tan²θ − sec²θ', value: fmt(1 + tan * tan - 1 / (c * c)) },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[c, s]]}
              labels={['P']}
              colour={tokens.tab4}
              constrain={onCircle([0, 0], 1)}
              onChange={(pts) => {
                const p = pts[0]
                if (p !== undefined) set({ theta: Math.round(wrapPositive(Math.atan2(p[1], p[0])) * 100) / 100 })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
