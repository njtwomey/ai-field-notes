import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import palette from '@design/palette.json'

type Vec = [number, number]
type Fn = { f: (x: number, y: number) => number; grad: (x: number, y: number) => Vec }

const HILL = 0.5
const SADDLE = 1.5
const hill = (dx: number, dy: number) => Math.exp(-(dx * dx + dy * dy) / (2 * HILL ** 2))

const FUNCTIONS: Record<'bowl' | 'saddle' | 'hills', Fn> = {
  // A steep-walled basin: one minimum with elliptical contours, levelling off to a plain.
  // A steep-walled basin: one minimum with elliptical contours, levelling off to a plain.
  bowl: {
    f: (x, y) => 1 - Math.exp(-(x * x + 3 * y * y) / 2),
    grad: (x, y) => {
      const e = Math.exp(-(x * x + 3 * y * y) / 2)
      return [x * e, 3 * y * e]
    },
  },
  // Rises along x and falls along y from a flat point at the origin, fading to a level plain.
  saddle: {
    f: (x, y) => (x * x - y * y) * Math.exp(-(x * x + y * y) / SADDLE),
    grad: (x, y) => {
      const e = Math.exp(-(x * x + y * y) / SADDLE)
      const q = x * x - y * y
      return [e * (2 * x - (2 * x * q) / SADDLE), e * (-2 * y - (2 * y * q) / SADDLE)]
    },
  },
  // Narrow bumps (width HILL) on a flat plain, so the peaks stand out and the plain between them is level.
  hills: {
    f: (x, y) => hill(x - 1, y) + 0.8 * hill(x + 1, y - 1),
    grad: (x, y) => {
      const a = hill(x - 1, y)
      const b = 0.8 * hill(x + 1, y - 1)
      const k = 1 / HILL ** 2
      return [-k * ((x - 1) * a + (x + 1) * b), -k * (y * a + (y - 1) * b)]
    },
  },
}
const AXIS = toFlat(linspace(-2.5, 2.5, 51))
const ARROW = 0.9

/** A surface, the gradient at a dragged point, and the rate of change along a chosen direction. */
export function GradientField() {
  const { values, set } = useParams({ name: 'bowl' as keyof typeof FUNCTIONS, direction: 45 })
  const [point, setPoint] = useState<Vec>([1.2, 0.6])
  const tokens = useTokens()
  const angle = values.direction
  const fn = FUNCTIONS[values.name]

  // The surface is painted once per function, not on every drag.
  const surface = useMemo(
    () =>
      heatmap(
        AXIS.map((y) => AXIS.map((x) => fn.f(x, y))),
        { x: AXIS, y: AXIS, ramp: palette.sequential, label: 'f' },
      ),
    [fn],
  )
  const [gx, gy] = fn.grad(...point)
  const norm = Math.hypot(gx, gy)
  const u = useMemo((): Vec => [Math.cos((angle * Math.PI) / 180), Math.sin((angle * Math.PI) / 180)], [angle])
  const directional = gx * u[0] + gy * u[1]
  const tip = useMemo((): Vec => [point[0] + ARROW * u[0], point[1] + ARROW * u[1]], [point, u])

  const clamp = (v: number) => Math.round(Math.min(Math.max(v, AXIS[0]), AXIS[AXIS.length - 1]) * 100) / 100

  // Arrow of fixed length along ∇f, so direction is readable at any steepness; the size is in the readout.
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          lines([{ name: 'direction u', x: [point[0], tip[0]], y: [point[1], tip[1]], colour: tokens.tab1 }]),
          ...(norm > 1e-9
            ? [
                vectorField(
                  [{ from: point, to: [point[0] + (ARROW * gx) / norm, point[1] + (ARROW * gy) / norm], magnitude: 1 }],
                  { colour: tokens.fg, width: 2, head: 10 },
                ),
              ]
            : []),
        ],
        { figure: fig, x: { label: 'x', limits: [-2.5, 2.5] }, y: { label: 'y', limits: [-2.5, 2.5] } },
      ),
    [surface, point, tip, gx, gy, norm, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The gradient points uphill"
      caption="Drag the round handle to choose a point. The arrow shows the direction of $\nabla f$; its length in the readout is the steepest rate of increase. The orange segment is a direction $u$; drag its end, or use the slider, to turn it. The rate of change along $u$ is $\nabla f \cdot u$, largest when $u$ lines up with the arrow and zero when $u$ runs along the contour."
      controls={
        <>
          <Choice
            label="function"
            value={values.name}
            onChange={(v) => set({ name: v })}
            options={[
              { value: 'bowl', label: 'bowl' },
              { value: 'saddle', label: 'saddle' },
              { value: 'hills', label: 'two hills' },
            ]}
            width="auto"
          />
          <NumberField
            label="direction u (degrees)"
            value={angle}
            onChange={(v) => set({ direction: v })}
            min={0}
            max={360}
            step={1}
          />
        </>
      }
      readouts={[
        { label: '∇f', value: `(${formatNumber(gx)}, ${formatNumber(gy)})` },
        { label: '‖∇f‖', value: formatNumber(norm) },
        { label: '∇f · u', value: formatNumber(directional) },
      ]}
    >
      <div className="mx-auto w-full max-w-2xl">
        <ResponsiveChart
          aspect={1.6}
          narrowAspect={1.1}
          build={build}
          overlay={
            <>
              <DraggablePoints
                points={[point]}
                labels={['point']}
                colour={tokens.tab0}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p !== undefined) setPoint([clamp(p[0]), clamp(p[1])])
                }}
              />
              <DraggablePoints
                points={[tip]}
                labels={['u']}
                colour={tokens.tab1}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p === undefined) return
                  const deg = (Math.atan2(p[1] - point[1], p[0] - point[0]) * 180) / Math.PI
                  set({ direction: Math.round(((deg % 360) + 360) % 360) % 360 })
                }}
              />
            </>
          }
        />
      </div>
    </FigureFrame>
  )
}
