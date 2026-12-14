import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { arc, circle, grid, tags, TAU, toDegrees, wrapPositive } from '../_shared/geometry'

const UNIT = circle(1)
const T = grid(0, TAU, 241)
const SIN = T.map(Math.sin)
const COS = T.map(Math.cos)
const VIEW: [number, number] = [-1.25, 1.25]
const snap = (v: number) => Math.round(v * 100) / 100

/**
 * The point at angle θ on the unit circle has coordinates (cos θ, sin θ). Left: the circle, with the two coordinates
 * drawn as segments. Right: the same two numbers as functions of θ over one turn.
 */
export function UnitCircleTrace() {
  const { values, set } = useParams({ theta: 1 })
  const { theta } = values
  const tokens = useTokens()
  const c = Math.cos(theta)
  const s = Math.sin(theta)
  const cosColour = tokens.tab0
  const sinColour = tokens.tab1

  const angleArc = useMemo(() => arc(0.25, 0, theta, 48), [theta])
  // The traced part of each graph, from 0 up to θ.
  const traced = useMemo(() => {
    const k = T.findIndex((t) => t > theta)
    const end = k < 0 ? T.length : k
    const t = [...T.slice(0, end), theta]
    return { t, sin: t.map(Math.sin), cos: t.map(Math.cos) }
  }, [theta])

  const buildCircle = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'unit circle', x: UNIT.x, y: UNIT.y, colour: tokens.muted },
            { name: 'angle θ', x: angleArc.x, y: angleArc.y, colour: tokens.fg, width: 1 },
            { name: 'radius', x: [0, c], y: [0, s], colour: tokens.fg, width: 1.5 },
            { name: 'cos θ', x: [0, c], y: [0, 0], colour: cosColour, width: 4 },
            { name: 'sin θ', x: [c, c], y: [0, s], colour: sinColour, width: 4 },
          ]),
          tags([[c, s]], ['(cos θ, sin θ)'], tokens.fg),
        ],
        {
          figure: fig,
          title: 'unit circle',
          aspect: 'equal',
          legend: false,
          x: { label: 'x', limits: VIEW },
          y: { label: 'y', limits: VIEW },
        },
      ),
    [angleArc, c, s, cosColour, sinColour, tokens],
  )

  const buildGraph = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { x: T, y: COS, colour: cosColour, width: 1 },
            { x: T, y: SIN, colour: sinColour, width: 1 },
            { name: 'cos θ', x: traced.t, y: traced.cos, colour: cosColour, width: 3 },
            { name: 'sin θ', x: traced.t, y: traced.sin, colour: sinColour, width: 3 },
          ]),
          points([{ name: 'values at θ', x: [theta, theta], y: [c, s], colour: tokens.fg, size: 8 }]),
        ],
        {
          figure: fig,
          title: 'the coordinates as functions of θ',
          x: { label: 'θ (rad)', limits: [0, TAU] },
          y: { label: 'value', limits: VIEW },
        },
      ),
    [traced, theta, c, s, cosColour, sinColour, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sine and cosine from the unit circle"
      caption="Drag the point around the circle, or drag the vertical line on the graph. The point at angle $\theta$ is $(\cos\theta, \sin\theta)$: the blue segment is its $x$ coordinate, $\cos\theta$, and the orange segment is its $y$ coordinate, $\sin\theta$. The graph plots the two coordinates against $\theta$ over one turn; the bold part is the stretch already swept. Cosine starts at 1 and sine at 0; sine reaches 1 a quarter turn later, at $\theta = \pi/2$, so the sine curve is the cosine curve shifted right by $\pi/2$. Each segment is a leg of a right triangle with hypotenuse 1, so $\cos^2\theta + \sin^2\theta = 1$ at every angle."
      controls={
        <NumberField
          label="angle θ (rad)"
          value={theta}
          onChange={(v) => set({ theta: v })}
          min={0}
          max={TAU}
          step={0.01}
        />
      }
      readouts={[
        { label: 'θ', value: `${formatNumber(theta)} rad = ${formatNumber(toDegrees(theta))}°` },
        { label: 'cos θ', value: formatNumber(c) },
        { label: 'sin θ', value: formatNumber(s) },
        { label: 'cos²θ + sin²θ', value: formatNumber(c * c + s * s) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildCircle}
          overlay={
            <DraggablePoints
              points={[[c, s]]}
              labels={['(cos θ, sin θ)']}
              colour={tokens.fg}
              constrain={onCircle([0, 0], 1)}
              onChange={(pts) => {
                const p = pts[0]
                if (p !== undefined) set({ theta: snap(wrapPositive(Math.atan2(p[1], p[0]))) })
              }}
            />
          }
        />
        <ResponsiveChart
          square
          build={buildGraph}
          overlay={
            <DraggableLine
              axis="x"
              value={theta}
              onChange={(v) => set({ theta: v })}
              min={0}
              max={TAU}
              step={0.01}
              label="θ"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
